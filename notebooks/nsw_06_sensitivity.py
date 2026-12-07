# %% [markdown]
# # Marginal sensitivity model for A2 on R, gate G4 (spec §8.3 step 4, §9)
#
# The primary arm A2 weights each retained CPS man by his fitted odds of being a treated man. The
# sensitivity model lets each odds weight move by a factor in [1/Λ, Λ] (memo "Sensitivity model
# for odds weights"; the paper check is `reports/nsw/results/paper_check.md`). For each Λ in the
# grid of spec §9 this notebook reports the bounds on the ATT and the 95% interval CI_Λ (freeze
# §6.2), then Λ\* and the calibration ratios r_j. Λ_b waits for the unblinding (Task 9).
#
# - Region R: `region_cps.parquet`, read only if its SHA-256 is the freeze §5.4 digest.
# - Men: the retained treated men, controls and CPS-SSA-1 men, in the three bootstrap groups of
#   freeze §6.2. The controls are drawn in every replicate, so the draws match step 3. Their
#   outcomes are never loaded.
# - One outcome load: `('treated', 'cps')`, purpose `G4 step 4 sensitivity`. The notebook checks
#   `reports/nsw/ACCESS_LOG.md` right after it: one new `granted` row that does not name the
#   controls.
# - Replicates: `sensitivity.collect_replicates`, 2,000 stratified replicates, seed 20261209, A2
#   refitted in each. The notebook asserts that they are step 3's replicates: the treated means
#   equal `ybar_t` and the Λ = 1 control means equal `cm_A2` in `boot_r_cps_step3.parquet`, both
#   to an absolute 1e-10.
# - Memo threat row 6 (`DESIGN_MEMO.md:187`): the retained CPS men at the RE78 ceiling and their
#   share of the A2 point weights.
#
# Everything that needs no outcome runs before the load. No file is written until the log check
# and the replicate checks have passed. Estimators work in $1,000s. The report prints dollars.
#
# Output: `reports/nsw/results/sensitivity.md`.
#
# Run: `uv run python notebooks/nsw_06_sensitivity.py`

# %%
import hashlib
import subprocess
import time
from datetime import date
from importlib.metadata import version

import numpy as np
import polars as pl

from nsw_causal import arms
from nsw_causal.basis import phi
from nsw_causal.design import CONFIG
from nsw_causal.nsw import ACCESS_LOG, FILES, RAW_DIR, REPO_ROOT, SAMPLES, load_covariates
from nsw_causal.realdata import (
  EARNINGS_SCALE,
  REGION_DIGESTS,
  bootstrap_groups,
  load_region,
  outcome_vector,
  outcomes_thousands,
  retained_frame,
)
from nsw_causal.sensitivity import (
  GRID,
  REDUCED_TERMS,
  calibration_ratios,
  ci_lambda,
  collect_replicates,
  lambda_star,
  msm_bounds,
)

COVARIATE_SAMPLES = ('treated', 'control', 'cps')
REGION_FILE = 'region_cps.parquet'
LOAD = (('treated', 'cps'), 'G4 step 4 sensitivity')
EXPECTED_SIZES = {'treated': 154, 'control': 204, 'comparison': 3979}  # freeze §5.3, R
N_BOOT = 2000  # freeze §6.2
SEED = 20261209  # freeze §6.2
ALPHA = 0.05  # freeze §9 item 5: CI_Λ at 95%
TOL = 1e-3  # plan G7
CAP = 96.0  # plan G7
REPLICATE_ATOL = 1e-10
CEILING_ATOL_DOLLARS = 0.01
R_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
COMMAND = 'uv run python notebooks/nsw_06_sensitivity.py'

RESULTS = REPO_ROOT / 'reports/nsw/results'
STEP3_FILE = RESULTS / 'boot_r_cps_step3.parquet'
AUDIT_FILE = RESULTS / 're78_audit.md'
log_path = REPO_ROOT / ACCESS_LOG
log_before = log_path.read_bytes()
log_lines_before = log_before.decode().splitlines()
granted_before = sum('granted' in line for line in log_lines_before)
print('ACCESS_LOG.md granted rows before the run:', granted_before)

pl.Config.set_tbl_rows(-1)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_width_chars(160)


def head_sha() -> str:
  done = subprocess.run(
    ['git', '-C', str(REPO_ROOT), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True
  )
  return done.stdout.strip() if done.returncode == 0 else 'unknown'


def fmt(value: object) -> str:
  if value is None:
    return ''
  if isinstance(value, float):
    return 'nan' if np.isnan(value) else f'{value:.6g}'
  return str(value)


def md_table(body: pl.DataFrame) -> list[str]:
  lines = ['| ' + ' | '.join(body.columns) + ' |', '|' + '---|' * body.width]
  lines.extend('| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in body.iter_rows())
  return lines


REPORT: list[str] = []


def emit(title: str, body: pl.DataFrame | str, note: str | None = None) -> None:
  """Print a table or text and append it to the report, held in memory until the end."""
  print(f'\n== {title}')
  if note:
    print(note)
  print(body)
  REPORT.extend([f'## {title}', ''])
  if note:
    REPORT.extend([note, ''])
  REPORT.extend(md_table(body) if isinstance(body, pl.DataFrame) else [body])
  REPORT.append('')


def check_new_log_rows() -> list[str]:
  """The one row this notebook may add: `granted`, with the exact samples and purpose."""
  log_after = log_path.read_bytes()
  assert log_after.startswith(log_before), 'ACCESS_LOG.md: an existing row changed'
  new_lines = log_after.decode().splitlines()[len(log_lines_before) :]
  assert len(new_lines) == 1, f'expected 1 new ACCESS_LOG row, found {len(new_lines)}'
  samples, purpose = LOAD
  cells = [cell.strip() for cell in new_lines[0].strip().strip('|').split('|')]
  assert cells[1] == ', '.join(samples), cells
  assert cells[2] == purpose, cells
  assert cells[3] == 'granted', cells
  assert 'control' not in new_lines[0].lower(), new_lines[0]
  return new_lines


def audit_ceiling_row() -> dict[str, float]:
  """The CPS row of `re78_audit.md`'s ceiling table: `maximum` and `n_at_max` as printed."""
  for line in AUDIT_FILE.read_text().splitlines():
    cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
    if len(cells) == 5 and cells[0] == 'cps':
      return {'maximum': float(cells[2]), 'n_at_max': int(cells[3])}
  raise ValueError(f'{AUDIT_FILE} has no CPS row in its ceiling table')


# %% [markdown]
# ## Inputs that need no outcome: raw-file digests, region R and retained men
#
# The digests of the four raw files are checked against `data/raw/nsw/SHA256SUMS`, which holds
# digests only. The control file is hashed but its rows are not read.

# %%
sums = {
  name: digest
  for digest, name in (
    line.split() for line in (REPO_ROOT / RAW_DIR / 'SHA256SUMS').read_text().splitlines()
  )
}
raw_digests = {}
for sample in SAMPLES:
  name = FILES[sample]
  actual = hashlib.sha256((REPO_ROOT / RAW_DIR / name).read_bytes()).hexdigest()
  assert actual == sums[name], f'{name}: SHA-256 {actual} is not the recorded {sums[name]}'
  raw_digests[name] = actual

covariates = load_covariates(COVARIATE_SAMPLES)
frame = retained_frame(
  covariates,
  load_region(REPO_ROOT / 'data/processed/nsw' / REGION_FILE, REGION_DIGESTS[REGION_FILE]),
)
groups = bootstrap_groups(frame)
sizes = {key: int(groups[key].size) for key in groups}
print('retained men in R:', sizes)
assert sizes == EXPECTED_SIZES, sizes
t, k = groups['treated'], groups['comparison']

# %% [markdown]
# ## Step 3's replicates, the A2 point weights and the calibration ratios
#
# None of these reads an outcome. The step-3 file must hold 2,000 replicates with no A2 failure.
# The A2 point fit is on the full groups, on phi of `CONFIG.phi_terms`, as in `arm_stat`.

# %%
step3 = pl.read_parquet(STEP3_FILE).sort('rep')
assert step3.height == N_BOOT, step3.height
assert step3.get_column('rep').to_list() == list(range(N_BOOT))
assert int(step3.get_column('fail_A2').sum()) == 0, 'step 3 had failed A2 replicates'
assert step3.select(pl.col('ybar_t', 'cm_A2', 'att_A2').is_nan().any()).row(0) == (
  False,
  False,
  False,
)

basis = phi(frame, CONFIG.phi_terms)
point_fit = arms.a2_odds(basis[t], basis[k], np.zeros(k.size))
point_odds = np.exp(basis[k] @ point_fit.info['beta'])
point_weights = point_odds / point_odds.sum()
np.testing.assert_allclose(point_weights, point_fit.weights, rtol=1e-12, atol=0)

r = calibration_ratios(frame)
assert r.shape == (k.size,) and np.isfinite(r).all() and (r > 0).all()
r_quantiles = pl.DataFrame(
  {'quantile': list(R_QUANTILES), 'r': [float(q) for q in np.quantile(r, R_QUANTILES)]}
)
r_shares = pl.DataFrame(
  {
    'lambda': list(GRID),
    'share_in_box': [float(np.mean((r >= 1.0 / lam) & (r <= lam))) for lam in GRID],
  }
)
print(r_quantiles)
print(r_shares)
print('mean of r:', float(r.mean()))

audit = audit_ceiling_row()
print('re78_audit.md, CPS ceiling row:', audit)

# %% [markdown]
# ## The outcome load (the only one)
#
# `y` comes from the treated and CPS outcomes only. `outcome_vector` gives NaN at the control
# positions. The outcome frame is never printed.

# %%
outcomes = outcomes_thousands(*LOAD)
new_log_rows = check_new_log_rows()
print('ACCESS_LOG rows added:', len(new_log_rows))
assert set(outcomes.get_column('sample').cast(pl.String).unique()) == {'treated', 'cps'}
y = outcome_vector(frame, outcomes)
assert np.isnan(y[groups['control']]).all(), 'a control outcome is present in y'
assert np.isfinite(y[t]).all() and np.isfinite(y[k]).all()

# %% [markdown]
# ## Memo threat row 6: the RE78 ceiling in R
#
# The ceiling is the CPS maximum that `re78_audit.md` reports. The audit prints it to six
# significant digits, so the notebook first checks that the full-sample CPS maximum of this load
# rounds to the printed value and that the full sample has the audit's count at it. Then it counts
# the retained CPS men within $0.01 of that maximum and their share of the A2 point weights.

# %%
cps_dollars = (
  outcomes.filter(pl.col('sample').cast(pl.String).eq('cps'))
  .get_column('y')
  .to_numpy()
  .astype(np.float64)
  * EARNINGS_SCALE
)
del outcomes
ceiling = float(cps_dollars.max())
assert f'{ceiling:.6g}' == f'{audit["maximum"]:.6g}', (ceiling, audit['maximum'])
n_full_at_ceiling = int(np.sum(np.abs(cps_dollars - ceiling) <= CEILING_ATOL_DOLLARS))
assert n_full_at_ceiling == audit['n_at_max'], (n_full_at_ceiling, audit['n_at_max'])
capped = np.abs(y[k] * EARNINGS_SCALE - ceiling) <= CEILING_ATOL_DOLLARS
n_capped = int(capped.sum())
capped_share = float(point_weights[capped].sum())
print(f'retained CPS men at the ceiling: {n_capped} of {k.size}; A2 weight share {capped_share}')

# %% [markdown]
# ## Point bounds on the full groups

# %%
ybar_t = float(y[t].mean())
cm_point = float(point_weights @ y[k])
point_bounds = {lam: msm_bounds(point_odds, y[k], lam) for lam in GRID}
assert abs(point_bounds[1.0][0] - cm_point) <= 1e-10
assert abs(point_bounds[1.0][1] - cm_point) <= 1e-10

# %% [markdown]
# ## Replicates: A2 refitted on step 3's draws
#
# `collect_replicates` raises if an A2 refit fails in any replicate, so no replicate is dropped.

# %%
start = time.perf_counter()
reps = collect_replicates(frame, y, SEED, N_BOOT)
seconds = time.perf_counter() - start
print(f'{N_BOOT} A2 refits in {seconds:.1f} s')

cm_reps = np.array([msm_bounds(o, yk, 1.0)[0] for o, yk in zip(reps.odds, reps.y, strict=True)])
diff_ybar = float(np.max(np.abs(reps.ybar_t - step3.get_column('ybar_t').to_numpy())))
diff_cm = float(np.max(np.abs(cm_reps - step3.get_column('cm_A2').to_numpy())))
print(f'max |ybar_t - step 3| = {diff_ybar:.3g}; max |cm at Λ = 1 - cm_A2| = {diff_cm:.3g}')
assert diff_ybar <= REPLICATE_ATOL, diff_ybar
assert diff_cm <= REPLICATE_ATOL, diff_cm

# %% [markdown]
# ## CI_Λ over the grid, and Λ\*
#
# At Λ = 1 both ends of each replicate's bounds equal its A2 ATT, so CI_1 must equal the 95%
# percentile interval of `att_A2` in step 3 (`estimates.md`).

# %%
intervals = {lam: ci_lambda(reps, lam, ALPHA) for lam in GRID}
att_a2 = step3.get_column('att_A2').to_numpy()
expected_ci1 = np.quantile(att_a2, [ALPHA / 2.0, 1.0 - ALPHA / 2.0])
assert np.allclose(intervals[1.0], expected_ci1, rtol=0, atol=1e-9), (intervals[1.0], expected_ci1)
for (lo_a, hi_a), (lo_b, hi_b) in zip(
  list(intervals.values())[:-1], list(intervals.values())[1:], strict=True
):
  assert lo_b <= lo_a <= hi_a <= hi_b

start = time.perf_counter()
lam_star = lambda_star(reps, ALPHA, TOL, CAP)
seconds_star = time.perf_counter() - start
lam_star_text = f'> {CAP:g}' if lam_star is None else f'{lam_star:.4f}'
print('Λ*:', lam_star_text, f'({seconds_star:.1f} s)')
if lam_star is not None:
  lo_star, hi_star = ci_lambda(reps, lam_star, ALPHA)
  assert lo_star <= 0.0 <= hi_star

bounds_table = pl.DataFrame(
  [
    {
      'lambda': lam,
      'nu_minus': point_bounds[lam][0] * EARNINGS_SCALE,
      'nu_plus': point_bounds[lam][1] * EARNINGS_SCALE,
      'att_minus': (ybar_t - point_bounds[lam][1]) * EARNINGS_SCALE,
      'att_plus': (ybar_t - point_bounds[lam][0]) * EARNINGS_SCALE,
      'ci_lo': intervals[lam][0] * EARNINGS_SCALE,
      'ci_hi': intervals[lam][1] * EARNINGS_SCALE,
      'zero_in_ci': intervals[lam][0] <= 0.0 <= intervals[lam][1],
    }
    for lam in GRID
  ]
)
print(bounds_table)

# %% [markdown]
# ## Report

# %%
sha = head_sha()
packages = ', '.join(f'{p} {version(p)}' for p in ('numpy', 'polars', 'scipy'))
digest_text = '; '.join(f'`{name}` `{digest}`' for name, digest in raw_digests.items())

REPORT.extend(
  [
    '# Marginal sensitivity model for A2 on R (spec §8.3 step 4, §9)',
    '',
    f'Written by `notebooks/nsw_06_sensitivity.py` on {date.today().isoformat()}. The model and '
    'its derivation are in `reports/nsw/DESIGN_MEMO.md`, section "Sensitivity model for odds '
    'weights". The paper check (plan G6) is `reports/nsw/results/paper_check.md`: no point fails, '
    "and points 1 and 3 hold with stated adaptations. Λ bounds how far each comparison man's A2 "
    'odds weight can move, as a factor in [1/Λ, Λ]. Because A2 is a parametric model, Λ also '
    'absorbs any misspecification of the logistic model (paper check, point 3). The experimental '
    'controls are in the bootstrap draws but their outcomes were not loaded. This file holds no '
    'benchmark and no verdict.',
    '',
    f'- Command: `{COMMAND}`, run from the head `{sha}` (the notebook and these results are '
    'committed on top of it).',
    f'- Outcome load: `{", ".join(LOAD[0])}`, purpose `{LOAD[1]}`. It added one `granted` row to '
    '`reports/nsw/ACCESS_LOG.md`, which does not name the controls.',
    f'- Region: `{REGION_FILE}`, SHA-256 `{REGION_DIGESTS[REGION_FILE]}` (freeze §5.4). Retained '
    'men: ' + ', '.join(f'{n:,} {key}' for key, n in sizes.items()) + ' (freeze §5.3).',
    f'- Primary arm: A2, odds weights from a logistic model of treated against comparison men on '
    f'phi of `{", ".join(CONFIG.phi_terms)}` and an intercept.',
    f'- Bootstrap: {N_BOOT} stratified replicates, seed {SEED}, group keys `treated`, `control` '
    'and `comparison` (freeze §6.2), A2 refitted in each, with no failed refit. The same '
    'replicates serve every Λ, including the bisection points. Seed and count are *assumption*s.',
    f'- Replicate identity: the replicates are those of step 3. Largest absolute difference from '
    f'`boot_r_cps_step3.parquet`: {diff_ybar:.3g} for the treated mean (`ybar_t`) and '
    f'{diff_cm:.3g} for the Λ = 1 control mean (`cm_A2`), both in \\$1,000s, against a limit of '
    f'{REPLICATE_ATOL:g}. CI_1 equals the 95% percentile interval of A2 in `estimates.md`.',
    f'- Interval: CI_Λ is the {1 - ALPHA:.0%} interval [Q_{ALPHA / 2:g}(τ⁻_b), '
    f"Q_{1 - ALPHA / 2:g}(τ⁺_b)] (memo; freeze §9 item 5), with NumPy's linear quantile rule, "
    "as the project's other percentile intervals.",
    f'- Λ\\*: plan G7 rules: 1 if 0 is in CI_1; otherwise the upper bracket starts at 3 and '
    f'doubles up to {CAP:g}; bisection to {TOL:g}, reporting the bracket end where 0 is in the '
    f'interval. Run time {seconds_star:.0f} s.',
    f'- Packages: {packages}.',
    '- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): ' + digest_text + '.',
    f'- Run time: {seconds:.0f} s for the 2,000 A2 refits.',
    '',
    'Labels: the bounds, intervals, Λ\\*, the calibration ratios and the counts are *estimate*s. '
    'The grid, the coverage level, the seed and the bisection rules are *assumption*s (spec §9, '
    "freeze §6.2 and §9, plan G7). The coverage of CI_Λ rests on the paper's theorem with the "
    'adaptations in the paper check (*assumption*).',
    '',
  ]
)
emit(
  'Bounds on the ATT and CI_Λ by Λ (dollars of RE78)',
  bounds_table,
  note=(
    '*estimate*, 1982 dollars. `nu_minus` and `nu_plus` are the point bounds on the A2 control '
    'mean over the full groups. `att_minus` = treated mean − `nu_plus` and `att_plus` = treated '
    'mean − `nu_minus`. `ci_lo` and `ci_hi` are CI_Λ at 95%. `zero_in_ci` says whether CI_Λ '
    f'contains 0. Treated mean: {ybar_t * EARNINGS_SCALE:.6g}. At Λ = 1 the bounds collapse to the '
    'A2 estimate.'
  ),
)
emit(
  'Λ*',
  f'Λ\\* = {lam_star_text}',
  note=(
    '*estimate*. The smallest Λ at which CI_Λ contains 0, from the shared replicates. "> 96" '
    'would mean that CI_96 still excludes 0 (plan G7).'
  ),
)
emit(
  'Λ_b',
  'Λ_b: after unblinding (Task 9)',
  note=(
    'Λ_b needs the experimental control mean on R, which stays locked until spec §8.3 step 6. '
    'It is not computed here.'
  ),
)
emit(
  'Calibration: quantiles of r_j',
  r_quantiles,
  note=(
    '*estimate*. For each retained CPS man, r_j is his A2 odds on the full phi over his A2 odds '
    f'on phi without `{", ".join(CONFIG.sensitivity_calibration_terms)}`, that is on '
    f'`{", ".join(REDUCED_TERMS)}` (memo line 531). If both models were right, r would be the '
    'Y(0)-free analogue of h for 1975 earnings, with mean 1 over comparison men. Mean of r: '
    f'{float(r.mean()):.4g}. The reading is informal (spec §9): an unmeasured factor need not '
    'relate to the other covariates as RE75 does (*assumption*).'
  ),
)
emit(
  'Calibration: share of r_j in [1/Λ, Λ]',
  r_shares,
  note=(
    '*estimate*. The share of the retained CPS men whose r_j lies in [1/Λ, Λ]. A small share at '
    'some Λ means that, for most men, dropping 1975 earnings moves the odds by more than that '
    'factor.'
  ),
)
emit(
  'Memo row 6 check (RE78 ceiling in R)',
  pl.DataFrame(
    {
      'quantity': [
        'ceiling (CPS RE78 maximum, re78_audit.md), dollars',
        'CPS men at the ceiling, full sample',
        'retained CPS men in R',
        'retained CPS men in R at the ceiling',
        'their share of the A2 point weights',
      ],
      'value': [
        fmt(audit['maximum']),
        str(n_full_at_ceiling),
        str(k.size),
        str(n_capped),
        f'{capped_share:.6g}',
      ],
    }
  ),
  note=(
    '*estimate*. Memo threat row 6 (`DESIGN_MEMO.md:187`) asks for the count of capped CPS men '
    'in R and their weight share. A man is at the ceiling when his RE78 is within \\$0.01 of the '
    'full-sample CPS maximum. That maximum rounds to the value `re78_audit.md` prints, and the '
    "full-sample count at it equals the audit's `n_at_max`; the notebook asserts both. The share "
    'is the sum of their A2 point weights, normalized to sum to 1 over the retained CPS men. '
    "The cap lowers these men's recorded RE78, so with positive weights it pulls the A2 control "
    'mean down by their weight times the earnings cut off (memo row 6, *closed form*).'
  ),
)

# %% [markdown]
# ## Save, and check the access log again
#
# Nothing is written before this cell. Only the one expected row may be new.

# %%
check_new_log_rows()
(RESULTS / 'sensitivity.md').write_text('\n'.join(REPORT))
print('saved reports/nsw/results/sensitivity.md')
granted_after = sum('granted' in line for line in log_path.read_text().splitlines())
assert granted_after == granted_before + 1, (granted_before, granted_after)
print(f'ACCESS_LOG.md: granted rows {granted_before} -> {granted_after}; no row lists control')
