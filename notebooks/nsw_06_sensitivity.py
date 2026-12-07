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
# - Omitted-variable bias (optional, spec §9; Cinelli and Hazlett 2020): least squares of y on
#   [1, A, phi] over the retained treated and CPS men on R, with the 1975-earnings terms as the
#   grouped benchmark. It reuses the loaded `y`, so it adds no second load, and it reads no
#   control outcome. Its text goes to its own file and leaves `sensitivity.md` as it was.
#
# Everything that needs no outcome runs before the load. No file is written until the log check
# and the replicate checks have passed. Estimators work in $1,000s. The report prints dollars.
#
# Output: `reports/nsw/results/sensitivity.md` and `reports/nsw/results/ovb.md`.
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
from scipy import stats

from nsw_causal import arms
from nsw_causal.basis import phi
from nsw_causal.design import CONFIG
from nsw_causal.nsw import ACCESS_LOG, FILES, RAW_DIR, REPO_ROOT, SAMPLES, load_covariates
from nsw_causal.ovb import benchmark_bounds, fit_ovb, partial_r2, robustness_value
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
OVB_ALPHA = 0.05  # spec §9: the t-test level of the adjusted robustness value
OVB_Q = 1.0  # the share of the estimate that counts as a problem: all of it
TOL = 1e-3  # plan G7
CAP = 96.0  # plan G7
REPLICATE_ATOL = 1e-10
CEILING_ATOL_DOLLARS = 0.01
R_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
COMMAND = 'uv run python notebooks/nsw_06_sensitivity.py'

RESULTS = REPO_ROOT / 'reports/nsw/results'
STEP3_FILE = RESULTS / 'boot_r_cps_step3.parquet'
AUDIT_FILE = RESULTS / 're78_audit.md'
OVB_FILE = RESULTS / 'ovb.md'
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
OVB_REPORT: list[str] = []


def emit(
  title: str, body: pl.DataFrame | str, note: str | None = None, into: list[str] | None = None
) -> None:
  """Print a table or text and append it to a report, held in memory until the end.

  `into` is the report's line list: `REPORT` (`sensitivity.md`) unless `OVB_REPORT` is given.
  """
  report = REPORT if into is None else into
  print(f'\n== {title}')
  if note:
    print(note)
  print(body)
  report.extend([f'## {title}', ''])
  if note:
    report.extend([note, ''])
  report.extend(md_table(body) if isinstance(body, pl.DataFrame) else [body])
  report.append('')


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
# ## Omitted-variable bias for a least-squares coefficient (optional, spec §9)
#
# Least squares of y on [1, A, phi] over the retained treated and CPS men on R. `phi` already
# holds the intercept, so none is added. The controls are not in the regression and their `y` is
# NaN, so it is never read. The benchmark X_j is the group of the 1975-earnings terms in phi
# (`CONFIG.sensitivity_calibration_terms`), taken at k_D = k_Y = 1. The notebook checks that
# dropping those columns from phi leaves exactly `phi` on `REDUCED_TERMS`.

# %%
ovb_rows = np.sort(np.concatenate([t, k]))
ovb_y = y[ovb_rows]
ovb_a = frame.get_column('a').to_numpy().astype(np.float64)[ovb_rows]
assert np.isfinite(ovb_y).all(), 'y is not finite for some treated or CPS man'
assert int(ovb_a.sum()) == t.size and ovb_a.size == t.size + k.size
ovb_basis = basis[ovb_rows]
group_columns = [1 + CONFIG.phi_terms.index(term) for term in CONFIG.sensitivity_calibration_terms]
np.testing.assert_array_equal(
  np.delete(ovb_basis, group_columns, axis=1), phi(frame, REDUCED_TERMS)[ovb_rows]
)
ovb = fit_ovb(ovb_y, ovb_a, ovb_basis, group_columns)
lstsq_coef = np.linalg.lstsq(np.column_stack([ovb_a, ovb_basis]), ovb_y, rcond=None)[0][0]
assert abs(lstsq_coef - ovb.estimate) <= 1e-8 * max(1.0, abs(lstsq_coef)), (lstsq_coef, ovb)
ovb_r2_yd = partial_r2(ovb.t, ovb.dof)
ovb_rv = robustness_value(ovb.t, ovb.dof, q=OVB_Q)
ovb_rv_alpha = robustness_value(ovb.t, ovb.dof, q=OVB_Q, alpha=OVB_ALPHA)
ovb_bounds = benchmark_bounds(ovb.estimate, ovb.se, ovb.dof, ovb.r2_dxj, ovb.r2_yxj)
print(
  f'coefficient of A: {ovb.estimate * EARNINGS_SCALE:.2f} dollars '
  f'(se {ovb.se * EARNINGS_SCALE:.2f}), t = {ovb.t:.4f}, dof = {ovb.dof}'
)
print(
  f'partial R2 of A with y: {ovb_r2_yd:.6g}; RV(q=1) {ovb_rv:.6g}; RV(q=1, α) {ovb_rv_alpha:.6g}'
)
print(f'benchmark R2_D {ovb.r2_dxj:.6g}, R2_Y {ovb.r2_yxj:.6g}; bounds {ovb_bounds}')

# %% [markdown]
# ## Replicates: A2 refitted on step 3's draws
#
# `collect_replicates` counts a failed A2 refit (`reps.n_failed`) and leaves that replicate out of
# CI_Lambda. Step 3 had no A2 failures on CPS (asserted above), so every replicate is kept here.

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
# ## OVB report: `ovb.md`
#
# The text of the optional analysis goes to its own list, so `sensitivity.md` keeps its lines.

# %%
dollars = EARNINGS_SCALE
n_ovb = int(ovb_rows.size)
group_text = ', '.join(CONFIG.sensitivity_calibration_terms)
phi_text = ', '.join(CONFIG.phi_terms)
adjusted = ovb_bounds.estimate * dollars
t_critical = float(stats.t.ppf(1.0 - OVB_ALPHA / 2.0, ovb.dof - 1))
same_sign = bool(np.sign(ovb_bounds.estimate) == np.sign(ovb.estimate))
bounds_pair = (ovb_bounds.r2_dz_x, ovb_bounds.r2_yz_dx)
below_rv = bool(max(bounds_pair) < ovb_rv)
below_rv_alpha = bool(max(bounds_pair) < ovb_rv_alpha)
OVB_REPORT.extend(
  [
    '# Omitted-variable bias for the coefficient of A (spec §9, optional)',
    '',
    f'Written by `notebooks/nsw_06_sensitivity.py` on {date.today().isoformat()}. This is the '
    'omitted-variable-bias analysis of Cinelli and Hazlett (2020), with 1975 earnings as the '
    'benchmark covariate. Its target is a regression coefficient, not an arm. The conditions '
    'under which that coefficient is the ATT are in the next section. The experimental controls '
    'are not in the regression, and their outcomes were not loaded. This file gives no verdict.',
    '',
    '- Paper: Cinelli, C. and Hazlett, C. (2020), "Making sense of sensitivity: extending omitted '
    'variable bias", JRSS-B 82(1), 39-67, doi 10.1111/rssb.12348. "(n)" is an equation of the '
    'article and "S(n)" an equation of its on-line supplement. The bias and the standard error '
    'are (12) and (13) (§4.1). The robustness value is (18) and its form with a t-test level is '
    '(19) and (20) (§4.3.1). The bounds from an observed covariate are (21) and (22) (§4.4), '
    'derived in S(59) to S(84). The partial R² from a t-statistic is S(28).',
    f'- Command: `{COMMAND}`, run from the head `{sha}` (the notebook and these results are '
    'committed on top of it).',
    f'- Outcome load: the same single load as `sensitivity.md`: `{", ".join(LOAD[0])}`, purpose '
    f'`{LOAD[1]}`. The OVB section reuses that frame and adds no load.',
    f'- Region: `{REGION_FILE}`, SHA-256 `{REGION_DIGESTS[REGION_FILE]}` (freeze §5.4). The '
    f'regression has {n_ovb:,} men: {t.size:,} retained treated men and {k.size:,} retained '
    'CPS-SSA-1 men (freeze §5.3). The retained controls are not in it.',
    f'- Regression: least squares of RE78 on A and phi of `{phi_text}`, where phi holds an '
    f'intercept. It has {n_ovb - ovb.dof:,} columns and {ovb.dof:,} residual '
    'degrees of freedom. The standard error is the classical least-squares one, which is what '
    "the paper's equation (9) assumes (*assumption*).",
    f'- Benchmark X_j: the group of the 1975-earnings terms, `{group_text}`, at k_D = k_Y = 1 '
    '(*assumption*: the unobserved confounder explains no more of the treatment and the outcome '
    'than those terms do). The confounder is taken as orthogonal to the covariates, as in the '
    'paper (*assumption*).',
    f'- Packages: {packages}.',
    '',
    'Labels: the coefficient, its standard error and t, the partial R² values, the robustness '
    'values and the adjusted results are *estimate*s. The degrees of freedom are *closed form*. '
    'The benchmark strength k, the level α and the share q are *assumption*s.',
    '',
    '## When the coefficient is the ATT (spec §9)',
    '',
    'The target of this analysis is the coefficient β of A in least squares of y on A and phi, '
    'over the retained treated and CPS men on R. This section states when β is the ATT. The '
    'result is population algebra from the Frisch-Waugh theorem (*closed form*). It is derived '
    'here, not taken from the paper.',
    '',
    'Notation. Ã is the residual of A after its linear projection on phi, which holds an '
    'intercept. g(phi) = E[Y(0) | phi]. τ₁(phi) = E[Y(1) − Y(0) | A = 1, phi]. The ATT is '
    'E[τ₁(phi) | A = 1]. Assume unconfoundedness given phi, E[Y(0) | A, phi] = g(phi) '
    '(*assumption*). Then',
    '',
    '`β = E[Ã A τ₁(phi)] / E[Ã²] + E[Ã g(phi)] / E[Ã²]` (*closed form*).',
    '',
    'The second term is a bias from the outcome model.',
    '',
    'β is the ATT when all of these hold (*assumption*s):',
    '',
    '1. Unconfoundedness given phi. This is the condition that the sensitivity analysis probes.',
    '2. The effect on the treated does not vary with phi: τ₁(phi) is a constant τ. A constant '
    'effect is one case. The ATT is then τ, and the first term is τ.',
    '3. The second term is 0. This happens in either of two cases. (a) E[Y(0) | phi] is linear in '
    'phi, so Ã is orthogonal to g(phi). (b) E[A | phi] is linear in phi, so E[Ã | phi] = 0.',
    '',
    'A constant effect alone is not enough. If neither E[Y(0) | phi] nor E[A | phi] is linear in '
    'phi, the second term is not 0 even when the effect is constant, and β is τ plus that bias. '
    'If the effect varies with phi, the first term is a weighted sum of the effects τ₁(phi), with '
    'weights E[Ã A | phi] / E[Ã²]. These weights add to 1 and are not the weights of the ATT, so '
    'β is in general not the ATT. The numbers below describe β of this regression. They do not '
    'describe arm A2 or any other arm, and they do not show whether conditions 2 and 3 hold in '
    'these data.',
    '',
  ]
)
emit(
  'The regression (dollars of RE78)',
  pl.DataFrame(
    {
      'quantity': [
        'coefficient of A, dollars',
        'standard error, dollars',
        't-statistic of A',
        'residual degrees of freedom',
        'men in the regression',
      ],
      'value': [
        f'{ovb.estimate * dollars:.6g}',
        f'{ovb.se * dollars:.6g}',
        f'{ovb.t:.6g}',
        str(ovb.dof),
        str(n_ovb),
      ],
      'label': ['estimate', 'estimate', 'estimate', 'closed form', 'closed form'],
    }
  ),
  note='1982 dollars. The coefficient and its standard error are in $1,000s inside the code and '
  'multiplied by 1,000 here. The t-statistic and the degrees of freedom have no unit.',
  into=OVB_REPORT,
)
emit(
  'Robustness of the coefficient',
  pl.DataFrame(
    {
      'quantity': [
        'partial R² of A with y given phi, t² / (t² + dof)',
        'RV, q = 1',
        f'RV, q = 1, α = {OVB_ALPHA:g}',
      ],
      'value': [f'{ovb_r2_yd:.6g}', f'{ovb_rv:.6g}', f'{ovb_rv_alpha:.6g}'],
      'label': ['estimate', 'estimate', 'estimate'],
    }
  ),
  note=(
    f'All three are unitless. RV (equation (18)) is the partial R², with both A and y, of a '
    f'confounder that would bring the coefficient to zero: a confounder with both partial R² '
    f'values below {ovb_rv:.4g} cannot do it. The α form (equations (19) and (20)) is the '
    f'strength at which the {1 - OVB_ALPHA:.0%} t-test, with the loss of one degree of freedom, '
    f'no longer rejects a zero coefficient. It is {ovb_rv_alpha:.4g}. The two-sided critical '
    f'value at that level, with {ovb.dof - 1:,} degrees of freedom, is {t_critical:.4f}, and '
    f'|t| of A is {abs(ovb.t):.4f}. '
    + (
      'The t-statistic is below the critical value, so the coefficient is not significant before '
      'any confounder acts, and equation (19) gives 0.'
      if abs(ovb.t) < t_critical
      else 'The t-statistic is above the critical value.'
    )
  ),
  into=OVB_REPORT,
)
emit(
  f'The 1x benchmark: {group_text}',
  pl.DataFrame(
    {
      'quantity': [
        'benchmark partial R² with treatment: R²(A ~ group, given the other phi columns)',
        'benchmark partial R² with outcome: R²(y ~ group, given A and the other phi columns)',
        'k_D, k_Y',
        'confounder partial R² with treatment, R²(D ~ Z, given X): k_D f², S(64)',
        'upper bound on the confounder partial R² with outcome, R²(Y ~ Z, given D and X): '
        'eta² f², S(84)',
        'adjusted coefficient, dollars',
        'adjusted standard error, dollars',
        'adjusted t-statistic',
      ],
      'value': [
        f'{ovb.r2_dxj:.6g}',
        f'{ovb.r2_yxj:.6g}',
        '1, 1',
        f'{ovb_bounds.r2_dz_x:.6g}',
        f'{ovb_bounds.r2_yz_dx:.6g}',
        f'{adjusted:.6g}',
        f'{ovb_bounds.se * dollars:.6g}',
        f'{ovb_bounds.t:.6g}',
      ],
      'label': [
        'estimate',
        'estimate',
        'assumption',
        'estimate',
        'estimate',
        'estimate',
        'estimate',
        'estimate',
      ],
    }
  ),
  note=(
    'The adjusted coefficient is the coefficient after the largest bias that a confounder at '
    'most as strong as the benchmark can cause, in the direction of zero (equation (13)). The '
    'adjusted standard error is equation (12). '
    f'The two bounds ({bounds_pair[0]:.4g} and {bounds_pair[1]:.4g}) are '
    f'{"both" if below_rv else "not both"} below RV at q = 1 ({ovb_rv:.4g}) and '
    f'{"both" if below_rv_alpha else "not both"} below RV at α = {OVB_ALPHA:g} '
    f'({ovb_rv_alpha:.4g}). The adjusted coefficient '
    f'{"keeps" if same_sign else "does not keep"} the sign of the coefficient. For a group of '
    'covariates the paper derives the treatment bound (S(66) to S(69)) and gives the outcome '
    "bound for one covariate (S(73) to S(84)). The group's partial R² values stand in for the "
    "single covariate's in the outcome bound, as the paper's remark on extending to several "
    'covariates suggests. That step is an adaptation (*assumption*).'
  ),
  into=OVB_REPORT,
)

# %% [markdown]
# ## Save, and check the access log again
#
# Nothing is written before this cell. Only the one expected row may be new. The cell writes
# `sensitivity.md` first and `ovb.md` second.

# %%
check_new_log_rows()
(RESULTS / 'sensitivity.md').write_text('\n'.join(REPORT))
print('saved reports/nsw/results/sensitivity.md')
OVB_FILE.write_text('\n'.join(OVB_REPORT))
print('saved reports/nsw/results/ovb.md')
granted_after = sum('granted' in line for line in log_path.read_text().splitlines())
assert granted_after == granted_before + 1, (granted_before, granted_after)
print(f'ACCESS_LOG.md: granted rows {granted_before} -> {granted_after}; no row lists control')
