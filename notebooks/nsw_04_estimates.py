# %% [markdown]
# # RE78 audit and non-experimental estimates on R, gate G4 (spec §8.3 step 3)
#
# This notebook is the first one that loads 1978 earnings (`re78`). It loads them for treated, CPS
# and PSID men only. It never loads the experimental controls' outcomes: those stay locked until
# step 6. Every load goes through `realdata.outcomes_thousands`, in exactly two calls:
#
# 1. `('treated', 'cps', 'psid')`, purpose `G4 step 3 RE78 audit`: the zero counts and the ceiling
#    check on the full samples (plan D2, plan 1 F7). It is the first outcome load.
# 2. `('treated', 'cps')`, purpose `G4 step 3 estimates`: the outcomes of the estimates.
#
# Order of the cells: everything that needs no outcome runs first (digests, regions, frames, the
# pre-trend check). The two loads come next. The notebook checks `reports/nsw/ACCESS_LOG.md`
# right after them: two new rows, both `granted`, none naming the controls. It writes no file
# until the G10 check and the log check have passed.
#
# - Region R: `region_cps.parquet`, read only if its SHA-256 is the freeze §5.4 digest.
# - Men: the retained treated men, retained experimental controls and retained CPS-SSA-1 men
#   (`realdata.retained_frame`), in the three bootstrap groups of freeze §6.2. The controls are
#   drawn in every replicate so that the replicates match steps 4 and 6. Their outcomes are
#   never read here.
# - Point estimates: `arm_stat` called on the full groups. Intervals: percentile intervals over
#   2,000 stratified-bootstrap replicates, seed 20261209 (freeze §6.2).
# - Arms: A0 to A4 and A6. A5 is not part of the stratified bootstrap (freeze §3.2). A6 runs: it
#   has not been cut (plan D5).
# - Pre-trend check: A6's diagnostic on R_P (`region_placebo_cps.parquet`), outcome
#   RE75 - RE74. It gets no verdict (spec §8.2).
# - G10 hard stop: more than 20 failed A2 or A6 replicates stops the run before any file is
#   written.
#
# No verdict appears here: no benchmark exists yet.
#
# Estimators work in $1,000s; the tables print dollars.
#
# Outputs, in `reports/nsw/results/`: `re78_audit.md`, `estimates.md`, `pretrend.md` and
# `boot_r_cps_step3.parquet`.
#
# Run: `uv run python notebooks/nsw_04_estimates.py`

# %%
import hashlib
import subprocess
import sys
import time
from datetime import date
from importlib.metadata import version

import numpy as np
import polars as pl

from nsw_causal import arms
from nsw_causal.arms import kish_ess, max_weight_share
from nsw_causal.audit import ceiling_mass, zero_counts
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.design import CONFIG
from nsw_causal.nsw import ACCESS_LOG, FILES, RAW_DIR, REPO_ROOT, SAMPLES, load_covariates
from nsw_causal.realdata import (
  ARMS_BOOT,
  EARNINGS_SCALE,
  PRETREND_TERMS,
  REGION_DIGESTS,
  arm_stat,
  bootstrap_groups,
  load_region,
  outcome_vector,
  outcomes_thousands,
  pretrend_stat,
  retained_frame,
  summarize_boot,
)

COVARIATE_SAMPLES = ('treated', 'control', 'cps')
REGION_FILE = 'region_cps.parquet'
PLACEBO_REGION_FILE = 'region_placebo_cps.parquet'
AUDIT_LOAD = (('treated', 'cps', 'psid'), 'G4 step 3 RE78 audit')
ESTIMATES_LOAD = (('treated', 'cps'), 'G4 step 3 estimates')
EXPECTED_SIZES = {'treated': 154, 'control': 204, 'comparison': 3979}  # freeze §5.3, R
EXPECTED_SIZES_P = {'treated': 154, 'control': 207, 'comparison': 6547}  # freeze §5.3, R_P
# `reports/nsw/figures/design_tables.md`, "R: weights of A1, A2 and A3" (printed precision).
DESIGN_TABLE_WEIGHTS = {
  'A1': {
    'kish_ess': 644,
    'max_weight_share': 0.002708,
    'neg_share': 0.3669,
    'neg_mass': 0.4162,
  },
  'A2': {'kish_ess': 156.2, 'max_weight_share': 0.03043},
  'A3': {'kish_ess': 229.6, 'max_weight_share': 0.02171},
}
N_BOOT = 2000  # freeze §6.2
SEED = 20261209  # freeze §6.2
MAX_FAILED = 20  # plan G10: A2 or A6 failing in more than 20 of 2,000 replicates stops the run
COMMAND = 'uv run python notebooks/nsw_04_estimates.py'

ARM_LABELS = {
  'A0': 'unweighted comparison mean',
  'A1': 'linear outcome model: least squares of y on phi, averaged over treated men',
  'A2': 'odds weights: logistic of treated against comparison on phi',
  'A3': 'entropy-balancing calibration weights on phi',
  'A4': 'augmented: A1 prediction plus the A2-weighted mean of the A1 residuals',
  'A6': 'conditional DiD: A2 odds weights on phi_D, outcome RE78 - RE75',
}

RESULTS = REPO_ROOT / 'reports/nsw/results'
RESULTS.mkdir(parents=True, exist_ok=True)
log_path = REPO_ROOT / ACCESS_LOG
log_before = log_path.read_bytes()
log_lines_before = log_before.decode().splitlines()
granted_before = sum('granted' in line for line in log_lines_before)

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


REPORTS: dict[str, list[str]] = {'re78_audit.md': [], 'estimates.md': [], 'pretrend.md': []}


def emit(report: str, title: str, body: pl.DataFrame | str, note: str | None = None) -> None:
  """Print a table or text and append it to one report, held in memory until the end."""
  print(f'\n== {title}')
  if note:
    print(note)
  print(body)
  lines = REPORTS[report]
  lines.extend([f'## {title}', ''])
  if note:
    lines.extend([note, ''])
  lines.extend(md_table(body) if isinstance(body, pl.DataFrame) else [body])
  lines.append('')


def check_new_log_rows() -> list[str]:
  """The two rows this notebook may add: each `granted`, with the exact samples and purpose."""
  log_after = log_path.read_bytes()
  assert log_after.startswith(log_before), 'ACCESS_LOG.md: an existing row changed'
  new_lines = log_after.decode().splitlines()[len(log_lines_before) :]
  assert len(new_lines) == 2, f'expected 2 new ACCESS_LOG rows, found {len(new_lines)}'
  for line, (samples, purpose) in zip(new_lines, (AUDIT_LOAD, ESTIMATES_LOAD), strict=True):
    cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
    assert cells[1] == ', '.join(samples), cells
    assert cells[2] == purpose, cells
    assert cells[3] == 'granted', cells
    assert 'control' not in line.lower(), line
  return new_lines


DOLLAR_COLUMNS = ['point', 'lo90', 'hi90', 'lo95', 'hi95', 'boot_sd']


def in_dollars(summary: pl.DataFrame) -> pl.DataFrame:
  return summary.with_columns(pl.col(DOLLAR_COLUMNS).mul(EARNINGS_SCALE))


def arm_table(summary: pl.DataFrame, prefix: str) -> pl.DataFrame:
  """The dollar rows of `summary` whose column starts with `prefix`, labeled by arm."""
  return (
    in_dollars(summary)
    .filter(pl.col('column').str.starts_with(prefix))
    .with_columns(pl.col('column').str.strip_prefix(prefix).alias('arm'))
    .with_columns(pl.col('arm').replace_strict(ARM_LABELS, return_dtype=pl.String).alias('what'))
    .select('arm', 'what', *DOLLAR_COLUMNS, 'n_failed')
  )


# %% [markdown]
# ## Inputs that need no outcome: raw-file digests, regions and retained men
#
# The digests of the four raw files are checked against `data/raw/nsw/SHA256SUMS`, which holds
# digests only. The control file is hashed but its rows are not read. `load_region` raises
# `RegionDigestError` if a region file differs from its freeze §5.4 digest.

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
region_dir = REPO_ROOT / 'data/processed/nsw'

frame = retained_frame(
  covariates, load_region(region_dir / REGION_FILE, REGION_DIGESTS[REGION_FILE])
)
groups = bootstrap_groups(frame)
sizes = {key: int(groups[key].size) for key in groups}
print('retained men in R:', sizes)
assert sizes == EXPECTED_SIZES, sizes

frame_p = retained_frame(
  covariates,
  load_region(region_dir / PLACEBO_REGION_FILE, REGION_DIGESTS[PLACEBO_REGION_FILE]),
)
groups_p = bootstrap_groups(frame_p)
sizes_p = {key: int(groups_p[key].size) for key in groups_p}
print('retained men in R_P:', sizes_p)
assert sizes_p == EXPECTED_SIZES_P, sizes_p

# %% [markdown]
# ## Pre-trend check on R_P (no outcome, no verdict)
#
# A6's diagnostic (spec §8.2; freeze §4): the outcome is (RE75 - RE74) / 1000 and the weights are
# A2's odds weights on phi of `PRETREND_TERMS`, which is phi_D without the RE74 terms. The point
# value is `pretrend_stat` on the full groups. The bootstrap uses the same seed and the same three
# group keys as every other bootstrap. R_P's trimming used RE74 and there is one pre-period, so
# the check gets no verdict.

# %%
pre_stat = pretrend_stat(frame_p)
pre_point = pre_stat(groups_p)
print('pre-trend point (in $1,000s):', pre_point)
if pre_point['fail_pretrend']:
  sys.exit('BLOCKED: the pre-trend A2 fit failed on the full groups, so there is no point value')

t_p, k_p = groups_p['treated'], groups_p['comparison']
change = (
  frame_p.get_column('re75').to_numpy().astype(np.float64)
  - frame_p.get_column('re74').to_numpy().astype(np.float64)
) / EARNINGS_SCALE
basis_pre = phi(frame_p, PRETREND_TERMS)
pre_fit = arms.a2_odds(basis_pre[t_p], basis_pre[k_p], change[k_p])
assert np.isclose(
  change[t_p].mean() - pre_fit.control_mean, pre_point['pretrend'], atol=1e-9, rtol=0
)

start = time.perf_counter()
pre_draws = stratified_bootstrap(groups_p, pre_stat, N_BOOT, seed=SEED)
seconds_pre = time.perf_counter() - start
print(f'{N_BOOT} pre-trend replicates in {seconds_pre:.1f} s')

pre_summary = summarize_boot(pre_point, pre_draws, ['pretrend'])
pre_failed = int(pre_summary.item(0, 'n_failed'))
assert pre_failed == int(pre_draws.get_column('fail_pretrend').sum())
print(pre_summary)
if pre_failed > MAX_FAILED:
  print(f'WARNING: the pre-trend A2 fit failed in {pre_failed} of {N_BOOT} replicates')

# %% [markdown]
# ## The RE78 audit (plan D2, plan 1 F7): first outcome load
#
# `outcomes_thousands` gives `y` = RE78 / 1000. The frame converts it back to dollars. The audit
# covers the full samples, not the regions. The notebook prints only the two summary tables. It
# never prints the outcome frame.

# %%
audit_outcomes = outcomes_thousands(*AUDIT_LOAD)
audit_frame = audit_outcomes.select('sample', pl.col('y').mul(EARNINGS_SCALE).alias('re78'))
audit_sizes = audit_frame.group_by('sample').len().sort('sample').rename({'len': 'n'})
audit_zeros = (
  zero_counts(audit_frame, ('re78',))
  .join(audit_sizes, on='sample', how='left', validate='1:1')
  .select('sample', 'n', 'n_zero', 'share')
  .sort('sample')
)
audit_ceiling = (
  ceiling_mass(audit_frame, 're78')
  .join(audit_sizes, on='sample', how='left', validate='1:1')
  .select('sample', 'n', 'maximum', 'n_at_max', 'n_within_1')
  .sort('sample')
)
print(audit_zeros)
print(audit_ceiling)
del audit_outcomes, audit_frame

# %% [markdown]
# ## Estimates: second outcome load, then the point values
#
# `y` comes from the treated and CPS outcomes only. `outcome_vector` gives NaN at the control
# positions, and `arm_stat` never reads them without `with_benchmark`. The notebook asserts that
# the control positions are NaN.

# %%
estimate_outcomes = outcomes_thousands(*ESTIMATES_LOAD)
new_log_rows = check_new_log_rows()
print('ACCESS_LOG rows added:', len(new_log_rows))
assert set(estimate_outcomes.get_column('sample').cast(pl.String).unique()) == {'treated', 'cps'}
y = outcome_vector(frame, estimate_outcomes)
del estimate_outcomes
assert np.isnan(y[groups['control']]).all(), 'a control outcome is present in y'
assert np.isfinite(y[groups['treated']]).all()
assert np.isfinite(y[groups['comparison']]).all()

stat = arm_stat(frame, y)
point = stat(groups)
failed_at_point = [arm for arm in ARMS_BOOT if point[f'fail_{arm}']]
print('arms that failed on the full groups:', failed_at_point or 'none')
if failed_at_point:
  sys.exit(f'BLOCKED: {failed_at_point} failed on the full groups, so there is no point estimate')

# %% [markdown]
# ## Weight diagnostics on the full groups
#
# One fit each of A1, A2, A3 and A6 on the full groups, with the bases and row positions
# `arm_stat` uses. The notebook asserts that each fit's control mean equals the `cm_` point
# value to 1e-9. The A1, A2 and A3 weights do not depend on `y`, so they must also match
# `design_tables.md` ("R: weights of A1, A2 and A3"), which the notebook asserts to its printed
# precision.

# %%
t, c, k = groups['treated'], groups['control'], groups['comparison']
re75 = frame.get_column('re75').to_numpy().astype(np.float64) / EARNINGS_SCALE
basis = phi(frame, CONFIG.phi_terms)
basis_d = phi(frame, CONFIG.phi_d_terms)
y_k = y[k]
dy_k = y_k - re75[k]
fits = {
  'A1': arms.a1_linear(basis[t], basis[k], y_k),
  'A2': arms.a2_odds(basis[t], basis[k], y_k),
  'A3': arms.a3_calibration(frame[t], frame[k], y_k, CONFIG.phi_terms),
  'A6': arms.a6_cdid(basis_d[t], basis_d[k], dy_k),
}
for arm, fit in fits.items():
  assert np.isclose(fit.control_mean, point[f'cm_{arm}'], atol=1e-9, rtol=0), arm

diagnostics = pl.DataFrame(
  [
    {
      'arm': arm,
      'n_treated': t.size,
      'n_comparison': k.size,
      'kish_ess': kish_ess(fit.weights),
      'max_weight_share': max_weight_share(fit.weights),
      'neg_share': fit.info.get('neg_share'),
      'neg_mass': fit.info.get('neg_mass'),
    }
    for arm, fit in fits.items()
  ],
  schema={
    'arm': pl.String,
    'n_treated': pl.Int64,
    'n_comparison': pl.Int64,
    'kish_ess': pl.Float64,
    'max_weight_share': pl.Float64,
    'neg_share': pl.Float64,
    'neg_mass': pl.Float64,
  },
)
print(diagnostics)
for arm, expected in DESIGN_TABLE_WEIGHTS.items():
  row = diagnostics.filter(pl.col('arm').eq(arm)).row(0, named=True)
  for name, value in expected.items():
    assert np.isclose(row[name], value, rtol=5e-3, atol=0), (arm, name, row[name], value)
point_dropped = list(fits['A3'].info['dropped'])
print('A3 terms dropped on the full groups:', point_dropped or 'none')
assert int(point['a3_dropped']) == len(point_dropped)

# %% [markdown]
# ## Stratified bootstrap
#
# 2,000 replicates, seed 20261209, the three group keys of freeze §6.2. The region is fixed and
# every nuisance model is refitted in each replicate. A3's fallback runs inside the replicate.

# %%
start = time.perf_counter()
draws = stratified_bootstrap(groups, stat, N_BOOT, seed=SEED)
seconds = time.perf_counter() - start
print(f'{N_BOOT} replicates in {seconds:.1f} s')

columns = (
  [f'att_{arm}' for arm in ARMS_BOOT] + [f'cm_{arm}' for arm in ARMS_BOOT] + ['ybar_t', 'ybar_t_dy']
)
summary = summarize_boot(point, draws, columns)
failed = {arm: int(draws.get_column(f'fail_{arm}').sum()) for arm in ARMS_BOOT}
for arm in ARMS_BOOT:
  for prefix in ('att_', 'cm_'):
    got = int(summary.filter(pl.col('column').eq(prefix + arm)).item(0, 'n_failed'))
    assert got == failed[arm], (prefix + arm, got, failed[arm])
print(summary)
print('failed replicates by arm:', failed)
if failed['A2'] > MAX_FAILED or failed['A6'] > MAX_FAILED:
  sys.exit(
    f'BLOCKED (G10): A2 failed in {failed["A2"]} and A6 in {failed["A6"]} of {N_BOOT} '
    f'replicates; the limit is {MAX_FAILED}. No file was written.'
  )

# %% [markdown]
# ## Report tables
#
# Dollars below are the $1,000s of the estimators times 1,000.

# %%
sha = head_sha()
packages = ', '.join(f'{p} {version(p)}' for p in ('numpy', 'polars', 'scipy'))
digest_text = '; '.join(f'`{name}` `{digest}`' for name, digest in raw_digests.items())
load_text = '; '.join(
  f'`{", ".join(samples)}`, purpose `{purpose}`'
  for samples, purpose in (AUDIT_LOAD, ESTIMATES_LOAD)
)

# %% [markdown]
# ### re78_audit.md

# %%
REPORTS['re78_audit.md'].extend(
  [
    '# RE78 zero counts and ceiling check (plan D2, plan 1 F7)',
    '',
    f'Written by `notebooks/nsw_04_estimates.py` on {date.today().isoformat()}. '
    'This is the first load of 1978 earnings. It covers the treated men, the CPS-SSA-1 men and '
    'the PSID-1 men, on the full samples (not the regions). The experimental controls are not '
    'in this file: their zero counts and ceiling check wait for step 6 (plan D2, spec §8.3).',
    '',
    f'- Command: `{COMMAND}`, run from the head `{sha}` (the notebook and these results are '
    'committed on top of it).',
    f'- Outcome load: `{", ".join(AUDIT_LOAD[0])}`, purpose `{AUDIT_LOAD[1]}`. The loader added '
    'one row to `reports/nsw/ACCESS_LOG.md`.',
    '- Units: the loader gives RE78 in dollars, `outcomes_thousands` divides by 1,000, and this '
    'notebook multiplies back by 1,000. The tables print dollars (1982 dollars).',
    '- Functions: `audit.zero_counts(frame, ("re78",))` and `audit.ceiling_mass(frame, "re78")`. '
    '`n_within_1` counts rows within \\$1 of the maximum.',
    '- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): ' + digest_text + '.',
    '',
    'Labels: every count, share and maximum is an *estimate* of the sample as it sits in the '
    'file. The digests are *closed form*.',
    '',
  ]
)
emit(
  're78_audit.md',
  'Zeros in RE78, by sample',
  audit_zeros,
  note=(
    '*estimate*. `n` is the number of men in the sample. `n_zero` is the count with RE78 equal '
    'to 0 and `share` is `n_zero / n`.'
  ),
)
emit(
  're78_audit.md',
  'Ceiling check on RE78, by sample (dollars)',
  audit_ceiling,
  note=(
    '*estimate*. `maximum` is the largest RE78 in the sample. `n_at_max` counts the men at the '
    'maximum and `n_within_1` the men within \\$1 of it. A ceiling would show as many men at the '
    'maximum. One man at the maximum is no ceiling.'
  ),
)

# %% [markdown]
# ### estimates.md

# %%
point_dollars = {name: value * EARNINGS_SCALE for name, value in point.items()}
att_table = arm_table(summary, 'att_')
cm_table = arm_table(summary, 'cm_')
means_table = (
  in_dollars(summary)
  .filter(pl.col('column').is_in(['ybar_t', 'ybar_t_dy']))
  .with_columns(
    pl.col('column')
    .replace_strict(
      {'ybar_t': 'treated mean RE78', 'ybar_t_dy': 'treated mean of RE78 - RE75'},
      return_dtype=pl.String,
    )
    .alias('quantity')
  )
  .select('quantity', *DOLLAR_COLUMNS, 'n_failed')
)
a3_counts = (
  draws.with_columns(pl.col('a3_dropped').fill_nan(None))
  .group_by('a3_dropped')
  .len()
  .sort('a3_dropped', nulls_last=True)
  .rename({'a3_dropped': 'terms_dropped', 'len': 'replicates'})
  .with_columns(pl.col('terms_dropped').cast(pl.Int64))
)
a3_with_drop = int(draws.get_column('a3_dropped').fill_nan(None).gt(0).sum())  # NaN is no drop

REPORTS['estimates.md'].extend(
  [
    '# Estimates A0 to A4 and A6 on R (spec §8.3 step 3)',
    '',
    f'Written by `notebooks/nsw_04_estimates.py` on {date.today().isoformat()}. '
    'The outcome is RE78 for the treated men and the CPS-SSA-1 men in region R. The experimental '
    'controls are in the bootstrap draws but their outcomes were not loaded. No benchmark '
    'exists yet, so this file holds no verdict, no bias and no comparison with the experiment.',
    '',
    f'- Command: `{COMMAND}`, run from the head `{sha}` (the notebook and these results are '
    'committed on top of it).',
    '- A6: run (not cut). A5 is not in this file. It is never inside the stratified bootstrap '
    '(freeze §3.2).',
    f'- Bootstrap: {N_BOOT} stratified replicates, seed {SEED}, group keys `treated`, `control` '
    'and `comparison` (freeze §6.2). The region is fixed and every nuisance model is refitted '
    'in each replicate. Both seed and count are *assumption*s.',
    f'- Region: `{REGION_FILE}`, SHA-256 `{REGION_DIGESTS[REGION_FILE]}` (freeze §5.4).',
    f'- Basis of A0 to A4: phi of `{", ".join(CONFIG.phi_terms)}` and an intercept (spec §7.2). '
    f'Basis of A6: phi_D of `{", ".join(CONFIG.phi_d_terms)}` and an intercept (freeze §1).',
    f'- Outcome loads: {load_text}. Each added one `granted` row to `reports/nsw/ACCESS_LOG.md`, '
    'and no row names the controls. The notebook checked both rows before it wrote any file.',
    f'- Packages: {packages}.',
    '- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): ' + digest_text + '.',
    f'- Run time: {seconds:.0f} s for the bootstrap.',
    '- Replicates: `reports/nsw/results/boot_r_cps_step3.parquet` holds one row per replicate, '
    'as `stratified_bootstrap` returned it. Columns: `rep`, `fingerprint` (crc32 of the drawn '
    'indices), `ybar_t`, `ybar_t_dy`, and for each arm `cm_<arm>`, `att_<arm>` and '
    '`fail_<arm>`, plus `a3_dropped`. All values are in \\$1,000s, as the estimators work.',
    '',
    'Labels: counts, estimates, intervals, weights and weight diagnostics are *estimate*s. The '
    'SHA-256 digests are *closed form*. The seed and the replicate count are *assumption*s. '
    'Identification of each arm rests on its own *assumption*s (spec §7.4). These tables test '
    'none of them.',
    '',
  ]
)
emit(
  'estimates.md',
  'Retained men in R',
  pl.DataFrame({'group': list(sizes), 'n': list(sizes.values())}),
  note='*estimate*. Freeze §5.3 counts: 154 treated, 204 controls, 3,979 CPS men.',
)
emit(
  'estimates.md',
  'ATT estimates by arm (dollars of RE78)',
  att_table,
  note=(
    '*estimate*, 1982 dollars. `point` is the statistic on the full groups. `lo90` and `hi90` are '
    'the 90% percentile interval, `lo95` and `hi95` the 95% interval, `boot_sd` the bootstrap SD '
    '(ddof 1), and `n_failed` the count of replicates with no value (NaN). The ATT of A0 to A4 '
    "is the treated mean of RE78 minus the arm's comparison mean. The ATT of A6 is the treated "
    'mean of RE78 - RE75 minus the A2-weighted comparison mean of RE78 - RE75. No verdict.'
  ),
)
emit(
  'estimates.md',
  'Comparison means by arm (dollars)',
  cm_table,
  note=(
    "*estimate*. The arm's estimate of E[Y(0) | S = 1]. For A0 to A4 it is a level of RE78. "
    'For A6 it is the weighted comparison mean of the change RE78 - RE75, not a level of RE78. '
    'Do not compare the A6 row with the others.'
  ),
)
emit(
  'estimates.md',
  'Treated means (dollars)',
  means_table,
  note=(
    "*estimate*. The treated mean enters every arm's ATT. The bootstrap interval reflects the "
    'resampling of the treated men.'
  ),
)
emit(
  'estimates.md',
  'Weight diagnostics on the full groups',
  diagnostics,
  note=(
    '*estimate*, from one fit of each arm on the full groups with the bases above (the fits '
    'that give `point`). Kish ESS = (sum w)^2 / sum w^2. `max_weight_share` is the largest '
    '|weight| over the sum of the weights. `neg_share` and `neg_mass` apply to A1 only: the '
    'share of comparison men with a negative weight, and the total absolute weight on them. '
    'A4 uses the A2 weights. A0 has equal weights. The A1, A2 and A3 rows agree with '
    '`reports/nsw/figures/design_tables.md` to its printed precision. The bootstrap does not '
    'store per-replicate diagnostics.'
  ),
)
emit(
  'estimates.md',
  'A3 fallback drops (freeze §6.1)',
  pl.DataFrame(
    {
      'quantity': [
        'terms dropped on the full groups (point)',
        'replicates with at least one term dropped',
        'replicates where A3 failed (no weights)',
      ],
      'value': [
        ', '.join(point_dropped) or 'none',
        str(a3_with_drop),
        str(failed['A3']),
      ],
    }
  ),
  note=(
    f'*estimate*, of {N_BOOT} replicates. The fallback drops one term at a time in the order '
    f'`{", ".join(arms.FALLBACK_ORDER)}` until the balance problem has a solution. A replicate '
    'that drops a term still gives an A3 value. A replicate that fails has no value.'
  ),
)
emit(
  'estimates.md',
  'Replicates by number of A3 terms dropped',
  a3_counts,
  note='*estimate*. A null `terms_dropped` marks the replicates where A3 failed.',
)
emit(
  'estimates.md',
  'Failed replicates (plan G10)',
  pl.DataFrame(
    {
      'arm': list(ARMS_BOOT),
      'n_boot': [N_BOOT] * len(ARMS_BOOT),
      'n_failed': [failed[arm] for arm in ARMS_BOOT],
      'limit': [MAX_FAILED if arm in ('A2', 'A6') else None for arm in ARMS_BOOT],
    }
  ),
  note=(
    '*estimate*. A replicate fails when the arm raises one of `simrun.ARM_FAILURES`. Its '
    '`att_` and `cm_` values are NaN and the intervals use the other replicates. More than the '
    'limit for A2 or A6 stops the run. Only A2 and A6 carry the limit.'
  ),
)

# %% [markdown]
# ### pretrend.md

# %%
pre_dollars = in_dollars(pre_summary)
pre_row = pre_summary.row(0, named=True)
pre_means = pl.DataFrame(
  {
    'quantity': [
      'treated mean of RE75 - RE74',
      'comparison mean, unweighted',
      'comparison mean, A2-weighted',
    ],
    'dollars': [
      float(change[t_p].mean()) * EARNINGS_SCALE,
      float(change[k_p].mean()) * EARNINGS_SCALE,
      float(pre_fit.control_mean) * EARNINGS_SCALE,
    ],
  }
)
pre_weights = pl.DataFrame(
  {
    'arm': ['A2 on phi of the pre-trend terms'],
    'n_treated': [t_p.size],
    'n_comparison': [k_p.size],
    'kish_ess': [kish_ess(pre_fit.weights)],
    'max_weight_share': [max_weight_share(pre_fit.weights)],
  }
)
REPORTS['pretrend.md'].extend(
  [
    '# Pre-trend check for A6 on R_P (spec §8.2): no verdict',
    '',
    f'Written by `notebooks/nsw_04_estimates.py` on {date.today().isoformat()}. '
    'This is a diagnostic. It gets **no verdict** (spec §8.2): the trimming of R_P used RE74, '
    'and there is one pre-period. RE74 and RE75 are covariates, so no outcome was loaded for '
    'this check.',
    '',
    f'- Command: `{COMMAND}`, run from the head `{sha}` (the notebook and these results are '
    'committed on top of it).',
    '- Statistic: the treated mean of (RE75 - RE74) minus the A2-weighted comparison mean of '
    '(RE75 - RE74), on R_P. The weights are A2 odds weights on phi of '
    f'`{", ".join(PRETREND_TERMS)}` and an intercept. This is phi_D without the RE74 terms '
    '(freeze §4).',
    f'- Region: `{PLACEBO_REGION_FILE}`, SHA-256 `{REGION_DIGESTS[PLACEBO_REGION_FILE]}` '
    '(freeze §5.4). Retained men: '
    + ', '.join(f'{n:,} {key}' for key, n in sizes_p.items())
    + ' (freeze §5.3).',
    f'- Bootstrap: {N_BOOT} stratified replicates, seed {SEED}, group keys `treated`, `control` '
    'and `comparison` (freeze §6.2). Both seed and count are *assumption*s.',
    f'- Packages: {packages}.',
    f'- Run time: {seconds_pre:.0f} s for the bootstrap.',
    '',
    'Labels: the contrast, intervals, means and weight diagnostics are *estimate*s. The '
    'seed and the replicate count are *assumption*s.',
    '',
  ]
)
emit(
  'pretrend.md',
  'Pre-trend contrast (dollars of RE75 - RE74), no verdict',
  pre_dollars.drop('column').select(
    pl.lit('A2-weighted contrast of RE75 - RE74').alias('contrast'), pl.all()
  ),
  note=(
    '*estimate*, 1982 dollars. `point` is the statistic on the full groups. `lo90` and `hi90` '
    'are the 90% percentile interval, `lo95` and `hi95` the 95% interval, `boot_sd` the '
    'bootstrap SD (ddof 1), and `n_failed` the count of replicates with no value (NaN). '
    'No verdict (spec §8.2).'
  ),
)
emit(
  'pretrend.md',
  'Means of RE75 - RE74 on R_P (dollars)',
  pre_means,
  note=(
    '*estimate*, on the full groups. The contrast is the first row minus the last. The '
    'unweighted comparison mean is shown for context only.'
  ),
)
emit(
  'pretrend.md',
  'A2 weight diagnostics for the pre-trend check',
  pre_weights,
  note=(
    '*estimate*, from one fit on the full groups (the fit that gives `point`). Kish ESS = '
    '(sum w)^2 / sum w^2. `max_weight_share` is the largest weight over the sum of the weights.'
  ),
)
assert pre_row['n_failed'] == pre_failed

# %% [markdown]
# ## Save, and check the access log again
#
# Nothing is written before this cell. The log check runs once more: only the two expected rows
# may be new.

# %%
check_new_log_rows()
draws.write_parquet(RESULTS / 'boot_r_cps_step3.parquet')
print('saved reports/nsw/results/boot_r_cps_step3.parquet')
for name, lines in REPORTS.items():
  (RESULTS / name).write_text('\n'.join(lines))
  print(f'saved reports/nsw/results/{name}')

granted_after = sum('granted' in line for line in log_path.read_text().splitlines())
assert granted_after == granted_before + 2, (granted_before, granted_after)
print(f'ACCESS_LOG.md: granted rows {granted_before} -> {granted_after}; no row lists control')
