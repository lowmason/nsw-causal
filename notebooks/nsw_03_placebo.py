# %% [markdown]
# # Placebo on R_P, gate G4 (spec §8.3 step 2)
#
# Arm A2 on the placebo region R_P, with RE75 as the outcome (freeze §4). RE75 is a covariate,
# so this notebook loads no outcome: it uses `nsw.load_covariates` only and never calls
# `nsw.load_outcomes`, so `reports/nsw/ACCESS_LOG.md` must stay unchanged. The notebook checks
# that itself.
#
# - Region: `region_placebo_cps.parquet`, read only if its SHA-256 is the freeze §5.4 digest.
# - Men: the retained treated men, retained experimental controls and retained CPS-SSA-1 men
#   (`realdata.retained_frame`), in the three bootstrap groups of freeze §6.2.
# - Point estimates: `placebo_stat` called on the full groups. Intervals: percentile intervals
#   over 2,000 stratified-bootstrap replicates, seed 20261209 (freeze §6.2).
# - A2's basis is `phi(CONFIG.phi_d_terms)`: phi without RE75, RE75 squared and u75 (freeze §1).
# - Verdict: `verdicts.placebo_verdict` on the 90% interval with delta_P = $1,000 (freeze §4).
# - G10 hard stop: more than 20 failed A2 replicates stops the run before any file is written.
#
# The placebo is a pre-registered diagnostic, not a blinded test (spec §8.3 step 2).
#
# Estimators work in $1,000s; the tables print dollars.
#
# Outputs, in `reports/nsw/results/`: `placebo.md` and `placebo_boot.parquet`.
#
# Run: `uv run python notebooks/nsw_03_placebo.py`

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
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.design import CONFIG
from nsw_causal.nsw import ACCESS_LOG, FILES, RAW_DIR, REPO_ROOT, load_covariates
from nsw_causal.realdata import (
  EARNINGS_SCALE,
  REGION_DIGESTS,
  bootstrap_groups,
  load_region,
  placebo_stat,
  retained_frame,
  summarize_boot,
)
from nsw_causal.verdicts import DELTA_P, placebo_verdict

SAMPLES_USED = ('treated', 'control', 'cps')
REGION_FILE = 'region_placebo_cps.parquet'
N_BOOT = 2000  # freeze §6.2
SEED = 20261209  # freeze §6.2
MAX_FAILED = 20  # plan G10: A2 failing in more than 20 of 2,000 replicates stops the run
COMMAND = 'uv run python notebooks/nsw_03_placebo.py'

RESULTS = REPO_ROOT / 'reports/nsw/results'
RESULTS.mkdir(parents=True, exist_ok=True)
log_path = REPO_ROOT / ACCESS_LOG
log_before = log_path.read_bytes()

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
  """Print a table or text and append it to placebo.md."""
  print(f'\n== {title}')
  if note:
    print(note)
  print(body)
  REPORT.extend([f'## {title}', ''])
  if note:
    REPORT.extend([note, ''])
  REPORT.extend(md_table(body) if isinstance(body, pl.DataFrame) else [body])
  REPORT.append('')


# %% [markdown]
# ## Inputs: raw-file digests, the region and the retained men
#
# The digests of the three raw files used are checked against `data/raw/nsw/SHA256SUMS`, which
# holds digests only. `load_region` raises `RegionDigestError` if the region file differs from
# the freeze §5.4 digest.

# %%
sums = {
  name: digest
  for digest, name in (
    line.split() for line in (REPO_ROOT / RAW_DIR / 'SHA256SUMS').read_text().splitlines()
  )
}
raw_digests = {}
for sample in SAMPLES_USED:
  name = FILES[sample]
  actual = hashlib.sha256((REPO_ROOT / RAW_DIR / name).read_bytes()).hexdigest()
  assert actual == sums[name], f'{name}: SHA-256 {actual} is not the recorded {sums[name]}'
  raw_digests[name] = actual

region_path = REPO_ROOT / 'data/processed/nsw' / REGION_FILE
region = load_region(region_path, REGION_DIGESTS[REGION_FILE])
frame = retained_frame(load_covariates(SAMPLES_USED), region)
groups = bootstrap_groups(frame)
sizes = {key: int(groups[key].size) for key in groups}
print('retained men:', sizes)
assert sizes == {'treated': 154, 'control': 207, 'comparison': 6547}, sizes  # freeze §5.3

# %% [markdown]
# ## Point estimates on the full groups
#
# `placebo_stat(frame)` called on `bootstrap_groups(frame)` is the point value of each
# statistic. The A2 diagnostics come from one A2 fit on the full groups, with the same basis and
# the same row positions as `placebo_stat`. The notebook checks that this fit reproduces
# `delta_p`.

# %%
stat = placebo_stat(frame)
point = stat(groups)
print('point (in $1,000s):', point)
if point['fail_A2']:
  sys.exit('BLOCKED: A2 failed on the full groups, so there is no point estimate')

t, c, k = groups['treated'], groups['control'], groups['comparison']
re75 = frame.get_column('re75').to_numpy().astype(np.float64) / EARNINGS_SCALE
basis = phi(frame, CONFIG.phi_d_terms)
fit = arms.a2_odds(basis[t], basis[k], re75[k])
weights = fit.weights
assert np.isclose(re75[t].mean() - fit.control_mean, point['delta_p'], atol=1e-9, rtol=0)

# %% [markdown]
# ## Stratified bootstrap
#
# 2,000 replicates, seed 20261209, the three group keys of freeze §6.2. The region is fixed and
# the A2 weights are refitted in each replicate.

# %%
start = time.perf_counter()
draws = stratified_bootstrap(groups, stat, N_BOOT, seed=SEED)
seconds = time.perf_counter() - start
print(f'{N_BOOT} replicates in {seconds:.1f} s')

summary = summarize_boot(point, draws, ['delta_p', 'exp_p'])
n_failed = int(summary.filter(pl.col('column').eq('delta_p')).item(0, 'n_failed'))
fail_total = int(draws.get_column('fail_A2').sum())
assert n_failed == fail_total, (n_failed, fail_total)
print(summary)
if n_failed > MAX_FAILED:
  sys.exit(
    f'BLOCKED (G10): A2 failed in {n_failed} of {N_BOOT} replicates; the limit is {MAX_FAILED}. '
    'No file was written.'
  )

# %% [markdown]
# ## Report tables
#
# Dollars below are the $1,000s of the estimators times 1,000.

# %%
DOLLAR_COLUMNS = ['point', 'lo90', 'hi90', 'lo95', 'hi95', 'boot_sd']
dollars = (
  summary.with_columns(pl.col(DOLLAR_COLUMNS).mul(EARNINGS_SCALE))
  .with_columns(
    pl.col('column')
    .replace_strict(
      {'delta_p': 'A2 placebo contrast', 'exp_p': 'experimental contrast'}, return_dtype=pl.String
    )
    .alias('contrast')
  )
  .drop('column')
  .select('contrast', pl.all().exclude('contrast'))
)
row = summary.filter(pl.col('column').eq('delta_p')).row(0, named=True)
lo90, hi90 = row['lo90'], row['hi90']
verdict = placebo_verdict((lo90, hi90))
exp_row = summary.filter(pl.col('column').eq('exp_p')).row(0, named=True)

sha = head_sha()
REPORT.extend(
  [
    '# Placebo on R_P (spec §8.3 step 2)',
    '',
    f'Written by `notebooks/nsw_03_placebo.py` on {date.today().isoformat()}. '
    'The placebo is a pre-registered diagnostic, not a blinded test (spec §8.3 step 2): RE75 is '
    'a covariate, so its values were visible during design. No outcome was loaded, and '
    '`reports/nsw/ACCESS_LOG.md` is unchanged. A failed placebo does not reopen the design '
    '(spec §8.3).',
    '',
    f'- Command: `{COMMAND}`, run from the head `{sha}` (the notebook and these results are '
    'committed on top of it).',
    f'- Bootstrap: {N_BOOT} stratified replicates, seed {SEED}, group keys `treated`, `control` '
    'and `comparison` (freeze §6.2). The region is fixed and the A2 weights are refitted in '
    'each replicate. Both seed and count are *assumption*s.',
    f'- Region: `{REGION_FILE}`, SHA-256 `{REGION_DIGESTS[REGION_FILE]}` (freeze §5.4).',
    f'- A2 basis: phi of `{", ".join(CONFIG.phi_d_terms)}` and an intercept (freeze §1, §4).',
    f'- Tolerance: delta_P = \\${DELTA_P * EARNINGS_SCALE:,.0f} in 1982 dollars (*assumption*, '
    'freeze §4).',
    '- Packages: ' + ', '.join(f'{p} {version(p)}' for p in ('numpy', 'polars', 'scipy')) + '.',
    '- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): '
    + '; '.join(f'`{name}` `{digest}`' for name, digest in raw_digests.items())
    + '.',
    f'- Run time: {seconds:.0f} s for the bootstrap.',
    '- Replicates: `reports/nsw/results/placebo_boot.parquet` holds one row per replicate, with '
    '`rep`, `delta_p`, `exp_p` and `fail_A2`. `delta_p` and `exp_p` are in \\$1,000s, as the '
    'estimators work; the tables here print dollars.',
    '',
    'Labels: counts, contrasts, intervals, weights and the weight diagnostics are *estimate*s. '
    'The SHA-256 digests are *closed form*. '
    'The seed, the replicate count and delta_P are *assumption*s. The verdict rule is the '
    "freeze's.",
    '',
  ]
)

emit(
  'Retained men in R_P',
  pl.DataFrame(
    {'group': list(sizes), 'n': list(sizes.values())},
  ),
  note='*estimate*. Freeze §5.3 counts: 154 treated, 207 controls, 6,547 CPS men.',
)

emit(
  'Placebo contrast and experimental contrast (dollars of RE75)',
  dollars,
  note=(
    '*estimate*. `A2 placebo contrast` is the treated mean of RE75 minus the A2-weighted '
    'comparison mean on R_P (Delta_P). `experimental contrast` is the treated mean minus the '
    "experimental controls' mean. `point` is the statistic on the full groups. `lo90` and "
    '`hi90` are the 90% percentile interval, `lo95` and `hi95` the 95% interval, `boot_sd` the '
    'bootstrap SD (ddof 1), and `n_failed` the count of replicates with no value (NaN).'
  ),
)

lo_dollars, hi_dollars = lo90 * EARNINGS_SCALE, hi90 * EARNINGS_SCALE
delta_dollars = DELTA_P * EARNINGS_SCALE
emit(
  'Placebo verdict (freeze §4)',
  pl.DataFrame(
    {
      'quantity': [
        'Delta_P point',
        'L_P (90%)',
        'U_P (90%)',
        '-delta_P < L_P',
        'U_P < delta_P',
        'U_P < -delta_P',
        'L_P > delta_P',
        'verdict',
        'point below zero',
      ],
      'value': [
        fmt(point['delta_p'] * EARNINGS_SCALE),
        fmt(lo_dollars),
        fmt(hi_dollars),
        str(-delta_dollars < lo_dollars),
        str(hi_dollars < delta_dollars),
        str(hi_dollars < -delta_dollars),
        str(lo_dollars > delta_dollars),
        verdict,
        str(point['delta_p'] < 0),
      ],
    }
  ),
  note=(
    f'Rule (freeze §4), with delta_P = \\${delta_dollars:,.0f}: "pass" when -delta_P < L_P and '
    'U_P < delta_P; "material discrepancy" when U_P < -delta_P or L_P > delta_P; otherwise '
    '"inconclusive". All inequalities are strict. The last row is the sign reading of '
    'plan G11 for real-data item 2 (scored in `prediction_scores.md`).'
  ),
)

emit(
  'Experimental contrast against zero',
  pl.DataFrame(
    {
      'interval': ['90%', '95%'],
      'lo': [exp_row['lo90'] * EARNINGS_SCALE, exp_row['lo95'] * EARNINGS_SCALE],
      'hi': [exp_row['hi90'] * EARNINGS_SCALE, exp_row['hi95'] * EARNINGS_SCALE],
      'contains_zero': [
        bool(exp_row['lo90'] <= 0 <= exp_row['hi90']),
        bool(exp_row['lo95'] <= 0 <= exp_row['hi95']),
      ],
    }
  ),
  note=(
    '*estimate*, dollars. Under randomization the treated-versus-control contrast in RE75 is '
    'centered at zero (memo §5, real-data item 2). No verdict is attached to it.'
  ),
)

means = pl.DataFrame(
  {
    'quantity': [
      'treated mean',
      'experimental controls mean',
      'comparison mean, unweighted (A0)',
      'comparison mean, A2-weighted',
    ],
    'dollars': [
      float(re75[t].mean()) * EARNINGS_SCALE,
      float(re75[c].mean()) * EARNINGS_SCALE,
      float(re75[k].mean()) * EARNINGS_SCALE,
      float(fit.control_mean) * EARNINGS_SCALE,
    ],
  }
)
emit(
  'RE75 means on R_P (dollars)',
  means,
  note=(
    '*estimate*, on the full groups. The A2 placebo contrast is the first row minus the last. '
    'The unweighted comparison mean is shown for context only.'
  ),
)

emit(
  'A2 weight diagnostics on the full groups',
  pl.DataFrame(
    {
      'arm': ['A2'],
      'n_treated': [t.size],
      'n_comparison': [k.size],
      'kish_ess': [kish_ess(weights)],
      'max_weight_share': [max_weight_share(weights)],
    }
  ),
  note=(
    '*estimate*, from one A2 fit with the placebo basis on the full groups (the fit that gives '
    '`point`). Kish ESS = (sum w)^2 / sum w^2. `max_weight_share` is the largest weight over '
    'the sum of the weights. The bootstrap does not store per-replicate diagnostics.'
  ),
)

emit(
  'Failed replicates (plan G10)',
  pl.DataFrame(
    {
      'arm': ['A2'],
      'n_boot': [N_BOOT],
      'n_failed': [n_failed],
      'limit': [MAX_FAILED],
    }
  ),
  note=(
    '*estimate*. A replicate fails when A2 raises one of `simrun.ARM_FAILURES`. Its '
    '`delta_p` is NaN and the interval uses the other replicates. More than the limit stops the '
    'run.'
  ),
)

# %% [markdown]
# ## Save, and check that no outcome was read

# %%
draws.write_parquet(RESULTS / 'placebo_boot.parquet')
print('saved reports/nsw/results/placebo_boot.parquet')
(RESULTS / 'placebo.md').write_text('\n'.join(REPORT))
print('saved reports/nsw/results/placebo.md')

assert log_path.read_bytes() == log_before, 'ACCESS_LOG.md changed: an outcome was loaded'
print('ACCESS_LOG.md unchanged')
