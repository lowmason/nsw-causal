# %% [markdown]
# # The Dehejia–Wahba subsample without the 1974 terms (after G5, exploratory)
#
# Requirement 22 of `specs/completed/nsw-benchmark.md` adds the missing cell of a 2×2 sample
# decomposition: the Dehejia–Wahba (DW) subsample (185 treated men, 260 controls) run without
# the 1974-earnings terms. With the frozen run (region R) and the LaLonde run (region R_L), this
# gives three cells. Lowell approved the design at the plan review on 2026-12-07 (plan 3, D1 and
# D2), and it is logged in `DEVIATIONS.md` ("After G5") before the outcome load. Every result is
# *exploratory*.
#
# - Raw files: `nswre74_treated.txt`, `nswre74_control.txt` and `cps_controls.txt`, checked
#   against `data/raw/nsw/SHA256SUMS` and read through the loader. `re74` and `u74` are dropped
#   from the covariate frame.
# - Region R_N: probit BART for NSW membership on the eight covariates without the re74 terms
#   (`sampledef.NO74_BART`), as R_L was built (D1), with the freeze's settings: seeds 20261207
#   and 20261208, 2000/2000 per chain, 4 chains, c = 0.9, q = 0.5, and the stability rule (one
#   doubling at most).
# - Arms: A2 and A6 only (D2). A2 uses odds weights on phi without the re74 terms. A6 uses RE78 −
#   RE75, with odds weights on phi_D without the re74 terms, which leaves the demographic terms.
#   The replicate statistic is `sampledef.a2_a6_stat`.
# - Benchmark on R_N: the retained treated mean minus the retained control mean. Bias b̂ = ATT −
#   benchmark in each of 2,000 stratified replicates, seed 20261209. Verdict by spec §8.2 with
#   δ = $3,400. If an arm fails in more than 20 replicates, no verdict is given (plan 2, G10). A
#   `LinAlgError` counts as a failure (`sampledef.FAILURES`), as in the R_L run.
# - Check before the arms: the raw difference in mean RE78 between all 185 treated men and 260
#   controls must round to the DW experimental difference, $1,794
#   (`scripts/nsw_g0_reproduce.py:67`, passed at G0 per `reports/nsw/DATA_AUDIT.md:92`).
# - Outcome load: one call of `nsw.load_outcomes` for `treated, control, cps`, which writes one
#   log row. The old `ACCESS_LOG.md` must be a byte prefix of the new one.
# - Every `data/processed/nsw/*.parquet` other than the new region file must have the same
#   SHA-256 after the run as before the BART fit.
#
# Outputs: `data/processed/nsw/region_dw_no74_cps.parquet`,
# `reports/nsw/results/dw_no74.md` and `boot_r_dw_no74.parquet`.
#
# Run: `uv run python notebooks/nsw_11_dw_no74.py`

# %%
import hashlib
import math
import subprocess
import time
from datetime import date
from importlib.metadata import version
from pathlib import Path

import jax
import numpy as np
import polars as pl

from nsw_causal import arms, nsw
from nsw_causal.arms import kish_ess, max_weight_share
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.realdata import (
  EARNINGS_SCALE,
  REGION_DIGESTS,
  bootstrap_groups,
  load_region,
  outcome_vector,
  retained_frame,
  summarize_boot,
)
from nsw_causal.sampledef import DW_SIZES, FAILURES, NO74_BART, NO74_PHI, NO74_PHI_D, a2_a6_stat
from nsw_causal.trim import fit_membership_bart, region_stability, retained_region
from nsw_causal.verdicts import DELTA, bias_verdict

REPO_ROOT = nsw.REPO_ROOT
SAMPLES = ('treated', 'control', 'cps')
EXPECTED_SIZES = {**DW_SIZES, 'cps': 15992}
DW_EXPERIMENTAL = 1794  # dollars: scripts/nsw_g0_reproduce.py:67, PASS at G0 (DATA_AUDIT.md:92)
C = 0.9  # freeze §5.2, CPS-SSA-1
Q = 0.5
BART_SEEDS = (20261207, 20261208)
NDPOST = 2000
NSKIP = 2000
CHAINS = 4
MAX_CHANGED = 5
N_BOOT = 2000
SEED = 20261209
MAX_FAILED = 20  # plan 2, G10
FRAME_COLUMNS = (
  'sample',
  's',
  'a',
  'age',
  'educ',
  'black',
  'hisp',
  'married',
  'nodegree',
  're75',
  'u75',
  'row',
)
REGION_FILE = 'region_dw_no74_cps.parquet'
BOOT_FILE = 'boot_r_dw_no74.parquet'
LALONDE_BOOT_FILE = 'boot_r_lalonde.parquet'
REPORT_FILE = 'dw_no74.md'
RESULTS = REPO_ROOT / 'reports/nsw/results'
PROCESSED = REPO_ROOT / 'data/processed/nsw'
COMMAND = 'uv run python notebooks/nsw_11_dw_no74.py'
PURPOSE = 'post-G5 exploratory DW subsample without re74 (R22)'
assert REGION_FILE not in REGION_DIGESTS, 'frozen file name'
assert not {'re74', 're74_2', 'u74'} & set(NO74_PHI + NO74_PHI_D + NO74_BART)

log_path = REPO_ROOT / nsw.ACCESS_LOG
log_before = log_path.read_bytes()
log_lines_before = log_before.decode().splitlines()

pl.Config.set_tbl_rows(-1)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_width_chars(160)


def sha256_file(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def processed_digests() -> dict[str, str]:
  """SHA-256 of each `data/processed/nsw/*.parquet` except the region file this run writes."""
  return {
    path.name: sha256_file(path)
    for path in sorted(PROCESSED.glob('*.parquet'))
    if path.name != REGION_FILE
  }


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


# %% [markdown]
# ## Checks that need no outcome: x64, digests, covariates

# %%
assert not jax.config.jax_enable_x64, 'jax_enable_x64 is on; bartz refuses to run'
sums_dw = dict(
  reversed(line.split())
  for line in (REPO_ROOT / nsw.RAW_DIR / 'SHA256SUMS').read_text().splitlines()
)
raw_names = [nsw.FILES[sample] for sample in SAMPLES]
for name in raw_names:
  assert sha256_file(REPO_ROOT / nsw.RAW_DIR / name) == sums_dw[name], name

covariates = nsw.load_covariates(SAMPLES).select(FRAME_COLUMNS)
assert not {'re74', 'u74', 're78'} & set(covariates.columns), covariates.columns
sizes_full = dict(
  covariates.group_by('sample')
  .len()
  .sort('sample')
  .select(pl.col('sample').cast(pl.String), 'len')
  .iter_rows()
)
print('men in the files:', sizes_full)
assert sizes_full == EXPECTED_SIZES, sizes_full
means_full = (
  covariates.group_by('sample')
  .agg(pl.col('age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're75', 'u75').mean())
  .sort('sample')
)
print(means_full)

processed_before = processed_digests()
for name, digest in REGION_DIGESTS.items():
  assert processed_before[name] == digest, name
print(f'{len(processed_before)} processed parquet files hashed before the BART fit')

# %% [markdown]
# ## Region R_N (as `nsw_10_lalonde.py`, on the DW subsample)

# %%
SETTINGS: list[dict] = []
RUN_LOG: list[dict] = []
ndpost, nskip = NDPOST, NSKIP
while True:
  fits, regions = [], []
  for seed in BART_SEEDS:
    start = time.perf_counter()
    fit = fit_membership_bart(
      covariates, NO74_BART, seed, ndpost=ndpost, nskip=nskip, chains=CHAINS
    )
    seconds = time.perf_counter() - start
    fits.append(fit)
    regions.append(retained_region(fit, C, Q))
    SETTINGS.append({**fit.settings, 'seconds': round(seconds, 1)})
    print(f'seed {seed}, ndpost {ndpost}, nskip {nskip}: {seconds:.1f} s')
  pair = regions[0].keep.join(
    regions[1].keep.select('sample', 'row', pl.col('kept').alias('kept_b')),
    on=('sample', 'row'),
    validate='1:1',
  )
  changed = {
    group: pair.filter(
      pl.col('sample').cast(pl.String).eq(group) & pl.col('kept').ne(pl.col('kept_b'))
    ).height
    for group in SAMPLES
  }
  assert sum(changed.values()) == region_stability(regions[0], regions[1])
  changed_nsw = changed['treated'] + changed['control']
  doubled = ndpost > NDPOST
  RUN_LOG.append(
    {'ndpost': ndpost, 'nskip': nskip, **{f'changed_{g}': n for g, n in changed.items()}}
  )
  print('men changing status between seeds:', changed)
  if changed_nsw <= MAX_CHANGED or doubled:
    stability_flag = changed_nsw > MAX_CHANGED
    break
  ndpost, nskip = 2 * ndpost, 2 * nskip

region = regions[0]
PROCESSED.mkdir(parents=True, exist_ok=True)
region_path = PROCESSED / REGION_FILE
region.keep.sort('sample', 'row').write_parquet(region_path)
region_digest = sha256_file(region_path)
frame = retained_frame(covariates, load_region(region_path, region_digest))
groups = bootstrap_groups(frame)
sizes = {key: int(groups[key].size) for key in groups}
print('retained men in R_N:', sizes, '| region SHA-256', region_digest)
t, c, k = groups['treated'], groups['control'], groups['comparison']

basis = phi(frame, NO74_PHI)
basis_d = phi(frame, NO74_PHI_D)
re75 = frame.get_column('re75').to_numpy().astype(np.float64) / EARNINGS_SCALE
point_a2 = arms.a2_odds(basis[t], basis[k], np.zeros(k.size))
point_a6 = arms.a6_cdid(basis_d[t], basis_d[k], np.zeros(k.size))
weights = pl.DataFrame(
  [
    {
      'arm': name,
      'Kish ESS': kish_ess(fit.weights),
      'largest weight share': max_weight_share(fit.weights),
    }
    for name, fit in (('A2', point_a2), ('A6', point_a6))
  ]
)
print(weights)


def std_diff(column: str, w: np.ndarray | None) -> float:
  x = frame.get_column(column).to_numpy().astype(np.float64)
  xt, xk = x[t], x[k]
  mk = xk.mean() if w is None else float(np.sum(w * xk))
  pooled = math.sqrt((xt.var(ddof=1) + xk.var(ddof=1)) / 2.0)
  return (xt.mean() - mk) / pooled if pooled > 0 else math.nan


balance = pl.DataFrame(
  [
    {
      'covariate': col,
      'unweighted': std_diff(col, None),
      'A2 weighted': std_diff(col, point_a2.weights),
    }
    for col in NO74_BART
  ]
)
print(balance)

# %% [markdown]
# ## The outcome load, the log check and the check against the DW experimental difference

# %%
outcomes = nsw.load_outcomes(SAMPLES, PURPOSE)
log_after = log_path.read_bytes()
assert log_after.startswith(log_before), 'ACCESS_LOG.md: an existing row changed'
new_rows = log_after.decode().splitlines()[len(log_lines_before) :]
assert len(new_rows) == 1, new_rows
cells = [cell.strip() for cell in new_rows[0].strip().strip('|').split('|')]
assert cells[1:4] == [', '.join(SAMPLES), PURPOSE, 'granted'], cells

re78_nsw = {
  sample: outcomes.filter(pl.col('sample').cast(pl.String).eq(sample)).get_column('re78').to_numpy()
  for sample in DW_SIZES
}
assert {sample: v.size for sample, v in re78_nsw.items()} == DW_SIZES
raw_diff = float(re78_nsw['treated'].mean() - re78_nsw['control'].mean())
raw_se = math.sqrt(
  re78_nsw['treated'].var(ddof=1) / re78_nsw['treated'].size
  + re78_nsw['control'].var(ddof=1) / re78_nsw['control'].size
)
print(f'raw difference in means, 445 men: {raw_diff:.2f} (SE {raw_se:.2f})')
assert round(raw_diff) == DW_EXPERIMENTAL, raw_diff

y = outcome_vector(
  frame, outcomes.select('sample', 'row', pl.col('re78').truediv(EARNINGS_SCALE).alias('y'))
)
assert np.isfinite(y).all()


# %% [markdown]
# ## A2, A6, the benchmark and the bias on R_N

# %%
stat = a2_a6_stat(basis, basis_d, y, re75)
point = stat(groups)
lalonde_schema = pl.read_parquet_schema(RESULTS / LALONDE_BOOT_FILE)
assert ['rep', *point] == list(lalonde_schema), list(point)
start = time.perf_counter()
boot = stratified_bootstrap(groups, stat, N_BOOT, seed=SEED)
print(f'{N_BOOT} replicates in {time.perf_counter() - start:.1f} s')
assert boot.schema == lalonde_schema, boot.schema
columns = ['bench', 'att_A2', 'b_A2', 'att_A6', 'b_A6']
summary = summarize_boot(point, boot, columns)
dollars = summary.with_columns(
  pl.col('point', 'lo90', 'hi90', 'lo95', 'hi95', 'boot_sd').mul(EARNINGS_SCALE)
)
print(dollars)
failed = {name: int(boot.get_column(f'fail_{name}').sum()) for name in ('A2', 'A6')}
verdicts = []
for name in ('A2', 'A6'):
  row = summary.filter(pl.col('column').eq(f'b_{name}')).row(0, named=True)
  if failed[name] > MAX_FAILED:
    verdict = f'withheld: {failed[name]} failed replicates (plan 2, G10)'
  else:
    verdict = ', '.join(bias_verdict((row['lo95'], row['hi95']), (row['lo90'], row['hi90'])))
  verdicts.append({'arm': name, 'failed replicates': failed[name], 'verdict': verdict})
verdicts = pl.DataFrame(verdicts)
print(verdicts)

processed_after = processed_digests()
assert processed_after == processed_before, 'a processed parquet file changed or appeared'
assert sha256_file(region_path) == region_digest, REGION_FILE

# %% [markdown]
# ## dw_no74.md

# %%
boot.write_parquet(RESULTS / BOOT_FILE)
failure_names = ', '.join(f'`{error.__name__}`' for error in FAILURES)
text = [
  '# The Dehejia–Wahba subsample without the 1974 terms (after G5, *exploratory*)',
  '',
  f'Written by `notebooks/nsw_11_dw_no74.py` on {date.today().isoformat()}. This run came after '
  'Lowell signed off G5, on a design he approved at the plan review on 2026-12-07 (plan 3, D1 '
  'and D2). It is logged in `DEVIATIONS.md` ("After G5"). It is the third cell of the 2×2 sample '
  'decomposition of `specs/completed/nsw-benchmark.md` requirement 22. Every number here is '
  '*exploratory*. Its population is R_N: the men of the DW subsample (185 treated men, 260 '
  'controls) and of CPS-SSA-1 that the trim without the 1974 terms retains. R_N is not R and not '
  'R_L, so no number here is compared with a number from R or R_L by subtraction.',
  '',
  f'- Command: `{COMMAND}`, run from the head `{head_sha()}`.',
  '- Raw files: `data/raw/nsw/`, SHA-256 '
  + ', '.join(f'`{n}` `{sums_dw[n]}`' for n in raw_names)
  + ', each equal to `SHA256SUMS`.',
  f'- Outcome load: one call of `nsw.load_outcomes` for `{", ".join(SAMPLES)}`, with one '
  f'`granted` row in `ACCESS_LOG.md`, purpose `{PURPOSE}`.',
  f'- Check before the arms: the raw difference in mean RE78 between all 185 treated men and all '
  f'260 controls is ${raw_diff:,.2f} (SE ${raw_se:,.2f}, unequal variances). It rounds to the DW '
  f'experimental difference, ${DW_EXPERIMENTAL:,} (`scripts/nsw_g0_reproduce.py:67`, passed at '
  'G0 per `reports/nsw/DATA_AUDIT.md:92`): pass.',
  '- Basis: phi without the re74 terms: `'
  + ', '.join(NO74_PHI)
  + '`. phi_D for A6: `'
  + ', '.join(NO74_PHI_D)
  + '`. BART covariates: `'
  + ', '.join(NO74_BART)
  + '`.',
  f'- Region R_N: c = {C}, q = {Q}, first seed {BART_SEEDS[0]}. File `{REGION_FILE}`, SHA-256 '
  f'`{region_digest}`. The frozen and earlier region files were not used or rewritten: the '
  f'{len(processed_before)} other files in `data/processed/nsw/` have the same SHA-256 after the '
  'run as before the BART fit.',
  f'- Bootstrap: {N_BOOT} stratified replicates, seed {SEED}. A replicate in which an arm raises '
  f'{failure_names} counts as failed for that arm, as in the R_L run. The frozen R run did not '
  'count `LinAlgError`.',
  '- Packages: '
  + ', '.join(f'{p} {version(p)}' for p in ('bartz', 'jax', 'numpy', 'polars', 'scipy'))
  + '.',
  '',
  'Labels: counts are *closed form*. Means, estimates, intervals, weights and balance are '
  '*estimate*s, and *exploratory*. c, q, δ and the seeds are *assumption*s (fixed by the freeze '
  'for CPS-SSA-1 and reused here).',
  '',
  '## Covariate means in the files',
  '',
  *md_table(means_full),
  '',
  '## Region R_N',
  '',
  *md_table(
    pl.DataFrame(
      [
        {'group': g, 'in the files': sizes_full[s], 'retained': sizes[g]}
        for g, s in (('treated', 'treated'), ('control', 'control'), ('comparison', 'cps'))
      ]
    )
  ),
  '',
  'Seed stability (freeze §5.5: more than 5 NSW men changing status doubles ndpost and nskip '
  f'once). Flagged: {stability_flag}.',
  '',
  *md_table(pl.DataFrame(RUN_LOG)),
  '',
  *md_table(
    pl.DataFrame(
      [
        {
          k2: (', '.join(v) if isinstance(v, (list, tuple)) else v)
          for k2, v in s.items()
          if k2 in ('seed', 'ndpost', 'nskip', 'chains', 'seconds')
        }
        for s in SETTINGS
      ]
    )
  ),
  '',
  '## Weights and balance on R_N (no outcome)',
  '',
  *md_table(weights),
  '',
  'Standardized differences, treated minus comparison, over the pooled SD.',
  '',
  *md_table(balance),
  '',
  '## Benchmark, estimates and bias on R_N (dollars)',
  '',
  '`bench` is the retained treated mean minus the retained control mean. `att_A6` is the '
  'treated mean of RE78 − RE75 minus the A6 weighted comparison mean of the same. '
  '`b_<arm>` = `att_<arm>` − `bench`, in each replicate.',
  '',
  *md_table(dollars),
  '',
  f'## Verdicts (spec §8.2, δ = ${DELTA * EARNINGS_SCALE:,.0f})',
  '',
  *md_table(verdicts),
  '',
]
(RESULTS / REPORT_FILE).write_text('\n'.join(text))
print('wrote', RESULTS / REPORT_FILE)
