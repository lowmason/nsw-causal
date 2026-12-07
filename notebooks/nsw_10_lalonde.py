# %% [markdown]
# # LaLonde's full male sample with CPS-SSA-1 (after G5, exploratory)
#
# Spec §5.1 chose the Dehejia–Wahba subsample because the design needs two years of earnings.
# LaLonde's male sample (297 treated men, 425 controls) has a cleaner selection rule but no 1974
# earnings, and spec §10 lists it as a stretch item. Lowell approved this design on 2026-12-07
# (`DEVIATIONS.md`, "After G5"). Every result is *exploratory*.
#
# - Raw files: `data/raw/nsw_lalonde/nsw_treated.txt` and `nsw_control.txt` (Dehejia's NBER
#   page), checked against their own `SHA256SUMS`. Columns: treat, age, educ, black, hisp,
#   married, nodegree, re75, re78. They are never printed.
# - Comparison sample: CPS-SSA-1 through the project loader, with `re74` and `u74` dropped.
# - Region R_L: probit BART for NSW membership on the eight covariates without the re74 terms,
#   with the freeze's settings: seeds 20261207 and 20261208, 2000/2000 per chain, 4 chains,
#   c = 0.9, q = 0.5, and the stability rule (one doubling at most).
# - Arms: A2 (odds weights on phi without the re74 terms) and A6 (conditional DiD on RE78 −
#   RE75, odds weights on phi_D without the re74 terms, which leaves the demographic terms).
# - Benchmark on R_L: the retained treated mean minus the retained control mean. Bias b̂ = ATT −
#   benchmark in each of 2,000 stratified replicates, seed 20261209. Verdict by spec §8.2 with
#   δ = $3,400. If an arm fails in more than 20 replicates, no verdict is given (plan G10).
# - Check before the arms: the raw difference in means on all 722 men must round to Dehejia's
#   $886 (Dehejia 2005, *confirm*).
# - Outcome loads: CPS-SSA-1 through `nsw.load_outcomes` (one log row), and the two LaLonde
#   files read here, with one row written by `nsw.log_access` before they are read.
#
# Outputs: `data/processed/nsw/region_lalonde_cps.parquet`,
# `reports/nsw/results/lalonde.md` and `boot_r_lalonde.parquet`.
#
# Run: `uv run python notebooks/nsw_10_lalonde.py`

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
from nsw_causal.design import CONFIG, RE74_TERMS
from nsw_causal.realdata import (
  EARNINGS_SCALE,
  REGION_DIGESTS,
  bootstrap_groups,
  load_region,
  outcome_vector,
  retained_frame,
  summarize_boot,
)
from nsw_causal.simrun import ARM_FAILURES
from nsw_causal.trim import fit_membership_bart, region_stability, retained_region
from nsw_causal.verdicts import DELTA, bias_verdict

REPO_ROOT = nsw.REPO_ROOT
RAW_L = REPO_ROOT / 'data/raw/nsw_lalonde'
FILES_L = {'treated': 'nsw_treated.txt', 'control': 'nsw_control.txt'}
COLUMNS_L = ('treat', 'age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're75', 're78')
EXPECTED_ROWS = {'treated': 297, 'control': 425}
DEHEJIA_BENCHMARK = 886.0  # Dehejia (2005), LaLonde sample, dollars (*confirm*)
C = 0.9  # freeze §5.2, CPS-SSA-1
Q = 0.5
BART_SEEDS = (20261207, 20261208)
NDPOST = 2000
NSKIP = 2000
CHAINS = 4
MAX_CHANGED = 5
N_BOOT = 2000
SEED = 20261209
MAX_FAILED = 20  # plan G10
LEVELS = (0.90, 0.95)
# Exploratory only: also count a singular fit as a failed replicate (deferred item, plan 2).
FAILURES = (*ARM_FAILURES, np.linalg.LinAlgError)
PHI_L = tuple(t for t in CONFIG.phi_terms if t not in RE74_TERMS)
PHI_D_L = tuple(t for t in CONFIG.phi_d_terms if t not in RE74_TERMS)
BART_L = tuple(c for c in CONFIG.bart_covariates if c not in ('re74', 'u74'))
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
REGION_FILE = 'region_lalonde_cps.parquet'
BOOT_FILE = 'boot_r_lalonde.parquet'
RESULTS = REPO_ROOT / 'reports/nsw/results'
PROCESSED = REPO_ROOT / 'data/processed/nsw'
COMMAND = 'uv run python notebooks/nsw_10_lalonde.py'
LOG_SAMPLES_L = ('lalonde treated', 'lalonde control')
PURPOSE = 'post-G5 exploratory LaLonde sample'
assert REGION_FILE not in REGION_DIGESTS, 'frozen file name'
assert not {'re74', 're74_2', 'u74'} & set(PHI_L + PHI_D_L + BART_L)

log_path = REPO_ROOT / nsw.ACCESS_LOG
log_before = log_path.read_bytes()
log_lines_before = log_before.decode().splitlines()

pl.Config.set_tbl_rows(-1)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_width_chars(160)


def sha256_file(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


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


def read_lalonde(sample: str) -> np.ndarray:
  values = np.loadtxt(RAW_L / FILES_L[sample], ndmin=2)
  assert values.shape == (EXPECTED_ROWS[sample], len(COLUMNS_L)), values.shape
  return values


def lalonde_covariates(sample: str, values: np.ndarray) -> pl.DataFrame:
  """The project's covariate schema without re74 and u74. re78 (the last column) is not kept."""
  body = pl.DataFrame(values[:, :-1], schema=list(COLUMNS_L[:-1]), orient='row')
  return body.select(
    pl.lit(sample, dtype=nsw.SAMPLE_DTYPE).alias('sample'),
    pl.lit(1, dtype=pl.Int8).alias('s'),
    pl.col('treat').cast(pl.Int8).alias('a'),
    pl.col('age', 'educ'),
    pl.col('black', 'hisp', 'married', 'nodegree').cast(pl.Int8),
    pl.col('re75'),
    pl.col('re75').eq(0).cast(pl.Int8).alias('u75'),
    pl.int_range(pl.len(), dtype=pl.UInt32).alias('row'),
  )


# %% [markdown]
# ## Checks that need no outcome: x64, digests, covariates

# %%
assert not jax.config.jax_enable_x64, 'jax_enable_x64 is on; bartz refuses to run'
sums_l = dict(reversed(line.split()) for line in (RAW_L / 'SHA256SUMS').read_text().splitlines())
for name in FILES_L.values():
  assert sha256_file(RAW_L / name) == sums_l[name], name
sums_dw = dict(
  reversed(line.split())
  for line in (REPO_ROOT / nsw.RAW_DIR / 'SHA256SUMS').read_text().splitlines()
)
cps_name = nsw.FILES['cps']
assert sha256_file(REPO_ROOT / nsw.RAW_DIR / cps_name) == sums_dw[cps_name], cps_name

raw_l = {sample: read_lalonde(sample) for sample in FILES_L}
assert (raw_l['treated'][:, 0] == 1).all() and (raw_l['control'][:, 0] == 0).all()
covariates = pl.concat(
  [
    lalonde_covariates('treated', raw_l['treated']),
    lalonde_covariates('control', raw_l['control']),
    nsw.load_covariates(('cps',)).select(FRAME_COLUMNS),
  ]
).sort('sample', 'row')
sizes_full = dict(
  covariates.group_by('sample')
  .len()
  .sort('sample')
  .select(pl.col('sample').cast(pl.String), 'len')
  .iter_rows()
)
print('men in the files:', sizes_full)
assert sizes_full == {'treated': 297, 'control': 425, 'cps': 15992}, sizes_full
means_full = (
  covariates.group_by('sample')
  .agg(pl.col('age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're75', 'u75').mean())
  .sort('sample')
)
print(means_full)

# %% [markdown]
# ## Region R_L (as `nsw_02_design.py`, without the re74 terms)

# %%
SETTINGS: list[dict] = []
RUN_LOG: list[dict] = []
ndpost, nskip = NDPOST, NSKIP
while True:
  fits, regions = [], []
  for seed in BART_SEEDS:
    start = time.perf_counter()
    fit = fit_membership_bart(covariates, BART_L, seed, ndpost=ndpost, nskip=nskip, chains=CHAINS)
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
    for group in ('treated', 'control', 'cps')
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
print('retained men in R_L:', sizes, '| region SHA-256', region_digest)
t, c, k = groups['treated'], groups['control'], groups['comparison']

basis = phi(frame, PHI_L)
basis_d = phi(frame, PHI_D_L)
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
    for col in BART_L
  ]
)
print(balance)

# %% [markdown]
# ## The outcome loads, the log check and the check against Dehejia's $886

# %%
cps_outcomes = nsw.load_outcomes(('cps',), PURPOSE)
nsw.log_access(REPO_ROOT, LOG_SAMPLES_L, PURPOSE, 'granted')
log_after = log_path.read_bytes()
assert log_after.startswith(log_before), 'ACCESS_LOG.md: an existing row changed'
new_rows = log_after.decode().splitlines()[len(log_lines_before) :]
assert len(new_rows) == 2, new_rows
for row, samples in zip(new_rows, (('cps',), LOG_SAMPLES_L), strict=True):
  cells = [cell.strip() for cell in row.strip().strip('|').split('|')]
  assert cells[1:4] == [', '.join(samples), PURPOSE, 'granted'], cells

re78_l = {sample: values[:, -1] for sample, values in raw_l.items()}
raw_diff = float(re78_l['treated'].mean() - re78_l['control'].mean())
raw_se = math.sqrt(
  re78_l['treated'].var(ddof=1) / re78_l['treated'].size
  + re78_l['control'].var(ddof=1) / re78_l['control'].size
)
print(f'raw difference in means, 722 men: {raw_diff:.2f} (SE {raw_se:.2f})')
assert round(raw_diff) == DEHEJIA_BENCHMARK, raw_diff

outcomes = pl.concat(
  [
    pl.DataFrame(
      {
        'sample': pl.Series([sample] * v.size, dtype=nsw.SAMPLE_DTYPE),
        'row': pl.int_range(v.size, dtype=pl.UInt32, eager=True),
        'y': v / EARNINGS_SCALE,
      }
    )
    for sample, v in re78_l.items()
  ]
  + [cps_outcomes.select('sample', 'row', pl.col('re78').truediv(EARNINGS_SCALE).alias('y'))]
)
y = outcome_vector(frame, outcomes)
assert np.isfinite(y).all()


# %% [markdown]
# ## A2, A6, the benchmark and the bias on R_L


# %%
def stat(draw: dict[str, np.ndarray]) -> dict[str, float]:
  dt, dc, dk = draw['treated'], draw['control'], draw['comparison']
  ybar_t = float(y[dt].mean())
  ybar_t_dy = float((y[dt] - re75[dt]).mean())
  bench = ybar_t - float(y[dc].mean())
  out = {'ybar_t': ybar_t, 'ybar_c': float(y[dc].mean()), 'bench': bench}
  for name in ('A2', 'A6'):
    try:
      if name == 'A2':
        cm = arms.a2_odds(basis[dt], basis[dk], y[dk]).control_mean
        att = ybar_t - cm
      else:
        cm = arms.a6_cdid(basis_d[dt], basis_d[dk], y[dk] - re75[dk]).control_mean
        att = ybar_t_dy - cm
      failed = 0.0
    except FAILURES:
      cm = att = math.nan
      failed = 1.0
    out |= {f'cm_{name}': cm, f'att_{name}': att, f'b_{name}': att - bench, f'fail_{name}': failed}
  return out


point = stat(groups)
start = time.perf_counter()
boot = stratified_bootstrap(groups, stat, N_BOOT, seed=SEED)
print(f'{N_BOOT} replicates in {time.perf_counter() - start:.1f} s')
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
    verdict = f'withheld: {failed[name]} failed replicates (plan G10)'
  else:
    verdict = ', '.join(bias_verdict((row['lo95'], row['hi95']), (row['lo90'], row['hi90'])))
  verdicts.append({'arm': name, 'failed replicates': failed[name], 'verdict': verdict})
verdicts = pl.DataFrame(verdicts)
print(verdicts)

# %% [markdown]
# ## lalonde.md

# %%
boot.write_parquet(RESULTS / BOOT_FILE)
text = [
  "# LaLonde's full male sample with CPS-SSA-1 (after G5, *exploratory*)",
  '',
  f'Written by `notebooks/nsw_10_lalonde.py` on {date.today().isoformat()}. This run came after '
  'Lowell signed off G5, on a design he approved on 2026-12-07. It is logged in '
  '`DEVIATIONS.md` ("After G5"). Every number here is *exploratory*. Its population, R_L, is '
  'not R or R_psid, so no number here is compared with a number from those regions.',
  '',
  f'- Command: `{COMMAND}`, run from the head `{head_sha()}`.',
  '- Raw files: `data/raw/nsw_lalonde/` from <https://users.nber.org/~rdehejia/data/>, SHA-256 '
  + ', '.join(f'`{n}` `{sums_l[n]}`' for n in FILES_L.values())
  + f'. CPS-SSA-1: `{cps_name}` `{sums_dw[cps_name]}`.',
  f'- Outcome loads: CPS-SSA-1 through `nsw.load_outcomes`, and the two LaLonde files, each with '
  f'one `granted` row in `ACCESS_LOG.md`, purpose `{PURPOSE}`.',
  '- Basis: phi without the re74 terms: `'
  + ', '.join(PHI_L)
  + '`. phi_D for A6: `'
  + ', '.join(PHI_D_L)
  + '`. BART covariates: `'
  + ', '.join(BART_L)
  + '`.',
  f'- Region R_L: c = {C}, q = {Q}, first seed {BART_SEEDS[0]}. File `{REGION_FILE}`, SHA-256 '
  f'`{region_digest}`. The frozen region files were not read or written.',
  f'- Bootstrap: {N_BOOT} stratified replicates, seed {SEED}. A replicate in which an arm raises '
  '`CalibrationError`, `LogisticConvergenceError` or `LinAlgError` counts as failed for that '
  'arm.',
  '- Packages: '
  + ', '.join(f'{p} {version(p)}' for p in ('bartz', 'jax', 'numpy', 'polars', 'scipy'))
  + '.',
  '',
  'Labels: counts are *closed form*. Means, estimates, intervals, weights and balance are '
  '*estimate*s, and *exploratory*. c, q, δ and the seeds are *assumption*s (fixed by the freeze '
  'for CPS-SSA-1 and reused here).',
  '',
  '## Check against Dehejia (2005)',
  '',
  f'The raw difference in mean RE78 between all 297 treated men and all 425 controls is '
  f'${raw_diff:,.2f} (SE ${raw_se:,.2f}, unequal variances). Dehejia (2005) gives $886 (SE '
  '472) for this sample (*confirm*). The point estimate rounds to $886: pass.',
  '',
  '## Covariate means in the files',
  '',
  *md_table(means_full),
  '',
  '## Region R_L',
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
  '## Weights and balance on R_L (no outcome)',
  '',
  *md_table(weights),
  '',
  'Standardized differences, treated minus comparison, over the pooled SD.',
  '',
  *md_table(balance),
  '',
  '## Benchmark, estimates and bias on R_L (dollars)',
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
(RESULTS / 'lalonde.md').write_text('\n'.join(text))
print('wrote', RESULTS / 'lalonde.md')
