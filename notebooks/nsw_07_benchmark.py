# %% [markdown]
# # Benchmark, bias estimand and verdicts on R, gate G5 (spec §8.3 step 6)
#
# This is the unblinding step. It is the first notebook that reads the experimental controls'
# 1978 earnings. The first code cell checks that `reports/nsw/BLINDED_STATEMENT.md` is on
# `refs/heads/main` (plan D1; Task 8, Step 5) and stops unless it is.
#
# Every outcome load goes through `realdata.outcomes_thousands`, in exactly two calls, both with
# `allow_control=True`:
#
# 1. `('control',)`, purpose `G5 step 6 RE78 audit`: the controls' zero counts and ceiling check
#    on the full control sample (plan D2, plan 1 F7).
# 2. `('treated', 'control', 'cps')`, purpose `G5 step 6 benchmark`: the outcomes of the
#    benchmark, the bias and A5's refit.
#
# Order of the cells: the gate, then everything that needs no outcome (digests, region R, the
# retained men, step 3's replicates, the point A2 odds). The two loads come next, and the
# notebook checks `reports/nsw/ACCESS_LOG.md` right after them. Then:
#
# - the step-6 statistic (`arm_stat(..., with_benchmark=True)`) on the full groups and on 2,000
#   stratified replicates, seed 20261209 (freeze §6.2);
# - the reproduction assert against `boot_r_cps_step3.parquet` (plan Review Focus 2): the same
#   `fingerprint` in every replicate, and every `cm_` and `att_` column with the same NaN pattern
#   and equal within 1e-10;
# - G10: more than 20 failed A2 or A6 replicates stops the run;
# - verdicts for A2 and A6 only (spec §8.2; freeze §2), with δ = $3,400;
# - Λ_b on the point A2 odds (plan G7);
# - A5 against the benchmark: the two-part model that G4 selected is refitted with G4's data,
#   priors, sampler settings and seeds, and its control-mean summary must reproduce `a5.md`.
#
# No file is written until the checks have passed. A failed A5 reproduction does not stop the
# run: it withholds the A5 line and records both sets of numbers.
#
# The notebook prints only summaries: means, counts, intervals and verdicts. It never prints an
# outcome frame. Estimators work in $1,000s; the tables print dollars.
#
# Outputs, in `reports/nsw/results/`: `benchmark.md` and `boot_r_cps_step6.parquet` (new), and
# sections appended to `re78_audit.md` and `sensitivity.md`.
#
# Run: `uv run python notebooks/nsw_07_benchmark.py` (bootstrap about 1 minute, NUTS about half
# a minute).
#
# Dry run: `NSW_DRY_RUN=1 uv run python notebooks/nsw_07_benchmark.py`. It calls no outcome
# loader and adds no log row. It uses synthetic outcomes, 40 replicates and a short sampler, it
# prints the checks instead of stopping on them, and it writes only to the git-ignored
# `.sdd/2-nsw-benchmark-spec/dry_run_07/`. It exists to test the code, never the numbers.

# %%
import hashlib
import math
import os
import subprocess
import sys
import time
from datetime import date
from importlib.metadata import version
from pathlib import Path

import jax
import numpy as np
import polars as pl

from nsw_causal import arms
from nsw_causal.a5 import a5_control_mean, fit_a5
from nsw_causal.audit import ceiling_mass, zero_counts
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.design import A5_PRIORS, CONFIG
from nsw_causal.nsw import (
  ACCESS_LOG,
  BLINDED_STATEMENT,
  FILES,
  RAW_DIR,
  REPO_ROOT,
  SAMPLES,
  load_covariates,
)
from nsw_causal.realdata import (
  ARMS_BOOT,
  EARNINGS_SCALE,
  REGION_DIGESTS,
  arm_stat,
  bootstrap_groups,
  load_region,
  outcome_vector,
  outcomes_thousands,
  retained_frame,
  summarize_boot,
)
from nsw_causal.sensitivity import lambda_b, msm_bounds
from nsw_causal.verdicts import DELTA, bias_verdict

GATE_ROOT = Path(__file__).resolve().parents[1]
GATE_FILE = 'reports/nsw/BLINDED_STATEMENT.md'
gate = subprocess.run(
  ['git', '-C', str(GATE_ROOT), 'cat-file', '-e', f'refs/heads/main:{GATE_FILE}'],
  capture_output=True,
  text=True,
)
if gate.returncode != 0:
  sys.exit(f'BLOCKED: {GATE_FILE} is not on refs/heads/main (plan D1). No outcome was loaded.')
print('statement-on-main')
assert GATE_FILE == BLINDED_STATEMENT and GATE_ROOT == REPO_ROOT.resolve(), (GATE_ROOT, REPO_ROOT)

DRY_RUN = os.environ.get('NSW_DRY_RUN') == '1'
COVARIATE_SAMPLES = ('treated', 'control', 'cps')
REGION_FILE = 'region_cps.parquet'
AUDIT_LOAD = (('control',), 'G5 step 6 RE78 audit')
BENCHMARK_LOAD = (('treated', 'control', 'cps'), 'G5 step 6 benchmark')
EXPECTED_SIZES = {'treated': 154, 'control': 204, 'comparison': 3979}  # freeze §5.3, R
N_BOOT = 40 if DRY_RUN else 2000  # freeze §6.2
SEED = 20261209  # freeze §6.2
MAX_FAILED = 20  # plan G10
REPLICATE_ATOL = 1e-10  # plan Review Focus 2
TOL = 1e-3  # plan G7
CAP = 96.0  # plan G7
VERDICT_ARMS = ('A2', 'A6')  # freeze §2
# A5: the two-part model G4 selected (`a5.md`, switch rule fired), with freeze §3.2 and §6.2.
NUM_WARMUP = 200 if DRY_RUN else 1000
NUM_SAMPLES = 200 if DRY_RUN else 1000
NUM_CHAINS = 1 if DRY_RUN else 4
SEED_FIT_TWO_PART = 20261213
SEED_CM_TWO_PART = 20261214
A5_ROW = 'control mean, E[Y(0) given S = 1]'
A5_STATS = ('mean', 'median', 'sd', 'lo90', 'hi90', 'lo95', 'hi95')
LEVELS = (0.90, 0.95)
DRY_SEED = 0
COMMAND = 'uv run python notebooks/nsw_07_benchmark.py'

RESULTS = REPO_ROOT / 'reports/nsw/results'
OUT = REPO_ROOT / '.sdd/2-nsw-benchmark-spec/dry_run_07' if DRY_RUN else RESULTS
STEP3_FILE = RESULTS / 'boot_r_cps_step3.parquet'
ESTIMATES_FILE = RESULTS / 'estimates.md'
A5_FILE = RESULTS / 'a5.md'
log_path = REPO_ROOT / ACCESS_LOG
log_before = log_path.read_bytes()
log_lines_before = log_before.decode().splitlines()
granted_before = sum('granted' in line for line in log_lines_before)
print('dry run:', DRY_RUN, '| ACCESS_LOG.md granted rows before the run:', granted_before)

ARM_LABELS = {
  'A0': 'unweighted comparison mean',
  'A1': 'linear outcome model on phi',
  'A2': 'odds weights on phi (primary arm)',
  'A3': 'entropy-balancing calibration weights on phi',
  'A4': 'augmented: A1 plus A2-weighted A1 residuals',
  'A5': 'posterior standardization, two-part model',
  'A6': 'conditional DiD: A2 odds weights on phi_D, outcome RE78 - RE75',
}

pl.Config.set_tbl_rows(-1)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_width_chars(160)


def stop(message: str) -> None:
  """A hard stop (report BLOCKED). The dry run prints it and goes on."""
  if DRY_RUN:
    print(f'DRY RUN: a real run would stop here: {message}')
    return
  sys.exit(f'BLOCKED: {message}')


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


REPORTS: dict[str, list[str]] = {'benchmark.md': [], 're78_audit.md': [], 'sensitivity.md': []}


def emit(
  report: str, title: str, body: pl.DataFrame | str, note: str | None = None, level: int = 2
) -> None:
  """Print a table or text and add it to one report, held in memory until the end."""
  print(f'\n== {title}')
  if note:
    print(note)
  print(body)
  lines = REPORTS[report]
  lines.extend([f'{"#" * level} {title}', ''])
  if note:
    lines.extend([note, ''])
  lines.extend(md_table(body) if isinstance(body, pl.DataFrame) else [body])
  lines.append('')


def check_new_log_rows() -> list[str]:
  """The two rows this notebook may add: each `granted`, with the exact samples and purpose."""
  if DRY_RUN:
    print('DRY RUN: no outcome loader was called; the log check is skipped')
    return []
  log_after = log_path.read_bytes()
  assert log_after.startswith(log_before), 'ACCESS_LOG.md: an existing row changed'
  new_lines = log_after.decode().splitlines()[len(log_lines_before) :]
  assert len(new_lines) == 2, f'expected 2 new ACCESS_LOG rows, found {len(new_lines)}'
  for line, (samples, purpose) in zip(new_lines, (AUDIT_LOAD, BENCHMARK_LOAD), strict=True):
    cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
    assert cells[1] == ', '.join(samples), cells
    assert cells[2] == purpose, cells
    assert cells[3] == 'granted', cells
  return new_lines


def synthetic_outcomes(
  samples: tuple[str, ...], purpose: str, *, allow_control: bool = False
) -> pl.DataFrame:
  """Dry run only: made-up `sample, row, y` (in $1,000s, about a quarter zeros). No file read."""
  rng = np.random.default_rng(DRY_SEED + len(samples))
  rows = covariates.filter(pl.col('sample').cast(pl.String).is_in(list(samples)))
  n = rows.height
  y = np.where(rng.random(n) < 0.25, 0.0, rng.gamma(2.0, 3.0, n))
  return rows.select('sample', 'row').with_columns(pl.Series('y', y))


load_outcomes_thousands = synthetic_outcomes if DRY_RUN else outcomes_thousands


def table_after(path: Path, heading: str, first_cell: str) -> list[str]:
  """The cells of the first table row starting with `first_cell` after the line `heading`."""
  seen = False
  for line in path.read_text().splitlines():
    seen = seen or line.strip() == heading
    cells = [cell.strip() for cell in line.strip().strip('|').split('|')]
    if seen and line.startswith('|') and cells[0] == first_cell:
      return cells
  raise ValueError(f'{path.name}: no row {first_cell!r} after {heading!r}')


def dollars(value: float) -> str:
  return f'{value * EARNINGS_SCALE:,.0f}'


# %% [markdown]
# ## Inputs that need no outcome
#
# Raw-file digests against `data/raw/nsw/SHA256SUMS`, region R through `load_region` and its
# freeze §5.4 digest, the retained men, step 3's replicates and the point A2 odds (as
# `nsw_06_sensitivity.py` computes them). bartz is not used here, but the A5 refit must run with
# `jax_enable_x64` off, as it did in G4.

# %%
assert not jax.config.jax_enable_x64, 'jax_enable_x64 is on; G4 fitted A5 with it off'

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
t, c, k = groups['treated'], groups['control'], groups['comparison']

step3 = pl.read_parquet(STEP3_FILE).sort('rep')
assert step3.height == 2000, step3.height
assert step3.get_column('rep').to_list() == list(range(2000))
step3_value_columns = [name for name in step3.columns if name.startswith(('cm_', 'att_'))]
assert len(step3_value_columns) == 2 * len(ARMS_BOOT), step3_value_columns

basis = phi(frame, CONFIG.phi_terms)
point_fit = arms.a2_odds(basis[t], basis[k], np.zeros(k.size))
point_odds = np.exp(basis[k] @ point_fit.info['beta'])
np.testing.assert_allclose(point_odds / point_odds.sum(), point_fit.weights, rtol=1e-12, atol=0)

estimates_att = {
  arm: float(table_after(ESTIMATES_FILE, '## ATT estimates by arm (dollars of RE78)', arm)[2])
  for arm in ARMS_BOOT
}
a5_cells = table_after(
  A5_FILE,
  '## Result: ATT and control mean of the selected model (dollars of RE78), no verdict',
  A5_ROW,
)
a5_expected = dict(zip(A5_STATS, a5_cells[1:], strict=True))
print('a5.md control-mean row:', a5_expected)

# %% [markdown]
# ## First outcome load: the controls' RE78 audit (plan D2, plan 1 F7)
#
# The full control sample, not the region. Only the two summary tables are printed.

# %%
audit_outcomes = load_outcomes_thousands(*AUDIT_LOAD, allow_control=True)
assert set(audit_outcomes.get_column('sample').cast(pl.String).unique()) == {'control'}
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
# ## Second outcome load: treated, controls and CPS men, then the log check

# %%
benchmark_outcomes = load_outcomes_thousands(*BENCHMARK_LOAD, allow_control=True)
new_log_rows = check_new_log_rows()
print('ACCESS_LOG rows added:', len(new_log_rows))
assert set(benchmark_outcomes.get_column('sample').cast(pl.String).unique()) == set(
  BENCHMARK_LOAD[0]
)
y = outcome_vector(frame, benchmark_outcomes)
del benchmark_outcomes
for key in ('treated', 'control', 'comparison'):
  assert np.isfinite(y[groups[key]]).all(), f'y is missing for some {key} men'

# %% [markdown]
# ## The step-6 statistic on the full groups
#
# `b_<arm>` = `att_<arm>` − `bench`. For A0 to A4 this is the retained control mean minus the
# arm's control mean (spec §8.2, the D3 identity). For A6 the arm's control mean is a mean of
# RE78 − RE75, so the identity reads `ybar_c` − (`cm_A6` + the treated mean of RE75). The
# notebook asserts both, and that the ATTs match `estimates.md` to its printed precision.

# %%
stat = arm_stat(frame, y, with_benchmark=True)
point = stat(groups)
failed_at_point = [arm for arm in ARMS_BOOT if point[f'fail_{arm}']]
if failed_at_point:
  stop(f'{failed_at_point} failed on the full groups, so there is no point estimate')
re75_t = float(frame.get_column('re75').to_numpy().astype(np.float64)[t].mean()) / EARNINGS_SCALE
assert abs(point['ybar_c'] - float(y[c].mean())) <= 1e-12
for arm in ARMS_BOOT:
  level = point[f'cm_{arm}'] + (re75_t if arm == 'A6' else 0.0)
  assert abs(point[f'b_{arm}'] - (point['ybar_c'] - level)) <= 1e-9, arm
  printed = estimates_att[arm]
  if f'{point[f"att_{arm}"] * EARNINGS_SCALE:.6g}' != fmt(printed) and not DRY_RUN:
    stop(f'the point ATT of {arm} is not the one in estimates.md ({printed})')
print('benchmark (in $1,000s):', point['bench'], 'adjusted:', point['bench_adj'])

# %% [markdown]
# ## Stratified bootstrap and the reproduction assert (plan Review Focus 2)

# %%
start = time.perf_counter()
draws = stratified_bootstrap(groups, stat, N_BOOT, seed=SEED).sort('rep')
seconds = time.perf_counter() - start
print(f'{N_BOOT} replicates in {seconds:.1f} s')

reference = step3.head(N_BOOT)
assert draws.get_column('rep').to_list() == reference.get_column('rep').to_list()
fingerprints_equal = bool(
  (
    draws.get_column('fingerprint').to_numpy() == reference.get_column('fingerprint').to_numpy()
  ).all()
)
print('fingerprints equal in every replicate:', fingerprints_equal)
if not fingerprints_equal:
  stop('the replicate fingerprints differ from step 3: the replicates drifted')

max_diff: dict[str, float] = {}
nan_pattern_equal: dict[str, bool] = {}
for name in step3_value_columns:
  now = draws.get_column(name).cast(pl.Float64).fill_null(math.nan).to_numpy()
  then = reference.get_column(name).cast(pl.Float64).fill_null(math.nan).to_numpy()
  nan_pattern_equal[name] = bool((np.isnan(now) == np.isnan(then)).all())
  both = ~np.isnan(now) & ~np.isnan(then)
  max_diff[name] = float(np.max(np.abs(now[both] - then[both]), initial=0.0))
group_max = {
  prefix: max(v for name, v in max_diff.items() if name.startswith(prefix))
  for prefix in ('cm_', 'att_')
}
print('max |step 6 - step 3| by column ($1,000s):', max_diff)
print('max by column group:', group_max)
if not all(nan_pattern_equal.values()):
  bad = sorted(name for name, same in nan_pattern_equal.items() if not same)
  stop(f'the NaN pattern differs from step 3 in {bad}')
if max(group_max.values()) > REPLICATE_ATOL:
  stop(
    f'values differ from step 3: max |diff| {group_max["cm_"]:.3g} over cm_ and '
    f'{group_max["att_"]:.3g} over att_ ($1,000s), limit {REPLICATE_ATOL:g}'
  )

failed = {arm: int(draws.get_column(f'fail_{arm}').sum()) for arm in ARMS_BOOT}
print('failed replicates by arm:', failed)
if failed['A2'] > MAX_FAILED or failed['A6'] > MAX_FAILED:
  stop(
    f'(G10) A2 failed in {failed["A2"]} and A6 in {failed["A6"]} of {N_BOOT} replicates; '
    f'the limit is {MAX_FAILED}'
  )

summary_columns = (
  ['ybar_t', 'ybar_c', 'bench', 'bench_adj']
  + [f'b_{arm}' for arm in ARMS_BOOT]
  + [f'att_{arm}' for arm in ARMS_BOOT]
)
summary = summarize_boot(point, draws, summary_columns)
rows = {row['column']: row for row in summary.iter_rows(named=True)}
for arm in ARMS_BOOT:
  assert rows[f'b_{arm}']['n_failed'] == failed[arm], arm

# %% [markdown]
# ## Verdicts (A2 and A6 only), the G9 check, and Λ_b

# %%
verdicts = {}
for arm in VERDICT_ARMS:
  row = rows[f'b_{arm}']
  verdicts[arm] = bias_verdict((row['lo95'], row['hi95']), (row['lo90'], row['hi90']), DELTA)
print('verdicts:', verdicts)

bench_sd = rows['bench']['boot_sd']
bench_gap = abs(point['bench_adj'] - point['bench'])
g9_flag = bench_gap > bench_sd
print(
  f'|bench_adj - bench| = {bench_gap:.4f}, bootstrap SD of bench = {bench_sd:.4f}, flag {g9_flag}'
)

nu_1 = msm_bounds(point_odds, y[k], 1.0)
assert abs(nu_1[0] - point['cm_A2']) <= 1e-10 and abs(nu_1[1] - point['cm_A2']) <= 1e-10, nu_1
lam_b = lambda_b(point_odds, y[k], point['ybar_c'], TOL, CAP)
lam_b_text = f'> {CAP:g}' if lam_b is None else f'{lam_b:.4f}'
nu_at_lam_b = None if lam_b is None else msm_bounds(point_odds, y[k], lam_b)
if nu_at_lam_b is not None:
  assert nu_at_lam_b[0] <= point['ybar_c'] <= nu_at_lam_b[1]
print('Λ_b:', lam_b_text, 'bounds there:', nu_at_lam_b)

# %% [markdown]
# ## A5 against the benchmark
#
# The two-part model that G4 selected (`a5.md`: the switch rule of freeze §3.3 fired), refitted
# with G4's data (all retained treated men's phi, all retained CPS men's phi and RE78), priors,
# sampler settings and seed 20261213, then `a5_control_mean` with seed 20261214. The switch rule
# is not rerun and N25 is not used: it entered only the switch. The refit's control-mean summary
# must equal `a5.md`'s row to its printed precision. If it does not, the A5 line is withheld.
# Each bias draw is `ybar_c` minus a control-mean draw, the sign of every arm's b̂.

# %%
assert np.all(y[k] >= 0.0)
start = time.perf_counter()
fit_two_part = fit_a5(
  basis[t],
  basis[k],
  y[k],
  A5_PRIORS,
  seed=SEED_FIT_TWO_PART,
  num_warmup=NUM_WARMUP,
  num_samples=NUM_SAMPLES,
  num_chains=NUM_CHAINS,
  model='two_part',
)
seconds_a5 = time.perf_counter() - start
print(f'two-part fit in {seconds_a5:.1f} s:', fit_two_part.diagnostics)
cm_draws = a5_control_mean(fit_two_part, int(t.size), SEED_CM_TWO_PART)


def summarize(name: str, draws_thousands: np.ndarray) -> dict:
  """As `nsw_05_a5.py`: posterior mean, median, SD and central 90% and 95% intervals, dollars."""
  values = np.asarray(draws_thousands, dtype=np.float64) * EARNINGS_SCALE
  row = {
    'quantity': name,
    'mean': float(values.mean()),
    'median': float(np.median(values)),
    'sd': float(values.std(ddof=1)),
  }
  for level in LEVELS:
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(values, [tail, 1.0 - tail])
    pct = round(level * 100)
    row |= {f'lo{pct}': float(lo), f'hi{pct}': float(hi)}
  return row


a5_refit = summarize(A5_ROW, cm_draws)
a5_compare = pl.DataFrame(
  {
    'statistic': list(A5_STATS),
    'a5.md (G4)': [a5_expected[s] for s in A5_STATS],
    'refit (G5)': [fmt(a5_refit[s]) for s in A5_STATS],
  }
).with_columns(pl.col('a5.md (G4)').eq(pl.col('refit (G5)')).alias('equal'))
a5_reproduced = bool(a5_compare.get_column('equal').all())
print(a5_compare)
print('A5 reproduced:', a5_reproduced)
a5_bias = summarize('b̂ of A5: ybar_c minus the control-mean draw', point['ybar_c'] - cm_draws)
print('A5 bias summary:', a5_bias if a5_reproduced else 'withheld')

# %% [markdown]
# ## Report tables

# %%
sha = head_sha()
packages = ', '.join(
  f'{p} {version(p)}' for p in ('numpyro', 'jax', 'arviz', 'numpy', 'polars', 'scipy')
)
digest_text = '; '.join(f'`{name}` `{digest}`' for name, digest in raw_digests.items())
load_text = '; '.join(
  f'`{", ".join(samples)}`, purpose `{purpose}`'
  for samples, purpose in (AUDIT_LOAD, BENCHMARK_LOAD)
)
DOLLAR_COLUMNS = ['point', 'lo90', 'hi90', 'lo95', 'hi95', 'boot_sd']
in_dollars = summary.with_columns(pl.col(DOLLAR_COLUMNS).mul(EARNINGS_SCALE))


def dollar_rows(names: dict[str, str]) -> pl.DataFrame:
  return (
    in_dollars.filter(pl.col('column').is_in(list(names)))
    .with_columns(pl.col('column').replace_strict(names, return_dtype=pl.String).alias('quantity'))
    .select('quantity', *DOLLAR_COLUMNS, 'n_failed')
  )


# %% [markdown]
# ### benchmark.md

# %%
REPORTS['benchmark.md'].extend(
  [
    '# Benchmark, bias and verdicts on R (spec §8.3 step 6)',
    '',
    f'Written by `notebooks/nsw_07_benchmark.py` on {date.today().isoformat()}. This is the '
    "unblinding step: the first read of the experimental controls' 1978 earnings. "
    '`reports/nsw/BLINDED_STATEMENT.md` was on `refs/heads/main` before the first load '
    '(plan D1).',
    '',
    f'- Command: `{COMMAND}`, run from the head `{sha}` (the notebook and these results are '
    'committed on top of it).',
    f'- Outcome loads, both with `allow_control=True`: {load_text}. Each added one `granted` row '
    'to `reports/nsw/ACCESS_LOG.md`. The notebook checked both rows before it wrote any file.',
    f'- Region: `{REGION_FILE}`, SHA-256 `{REGION_DIGESTS[REGION_FILE]}` (freeze §5.4). Retained '
    'men: ' + ', '.join(f'{n:,} {key}' for key, n in sizes.items()) + ' (freeze §5.3).',
    f'- Bootstrap: {N_BOOT} stratified replicates, seed {SEED}, group keys `treated`, `control` '
    'and `comparison` (freeze §6.2), every nuisance model refitted in each replicate. Seed and '
    'count are *assumption*s.',
    '- Benchmark (spec §8.2): the retained treated mean minus the unweighted mean of the '
    'retained experimental controls. Randomization within R makes it unbiased for the ATT on R.',
    "- Bias: b̂ = the arm's ATT minus the benchmark. For A0 to A4 that is the retained control "
    "mean minus the arm's estimated control mean (spec §8.2). A positive b̂ means the arm "
    'overstates the effect. Benchmark and every b̂ come from the same replicates, so each b̂ '
    'interval includes the sampling variance of the controls.',
    f"- δ = \\${DELTA * EARNINGS_SCALE:,.0f} (freeze §2), half of LaLonde's \\$6,800 cost per "
    'non-AFDC trainee.',
    f'- Packages: {packages}.',
    '- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): ' + digest_text + '.',
    f'- Run time: {seconds:.0f} s for the bootstrap, {seconds_a5:.0f} s for the A5 refit.',
    '- Replicates: `reports/nsw/results/boot_r_cps_step6.parquet` holds one row per replicate. '
    'It has the columns of `boot_r_cps_step3.parquet` plus `ybar_c`, `bench`, `bench_adj` and '
    '`b_<arm>`, all in \\$1,000s.',
    '',
    'Labels: the benchmark, the bias estimates, their intervals and the Λ_b value are '
    '*estimate*s. The verdict rules, δ, the seed and the replicate count are *assumption*s '
    '(spec §8.2, freeze §2 and §6.2). The digests are *closed form*. All dollars are 1982 '
    'dollars of RE78.',
    '',
  ]
)
emit(
  'benchmark.md',
  'Benchmark (dollars of RE78)',
  dollar_rows(
    {
      'ybar_t': 'retained treated mean',
      'ybar_c': 'retained control mean',
      'bench': 'benchmark, treated mean minus control mean',
      'bench_adj': 'regression-adjusted benchmark (check only)',
    }
  ),
  note=(
    '*estimate*. `point` is the statistic on the full groups. `lo90`/`hi90` and `lo95`/`hi95` '
    'are percentile intervals over the replicates, `boot_sd` the bootstrap SD (ddof 1), and '
    '`n_failed` the count of replicates with no value. The regression-adjusted benchmark is the '
    'coefficient on A in least squares of RE78 on [1, A, phi] among the retained NSW men '
    '(plan G9). It is a check only: verdicts use the unadjusted benchmark (freeze §2).'
  ),
)
emit(
  'benchmark.md',
  'Check of the regression-adjusted benchmark (plan G9)',
  pl.DataFrame(
    {
      'quantity': [
        '|bench_adj - bench|, dollars',
        'bootstrap SD of bench, dollars',
        'flag: the gap exceeds the SD',
      ],
      'value': [dollars(bench_gap), dollars(bench_sd), 'yes' if g9_flag else 'no'],
    }
  ),
  note=(
    '*estimate*. Freeze §2: the report says so if the two benchmarks differ by more than the '
    "unadjusted benchmark's standard error, taken here as its bootstrap SD. "
    + ('They do. The verdicts still use the unadjusted benchmark.' if g9_flag else 'They do not.')
  ),
)
b_table = (
  in_dollars.filter(pl.col('column').str.starts_with('b_'))
  .with_columns(pl.col('column').str.strip_prefix('b_').alias('arm'))
  .with_columns(pl.col('arm').replace_strict(ARM_LABELS, return_dtype=pl.String).alias('what'))
  .select('arm', 'what', *DOLLAR_COLUMNS, 'n_failed')
)
emit(
  'benchmark.md',
  'Bias b̂ by arm (dollars of RE78)',
  b_table,
  note=(
    "*estimate*. b̂ = the arm's ATT minus the benchmark, in the same replicate. For A6 the ATT "
    'is in RE78 − RE75, and b̂ = the retained control mean of RE78 minus (the A6 weighted '
    'comparison mean of RE78 − RE75 plus the treated mean of RE75). Intervals as above. A0, A1, '
    'A3 and A4 get no verdict (spec §8.2): they are reported with their estimates and '
    'intervals only.'
  ),
)
verdict_rows = []
for arm in VERDICT_ARMS:
  row = rows[f'b_{arm}']
  verdict_rows.append(
    {
      'arm': arm,
      'b_hat': dollars(row['point']),
      '95% interval': f'[{dollars(row["lo95"])}, {dollars(row["hi95"])}]',
      '90% interval': f'[{dollars(row["lo90"])}, {dollars(row["hi90"])}]',
      'n_failed': str(row['n_failed']),
      '95% excludes 0': 'yes' if row['lo95'] > 0 or row['hi95'] < 0 else 'no',
      '90% inside [-δ, δ]': 'yes' if -DELTA <= row['lo90'] and row['hi90'] <= DELTA else 'no',
      'verdict': ' and '.join(verdicts[arm]),
    }
  )
emit(
  'benchmark.md',
  'Verdicts: A2 and A6 only (spec §8.2; freeze §2)',
  pl.DataFrame(verdict_rows),
  note=(
    '*estimate* for b̂ and its intervals; the rules are *assumption*s. Spec §8.2 with δ = '
    f'\\${DELTA * EARNINGS_SCALE:,.0f}: "inconsistent" when the 95% interval excludes zero, '
    '"agrees within δ" when the 90% interval lies inside [−δ, δ] (endpoints included, plan '
    'G8), and "inconclusive" when neither holds. Both of the first two can hold: a bias that '
    'is detectable and smaller than δ. Dollars are rounded to the nearest dollar here; the '
    'verdicts use the unrounded values. **No multiplicity correction is applied** (spec §8.2): '
    'the two verdicts answer two different pre-registered questions, one for each identifying '
    'assumption (no unmeasured confounding for A2, conditional parallel trends for A6). The '
    'other arms get no verdict, so there is no family of tests to correct.'
  ),
)
if a5_reproduced:
  a5_line = pl.DataFrame([a5_bias])
  a5_note = (
    '*estimate*, **no verdict** (spec §8.2). From the two-part model that G4 selected '
    f'(`a5.md`), refitted here: seed {SEED_FIT_TWO_PART}, control-mean seed {SEED_CM_TWO_PART}, '
    f'{cm_draws.size:,} posterior draws. Each draw is the retained control mean '
    f'(\\${point["ybar_c"] * EARNINGS_SCALE:,.2f}, held fixed) minus one posterior draw of the '
    "control mean E[Y(0) | S = 1] (`a5_control_mean`). It has the sign of every arm's b̂. "
    "`mean` is the point estimate. The interval omits the controls' sampling variance, because "
    "the controls' mean is held fixed, and it is a posterior interval, not a stratified "
    'bootstrap interval. It is not on the footing of the other rows, which is why A5 gets no '
    'verdict. The A5 ATT (`a5_att`, *exploratory* since L7) is not used.'
  )
else:
  a5_line = 'Withheld: the refit did not reproduce `a5.md` (table below).'
  a5_note = '*estimate*. **No verdict** (spec §8.2).'
emit('benchmark.md', 'A5 against the benchmark: no verdict', a5_line, note=a5_note)
emit(
  'benchmark.md',
  'A5 reproduction check',
  a5_compare,
  note=(
    "*estimate*. The refit's control-mean summary against `a5.md`'s row "
    f'"{A5_ROW}", both at six significant digits, in dollars. '
    + ('Every statistic matches.' if a5_reproduced else 'They differ, so the A5 line is withheld.')
  ),
  level=3,
)
emit(
  'benchmark.md',
  'Reproduction of step 3 (plan Review Focus 2)',
  pl.DataFrame(
    {
      'column': list(max_diff),
      'same NaN pattern': [nan_pattern_equal[name] for name in max_diff],
      'max abs diff ($1,000s)': list(max_diff.values()),
    }
  ),
  note=(
    f'*estimate*. Every replicate of this run has the `fingerprint` (crc32 of the drawn indices) '
    f'of the same replicate in `boot_r_cps_step3.parquet`: {fingerprints_equal}. Each `cm_` and '
    f'`att_` column has the same NaN pattern and agrees within {REPLICATE_ATOL:g}. Largest '
    f'difference over the `cm_` columns: {group_max["cm_"]:.3g}; over the `att_` columns: '
    f'{group_max["att_"]:.3g}.'
  ),
)
emit(
  'benchmark.md',
  'Failed replicates (plan G10)',
  pl.DataFrame(
    {
      'arm': list(ARMS_BOOT),
      'n_boot': [N_BOOT] * len(ARMS_BOOT),
      'n_failed': [failed[arm] for arm in ARMS_BOOT],
      'limit': [MAX_FAILED if arm in VERDICT_ARMS else None for arm in ARMS_BOOT],
    }
  ),
  note='*estimate*. More than the limit for A2 or A6 would have stopped the run before this file.',
)
emit(
  'benchmark.md',
  'ATT by arm in this run (dollars of RE78)',
  dollar_rows({f'att_{arm}': f'{arm}: {ARM_LABELS[arm]}' for arm in ARMS_BOOT}),
  note=(
    '*estimate*. The same values as `estimates.md` (the notebook asserts the point values to '
    'its printed precision), shown so that b̂ = ATT − benchmark can be read off.'
  ),
)

# %% [markdown]
# ### re78_audit.md: the controls (appended)

# %%
REPORTS['re78_audit.md'].extend(
  [
    '## Step 6: the experimental controls (plan D2)',
    '',
    f'Appended by `notebooks/nsw_07_benchmark.py` on {date.today().isoformat()}, run from the '
    f'head `{sha}`. Command: `{COMMAND}`. Outcome load: `{", ".join(AUDIT_LOAD[0])}`, purpose '
    f'`{AUDIT_LOAD[1]}`, with `allow_control=True`, after `BLINDED_STATEMENT.md` was on '
    '`refs/heads/main`. The load added one `granted` row to `reports/nsw/ACCESS_LOG.md`. It '
    'covers the full control sample (not the region), with the functions and units above.',
    '',
  ]
)
emit(
  're78_audit.md',
  'Zeros in RE78, controls',
  audit_zeros,
  note='*estimate*. Columns as in the table above.',
  level=3,
)
emit(
  're78_audit.md',
  'Ceiling check on RE78, controls (dollars)',
  audit_ceiling,
  note='*estimate*. Columns as in the table above. One man at the maximum is no ceiling.',
  level=3,
)

# %% [markdown]
# ### sensitivity.md: Λ_b (appended)

# %%
REPORTS['sensitivity.md'].extend(
  [
    '## Λ_b after unblinding (spec §8.3 step 6)',
    '',
    f'Appended by `notebooks/nsw_07_benchmark.py` on {date.today().isoformat()}, run from the '
    f'head `{sha}`. Command: `{COMMAND}`. The section "Λ_b" above was written before the '
    'unblinding and is left as it was.',
    '',
  ]
)
emit(
  'sensitivity.md',
  'Λ_b',
  pl.DataFrame(
    {
      'quantity': [
        'retained control mean ybar_c, dollars',
        'A2 point control mean (Λ = 1), dollars',
        'Λ_b',
        'nu_minus at Λ_b, dollars',
        'nu_plus at Λ_b, dollars',
      ],
      'value': [
        f'{point["ybar_c"] * EARNINGS_SCALE:.6g}',
        f'{point["cm_A2"] * EARNINGS_SCALE:.6g}',
        lam_b_text,
        '' if nu_at_lam_b is None else f'{nu_at_lam_b[0] * EARNINGS_SCALE:.6g}',
        '' if nu_at_lam_b is None else f'{nu_at_lam_b[1] * EARNINGS_SCALE:.6g}',
      ],
    }
  ),
  note=(
    '*estimate*. Λ_b is the smallest Λ at which the point bounds [nu_minus, nu_plus] on the A2 '
    'control mean contain the retained experimental control mean (`sensitivity.lambda_b`). It '
    'uses the full-group A2 odds on phi, as computed in `nsw_06_sensitivity.py`, and the rules '
    f'of plan G7: 1 if the bounds at Λ = 1 already contain it, otherwise an upper bracket from '
    f'3 that doubles up to {CAP:g}, then bisection to {TOL:g}, reporting the bracket end where '
    'the bounds contain it. "> 96" would mean they still do not at Λ = 96. These are point '
    'bounds, with no sampling interval. The grid, cap and tolerance are *assumption*s.'
  ),
  level=3,
)

# %% [markdown]
# ## Save, and check the access log again
#
# Nothing is written before this cell. Each appended section must be new to its file.

# %%
check_new_log_rows()
OUT.mkdir(parents=True, exist_ok=True)
draws.write_parquet(OUT / 'boot_r_cps_step6.parquet')
print(f'saved {OUT / "boot_r_cps_step6.parquet"}')
(OUT / 'benchmark.md').write_text('\n'.join(REPORTS['benchmark.md']))
print(f'saved {OUT / "benchmark.md"}')
for name in ('re78_audit.md', 'sensitivity.md'):
  existing = (RESULTS / name).read_text()
  heading = REPORTS[name][0]
  assert heading not in existing.splitlines(), f'{name} already has the section {heading!r}'
  (OUT / name).write_text(existing.rstrip('\n') + '\n\n' + '\n'.join(REPORTS[name]))
  print(f'appended to {OUT / name}')

if not DRY_RUN:
  granted_after = sum('granted' in line for line in log_path.read_text().splitlines())
  assert granted_after == granted_before + 2, (granted_before, granted_after)
  print(f'ACCESS_LOG.md: granted rows {granted_before} -> {granted_after}')
