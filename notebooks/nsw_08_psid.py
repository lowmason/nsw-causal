# %% [markdown]
# # PSID-1 through the frozen pipeline, gate G5 (spec §8.4; plan Task 11, D3)
#
# PSID-1 runs the whole frozen pipeline with only its threshold c changed, from 0.9 to 0.8
# (spec §8.4, freeze §1 and §9 item 3). It runs after the CPS-SSA-1 benchmark is open (spec §8.3
# step 6), so it is not blinded. Its regions are PSID-1's own: R_psid for the estimates, the
# benchmark and the bias, and R_P,psid for the placebo and the pre-trend check (same-population
# rule). No PSID-1 number is compared with a CPS-SSA-1 number as if they shared a population.
#
# Order of the cells:
#
# 1. The gate: `reports/nsw/BLINDED_STATEMENT.md` must be on `refs/heads/main` (as in
#    `nsw_07_benchmark.py`). `jax_enable_x64` must be off: bartz refuses it, and every BART fit
#    runs before NumPyro.
# 2. Regions (as `nsw_02_design.py`): BART seeds 20261207 and 20261208, 2000/2000, 4 chains,
#    c = 0.8, q = 0.5, and the freeze §5.5 stability rule (one doubling at most). The files are
#    written, hashed and read back through `load_region` with that digest. N25 comes from the
#    seed-20261207 fit of the last round (freeze §3.5).
# 3. Everything that needs no outcome: counts, stability, weight diagnostics, A3 drops,
#    standardized differences, the placebo and the pre-trend check on R_P,psid, the A2 point odds
#    and the calibration ratios.
# 4. The one outcome load, `outcomes_thousands(('treated', 'control', 'psid'), 'G5 PSID-1 run',
#    allow_control=True)`, then the log check: one new `granted` row.
# 5. `arm_stat(..., with_benchmark=True)` on R_psid: point values and 2,000 stratified
#    replicates, seed 20261209. Plan G10: if A2 or A6 fails in more than 20 replicates, the run
#    goes on but no verdict is written.
# 6. A5: the Normal baseline, the predictive check and the switch rule on N25, then the selected
#    model's control mean and ATT, with the freeze §6.2 seeds.
# 7. Sensitivity: CI_Lambda, Lambda*, Lambda_b and the calibration ratios, with the ledger
#    checks of ruling 3 (failed A2 refits counted, masked and matched to step 5).
#
# No file is written until every check has passed. The notebook prints only summaries, never an
# outcome frame. Estimators work in $1,000s; the report prints dollars.
#
# Outputs: `data/processed/nsw/region_psid.parquet`, `region_placebo_psid.parquet` and
# `near_treated_psid.parquet`; `reports/nsw/results/psid.md` and `boot_r_psid.parquet`.
#
# Run: `uv run python notebooks/nsw_08_psid.py`
#
# Dry run: `NSW_DRY_RUN=1 uv run python notebooks/nsw_08_psid.py`. It calls no outcome loader
# and adds no log row. Outcomes are synthetic; the BART fits and the 2,000 replicates are real,
# because every replicate failure depends on the covariates only. NUTS is short. It prints the
# hard stops instead of stopping, and writes only to the git-ignored
# `.sdd/2-nsw-benchmark-spec/dry_run_08/`. `NSW_DRY_ZERO` sets the synthetic share of zeros.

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
from nsw_causal.a5 import (
  A5_SWITCH_RULE,
  a5_att,
  a5_control_mean,
  fit_a5,
  predictive_check,
  switch_to_two_part,
)
from nsw_causal.arms import kish_ess, max_weight_share
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.design import A5_PRIORS, CONFIG
from nsw_causal.nsw import (
  ACCESS_LOG,
  BLINDED_STATEMENT,
  FILES,
  NSW_SAMPLES,
  RAW_DIR,
  REPO_ROOT,
  SAMPLES,
  load_covariates,
)
from nsw_causal.realdata import (
  ARMS_BOOT,
  EARNINGS_SCALE,
  PRETREND_TERMS,
  REGION_DIGESTS,
  arm_stat,
  bootstrap_groups,
  load_region,
  near_treated,
  outcome_vector,
  outcomes_thousands,
  placebo_stat,
  pretrend_stat,
  retained_frame,
  summarize_boot,
)
from nsw_causal.sensitivity import (
  GRID,
  REDUCED_TERMS,
  calibration_ratios,
  ci_lambda,
  collect_replicates,
  lambda_b,
  lambda_star,
  msm_bounds,
)
from nsw_causal.simrun import ARM_FAILURES
from nsw_causal.trim import (
  MembershipFit,
  Region,
  fit_membership_bart,
  region_stability,
  retained_region,
)
from nsw_causal.verdicts import DELTA, DELTA_P, bias_verdict, placebo_verdict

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
DRY_ZERO = float(os.environ.get('NSW_DRY_ZERO', '0.25'))
COVARIATE_SAMPLES = ('treated', 'control', 'psid')
COMPARISON = 'psid'
LOAD = (('treated', 'control', 'psid'), 'G5 PSID-1 run')
C = 0.8  # c for PSID-1 (freeze §1 table, memo section 4): the only change (spec §8.4)
Q = 0.5  # freeze §5.2
BART_SEEDS = (20261207, 20261208)  # freeze §5.1, §9 item 3
NDPOST = 2000  # freeze §5.1
NSKIP = 2000
CHAINS = 4
MAX_CHANGED = 5  # freeze §5.5: more NSW men changing status than this doubles once
N25_QUANTILE = 0.25  # freeze §3.5
N_BOOT = 2000  # freeze §6.2
SEED = 20261209  # freeze §6.2
MAX_FAILED = 20  # plan G10
REPLICATE_ATOL = 1e-10
NUM_WARMUP = 200 if DRY_RUN else 1000  # freeze §3.2
NUM_SAMPLES = 200 if DRY_RUN else 1000
NUM_CHAINS = 1 if DRY_RUN else 4
SEED_FIT = 20261210  # freeze §6.2
SEED_CM = 20261211
SEED_CHECK = 20261212
SEED_FIT_TWO_PART = 20261213
SEED_CM_TWO_PART = 20261214
LEVELS = (0.90, 0.95)
ALPHA = 0.05  # freeze §9 item 5
TOL = 1e-3  # plan G7
CAP = 96.0  # plan G7
R_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
VERDICT_ARMS = ('A2', 'A6')  # freeze §2
DRY_SEED = 0
COMMAND = 'uv run python notebooks/nsw_08_psid.py'

DRY_DIR = REPO_ROOT / '.sdd/2-nsw-benchmark-spec/dry_run_08'
PROCESSED = DRY_DIR if DRY_RUN else REPO_ROOT / 'data/processed/nsw'
RESULTS = DRY_DIR if DRY_RUN else REPO_ROOT / 'reports/nsw/results'
REGION_FILE = 'region_psid.parquet'
PLACEBO_REGION_FILE = 'region_placebo_psid.parquet'
N25_FILE = 'near_treated_psid.parquet'
BOOT_FILE = 'boot_r_psid.parquet'
REPORT_FILE = 'psid.md'
assert not {REGION_FILE, PLACEBO_REGION_FILE}.intersection(REGION_DIGESTS), 'frozen file name'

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
  'A6': 'conditional DiD: A2 odds weights on phi_D, outcome RE78 - RE75',
}
EARNINGS = ('re74', 're75')
PROFILE_R = ('age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 're75', 'u74', 'u75')
PROFILE_P = tuple(c for c in PROFILE_R if c not in ('re75', 'u75'))
DOLLAR_COLUMNS = ['point', 'lo90', 'hi90', 'lo95', 'hi95', 'boot_sd']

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


def sha256_file(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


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


SECTIONS: list[str] = []


def emit(title: str, body: pl.DataFrame | str, note: str | None = None, level: int = 2) -> None:
  """Print a table or text and add it to psid.md, held in memory until the end."""
  print(f'\n== {title}')
  if note:
    print(note)
  print(body)
  SECTIONS.extend([f'{"#" * level} {title}', ''])
  if note:
    SECTIONS.extend([note, ''])
  SECTIONS.extend(md_table(body) if isinstance(body, pl.DataFrame) else [body])
  SECTIONS.append('')


def dollars(value: float) -> str:
  return f'{value * EARNINGS_SCALE:,.0f}'


def check_new_log_rows() -> list[str]:
  """The one row this notebook may add: `granted`, with the exact samples and purpose."""
  if DRY_RUN:
    assert log_path.read_bytes() == log_before, 'DRY RUN: ACCESS_LOG.md changed'
    print('DRY RUN: no outcome loader was called; ACCESS_LOG.md is unchanged')
    return []
  log_after = log_path.read_bytes()
  assert log_after.startswith(log_before), 'ACCESS_LOG.md: an existing row changed'
  new_lines = log_after.decode().splitlines()[len(log_lines_before) :]
  assert len(new_lines) == 1, f'expected 1 new ACCESS_LOG row, found {len(new_lines)}'
  samples, purpose = LOAD
  cells = [cell.strip() for cell in new_lines[0].strip().strip('|').split('|')]
  assert cells[1] == ', '.join(samples), cells
  assert cells[2] == purpose, cells
  assert cells[3] == 'granted', cells
  return new_lines


def synthetic_outcomes(
  samples: tuple[str, ...], purpose: str, *, allow_control: bool = False
) -> pl.DataFrame:
  """Dry run only: made-up `sample, row, y` in $1,000s, a share DRY_ZERO of zeros. No file read."""
  rng = np.random.default_rng(DRY_SEED)
  rows = covariates.filter(pl.col('sample').cast(pl.String).is_in(list(samples)))
  n = rows.height
  y = np.where(rng.random(n) < DRY_ZERO, 0.0, rng.gamma(2.0, 3.0, n))
  return rows.select('sample', 'row').with_columns(pl.Series('y', y))


load_outcomes_thousands = synthetic_outcomes if DRY_RUN else outcomes_thousands

# %% [markdown]
# ## Checks that need no outcome: x64, raw-file digests, covariates
#
# The control file is hashed but its rows are not read here.

# %%
assert not jax.config.jax_enable_x64, 'jax_enable_x64 is on; bartz refuses to run'

sums = {
  name: digest
  for digest, name in (
    line.split() for line in (REPO_ROOT / RAW_DIR / 'SHA256SUMS').read_text().splitlines()
  )
}
raw_digests = {}
for sample in SAMPLES:
  name = FILES[sample]
  actual = sha256_file(REPO_ROOT / RAW_DIR / name)
  assert actual == sums[name], f'{name}: SHA-256 {actual} is not the recorded {sums[name]}'
  raw_digests[name] = actual

covariates = load_covariates(COVARIATE_SAMPLES)
full_sizes = {
  sample: n
  for sample, n in covariates.group_by('sample')
  .len()
  .sort('sample')
  .select(pl.col('sample').cast(pl.String), 'len')
  .iter_rows()
}
print('men in the files:', full_sizes)

# %% [markdown]
# ## Step 1: regions R_psid and R_P,psid (as `nsw_02_design.py`, with c = 0.8)
#
# Each region is fitted with both seeds. The stability rule counts only NSW men whose status
# changes between the two fits. If more than 5 do, ndpost and nskip are doubled once and both
# seeds are refitted. If more than 5 still differ, the run goes on with the doubled fit and the
# report flags it (G13). The first seed's fit of the last round defines the region.

# %%
RUN_LOG: list[dict] = []
SETTINGS: list[dict] = []
STABILITY_FLAGS: dict[str, bool] = {}
GROUP_KEYS = ('treated', 'control', COMPARISON)


def build_region(name: str, covariate_names: tuple[str, ...]) -> tuple[MembershipFit, Region]:
  ndpost, nskip = NDPOST, NSKIP
  while True:
    fits, regions = [], []
    for seed in BART_SEEDS:
      start = time.perf_counter()
      fit = fit_membership_bart(
        covariates, covariate_names, seed, ndpost=ndpost, nskip=nskip, chains=CHAINS
      )
      seconds = time.perf_counter() - start
      regions.append(retained_region(fit, C, Q))
      fits.append(fit)
      SETTINGS.append({'region': name, **fit.settings, 'seconds': round(seconds, 1)})
      print(f'{name}: seed {seed}, ndpost {ndpost}, nskip {nskip}: {seconds:.1f} s')
    doubled = ndpost > NDPOST
    pair = regions[0].keep.join(
      regions[1].keep.select('sample', 'row', pl.col('kept').alias('kept_b')),
      on=('sample', 'row'),
      validate='1:1',
    )
    by_sample = {
      group: pair.filter(
        pl.col('sample').cast(pl.String).eq(group) & pl.col('kept').ne(pl.col('kept_b'))
      ).height
      for group in GROUP_KEYS
    }
    floors = {}
    for j, (fit, region) in enumerate(zip(fits, regions, strict=True)):
      kept_nsw = (
        fit.rows.with_columns(pl.Series('m', fit.mean))
        .join(region.keep, on=('sample', 'row'), validate='1:1')
        .filter(pl.col('sample').cast(pl.String).is_in(list(NSW_SAMPLES)) & pl.col('kept'))
      )
      floors[f'floor_seed{j + 1}'] = float(kept_nsw.get_column('m').min())
    changed_nsw = by_sample['treated'] + by_sample['control']
    changed_psid = by_sample[COMPARISON]
    assert changed_nsw + changed_psid == region_stability(regions[0], regions[1])
    flagged = changed_nsw > MAX_CHANGED and doubled
    RUN_LOG.append(
      {
        'region': name,
        'ndpost': ndpost,
        'nskip': nskip,
        'changed_nsw': changed_nsw,
        'changed_treated': by_sample['treated'],
        'changed_control': by_sample['control'],
        'changed_psid_info': changed_psid,
        **floors,
        'doubled': doubled,
        'flagged': flagged,
      }
    )
    print(f'{name}: {changed_nsw} NSW men and {changed_psid} PSID men change status')
    if changed_nsw <= MAX_CHANGED:
      STABILITY_FLAGS[name] = False
      break
    if doubled:
      print(f'{name}: {changed_nsw} NSW men still change status after doubling; flagged (G13)')
      STABILITY_FLAGS[name] = True
      break
    print(f'{name}: {changed_nsw} NSW men change status (> {MAX_CHANGED}); doubling')
    ndpost, nskip = 2 * ndpost, 2 * nskip
  return fits[0], regions[0]


fit_r, region_r = build_region('R_psid', CONFIG.bart_covariates)
fit_p, region_p = build_region('R_P,psid', CONFIG.placebo_bart_covariates)

PROCESSED.mkdir(parents=True, exist_ok=True)
region_path = PROCESSED / REGION_FILE
placebo_path = PROCESSED / PLACEBO_REGION_FILE
region_tmp = DRY_DIR / f'staged_{REGION_FILE}'
placebo_tmp = DRY_DIR / f'staged_{PLACEBO_REGION_FILE}'
DRY_DIR.mkdir(parents=True, exist_ok=True)
# Staged in the git-ignored workspace first; copied to PROCESSED only in the save cell.
region_r.keep.sort('sample', 'row').write_parquet(region_tmp)
region_p.keep.sort('sample', 'row').write_parquet(placebo_tmp)
region_digest = sha256_file(region_tmp)
placebo_digest = sha256_file(placebo_tmp)
print(f'{REGION_FILE}: {region_digest}\n{PLACEBO_REGION_FILE}: {placebo_digest}')

frame = retained_frame(covariates, load_region(region_tmp, region_digest))
groups = bootstrap_groups(frame)
sizes = {key: int(groups[key].size) for key in groups}
frame_p = retained_frame(covariates, load_region(placebo_tmp, placebo_digest))
groups_p = bootstrap_groups(frame_p)
sizes_p = {key: int(groups_p[key].size) for key in groups_p}
print('retained men in R_psid:', sizes, '| in R_P,psid:', sizes_p)
t, c, k = groups['treated'], groups['control'], groups['comparison']

n25 = near_treated(fit_r, region_r, COMPARISON, quantile=N25_QUANTILE)
retained_scores = (
  fit_r.rows.with_columns(pl.Series('score', fit_r.mean))
  .join(region_r.keep.select('sample', 'row', 'kept'), on=('sample', 'row'), validate='1:1')
  .filter(pl.col('kept'))
)
n25_cut = float(
  retained_scores.filter(pl.col('sample').cast(pl.String).is_in(list(NSW_SAMPLES)))
  .get_column('score')
  .quantile(N25_QUANTILE, interpolation='linear')
)
n25_tmp = DRY_DIR / f'staged_{N25_FILE}'
n25.select('sample', 'row').sort('sample', 'row').write_parquet(n25_tmp)
n25_digest = sha256_file(n25_tmp)
print(f'N25: {n25.height} PSID men, cut {n25_cut:.4f}, SHA-256 {n25_digest}')
if n25.height == 0:
  stop('N25 is empty, so the A5 switch rule is undefined')

near = (
  frame.select('sample', 'row', 'group')
  .with_row_index('position')
  .join(n25.with_columns(pl.col('row').cast(pl.UInt32)), on=('sample', 'row'), how='inner')
  .sort('position')
)
assert near.height == n25.height, (near.height, n25.height)
assert near.get_column('group').cast(pl.String).eq('comparison').all()
near_positions = near.get_column('position').to_numpy().astype(np.int64)

# %% [markdown]
# ## Step 2: diagnostics that need no outcome (spec §7.2, §8.4)
#
# Counts by sample and reason, profiles of retained and dropped men, the weights of A1, A2, A3
# and A6 on R_psid (with a zero outcome vector: the weights do not depend on it), A3's drops and
# standardized differences on phi. A1 raising `LinAlgError` is not caught: it stops the run.


# %%
def scored(fit: MembershipFit, region: Region) -> pl.DataFrame:
  scores = fit.rows.with_columns(
    pl.Series('score', fit.mean.astype(np.float64)),
    pl.Series('share_ge_c', np.mean(fit.draws >= C, axis=0).astype(np.float64)),
  )
  return (
    covariates.join(scores, on=('sample', 'row'), how='inner', validate='1:1')
    .join(region.keep, on=('sample', 'row'), how='inner', validate='1:1')
    .sort('sample', 'row')
  )


men_r = scored(fit_r, region_r)
men_p = scored(fit_p, region_p)
assert men_r.height == men_p.height == covariates.height


def region_counts(men: pl.DataFrame) -> pl.DataFrame:
  return men.group_by('sample', 'kept', 'reason').agg(pl.len().alias('n')).sort('sample', 'kept')


def profile(men: pl.DataFrame, columns: tuple[str, ...]) -> pl.DataFrame:
  return (
    men.group_by('sample', 'kept')
    .agg(
      pl.len().alias('n'),
      pl.col('score').mean().alias('mean_score'),
      *[(pl.col(c).truediv(1000) if c in EARNINGS else pl.col(c)).mean().alias(c) for c in columns],
    )
    .sort('sample', 'kept')
  )


counts_r = region_counts(men_r)
counts_p = region_counts(men_p)
borderline = {
  tag: men.filter(
    pl.col('s').eq(1) & pl.col('share_ge_c').ge(0.3) & pl.col('share_ge_c').le(0.7)
  ).height
  for tag, men in (('R_psid', men_r), ('R_P,psid', men_p))
}

basis = phi(frame, CONFIG.phi_terms)
basis_d = phi(frame, CONFIG.phi_d_terms)
zeros_k = np.zeros(k.size)  # placeholder: the weights do not depend on the outcome
WEIGHTS: dict[str, np.ndarray] = {}
weight_rows = []
weight_calls = (
  ('A1', lambda: arms.a1_linear(basis[t], basis[k], zeros_k)),
  ('A2', lambda: arms.a2_odds(basis[t], basis[k], zeros_k)),
  ('A3', lambda: arms.a3_calibration(frame[t], frame[k], zeros_k, CONFIG.phi_terms)),
  ('A6', lambda: arms.a6_cdid(basis_d[t], basis_d[k], zeros_k)),
)
point_fits: dict[str, arms.ArmFit] = {}
for arm, call in weight_calls:
  try:
    fit = call()
  except ARM_FAILURES as error:
    weight_rows.append({'arm': arm, 'error': f'{type(error).__name__}: {error}'})
    continue
  point_fits[arm] = fit
  WEIGHTS[arm] = fit.weights
  weight_rows.append(
    {
      'arm': arm,
      'n_treated': int(t.size),
      'n_comparison': int(k.size),
      'kish_ess': kish_ess(fit.weights),
      'max_weight_share': max_weight_share(fit.weights),
      'neg_share': fit.info.get('neg_share'),
      'neg_mass': fit.info.get('neg_mass'),
      'a3_dropped': (', '.join(fit.info['dropped']) or 'none') if arm == 'A3' else None,
      'error': None,
    }
  )
weights_table = pl.DataFrame(
  weight_rows,
  schema={
    'arm': pl.String,
    'n_treated': pl.Int64,
    'n_comparison': pl.Int64,
    'kish_ess': pl.Float64,
    'max_weight_share': pl.Float64,
    'neg_share': pl.Float64,
    'neg_mass': pl.Float64,
    'a3_dropped': pl.String,
    'error': pl.String,
  },
)
print(weights_table)
for arm in VERDICT_ARMS:
  if arm not in point_fits:
    stop(f'{arm} failed on the full groups of R_psid, so there is no point estimate')

on_t, on_c = basis[t][:, 1:], basis[k][:, 1:]


def std_diffs() -> pl.DataFrame:
  arm_weights = {'A0': np.full(k.size, 1 / k.size), **WEIGHTS}
  rows = []
  for j, name in enumerate(CONFIG.phi_terms):
    sd = np.sqrt((on_t[:, j].var(ddof=1) + on_c[:, j].var(ddof=1)) / 2)
    row = {'term': name, 'treated_mean': float(on_t[:, j].mean())}
    for arm, w in arm_weights.items():
      row[arm] = float((on_t[:, j].mean() - w @ on_c[:, j]) / sd) if sd > 0 else math.nan
    rows.append(row)
  return pl.DataFrame(rows)


balance = std_diffs()
print(balance)

# A2 point odds for the sensitivity model (as `nsw_06_sensitivity.py`).
point_odds = np.exp(basis[k] @ point_fits['A2'].info['beta']) if 'A2' in point_fits else None
if point_odds is not None:
  np.testing.assert_allclose(
    point_odds / point_odds.sum(), point_fits['A2'].weights, rtol=1e-12, atol=0
  )
try:
  r_ratios = calibration_ratios(frame)
  r_error = None
except ARM_FAILURES as error:
  r_ratios, r_error = None, f'{type(error).__name__}: {error}'
print('calibration ratios:', 'failed: ' + r_error if r_error else f'{r_ratios.size} values')

# %% [markdown]
# ## Placebo and pre-trend check on R_P,psid (no outcome)
#
# `placebo_stat` (outcome RE75, A2 on phi_D) and `pretrend_stat` (outcome RE75 - RE74, A2 on
# phi of `PRETREND_TERMS`), each with 2,000 stratified replicates, seed 20261209.

# %%
pl_stat = placebo_stat(frame_p)
pl_point = pl_stat(groups_p)
print('placebo point ($1,000s):', pl_point)
if pl_point['fail_A2']:
  stop('A2 failed on the full groups of R_P,psid, so the placebo has no point estimate')
start = time.perf_counter()
pl_draws = stratified_bootstrap(groups_p, pl_stat, N_BOOT, seed=SEED)
seconds_placebo = time.perf_counter() - start
pl_summary = summarize_boot(pl_point, pl_draws, ['delta_p', 'exp_p'])
pl_failed = int(pl_draws.get_column('fail_A2').sum())
assert pl_failed == int(pl_summary.filter(pl.col('column').eq('delta_p')).item(0, 'n_failed'))
pl_row = pl_summary.filter(pl.col('column').eq('delta_p')).row(0, named=True)
pl_verdict = (
  placebo_verdict((pl_row['lo90'], pl_row['hi90'])) if pl_failed <= MAX_FAILED else 'withheld (G10)'
)
print(pl_summary, '\nplacebo failed replicates:', pl_failed, '| verdict:', pl_verdict)

t_p, c_p, k_p = groups_p['treated'], groups_p['control'], groups_p['comparison']
re75_p = frame_p.get_column('re75').to_numpy().astype(np.float64) / EARNINGS_SCALE
pl_fit = arms.a2_odds(
  phi(frame_p, CONFIG.phi_d_terms)[t_p], phi(frame_p, CONFIG.phi_d_terms)[k_p], re75_p[k_p]
)
assert np.isclose(re75_p[t_p].mean() - pl_fit.control_mean, pl_point['delta_p'], atol=1e-9)

pre_stat = pretrend_stat(frame_p)
pre_point = pre_stat(groups_p)
if pre_point['fail_pretrend']:
  stop('the pre-trend A2 fit failed on the full groups of R_P,psid')
start = time.perf_counter()
pre_draws = stratified_bootstrap(groups_p, pre_stat, N_BOOT, seed=SEED)
seconds_pre = time.perf_counter() - start
pre_summary = summarize_boot(pre_point, pre_draws, ['pretrend'])
pre_failed = int(pre_draws.get_column('fail_pretrend').sum())
assert pre_failed == int(pre_summary.item(0, 'n_failed'))
print(pre_summary)

# %% [markdown]
# ## The outcome load (the only one), then the log check

# %%
outcomes = load_outcomes_thousands(*LOAD, allow_control=True)
new_log_rows = check_new_log_rows()
print('ACCESS_LOG rows added:', len(new_log_rows))
assert set(outcomes.get_column('sample').cast(pl.String).unique()) == set(LOAD[0])
y = outcome_vector(frame, outcomes)
del outcomes
for key in ('treated', 'control', 'comparison'):
  assert np.isfinite(y[groups[key]]).all(), f'y is missing for some {key} men'
assert np.all(y >= 0.0)

# %% [markdown]
# ## Step 3: arms, benchmark and bias on R_psid
#
# `arm_stat(..., with_benchmark=True)`: the point value on the full groups, then 2,000
# stratified replicates, seed 20261209. For A0 to A4, b = retained control mean minus the arm's
# control mean. For A6 the control mean is of RE78 - RE75, so the identity adds the treated mean
# of RE75. The notebook asserts both.

# %%
stat = arm_stat(frame, y, with_benchmark=True)
point = stat(groups)
failed_at_point = [arm for arm in ARMS_BOOT if point[f'fail_{arm}']]
print('arms that failed on the full groups:', failed_at_point or 'none')
if set(failed_at_point).intersection(VERDICT_ARMS):
  stop(f'{failed_at_point} failed on the full groups, so there is no point estimate')
re75 = frame.get_column('re75').to_numpy().astype(np.float64) / EARNINGS_SCALE
assert abs(point['ybar_c'] - float(y[c].mean())) <= 1e-12
for arm in ARMS_BOOT:
  if point[f'fail_{arm}']:
    continue
  level = point[f'cm_{arm}'] + (float(re75[t].mean()) if arm == 'A6' else 0.0)
  assert abs(point[f'b_{arm}'] - (point['ybar_c'] - level)) <= 1e-9, arm
for arm, fit in point_fits.items():
  y_arm = y[k] - re75[k] if arm == 'A6' else y[k]
  assert abs(float(fit.weights @ y_arm) - point[f'cm_{arm}']) <= 1e-9, arm

start = time.perf_counter()
draws = stratified_bootstrap(groups, stat, N_BOOT, seed=SEED).sort('rep')
seconds_boot = time.perf_counter() - start
print(f'{N_BOOT} replicates in {seconds_boot:.1f} s')
failed = {arm: int(draws.get_column(f'fail_{arm}').sum()) for arm in ARMS_BOOT}
print('failed replicates by arm:', failed)
g10 = failed['A2'] > MAX_FAILED or failed['A6'] > MAX_FAILED
if g10:
  print(
    f'G10: A2 failed in {failed["A2"]} and A6 in {failed["A6"]} of {N_BOOT} replicates '
    f'(limit {MAX_FAILED}). The run goes on; no verdict is written.'
  )

summary_columns = (
  ['ybar_t', 'ybar_c', 'bench', 'bench_adj', 'ybar_t_dy']
  + [f'att_{arm}' for arm in ARMS_BOOT]
  + [f'cm_{arm}' for arm in ARMS_BOOT]
  + [f'b_{arm}' for arm in ARMS_BOOT]
)
summary = summarize_boot(point, draws, summary_columns)
rows = {row['column']: row for row in summary.iter_rows(named=True)}
for arm in ARMS_BOOT:
  for prefix in ('att_', 'cm_', 'b_'):
    assert rows[prefix + arm]['n_failed'] == failed[arm], (prefix + arm, failed[arm])
print(summary)

a3_counts = (
  draws.with_columns(pl.col('a3_dropped').fill_nan(None))
  .group_by('a3_dropped')
  .len()
  .sort('a3_dropped', nulls_last=True)
  .rename({'a3_dropped': 'terms_dropped', 'len': 'replicates'})
  .with_columns(pl.col('terms_dropped').cast(pl.Int64))
)
a3_with_drop = int(draws.get_column('a3_dropped').fill_nan(None).gt(0).sum())

verdicts: dict[str, tuple[str, ...]] = {}
if not g10:
  for arm in VERDICT_ARMS:
    row = rows[f'b_{arm}']
    verdicts[arm] = bias_verdict((row['lo95'], row['hi95']), (row['lo90'], row['hi90']), DELTA)
print('verdicts:', verdicts or 'withheld (G10)')

bench_sd = rows['bench']['boot_sd']
bench_gap = abs(point['bench_adj'] - point['bench'])
g9_flag = bench_gap > bench_sd
print(f'|bench_adj - bench| = {bench_gap:.4f}; SD of bench = {bench_sd:.4f}; flag {g9_flag}')

# %% [markdown]
# ## Step 4: A5 on R_psid (as `nsw_05_a5.py`)
#
# The Normal baseline with seed 20261210. The predictive check and the switch rule on N25 with
# seed 20261212. If the switch fires, the two-part fit with seed 20261213 and its control mean
# and ATT with 20261214; otherwise the Normal fit's with 20261211. The A5 ATT is *exploratory*
# (L7). The b line is the retained control mean minus each control-mean draw. No verdict.

# %%
assert not jax.config.jax_enable_x64
phi_t_a5, phi_c_a5 = basis[t], basis[k]
y_t, y_k = y[t], y[k]
phi_near, y_near = basis[near_positions], y[near_positions]
start = time.perf_counter()
fit_normal = fit_a5(
  phi_t_a5,
  phi_c_a5,
  y_k,
  A5_PRIORS,
  seed=SEED_FIT,
  num_warmup=NUM_WARMUP,
  num_samples=NUM_SAMPLES,
  num_chains=NUM_CHAINS,
)
seconds_normal = time.perf_counter() - start
print(f'Normal fit in {seconds_normal:.1f} s:', fit_normal.diagnostics)
check = predictive_check(fit_normal, phi_near, y_near, seed=SEED_CHECK)
switch = switch_to_two_part(fit_normal, phi_near, y_near, seed=SEED_CHECK)
print('predictive check:', check, '\nswitch:', switch)
assert switch.n_near == n25.height
assert np.isclose(switch.predicted_share_zero, check['predicted_share_zero'], atol=1e-12)

a5_fits = {'linear': (fit_normal, SEED_FIT, seconds_normal)}
if switch.switch:
  start = time.perf_counter()
  fit_selected = fit_a5(
    phi_t_a5,
    phi_c_a5,
    y_k,
    A5_PRIORS,
    seed=SEED_FIT_TWO_PART,
    num_warmup=NUM_WARMUP,
    num_samples=NUM_SAMPLES,
    num_chains=NUM_CHAINS,
    model='two_part',
  )
  seconds_two_part = time.perf_counter() - start
  a5_fits['two_part'] = (fit_selected, SEED_FIT_TWO_PART, seconds_two_part)
  print(f'two-part fit in {seconds_two_part:.1f} s:', fit_selected.diagnostics)
  seed_cm = SEED_CM_TWO_PART
else:
  fit_selected = fit_normal
  seed_cm = SEED_CM

n_t = int(t.size)
cm_draws = a5_control_mean(fit_selected, n_t, seed_cm)
att_draws = a5_att(fit_selected, y_t, seed_cm)
dirichlet = np.random.default_rng(seed_cm).dirichlet(np.ones(n_t), size=cm_draws.size)
np.testing.assert_allclose(att_draws, dirichlet @ y_t - cm_draws, rtol=0, atol=1e-9)


def summarize(name: str, values_thousands: np.ndarray, label: str) -> dict:
  values = np.asarray(values_thousands, dtype=np.float64) * EARNINGS_SCALE
  row = {
    'quantity': name,
    'mean': float(values.mean()),
    'median': float(np.median(values)),
    'sd': float(values.std(ddof=1)),
  }
  for lvl in LEVELS:
    tail = (1.0 - lvl) / 2.0
    lo, hi = np.quantile(values, [tail, 1.0 - tail])
    pct = round(lvl * 100)
    row |= {f'lo{pct}': float(lo), f'hi{pct}': float(hi)}
  return row | {'label': label}


a5_results = pl.DataFrame(
  [
    summarize('control mean, E[Y(0) given S = 1]', cm_draws, 'estimate'),
    summarize('ATT (a5_att)', att_draws, 'exploratory'),
    summarize('b: retained control mean minus control-mean draw', point['ybar_c'] - cm_draws,
              'estimate, no verdict'),
  ]
)  # fmt: skip
print(a5_results)

# %% [markdown]
# ## Step 5: sensitivity for A2 on R_psid (as `nsw_06_sensitivity.py`), with ruling 3
#
# `collect_replicates` refits A2 on the replicates of step 3 and leaves failed refits out. The
# notebook asserts that its failed replicates are exactly those with `fail_A2` = 1 in step 3,
# then compares the treated means and the Lambda = 1 control means on the successful replicates
# only, and checks CI_1 against the non-NaN `att_A2` values.

# %%
ybar_t = float(y[t].mean())
point_bounds = {lam: msm_bounds(point_odds, y[k], lam) for lam in GRID}
assert abs(point_bounds[1.0][0] - point['cm_A2']) <= 1e-10
assert abs(point_bounds[1.0][1] - point['cm_A2']) <= 1e-10

start = time.perf_counter()
reps = collect_replicates(frame, y, SEED, N_BOOT)
seconds_reps = time.perf_counter() - start
print(f'{N_BOOT} A2 refits in {seconds_reps:.1f} s; failed {reps.n_failed} of {reps.n_boot}')
assert reps.n_boot == N_BOOT
fail_a2 = draws.get_column('fail_A2').to_numpy()
assert reps.n_failed == int(fail_a2.sum()), (reps.n_failed, int(fail_a2.sum()))
assert list(reps.failed) == np.flatnonzero(fail_a2 == 1.0).tolist()
ok = fail_a2 == 0.0
cm_reps = np.array([msm_bounds(o, yk, 1.0)[0] for o, yk in zip(reps.odds, reps.y, strict=True)])
diff_ybar = float(np.max(np.abs(reps.ybar_t - draws.get_column('ybar_t').to_numpy()[ok])))
diff_cm = float(np.max(np.abs(cm_reps - draws.get_column('cm_A2').to_numpy()[ok])))
print(f'max |ybar_t - step 3| = {diff_ybar:.3g}; max |cm at Λ = 1 - cm_A2| = {diff_cm:.3g}')
assert diff_ybar <= REPLICATE_ATOL, diff_ybar
assert diff_cm <= REPLICATE_ATOL, diff_cm

intervals = {lam: ci_lambda(reps, lam, ALPHA) for lam in GRID}
att_a2 = draws.get_column('att_A2').to_numpy()
att_a2 = att_a2[~np.isnan(att_a2)]
assert att_a2.size == reps.n_boot - reps.n_failed
expected_ci1 = np.quantile(att_a2, [ALPHA / 2.0, 1.0 - ALPHA / 2.0])
assert np.allclose(intervals[1.0], expected_ci1, rtol=0, atol=1e-9), (intervals[1.0], expected_ci1)
assert np.allclose(intervals[1.0], (rows['att_A2']['lo95'], rows['att_A2']['hi95']), atol=1e-9)
for (lo_a, hi_a), (lo_b, hi_b) in zip(
  list(intervals.values())[:-1], list(intervals.values())[1:], strict=True
):
  assert lo_b <= lo_a <= hi_a <= hi_b

start = time.perf_counter()
lam_star = lambda_star(reps, ALPHA, TOL, CAP)
seconds_star = time.perf_counter() - start
lam_star_text = f'> {CAP:g}' if lam_star is None else f'{lam_star:.4f}'
print('Λ*:', lam_star_text, f'(A2 failed in {reps.n_failed} of {reps.n_boot} replicates)')

lam_b = lambda_b(point_odds, y[k], point['ybar_c'], TOL, CAP)
lam_b_text = f'> {CAP:g}' if lam_b is None else f'{lam_b:.4f}'
nu_at_lam_b = None if lam_b is None else msm_bounds(point_odds, y[k], lam_b)
if nu_at_lam_b is not None:
  assert nu_at_lam_b[0] <= point['ybar_c'] <= nu_at_lam_b[1]
print('Λ_b:', lam_b_text)

bounds_table = pl.DataFrame(
  [
    {
      'lambda': lam,
      'att_minus': (ybar_t - point_bounds[lam][1]) * EARNINGS_SCALE,
      'att_plus': (ybar_t - point_bounds[lam][0]) * EARNINGS_SCALE,
      'ci_lo': intervals[lam][0] * EARNINGS_SCALE,
      'ci_hi': intervals[lam][1] * EARNINGS_SCALE,
      'zero_in_ci': intervals[lam][0] <= 0.0 <= intervals[lam][1],
      'n_failed': reps.n_failed,
      'n_boot': reps.n_boot,
    }
    for lam in GRID
  ]
)
print(bounds_table)

# %% [markdown]
# ## psid.md

# %%
sha = head_sha()
packages = ', '.join(
  f'{p} {version(p)}' for p in ('bartz', 'numpyro', 'jax', 'arviz', 'numpy', 'polars', 'scipy')
)
digest_text = '; '.join(f'`{name}` `{digest}`' for name, digest in raw_digests.items())
size_text = ', '.join(f'{n:,} {key}' for key, n in sizes.items())
size_p_text = ', '.join(f'{n:,} {key}' for key, n in sizes_p.items())
model_name = {'linear': 'Normal baseline', 'two_part': 'two-part model'}
flag_text = (
  'flagged: ' + ', '.join(name for name, flag in STABILITY_FLAGS.items() if flag)
  if any(STABILITY_FLAGS.values())
  else 'no region flagged'
)
HEADER = [
  '# PSID-1 through the frozen pipeline (spec §8.4)',
  '',
  f'Written by `notebooks/nsw_08_psid.py` on {date.today().isoformat()}.'
  + (' DRY RUN: synthetic outcomes; no number here is real.' if DRY_RUN else ''),
  '',
  '**Not blinded.** This run came after the CPS-SSA-1 benchmark was opened (spec §8.3 step 6). '
  'The experimental control outcomes were already read for CPS-SSA-1, so nothing here is a '
  'blinded result.',
  '',
  f'**Only c changed** (spec §8.4, freeze §1 and §9 item 3): c = {C} for PSID-1, against 0.9 for '
  'CPS-SSA-1. Every other setting is the frozen one: BART seeds, sampler settings, q, the '
  'stability rule, phi, phi_D, the arms, the bootstrap seed and group keys, the A5 priors and '
  'seeds, the sensitivity grid and the verdict rules.',
  '',
  "**Regions.** R_psid and R_P,psid are PSID-1's own regions, built from the 445 NSW men and the "
  f'{full_sizes[COMPARISON]:,} PSID-1 men. They are not the CPS-SSA-1 regions R and R_P. Every '
  'contrast below names its region. Within a contrast the estimate, the benchmark and the bias '
  'use the same region (same-population rule). No number here is compared with a CPS-SSA-1 '
  'number as if they shared a population.',
  '',
  f'- Command: `{COMMAND}`, run from the head `{sha}` (the notebook and these results are '
  'committed on top of it).',
  f'- Outcome load: `{", ".join(LOAD[0])}`, purpose `{LOAD[1]}`, with `allow_control=True`, '
  'after `BLINDED_STATEMENT.md` was on `refs/heads/main`. It added one `granted` row to '
  '`reports/nsw/ACCESS_LOG.md`. The placebo and the pre-trend check load no outcome.',
  f'- Retained men: R_psid {size_text}; R_P,psid {size_p_text}.',
  f'- Region files (SHA-256, *closed form*): `data/processed/nsw/{REGION_FILE}` '
  f'`{region_digest}`; `data/processed/nsw/{PLACEBO_REGION_FILE}` `{placebo_digest}`; '
  f'`data/processed/nsw/{N25_FILE}` `{n25_digest}`.',
  f'- Stability rule (freeze §5.5): {flag_text}.',
  f'- Bootstrap: {N_BOOT} stratified replicates, seed {SEED}, group keys `treated`, `control` and '
  '`comparison` (freeze §6.2), every nuisance model refitted in each replicate.',
  f'- δ = \\${DELTA * EARNINGS_SCALE:,.0f} and δ_P = \\${DELTA_P * EARNINGS_SCALE:,.0f} '
  '(freeze §2, §4).',
  f'- Packages: {packages}.',
  '- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): ' + digest_text + '.',
  f'- Run time: {seconds_placebo + seconds_pre:.0f} s for the placebo and pre-trend bootstraps, '
  f'{seconds_boot:.0f} s for the step-3 bootstrap, '
  + ', '.join(f'{secs:.0f} s for the A5 {model_name[m]}' for m, (_, _, secs) in a5_fits.items())
  + f', {seconds_reps + seconds_star:.0f} s for the sensitivity refits and Λ\\*.',
  f'- Replicates: `reports/nsw/results/{BOOT_FILE}` holds one row per replicate of step 3, as '
  '`stratified_bootstrap` returned it, in \\$1,000s.',
  '',
  'Labels: counts, scores, weights, contrasts, intervals, bias values, A5 control means, '
  'sensitivity values and diagnostics are *estimate*s. The A5 ATT is *exploratory* (L7). Digests '
  'are *closed form*. c, q, seeds, replicate counts, δ, δ_P, priors and verdict rules are '
  '*assumption*s. All dollars are 1982 dollars.',
  '',
]

emit(
  'Region stability between the two BART seeds (freeze §5.5)',
  pl.DataFrame(RUN_LOG),
  note=(
    '*estimate*. `changed_nsw`: NSW men whose retained status differs between seeds '
    f'{BART_SEEDS[0]} and {BART_SEEDS[1]}. More than {MAX_CHANGED} doubles ndpost and nskip once. '
    '`flagged`: still more than the limit after doubling; the run continues on the doubled fit '
    '(G13). `changed_psid_info`: PSID men whose status differs, information only. `floor_seed1` '
    'and `floor_seed2`: the lowest posterior-mean score among retained NSW men.'
  ),
)
emit(
  'BART settings and seeds',
  pl.DataFrame([{**s, 'covariates': ', '.join(s['covariates'])} for s in SETTINGS]),
  note='*assumption* (chosen settings); `seconds` is the wall time of each fit (*estimate*).',
)
emit('R_psid: counts by sample and reason', counts_r, note=f'*estimate*. c = {C}, q = {Q}.')
emit('R_P,psid: counts by sample and reason', counts_p, note=f'*estimate*. c = {C}, q = {Q}.')
emit(
  'Borderline NSW men',
  pl.DataFrame({'region': list(borderline), 'n_borderline_nsw': list(borderline.values())}),
  note='*estimate*. NSW men whose share of BART draws at or above c lies in [0.3, 0.7].',
)
emit(
  'R_psid: profile of retained and dropped men (means; earnings in $1,000s)',
  profile(men_r, PROFILE_R),
  note='*estimate*.',
)
emit(
  'R_P,psid: profile of retained and dropped men (means; earnings in $1,000s)',
  profile(men_p, PROFILE_P),
  note='*estimate*. RE75 and u75 are left out, as in `nsw_02_design.py`.',
)
emit(
  'N25: the near-treated PSID men (freeze §3.5)',
  pl.DataFrame(
    {
      'item': [
        'N25 men',
        'cut (25th percentile of retained NSW scores, linear)',
        'SHA-256',
        'BART',
      ],
      'value': [
        str(n25.height),
        f'{n25_cut:.4f}',
        n25_digest,
        f'seed {BART_SEEDS[0]}, the fit that defines R_psid '
        f'(ndpost {fit_r.settings["ndpost"]}, nskip {fit_r.settings["nskip"]})',
      ],
    }
  ),
  note=(
    '*estimate* for the count and the cut; *closed form* for the digest. N25 is the retained '
    'PSID men in R_psid whose posterior-mean score is at least the cut. No count is pinned for '
    'PSID-1 (G13).'
  ),
)
emit(
  'R_psid: weights of A1, A2, A3 and A6 on the full groups',
  weights_table,
  note=(
    '*estimate*. Kish ESS = (sum w)^2 / sum w^2. `max_weight_share`: largest |w| over sum w. '
    '`neg_share` and `neg_mass`: A1 only. `a3_dropped`: A3 fallback drops, in order '
    f'(`{", ".join(arms.FALLBACK_ORDER)}`). `error`: the failure, if the arm has no weights. '
    'The weights do not depend on the outcome.'
  ),
)
emit(
  'R_psid: standardized differences on phi, treated against weighted PSID men',
  balance,
  note=(
    '*estimate*. (treated mean - weighted comparison mean) / sqrt((var_t + var_c) / 2), with '
    'unweighted variances in R_psid. A0 is the unweighted PSID mean. A1 and A3 balance phi by '
    'construction (A3 except dropped terms). A6 weights are A2 weights on phi_D. Earnings in '
    '$1,000s. nan marks a term with no variance.'
  ),
)

pl_dollars = (
  pl_summary.with_columns(pl.col(DOLLAR_COLUMNS).mul(EARNINGS_SCALE))
  .with_columns(
    pl.col('column')
    .replace_strict(
      {'delta_p': 'A2 placebo contrast', 'exp_p': 'experimental contrast'}, return_dtype=pl.String
    )
    .alias('contrast')
  )
  .select('contrast', *DOLLAR_COLUMNS, 'n_failed')
)
emit(
  'Placebo on R_P,psid (dollars of RE75)',
  pl_dollars,
  note=(
    '*estimate*. `A2 placebo contrast`: treated mean of RE75 minus the A2-weighted PSID mean, A2 '
    'on phi_D. `experimental contrast`: treated mean minus control mean. Percentile intervals '
    'over the replicates; `n_failed` counts replicates with no value. RE75 is a covariate, so no '
    'outcome was loaded for this check.'
  ),
)
emit(
  'Placebo verdict (freeze §4)',
  pl.DataFrame(
    {
      'quantity': ['Delta_P point', 'L_P (90%)', 'U_P (90%)', 'A2 failed replicates', 'verdict'],
      'value': [
        dollars(pl_point['delta_p']),
        dollars(pl_row['lo90']),
        dollars(pl_row['hi90']),
        f'{pl_failed} of {N_BOOT}',
        pl_verdict,
      ],
    }
  ),
  note=(
    f'Rule (freeze §4), δ_P = \\${DELTA_P * EARNINGS_SCALE:,.0f}: "pass" when -δ_P < L_P and U_P < '
    'δ_P; "material discrepancy" when U_P < -δ_P or L_P > δ_P; else "inconclusive". The verdict '
    f'is withheld if A2 failed in more than {MAX_FAILED} replicates (G10). A diagnostic, not a '
    'blinded test.'
  ),
)
emit(
  'Pre-trend check on R_P,psid (dollars of RE75 - RE74), no verdict',
  pre_summary.with_columns(pl.col(DOLLAR_COLUMNS).mul(EARNINGS_SCALE)).drop('column'),
  note=(
    '*estimate*. Treated mean of RE75 - RE74 minus the A2-weighted PSID mean, A2 on phi of '
    f'`{", ".join(PRETREND_TERMS)}`. No verdict (spec §8.2).'
  ),
)


def dollar_rows(names: dict[str, str]) -> pl.DataFrame:
  return (
    summary.with_columns(pl.col(DOLLAR_COLUMNS).mul(EARNINGS_SCALE))
    .filter(pl.col('column').is_in(list(names)))
    .with_columns(pl.col('column').replace_strict(names, return_dtype=pl.String).alias('quantity'))
    .select('quantity', *DOLLAR_COLUMNS, 'n_failed')
  )


emit(
  'R_psid: benchmark (dollars of RE78)',
  dollar_rows(
    {
      'ybar_t': 'retained treated mean',
      'ybar_c': 'retained control mean',
      'bench': 'benchmark, treated mean minus control mean',
      'bench_adj': 'regression-adjusted benchmark (check only)',
    }
  ),
  note=(
    '*estimate*. The retained treated and control men of R_psid. `point`: the statistic on the '
    'full groups. `lo90`/`hi90`, `lo95`/`hi95`: percentile intervals. Verdicts use the unadjusted '
    f'benchmark. Plan G9 check: |adjusted - unadjusted| = \\${dollars(bench_gap)}, bootstrap SD '
    f'of the benchmark \\${dollars(bench_sd)}: the flag is {"on" if g9_flag else "off"}.'
  ),
)
emit(
  'R_psid: ATT by arm (dollars of RE78)',
  dollar_rows({f'att_{arm}': f'{arm}: {ARM_LABELS[arm]}' for arm in ARMS_BOOT}),
  note=(
    "*estimate*. ATT of A0 to A4: treated mean of RE78 minus the arm's PSID mean. ATT of A6: "
    'treated mean of RE78 - RE75 minus the A2-weighted PSID mean of RE78 - RE75 on phi_D. '
    '`n_failed`: replicates where the arm raised one of `simrun.ARM_FAILURES` (NaN there).'
  ),
)
emit(
  'R_psid: bias b̂ by arm (dollars of RE78)',
  dollar_rows({f'b_{arm}': f'{arm}: {ARM_LABELS[arm]}' for arm in ARMS_BOOT}),
  note=(
    "*estimate*. b̂ = the arm's ATT minus the benchmark, in the same replicate, on R_psid. "
    'Positive b̂: the arm overstates the effect. A0, A1, A3 and A4 get no verdict (spec §8.2).'
  ),
)
if verdicts:
  verdict_rows = []
  for arm in VERDICT_ARMS:
    row = rows[f'b_{arm}']
    verdict_rows.append(
      {
        'arm': arm,
        'b_hat': dollars(row['point']),
        '95% interval': f'[{dollars(row["lo95"])}, {dollars(row["hi95"])}]',
        '90% interval': f'[{dollars(row["lo90"])}, {dollars(row["hi90"])}]',
        'n_failed': f'{row["n_failed"]} of {N_BOOT}',
        '95% excludes 0': 'yes' if row['lo95'] > 0 or row['hi95'] < 0 else 'no',
        '90% inside [-δ, δ]': 'yes' if -DELTA <= row['lo90'] and row['hi90'] <= DELTA else 'no',
        'verdict': ' and '.join(verdicts[arm]),
      }
    )
  verdict_body: pl.DataFrame | str = pl.DataFrame(verdict_rows)
else:
  verdict_body = (
    f'Withheld (plan G10): A2 failed in {failed["A2"]} and A6 in {failed["A6"]} of {N_BOOT} '
    f'replicates; the limit is {MAX_FAILED}. Lowell decides.'
  )
emit(
  'R_psid: verdicts, A2 and A6 only (spec §8.2; freeze §2)',
  verdict_body,
  note=(
    f'Spec §8.2 with δ = \\${DELTA * EARNINGS_SCALE:,.0f}: "inconsistent" when the 95% interval '
    'excludes zero; "agrees within δ" when the 90% interval lies inside [-δ, δ] (endpoints '
    'included); else "inconclusive". The verdicts use unrounded values. **No multiplicity '
    'correction is applied** (spec §8.2). The run is not blinded.'
  ),
)
emit(
  'R_psid: failed replicates (plan G10)',
  pl.DataFrame(
    {
      'arm': list(ARMS_BOOT),
      'n_boot': [N_BOOT] * len(ARMS_BOOT),
      'n_failed': [failed[arm] for arm in ARMS_BOOT],
      'limit': [MAX_FAILED if arm in VERDICT_ARMS else None for arm in ARMS_BOOT],
    }
  ),
  note=(
    '*estimate*. Only A2 and A6 carry the limit. A failure depends on the covariates of the '
    'drawn men only, not on the outcome. A3 fails when no calibration weights exist after all '
    'fallback drops.'
  ),
)
emit(
  'R_psid: A3 fallback drops (freeze §6.1)',
  a3_counts,
  note=(
    f'*estimate*. Replicates by the number of A3 terms dropped. A null `terms_dropped` marks a '
    f'replicate where A3 failed. Replicates with at least one term dropped: {a3_with_drop}. '
    'Terms dropped on the full groups: '
    + (
      (', '.join(point_fits['A3'].info['dropped']) or 'none')
      if 'A3' in point_fits
      else 'A3 failed on the full groups'
    )
    + '.'
  ),
)

emit(
  'R_psid: A5, posterior standardization (no verdict)',
  a5_results,
  note=(
    f'From the {model_name[fit_selected.model]} ({fit_selected.model}), '
    f'{cm_draws.size:,} posterior draws, control-mean and ATT seed {seed_cm}. `mean` is the '
    'point estimate. Central 90% and 95% posterior intervals in dollars. Each draw has its own '
    'Dirichlet(1, ..., 1) weights over the retained treated men. The control mean is *estimate*. '
    'The ATT is *exploratory* (`a5_att`, added after the freeze; Lowell, L7). The b line is the '
    f'retained control mean (\\${dollars(point["ybar_c"])}, held fixed) minus each control-mean '
    "draw: *estimate*, **no verdict** (spec §8.2). Its interval omits the controls' sampling "
    'variance and is not on the footing of the bootstrap rows.'
  ),
)
emit(
  'R_psid: A5 sampler diagnostics',
  pl.DataFrame(
    [
      {
        'model': model_name[m],
        'seed': s,
        'max_rhat': f.diagnostics['max_rhat'],
        'min_bulk_ess': f.diagnostics['min_bulk_ess'],
        'n_divergences': f.diagnostics['n_divergences'],
        'selected': m == fit_selected.model,
      }
      for m, (f, s, _) in a5_fits.items()
    ]
  ),
  note=(
    f'*estimate*. NUTS, {NUM_WARMUP} warmup and {NUM_SAMPLES} samples in each of {NUM_CHAINS} '
    'chains (freeze §3.2). Reported as found, not tuned. They check computation, not '
    'identification (spec §4).'
  ),
)
emit(
  'R_psid: A5 predictive check and switch rule on N25 (freeze §3.3)',
  pl.DataFrame(
    {
      'item': [
        'observed share of zeros',
        'predicted share (mean of draws)',
        'interval low',
        'interval high',
        'observed 90th percentile (dollars)',
        'predicted 90th percentile (dollars)',
        'observed 99th percentile (dollars)',
        'predicted 99th percentile (dollars)',
        'N25 men',
        'seed',
        'switch fired',
        'selected model',
      ],
      'value': [
        fmt(switch.observed_share_zero),
        fmt(switch.predicted_share_zero),
        fmt(switch.interval[0]),
        fmt(switch.interval[1]),
        fmt(check['observed_q90'] * EARNINGS_SCALE),
        fmt(check['predicted_q90'] * EARNINGS_SCALE),
        fmt(check['observed_q99'] * EARNINGS_SCALE),
        fmt(check['predicted_q99'] * EARNINGS_SCALE),
        str(switch.n_near),
        str(switch.seed),
        'yes' if switch.switch else 'no',
        model_name[fit_selected.model],
      ],
    }
  ),
  note=(
    f'*estimate*; the rule and its level ({A5_SWITCH_RULE.level}) are *assumption*s. The rule '
    'switches to the two-part model when the observed share of zeros among the N25 men falls '
    "outside the central 90% interval of the Normal model's per-draw replicated shares."
  ),
)

emit(
  'R_psid: sensitivity of the A2 ATT, bounds and CI_Λ by Λ (dollars of RE78)',
  bounds_table,
  note=(
    '*estimate*. `att_minus`/`att_plus`: point bounds on the A2 ATT over the full groups. '
    '`ci_lo`/`ci_hi`: CI_Λ at 95% over the replicates whose A2 refit succeeded. `n_failed` of '
    '`n_boot`: A2 refits that failed and are left out of CI_Λ (ruling 3). Checks run: the failed '
    'replicates are exactly those with `fail_A2` = 1 in step 3; on the others the treated means '
    f'and Λ = 1 control means match step 3 (largest differences {diff_ybar:.3g} and {diff_cm:.3g}, '
    'in $1,000s); CI_1 equals the 95% interval of the non-NaN `att_A2` values.'
  ),
)
emit(
  'R_psid: Λ*, Λ_b and calibration ratios',
  pl.DataFrame(
    {
      'quantity': [
        'Λ*',
        'A2 failed refits (n_failed of n_boot)',
        'Λ_b',
        'nu_minus at Λ_b, dollars',
        'nu_plus at Λ_b, dollars',
        'retained control mean, dollars',
        'A2 point control mean (Λ = 1), dollars',
      ]
      + (
        [f'r_j quantile {q:g}' for q in R_QUANTILES]
        + [f'share of r_j in [1/Λ, Λ], Λ = {lam:g}' for lam in GRID]
        if r_ratios is not None
        else ['calibration ratios']
      ),
      'value': [
        lam_star_text,
        f'{reps.n_failed} of {reps.n_boot}',
        lam_b_text,
        '' if nu_at_lam_b is None else fmt(nu_at_lam_b[0] * EARNINGS_SCALE),
        '' if nu_at_lam_b is None else fmt(nu_at_lam_b[1] * EARNINGS_SCALE),
        fmt(point['ybar_c'] * EARNINGS_SCALE),
        fmt(point['cm_A2'] * EARNINGS_SCALE),
      ]
      + (
        [fmt(float(q)) for q in np.quantile(r_ratios, R_QUANTILES)]
        + [fmt(float(np.mean((r_ratios >= 1.0 / lam) & (r_ratios <= lam)))) for lam in GRID]
        if r_ratios is not None
        else [f'failed: {r_error}']
      ),
    }
  ),
  note=(
    '*estimate*. Λ\\*: the smallest Λ with 0 in CI_Λ (plan G7: bracket from 3, doubling to '
    f'{CAP:g}, bisection to {TOL:g}; "> {CAP:g}" if never). Λ_b: the smallest Λ at which the point '
    'bounds on the A2 control mean contain the retained control mean of R_psid. r_j: each '
    "retained PSID man's A2 odds on phi over his A2 odds on phi without "
    f'`{", ".join(CONFIG.sensitivity_calibration_terms)}` (reduced terms '
    f'`{", ".join(REDUCED_TERMS)}`).'
  ),
)

# %% [markdown]
# ## Save, and check the access log again

# %%
check_new_log_rows()
RESULTS.mkdir(parents=True, exist_ok=True)
for staged, final in (
  (region_tmp, region_path),
  (placebo_tmp, placebo_path),
  (n25_tmp, PROCESSED / N25_FILE),
):
  final.write_bytes(staged.read_bytes())
  assert sha256_file(final) == sha256_file(staged)
  print(f'saved {final}')
draws.write_parquet(RESULTS / BOOT_FILE)
print(f'saved {RESULTS / BOOT_FILE}')
(RESULTS / REPORT_FILE).write_text('\n'.join(HEADER + SECTIONS))
print(f'saved {RESULTS / REPORT_FILE}')
if not DRY_RUN:
  granted_after = sum('granted' in line for line in log_path.read_text().splitlines())
  assert granted_after == granted_before + 1, (granted_before, granted_after)
  print(f'ACCESS_LOG.md: granted rows {granted_before} -> {granted_after}')
