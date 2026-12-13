"""The frozen arms, the benchmark, the placebo and the readings on the R21 regions (plan 7).

  uv run python scripts/nsw_odds_region_run.py --dry-run --n-boot 50   # Task 5: no outcome
  uv run python scripts/nsw_odds_region_run.py                         # Task 7: the real run

For each main region, R_O (CPS-SSA-1) and R_O,psid (PSID-1), in this order:

1. The pick gate: `DEVIATIONS.md` as committed at HEAD must name the picked ratio under
   "After G5" (`odds_region.require_logged_pick`). It runs before any frame is built or any
   outcome is loaded, in both modes.
2. `region_frames.covariate_frame` of the main, the placebo and the pre-trend regions, with the
   group sizes that `REGIONS` pins.
3. The pre-trend bootstrap (`realdata.pretrend_stat`) and the placebo bootstrap
   (`realdata.placebo_stat`), both on the placebo region, as freeze section 4 puts A6's
   pre-trend check on R_P. Neither reads an outcome.
4. One outcome load, `realdata.outcomes_thousands(('treated', 'control', <comparison>), purpose,
   allow_control=True)`, which writes one `ACCESS_LOG.md` row. With `--dry-run` the outcomes are
   synthetic earnings from seed 0 and the loader is never called.
5. `realdata.arm_stat(frame, y, arms=('A2', 'A6'), with_benchmark=True)`: the point is the
   statistic on `bootstrap_groups(frame)`, and the replicates are 2,000 stratified draws with
   seed 20261209 (`bootstrap.stratified_bootstrap`).

6. The sensitivity section, per main region and with the outcomes already loaded (no second
   load): `lower_bound.support_inclusion` (covariates only), `sensitivity.collect_replicates`
   with seed 20261209 and the same replicate count, two reproduction asserts as in
   `scripts/nsw_lower_bound.py` (the kept replicates are those with `fail_A2` = 0, and
   `ybar_t` and the Lambda = 1 control mean match the step-3 draws within 1e-10), Lambda* and
   Lambda_b, and the R8 lower bound. When that bound is above 1, `odds_region.fine_grid_check`
   tests every Lambda below it. A dry run uses the same seed as the main draws, so its asserts
   are real checks of the wiring (they raise in both modes).

Checks before any file is written: a real run adds exactly two `granted` rows to the access log
and a dry run adds none, and every `data/processed/nsw/*.parquet` keeps its SHA-256. A real run
refuses to start, before any load, when one of its output files exists. A dry run writes only
`reports/nsw/results/odds_region.dry.md`, which is not committed, and no parquet.

Estimators and parquets work in $1,000s. The results file prints dollars. No BART is fitted
here (the regions are read from their files), and nothing turns on `jax_enable_x64`.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from nsw_causal import nsw, realdata
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.design import CONFIG
from nsw_causal.lower_bound import BINARY, kept_reps, lower_bound, support_inclusion
from nsw_causal.odds_region import (
  CANDIDATE_RATIOS,
  MAX_FAILED,
  N_COMPARISON,
  N_NSW,
  PICK_MARKER,
  WITHHELD,
  bias_rows,
  bracket_row,
  cut_for_ratio,
  fine_grid_check,
  placebo_row,
  require_logged_pick,
  same_as_frozen,
)
from nsw_causal.realdata import (
  EARNINGS_SCALE,
  arm_stat,
  bootstrap_groups,
  load_region,
  outcome_vector,
  placebo_stat,
  pretrend_stat,
  summarize_boot,
)
from nsw_causal.region_frames import REGIONS, covariate_frame
from nsw_causal.sensitivity import (
  MsmReplicates,
  _a2_odds_on,
  collect_replicates,
  lambda_b,
  lambda_star,
  msm_bounds,
)
from nsw_causal.verdicts import DELTA, DELTA_P

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path('reports/nsw/results')
PROCESSED = Path('data/processed/nsw')
DEVIATIONS = 'reports/nsw/DEVIATIONS.md'
OUTPUT = 'odds_region.md'
DRY_OUTPUT = 'odds_region.dry.md'
COMMAND = 'uv run python scripts/nsw_odds_region_run.py'

# Lowell's R21 pick (2026-12-09, DEVIATIONS "After G5"), as `scripts/nsw_odds_region.py` has it.
PICKED_RATIO = CANDIDATE_RATIOS[2]

N_BOOT = 2000
SEED = 20261209
DRY_SEED = 0
BART_SEEDS = (20261207, 20261208)
ARMS = ('A2', 'A6')
MATCH_TOL = 1e-10
POINT_KEY = 'point'
ALPHA = 0.05
TOL = 1e-3  # bisection tolerance, plan G7
CAP = 96.0  # plan G7
FINE_GRID_POINTS = 500

# Each main region and its placebo region. A6's pre-trend check runs on the placebo region, as
# the frozen check ran on R_P (freeze section 4): the main region's membership model uses re75,
# part of the pre-trend outcome, and the placebo region's does not.
MAIN_REGIONS = {'R_O': 'R_O_P', 'R_O_psid': 'R_O_P_psid'}
PRETREND_REGION = {'R_O': 'R_O_P', 'R_O_psid': 'R_O_P_psid'}
DISPLAY = {'R_O': 'R_O', 'R_O_psid': 'R_O,psid', 'R_O_P': 'R_O,P', 'R_O_P_psid': 'R_O,P,psid'}
SAMPLE_NAME = {'cps': 'CPS-SSA-1', 'psid': 'PSID-1'}

# The frozen region of the same sample and kind: (name, file, SHA-256, file with the stored
# point values or None). The stored replicates of a main region are `REGIONS[name].stored_boot`.
FROZEN_OF: dict[str, tuple[str, str, str, str | None]] = {
  'R_O': ('R', REGIONS['R'].region_file, REGIONS['R'].region_sha256, 'boot_new_R.parquet'),
  'R_O_psid': (
    'R_psid',
    REGIONS['R_psid'].region_file,
    REGIONS['R_psid'].region_sha256,
    'boot_new_R_psid.parquet',
  ),
  'R_O_P': ('R_P', REGIONS['R_P'].region_file, REGIONS['R_P'].region_sha256, None),
  'R_O_P_psid': (
    'R_P,psid',
    'region_placebo_psid.parquet',
    'dc2b6cc92aa8f7991317b02c4d8f9ca53ae33bfe60449d8a2fe1802de80270d2',
    None,
  ),
}

SECTION_HEADINGS = (
  'Checks before the file was written (*exploratory*)',
  'The regions and the frozen match (*exploratory*)',
  'Estimates and bias on R_O and R_O,psid (*exploratory*)',
  'R5 and R6: the frozen verdict, the correspondence labels and the readings (*exploratory*)',
  'R10: bracketing (*exploratory*)',
  'R11: the pre-trend gate on A6 (*exploratory*)',
  'R7: the placebo on R_O,P and R_O,P,psid (*exploratory*)',
  'R8 and R9: sensitivity, the lower bound and the fine-grid check (*exploratory*)',
)
SUMMARY_COLUMNS = ('bench', 'att_A2', 'b_A2', 'att_A6', 'b_A6')
LABELS = {
  'bench': 'benchmark: treated mean minus control mean',
  'att_A2': 'ATT of A2',
  'b_A2': 'b̂ of A2 (A2 minus the benchmark)',
  'att_A6': 'ATT of A6',
  'b_A6': 'b̂ of A6 (A6 minus the benchmark)',
}


def purpose(region: str) -> str:
  """The access-log purpose of the outcome load for `region`."""
  return f'After G5 R21 second region {DISPLAY[region]}'


def load_samples(region: str) -> tuple[str, str, str]:
  return ('treated', 'control', REGIONS[region].comparison)


def pretrend_path(region: str) -> Path:
  return RESULTS / f'boot_odds_pretrend_{region}.parquet'


def output_paths(root: Path) -> list[Path]:
  """Every file a real run writes."""
  paths = [root / RESULTS / OUTPUT]
  for main, placebo in MAIN_REGIONS.items():
    paths += [root / RESULTS / REGIONS[name].stored_boot for name in (main, placebo)]
    paths.append(root / pretrend_path(main))
  return paths


# The pick gate.


def committed_deviations(root: Path) -> str:
  """`DEVIATIONS.md` as committed at HEAD, never the working copy."""
  done = subprocess.run(
    ['git', '-C', str(root), 'show', f'HEAD:{DEVIATIONS}'], capture_output=True, text=True
  )
  if done.returncode != 0:
    raise RuntimeError(f'cannot read the committed {DEVIATIONS}: {done.stderr.strip()}')
  return done.stdout


def r21_row_date(deviations_text: str) -> str:
  """The date cell of the table row that logs the pick."""
  marker = PICK_MARKER.format(ratio=PICKED_RATIO)
  for line in deviations_text.splitlines():
    if line.lstrip().startswith('|') and marker in line:
      return line.strip().strip('|').split('|')[0].strip()
  raise ValueError(f'no row in {DEVIATIONS} contains {marker!r}')


# The checks.


def _sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def parquet_digests(folder: Path) -> dict[str, str]:
  return {path.name: _sha256(path) for path in sorted(folder.glob('*.parquet'))}


def check_access_log(before: bytes, after: bytes) -> list[str]:
  """`before` is a byte prefix of `after`, and the new rows are the two loads, in order, each
  `granted` with its purpose. Returns the new rows."""
  if not after.startswith(before):
    raise AssertionError('ACCESS_LOG.md: an existing byte changed')
  rows = after[len(before) :].decode().splitlines()
  if len(rows) != len(MAIN_REGIONS):
    raise AssertionError(f'ACCESS_LOG.md gained {len(rows)} rows, not {len(MAIN_REGIONS)}')
  for row, region in zip(rows, MAIN_REGIONS, strict=True):
    cells = [cell.strip() for cell in row.strip().strip('|').split('|')]
    expected = [', '.join(load_samples(region)), purpose(region), 'granted']
    if len(cells) != 5 or cells[1:4] != expected:
      raise AssertionError(f'ACCESS_LOG.md row {row!r} is not {expected}')
  return rows


def frozen_bias_match(
  b_point: float,
  b_draws: np.ndarray,
  frozen_point: float,
  frozen_draws: np.ndarray,
  tol: float = MATCH_TOL,
) -> bool:
  """Whether the A2 bias equals the frozen one within `tol`: at the point, and in each of the
  first `len(b_draws)` stored replicates, with the same NaN rows."""
  new = np.asarray(b_draws, dtype=float)
  old = np.asarray(frozen_draws, dtype=float)[: new.size]
  if old.size != new.size or not abs(b_point - frozen_point) <= tol:
    return False
  if not np.array_equal(np.isnan(new), np.isnan(old)):
    return False
  finite = ~np.isnan(new)
  return bool(np.all(np.abs(new[finite] - old[finite]) <= tol))


def check_sizes(name: str, frame: pl.DataFrame) -> None:
  sizes = {key: int(value.size) for key, value in bootstrap_groups(frame).items()}
  if sizes != REGIONS[name].sizes:
    raise AssertionError(f'{name}: group sizes {sizes}, not {REGIONS[name].sizes}')


# One main region's run.


def synthetic_outcomes(frame: pl.DataFrame) -> np.ndarray:
  """Dry-run earnings in $1,000s, seed 0: finite and non-negative, about 30% zeros."""
  rng = np.random.default_rng(DRY_SEED)
  earnings = rng.exponential(5.0, frame.height)
  return np.where(rng.random(frame.height) < 0.3, 0.0, earnings)


def _boot(frame: pl.DataFrame, stat, n_boot: int) -> tuple[dict[str, float], pl.DataFrame]:
  groups = bootstrap_groups(frame)
  return stat(groups), stratified_bootstrap(groups, stat, n_boot, seed=SEED)


@dataclass
class MainRun:
  region: str
  frame: pl.DataFrame
  y: np.ndarray
  point: dict[str, float]
  draws: pl.DataFrame
  pretrend_point: dict[str, float]
  pretrend_draws: pl.DataFrame
  placebo_point: dict[str, float]
  placebo_draws: pl.DataFrame
  seconds: float
  sensitivity: 'Sensitivity | None' = None


def run_main(
  region: str, frames: Mapping[str, pl.DataFrame], n_boot: int, dry: bool, root: Path
) -> MainRun:
  start = time.perf_counter()
  frame = frames[region]
  pre_frame, placebo_frame = frames[PRETREND_REGION[region]], frames[MAIN_REGIONS[region]]
  pre_point, pre_draws = _boot(pre_frame, pretrend_stat(pre_frame), n_boot)
  placebo_point, placebo_draws = _boot(placebo_frame, placebo_stat(placebo_frame), n_boot)
  if dry:
    y = synthetic_outcomes(frame)
  else:
    outcomes = realdata.outcomes_thousands(
      load_samples(region), purpose(region), allow_control=True, root=root
    )
    y = outcome_vector(frame, outcomes)
  if not np.isfinite(y).all():
    raise AssertionError(f'{region}: an outcome is missing or not finite')
  point, draws = _boot(frame, arm_stat(frame, y, arms=ARMS, with_benchmark=True), n_boot)
  return MainRun(
    region,
    frame,
    y,
    point,
    draws,
    pre_point,
    pre_draws,
    placebo_point,
    placebo_draws,
    time.perf_counter() - start,
  )


# The sensitivity section (R8, R9).


@dataclass
class Sensitivity:
  region: str
  support: pl.DataFrame
  n_kept: int
  n_failed: int
  lam_star: float | None
  lam_b: float | None
  bound: float | None
  fine: tuple[bool, float | None] | None
  fine_to: float | None
  checks: list[str]
  seconds: float


def _support_failures(support: pl.DataFrame) -> list[str]:
  """The rows of `support_inclusion` that are not inside, as text."""
  patterns = support.filter(pl.col('covariate').is_null(), ~pl.col('inside'))
  ranges = support.filter(pl.col('covariate').is_not_null(), ~pl.col('inside'))
  failures = [
    f'binary pattern {tuple(row[c] for c in BINARY)}: {row["n_treated"]:,} treated '
    f'{"man" if row["n_treated"] == 1 else "men"}, no comparison man'
    for row in patterns.iter_rows(named=True)
  ]
  failures += [
    f'`{row["covariate"]}`: the treated range [{row["treated_min"]:g}, {row["treated_max"]:g}] is '
    f'not inside the comparison range [{row["comparison_min"]:g}, {row["comparison_max"]:g}]'
    for row in ranges.iter_rows(named=True)
  ]
  return failures


def reproduction_checks(reps: MsmReplicates, draws: pl.DataFrame) -> list[str]:
  """Asserts 1 and 2 of `scripts/nsw_lower_bound.py`, against the step-3 draws of this run.

  1. The kept replicates are those with `fail_A2` = 0. 2. `ybar_t` and the Lambda = 1 control
  mean of the refits equal the step-3 `ybar_t` and `cm_A2` within `MATCH_TOL`. Raises
  `AssertionError` when one fails; returns the two detail lines.
  """
  kept = draws.filter(pl.col('fail_A2').eq(0)).sort('rep')
  index, stored = kept_reps(reps), kept.get_column('rep').to_numpy()
  same = np.array_equal(index, stored)
  detail1 = (
    f'{index.size:,} kept replicates and {reps.n_failed} failed A2 refits; the step draws keep '
    f'{stored.size:,} (`fail_A2` = 0), same indices: {same}'
  )
  if not same:
    raise AssertionError(f'sensitivity assert 1 failed: {detail1}')
  ybar_t_gap = float(np.max(np.abs(reps.ybar_t - kept.get_column('ybar_t').to_numpy())))
  cm_reps = np.array(
    [msm_bounds(o, y_k, 1.0)[0] for o, y_k in zip(reps.odds, reps.y, strict=True)],
    dtype=np.float64,
  )
  cm_gap = float(np.max(np.abs(cm_reps - kept.get_column('cm_A2').to_numpy())))
  detail2 = (
    f'largest gap from the step draws, in thousands of dollars: `ybar_t` {ybar_t_gap:.3g}, '
    f'`cm_A2` {cm_gap:.3g} (limit {MATCH_TOL:g})'
  )
  if not (ybar_t_gap <= MATCH_TOL and cm_gap <= MATCH_TOL):
    raise AssertionError(f'sensitivity assert 2 failed: {detail2}')
  return [detail1, detail2]


def run_sensitivity(run: MainRun, n_boot: int) -> Sensitivity:
  """R8 and R9 on one main region, from the outcomes already loaded (no second load)."""
  start = time.perf_counter()
  frame, y = run.frame, run.y
  support = support_inclusion(frame)  # covariates only
  groups = bootstrap_groups(frame)
  y_c = y[groups['comparison']]
  ybar_c = run.point['ybar_c']
  odds = _a2_odds_on(frame, CONFIG.phi_terms)
  reps = collect_replicates(frame, y, SEED, n_boot)
  checks = reproduction_checks(reps, run.draws)
  ybar_c_reps = (
    run.draws.filter(pl.col('fail_A2').eq(0)).sort('rep').get_column('ybar_c').to_numpy()
  )
  lam_star = lambda_star(reps, ALPHA, TOL, CAP)
  lam_b = lambda_b(odds, y_c, ybar_c, TOL, CAP)
  bound = lower_bound(odds, y_c, ybar_c, reps, ybar_c_reps, ALPHA, TOL, CAP)
  fine, fine_to = None, None
  if bound is None or bound > 1.0:
    # The bound is the upper end of a bisection bracket of width `TOL`, so the true first
    # acceptance can lie up to `TOL` below it. The grid stops `TOL` short of the bound.
    fine_to = CAP if bound is None else max(bound - TOL, 1.0)
    fine = fine_grid_check(odds, y_c, ybar_c, reps, ybar_c_reps, fine_to, FINE_GRID_POINTS)
  return Sensitivity(
    region=run.region,
    support=support,
    n_kept=len(reps.odds),
    n_failed=reps.n_failed,
    lam_star=lam_star,
    lam_b=lam_b,
    bound=bound,
    fine=fine,
    fine_to=fine_to,
    checks=checks,
    seconds=time.perf_counter() - start,
  )


def frozen_match(run_by_region: Mapping[str, MainRun], root: Path) -> list[dict]:
  """For each new region: whether it equals the frozen region of its sample and kind, and for a
  main region that does, whether its A2 bias equals the frozen stored one within 1e-10."""
  rows = []
  for name in DISPLAY:
    spec = REGIONS[name]
    frozen_name, frozen_file, frozen_sha, point_file = FROZEN_OF[name]
    new = load_region(root / PROCESSED / spec.region_file, spec.region_sha256)
    old = load_region(root / PROCESSED / frozen_file, frozen_sha)
    same = same_as_frozen(new, old)
    if point_file is None:
      match = 'n/a: placebo region'
    elif not same:
      match = 'n/a: not the same region'
    else:
      run = run_by_region[name]
      stored = pl.read_parquet(root / RESULTS / REGIONS[frozen_name].stored_boot)
      frozen_point = json.loads(pl.read_parquet_metadata(root / RESULTS / point_file)[POINT_KEY])
      matched = frozen_bias_match(
        run.point['b_A2'],
        run.draws.get_column('b_A2').to_numpy(),
        frozen_point['b_A2'],
        stored.get_column('b_A2').cast(pl.Float64).fill_null(math.nan).to_numpy(),
      )
      match = 'yes' if matched else 'no'
    rows.append(
      {
        'region': DISPLAY[name],
        'file': spec.region_file,
        'sha256': spec.region_sha256,
        'frozen': frozen_name,
        'frozen_file': frozen_file,
        'same_as_frozen': same,
        'a2_match': match,
      }
    )
  return rows


# The results file.


def _dollars(value: float | None) -> str:
  if value is None or not math.isfinite(value):
    return 'n/a'
  return f'{value * EARNINGS_SCALE:,.0f}'


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
  return '\n'.join(
    [
      '| ' + ' | '.join(header) + ' |',
      '|' + '|'.join('---' for _ in header) + '|',
      *('| ' + ' | '.join(row) + ' |' for row in rows),
    ]
  )


def _git(root: Path, *args: str) -> str:
  done = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
  return done.stdout.strip() if done.returncode == 0 else 'unknown'


def _command(dry: bool, n_boot: int) -> str:
  return (
    COMMAND + (' --dry-run' if dry else '') + (f' --n-boot {n_boot}' if n_boot != N_BOOT else '')
  )


def _header(dry: bool, n_boot: int, row_date: str, log_rows: Sequence[str], root: Path) -> str:
  head = _git(root, 'rev-parse', 'HEAD')
  title = 'R21 second region on the offset-corrected odds scale (after G5, *exploratory*)'
  if dry:
    title = f'DRY RUN (synthetic outcomes, seed {DRY_SEED}, not results): {title}'
  packages = ', '.join(
    f'{name} {importlib.metadata.version(name)}' for name in ('numpy', 'polars', 'scipy')
  )
  cuts = ', '.join(
    f'c = {cut_for_ratio(PICKED_RATIO, N_NSW, N_COMPARISON[s]):.5g} for {SAMPLE_NAME[s]}'
    for s in ('cps', 'psid')
  )
  regions = '\n'.join(
    f'  - {DISPLAY[name]}: `{REGIONS[name].region_file}` `{REGIONS[name].region_sha256}`, '
    + ', '.join(f'{k} {v:,}' for k, v in REGIONS[name].sizes.items())
    for name in DISPLAY
  )
  if dry:
    loads = (
      f'- Outcome loads: none. The outcomes are synthetic earnings (seed {DRY_SEED}), the loader '
      'was not called, and `ACCESS_LOG.md` is unchanged. Every outcome-based number below is '
      'from synthetic data and means nothing.'
    )
  else:
    logged = '\n'.join(f'  - `{row.strip()}`' for row in log_rows)
    loads = (
      '- Outcome loads, one per main region, each through `realdata.outcomes_thousands` with '
      '`allow_control=True`. Each wrote one `granted` row in `ACCESS_LOG.md`:\n' + logged
    )
  return f"""# {title}

Written by `scripts/nsw_odds_region_run.py` (plan 7, Stage 5). Every number and label here is
*exploratory*, and every row names its region: R_O (CPS-SSA-1), R_O,psid (PSID-1), R_O,P and
R_O,P,psid (their placebo regions). No frozen value, verdict, region file or earlier results file
changes.

- Command: `{_command(dry, n_boot)}`, run from git HEAD (branch commit)
  `{head}`.
- Packages: {packages}.
- Pick: density ratio r* = {PICKED_RATIO:.5g}, logged in `{DEVIATIONS}` ("After G5", the R21 row
  dated {row_date}) and committed before any outcome load: {cuts} (*closed form*).
- Seeds: the regions were built with BART seeds {BART_SEEDS[0]} (defines the region) and
  {BART_SEEDS[1]} (stability refit) by `scripts/nsw_odds_region.py build`. Bootstrap:
  {n_boot:,} stratified replicates, seed {SEED}, groups `treated`, `control` and `comparison`.
  The seeds and the replicate count are *assumption*s.
- Region files (SHA-256 checked against `region_frames.REGIONS`, digests *closed form*), with the
  retained group sizes (*estimate*):
{regions}
{loads}
- Units: the estimators work in \\$1,000s. The tables print 1982 dollars.
- Labels: every point, interval, verdict and reading is an *estimate*, and *exploratory*.
  δ = \\${DELTA * EARNINGS_SCALE:,.0f} and δ_P = \\${DELTA_P * EARNINGS_SCALE:,.0f} are frozen
  *assumption*s. The digests are *closed form*. The sizes are *estimate*.
- Same population (R2): each bias contrast uses the estimate, the benchmark and the bias of one
  region and one replicate. The placebo uses its own placebo region, whose benchmark is its own.
  The regions are set side by side and never combined.
- G10 (plan 2; plan 7, D2): a verdict, and every reading of it, is withheld when its estimate
  fails in more than {MAX_FAILED} replicates. This holds on every new region, the PSID-1 placebo
  included.
- The net-of-transfer margin of \\$1,350 is half of LaLonde's \\$2,700 cost with wages treated
  as a transfer (*confirm* against LaLonde 1986). The sign-preserving margin is the size of the
  benchmark point estimate on the same region.
- The standardized difference is the bias point over the standard deviation of its joint
  replicates (ddof 1, finite draws only). It adapts the RCT-DUPLICATE measure: the bias and the
  benchmark share the treated men, so the two estimates are not independent and the measure is
  an adaptation, not the authors' test.
- The correspondence labels (R5) name Steiner and Wong's four outcomes: "agrees within delta" is
  equivalence, "inconsistent" is difference, "inconsistent, agrees within delta" is trivial
  difference, and "inconclusive" is indeterminacy.
- Bracketing (R10) is suggestive only. Ding and Li (2019) give the bracketing result, but their
  two testable conditions (Condition 1, stationarity, and Condition 2, stochastic monotonicity;
  pages 609-610) were not checked here, and the intervals overlap widely.
"""


def _checks_section(runs: Mapping[str, MainRun], dry: bool) -> str:
  log = (
    '`ACCESS_LOG.md` kept every byte (dry run: no load)'
    if dry
    else '`ACCESS_LOG.md` kept its old bytes and gained exactly the two `granted` rows above'
  )
  seconds = ', '.join(f'{DISPLAY[r]} {run.seconds:.0f} s' for r, run in runs.items())
  return (
    f'## {SECTION_HEADINGS[0]}\n\n'
    f'All passed: the pick gate on the committed `{DEVIATIONS}`; the group sizes of the six '
    f'frames (four regions) equal `REGIONS`; {log}; every `data/processed/nsw/*.parquet` kept '
    f'its SHA-256. Run time per main region: {seconds}.'
  )


def _match_section(rows: Sequence[dict]) -> str:
  table = _table(
    [
      'region',
      'file',
      'frozen region',
      'frozen file',
      'same as frozen',
      'A2 b̂ equals the frozen within 1e-10',
    ],
    [
      [
        r['region'],
        f'`{r["file"]}`',
        r['frozen'],
        f'`{r["frozen_file"]}`',
        'yes' if r['same_as_frozen'] else 'no',
        r['a2_match'],
      ]
      for r in rows
    ],
  )
  lines = [
    f'- {r["region"]} '
    + (
      f'equals the frozen region {r["frozen"]} (sample, row, kept and reason).'
      if r['same_as_frozen']
      else f'is not the frozen region {r["frozen"]}.'
    )
    for r in rows
  ]
  return (
    f'## {SECTION_HEADINGS[1]}\n\n'
    '`same as frozen` compares `sample, row, kept, reason` with the frozen region of the same '
    'sample and kind (`odds_region.same_as_frozen`, *closed form*). When a main region is the '
    'frozen one, its A2 b̂ is compared with the frozen point and stored replicates within 1e-10.'
    '\n\n' + table + '\n\n' + '\n'.join(lines)
  )


def _estimates_section(summaries: Mapping[str, pl.DataFrame]) -> str:
  rows = []
  for region, summary in summaries.items():
    for row in summary.iter_rows(named=True):
      rows.append(
        [
          DISPLAY[region],
          LABELS[row['column']],
          *(_dollars(row[k]) for k in ('point', 'lo90', 'hi90', 'lo95', 'hi95')),
          f'{row["n_failed"]:,}',
        ]
      )
  header = ['region', 'quantity', 'point (\\$)', 'lo90 (\\$)', 'hi90 (\\$)']
  header += ['lo95 (\\$)', 'hi95 (\\$)', 'failed']
  return (
    f'## {SECTION_HEADINGS[2]}\n\n'
    'The frozen arms A2 and A6 and the benchmark on each main region (*estimate*). Each b̂ is the '
    "arm's ATT minus the benchmark in the same replicate. `point` is the statistic on the full "
    'groups. The intervals are percentile intervals, and `failed` counts the replicates in which '
    'the fit raised.\n\n' + _table(header, rows)
  )


def _readings_section(runs: Mapping[str, MainRun], bias: Mapping[str, pl.DataFrame]) -> str:
  rows = []
  for region, frame in bias.items():
    sign = _dollars(abs(runs[region].point['bench']))
    for row in frame.iter_rows(named=True):
      rows.append(
        [
          DISPLAY[region],
          row['arm'],
          f'{row["n_failed"]:,}',
          row['verdict_delta'],
          row['correspondence'],
          row['verdict_net'],
          sign,
          row['verdict_sign'],
          row['effect_in_ci'],
          row['std_diff'],
          row['std_diff_agrees'],
        ]
      )
  header = [
    'region',
    'arm',
    'failed',
    'frozen verdict at \\$3,400',
    'R5 label',
    'at \\$1,350',
    'sign margin (\\$)',
    'at sign margin',
    'effect in 95% CI',
    'std diff',
    'below 1.96',
  ]
  return (
    f'## {SECTION_HEADINGS[3]}\n\n'
    "The frozen verdict at δ = \\$3,400 (spec §8.2) and, beside it, R5's correspondence label "
    "and R6's three readings: the verdict at the net-of-transfer margin \\$1,350 (*confirm*), the "
    'verdict at the sign-preserving margin, and the two RCT-DUPLICATE measures: the ATT inside '
    "the benchmark's 95% interval, and the adapted standardized difference below 1.96 in size. "
    'The standardized difference is an adaptation because the bias and the benchmark share the '
    'treated men. The frozen verdicts of R and R_psid stay as recorded.\n\n' + _table(header, rows)
  )


def _bracketing_section(runs: Mapping[str, MainRun]) -> str:
  rows = [
    [
      DISPLAY[region],
      _dollars(run.point['bench']),
      _dollars(run.point['att_A2']),
      _dollars(run.point['att_A6']),
      'yes' if bracket_row(run.point) else 'no',
    ]
    for region, run in runs.items()
  ]
  lines = [
    f'- {DISPLAY[region]}: the benchmark '
    + ('lies' if bracket_row(run.point) else 'does not lie')
    + ' between the A2 and the A6 effect estimates (*estimate*, *exploratory*).'
    for region, run in runs.items()
  ]
  return (
    f'## {SECTION_HEADINGS[4]}\n\n'
    'Whether the benchmark lies between the A2 and A6 effect estimates, endpoints included. The '
    "reading is suggestive only: Ding and Li's Conditions 1 and 2 (stationarity and stochastic "
    'monotonicity; pages 609-610) were not checked here, and the intervals overlap widely.\n\n'
    + _table(['region', 'benchmark (\\$)', 'A2 (\\$)', 'A6 (\\$)', 'benchmark between'], rows)
    + '\n\n'
    + '\n'.join(lines)
  )


def _pretrend_section(runs: Mapping[str, MainRun], bias: Mapping[str, pl.DataFrame]) -> str:
  rows = []
  for region, run in runs.items():
    summary = summarize_boot(run.pretrend_point, run.pretrend_draws, ['pretrend']).row(
      0, named=True
    )
    a6 = bias[region].filter(pl.col('arm').eq('A6')).row(0, named=True)
    gate = a6['pretrend_gate']
    failed = int(summary['n_failed'])
    if failed > MAX_FAILED and gate != WITHHELD:
      gate = f'{gate} ({failed:,} of {run.pretrend_draws.height:,} failed; G10 limit {MAX_FAILED})'
    rows.append(
      [
        DISPLAY[region],
        DISPLAY[PRETREND_REGION[region]],
        _dollars(summary['point']),
        f'[{_dollars(summary["lo90"])}, {_dollars(summary["hi90"])}]',
        f'{failed:,}',
        a6['verdict_delta'],
        gate,
      ]
    )
  header = ['region', 'computed on', 'pre-trend (\\$)', '90% interval (\\$)', 'failed']
  header += ['A6 frozen verdict', 'pre-trend gate']
  return (
    f'## {SECTION_HEADINGS[5]}\n\n'
    'The pre-trend contrast is the treated mean of RE75 − RE74 minus its A2-weighted comparison '
    'mean, with weights on phi_D without the RE74 terms (`realdata.pretrend_stat`). It reads no '
    'outcome. When its 90% interval excludes zero, the A6 verdict is marked "not supported by '
    'the pre-trend" (R11). The contrast of each main region is computed on its placebo region '
    '(`computed on`), as the frozen check ran on R_P and R_P,psid (freeze §4): the placebo '
    "region was built without re75, which is part of the pre-trend outcome, and the main region's "
    'membership model uses it (*exploratory*). A failed count above the G10 limit prints beside '
    'the gate.\n\n' + _table(header, rows)
  )


def _placebo_section(runs: Mapping[str, MainRun]) -> str:
  rows = []
  for region, run in runs.items():
    row = placebo_row(run.placebo_point, run.placebo_draws)
    rows.append(
      [
        DISPLAY[MAIN_REGIONS[region]],
        _dollars(row['delta_p']),
        f'[{_dollars(row["lo90"])}, {_dollars(row["hi90"])}]',
        f'{row["n_failed"]:,}',
        row['verdict'],
        row['second_reading'],
      ]
    )
  header = ['region', 'placebo δ_P (\\$)', '90% interval (\\$)', 'failed', 'frozen rule']
  header.append('R7 second reading')
  return (
    f'## {SECTION_HEADINGS[6]}\n\n'
    'The placebo on each new placebo region (freeze §4): RE75 as the outcome, A2 weights on '
    'phi_D, no outcome read. The frozen rule gives "pass", "material discrepancy" or '
    '"inconclusive" at δ_P = \\$1,000. R7 reads the interval a second time: a 90% interval that '
    'excludes zero and is not inside ±δ_P is a detected difference. G10 applies on both regions, '
    'the PSID-1 placebo included (plan 7, D2).\n\n' + _table(header, rows)
  )


def _lam_text(lam: float | None) -> str:
  return f'> {CAP:g}' if lam is None else f'{lam:.4f}'


def _sensitivity_section(runs: Mapping[str, MainRun]) -> str:
  sens = {region: run.sensitivity for region, run in runs.items()}
  rows = []
  for region, one in sens.items():
    note = f' (G10: A2 failed in more than {MAX_FAILED})' if one.n_failed > MAX_FAILED else ''
    rows.append(
      [
        DISPLAY[region],
        f'{one.n_kept:,}',
        f'{one.n_failed:,}{note}',
        _lam_text(one.lam_star),
        _lam_text(one.lam_b),
        _lam_text(one.bound),
      ]
    )
  table = _table(
    ['region', 'kept A2 refits', 'failed A2 refits', 'Λ*', 'Λ_b', 'R8 lower bound'], rows
  )
  support_lines = []
  for region, one in sens.items():
    failures = _support_failures(one.support)
    support_lines.append(
      f'- {DISPLAY[region]}: '
      + (
        'support inclusion holds: every treated binary pattern has a comparison man, and each '
        'treated range lies inside the comparison range.'
        if not failures
        else 'support inclusion fails: ' + '; '.join(failures) + '.'
      )
    )
  ranges = []
  for region, one in sens.items():
    for row in one.support.filter(pl.col('covariate').is_not_null()).iter_rows(named=True):
      ranges.append(
        [
          DISPLAY[region],
          f'`{row["covariate"]}`',
          *(f'{row[k]:,.0f}' for k in ('treated_min', 'treated_max')),
          *(f'{row[k]:,.0f}' for k in ('comparison_min', 'comparison_max')),
          'yes' if row['inside'] else 'no',
        ]
      )
  range_table = _table(
    ['region', 'covariate', 'treated min', 'treated max', 'comparison min', 'comparison max']
    + ['inside'],
    ranges,
  )
  bound_lines = []
  for region, one in sens.items():
    if one.fine is None:
      bound_lines.append(
        f'- {DISPLAY[region]}: the R8 lower bound is 1. The trial cannot detect confounding at '
        'this sample size: the test does not reject the hypothesis of no confounding at Λ = 1. '
        'The fine-grid check has nothing to test (R8, *exploratory*).'
      )
      continue
    holds, first = one.fine
    grid = f'{FINE_GRID_POINTS} equally spaced Λ from 1 up to, not including, {one.fine_to:.4f}' + (
      '' if one.bound is None else f' (the bound less the bisection tolerance {TOL:g})'
    )
    bound_lines.append(
      f'- {DISPLAY[region]}: the R8 lower bound is {_lam_text(one.bound)}. Fine-grid check on '
      f'{grid}: '
      + (
        'the test rejects every one, so the bound is the first acceptance.'
        if holds
        else f'the test does not reject Λ = {first:.4f}, so rejection is not monotone in Λ and '
        'the bound is not the first acceptance.'
      )
    )
  check_lines = [
    f'- {DISPLAY[region]}, assert {i}: {text}'
    for region, one in sens.items()
    for i, text in enumerate(one.checks, start=1)
  ]
  return (
    f'## {SECTION_HEADINGS[7]}\n\n'
    'Λ is the marginal-sensitivity-model bound on the odds ratio between the odds the A2 model '
    'gives and the true comparison-man odds. Λ* is the smallest Λ whose sensitivity interval for '
    'the ATT contains zero (*estimate*). Λ_b is the smallest Λ whose point bounds on the control '
    'mean contain the observed control mean (*estimate*). The R8 lower bound is the smallest Λ '
    'that the test inversion of De Bartolomeis et al. does not reject, with sampling error from '
    'the same replicates (*estimate*). The frozen Λ* and Λ_b of R and R_psid stay as recorded. '
    'Each estimate is *exploratory*.\n\n'
    'R9: Λ also absorbs misspecification of the logistic odds model, so a Λ* near 1 means fragile '
    'to any departure, not to confounding alone.\n\n'
    + table
    + '\n\n'
    + 'R8 conditions, on covariates only (the support inclusion of their Proposition 3.2; '
    '`lower_bound.support_inclusion`, *estimate*):\n\n'
    + '\n'.join(support_lines)
    + '\n\n'
    + range_table
    + '\n\n'
    + '\n'.join(bound_lines)
    + '\n\nReproduction checks (the refits equal the step draws; they ran before this file was '
    'written):\n\n' + '\n'.join(check_lines)
  )


def render(
  runs: Mapping[str, MainRun],
  match: Sequence[dict],
  dry: bool,
  n_boot: int,
  row_date: str,
  log_rows: Sequence[str],
  root: Path,
) -> str:
  summaries = {r: summarize_boot(run.point, run.draws, SUMMARY_COLUMNS) for r, run in runs.items()}
  bias = {}
  for region, run in runs.items():
    pre = summarize_boot(run.pretrend_point, run.pretrend_draws, ['pretrend']).row(0, named=True)
    ci90 = (pre['lo90'], pre['hi90'])
    bias[region] = bias_rows(run.point, run.draws, ci90 if all(map(math.isfinite, ci90)) else None)
  parts = [
    _header(dry, n_boot, row_date, log_rows, root),
    _checks_section(runs, dry),
    _match_section(match),
    _estimates_section(summaries),
    _readings_section(runs, bias),
    _bracketing_section(runs),
    _pretrend_section(runs, bias),
    _placebo_section(runs),
    _sensitivity_section(runs),
  ]
  return '\n\n'.join(part.strip('\n') for part in parts) + '\n'


# The run.


def _write_parquets(runs: Mapping[str, MainRun], root: Path) -> None:
  for region, run in runs.items():
    files = (
      (REGIONS[region].stored_boot, run.point, run.draws),
      (REGIONS[MAIN_REGIONS[region]].stored_boot, run.placebo_point, run.placebo_draws),
      (pretrend_path(region).name, run.pretrend_point, run.pretrend_draws),
    )
    for name, point, draws in files:
      path = root / RESULTS / name
      draws.write_parquet(path, metadata={POINT_KEY: json.dumps(point)})
      print(f'wrote {path}')


def main(argv: Sequence[str] | None = None, root: Path = ROOT) -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('--dry-run', action='store_true', help='synthetic outcomes, no load')
  parser.add_argument('--n-boot', type=int, default=N_BOOT)
  args = parser.parse_args(argv)
  dry, n_boot = args.dry_run, args.n_boot

  deviations = committed_deviations(root)
  require_logged_pick(deviations, PICKED_RATIO)
  row_date = r21_row_date(deviations)
  output = root / RESULTS / (DRY_OUTPUT if dry else OUTPUT)
  if not dry:
    existing = [str(path) for path in output_paths(root) if path.exists()]
    if existing:
      raise FileExistsError(f'a real run never overwrites its outputs: {existing}')
    if n_boot != N_BOOT:
      raise ValueError(f'a real run uses {N_BOOT:,} replicates, not {n_boot:,}')

  log_path = root / nsw.ACCESS_LOG
  log_before = log_path.read_bytes()
  digests_before = parquet_digests(root / PROCESSED)
  frames = {name: covariate_frame(REGIONS[name], root) for name in DISPLAY}
  for name, frame in frames.items():
    check_sizes(name, frame)

  runs: dict[str, MainRun] = {}
  for region in MAIN_REGIONS:
    runs[region] = run_main(region, frames, n_boot, dry, root)
    runs[region].sensitivity = run_sensitivity(runs[region], n_boot)
    point = runs[region].point
    print(
      f'{DISPLAY[region]} ({runs[region].seconds:.0f} s): '
      + ', '.join(f'{k} {_dollars(point[k])}' for k in SUMMARY_COLUMNS)
      + ' dollars'
      + (' (synthetic)' if dry else '')
    )
    sens = runs[region].sensitivity
    print(
      f'  sensitivity ({sens.seconds:.0f} s): lambda* {_lam_text(sens.lam_star)}, lambda_b '
      f'{_lam_text(sens.lam_b)}, R8 bound {_lam_text(sens.bound)}, fine grid {sens.fine}'
    )

  log_after = log_path.read_bytes()
  if dry:
    if log_after != log_before:
      raise AssertionError('a dry run changed ACCESS_LOG.md')
    log_rows: list[str] = []
  else:
    log_rows = check_access_log(log_before, log_after)
  changed = sorted(
    name
    for name, digest in digests_before.items()
    if parquet_digests(root / PROCESSED).get(name) != digest
  )
  if changed:
    raise AssertionError(f'processed parquets changed: {changed}')

  match = frozen_match(runs, root)
  text = render(runs, match, dry, n_boot, row_date, log_rows, root)
  if not dry:
    _write_parquets(runs, root)
  output.write_text(text)
  print(f'wrote {output}')
  return 0


if __name__ == '__main__':
  sys.exit(main())
