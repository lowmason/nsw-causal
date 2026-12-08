"""The frozen bootstrap statistics with fractional random weights (R18), `results/frw.md`.

  uv run python scripts/nsw_frw.py

Plan 6, Task 4 (D1, D4, D5, D7). After G5 every outcome is open, and each load is logged: the
`DEVIATIONS.md` row dated 2026-12-08 was committed before the loads. The script reruns, with
fractional random weights (FRW), every frozen bootstrap arm, the benchmark and `bench_adj` on R and
R_psid, A2, A6 and the benchmark on R_L, and the placebo and the pre-trend contrast on R_P and
R_P,psid. Replicate r uses child r of `SeedSequence(20261217).spawn(2000)`.

The two placebo regions load no outcome, so they run first. For the statistics that have no stored
frozen replicates (the pre-trend on R_P, the placebo and the pre-trend on R_P,psid), the frozen
stratified bootstrap (seed 20261209) runs again on covariates. Then the three outcome loads run, in
the brief's order, and R's checks run right after the first one, so a failure there leaves one
log row, not three.

Five asserts run before any file is written:

1. At unit weights every key of the FRW statistic equals the frozen statistic, within 1e-10.
2. Replicates 0 to 9 of the frozen scheme, drawn again on R: each fingerprint is the stored one,
   and at count weights the FRW statistic gives the stored values within 1e-8, except `att_A3` and
   `b_A3`, within 1e-6 (D8). A3's dropped terms equal the frozen arm's on each draw, and their
   count the stored `a3_dropped` (D8). On R_P the same for `delta_p` and `exp_p` against
   `placebo_boot.parquet`.
3. The regenerated frozen replicates reproduce `pretrend.md:20`, `psid.md:155`, `psid.md:156` and
   `psid.md:176` at the printed digits.
4. The access log keeps its old bytes and gains exactly the three pinned `granted` rows.
5. Every `data/processed/nsw/*.parquet` keeps its SHA-256.

Estimators and parquets work in $1,000s. The results file prints dollars. Each FRW parquet stores,
as JSON in its key-value metadata, `point` (the FRW statistic at unit weights) and `frozen_point`
(the frozen statistic on the full groups). `point` leaves out the `linalg_` flags, which the
frozen statistic lacks and which assert 1 requires to be 0. `frozen_point` leaves out the
`fingerprint` of the full groups.
"""

import dataclasses
import hashlib
import importlib.metadata
import json
import math
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from nsw_causal import arms, nsw, region_frames, weighted_arms
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.calibrate import CalibrationError
from nsw_causal.design import CONFIG
from nsw_causal.frw import Agreement, WStat, agreement, count_weights, frw_bootstrap
from nsw_causal.frw_stat import (
  frw_a2_a6_stat,
  frw_arm_stat,
  frw_placebo_stat,
  frw_pretrend_stat,
)
from nsw_causal.realdata import (
  ARMS_BOOT,
  EARNINGS_SCALE,
  Stat,
  _fingerprint,
  arm_stat,
  bootstrap_groups,
  outcome_vector,
  placebo_stat,
  pretrend_stat,
  summarize_boot,
)
from nsw_causal.region_frames import REGIONS, RegionSpec, covariate_frame
from nsw_causal.sampledef import a2_a6_stat

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / 'reports' / 'nsw' / 'results'
PROCESSED_DIR = ROOT / 'data' / 'processed' / 'nsw'
OUTPUT = RESULTS_DIR / 'frw.md'
COMMAND = 'uv run python scripts/nsw_frw.py'
PURPOSE = 'post-G5 exploratory fractional-random-weight bootstrap (R18)'
LALONDE_SAMPLES = ('lalonde treated', 'lalonde control')
LOADS = (('treated', 'control', 'cps'), ('treated', 'control', 'psid'), LALONDE_SAMPLES)

N_BOOT = 2000
FRW_SEED = 20261217  # D5
FROZEN_SEED = 20261209  # the frozen stratified bootstrap
MC_SEED = 20261218  # D4: the Monte Carlo SE of each endpoint
K = 3.0  # D4
LEVELS = (0.90, 0.95)
POINT_TOL = 1e-10  # assert 1, $1,000s
COUNT_TOL = 1e-8  # assert 2, $1,000s
# D8: the frozen A3 solver stops at a balance error just under 1e-6, which leaves its weights about
# 7e-9 off the exact solution. Only A3 is loosened. A3's count of dropped terms must match exactly.
A3_TOL = 1e-6
COUNT_TOLS: dict[str, float] = {'att_A3': A3_TOL, 'b_A3': A3_TOL, 'a3_dropped': 0.0}
N_COUNT_CHECK = 10  # assert 2: replicates 0 to 9
G10_LIMIT = 20
SIGNIFICANT = 6  # the frozen results files print 6 significant figures
POINT_KEY = 'point'
FROZEN_POINT_KEY = 'frozen_point'
WITHHELD_TEXT = 'withheld (R4)'
NOT_OK = 'no (a finding, D7)'

# psid.md:13 and :14.
R_P_PSID = dataclasses.replace(
  REGIONS['R_psid'],
  name='R_P,psid',
  region_file='region_placebo_psid.parquet',
  region_sha256='dc2b6cc92aa8f7991317b02c4d8f9ca53ae33bfe60449d8a2fe1802de80270d2',
  stored_boot='',
  sizes={'treated': 71, 'control': 79, 'comparison': 1051},
)

ARM_COLUMNS = ('bench', 'bench_adj', *(f'{p}_{arm}' for arm in ARMS_BOOT for p in ('att', 'b')))
PLACEBO_COLUMNS = ('delta_p', 'exp_p', 'pretrend')


@dataclass(frozen=True)
class Run:
  """One region's rerun: its statistic, the load that gives its outcomes, its printed columns."""

  spec: RegionSpec
  statistic: str  # 'arms', 'a2_a6' or 'placebo'
  outcomes: str | None  # 'cps', 'psid' or 'lalonde'; None when no outcome is read
  columns: tuple[str, ...]
  regenerated: tuple[str, ...] = ()  # frozen statistics with no stored replicates


RUNS: dict[str, Run] = {
  'R': Run(REGIONS['R'], 'arms', 'cps', ARM_COLUMNS),
  'R_psid': Run(REGIONS['R_psid'], 'arms', 'psid', ARM_COLUMNS),
  'R_L': Run(REGIONS['R_L'], 'a2_a6', 'lalonde', ('bench', 'att_A2', 'b_A2', 'att_A6', 'b_A6')),
  'R_P': Run(REGIONS['R_P'], 'placebo', None, PLACEBO_COLUMNS, ('pretrend',)),
  'R_P,psid': Run(R_P_PSID, 'placebo', None, PLACEBO_COLUMNS, ('placebo', 'pretrend')),
}
NO_OUTCOME = tuple(region for region, run in RUNS.items() if run.outcomes is None)
AGREEMENT_REGIONS = ('R', 'R_P', 'R_L')  # D4: CPS-SSA-1
A1_REGIONS = ('R', 'R_psid')
WITHHELD: dict[str, tuple[str, ...]] = {'R_P,psid': ('delta_p', 'pretrend')}  # R4
# Assert 2: the stored columns that the FRW statistic must give at count weights.
COUNT_CHECK: dict[str, tuple[str, ...]] = {
  'R': ('fingerprint', *ARM_COLUMNS, 'a3_dropped'),
  'R_P': ('delta_p', 'exp_p'),
}
FROZEN_PARTS: dict[str, Callable[[pl.DataFrame], Stat]] = {
  'placebo': placebo_stat,
  'pretrend': pretrend_stat,
}


@dataclass(frozen=True)
class Record:
  """A frozen results row, as printed: `printed` maps a `summarize_boot` key to its text."""

  column: str
  source: str
  printed: dict[str, str]


def _printed(point, lo90, hi90, lo95, hi95, boot_sd, n_failed) -> dict[str, str]:
  return {
    'point': point,
    'lo90': lo90,
    'hi90': hi90,
    'lo95': lo95,
    'hi95': hi95,
    'boot_sd': boot_sd,
    'n_failed': n_failed,
  }


# Assert 3: the four hand-checked rows (dollars).
RECORDS: dict[str, tuple[Record, ...]] = {
  'R_P': (
    Record(
      'pretrend',
      'pretrend.md:20',
      _printed('-464.583', '-1074.17', '159.327', '-1184.03', '260.779', '375.912', '0'),
    ),
  ),
  'R_P,psid': (
    Record(
      'delta_p',
      'psid.md:155',
      _printed('-2761.59', '-3917.6', '-1585.22', '-4216.35', '-1431.2', '695.74', '44'),
    ),
    Record(
      'exp_p',
      'psid.md:156',
      _printed('-388.045', '-1522.15', '832.595', '-1773.31', '1139.6', '724.184', '0'),
    ),
    Record(
      'pretrend',
      'psid.md:176',
      _printed('-2008.14', '-3227.95', '-818.625', '-3458.38', '-604.298', '723.05', '44'),
    ),
  ),
}

LABELS: dict[str, str] = {
  'bench': 'benchmark: treated mean minus control mean',
  'bench_adj': 'adjusted benchmark `bench_adj` (plan 2, G9 check)',
  **{f'att_{arm}': f'ATT of {arm}' for arm in ARMS_BOOT},
  **{f'b_{arm}': f'b̂ of {arm}' for arm in ARMS_BOOT},
  'delta_p': 'A2 placebo contrast (RE75)',
  'exp_p': 'experimental contrast (RE75)',
  'pretrend': 'A2 pre-trend contrast (RE75 − RE74)',
}
TITLES: dict[str, str] = {
  'R': 'CPS-SSA-1, the frozen bootstrap arms and the benchmark',
  'R_psid': 'PSID-1, the frozen bootstrap arms and the benchmark',
  'R_L': "LaLonde's full male sample with CPS-SSA-1, A2, A6 and the benchmark",
  'R_P': 'the CPS-SSA-1 placebo region, the placebo and the pre-trend contrast',
  'R_P,psid': 'the PSID-1 placebo region, the placebo and the pre-trend contrast',
}
UNITS: dict[str, str] = {
  'arms': 'RE78',
  'a2_a6': 'RE78',
  'placebo': 'RE75 (the placebo and the experimental contrast) and of RE75 − RE74 (the pre-trend)',
}


# Files.


def file_stem(region: str) -> str:
  return region.replace(',', '_')


def frw_path(region: str) -> Path:
  return RESULTS_DIR / f'boot_frw_{file_stem(region)}.parquet'


def frozen_path(region: str) -> Path:
  """The frozen replicates that this script regenerates on covariates (R_P and R_P,psid)."""
  return RESULTS_DIR / f'boot_frozen_{file_stem(region)}.parquet'


def load_frw(region: str) -> pl.DataFrame:
  """The FRW replicates of `region`, `boot_frw_<region>.parquet`, in $1,000s."""
  return pl.read_parquet(frw_path(region))


def load_points(region: str) -> tuple[dict[str, float], dict[str, float]]:
  """`point` (the FRW statistic at unit weights) and `frozen_point` (the frozen statistic on the
  full groups), as the run stored them in the metadata of `boot_frw_<region>.parquet`."""
  meta = pl.read_parquet_metadata(frw_path(region))
  return json.loads(meta[POINT_KEY]), json.loads(meta[FROZEN_POINT_KEY])


def stored_frame(region: str) -> pl.DataFrame | None:
  """The stored frozen replicates of `region`, sorted by `rep`, or None when there are none."""
  name = RUNS[region].spec.stored_boot
  return pl.read_parquet(RESULTS_DIR / name).sort('rep') if name else None


def combine_frozen(stored: pl.DataFrame | None, regenerated: pl.DataFrame | None) -> pl.DataFrame:
  """The stored and the regenerated frozen replicates, joined by `rep` and sorted by it.

  Raises `ValueError` when neither exists, when the two share a column other than `rep`, or when
  they do not hold the same replicates.
  """
  parts = [part for part in (stored, regenerated) if part is not None]
  if not parts:
    raise ValueError('no frozen replicates')
  out = parts[0]
  for part in parts[1:]:
    clash = sorted(set(out.columns).intersection(part.columns).difference({'rep'}))
    if clash:
      raise ValueError(f'the frozen files share the columns {clash}')
    joined = out.join(part, on='rep', how='inner', validate='1:1')
    if not joined.height == out.height == part.height:
      raise ValueError('the frozen files do not hold the same replicates (rep)')
    out = joined
  return out.sort('rep')


def frozen_draws(region: str) -> pl.DataFrame:
  """The frozen replicates of `region`: the stored parquet, joined by `rep` with
  `boot_frozen_<region>.parquet` where the script regenerated statistics."""
  regenerated = pl.read_parquet(frozen_path(region)) if RUNS[region].regenerated else None
  return combine_frozen(stored_frame(region), regenerated)


# The statistics.


def _re75(frame: pl.DataFrame) -> np.ndarray:
  return frame.get_column('re75').to_numpy().astype(np.float64) / EARNINGS_SCALE


def merged(*stats: Callable[[dict], dict[str, float]]) -> Callable[[dict], dict[str, float]]:
  """One statistic that returns the keys of each of `stats`. A shared key raises `ValueError`."""

  def stat(arg: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in stats:
      values = part(arg)
      clash = sorted(set(values).intersection(out))
      if clash:
        raise ValueError(f'the merged statistics share the keys {clash}')
      out |= values
    return out

  return stat


def frw_stat(region: str, frame: pl.DataFrame, y: np.ndarray | None = None) -> WStat:
  """The FRW statistic of `region` (`RUNS`): weights per group in, the frozen keys out."""
  run = RUNS[region]
  match run.statistic:
    case 'arms':
      return frw_arm_stat(frame, y, ARMS_BOOT, with_benchmark=True)
    case 'a2_a6':
      basis, basis_d = phi(frame, run.spec.phi_terms), phi(frame, run.spec.phi_d_terms)
      return frw_a2_a6_stat(frame, basis, basis_d, y, _re75(frame))
    case 'placebo':
      return merged(frw_placebo_stat(frame), frw_pretrend_stat(frame))
  raise ValueError(f'unknown statistic {run.statistic!r}')


def frozen_stat(region: str, frame: pl.DataFrame, y: np.ndarray | None = None) -> Stat:
  """The frozen statistic of `region`: a draw of positions per group in."""
  run = RUNS[region]
  match run.statistic:
    case 'arms':
      return arm_stat(frame, y, ARMS_BOOT, with_benchmark=True)
    case 'a2_a6':
      basis, basis_d = phi(frame, run.spec.phi_terms), phi(frame, run.spec.phi_d_terms)
      return a2_a6_stat(basis, basis_d, y, _re75(frame))
    case 'placebo':
      return merged(placebo_stat(frame), pretrend_stat(frame))
  raise ValueError(f'unknown statistic {run.statistic!r}')


def regenerated_stat(region: str, frame: pl.DataFrame) -> Stat:
  """The frozen statistics of `region` that have no stored replicates."""
  names = RUNS[region].regenerated
  if not names:
    raise ValueError(f'{region}: no frozen statistic to regenerate; its replicates are stored')
  return merged(*(FROZEN_PARTS[name](frame) for name in names))


def unit_weights(groups: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
  return {key: np.ones(np.asarray(positions).size) for key, positions in groups.items()}


def run_frw(groups: dict[str, np.ndarray], stat: WStat) -> pl.DataFrame:
  """The FRW replicates (D5): 2,000, seed 20261217."""
  return frw_bootstrap(groups, stat, N_BOOT, seed=FRW_SEED)


def run_frozen(groups: dict[str, np.ndarray], stat: Stat) -> pl.DataFrame:
  """The frozen stratified replicates: 2,000, seed 20261209."""
  return stratified_bootstrap(groups, stat, N_BOOT, seed=FROZEN_SEED)


# Assert 1: the points.


def comparable(point: Mapping[str, float]) -> dict[str, float]:
  """`point` without `fingerprint` and the `linalg_` flags: the keys both statistics share."""
  return {k: v for k, v in point.items() if k != 'fingerprint' and not k.startswith('linalg_')}


def point_errors(
  frw_point: Mapping[str, float], frozen_point: Mapping[str, float], tol: float = POINT_TOL
) -> list[str]:
  """The faults of the FRW point (unit weights) against the frozen point (full groups)."""
  errors = [
    f'{key}: a LinAlgError at unit weights'
    for key, value in frw_point.items()
    if key.startswith('linalg_') and value != 0.0
  ]
  new, old = comparable(frw_point), comparable(frozen_point)
  if new.keys() != old.keys():
    errors.append(
      f'the keys differ: FRW only {sorted(new.keys() - old.keys())}, '
      f'frozen only {sorted(old.keys() - new.keys())}'
    )
  for key in old:
    if key not in new:
      continue
    a, b = float(new[key]), float(old[key])
    if math.isnan(a) != math.isnan(b):
      errors.append(f'{key}: NaN in one point and not in the other')
    elif not math.isnan(a) and not abs(a - b) <= tol:
      errors.append(f'{key}: the FRW point differs from the frozen point by {abs(a - b):.3g}')
  return errors


def largest_point_gap(frw_point: Mapping[str, float], frozen_point: Mapping[str, float]) -> float:
  new, old = comparable(frw_point), comparable(frozen_point)
  gaps = [
    abs(float(new[k]) - float(old[k]))
    for k in old
    if k in new and math.isfinite(new[k]) and math.isfinite(old[k])
  ]
  return max(gaps, default=0.0)


# Assert 2: the first replicates of the frozen scheme at count weights.


def frozen_draws_of(groups: dict[str, np.ndarray], n: int) -> list[dict[str, np.ndarray]]:
  """The draws of replicates 0 to n - 1 of the frozen scheme (seed 20261209)."""
  seen: list[dict[str, np.ndarray]] = []

  def record(draw: dict[str, np.ndarray]) -> dict[str, float]:
    seen.append({key: np.asarray(value).copy() for key, value in draw.items()})
    return {'fingerprint': _fingerprint(draw)}

  stratified_bootstrap(groups, record, n, seed=FROZEN_SEED)
  return seen


def count_weight_frame(
  groups: dict[str, np.ndarray], draws: Sequence[dict[str, np.ndarray]], stat: WStat
) -> pl.DataFrame:
  """`rep`, `fingerprint` and the FRW statistic at the count weights of each draw."""
  return pl.DataFrame(
    [
      {'rep': rep, 'fingerprint': _fingerprint(draw), **stat(count_weights(groups, draw))}
      for rep, draw in enumerate(draws)
    ]
  )


def count_weight_gaps(
  new: pl.DataFrame, stored: pl.DataFrame, columns: Sequence[str]
) -> dict[str, float]:
  """Per column, the largest |new - stored| over the first `new.height` stored replicates.

  `inf` when the two have NaN in different replicates. Raises `ValueError` when `new` does not
  hold the first stored replicates.
  """
  new = new.sort('rep')
  old = stored.sort('rep').head(new.height)
  if new.get_column('rep').to_list() != old.get_column('rep').to_list():
    raise ValueError('the regenerated replicates are not the first stored ones (rep)')
  gaps = {}
  for column in columns:
    a = new.get_column(column).cast(pl.Float64).fill_null(math.nan).to_numpy()
    b = old.get_column(column).cast(pl.Float64).fill_null(math.nan).to_numpy()
    if not np.array_equal(np.isnan(a), np.isnan(b)):
      gaps[column] = math.inf
      continue
    finite = ~np.isnan(a)
    gaps[column] = float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.0
  return gaps


def count_errors(gaps: Mapping[str, float], tol: float = COUNT_TOL) -> list[str]:
  """Assert 2's faults: a fingerprint that differs, or a gap above its column's limit (`tol`,
  or the D8 limit of `COUNT_TOLS`)."""
  errors = []
  for column, gap in gaps.items():
    if column == 'fingerprint':
      if gap != 0.0:
        errors.append('fingerprint: the regenerated draw is not the stored draw')
      continue
    limit = COUNT_TOLS.get(column, tol)
    if not gap <= limit:
      errors.append(f'{column}: differs from the stored value by {gap:.3g} (limit {limit:g})')
  return errors


def _dropped(fit: Callable[..., object], *args) -> list[str] | None:
  try:
    return list(fit(*args).info['dropped'])
  except CalibrationError:
    return None


def a3_dropped_lists(
  frame: pl.DataFrame, groups: dict[str, np.ndarray], draws: Sequence[dict[str, np.ndarray]]
) -> tuple[list[list[str] | None], list[list[str] | None]]:
  """A3's dropped terms on each draw: the frozen arm on the drawn rows, and the weighted arm at
  the draw's count weights, as `frw_arm_stat` fits it. None where the fit fails. A3's weights
  and its dropped terms never read y, so y is zero here."""
  t, k = groups['treated'], groups['comparison']
  frame_t, frame_k, y_k = frame[t], frame[k], np.zeros(k.size)
  old, new = [], []
  for draw in draws:
    u = count_weights(groups, draw)
    dt, dk = draw['treated'], draw['comparison']
    old.append(
      _dropped(arms.a3_calibration, frame[dt], frame[dk], np.zeros(dk.size), CONFIG.phi_terms)
    )
    new.append(
      _dropped(
        weighted_arms.a3_w, frame_t, frame_k, y_k, CONFIG.phi_terms, u['treated'], u['comparison']
      )
    )
  return old, new


def dropped_errors(old: Sequence[list[str] | None], new: Sequence[list[str] | None]) -> list[str]:
  """D8: the replicates whose A3 dropped terms differ between the two fits."""
  return [
    f'replicate {rep}: A3 dropped {a} in the frozen fit and {b} at count weights'
    for rep, (a, b) in enumerate(zip(old, new, strict=True))
    if a != b
  ]


def arm_of(column: str) -> str | None:
  """The fit whose `fail_` and `linalg_` flags cover `column`, or None for a mean."""
  if column == 'delta_p':
    return 'A2'
  if column == 'pretrend':
    return 'pretrend'
  for prefix in ('att_', 'b_'):
    if column.startswith(prefix):
      return column.removeprefix(prefix)
  return None


def gaps_by_arm(gaps: Mapping[str, float]) -> dict[str, float]:
  """The largest gap per fit (a column that is no fit keeps its name), without `fingerprint`."""
  out: dict[str, float] = {}
  for column, gap in gaps.items():
    if column == 'fingerprint':
      continue
    key = arm_of(column) or column
    out[key] = max(out.get(key, 0.0), gap)
  return out


# Assert 3: the hand-checked rows.


def half_unit(text: str) -> float:
  """Half a unit in the last place of a value printed at 6 significant figures."""
  return 0.5 * 10.0 ** (math.floor(math.log10(abs(float(text)))) - (SIGNIFICANT - 1))


def _row(summary: pl.DataFrame, column: str) -> dict:
  rows = summary.filter(pl.col('column').eq(column))
  if rows.height != 1:
    raise ValueError(f'the summary has {rows.height} rows for {column!r}, not 1')
  return rows.row(0, named=True)


def record_errors(summary: pl.DataFrame, records: Sequence[Record]) -> list[str]:
  """The printed values of `records` that `summary` ($1,000s) does not give at their digits."""
  errors = []
  for record in records:
    row = _row(summary, record.column)
    for key, text in record.printed.items():
      if key == 'n_failed':
        if row['n_failed'] != int(text):
          errors.append(
            f'{record.column} n_failed: {row["n_failed"]} against {text} printed at {record.source}'
          )
        continue
      value = row[key] * EARNINGS_SCALE
      if not abs(value - float(text)) <= half_unit(text):
        errors.append(
          f'{record.column} {key}: {value:.6g} dollars against {text} printed at {record.source}'
        )
  return errors


def record_check(
  region: str, frozen_point: Mapping[str, float], regenerated: pl.DataFrame
) -> list[str]:
  """Assert 3 on the frozen replicates that `frozen_draws` gives once `regenerated` is written."""
  records = RECORDS[region]
  draws = combine_frozen(stored_frame(region), regenerated)
  summary = summarize_boot(dict(frozen_point), draws, [record.column for record in records])
  return [f'{region} (assert 3): {error}' for error in record_errors(summary, records)]


# Asserts 4 and 5.


def check_access_log(
  before: bytes, after: bytes, loads: Sequence[Sequence[str]] = LOADS, purpose: str = PURPOSE
) -> list[str]:
  """Assert 4: `before` is a byte prefix of `after`, and the new rows are exactly `loads`, in
  order, each `granted` with `purpose`. Returns the new rows."""
  if not after.startswith(before):
    raise AssertionError('ACCESS_LOG.md: an existing byte changed')
  rows = after[len(before) :].decode().splitlines()
  if len(rows) != len(loads):
    raise AssertionError(f'ACCESS_LOG.md gained {len(rows)} rows, not {len(loads)}: {rows}')
  for row, samples in zip(rows, loads, strict=True):
    cells = [cell.strip() for cell in row.strip().strip('|').split('|')]
    expected = [', '.join(samples), purpose, 'granted']
    if len(cells) != 5 or cells[1:4] != expected:
      raise AssertionError(f'ACCESS_LOG.md row {row!r} is not {expected}')
  return rows


def _sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def parquet_digests(folder: Path) -> dict[str, str]:
  return {path.name: _sha256(path) for path in sorted(folder.glob('*.parquet'))}


def changed_digests(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
  """Assert 5: the file names whose digest changed, appeared or disappeared."""
  return sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))


# The outcome loads.


def dw_outcomes(samples: Sequence[str]) -> pl.DataFrame:
  """One `nsw.load_outcomes` call (one log row), as `sample, row, y` with y in $1,000s."""
  loaded = nsw.load_outcomes(samples, PURPOSE, root=ROOT)
  return loaded.select('sample', 'row', pl.col('re78').truediv(EARNINGS_SCALE).alias('y'))


def lalonde_outcomes(values: Mapping[str, np.ndarray], cps: pl.DataFrame) -> pl.DataFrame:
  """As `nsw_new_estimates.py` builds them: the LaLonde men by file line, plus the CPS rows of
  the first load only."""
  parts = [
    pl.DataFrame(
      {
        'sample': pl.Series([sample] * np.asarray(v).size, dtype=nsw.SAMPLE_DTYPE),
        'row': pl.int_range(np.asarray(v).size, dtype=pl.UInt32, eager=True),
        'y': np.asarray(v, dtype=np.float64),
      }
    )
    for sample, v in values.items()
  ]
  return pl.concat([*parts, cps.filter(pl.col('sample').eq('cps'))])


def load_all_outcomes(after_cps: Callable[[pl.DataFrame], None]) -> dict[str, pl.DataFrame]:
  """The three loads of the brief, in order, keyed `cps`, `psid` and `lalonde`.

  `after_cps` runs between the first and the second load (R's checks), so a failure there stops
  the loads after one log row.
  """
  cps = dw_outcomes(LOADS[0])
  after_cps(cps)
  psid = dw_outcomes(LOADS[1])
  nsw.log_access(ROOT, LALONDE_SAMPLES, PURPOSE, 'granted')
  lalonde = region_frames.read_lalonde_outcomes(ROOT)  # already in $1,000s
  return {'cps': cps, 'psid': psid, 'lalonde': lalonde_outcomes(lalonde, cps)}


# D4: the agreement rule.


def agreement_plan() -> list[tuple[str, str, float]]:
  """(region, column, level) of each D4 row, in the order `agreements` gives them."""
  return [
    (region, column, level)
    for region in AGREEMENT_REGIONS
    for column in RUNS[region].columns
    for level in LEVELS
  ]


def agreements_for(
  frozen: pl.DataFrame, frw: pl.DataFrame, columns: Sequence[str]
) -> list[Agreement]:
  """D4 for each column at each level, on the replicates sorted by `rep`."""
  frozen, frw = frozen.sort('rep'), frw.sort('rep')
  found = []
  for column in columns:
    old = frozen.get_column(column).cast(pl.Float64).fill_null(math.nan).to_numpy()
    new = frw.get_column(column).cast(pl.Float64).fill_null(math.nan).to_numpy()
    for level in LEVELS:
      found.append(agreement(column, old, new, level, k=K, seed=MC_SEED))
  return found


def agreements() -> list[Agreement]:
  """D4 on R, R_P and R_L, from the committed parquets only."""
  found = []
  for region in AGREEMENT_REGIONS:
    found += agreements_for(frozen_draws(region), load_frw(region), RUNS[region].columns)
  return found


def endpoint_counts(found: Sequence[Agreement]) -> tuple[int, int]:
  """(endpoint checks that hold, endpoint checks): two per row."""
  passed = sum(
    int(abs(a.frw_lo - a.frozen_lo) <= a.tol_lo) + int(abs(a.frw_hi - a.frozen_hi) <= a.tol_hi)
    for a in found
  )
  return passed, 2 * len(found)


# The results file.


def dollars(value: float) -> str:
  """$1,000s in, dollars with cents out."""
  if not math.isfinite(value):
    return 'n/a'
  return f'{value * EARNINGS_SCALE:,.2f}'


def interval(lo: float, hi: float) -> str:
  if not (math.isfinite(lo) and math.isfinite(hi)):
    return 'n/a'
  return f'{dollars(lo)} to {dollars(hi)}'


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
  return '\n'.join(
    [
      '| ' + ' | '.join(header) + ' |',
      '|' + '|'.join('---' for _ in header) + '|',
      *('| ' + ' | '.join(row) + ' |' for row in rows),
    ]
  )


def table_header(region: str) -> tuple[str, ...]:
  header = (
    'quantity',
    'point (\\$)',
    'frozen 90% (\\$)',
    'frozen 95% (\\$)',
    'frozen failed',
    'FRW 90% (\\$)',
    'FRW 95% (\\$)',
    'FRW failed',
    'FRW LinAlgError',
  )
  return (*header, 'verdict') if region in WITHHELD else header


def region_rows(
  region: str, point: Mapping[str, float], frozen: pl.DataFrame, frw: pl.DataFrame
) -> list[list[str]]:
  """One row per column of `region`: the frozen point and both schemes' intervals and counts."""
  columns = RUNS[region].columns
  old = summarize_boot(dict(point), frozen, columns)
  new = summarize_boot(dict(point), frw, columns)
  rows = []
  for column in columns:
    a, b = _row(old, column), _row(new, column)
    arm = arm_of(column)
    linalg = 'n/a' if arm is None else f'{int(frw.get_column(f"linalg_{arm}").sum()):,}'
    row = [
      f'`{column}`, {LABELS[column]}',
      dollars(a['point']),
      interval(a['lo90'], a['hi90']),
      interval(a['lo95'], a['hi95']),
      f'{a["n_failed"]:,}',
      interval(b['lo90'], b['hi90']),
      interval(b['lo95'], b['hi95']),
      f'{b["n_failed"]:,}',
      linalg,
    ]
    if region in WITHHELD:
      row.append(WITHHELD_TEXT if column in WITHHELD[region] else 'n/a')
    rows.append(row)
  return rows


def _failed(draws: pl.DataFrame, column: str) -> int:
  values = draws.get_column(column).cast(pl.Float64).fill_null(math.nan).to_numpy()
  return int(np.sum(~np.isfinite(values)))


def g10_line(region: str, frozen: pl.DataFrame, frw: pl.DataFrame) -> str:
  """The columns of `region` with more than 20 failed replicates under either scheme, or ''."""
  items = [
    f'`{column}`: {_failed(draws, column):,} under the {scheme} scheme'
    for column in RUNS[region].columns
    for scheme, draws in (('frozen', frozen), ('FRW', frw))
    if _failed(draws, column) > G10_LIMIT
  ]
  if not items:
    return ''
  return (
    f'G10 (plan 2): more than {G10_LIMIT} failed replicates on {region}, '
    + ', '.join(items)
    + '. A reading of these estimates would be withheld, and this file gives no reading.'
  )


def a3_line(region: str, frozen: pl.DataFrame, frw: pl.DataFrame) -> str:
  def mean(draws: pl.DataFrame) -> float:
    values = draws.get_column('a3_dropped').cast(pl.Float64).fill_null(math.nan).to_numpy()
    return float(np.mean(values[np.isfinite(values)]))

  return (
    f'A3 dropped terms per replicate on {region}, mean (*exploratory*): frozen '
    f'{mean(frozen):.3f}, FRW {mean(frw):.3f}. A3 drops a term, in `calibrate.FALLBACK_ORDER`, '
    'when its balance problem has no solution.'
  )


def _frozen_source(region: str) -> str:
  run = RUNS[region]
  files = [f'`{run.spec.stored_boot}`'] if run.spec.stored_boot else []
  if run.regenerated:
    files.append(f'`{frozen_path(region).name}` (regenerated on covariates)')
  return ' and '.join(files)


def _intro(region: str) -> str:
  run = RUNS[region]
  return (
    f'*estimate*, in dollars of {UNITS[run.statistic]}. Frozen: {_frozen_source(region)}, '
    f'{N_BOOT:,} stratified replicates, seed {FROZEN_SEED}. FRW: `{frw_path(region).name}`, '
    f'{N_BOOT:,} replicates, seed {FRW_SEED}. `point` is the frozen statistic on the full groups. '
    'The FRW statistic at unit weights equals it within 1e-10 (assert 1). `failed` counts the '
    'replicates with no value (NaN). `FRW LinAlgError` counts the FRW replicates in which that '
    'fit raised `LinAlgError`. Each of them is also a failed replicate. `n/a` marks a quantity '
    'that is not a fit.'
  )


R4_TEXT = (
  'R4: the PSID-1 placebo verdict stays withheld. R_P,psid gets intervals and failed counts only. '
  'No row here gets a verdict label, though the placebo now has an FRW interval.'
)


def region_section(
  region: str, point: Mapping[str, float], frozen: pl.DataFrame, frw: pl.DataFrame
) -> str:
  parts = [
    f'## {region}: {TITLES[region]} (*exploratory*)',
    _intro(region),
    _table(table_header(region), region_rows(region, point, frozen, frw)),
  ]
  if 'a3_dropped' in frw.columns:
    parts.append(a3_line(region, frozen, frw))
  g10 = g10_line(region, frozen, frw)
  if g10:
    parts.append(g10)
  if region in WITHHELD:
    parts.append(R4_TEXT)
  return '\n\n'.join(parts)


AGREEMENT_HEADER = (
  'region',
  'quantity',
  'level',
  'frozen (\\$)',
  'FRW (\\$)',
  'gap lo (\\$)',
  'tol lo (\\$)',
  'gap hi (\\$)',
  'tol hi (\\$)',
  'within tolerance',
)


def agreement_table_rows(regions: Sequence[str], found: Sequence[Agreement]) -> list[list[str]]:
  return [
    [
      region,
      f'`{a.column}`',
      f'{a.level:.0%}',
      interval(a.frozen_lo, a.frozen_hi),
      interval(a.frw_lo, a.frw_hi),
      dollars(abs(a.frw_lo - a.frozen_lo)),
      dollars(a.tol_lo),
      dollars(abs(a.frw_hi - a.frozen_hi)),
      dollars(a.tol_hi),
      'yes' if a.ok else NOT_OK,
    ]
    for region, a in zip(regions, found, strict=True)
  ]


def agreement_section(found: Sequence[Agreement]) -> str:
  plan = agreement_plan()
  if [(column, level) for _, column, level in plan] != [(a.column, a.level) for a in found]:
    raise ValueError('the agreements are not the rows of `agreement_plan`')
  regions = [region for region, _, _ in plan]
  passed, total = endpoint_counts(found)
  failed = [(region, a) for region, a in zip(regions, found, strict=True) if not a.ok]
  if failed:
    findings = (
      f'{len(failed)} of {len(found)} rows {"fails" if len(failed) == 1 else "fail"}. Each is a '
      'finding, reported to Lowell (D7): '
      + ', '.join(f'{region} `{a.column}` at {a.level:.0%}' for region, a in failed)
      + '. Nothing was tuned.'
    )
  else:
    findings = 'No row fails.'
  return '\n\n'.join(
    [
      '## Agreement of the FRW and frozen intervals on CPS-SSA-1 (D4, *exploratory*)',
      'The rule (D4): for each endpoint of the percentile interval at 90% and at 95%, '
      '|FRW − frozen| ≤ 3·√(se_FRW² + se_frozen²). Each se is the SD (ddof 1) of that endpoint '
      f'over 1,000 resamples, with replacement, of the finite replicate values, seed {MC_SEED} '
      '(`frw.agreement`). It runs on R, R_P and R_L, the CPS-SSA-1 regions: every `att_` and '
      '`b_` column, `bench` and `bench_adj` on R (14), `delta_p`, `exp_p` and `pretrend` on R_P '
      '(3), and `att_A2`, `att_A6`, `b_A2`, `b_A6` and `bench` on R_L (5). That is 88 checks: '
      '22 columns, 2 levels and 2 endpoints. At k = 3 one or more may fail by chance alone '
      '(D7). A row holds when both its endpoints hold. `gap` is |FRW − frozen| and `tol` the '
      'bound, at each end. Each region is checked on its own replicates. *estimate*, dollars.',
      f'{passed} of {total} endpoint checks hold. {findings}',
      _table(AGREEMENT_HEADER, agreement_table_rows(regions, found)),
    ]
  )


def a1_linalg_line(frw: Mapping[str, pl.DataFrame], frozen: Mapping[str, pl.DataFrame]) -> str:
  """Whether any A1 fit raised `LinAlgError` under either scheme, on R and R_psid."""
  for region in A1_REGIONS:
    if frozen[region].height != N_BOOT:
      raise ValueError(f'{region}: the stored frozen replicates are not all {N_BOOT:,}')
  counts = {region: int(frw[region].get_column('linalg_A1').sum()) for region in A1_REGIONS}
  heights = {region: frw[region].height for region in A1_REGIONS}
  if not any(counts.values()):
    frw_text = (
      'under the FRW scheme no A1 fit raised `LinAlgError`, in the '
      f'{heights["R"]:,} replicates on R or the {heights["R_psid"]:,} on R_psid.'
    )
  else:
    frw_text = (
      f'under the FRW scheme A1 raised `LinAlgError` in {counts["R"]:,} of {heights["R"]:,} '
      f'replicates on R and in {counts["R_psid"]:,} of {heights["R_psid"]:,} on R_psid. Each '
      'counts as a failed replicate.'
    )
  failed = {region: int(frozen[region].get_column('fail_A1').sum()) for region in A1_REGIONS}
  return (
    f'A1 and `LinAlgError` (*exploratory*): {frw_text} Under the frozen scheme no A1 fit raised '
    'it either. `realdata.arm_stat` catches only `simrun.ARM_FAILURES`, which leaves out '
    '`LinAlgError`, so such a fit would have stopped the frozen run. The stored replicates hold '
    f'all {N_BOOT:,} on R and on R_psid, with `fail_A1` = {failed["R"]} on R and '
    f'{failed["R_psid"]} on R_psid. `simrun.ARM_FAILURES` is unchanged.'
  )


@dataclass(frozen=True)
class Checks:
  """The values of the five asserts that the results file prints."""

  point_gaps: dict[str, float]  # assert 1, per region, $1,000s
  count_gaps: dict[str, dict[str, float]]  # assert 2, per region and fit, $1,000s
  fingerprints: int  # assert 2 on R: fingerprints equal to the stored ones
  dropped: int  # assert 2 on R: draws whose A3 dropped terms are the frozen arm's (D8)
  records: tuple[str, ...]  # assert 3: the sources reproduced
  n_digests: int  # assert 5
  seconds: dict[str, float]


def _gaps(values: Mapping[str, float]) -> str:
  return ', '.join(f'{key} {value:.2g}' for key, value in values.items())


def checks_section(checks: Checks) -> str:
  count = '. '.join(f'On {region}: {_gaps(gaps)}' for region, gaps in checks.count_gaps.items())
  records = ', '.join(f'`{source}`' for source in checks.records)
  seconds = ', '.join(f'{region} {value:.0f} s' for region, value in checks.seconds.items())
  return '\n\n'.join(
    [
      '## Checks before any file was written (*exploratory*)',
      'All five asserts of plan 6, Task 4 Step 4 passed before any file was written. The '
      'differences are in \\$1,000s and are *closed form* checks of the code.',
      '\n'.join(
        [
          '1. Unit weights: every key of the FRW statistic equals the frozen statistic on the '
          'full groups (`realdata.arm_stat`, `placebo_stat`, `pretrend_stat`, '
          f'`sampledef.a2_a6_stat`) within {POINT_TOL:g}. Largest difference: '
          f'{_gaps(checks.point_gaps)}.',
          f'2. Count weights: replicates 0 to {N_COUNT_CHECK - 1} of the frozen scheme were drawn '
          f'again (`stratified_bootstrap`, seed {FROZEN_SEED}). On R, {checks.fingerprints} of '
          f'{N_COUNT_CHECK} fingerprints equal the stored `fingerprint`. At the count weights of '
          'each draw the FRW statistic gives the stored values (`boot_r_cps_step6.parquet` on R, '
          f'`placebo_boot.parquet` on R_P) within {COUNT_TOL:g}, and `att_A3` and `b_A3` within '
          f"{A3_TOL:g} (D8). A3's dropped terms are the frozen arm's on {checks.dropped} of "
          f'{N_COUNT_CHECK} draws, and their counts the stored `a3_dropped` (D8). Largest '
          f'difference per fit: {count}.',
          '3. Records: the frozen replicates regenerated on covariates reproduce '
          f'{records} at the printed digits.',
          '4. The access log kept its old bytes and gained exactly the three `granted` rows of '
          'the header.',
          f'5. Every `data/processed/nsw/*.parquet` ({checks.n_digests} files) kept its SHA-256.',
        ]
      ),
      f'Run time of the {N_BOOT:,} replicates (FRW, and frozen where regenerated): {seconds}.',
    ]
  )


def _git(*args: str) -> str:
  return subprocess.run(
    ['git', *args], cwd=ROOT, check=True, capture_output=True, text=True
  ).stdout.strip()


def _raw_digests() -> list[str]:
  lines = []
  for folder in (ROOT / nsw.RAW_DIR, ROOT / region_frames.RAW_LALONDE):
    sums = dict(
      reversed(line.split()) for line in (folder / 'SHA256SUMS').read_text().splitlines() if line
    )
    for name in sorted(sums):
      actual = _sha256(folder / name)
      if actual != sums[name]:
        raise AssertionError(f'{folder / name} has SHA-256 {actual}, not {sums[name]}')
      lines.append(f'  - `{folder.relative_to(ROOT) / name}` `{actual}`')
  return lines


def _region_digests() -> list[str]:
  lines = []
  for region, run in RUNS.items():
    actual = _sha256(PROCESSED_DIR / run.spec.region_file)
    if actual != run.spec.region_sha256:
      raise AssertionError(f'{run.spec.region_file} has SHA-256 {actual}')
    lines.append(f'  - {region}: `{run.spec.region_file}` `{actual}`')
  return lines


def header(head: str, log_rows: Sequence[str]) -> str:
  packages = ', '.join(
    f'{name} {importlib.metadata.version(name)}' for name in ('numpy', 'polars', 'scipy')
  )
  logged = '\n'.join(f'  - `{row.strip()}`' for row in log_rows)
  raw = '\n'.join(_raw_digests())
  regions = '\n'.join(_region_digests())
  return f"""# The frozen statistics with fractional random weights (after G5, *exploratory*)

Written by `scripts/nsw_frw.py` (plan 6, Task 4), requirement 18 of `specs/nsw-benchmark.md`.
Every number here is *exploratory*. The analysis is logged in `DEVIATIONS.md` ("After G5", the row
dated 2026-12-08 on the FRW rerun), which was committed before the loads. No frozen value, verdict,
region file or earlier results file changes, and no new number gets a verdict. Every number names
its region: R, R_psid, R_L, R_P or R_P,psid. The PSID-1 placebo verdict on R_P,psid stays
withheld (R4): that region gets intervals and failed counts only, and its placebo and pre-trend
rows read "{WITHHELD_TEXT}".

- Command: `{COMMAND}`, run from git HEAD `{head}`. The script and these results are committed on
  top of it.
- Packages: {packages}.
- Outcome loads, purpose `{PURPOSE}`, in this order. Each wrote one `granted` row in
  `ACCESS_LOG.md`. One load serves several statistics. R_P and R_P,psid load no outcome.
  1. `treated, control, cps` through `nsw.load_outcomes`: R and the CPS men of R_L.
  2. `treated, control, psid` through `nsw.load_outcomes`: R_psid.
  3. `lalonde treated, lalonde control`: `nsw.log_access` wrote the row before
     `region_frames.read_lalonde_outcomes` read the two LaLonde files. R_L.
- The three rows, as logged:
{logged}
- Raw files (SHA-256, *closed form*, checked against their `SHA256SUMS`):
{raw}
- Region files (SHA-256, *closed form*, checked against the pinned digests):
{regions}
- The FRW scheme (D5): replicate r uses child r of `np.random.SeedSequence({FRW_SEED})`
  `.spawn({N_BOOT})`. Each man gets an Exp(1) draw divided by the mean of the draws in his group
  (`treated`, `control` or `comparison`), the groups drawn in sorted key order. So every man keeps
  a strictly positive weight, the weights of each group have mean 1, and the group sizes stay
  fixed. A fit that raises one of `sampledef.FAILURES`, which includes `LinAlgError`, gives NaN
  for that fit and counts as a failed replicate. The other fits of that replicate stay.
  `simrun.ARM_FAILURES` and the frozen statistics are unchanged.
- The frozen scheme: `bootstrap.stratified_bootstrap`, {N_BOOT:,} replicates, seed {FROZEN_SEED},
  groups from `realdata.bootstrap_groups`. The stored replicates are `boot_r_cps_step6.parquet`
  (R), `boot_r_psid.parquet` (R_psid), `boot_r_lalonde.parquet` (R_L) and `placebo_boot.parquet`
  (the placebo on R_P). The script ran the frozen bootstrap again on covariates for the statistics
  with no stored replicates: the pre-trend on R_P (`boot_frozen_R_P.parquet`) and the placebo and
  the pre-trend on R_P,psid (`boot_frozen_R_P_psid.parquet`).
- Intervals: percentile intervals at 90% and 95% over the finite replicates, for both schemes
  (`realdata.summarize_boot`).
- The agreement rule (D4, with D7): on R, R_P and R_L, for each endpoint, |FRW − frozen| ≤
  3·√(se_FRW² + se_frozen²), each se from 1,000 resamples of the finite replicate values, seed
  {MC_SEED}. 88 checks in all. A failed row is a finding, printed and reported, and nothing is
  tuned.
- Source: Xu, Gotwalt, Hong, King and Meeker (2020), "Applications of the fractional-random-weight
  bootstrap", *The American Statistician* 74(4), 345–358, read in full as the authors' accepted
  manuscript (`specs/nsw-refrences.md`). Their weight vector is a uniform Dirichlet draw multiplied
  by n, which Exp(1) draws divided by their mean give (their eq. (3)). They state the scheme for
  data in which some resamples leave a parameter inestimable, such as logistic regression with
  rare events, because every unit keeps a positive weight in every replicate. They draw one weight
  vector over all units, and their intervals are bias-corrected percentile intervals. The
  normalization within each group, its use with the stratified groups and the plain percentile
  intervals are the project's adaptation, which the paper does not discuss.
- Replicates: `reports/nsw/results/boot_frw_<region>.parquet` (R_P,psid as `R_P_psid`), one row
  per replicate, in \\$1,000s, with `fail_<fit>` and `linalg_<fit>` flags. The key-value metadata
  holds `point` (the FRW statistic at unit weights) and `frozen_point` (the frozen statistic on the
  full groups) as JSON. `point` leaves out the `linalg_` flags, which are 0 at unit weights, and
  `frozen_point` leaves out the `fingerprint` of the full groups.
- Units: the estimators work in \\$1,000s. The tables print 1982 dollars, with cents.
- Labels: every point, interval and count of failed replicates is an *estimate*, and
  *exploratory*. The seeds, the replicate counts and k = 3 are *assumption*s. The digests and
  group sizes are *closed form*.
- Same population: within a region, the estimate, the benchmark and the bias come from one
  region and one replicate. The regions are set side by side and are never combined.
- G10: an estimate with more than {G10_LIMIT} failed replicates gets no reading. This file gives
  no reading on any region. The failed counts print beside each interval.
"""


def render(
  head: str,
  log_rows: Sequence[str],
  checks: Checks,
  points: Mapping[str, Mapping[str, float]],
  frozen: Mapping[str, pl.DataFrame],
  frw: Mapping[str, pl.DataFrame],
  found: Sequence[Agreement],
) -> str:
  """The results file. `points` holds each region's frozen point, `found` the D4 rows."""
  parts = [header(head, log_rows), checks_section(checks)]
  parts += [region_section(region, points[region], frozen[region], frw[region]) for region in RUNS]
  parts.append(agreement_section(found))
  parts.append(
    '## A1 and `LinAlgError` under both schemes (*exploratory*)\n\n'
    + a1_linalg_line(frw, {region: frozen[region] for region in A1_REGIONS})
  )
  return '\n\n'.join(part.strip('\n') for part in parts) + '\n'


# The run.


@dataclass(frozen=True)
class Prepared:
  """Assert 1 and assert 2 on one region, before its 2,000 replicates."""

  point: dict[str, float]  # comparable FRW point at unit weights
  frozen_point: dict[str, float]  # comparable frozen point on the full groups
  point_gap: float
  count_gaps: dict[str, float]
  faults: list[str]
  dropped_equal: int | None = None  # D8, on R: draws whose A3 dropped terms agree


def prepare(region: str, frame: pl.DataFrame, y: np.ndarray | None) -> Prepared:
  """The two points of `region` (assert 1) and, on R and R_P, assert 2."""
  groups = bootstrap_groups(frame)
  new = frw_stat(region, frame, y)(unit_weights(groups))
  old = frozen_stat(region, frame, y)(groups)
  faults = [f'{region} (assert 1): {error}' for error in point_errors(new, old)]
  gaps: dict[str, float] = {}
  if region in COUNT_CHECK:
    draws = frozen_draws_of(groups, N_COUNT_CHECK)
    found = count_weight_frame(groups, draws, frw_stat(region, frame, y))
    gaps = count_weight_gaps(found, stored_frame(region), COUNT_CHECK[region])
    faults += [f'{region} (assert 2): {error}' for error in count_errors(gaps)]
    if 'a3_dropped' in COUNT_CHECK[region]:
      old_lists, new_lists = a3_dropped_lists(frame, groups, draws)
      faults += [f'{region} (assert 2): {e}' for e in dropped_errors(old_lists, new_lists)]
      equal = sum(a == b for a, b in zip(old_lists, new_lists, strict=True))
      return Prepared(
        comparable(new), comparable(old), largest_point_gap(new, old), gaps, faults, equal
      )
  return Prepared(comparable(new), comparable(old), largest_point_gap(new, old), gaps, faults)


@dataclass(frozen=True)
class Result:
  frw: pl.DataFrame
  regenerated: pl.DataFrame | None
  seconds: float


def bootstrap(region: str, frame: pl.DataFrame, y: np.ndarray | None) -> Result:
  """The 2,000 FRW replicates of `region`, and its regenerated frozen replicates, if any."""
  groups = bootstrap_groups(frame)
  start = time.perf_counter()
  draws = run_frw(groups, frw_stat(region, frame, y))
  regenerated = None
  if RUNS[region].regenerated:
    regenerated = run_frozen(groups, regenerated_stat(region, frame))
  return Result(draws, regenerated, time.perf_counter() - start)


def _stop_on(faults: Sequence[str]) -> None:
  if faults:
    raise AssertionError('checks failed before any write:\n' + '\n'.join(faults))


def _print_prepared(region: str, prepared: Prepared) -> None:
  text = f'{region}: assert 1 largest gap {prepared.point_gap:.3g}'
  if prepared.count_gaps:
    fingerprint = prepared.count_gaps.get('fingerprint')
    by_arm = ', '.join(f'{k} {v:.3g}' for k, v in gaps_by_arm(prepared.count_gaps).items())
    text += f' | assert 2 largest gap per fit: {by_arm}'
    if fingerprint is not None:
      text += f' | fingerprint gap {fingerprint:g}'
  if prepared.dropped_equal is not None:
    text += f' | A3 dropped terms equal on {prepared.dropped_equal} of {N_COUNT_CHECK} draws'
  print(text, flush=True)


def _print_result(region: str, result: Result) -> None:
  flags = {
    name: int(result.frw.get_column(name).sum())
    for name in result.frw.columns
    if name.startswith(('fail_', 'linalg_')) and result.frw.get_column(name).sum() > 0
  }
  print(f'{region}: FRW {result.seconds:.0f} s, nonzero flags {flags or "none"}', flush=True)


def main() -> None:
  log_path = ROOT / nsw.ACCESS_LOG
  log_before = log_path.read_bytes()
  digests_before = parquet_digests(PROCESSED_DIR)
  head = _git('rev-parse', 'HEAD')
  frames = {region: covariate_frame(run.spec, ROOT) for region, run in RUNS.items()}
  for region, frame in frames.items():
    sizes = {key: int(value.size) for key, value in bootstrap_groups(frame).items()}
    if sizes != RUNS[region].spec.sizes:
      raise AssertionError(f'{region}: group sizes {sizes}, not {RUNS[region].spec.sizes}')

  prepared: dict[str, Prepared] = {}
  results: dict[str, Result] = {}
  sources: list[str] = []
  # The placebo regions load no outcome: all their checks run before the first load.
  for region in NO_OUTCOME:
    prepared[region] = prepare(region, frames[region], None)
    _print_prepared(region, prepared[region])
    _stop_on(prepared[region].faults)
    results[region] = bootstrap(region, frames[region], None)
    _print_result(region, results[region])
    _stop_on(record_check(region, prepared[region].frozen_point, results[region].regenerated))
    sources += [record.source for record in RECORDS[region]]
  print('asserts 1 to 3 passed on the placebo regions; loading outcomes', flush=True)

  ys: dict[str, np.ndarray] = {}

  def check_r(cps: pl.DataFrame) -> None:
    ys['R'] = outcome_vector(frames['R'], cps)
    prepared['R'] = prepare('R', frames['R'], ys['R'])
    _print_prepared('R', prepared['R'])
    _stop_on(prepared['R'].faults)

  outcomes = load_all_outcomes(check_r)
  log_rows = check_access_log(log_before, log_path.read_bytes())  # assert 4
  print('access log: three granted rows added', flush=True)
  for region in ('R_psid', 'R_L'):
    ys[region] = outcome_vector(frames[region], outcomes[RUNS[region].outcomes])
    prepared[region] = prepare(region, frames[region], ys[region])
    _print_prepared(region, prepared[region])
    _stop_on(prepared[region].faults)
  for region in ('R', 'R_psid', 'R_L'):
    results[region] = bootstrap(region, frames[region], ys[region])
    _print_result(region, results[region])

  changed = changed_digests(digests_before, parquet_digests(PROCESSED_DIR))  # assert 5
  if changed:
    raise AssertionError(f'processed parquets changed: {changed}')
  print('all five checks passed', flush=True)

  frozen = {
    region: combine_frozen(stored_frame(region), results[region].regenerated) for region in RUNS
  }
  found = []
  for region in AGREEMENT_REGIONS:
    found += agreements_for(frozen[region], results[region].frw, RUNS[region].columns)
  passed, total = endpoint_counts(found)
  print(f'D4: {passed} of {total} endpoint checks hold', flush=True)
  checks = Checks(
    point_gaps={region: prepared[region].point_gap for region in RUNS},
    count_gaps={region: gaps_by_arm(prepared[region].count_gaps) for region in COUNT_CHECK},
    fingerprints=N_COUNT_CHECK if prepared['R'].count_gaps['fingerprint'] == 0.0 else 0,
    dropped=prepared['R'].dropped_equal,
    records=tuple(sources),
    n_digests=len(digests_before),
    seconds={region: results[region].seconds for region in RUNS},
  )
  points = {region: prepared[region].frozen_point for region in RUNS}
  text = render(
    head,
    log_rows,
    checks,
    points,
    frozen,
    {region: result.frw for region, result in results.items()},
    found,
  )

  for region in RUNS:
    metadata = {
      POINT_KEY: json.dumps(prepared[region].point),
      FROZEN_POINT_KEY: json.dumps(prepared[region].frozen_point),
    }
    results[region].frw.write_parquet(frw_path(region), metadata=metadata)
    print(f'wrote {frw_path(region)}', flush=True)
    if results[region].regenerated is not None:
      results[region].regenerated.write_parquet(frozen_path(region))
      print(f'wrote {frozen_path(region)}', flush=True)
  OUTPUT.write_text(text)
  print(f'wrote {OUTPUT}', flush=True)


if __name__ == '__main__':
  main()
