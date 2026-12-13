"""The Stage 3 estimators on five regions (spec R13-R16), `reports/nsw/results/new_estimates.md`.

  uv run python scripts/nsw_new_estimates.py

Plan 5, Task 4. After G5 every outcome is open, and each load is logged: the four
`DEVIATIONS.md` rows dated 2026-12-08 were committed before the loads. The script reruns the
frozen bootstrap (2,000 stratified replicates, seed 20261209) on R, R_psid, R_L, R_N and R_P
with `region_stat`, so every new column sits on the same draw as the stored columns (R2).

Six checks run before any file is written:

1. Every stored column that `stored_pairs` lists reproduces in each replicate, with the same
   NaN rows, within 1e-10.
2. The doubly robust A6 with beta = 0 equals the frozen A6 on the full groups, within 1e-12.
3. b_A2 = b_pt + gap_pt in each replicate and at the point, within 1e-10, and on the printed
   dollars.
4. `bench_or` differs from `bench_adj` on R and R_psid.
5. The access log keeps its old bytes and gains exactly the three pinned `granted` rows.
6. Every `data/processed/nsw/*.parquet` keeps its SHA-256.

Estimators and parquets work in $1,000s. The results file prints dollars. Each parquet stores
the point values (the statistic on the full groups) as JSON in its key-value metadata under
`point`, so the summaries and readings can be rebuilt from the parquet alone.
"""

import hashlib
import importlib.metadata
import json
import math
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
import polars as pl

from nsw_causal import nsw, readings, region_frames
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.dr import a6_dr
from nsw_causal.realdata import (
  EARNINGS_SCALE,
  Stat,
  _fingerprint,
  arm_stat,
  bootstrap_groups,
  outcome_vector,
  placebo_stat,
  summarize_boot,
)
from nsw_causal.region_frames import REGIONS, covariate_frame
from nsw_causal.region_stat import region_stat
from nsw_causal.verdicts import DELTA, bias_verdict

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / 'reports' / 'nsw' / 'results'
PROCESSED_DIR = ROOT / 'data' / 'processed' / 'nsw'
OUTPUT = RESULTS_DIR / 'new_estimates.md'
COMMAND = 'uv run python scripts/nsw_new_estimates.py'
PURPOSE = 'post-G5 exploratory new estimators (R13-R16)'
LALONDE_SAMPLES = ('lalonde treated', 'lalonde control')
LOADS = (('treated', 'control', 'cps'), ('treated', 'control', 'psid'), LALONDE_SAMPLES)
N_BOOT = 2000
SEED = 20261209
G10_LIMIT = 20
STORED_TOL = 1e-10
DR_ZERO_TOL = 1e-12
IDENTITY_TOL = 1e-10
PRINTED_TOL = Decimal('0.01')
POINT_KEY = 'point'

# The columns of the stored A2/A6 replicates that the new run must reproduce (assert 1).
STORED_COLUMNS = ('bench', 'ybar_c', 'cm_A2', 'att_A2', 'b_A2', 'cm_A6', 'att_A6', 'b_A6')
CHECKED_COLUMNS = ('rep', *STORED_COLUMNS, 'ybar_t', 'fail_A2', 'fail_A6')
FINGERPRINTED = ('R', 'R_psid')  # the stored parquets that carry `fingerprint`
# On R_P, `realdata.placebo_stat` and `region_stat` both return `fail_A2`: A2 on RE75 with
# phi_D, and A2 on RE78 with phi. The placebo's flag is renamed so that neither overwrites the
# other. PLACEBO_STORED maps each new placebo column to its column in `placebo_boot.parquet`.
PLACEBO_RENAME = {'fail_A2': 'fail_delta_p'}
PLACEBO_STORED = {'rep': 'rep', 'delta_p': 'delta_p', 'exp_p': 'exp_p', 'fail_delta_p': 'fail_A2'}
BENCH_ADJ_REGIONS = ('R', 'R_psid')  # where the stored replicates carry `bench_adj` (plan 2, G9)

# The five regions of plan 5. The R21 regions of plan 7 belong to their own script (Task 5).
PLAN5_REGIONS = ('R', 'R_psid', 'R_L', 'R_N', 'R_P')
R13_REGIONS = ('R', 'R_psid', 'R_L', 'R_N')
SUMMARY_COLUMNS = (
  'bench',
  'bench_or',
  'att_A2',
  'b_A2',
  'b_pt',
  'gap_pt',
  'b_or_A2',
  'att_A6',
  'b_A6',
  'b_or_A6',
  'att_A6DR',
  'b_A6DR',
)
IDENTITY_KEYS = ('b_A2', 'b_pt', 'gap_pt')

# The 90% interval of the A2-weighted RE75 - RE74 contrast ($1,000s) and its failed replicates.
PRETREND: dict[str, tuple[tuple[float, float], int] | None] = {
  'R': ((-1.07417, 0.159327), 0),  # pretrend.md:20, computed on R_P
  'R_P': ((-1.07417, 0.159327), 0),  # pretrend.md:20
  'R_psid': ((-3.22795, -0.818625), 44),  # psid.md:176, computed on R_P,psid
  'R_L': None,  # no 1974 earnings
  'R_N': None,  # no pre-trend run (plan 3, D2)
}

# The readings of a verdict arm (plan 5, D2). G10 replaces each of them with the withheld text.
READING_KEYS = (
  'verdict',
  'correspondence',
  'verdict_net',
  'verdict_sign',
  'effect_in_ci',
  'std_diff',
  'n_used',
  'std_diff_agrees',
  'pretrend',
)

LABELS = {
  'bench': 'benchmark: treated mean minus control mean',
  'bench_or': 'adjusted benchmark `bench_or`',
  'att_A2': 'ATT of A2 (frozen arm)',
  'b_A2': 'b̂ of A2 (frozen arm)',
  'b_pt': 'pseudo-treated b̂',
  'gap_pt': 'gap: cm_pt − cm_A2',
  'b_or_A2': 'A2 ATT minus `bench_or`',
  'att_A6': 'ATT of A6 (frozen arm)',
  'b_A6': 'b̂ of A6 (frozen arm)',
  'b_or_A6': 'A6 ATT minus `bench_or`',
  'att_A6DR': 'ATT of the doubly robust A6',
  'b_A6DR': 'b̂ of the doubly robust A6',
}


# Reading the written replicates.


def boot_path(region: str) -> Path:
  return RESULTS_DIR / f'boot_new_{region}.parquet'


def load_new(region: str) -> pl.DataFrame:
  """The new replicates of `region`, `boot_new_<region>.parquet`, in $1,000s."""
  return pl.read_parquet(boot_path(region))


def load_stored(region: str) -> pl.DataFrame:
  """The stored replicates of `region`, `REGIONS[region].stored_boot`, in $1,000s."""
  return pl.read_parquet(RESULTS_DIR / REGIONS[region].stored_boot)


def load_point(region: str) -> dict[str, float]:
  """The point values that `main` stored in the metadata of `boot_new_<region>.parquet`."""
  return json.loads(pl.read_parquet_metadata(boot_path(region))[POINT_KEY])


def load_summary(region: str) -> pl.DataFrame:
  """`summarize_boot` of the new replicates of `region` with their stored point values."""
  return summarize_boot(load_point(region), load_new(region), SUMMARY_COLUMNS)


# The readings of the doubly robust A6 (plan 5, D2).


def _row(summary: pl.DataFrame, column: str) -> dict:
  rows = summary.filter(pl.col('column').eq(column))
  if rows.height != 1:
    raise ValueError(f'the summary has {rows.height} rows for {column!r}, not 1')
  return rows.row(0, named=True)


def _join(verdict: tuple[str, ...]) -> str:
  return ', '.join(verdict)


def dr_readings(region: str, summary: pl.DataFrame, draws: pl.DataFrame) -> dict[str, object]:
  """The readings of a verdict arm for the doubly robust A6 on `region`, in $1,000s.

  `summary` is `summarize_boot` of the region's new replicates `draws` with their point values.
  The keys of `READING_KEYS`: the verdict at delta and its R5 label, the verdicts at
  `readings.DELTA_NET` and at the sign-preserving margin, `effect_in_ci` (the ATT point in the
  benchmark's 95% interval), the standardized difference with `n_used` and `std_diff_agrees`,
  and the pre-trend gate from `PRETREND`. Also `n_failed` (failed replicates of `b_A6DR`),
  `delta_sign` and `pretrend_failed`. With more than `G10_LIMIT` failed replicates of `b_A6DR`,
  every reading is the text `withheld: <n> failed replicates (G10)`.
  """
  bench, att, bias = (_row(summary, column) for column in ('bench', 'att_A6DR', 'b_A6DR'))
  failed = int(bias['n_failed'])
  record = PRETREND[region]
  out: dict[str, object] = {
    'n_failed': failed,
    'delta_sign': readings.sign_preserving_delta(bench['point']),
    'pretrend_failed': None if record is None else record[1],
  }
  if failed > G10_LIMIT:
    return out | dict.fromkeys(READING_KEYS, f'withheld: {failed} failed replicates (G10)')
  ci95, ci90 = (bias['lo95'], bias['hi95']), (bias['lo90'], bias['hi90'])
  verdict = bias_verdict(ci95, ci90, DELTA)
  z, n_used = readings.standardized_difference(bias['point'], draws.get_column('b_A6DR').to_numpy())
  return out | {
    'verdict': _join(verdict),
    'correspondence': readings.correspondence(verdict),
    'verdict_net': _join(bias_verdict(ci95, ci90, readings.DELTA_NET)),
    'verdict_sign': _join(bias_verdict(ci95, ci90, out['delta_sign'])),
    'effect_in_ci': readings.effect_in_ci(att['point'], (bench['lo95'], bench['hi95'])),
    'std_diff': z,
    'n_used': n_used,
    'std_diff_agrees': readings.std_diff_agrees(z),
    'pretrend': readings.pretrend_gate(None if record is None else record[0]),
  }


# The checks. Each returns the faults it finds, or raises AssertionError.


def _largest_gap(new: np.ndarray, old: np.ndarray) -> float:
  finite = ~np.isnan(new)
  return float(np.max(np.abs(new[finite] - old[finite]))) if finite.any() else 0.0


def reproduction_errors(
  new: pl.DataFrame, old: pl.DataFrame, pairs: Mapping[str, str], tol: float = STORED_TOL
) -> list[str]:
  """The faults of `new` against `old`: row count, NaN rows, or a gap above `tol` per column.

  `pairs` maps a column of `new` to the stored column it must reproduce, row by row.
  """
  if new.height != old.height:
    return [f'{new.height} new rows against {old.height} stored rows']
  errors = []
  for new_column, old_column in pairs.items():
    a = new.get_column(new_column).cast(pl.Float64).fill_null(math.nan).to_numpy()
    b = old.get_column(old_column).cast(pl.Float64).fill_null(math.nan).to_numpy()
    if not np.array_equal(np.isnan(a), np.isnan(b)):
      errors.append(f'{new_column}: its NaN rows differ from those of stored {old_column}')
    elif not _largest_gap(a, b) <= tol:
      errors.append(f'{new_column}: differs from stored {old_column} by {_largest_gap(a, b):.3g}')
  return errors


def identity_errors(
  draws: pl.DataFrame, point: Mapping[str, float], tol: float = IDENTITY_TOL
) -> list[str]:
  """The faults of b_A2 = b_pt + gap_pt in each replicate and at the point (R13)."""
  b_a2, b_pt, gap = (draws.get_column(c).to_numpy() for c in IDENTITY_KEYS)
  both = np.isfinite(b_a2) & np.isfinite(b_pt)
  errors = []
  if not np.array_equal(np.isfinite(gap), both):
    errors.append('gap_pt is NaN in replicates where b_A2 and b_pt are finite, or the reverse')
  residual = np.abs(b_a2 - b_pt - gap)[both]
  if residual.size and not residual.max() <= tol:
    errors.append(f'b_A2 - b_pt - gap_pt reaches {residual.max():.3g} in a replicate')
  at_point = abs(point['b_A2'] - point['b_pt'] - point['gap_pt'])
  if not at_point <= tol:
    errors.append(f'b_A2 - b_pt - gap_pt is {at_point:.3g} at the point')
  return errors


def _dollars(value: float | None) -> str:
  """$1,000s in, dollars with cents out."""
  if value is None or not math.isfinite(value):
    return 'n/a'
  return f'{value * EARNINGS_SCALE:,.2f}'


def printed_identity(point: Mapping[str, float]) -> tuple[tuple[str, str, str], Decimal]:
  """The printed b_A2, b_pt and gap_pt, each from its own unrounded value, and the printed
  b_A2 minus the printed b_pt minus the printed gap, in dollars."""
  printed = tuple(_dollars(point[key]) for key in IDENTITY_KEYS)
  if 'n/a' in printed:
    raise AssertionError(f'the identity values are not finite: {printed}')
  b_a2, b_pt, gap = (Decimal(text.replace(',', '')) for text in printed)
  return printed, b_a2 - b_pt - gap


def identity_line(region: str, printed: Sequence[str]) -> str:
  """The start of the region's row in the printed-identity table."""
  return '| ' + ' | '.join((region, *printed)) + ' | '


def check_printed_identity(points: Mapping[str, Mapping[str, float]], text: str) -> None:
  """Assert 3 on the printed dollars: each region's printed residual is at most 0.01 in size,
  and its row in `text` prints those same three values."""
  for region, point in points.items():
    printed, residual = printed_identity(point)
    if abs(residual) > PRINTED_TOL:
      raise AssertionError(f'{region}: the printed identity is off by {residual} dollars')
    if identity_line(region, printed) not in text:
      raise AssertionError(f'{region}: the identity row {printed} is not printed')


def check_access_log(
  before: bytes, after: bytes, loads: Sequence[Sequence[str]] = LOADS, purpose: str = PURPOSE
) -> list[str]:
  """Assert 5: `before` is a byte prefix of `after`, and the new rows are exactly `loads`, in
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
  """Assert 6: the file names whose digest changed, appeared or disappeared."""
  return sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))


# The outcome loads.


def _dw_outcomes(samples: Sequence[str]) -> pl.DataFrame:
  """One `nsw.load_outcomes` call (one log row), as `sample, row, y` with y in $1,000s."""
  loaded = nsw.load_outcomes(samples, PURPOSE, root=ROOT)
  return loaded.select('sample', 'row', pl.col('re78').truediv(EARNINGS_SCALE).alias('y'))


def _lalonde_outcomes(values: Mapping[str, np.ndarray], cps: pl.DataFrame) -> pl.DataFrame:
  """As `nsw_10_lalonde.py` builds them: the LaLonde men by file line, plus the CPS rows only."""
  parts = [
    pl.DataFrame(
      {
        'sample': pl.Series([sample] * v.size, dtype=nsw.SAMPLE_DTYPE),
        'row': pl.int_range(v.size, dtype=pl.UInt32, eager=True),
        'y': np.asarray(v, dtype=np.float64),
      }
    )
    for sample, v in values.items()
  ]
  return pl.concat([*parts, cps.filter(pl.col('sample').eq('cps'))])


def load_all_outcomes() -> dict[str, pl.DataFrame]:
  """The three loads of the brief, in order: keyed `cps`, `psid` and `lalonde`."""
  cps = _dw_outcomes(LOADS[0])
  psid = _dw_outcomes(LOADS[1])
  nsw.log_access(ROOT, LALONDE_SAMPLES, PURPOSE, 'granted')
  lalonde = region_frames.read_lalonde_outcomes(ROOT)  # already in $1,000s
  return {'cps': cps, 'psid': psid, 'lalonde': _lalonde_outcomes(lalonde, cps)}


def outcome_source(region: str) -> str:
  spec = REGIONS[region]
  return 'lalonde' if spec.nsw_source == 'lalonde' else spec.comparison


# One region's run.


def _re75(frame: pl.DataFrame) -> np.ndarray:
  return frame.get_column('re75').to_numpy().astype(np.float64) / EARNINGS_SCALE


def make_stat(region: str, frame: pl.DataFrame, y: np.ndarray) -> Stat:
  """`region_stat` with `fingerprint` first, and on R_P the placebo keys, renamed, last."""
  spec = REGIONS[region]
  new = region_stat(phi(frame, spec.phi_terms), phi(frame, spec.phi_d_terms), y, _re75(frame))
  placebo = placebo_stat(frame) if region == 'R_P' else None

  def stat(draw: dict[str, np.ndarray]) -> dict[str, float]:
    out = {'fingerprint': _fingerprint(draw)} | new(draw)
    if placebo is not None:
      extra = {PLACEBO_RENAME.get(key, key): value for key, value in placebo(draw).items()}
      clash = sorted(set(extra) & set(out))
      if clash:
        raise ValueError(f'the placebo keys {clash} would overwrite region_stat keys')
      out |= extra
    return out

  return stat


def run_region(
  region: str, frame: pl.DataFrame, y: np.ndarray
) -> tuple[dict[str, float], pl.DataFrame, float]:
  """(point values, the 2,000 replicates, seconds) of `region`, in $1,000s."""
  groups = bootstrap_groups(frame)
  sizes = {key: int(value.size) for key, value in groups.items()}
  if sizes != REGIONS[region].sizes:
    raise AssertionError(f'{region}: group sizes {sizes}, not {REGIONS[region].sizes}')
  if not np.isfinite(y).all():
    raise AssertionError(f'{region}: an outcome is missing or not finite')
  stat = make_stat(region, frame, y)
  point = stat(groups)
  start = time.perf_counter()
  draws = stratified_bootstrap(groups, stat, N_BOOT, seed=SEED)
  return point, draws, time.perf_counter() - start


def stored_pairs(region: str) -> dict[str, str]:
  """Each new column of `region` that must reproduce a stored column, with that column."""
  if region == 'R_P':
    return dict(PLACEBO_STORED)
  pairs = {column: column for column in CHECKED_COLUMNS}
  if region in FINGERPRINTED:
    pairs['fingerprint'] = 'fingerprint'
  return pairs


def dr_zero_gap(
  region: str, frame: pl.DataFrame, y: np.ndarray, point: Mapping[str, float]
) -> float:
  """Assert 2: |b_A6DR with beta = 0 minus b_A6| on the full groups."""
  groups = bootstrap_groups(frame)
  t, k = groups['treated'], groups['comparison']
  basis_d = phi(frame, REGIONS[region].phi_d_terms)
  dy = y - _re75(frame)
  fit = a6_dr(basis_d[t], basis_d[k], dy[k], beta=np.zeros(basis_d.shape[1]))
  b_zero = (float(dy[t].mean()) - fit.control_mean) - point['bench']
  return abs(b_zero - point['b_A6'])


def bench_adj_point(frame: pl.DataFrame, y: np.ndarray) -> float:
  """The point `bench_adj` of plan 2's G9, from `realdata.arm_stat` on the full groups."""
  return arm_stat(frame, y, (), with_benchmark=True)(bootstrap_groups(frame))['bench_adj']


@dataclass
class Run:
  point: dict[str, float]
  draws: pl.DataFrame
  seconds: float
  stored_gap: float
  dr_zero_gap: float
  identity_max: float
  bench_adj: float | None = None
  bench_adj_summary: pl.DataFrame | None = None


def check_region(
  region: str, frame: pl.DataFrame, y: np.ndarray, point: dict[str, float], draws: pl.DataFrame
) -> tuple[list[str], dict[str, object]]:
  """Asserts 1 to 4 on one region: the faults, and the values the results file prints."""
  stored = load_stored(region)
  pairs = stored_pairs(region)
  errors = reproduction_errors(draws, stored, pairs)
  stored_gap = (
    max(
      _largest_gap(
        draws.get_column(a).cast(pl.Float64).to_numpy(),
        stored.get_column(b).cast(pl.Float64).to_numpy(),
      )
      for a, b in pairs.items()
    )
    if draws.height == stored.height
    else math.inf
  )
  zero_gap = dr_zero_gap(region, frame, y, point)
  if not zero_gap <= DR_ZERO_TOL:
    errors.append(f'b_A6DR with beta = 0 differs from b_A6 by {zero_gap:.3g}')
  errors += identity_errors(draws, point)
  b_a2, b_pt, gap = (draws.get_column(c).to_numpy() for c in IDENTITY_KEYS)
  residual = np.abs(b_a2 - b_pt - gap)
  values: dict[str, object] = {
    'stored_gap': stored_gap,
    'dr_zero_gap': zero_gap,
    'identity_max': float(np.nanmax(residual)) if np.isfinite(residual).any() else math.nan,
  }
  if region in BENCH_ADJ_REGIONS:
    adj = bench_adj_point(frame, y)
    bench_or = draws.get_column('bench_or').to_numpy()
    stored_adj = stored.get_column('bench_adj').to_numpy()
    finite = np.isfinite(bench_or) & np.isfinite(stored_adj)
    if not abs(point['bench_or'] - adj) > 1e-9:
      errors.append(f'bench_or equals bench_adj at the point ({point["bench_or"]!r})')
    if not finite.any() or np.allclose(bench_or[finite], stored_adj[finite], rtol=0, atol=1e-9):
      errors.append('bench_or equals the stored bench_adj in every finite replicate')
    values['bench_adj'] = adj
    values['bench_adj_summary'] = summarize_boot({'bench_adj': adj}, stored, ['bench_adj'])
  return errors, values


# The results file.


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
  lines = [
    '| ' + ' | '.join(header) + ' |',
    '|' + '|'.join('---' for _ in header) + '|',
    *('| ' + ' | '.join(row) + ' |' for row in rows),
  ]
  return '\n'.join(lines)


SUMMARY_HEADER = (
  'region',
  'quantity',
  'point (\\$)',
  'lo90 (\\$)',
  'hi90 (\\$)',
  'lo95 (\\$)',
  'hi95 (\\$)',
  'failed',
)


def _summary_rows(
  summaries: Mapping[str, pl.DataFrame], regions: Sequence[str], columns: Sequence[str]
) -> list[list[str]]:
  rows = []
  for region in regions:
    for column in columns:
      row = _row(summaries[region], column)
      rows.append(
        [
          region,
          LABELS[column],
          *(_dollars(row[key]) for key in ('point', 'lo90', 'hi90', 'lo95', 'hi95')),
          f'{row["n_failed"]:,}',
        ]
      )
  return rows


def _cell(value: object) -> str:
  if isinstance(value, bool):
    return 'yes' if value else 'no'
  if isinstance(value, int):
    return f'{value:,}'
  if isinstance(value, float):
    return f'{value:.2f}'
  return str(value)


def _pretrend_cell(out: Mapping[str, object]) -> str:
  failed = out['pretrend_failed']
  if failed is not None and failed > G10_LIMIT and not str(out['pretrend']).startswith('withheld'):
    return f'{out["pretrend"]} ({failed} of {N_BOOT:,} failed; G10 limit {G10_LIMIT})'
  return _cell(out['pretrend'])


READINGS_HEADER = (
  'region',
  'failed',
  'verdict at \\$3,400',
  'R5 label',
  'at \\$1,350',
  'sign margin (\\$)',
  'at sign margin',
  'effect in 95% CI',
  'std diff',
  'n used',
  'below 1.96',
  'pre-trend gate',
)


def _readings_rows(dr: Mapping[str, Mapping[str, object]], regions: Sequence[str]):
  rows = []
  for region in regions:
    out = dr[region]
    rows.append(
      [
        region,
        _cell(out['n_failed']),
        *(_cell(out[key]) for key in ('verdict', 'correspondence', 'verdict_net')),
        _dollars(out['delta_sign']),
        *(_cell(out[key]) for key in READING_KEYS[3:8]),
        _pretrend_cell(out),
      ]
    )
  return rows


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
  for name in PLAN5_REGIONS:
    spec = REGIONS[name]
    actual = _sha256(PROCESSED_DIR / spec.region_file)
    if actual != spec.region_sha256:
      raise AssertionError(f'{spec.region_file} has SHA-256 {actual}, not {spec.region_sha256}')
    lines.append(f'  - {name}: `{spec.region_file}` `{actual}`')
  return lines


def _header(head: str, log_rows: Sequence[str]) -> str:
  packages = ', '.join(
    f'{name} {importlib.metadata.version(name)}' for name in ('numpy', 'polars', 'scipy')
  )
  logged = '\n'.join(f'  - `{row.strip()}`' for row in log_rows)
  raw = '\n'.join(_raw_digests())
  regions = '\n'.join(_region_digests())
  return f"""# The Stage 3 estimators on five regions (after G5, *exploratory*)

Written by `scripts/nsw_new_estimates.py` (plan 5, Task 4). Every number and label here is
*exploratory*. The analyses are logged in `DEVIATIONS.md` ("After G5", the four rows dated
2026-12-08), which was committed before the loads. No frozen value, verdict, region file or earlier
results file changes. Every number names its region: R, R_psid, R_L, R_N or R_P.

- Command: `{COMMAND}`, run from git HEAD `{head}`. The script and these results are committed on
  top of it.
- Packages: {packages}.
- Outcome loads, purpose `{PURPOSE}`, in this order. Each wrote one `granted` row in
  `ACCESS_LOG.md`. One load serves several analyses.
  1. `treated, control, cps` through `nsw.load_outcomes`: R, R_N, R_P and the CPS men of R_L.
  2. `treated, control, psid` through `nsw.load_outcomes`: R_psid.
  3. `lalonde treated, lalonde control`: `nsw.log_access` wrote the row before
     `region_frames.read_lalonde_outcomes` read the two LaLonde files. R_L.
- The three rows, as logged:
{logged}
- Raw files (SHA-256, *closed form*, checked against their `SHA256SUMS`):
{raw}
- Region files (SHA-256, *closed form*, checked against the pinned digests):
{regions}
- Bootstrap: {N_BOOT:,} stratified replicates, seed {SEED}, groups `treated`, `control` and
  `comparison` (`realdata.bootstrap_groups`). These are the draws of the stored replicates. A
  replicate in which a fit raises one of `sampledef.FAILURES` (which includes `LinAlgError`) is
  NaN for that fit and counts as failed. Intervals are percentile intervals
  (`realdata.summarize_boot`).
- Replicates: `reports/nsw/results/boot_new_<region>.parquet`, one row per replicate, in
  \\$1,000s. Each file holds the point values (the statistic on the full groups) as JSON in its
  key-value metadata, under the key `point`.
- Units: the estimators work in \\$1,000s. The tables print 1982 dollars, with cents, so that the
  R13 identity can be checked on the printed values.
- Labels: every point, interval and reading is an *estimate*, and *exploratory*. δ = \\$3,400,
  the seed and the replicate count are *assumption*s. The digests and counts are *closed form*.
- Same population: each contrast uses the estimate, the benchmark and the bias of one region and
  one replicate. The regions are set side by side and are never combined.
- G10: an estimate with more than {G10_LIMIT} failed replicates gets no reading. The failed counts
  print beside each estimate.
- `bench_or` is not `bench_adj`. `bench_or` is the treated mean minus the controls'
  least-squares outcome model on phi, averaged over the treated men's covariates, so the treated
  mean still cancels in a bias contrast. `bench_adj` is the pooled regression of RE78 on [1, A,
  phi] among the NSW men (plan 2, G9), a check only. Requirement 14 rejects `bench_adj` for bias
  contrasts because it breaks the cancellation. The form of `bench_or` is used on its algebra,
  with no citation.
- The doubly robust A6 follows Sant'Anna and Zhao (2020), "Doubly robust
  difference-in-differences estimators", *Journal of Econometrics* 219(1), 101-122, read in full
  as arXiv v3 (`specs/nsw-refrences.md`). It is their generic estimator, with A2's logit maximum
  likelihood for the odds weights on phi_D and least squares of RE78 − RE75 on phi_D among the
  comparison men. With the regression set to zero it is the frozen A6.
"""


def _checks_section(runs: Mapping[str, Run]) -> str:
  rows = [
    [
      region,
      ', '.join(f'`{c}`' for c in stored_pairs(region)),
      f'{run.stored_gap:.2g}',
      f'{run.dr_zero_gap:.2g}',
      f'{run.identity_max:.2g}',
      f'{run.seconds:.0f}',
    ]
    for region, run in runs.items()
  ]
  return (
    '## Checks before any file was written (*exploratory*)\n\n'
    'All six passed. (1) Every stored column listed in the table below reproduces in each '
    'replicate, with the same NaN rows, within 1e-10. On R_P, `fail_delta_p` is the '
    "placebo's own failure flag, stored as `fail_A2` in `placebo_boot.parquet`. (2) The doubly "
    'robust A6 with its regression set to zero equals the frozen A6 on the full groups, within '
    '1e-12. (3) b̂ of A2 = pseudo-treated b̂ + gap in each replicate and at the point, within '
    '1e-10, and on the printed dollars (R13). '
    '(4) `bench_or` differs from `bench_adj` on R and R_psid (R14). (5) The access log kept its '
    'old bytes and gained exactly the three rows of the header. (6) Every '
    '`data/processed/nsw/*.parquet` kept its SHA-256. The largest differences, in \\$1,000s, are '
    '*closed form* checks of the code.\n\n'
    + _table(
      [
        'region',
        'stored columns compared',
        'largest difference',
        'beta = 0 gap',
        'largest identity residual',
        'bootstrap seconds',
      ],
      rows,
    )
  )


def _r13_section(runs: Mapping[str, Run], summaries: Mapping[str, pl.DataFrame]) -> str:
  identity_rows = []
  for region in R13_REGIONS:
    printed, residual = printed_identity(runs[region].point)
    identity_rows.append([region, *printed, f'{residual}'])
  return (
    '## R13: the bias with the controls as pseudo-treated (*exploratory*)\n\n'
    "The comparison men are reweighted to the experimental controls' covariates by A2's odds "
    'weights on phi, with the controls in the place of the treated men. The pseudo-treated b̂ is '
    "the controls' mean RE78 minus that weighted mean. The gap is the pseudo-treated weighted "
    'mean minus the frozen A2 weighted mean, from the two fits. The gap measures chance '
    'imbalance between the two experimental arms. In each replicate, b̂ of A2 = pseudo-treated '
    'b̂ + gap. The results get intervals and no verdict (plan 5, D2).\n\n'
    + _table(SUMMARY_HEADER, _summary_rows(summaries, R13_REGIONS, IDENTITY_KEYS))
    + '\n\nThe identity on the printed point values: each value is rounded from its own '
    'unrounded number, and the last column is the printed b̂ of A2 minus the printed '
    'pseudo-treated b̂ minus the printed gap.\n\n'
    + _table(
      [
        'region',
        'b̂ of A2 (\\$)',
        'pseudo-treated b̂ (\\$)',
        'gap (\\$)',
        'printed residual (\\$)',
      ],
      identity_rows,
    )
  )


def _r14_section(runs: Mapping[str, Run], summaries: Mapping[str, pl.DataFrame]) -> str:
  adj_rows = []
  for region in BENCH_ADJ_REGIONS:
    run = runs[region]
    bench, bench_or = _row(summaries[region], 'bench'), _row(summaries[region], 'bench_or')
    adj = run.bench_adj_summary.row(0, named=True)
    adj_rows.append(
      [
        region,
        _dollars(bench['point']),
        _dollars(bench_or['point']),
        _dollars(adj['point']),
        f'[{_dollars(adj["lo95"])}, {_dollars(adj["hi95"])}]',
      ]
    )
  columns = ('bench', 'bench_or', 'b_A2', 'b_or_A2', 'b_A6', 'b_or_A6')
  return (
    '## R14: an adjusted benchmark that keeps the cancellation (*exploratory*)\n\n'
    "`bench_or` is the treated mean minus the controls' least-squares outcome model on phi, "
    "averaged over the treated men's covariates. `A2 ATT minus bench_or` and `A6 ATT minus "
    "bench_or` are the frozen arms' estimates against it, beside their frozen b̂. They get "
    "intervals and no verdict (plan 5, D2). A replicate in which the controls' regression is "
    'singular counts as failed for `bench_or` and the two contrasts with it.\n\n'
    + _table(SUMMARY_HEADER, _summary_rows(summaries, R13_REGIONS, columns))
    + '\n\n`bench_or` beside `bench_adj` on R and R_psid, the two regions whose stored replicates '
    'carry `bench_adj` (assert 4). The `bench_adj` point is `realdata.arm_stat` on the full '
    'groups, and its interval comes from the stored replicates.\n\n'
    + _table(
      ['region', 'bench (\\$)', 'bench_or (\\$)', 'bench_adj (\\$)', 'bench_adj 95% (\\$)'],
      adj_rows,
    )
  )


def _r15_section(
  summaries: Mapping[str, pl.DataFrame], dr: Mapping[str, Mapping[str, object]]
) -> str:
  columns = ('att_A6', 'b_A6', 'att_A6DR', 'b_A6DR')
  return (
    '## R15: the doubly robust A6 (*exploratory*)\n\n'
    "A6's odds weights on phi_D plus a least-squares regression of RE78 − RE75 on phi_D among "
    'the comparison men, beside the frozen A6. The doubly robust A6 gets the readings of a '
    'verdict arm (plan 5, D2): the verdict at \\$3,400 and its R5 label, the verdicts at the '
    'net-of-transfer margin of \\$1,350 (*confirm*) and at the sign-preserving margin (the size '
    "of the benchmark point), the effect inside the benchmark's 95% interval, the adapted "
    'standardized difference with its finite replicates, and the pre-trend gate (R11). The '
    'pre-trend records: R from `pretrend.md:20` (computed on R_P), R_psid from `psid.md:176` '
    '(computed on R_P,psid). R_L has no 1974 earnings, and R_N has no pre-trend run.\n\n'
    + _table(SUMMARY_HEADER, _summary_rows(summaries, R13_REGIONS, columns))
    + '\n\nReadings of the doubly robust A6. `failed` counts its failed replicates (G10).\n\n'
    + _table(READINGS_HEADER, _readings_rows(dr, R13_REGIONS))
  )


def _r16_section(
  summaries: Mapping[str, pl.DataFrame], dr: Mapping[str, Mapping[str, object]]
) -> str:
  columns = ('bench', 'att_A6', 'b_A6', 'att_A6DR', 'b_A6DR')
  return (
    '## R16: A6 and the doubly robust A6 on R_P (*exploratory*)\n\n'
    'R_P is the placebo region, built without 1975 earnings. The benchmark is recomputed on R_P '
    'as the retained treated mean minus the retained control mean, and every R_P estimate is '
    'against that benchmark. The R_P rows are printed beside the R rows. No difference is taken '
    'between the two regions. R_P,psid is not used (plan 5, D1). The pre-trend record of R_P is '
    '`pretrend.md:20`.\n\n'
    + _table(SUMMARY_HEADER, _summary_rows(summaries, ('R_P', 'R'), columns))
    + '\n\nReadings of the doubly robust A6 on R_P, beside R.\n\n'
    + _table(READINGS_HEADER, _readings_rows(dr, ('R_P', 'R')))
  )


def render(runs: Mapping[str, Run], head: str, log_rows: Sequence[str]) -> str:
  summaries = {
    region: summarize_boot(run.point, run.draws, SUMMARY_COLUMNS) for region, run in runs.items()
  }
  dr = {region: dr_readings(region, summaries[region], run.draws) for region, run in runs.items()}
  parts = [
    _header(head, log_rows),
    _checks_section(runs),
    _r13_section(runs, summaries),
    _r14_section(runs, summaries),
    _r15_section(summaries, dr),
    _r16_section(summaries, dr),
  ]
  return '\n\n'.join(part.strip('\n') for part in parts) + '\n'


def _print_region(region: str, run: Run) -> None:
  point, failed = run.point, run.draws
  counts = {
    name: int(failed.get_column(name).sum())
    for name in ('fail_A2', 'fail_A6', 'fail_pt', 'fail_or', 'fail_A6DR')
  }
  keys = ('bench', 'bench_or', 'b_A2', 'b_pt', 'gap_pt', 'b_A6', 'b_A6DR')
  values = ', '.join(f'{key} {_dollars(point[key])}' for key in keys)
  adj = '' if run.bench_adj is None else f', bench_adj {_dollars(run.bench_adj)}'
  print(f'{region} ({run.seconds:.0f} s): {values}{adj} dollars | failed {counts}')


def plan5_frames() -> dict:
  return {name: covariate_frame(REGIONS[name], ROOT) for name in PLAN5_REGIONS}


def main() -> None:
  log_path = ROOT / nsw.ACCESS_LOG
  log_before = log_path.read_bytes()
  digests_before = parquet_digests(PROCESSED_DIR)
  frames = plan5_frames()

  outcomes = load_all_outcomes()
  log_rows = check_access_log(log_before, log_path.read_bytes())  # assert 5
  print('access log: three granted rows added')

  runs: dict[str, Run] = {}
  errors: list[str] = []
  for name, frame in frames.items():
    y = outcome_vector(frame, outcomes[outcome_source(name)])
    point, draws, seconds = run_region(name, frame, y)
    faults, values = check_region(name, frame, y, point, draws)  # asserts 1 to 4
    errors += [f'{name}: {fault}' for fault in faults]
    runs[name] = Run(point, draws, seconds, **values)
    _print_region(name, runs[name])
  if errors:
    raise AssertionError('checks failed before any write:\n' + '\n'.join(errors))

  text = render(runs, _git('rev-parse', 'HEAD'), log_rows)
  check_printed_identity({name: runs[name].point for name in R13_REGIONS}, text)  # assert 3
  changed = changed_digests(digests_before, parquet_digests(PROCESSED_DIR))  # assert 6
  if changed:
    raise AssertionError(f'processed parquets changed: {changed}')
  print('all six checks passed; writing')

  for name, run in runs.items():
    run.draws.write_parquet(boot_path(name), metadata={POINT_KEY: json.dumps(run.point)})
    print(f'wrote {boot_path(name)}')
  OUTPUT.write_text(text)
  print(f'wrote {OUTPUT}')


if __name__ == '__main__':
  main()
