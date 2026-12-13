"""Cut algebra and the candidate table for the second region R21 (plan 7, Task 1).

The frozen cut c is on the membership probability, which carries the sample-size offset
n_comparison / n_nsw. A density-ratio cut r* removes the offset, so one r* means the same thing
in CPS-SSA-1 and PSID-1. `candidate_summary` shows covariate-only quantities, so a reader of the
table sees no outcome before the pick. `require_logged_pick` stops a run on a ratio that
`DEVIATIONS.md` ("After G5") does not name. Task 5 adds the verdict and reading rows of the
new regions: `bias_rows`, `bracket_row` and `placebo_row`, with G10 at `MAX_FAILED`.
"""

import re
from collections.abc import Sequence

import numpy as np
import polars as pl

import nsw_causal.arms as arms
from nsw_causal import readings
from nsw_causal.basis import phi
from nsw_causal.lower_bound import bound_test
from nsw_causal.nsw import NSW_SAMPLES
from nsw_causal.realdata import retained_frame, summarize_boot
from nsw_causal.sensitivity import MsmReplicates
from nsw_causal.simrun import ARM_FAILURES
from nsw_causal.trim import MembershipFit, OverlapError, retained_region
from nsw_causal.verdicts import DELTA, DELTA_P, bias_verdict, placebo_verdict

N_NSW = 445  # treated 185 + control 260
N_COMPARISON = {'cps': 15992, 'psid': 2490}
Q = 0.5


def ratio_for_cut(c: float, n_nsw: int, n_comparison: int) -> float:
  """The density ratio that the membership-probability cut `c` means (*closed form*)."""
  return (n_comparison / n_nsw) * c / (1 - c)


def cut_for_ratio(ratio: float, n_nsw: int, n_comparison: int) -> float:
  """The membership-probability cut that the density ratio `ratio` means (*closed form*)."""
  return ratio * n_nsw / (n_comparison + ratio * n_nsw)


FROZEN_CUT = {'cps': 0.9, 'psid': 0.8}
FROZEN_RATIO = {s: ratio_for_cut(FROZEN_CUT[s], N_NSW, N_COMPARISON[s]) for s in FROZEN_CUT}
_GRID = np.geomspace(FROZEN_RATIO['psid'], FROZEN_RATIO['cps'], 5)
# The two ends are the frozen ratios exactly, not their round trip through the grid.
CANDIDATE_RATIOS: tuple[float, ...] = (
  FROZEN_RATIO['psid'],
  *(float(r) for r in _GRID[1:-1]),
  FROZEN_RATIO['cps'],
)

CANDIDATE_COLUMNS: tuple[str, ...] = (
  'ratio',
  'sample',
  'kind',
  'c',
  'treated',
  'control',
  'comparison',
  'nsw_dropped',
  'changed_nsw',
  'kish_ess',
  'max_weight_share',
  'overlap',
)
_COUNT_COLUMNS = ('treated', 'control', 'comparison', 'nsw_dropped', 'changed_nsw')
_WEIGHT_COLUMNS = ('kish_ess', 'max_weight_share')


def _changed_nsw(a: pl.DataFrame, b: pl.DataFrame) -> int:
  """NSW men (treated and control) whose retained status differs between two regions."""
  pair = a.join(
    b.select('sample', 'row', pl.col('kept').alias('kept_b')),
    on=('sample', 'row'),
    validate='1:1',
  )
  is_nsw = pl.col('sample').cast(pl.String).is_in(list(NSW_SAMPLES))
  return pair.filter(is_nsw & pl.col('kept').ne(pl.col('kept_b'))).height


def candidate_summary(
  fit: MembershipFit,
  refit: MembershipFit,
  covariates: pl.DataFrame,
  sample: str,
  kind: str,
  ratio: float,
  terms: Sequence[str],
) -> dict:
  """One candidate row of covariate-only quantities, with exactly `CANDIDATE_COLUMNS`.

  `kind` is `'main'` or `'placebo'`. Raises `ValueError` when `covariates` has a `re78` column,
  before any fit is read.
  """
  if 're78' in covariates.columns:
    raise ValueError('the candidate table is covariate-only: covariates must not carry re78')
  c = cut_for_ratio(ratio, N_NSW, N_COMPARISON[sample])
  row: dict = {
    'ratio': ratio,
    'sample': sample,
    'kind': kind,
    'c': c,
    **dict.fromkeys(_COUNT_COLUMNS, None),
    **dict.fromkeys(_WEIGHT_COLUMNS, None),
    'overlap': 'yes',
  }
  try:
    region = retained_region(fit, c, Q)
    refit_region = retained_region(refit, c, Q)
  except OverlapError:
    row['overlap'] = 'no overlap'
    return row
  keep = region.keep
  group = keep.with_columns(pl.col('sample').cast(pl.String).alias('s')).filter(pl.col('kept'))
  n = group.group_by('s').len()
  count = {s: int(k) for s, k in zip(n.get_column('s'), n.get_column('len'), strict=True)}
  comparison = count.get('cps', 0) + count.get('psid', 0)
  row['treated'] = count.get('treated', 0)
  row['control'] = count.get('control', 0)
  row['comparison'] = comparison
  row['nsw_dropped'] = keep.filter(
    pl.col('sample').cast(pl.String).is_in(list(NSW_SAMPLES)) & ~pl.col('kept')
  ).height
  row['changed_nsw'] = _changed_nsw(keep, refit_region.keep)
  frame = retained_frame(covariates, keep)
  frame_t = frame.filter(pl.col('group').eq('treated'))
  frame_c = frame.filter(pl.col('group').eq('comparison'))
  try:
    w = arms.a2_odds(phi(frame_t, terms), phi(frame_c, terms), np.zeros(frame_c.height)).weights
  except ARM_FAILURES:
    row['overlap'] = 'A2 fit failed'
    return row
  row['kish_ess'] = arms.kish_ess(w)
  row['max_weight_share'] = arms.max_weight_share(w)
  return row


PICK_MARKER = 'R21 cut: density ratio {ratio:.5g}'
_HEADING = '## After G5'


class PickNotLoggedError(ValueError):
  """The R21 cut is not logged in `DEVIATIONS.md` under "After G5"."""


def require_logged_pick(deviations_text: str, ratio: float) -> None:
  """Raise `PickNotLoggedError` unless a table row under `## After G5` names this ratio."""
  marker = PICK_MARKER.format(ratio=ratio)
  # The number must end there: 43.64 does not match a row that logs 43.641.
  pattern = re.compile(re.escape(marker) + r'(?!\.?\d)')
  inside = False
  for line in deviations_text.splitlines():
    if line.startswith('## '):
      inside = line.startswith(_HEADING)
    elif inside and line.lstrip().startswith('|') and pattern.search(line):
      return
  raise PickNotLoggedError(
    f'no table row under "{_HEADING}" in DEVIATIONS.md contains "{marker}": log the pick first'
  )


def same_as_frozen(new_keep: pl.DataFrame, frozen_keep: pl.DataFrame) -> bool:
  """Whether two regions agree on `sample, row, kept, reason`, whatever the row order."""

  def canonical(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.select(
      pl.col('sample').cast(pl.String),
      pl.col('row').cast(pl.UInt32),
      pl.col('kept'),
      pl.col('reason').cast(pl.String),
    ).sort('sample', 'row')

  return canonical(new_keep).equals(canonical(frozen_keep))


# Task 5: the verdict and reading rows of the R21 regions. Values in $1,000s.

MAX_FAILED = 20  # G10 (plan 2): more failed replicates than this withholds a verdict
WITHHELD = 'withheld (G10)'
BIAS_COLUMNS: tuple[str, ...] = (
  'arm',
  'att',
  'b',
  'lo90',
  'hi90',
  'lo95',
  'hi95',
  'n_failed',
  'withheld',
  'verdict_delta',
  'correspondence',
  'verdict_net',
  'verdict_sign',
  'effect_in_ci',
  'std_diff',
  'std_diff_agrees',
  'pretrend_gate',
)
_READING_COLUMNS = BIAS_COLUMNS[9:16]
_BIAS_SCHEMA: dict[str, pl.DataType] = {
  'arm': pl.String,
  **dict.fromkeys(BIAS_COLUMNS[1:7], pl.Float64),
  'n_failed': pl.Int64,
  'withheld': pl.Boolean,
  **dict.fromkeys((*_READING_COLUMNS, 'pretrend_gate'), pl.String),
}


def _join(verdict: tuple[str, ...]) -> str:
  return ', '.join(verdict)


def _yes_no(flag: bool) -> str:
  return 'yes' if flag else 'no'


def bias_rows(
  point: dict[str, float],
  draws: pl.DataFrame,
  pretrend_ci90: tuple[float, float] | None,
  arms: Sequence[str] = ('A2', 'A6'),
) -> pl.DataFrame:
  """One row per arm with exactly `BIAS_COLUMNS`: the frozen verdict at delta and its readings.

  The bias intervals come from `summarize_boot` on `b_<arm>`, and R6's 95% interval from
  `summarize_boot` on `bench`. The verdict and reading columns are text, verdict tuples joined
  with ', '. With more than `MAX_FAILED` failed replicates of `b_<arm>`, each of them reads
  `WITHHELD` (G10). `pretrend_gate` is filled for A6 only.
  """
  bench = summarize_boot(point, draws, ['bench']).row(0, named=True)
  bench_ci95 = (bench['lo95'], bench['hi95'])
  delta_sign = readings.sign_preserving_delta(point['bench'])
  rows = []
  for arm in arms:
    column = f'b_{arm}'
    bias = summarize_boot(point, draws, [column]).row(0, named=True)
    failed = int(bias['n_failed'])
    withheld = failed > MAX_FAILED
    row = {
      'arm': arm,
      'att': point[f'att_{arm}'],
      'b': point[column],
      **{key: bias[key] for key in ('lo90', 'hi90', 'lo95', 'hi95')},
      'n_failed': failed,
      'withheld': withheld,
      'pretrend_gate': None,
    }
    if withheld:
      row |= dict.fromkeys(_READING_COLUMNS, WITHHELD)
      if arm == 'A6':
        row['pretrend_gate'] = WITHHELD
      rows.append(row)
      continue
    ci95, ci90 = (bias['lo95'], bias['hi95']), (bias['lo90'], bias['hi90'])
    verdict = bias_verdict(ci95, ci90, DELTA)
    z, _ = readings.standardized_difference(point[column], draws.get_column(column).to_numpy())
    row |= {
      'verdict_delta': _join(verdict),
      'correspondence': readings.correspondence(verdict),
      'verdict_net': _join(bias_verdict(ci95, ci90, readings.DELTA_NET)),
      'verdict_sign': _join(bias_verdict(ci95, ci90, delta_sign)),
      'effect_in_ci': _yes_no(readings.effect_in_ci(row['att'], bench_ci95)),
      'std_diff': f'{z:.2f}',
      'std_diff_agrees': _yes_no(readings.std_diff_agrees(z)),
    }
    if arm == 'A6':
      row['pretrend_gate'] = readings.pretrend_gate(pretrend_ci90)
    rows.append(row)
  return pl.DataFrame(rows, schema=_BIAS_SCHEMA)


def bracket_row(point: dict[str, float]) -> bool:
  """R10: whether the benchmark lies between the A2 and the A6 effect estimates."""
  return readings.brackets(point['bench'], point['att_A2'], point['att_A6'])


def placebo_row(point: dict[str, float], draws: pl.DataFrame) -> dict:
  """The placebo on its own region: the frozen label (freeze section 4) and R7's second reading.

  Keys `delta_p, lo90, hi90, n_failed, verdict, second_reading`. With more than `MAX_FAILED`
  failed replicates of `delta_p`, the two labels read `WITHHELD` (G10; plan 7, D2).
  """
  summary = summarize_boot(point, draws, ['delta_p']).row(0, named=True)
  failed = int(summary['n_failed'])
  out = {
    'delta_p': point['delta_p'],
    'lo90': summary['lo90'],
    'hi90': summary['hi90'],
    'n_failed': failed,
  }
  if failed > MAX_FAILED:
    return out | {'verdict': WITHHELD, 'second_reading': WITHHELD}
  ci90 = (summary['lo90'], summary['hi90'])
  return out | {
    'verdict': placebo_verdict(ci90, DELTA_P),
    'second_reading': readings.placebo_second_reading(ci90, DELTA_P),
  }


def fine_grid_check(
  odds: np.ndarray,
  y_c: np.ndarray,
  ybar_c: float,
  reps: MsmReplicates,
  ybar_c_reps: np.ndarray,
  bound: float,
  points: int = 500,
) -> tuple[bool, float | None]:
  """Whether `bound_test` rejects every Lambda in `np.linspace(1, bound, points + 1)[:-1]`.

  The R8 bound is the first Lambda that the test accepts only if the test is monotone between
  the bisection's probes (deferred item on `lower_bound`). A fixed point count keeps the cost
  the same for any bound. Returns `(holds, first Lambda not rejected or None)`; it stops at the
  first one. A bound of 1 leaves no Lambda in [1, bound), so it holds.
  """
  if bound <= 1.0:
    return True, None
  for lam in np.linspace(1.0, bound, points + 1)[:-1]:
    if not bound_test(odds, y_c, ybar_c, reps, ybar_c_reps, float(lam)).reject:
      return False, float(lam)
  return True, None
