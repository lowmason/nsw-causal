"""Cut algebra and the candidate table for the second region R21 (plan 7, Task 1).

The frozen cut c is on the membership probability, which carries the sample-size offset
n_comparison / n_nsw. A density-ratio cut r* removes the offset, so one r* means the same thing
in CPS-SSA-1 and PSID-1. `candidate_summary` shows covariate-only quantities, so a reader of the
table sees no outcome before the pick. `require_logged_pick` stops a run on a ratio that
`DEVIATIONS.md` ("After G5") does not name.
"""

import re
from collections.abc import Sequence

import numpy as np
import polars as pl

import nsw_causal.arms as arms
from nsw_causal.basis import phi
from nsw_causal.nsw import NSW_SAMPLES
from nsw_causal.realdata import retained_frame
from nsw_causal.simrun import ARM_FAILURES
from nsw_causal.trim import MembershipFit, OverlapError, retained_region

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
