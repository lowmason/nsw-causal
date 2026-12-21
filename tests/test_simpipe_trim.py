"""Phase 1 core of Stage 6: the BART frame, stored shares, the rebuilt region and stability.

Hand-made fits put draws on a 0.05 grid in float32, so some draws equal float32(0.9) exactly
(ties at c), some NSW shares equal q exactly, and some comparison means equal the lowest
retained NSW mean exactly (ties at the comparison floor).
"""

import numpy as np
import polars as pl
import pytest

from nsw_causal import trim
from nsw_causal.design import CONFIG
from nsw_causal.nsw import SAMPLE_DTYPE
from nsw_causal.simpipe_trim import (
  C_CPS,
  MAX_CHANGED,
  Q_STABILITY,
  BartSettings,
  TrimShares,
  bart_frame,
  fit_and_check,
  nsw_changed,
  region_from_shares,
  shares_from_fit,
)
from nsw_causal.simrun import COVARIATES

N_DRAWS = 20
C = np.float32(0.9)  # on the grid: a draw equal to it ties at c


def _grid(k: int) -> np.float32:
  return np.float32(round(k * 0.05, 2))


def _column(n_at_c: int, low: int) -> np.ndarray:
  """A man's N_DRAWS draws: `n_at_c` draws exactly at float32(0.9), the rest at grid step `low`."""
  return np.array([C] * n_at_c + [_grid(low)] * (N_DRAWS - n_at_c), dtype=np.float32)


def _rows(samples: list[str]) -> pl.DataFrame:
  return pl.DataFrame(
    {
      'sample': pl.Series(samples, dtype=SAMPLE_DTYPE),
      'row': pl.Series(range(len(samples)), dtype=pl.UInt32),
    }
  )


def _fit(draws: np.ndarray, rows: pl.DataFrame, seed: int = 7, mean=None) -> trim.MembershipFit:
  """A hand-made MembershipFit. `mean` defaults to the draws' own float32 mean."""
  mean = draws.mean(axis=0) if mean is None else mean
  return trim.MembershipFit(draws=draws, mean=mean, rows=rows, settings={'seed': seed})


# NSW men: draws at c, so their shares are 5/20, 10/20, 15/20, 4/20, 0 and 2/20.
NSW_AT_C = (5, 10, 15, 4, 0, 2)
NSW_SAMPLES_OF = ('treated', 'control', 'treated', 'control', 'treated', 'control')


def _tie_fit(seed: int = 7) -> trim.MembershipFit:
  """6 NSW men and 30 comparison men with ties at c, at q, and at the comparison floor.

  Comparison means are set by hand: 6 equal each NSW man's mean exactly, so whichever NSW man is
  the lowest retained one at a given q, some comparison man ties his mean. The others sit just
  below or just above it, or on the grid.
  """
  nsw = [_column(k, low) for k, low in zip(NSW_AT_C, (6, 8, 10, 12, 14, 4), strict=True)]
  rng = np.random.default_rng(3)
  comparison = [_column(int(rng.integers(0, 6)), int(rng.integers(0, 17))) for _ in range(30)]
  draws = np.column_stack(nsw + comparison).astype(np.float32)
  mean = draws.mean(axis=0).astype(np.float32)
  nsw_mean = mean[:6]
  for j, m in enumerate(nsw_mean):
    mean[6 + j] = m  # exact tie with NSW man j
    mean[12 + j] = np.nextafter(m, np.float32(0))  # just below
    mean[18 + j] = np.nextafter(m, np.float32(1))  # just above
  rows = _rows(list(NSW_SAMPLES_OF) + ['cps'] * 30)
  return _fit(draws, rows, seed, mean=mean)


@pytest.mark.parametrize('q', [0.25, 0.5, 0.75])
def test_region_from_shares_equals_retained_region(q):
  fit = _tie_fit()
  rebuilt = region_from_shares(shares_from_fit(fit, 0.9), 0.9, q)
  frozen = trim.retained_region(fit, 0.9, q)
  assert rebuilt.keep.equals(frozen.keep) and (rebuilt.c, rebuilt.q, rebuilt.seed) == (
    frozen.c,
    frozen.q,
    frozen.seed,
  )


@pytest.mark.parametrize('q', [0.25, 0.5, 0.75])
def test_tie_fit_exercises_both_ties(q):
  """The fixture really has an NSW share equal to q and a comparison man kept at the floor."""
  fit = _tie_fit()
  share = np.mean(fit.draws >= 0.9, axis=0)
  assert np.any(share[:6] == q)
  keep = trim.retained_region(fit, 0.9, q).keep.sort('row')
  kept = keep.get_column('kept').to_numpy()
  floor = fit.mean[:6][kept[:6]].min()
  at_floor = (fit.mean[6:] == floor) & kept[6:]
  below_floor = (fit.mean[6:] == np.nextafter(floor, np.float32(0))) & ~kept[6:]
  assert at_floor.any() and below_floor.any()


@pytest.mark.parametrize('q', [0.25, 0.5, 0.75])
def test_rebuilt_region_reasons_and_counts(q):
  """Known answer: NSW men with count/20 >= q are dropped, and the reasons follow."""
  shares = shares_from_fit(_tie_fit(), 0.9)
  assert shares.count[:6].tolist() == list(NSW_AT_C)
  keep = region_from_shares(shares, 0.9, q).keep.sort('row')
  dropped_nsw = [k / N_DRAWS >= q for k in NSW_AT_C]
  assert keep.get_column('kept').to_list()[:6] == [not d for d in dropped_nsw]
  reasons = keep.get_column('reason').to_list()[:6]
  assert reasons == [trim.NSW_DROPPED if d else trim.KEPT for d in dropped_nsw]


def test_shares_keep_mean_dtype():
  fit = _tie_fit()
  assert shares_from_fit(fit, 0.9).mean.dtype == fit.mean.dtype


def test_shares_fields():
  fit = _tie_fit(seed=11)
  shares = shares_from_fit(fit, 0.9)
  assert isinstance(shares, TrimShares)
  assert shares.count.dtype == np.int32 and shares.n_draws == N_DRAWS and shares.seed == 11
  assert shares.rows.equals(fit.rows)
  assert np.array_equal(shares.mean, fit.mean)
  assert np.array_equal(shares.count, (fit.draws >= np.float32(0.9)).sum(axis=0))


def test_bart_frame_labels_members_treated_only(frame3000):
  s = np.zeros(frame3000.height, bool)
  s[:445] = True
  f = bart_frame(frame3000, s)
  assert set(f['sample'].cast(pl.String).unique()) == {'treated', 'cps'}
  assert f['row'].to_list() == list(range(frame3000.height)) and f['s'].sum() == 445


def test_bart_frame_schema_and_labels(frame3000):
  rng = np.random.default_rng(5)
  s = rng.uniform(size=frame3000.height) < 0.2
  f = bart_frame(frame3000, s)
  assert f.columns == [*COVARIATES, 'sample', 'row', 's']
  assert f.schema['sample'] == SAMPLE_DTYPE
  assert f.schema['row'] == pl.UInt32 and f.schema['s'] == pl.Int8
  assert f['s'].to_numpy().astype(bool).tolist() == s.tolist()
  assert f['sample'].cast(pl.String).eq('treated').to_list() == s.tolist()
  assert f.select(COVARIATES).equals(frame3000.select(COVARIATES))


def test_bart_frame_is_blind_to_the_arm(frame3000):
  """BART reads membership s only (D2): the arm column a never reaches the frame or its labels."""
  sub = frame3000.head(200)
  s = sub.get_column('s').to_numpy().astype(bool)
  rng = np.random.default_rng(9)
  flipped = sub.with_columns(pl.Series('a', rng.integers(0, 2, sub.height), dtype=pl.Int8))
  assert not np.array_equal(flipped.get_column('a').to_numpy().astype(bool), s)
  f = bart_frame(flipped, s)
  assert 'a' not in f.columns
  assert f['sample'].cast(pl.String).eq('treated').to_list() == s.tolist()
  assert f.equals(bart_frame(sub.with_columns(pl.lit(0, dtype=pl.Int8).alias('a')), s))


def _region(kept: list[bool], samples: list[str]) -> trim.Region:
  keep = _rows(samples).with_columns(
    pl.Series('kept', kept, dtype=pl.Boolean), pl.lit(trim.KEPT).alias('reason')
  )
  return trim.Region(keep=keep, c=0.9, q=0.5, seed=1)


def test_nsw_changed_ignores_comparison_men():
  samples = ['treated'] * 3 + ['control'] * 3 + ['cps'] * 12
  a = [True] * 18
  b = [False, True, True, True, True, False] + [False] * 9 + [True] * 3
  assert nsw_changed(_region(a, samples), _region(b, samples)) == 2


def test_nsw_changed_counts_both_directions():
  samples = ['treated', 'control', 'treated', 'cps']
  a = _region([True, False, True, False], samples)
  b = _region([False, True, True, True], samples)
  assert nsw_changed(a, b) == 2


# The fake fitter: NSW men 0..5 and comparison men 6..35 (the _tie_fit rows). A fit's NSW
# shares at c come from `flips`, a map from (seed, ndpost) to the NSW men whose share is >= 0.5.


def _fake(flips: dict, calls: list):
  def fitter(frame, covariates, seed, ndpost, nskip, chains):
    calls.append((seed, ndpost, nskip, chains, tuple(covariates), frame.height))
    dropped = flips.get((seed, ndpost), ())
    nsw = [_column(15 if i in dropped else 0, 10) for i in range(8)]
    comparison = [_column(0, 2 + (j % 10)) for j in range(30)]
    draws = np.column_stack(nsw + comparison).astype(np.float32)
    rows = _rows(['treated'] * 4 + ['control'] * 4 + ['cps'] * 30)
    return _fit(draws, rows, seed)

  return fitter


FRAME = pl.DataFrame({'x': [0]})


def test_fit_and_check_doubles_once_when_unstable():
  calls = []
  fake = _fake({(1, 10): (0, 1, 2), (2, 10): (3, 4, 5)}, calls)
  result = fit_and_check(FRAME, (1, 2), BartSettings(10, 10, 2), fitter=fake)
  assert result.doubled and result.settings == BartSettings(20, 20, 2) and len(calls) == 4


def test_fit_and_check_keeps_the_doubled_fits():
  calls = []
  fake = _fake({(1, 10): (0, 1, 2), (2, 10): (3, 4, 5), (1, 20): (7,), (2, 20): (7,)}, calls)
  result = fit_and_check(FRAME, (1, 2), BartSettings(10, 10, 2), fitter=fake)
  assert [c[:4] for c in calls] == [(1, 10, 10, 2), (2, 10, 10, 2), (1, 20, 20, 2), (2, 20, 20, 2)]
  assert result.first.count[:8].tolist() == [0] * 7 + [15]
  assert result.second.count[:8].tolist() == [0] * 7 + [15]
  assert (result.first.seed, result.second.seed) == (1, 2)
  # changed_nsw is the count that triggered the doubling: the rule is checked once.
  assert result.changed_nsw == 6


def test_fit_and_check_doubles_at_most_once():
  calls = []
  unstable = {(1, n): (0, 1, 2) for n in (10, 20, 40)} | {(2, n): (3, 4, 5) for n in (10, 20, 40)}
  result = fit_and_check(FRAME, (1, 2), BartSettings(10, 10, 2), fitter=_fake(unstable, calls))
  assert len(calls) == 4 and result.doubled and result.settings == BartSettings(20, 20, 2)


def test_fit_and_check_keeps_settings_at_five_changes():
  calls = []
  fake = _fake({(1, 10): (0, 1, 2), (2, 10): (3, 4)}, calls)
  result = fit_and_check(FRAME, (1, 2), BartSettings(10, 10, 2), fitter=fake)
  assert not result.doubled and result.settings == BartSettings(10, 10, 2) and len(calls) == 2
  assert result.changed_nsw == MAX_CHANGED == 5


def test_fit_and_check_passes_frame_covariates_and_settings():
  calls = []
  frame = pl.DataFrame({'x': [0, 1, 2]})
  result = fit_and_check(frame, (3, 4), BartSettings(7, 9, 3), fitter=_fake({}, calls))
  assert calls == [
    (3, 7, 9, 3, tuple(CONFIG.bart_covariates), 3),
    (4, 7, 9, 3, tuple(CONFIG.bart_covariates), 3),
  ]
  assert result.changed_nsw == 0 and not result.doubled


def test_fit_and_check_no_doubling_on_overlap_error():
  calls = []
  every = tuple(range(8))
  fake = _fake({(1, 10): every, (2, 10): (0, 1, 2, 3, 4, 5)}, calls)
  result = fit_and_check(FRAME, (1, 2), BartSettings(10, 10, 2), fitter=fake)
  assert result.changed_nsw is None and not result.doubled and len(calls) == 2
  assert result.first.count[:8].tolist() == [15] * 8


def test_fit_and_check_no_doubling_on_overlap_error_in_second_fit():
  calls = []
  fake = _fake({(1, 10): (0, 1, 2, 3, 4, 5), (2, 10): tuple(range(8))}, calls)
  result = fit_and_check(FRAME, (1, 2), BartSettings(10, 10, 2), fitter=fake)
  assert result.changed_nsw is None and not result.doubled and len(calls) == 2


def test_constants_and_doubled():
  assert C_CPS == 0.9 and Q_STABILITY == 0.5 and MAX_CHANGED == 5
  assert BartSettings(100, 150, 2).doubled() == BartSettings(200, 300, 2)


@pytest.mark.slow
def test_real_bart_rebuild_matches(frame3000):
  sub = frame3000.head(300)
  frame = bart_frame(sub, sub.get_column('s').to_numpy().astype(bool))
  fit = trim.fit_membership_bart(frame, CONFIG.bart_covariates, 5, ndpost=20, nskip=20, chains=2)
  rebuilt = region_from_shares(shares_from_fit(fit, C_CPS), C_CPS, 0.5)
  frozen = trim.retained_region(fit, C_CPS, 0.5)
  assert rebuilt.keep.equals(frozen.keep)
  assert (rebuilt.c, rebuilt.q, rebuilt.seed) == (frozen.c, frozen.q, frozen.seed)
  assert shares_from_fit(fit, C_CPS).mean.dtype == fit.mean.dtype
