"""Tests for the cut algebra, the candidate summary and the pick gate of R21 (plan 7, Task 1)."""

import numpy as np
import polars as pl
import pytest

import nsw_causal.arms as arms
from nsw_causal.basis import phi
from nsw_causal.nsw import SAMPLE_DTYPE
from nsw_causal.odds_region import (
  CANDIDATE_COLUMNS,
  CANDIDATE_RATIOS,
  FROZEN_CUT,
  FROZEN_RATIO,
  N_COMPARISON,
  N_NSW,
  PICK_MARKER,
  PickNotLoggedError,
  Q,
  candidate_summary,
  cut_for_ratio,
  ratio_for_cut,
  require_logged_pick,
  same_as_frozen,
)
from nsw_causal.trim import LogisticConvergenceError, MembershipFit

N_TREATED, N_CONTROL, N_CPS = 8, 4, 30
RATIO = 85.08
TERMS = ('age', 'educ')


def test_frozen_ratios_closed_form():
  assert ratio_for_cut(0.9, 445, 15992) == pytest.approx(323.4337, rel=1e-6)
  assert ratio_for_cut(0.8, 445, 2490) == pytest.approx(22.38202, rel=1e-6)


def test_cut_ratio_round_trip():
  for s in ('cps', 'psid'):
    for r in CANDIDATE_RATIOS:
      c = cut_for_ratio(r, N_NSW, N_COMPARISON[s])
      assert ratio_for_cut(c, N_NSW, N_COMPARISON[s]) == pytest.approx(r, rel=1e-12)
  assert cut_for_ratio(FROZEN_RATIO['cps'], N_NSW, N_COMPARISON['cps']) == pytest.approx(
    0.9, abs=1e-12
  )


def test_candidate_grid():
  assert len(CANDIDATE_RATIOS) == 5
  assert CANDIDATE_RATIOS[0] == FROZEN_RATIO['psid'] and CANDIDATE_RATIOS[-1] == FROZEN_RATIO['cps']
  assert np.allclose(
    np.diff(np.log(CANDIDATE_RATIOS)), np.log(CANDIDATE_RATIOS[1] / CANDIDATE_RATIOS[0])
  )


def _rows() -> pl.DataFrame:
  sample = ['treated'] * N_TREATED + ['control'] * N_CONTROL + ['cps'] * N_CPS
  row = list(range(N_TREATED)) + list(range(N_CONTROL)) + list(range(N_CPS))
  return pl.DataFrame(
    {'sample': pl.Series(sample, dtype=SAMPLE_DTYPE), 'row': pl.Series(row, dtype=pl.UInt32)}
  )


def _covariates(extra: dict | None = None) -> pl.DataFrame:
  rng = np.random.default_rng(0)
  n = N_TREATED + N_CONTROL + N_CPS
  frame = _rows().with_columns(
    pl.Series('age', rng.normal(30, 5, n)), pl.Series('educ', rng.normal(11, 2, n))
  )
  return frame.with_columns(**{k: pl.Series(k, v) for k, v in (extra or {}).items()})


def _fit(dropped: tuple[int, ...], ndraw: int = 4) -> MembershipFit:
  """NSW men are at 0.3 in every draw, except `dropped` positions at 0.99; comparison men are at
  or above 0.3, so none is dropped."""
  n = N_TREATED + N_CONTROL + N_CPS
  rng = np.random.default_rng(1)
  mean = np.full(n, 0.3)
  mean[N_TREATED + N_CONTROL :] = 0.3 + 0.1 * rng.uniform(size=N_CPS)
  draws = np.tile(mean, (ndraw, 1))
  draws[:, list(dropped)] = 0.99
  return MembershipFit(draws=draws, mean=draws.mean(axis=0), rows=_rows(), settings={'seed': 7})


def test_candidate_summary_columns_are_covariate_only():
  row = candidate_summary(
    _fit((0,)), _fit((0, N_TREATED)), _covariates(), 'cps', 'main', RATIO, TERMS
  )
  assert tuple(row) == CANDIDATE_COLUMNS
  for key in row:
    assert not any(bad in key for bad in ('re78', 'placebo', 'pretrend'))
    assert key == 'kind' or 'y' not in key.replace('overlap', '').replace('kind', '')
  assert row['kind'] == 'main' and row['sample'] == 'cps' and row['ratio'] == RATIO
  assert row['c'] == pytest.approx(cut_for_ratio(RATIO, N_NSW, N_COMPARISON['cps']))
  assert row['nsw_dropped'] == 1
  assert (row['treated'], row['control'], row['comparison']) == (N_TREATED - 1, N_CONTROL, N_CPS)
  assert row['changed_nsw'] == 1  # the refit also drops the first control man
  assert row['overlap'] == 'yes'
  assert row['kish_ess'] > 0 and 0 < row['max_weight_share'] <= 1
  assert isinstance(row['treated'], int) and isinstance(row['kish_ess'], float)


def test_candidate_summary_weights_use_retained_men_only():
  # the dropped NSW man must not enter the A2 fit: the ESS equals a direct fit on the rest
  fit = _fit((0,))
  row = candidate_summary(fit, fit, _covariates(), 'cps', 'main', RATIO, TERMS)
  assert row['changed_nsw'] == 0
  cov = _covariates()
  t = cov.filter(pl.col('sample').eq('treated') & pl.col('row').ne(0))
  k = cov.filter(pl.col('sample').eq('cps'))
  w = arms.a2_odds(phi(t, TERMS), phi(k, TERMS), np.zeros(k.height)).weights
  assert row['kish_ess'] == pytest.approx(arms.kish_ess(w))
  assert row['max_weight_share'] == pytest.approx(arms.max_weight_share(w))


def test_candidate_summary_rejects_outcome_column():
  covariates = _covariates({'re78': np.zeros(N_TREATED + N_CONTROL + N_CPS)})
  with pytest.raises(ValueError, match='re78'):
    candidate_summary(None, None, covariates, 'cps', 'main', RATIO, TERMS)


def test_candidate_summary_no_overlap():
  fit = _fit(tuple(range(N_TREATED + N_CONTROL)))
  fit = MembershipFit(
    draws=np.where(fit.draws > 0.9, 1.0, fit.draws),
    mean=fit.mean,
    rows=fit.rows,
    settings={'seed': 7},
  )
  row = candidate_summary(fit, fit, _covariates(), 'psid', 'placebo', RATIO, TERMS)
  assert row['overlap'] == 'no overlap'
  assert row['kind'] == 'placebo' and row['sample'] == 'psid'
  for key in ('treated', 'control', 'comparison', 'nsw_dropped', 'kish_ess', 'max_weight_share'):
    assert row[key] is None
  assert tuple(row) == CANDIDATE_COLUMNS


def test_candidate_summary_a2_fit_failed(monkeypatch):
  def boom(*args, **kwargs):
    raise LogisticConvergenceError('separation')

  monkeypatch.setattr(arms, 'a2_odds', boom)
  fit = _fit((0,))
  row = candidate_summary(fit, fit, _covariates(), 'cps', 'main', RATIO, TERMS)
  assert row['overlap'] == 'A2 fit failed'
  assert (row['treated'], row['control'], row['comparison']) == (N_TREATED - 1, N_CONTROL, N_CPS)
  assert row['nsw_dropped'] == 1
  assert row['kish_ess'] is None and row['max_weight_share'] is None


FROZEN_PART = '## Before\n\n| a |\n|---|\n| R21 cut: density ratio 85.08 |\n\n'
AFTER = '## After G5 (exploratory)\n\ntext\n\n| Date | Change |\n|---|---|\n'


def _row(ratio: float) -> str:
  return f'| 2026-12-09 | {PICK_MARKER.format(ratio=ratio)} chosen by Lowell | x |\n'


def test_require_logged_pick_accepts_row_under_after_g5():
  require_logged_pick(FROZEN_PART + AFTER + _row(43.64), 43.64)
  # a later section ends the scope, but the row sits before it
  require_logged_pick(FROZEN_PART + AFTER + _row(43.64) + '\n## Later\n', 43.64)


def test_require_logged_pick_rejects_missing_row():
  with pytest.raises(PickNotLoggedError):
    require_logged_pick(FROZEN_PART + AFTER, 43.64)
  assert issubclass(PickNotLoggedError, ValueError)


def test_require_logged_pick_rejects_row_above_after_g5():
  with pytest.raises(PickNotLoggedError):
    require_logged_pick(FROZEN_PART + AFTER, 85.08)


def test_require_logged_pick_rejects_row_below_next_heading():
  with pytest.raises(PickNotLoggedError):
    require_logged_pick(FROZEN_PART + AFTER + '\n## Later\n\n' + _row(43.64), 43.64)


def test_require_logged_pick_rejects_other_ratio():
  with pytest.raises(PickNotLoggedError):
    require_logged_pick(FROZEN_PART + AFTER + _row(85.08), 43.64)


def test_require_logged_pick_rejects_longer_number_with_same_prefix():
  with pytest.raises(PickNotLoggedError):
    require_logged_pick(FROZEN_PART + AFTER + _row(43.641), 43.64)


def test_require_logged_pick_rejects_marker_outside_a_table_row():
  text = FROZEN_PART + AFTER + f'{PICK_MARKER.format(ratio=43.64)} in prose\n'
  with pytest.raises(PickNotLoggedError):
    require_logged_pick(text, 43.64)


def _keep(kept_first: bool = True, order: tuple[int, ...] = (0, 1, 2)) -> pl.DataFrame:
  frame = pl.DataFrame(
    {
      'sample': pl.Series(['treated', 'cps', 'cps'], dtype=SAMPLE_DTYPE),
      'row': pl.Series([0, 0, 1], dtype=pl.UInt32),
      'kept': [kept_first, True, False],
      'reason': ['retained', 'retained', 'comparison: mean membership below the lowest retained'],
    }
  )
  return frame[list(order)]


def test_same_as_frozen():
  assert same_as_frozen(_keep(), _keep())
  assert not same_as_frozen(_keep(), _keep(kept_first=False))
  assert same_as_frozen(_keep(), _keep(order=(2, 0, 1)))
  assert not same_as_frozen(_keep(), _keep().head(2))
  changed_reason = _keep().with_columns(pl.col('reason').str.replace('retained', 'kept'))
  assert not same_as_frozen(_keep(), changed_reason)


def test_frozen_constants():
  assert (N_NSW, N_COMPARISON, Q) == (445, {'cps': 15992, 'psid': 2490}, 0.5)
  assert FROZEN_CUT == {'cps': 0.9, 'psid': 0.8}
  assert FROZEN_RATIO['cps'] == pytest.approx(323.4337, rel=1e-6)
  assert FROZEN_RATIO['psid'] == pytest.approx(22.38202, rel=1e-6)
  assert CANDIDATE_RATIOS[2] == pytest.approx(
    np.sqrt(FROZEN_RATIO['psid'] * FROZEN_RATIO['cps']), rel=1e-12
  )


def test_candidate_summary_drops_nsw_man_at_exactly_q_of_draws():
  # share of draws at or above c: 2 of 4 = q drops the man, 1 of 4 does not
  fit = _fit(())
  draws = fit.draws.copy()
  draws[:2, 0] = 0.99
  draws[:1, 1] = 0.99
  fit = MembershipFit(draws=draws, mean=draws.mean(axis=0), rows=fit.rows, settings={'seed': 7})
  row = candidate_summary(fit, fit, _covariates(), 'cps', 'main', RATIO, TERMS)
  assert row['nsw_dropped'] == 1 and row['treated'] == N_TREATED - 1


def test_candidate_summary_counts_dropped_control_men():
  fit = _fit((N_TREATED, N_TREATED + 1))
  row = candidate_summary(fit, fit, _covariates(), 'cps', 'main', RATIO, TERMS)
  assert row['nsw_dropped'] == 2 and row['control'] == N_CONTROL - 2
  assert row['treated'] == N_TREATED


def test_candidate_summary_a2_fits_treated_against_comparison_only():
  # a control man in the A2 fit would change the weights: compare with a fit on treated only
  fit = _fit(())
  row = candidate_summary(fit, fit, _covariates(), 'cps', 'main', RATIO, TERMS)
  cov = _covariates()
  t = cov.filter(pl.col('sample').eq('treated'))
  k = cov.filter(pl.col('sample').eq('cps'))
  w = arms.a2_odds(phi(t, TERMS), phi(k, TERMS), np.zeros(k.height)).weights
  assert row['kish_ess'] == pytest.approx(arms.kish_ess(w))
  assert row['max_weight_share'] == pytest.approx(arms.max_weight_share(w))
  assert row['kish_ess'] != pytest.approx(row['max_weight_share'])


def test_candidate_summary_changed_counts_comparison_men_apart():
  # a comparison man who flips status is not an NSW change
  fit = _fit(())
  draws = fit.draws.copy()
  draws[:, N_TREATED + N_CONTROL] = 0.0  # below the NSW floor: dropped in the refit
  refit = MembershipFit(draws=draws, mean=draws.mean(axis=0), rows=fit.rows, settings={'seed': 7})
  row = candidate_summary(fit, refit, _covariates(), 'cps', 'main', RATIO, TERMS)
  assert row['changed_nsw'] == 0


def test_candidate_summary_changed_counts_treated_and_control():
  row = candidate_summary(
    _fit(()), _fit((0, N_TREATED)), _covariates(), 'cps', 'main', RATIO, TERMS
  )
  assert row['changed_nsw'] == 2
