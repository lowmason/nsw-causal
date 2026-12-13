"""Tests for the cut algebra, the candidate summary and the pick gate of R21 (plan 7, Task 1)."""

import numpy as np
import polars as pl
import pytest

import nsw_causal.arms as arms
from nsw_causal import odds_region
from nsw_causal.basis import phi
from nsw_causal.nsw import SAMPLE_DTYPE
from nsw_causal.odds_region import (
  BIAS_COLUMNS,
  CANDIDATE_COLUMNS,
  CANDIDATE_RATIOS,
  FROZEN_CUT,
  FROZEN_RATIO,
  MAX_FAILED,
  N_COMPARISON,
  N_NSW,
  PICK_MARKER,
  PickNotLoggedError,
  Q,
  bias_rows,
  bracket_row,
  candidate_summary,
  cut_for_ratio,
  placebo_row,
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


# Task 5: the verdict and reading rows. Values in $1,000s.

WITHHELD = 'withheld (G10)'
READING_COLUMNS = (
  'verdict_delta',
  'correspondence',
  'verdict_net',
  'verdict_sign',
  'effect_in_ci',
  'std_diff',
  'std_diff_agrees',
)
N_DRAWS = 2000


def _spread(lo: float, hi: float, n_nan: int = 0) -> np.ndarray:
  values = np.linspace(lo, hi, N_DRAWS)
  values[:n_nan] = np.nan
  return values


def _draws(b_a2=None, b_a6=None, bench=None) -> pl.DataFrame:
  return pl.DataFrame(
    {
      'rep': np.arange(N_DRAWS),
      'bench': _spread(-0.4, 1.6) if bench is None else bench,
      'att_A2': _spread(0.0, 2.0),
      'b_A2': _spread(0.1, 0.9) if b_a2 is None else b_a2,
      'att_A6': _spread(0.0, 2.0),
      'b_A6': _spread(-4.0, 4.0) if b_a6 is None else b_a6,
    }
  )


POINT = {'bench': -0.5, 'att_A2': 0.3, 'b_A2': 0.5, 'att_A6': 0.7, 'b_A6': 0.1}


def _arm(frame: pl.DataFrame, arm: str) -> dict:
  return frame.filter(pl.col('arm').eq(arm)).row(0, named=True)


def test_bias_rows_frozen_and_second_readings():
  rows = bias_rows(POINT, _draws(), None)
  assert rows.get_column('arm').to_list() == ['A2', 'A6']
  assert rows.columns == list(BIAS_COLUMNS)
  a2 = _arm(rows, 'A2')
  assert a2['verdict_delta'] == 'inconsistent, agrees within delta'
  assert a2['correspondence'] == 'trivial difference'
  assert a2['verdict_net'] == 'inconsistent, agrees within delta'  # margin DELTA_NET
  # the sign-preserving margin is |bench| = 0.5: the 90% interval [0.14, 0.86] is not inside
  assert a2['verdict_sign'] == 'inconsistent'
  assert a2['att'] == POINT['att_A2'] and a2['b'] == POINT['b_A2']
  assert a2['n_failed'] == 0 and a2['withheld'] is False
  assert a2['lo90'] == pytest.approx(0.14, abs=1e-3) and a2['hi90'] == pytest.approx(0.86, abs=1e-3)
  assert a2['lo95'] == pytest.approx(0.12, abs=1e-3) and a2['hi95'] == pytest.approx(0.88, abs=1e-3)
  # bench 95% interval [-0.35, 1.55] holds att_A2 = 0.3
  assert a2['effect_in_ci'] == 'yes'
  sd = float(np.std(_spread(0.1, 0.9), ddof=1))
  assert a2['std_diff'] == f'{0.5 / sd:.2f}'
  assert a2['std_diff_agrees'] == 'no'  # 0.5 / 0.23 > 1.96


def test_bias_rows_net_margin_differs_from_delta():
  # 90% interval about [0.29, 1.91]: inside 3.4, not inside 1.35
  rows = bias_rows(POINT | {'bench': 2.5}, _draws(b_a2=_spread(0.2, 2.0)), None)
  a2 = _arm(rows, 'A2')
  assert a2['verdict_delta'] == 'inconsistent, agrees within delta'
  assert a2['verdict_net'] == 'inconsistent'
  assert a2['verdict_sign'] == 'inconsistent, agrees within delta'  # margin 2.5


def test_bias_rows_effect_outside_benchmark_interval_and_small_std_diff():
  rows = bias_rows(POINT | {'att_A6': 1.6}, _draws(), None)
  a6 = _arm(rows, 'A6')
  assert a6['effect_in_ci'] == 'no'  # bench 95% interval ends at 1.55
  assert a6['verdict_delta'] == 'inconclusive' and a6['correspondence'] == 'indeterminacy'
  assert a6['std_diff_agrees'] == 'yes'


def test_bias_rows_withheld_above_max_failed():
  rows = bias_rows(POINT, _draws(b_a2=_spread(0.1, 0.9, n_nan=MAX_FAILED + 1)), (-1.0, -0.5))
  a2, a6 = _arm(rows, 'A2'), _arm(rows, 'A6')
  assert a2['n_failed'] == 21 and a2['withheld'] is True
  assert all(a2[c] == WITHHELD for c in READING_COLUMNS)
  assert a2['pretrend_gate'] is None
  assert a6['withheld'] is False and a6['verdict_delta'] != WITHHELD


def test_bias_rows_withheld_a6_withholds_its_gate():
  rows = bias_rows(POINT, _draws(b_a6=_spread(-4.0, 4.0, n_nan=21)), (-1.0, -0.5))
  a6 = _arm(rows, 'A6')
  assert all(a6[c] == WITHHELD for c in (*READING_COLUMNS, 'pretrend_gate'))


def test_bias_rows_at_max_failed_not_withheld():
  rows = bias_rows(POINT, _draws(b_a2=_spread(0.1, 0.9, n_nan=MAX_FAILED)), None)
  a2 = _arm(rows, 'A2')
  assert MAX_FAILED == 20
  assert a2['n_failed'] == 20 and a2['withheld'] is False
  assert a2['verdict_delta'] == 'inconsistent, agrees within delta'


def test_bias_rows_pretrend_gate_only_on_a6():
  rows = bias_rows(POINT, _draws(), (-1.0, -0.5))
  assert _arm(rows, 'A2')['pretrend_gate'] is None
  assert _arm(rows, 'A6')['pretrend_gate'] == 'not supported by the pre-trend'
  rows = bias_rows(POINT, _draws(), (-1.0, 0.5))
  assert _arm(rows, 'A6')['pretrend_gate'] == 'pre-trend interval contains zero'
  rows = bias_rows(POINT, _draws(), None)
  assert _arm(rows, 'A6')['pretrend_gate'] == 'no pre-trend contrast'


def test_bias_rows_one_arm():
  rows = bias_rows(POINT, _draws(), None, arms=('A6',))
  assert rows.get_column('arm').to_list() == ['A6']


def test_bracket_row():
  assert bracket_row({'bench': 1.0, 'att_A2': 0.5, 'att_A6': 1.5})
  assert bracket_row({'bench': 1.0, 'att_A2': 1.5, 'att_A6': 0.5})
  assert not bracket_row({'bench': 2.0, 'att_A2': 0.5, 'att_A6': 1.5})
  assert not bracket_row({'bench': 0.2, 'att_A2': 0.5, 'att_A6': 1.5})


def _placebo_draws(lo: float, hi: float, n_nan: int = 0) -> pl.DataFrame:
  return pl.DataFrame({'rep': np.arange(N_DRAWS), 'delta_p': _spread(lo, hi, n_nan)})


def test_placebo_row_difference_branch():
  # 90% interval [-2.0, -0.5] after the tails are cut
  row = placebo_row({'delta_p': -1.2}, _placebo_draws(-2.25 + 1 / 6, -0.25 - 1 / 6))
  assert row['lo90'] == pytest.approx(-2.0, abs=1e-3) and row['hi90'] == pytest.approx(
    -0.5, abs=1e-3
  )
  assert row['verdict'] == 'inconclusive'
  assert row['second_reading'] == 'detected difference'
  assert row['delta_p'] == -1.2 and row['n_failed'] == 0


def test_placebo_row_pass():
  row = placebo_row({'delta_p': 0.0}, _placebo_draws(-0.5, 0.5))
  assert row['verdict'] == 'pass' and row['second_reading'] == 'pass'


def test_placebo_row_withheld():
  row = placebo_row({'delta_p': -1.2}, _placebo_draws(-2.25 + 1 / 6, -0.25 - 1 / 6, n_nan=21))
  assert row['n_failed'] == 21
  assert row['verdict'] == WITHHELD and row['second_reading'] == WITHHELD


def test_placebo_row_at_max_failed_not_withheld():
  row = placebo_row({'delta_p': -1.2}, _placebo_draws(-2.25 + 1 / 6, -0.25 - 1 / 6, n_nan=20))
  assert row['verdict'] == 'inconclusive' and row['second_reading'] == 'detected difference'


def test_bias_rows_sign_margin_is_the_size_of_a_negative_benchmark():
  # |bench| = 1.0 holds the 90% interval [0.14, 0.86]; a signed margin of -1.0 would not
  rows = bias_rows(POINT | {'bench': -1.0}, _draws(), None)
  assert _arm(rows, 'A2')['verdict_sign'] == 'inconsistent, agrees within delta'


def test_bias_rows_90_excludes_zero_but_95_holds_it():
  # 90% about [0.02, 0.95] excludes zero; 95% about [-0.004, 0.97] holds it
  rows = bias_rows(POINT, _draws(b_a2=_spread(-0.03, 1.0)), None)
  a2 = _arm(rows, 'A2')
  assert a2['lo90'] > 0 > a2['lo95']
  assert a2['verdict_delta'] == 'agrees within delta'
  assert a2['correspondence'] == 'equivalence'
  assert a2['verdict_net'] == 'agrees within delta'


def test_bias_rows_90_inside_delta_but_95_not():
  # 90% [1.125, 3.375] is inside 3.4; 95% [1.0625, 3.4375] is not
  rows = bias_rows(POINT | {'bench': -3.4}, _draws(b_a2=_spread(1.0, 3.5)), None)
  a2 = _arm(rows, 'A2')
  assert a2['hi90'] <= 3.4 < a2['hi95']
  assert a2['verdict_delta'] == 'inconsistent, agrees within delta'
  assert a2['verdict_net'] == 'inconsistent'
  assert a2['verdict_sign'] == 'inconsistent, agrees within delta'  # margin |bench| = 3.4


def test_bias_rows_effect_between_the_benchmark_90_and_95_bounds():
  # bench 90% interval ends at 1.50, 95% at 1.55
  assert _arm(bias_rows(POINT | {'att_A6': 1.52}, _draws(), None), 'A6')['effect_in_ci'] == 'yes'
  assert _arm(bias_rows(POINT | {'att_A6': 1.56}, _draws(), None), 'A6')['effect_in_ci'] == 'no'


class _Test:
  def __init__(self, reject: bool):
    self.reject = reject


def _stub_bound_test(monkeypatch, rejects):
  seen: list[float] = []

  def stub(odds, y_c, ybar_c, reps, ybar_c_reps, lam):
    seen.append(float(lam))
    return _Test(rejects(lam))

  monkeypatch.setattr(odds_region, 'bound_test', stub)
  return seen


def _call_fine_grid(bound: float, **kwargs):
  return odds_region.fine_grid_check(None, None, 0.0, None, None, bound, **kwargs)


def test_fine_grid_check_monotone_rejection_holds(monkeypatch):
  seen = _stub_bound_test(monkeypatch, lambda lam: True)
  assert _call_fine_grid(1.5) == (True, None)
  assert len(seen) == 500
  assert seen[0] == 1.0
  assert max(seen) < 1.5


def test_fine_grid_check_reports_the_first_non_rejected_dip(monkeypatch):
  _stub_bound_test(monkeypatch, lambda lam: not abs(lam - 1.3) < 0.05 and not lam > 1.45)
  holds, first = _call_fine_grid(1.5, points=5)
  assert holds is False
  assert first == pytest.approx(1.3)


def test_fine_grid_check_stops_at_the_first_failure(monkeypatch):
  seen = _stub_bound_test(monkeypatch, lambda lam: lam < 1.2)
  holds, first = _call_fine_grid(2.0, points=10)
  assert holds is False
  assert first == pytest.approx(1.2)
  assert seen[-1] == first


def test_fine_grid_check_bound_of_one_has_nothing_to_check(monkeypatch):
  seen = _stub_bound_test(monkeypatch, lambda lam: False)
  assert _call_fine_grid(1.0) == (True, None)
  assert seen == []
