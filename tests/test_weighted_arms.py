"""Tests for the weighted arms: unit weights and count weights reduce to the frozen arms.

Unit weights must give the frozen arm. Count weights (the bincount of one bootstrap draw, with
zeros for the men not drawn) must give the frozen arm run on the drawn rows, repeated.
"""

import numpy as np
import polars as pl
import pytest
from scipy.special import expit

from nsw_causal.arms import (
  a0_unweighted,
  a1_linear,
  a2_odds,
  a3_calibration,
  a4_augmented,
  a6_cdid,
)
from nsw_causal.basis import phi
from nsw_causal.calibrate import CalibrationError, entropy_balance
from nsw_causal.trim import LogisticConvergenceError, fit_logistic
from nsw_causal.weighted_arms import (
  a0_w,
  a1_w,
  a2_w,
  a3_w,
  a4_w,
  a6_w,
  entropy_balance_w,
  fit_logistic_w,
  weighted_lstsq,
)
from tests.test_arms import REALISTIC_TERMS, _realistic_comparison

ARMS = ['A0', 'A1', 'A2', 'A3', 'A4', 'A6']
N_T, N_C = 40, 300
TERMS = ['age', 'educ', 'age2', 'educ2']  # phi = [1, x1, x2, x1^2, x2^2]
D_TERMS = ['age', 'educ']  # the A6 basis, without the squares

# The covariates are standard normal. Treated men are shifted by 0.5, so the odds weights vary.
_rng = np.random.default_rng(0)
x_t = _rng.standard_normal((N_T, 2)) + 0.5
x_c = _rng.standard_normal((N_C, 2))
y_c = 2 + x_c @ np.array([1.0, -1.0]) + _rng.standard_normal(N_C)
dy_c = 0.5 * x_c[:, 0] + _rng.standard_normal(N_C)  # the change score of A6, a distinct outcome
frame_t = pl.DataFrame({'age': x_t[:, 0], 'educ': x_t[:, 1]})
frame_c = pl.DataFrame({'age': x_c[:, 0], 'educ': x_c[:, 1]})
ALL_T, ALL_C = np.arange(N_T), np.arange(N_C)
ones_t, ones_c = np.ones(N_T), np.ones(N_C)

# One stratified draw: positions drawn with replacement within each group.
_draw_rng = np.random.default_rng(1)
draw_t = _draw_rng.integers(0, N_T, N_T)
draw_c = _draw_rng.integers(0, N_C, N_C)
counts_t = np.bincount(draw_t, minlength=N_T).astype(np.float64)
counts_c = np.bincount(draw_c, minlength=N_C).astype(np.float64)

# Inputs of the entropy-balancing test: no intercept column, the base weights are the counts.
phi_c = phi(frame_c, TERMS)[:, 1:]
target = np.average(phi(frame_t, TERMS)[:, 1:], axis=0, weights=counts_t)
base = counts_c

# Inputs of the logistic test: a saturated design (an intercept and two cell indicators), where
# doubling the weights of s = 1 moves the intercept by exactly log 2 and no other coefficient.
_cell_rng = np.random.default_rng(2)
_cell = _cell_rng.integers(0, 3, 400)
x = np.column_stack([np.ones(400), _cell == 1, _cell == 2]).astype(np.float64)
s = (_cell_rng.uniform(size=400) < np.array([0.2, 0.4, 0.6])[_cell]).astype(np.float64)
w = _cell_rng.uniform(0.5, 2.0, 400)


def _run_frozen(arm, rows_t, rows_c):
  """The frozen arm on the given rows of each group (a row listed twice is a repeated man)."""
  ft, fc, yc, dyc = frame_t[rows_t], frame_c[rows_c], y_c[rows_c], dy_c[rows_c]
  if arm == 'A0':
    return a0_unweighted(yc)
  if arm == 'A3':
    return a3_calibration(ft, fc, yc, TERMS)
  if arm == 'A6':
    return a6_cdid(phi(ft, D_TERMS), phi(fc, D_TERMS), dyc)
  arm_fn = {'A1': a1_linear, 'A2': a2_odds, 'A4': a4_augmented}[arm]
  return arm_fn(phi(ft, TERMS), phi(fc, TERMS), yc)


def frozen(arm):
  return _run_frozen(arm, ALL_T, ALL_C)


def frozen_fit_on_draw(arm):
  return _run_frozen(arm, draw_t, draw_c)


def frozen_on_draw(arm):
  return frozen_fit_on_draw(arm).control_mean


def weighted(arm, u_t, u_c):
  if arm == 'A0':
    return a0_w(y_c, u_c)
  if arm == 'A3':
    return a3_w(frame_t, frame_c, y_c, TERMS, u_t, u_c)
  if arm == 'A6':
    return a6_w(phi(frame_t, D_TERMS), phi(frame_c, D_TERMS), dy_c, u_t, u_c)
  arm_fn = {'A1': a1_w, 'A2': a2_w, 'A4': a4_w}[arm]
  return arm_fn(phi(frame_t, TERMS), phi(frame_c, TERMS), y_c, u_t, u_c)


def _assert_info_equal(got, want, abs_tol):
  assert got.keys() == want.keys()
  for key, value in want.items():
    if isinstance(value, list):
      assert got[key] == value
    else:
      assert np.asarray(got[key]) == pytest.approx(np.asarray(value), abs=abs_tol)


# The plan's tests.


@pytest.mark.parametrize('arm', ['A0', 'A1', 'A2', 'A3', 'A4', 'A6'])
def test_unit_weights_equal_the_frozen_arm(arm):
  assert weighted(arm, ones_t, ones_c).control_mean == pytest.approx(
    frozen(arm).control_mean, abs=1e-10
  )


@pytest.mark.parametrize('arm', ['A0', 'A1', 'A2', 'A3', 'A4', 'A6'])
def test_count_weights_equal_duplicated_rows(arm):
  # one stratified draw: bincount of the drawn positions as weights,
  # against the frozen arm on the drawn rows
  assert weighted(arm, counts_t, counts_c).control_mean == pytest.approx(
    frozen_on_draw(arm), abs=1e-8
  )


def test_logistic_w_scaling_weights_moves_only_the_intercept():
  b1, b2 = fit_logistic_w(x, s, w), fit_logistic_w(x, s, np.where(s == 1, 2 * w, w))
  assert b2[1:] == pytest.approx(b1[1:], abs=1e-8) and b2[0] == pytest.approx(
    b1[0] + np.log(2), abs=1e-8
  )


def test_entropy_balance_w_balances_the_base_weighted_target():
  w = entropy_balance_w(phi_c, target, base)
  assert w @ phi_c == pytest.approx(target, abs=1e-6) and w.sum() == pytest.approx(1.0)


# Added tests.


def test_fixture_draw_has_zero_counts_and_unequal_counts():
  assert (counts_t == 0).any() and (counts_c == 0).any()
  assert counts_t.max() > 1 and counts_c.max() > 1


@pytest.mark.parametrize('arm', ARMS)
def test_weighted_fit_has_the_frozen_name_info_keys_and_no_se(arm):
  fit, want = weighted(arm, ones_t, ones_c), frozen(arm)
  assert fit.arm == want.arm == arm
  assert fit.info.keys() == want.info.keys()
  assert np.isnan(fit.se_if)
  assert (fit.weights is None) == (want.weights is None)


@pytest.mark.parametrize('arm', ARMS)
def test_unit_weights_equal_the_frozen_weights_and_info(arm):
  fit, want = weighted(arm, ones_t, ones_c), frozen(arm)
  if want.weights is None:
    assert fit.weights is None
  else:
    np.testing.assert_allclose(fit.weights, want.weights, atol=1e-10)
  _assert_info_equal(fit.info, want.info, 1e-10)


@pytest.mark.parametrize('arm', ARMS)
def test_count_weights_equal_the_frozen_weights_and_info_on_duplicated_rows(arm):
  fit, want = weighted(arm, counts_t, counts_c), frozen_fit_on_draw(arm)
  if want.weights is None:
    assert fit.weights is None
  else:
    # the weight on a man is the sum of the weights on his copies
    summed = np.bincount(draw_c, weights=want.weights, minlength=N_C)
    np.testing.assert_allclose(fit.weights, summed, atol=1e-8)
    assert fit.weights.sum() == pytest.approx(1.0)
    assert (fit.weights[counts_c == 0] == 0).all()
  _assert_info_equal(fit.info, want.info, 1e-8)


@pytest.mark.parametrize('arm', ARMS)
def test_rescaling_every_weight_leaves_the_estimate_unchanged(arm):
  # A count draw sums to the group size, so an estimator that divides by n and not by the sum of
  # the weights passes the count test. A common factor on all the weights finds it.
  fit = weighted(arm, 2.5 * counts_t, 2.5 * counts_c)
  assert fit.control_mean == pytest.approx(weighted(arm, counts_t, counts_c).control_mean, abs=1e-8)


def test_a1_negative_weight_share_is_weighted():
  fit, want = weighted('A1', counts_t, counts_c), frozen_fit_on_draw('A1')
  assert 0 < want.info['neg_share'] < 1
  assert fit.info['neg_share'] == pytest.approx(want.info['neg_share'], abs=1e-10)
  assert fit.info['neg_mass'] == pytest.approx(want.info['neg_mass'], abs=1e-10)


def _a3_frame_t(age):
  return pl.DataFrame({'age': age, 'educ': x_t[:, 1]})


def test_a3_fallback_drops_in_the_frozen_order_at_unit_and_count_weights():
  # Treated age is split evenly at -6 and 6: its mean square, 36, lies above every comparison
  # age2, so the target is outside the hull until age2 goes, after educ2 (FALLBACK_ORDER).
  frame = _a3_frame_t(np.where(np.arange(N_T) % 2 == 0, -6.0, 6.0))
  frozen_unit = a3_calibration(frame, frame_c, y_c, TERMS)
  assert frozen_unit.info['dropped'] == ['educ2', 'age2']
  fit = a3_w(frame, frame_c, y_c, TERMS, ones_t, ones_c)
  assert fit.info == frozen_unit.info
  assert fit.control_mean == pytest.approx(frozen_unit.control_mean, abs=1e-10)
  frozen_draw = a3_calibration(frame[draw_t], frame_c[draw_c], y_c[draw_c], TERMS)
  fit = a3_w(frame, frame_c, y_c, TERMS, counts_t, counts_c)
  assert fit.info == frozen_draw.info == {'dropped': ['educ2', 'age2'], 'terms': ['age', 'educ']}
  assert fit.control_mean == pytest.approx(frozen_draw.control_mean, abs=1e-8)


def test_a3_fallback_stops_after_the_first_drop_that_works():
  # Treated educ is split evenly at -6 and 6, so only educ2 is out of the hull: one drop is enough.
  frame = pl.DataFrame({'age': x_t[:, 0], 'educ': np.where(np.arange(N_T) % 2 == 0, -6.0, 6.0)})
  frozen_unit = a3_calibration(frame, frame_c, y_c, TERMS)
  assert frozen_unit.info['dropped'] == ['educ2']
  fit = a3_w(frame, frame_c, y_c, TERMS, ones_t, ones_c)
  assert fit.info == frozen_unit.info
  frozen_draw = a3_calibration(frame[draw_t], frame_c[draw_c], y_c[draw_c], TERMS)
  fit = a3_w(frame, frame_c, y_c, TERMS, counts_t, counts_c)
  assert fit.info == frozen_draw.info == {'dropped': ['educ2'], 'terms': ['age', 'educ', 'age2']}
  assert fit.control_mean == pytest.approx(frozen_draw.control_mean, abs=1e-8)


def test_a3_raises_when_every_drop_fails():
  frame = _a3_frame_t(np.full(N_T, 50.0))  # the mean age is far outside the comparison range
  with pytest.raises(CalibrationError):
    a3_calibration(frame, frame_c, y_c, ['age', 'age2'])
  with pytest.raises(CalibrationError):
    a3_w(frame, frame_c, y_c, ['age', 'age2'], ones_t, ones_c)


def test_a3_target_is_the_treated_weighted_mean():
  fit = a3_w(frame_t, frame_c, y_c, TERMS, counts_t, counts_c)
  want = np.average(phi(frame_t, TERMS), axis=0, weights=counts_t)
  assert fit.weights @ phi(frame_c, TERMS) == pytest.approx(want, abs=1e-6)


def test_a4_is_a1_prediction_plus_the_a2_weighted_residual_mean():
  phi_t, phi_c_all = phi(frame_t, TERMS), phi(frame_c, TERMS)
  fit = a4_w(phi_t, phi_c_all, y_c, counts_t, counts_c)
  residual = y_c - phi_c_all @ weighted_lstsq(phi_c_all, y_c, counts_c)
  a1 = a1_w(phi_t, phi_c_all, y_c, counts_t, counts_c)
  a2 = a2_w(phi_t, phi_c_all, y_c, counts_t, counts_c)
  assert fit.info['prediction'] == pytest.approx(a1.control_mean, abs=1e-12)
  assert fit.info['correction'] == pytest.approx(a2.weights @ residual, abs=1e-12)
  assert fit.control_mean == pytest.approx(a1.control_mean + a2.weights @ residual, abs=1e-12)
  np.testing.assert_allclose(fit.weights, a2.weights, atol=1e-12)


def test_a6_is_a2_on_the_change_score_with_its_own_name():
  d_t, d_c = phi(frame_t, D_TERMS), phi(frame_c, D_TERMS)
  fit = a6_w(d_t, d_c, dy_c, counts_t, counts_c)
  a2 = a2_w(d_t, d_c, dy_c, counts_t, counts_c)
  assert fit.arm == 'A6'
  assert fit.control_mean == pytest.approx(a2.control_mean, abs=1e-12)
  assert fit.control_mean != pytest.approx(a2_w(d_t, d_c, y_c, counts_t, counts_c).control_mean)


def test_a0_is_the_weighted_mean_and_has_no_weights():
  fit = a0_w(y_c, counts_c)
  assert fit.control_mean == pytest.approx(np.average(y_c, weights=counts_c), abs=1e-12)
  assert fit.weights is None and fit.arm == 'A0'


def test_a2_weights_are_the_normalized_comparison_weights_times_the_odds():
  phi_t, phi_c_all = phi(frame_t, TERMS), phi(frame_c, TERMS)
  fit = a2_w(phi_t, phi_c_all, y_c, counts_t, counts_c)
  odds = np.exp(phi_c_all @ fit.info['beta'])
  np.testing.assert_allclose(fit.weights, counts_c * odds / (counts_c @ odds), atol=1e-12)
  assert fit.control_mean == pytest.approx(fit.weights @ y_c, abs=1e-12)


def test_weighted_lstsq_equals_least_squares_on_duplicated_rows():
  phi_c_all = phi(frame_c, TERMS)
  want = np.linalg.lstsq(phi_c_all[draw_c], y_c[draw_c], rcond=None)[0]
  np.testing.assert_allclose(weighted_lstsq(phi_c_all, y_c, counts_c), want, atol=1e-10)


def test_weighted_lstsq_solves_the_normal_equations_for_fractional_weights():
  phi_c_all = phi(frame_c, TERMS)
  weight = np.random.default_rng(5).uniform(0.1, 3.0, N_C)
  beta = weighted_lstsq(phi_c_all, y_c, weight)
  np.testing.assert_allclose(phi_c_all.T @ (weight * (y_c - phi_c_all @ beta)), 0, atol=1e-9)


def test_fit_logistic_w_at_unit_weights_is_fit_logistic():
  x_all = np.vstack([phi(frame_t, TERMS), phi(frame_c, TERMS)])
  s_all = np.concatenate([ones_t, np.zeros(N_C)])
  want = fit_logistic(x_all, s_all)
  np.testing.assert_allclose(fit_logistic_w(x_all, s_all, np.ones(N_T + N_C)), want, atol=1e-10)


def test_fit_logistic_w_at_count_weights_is_fit_logistic_on_duplicated_rows():
  x_all = np.vstack([phi(frame_t, TERMS), phi(frame_c, TERMS)])
  s_all = np.concatenate([ones_t, np.zeros(N_C)])
  rows = np.concatenate([draw_t, N_T + draw_c])
  want = fit_logistic(x_all[rows], s_all[rows])
  got = fit_logistic_w(x_all, s_all, np.concatenate([counts_t, counts_c]))
  np.testing.assert_allclose(got, want, atol=1e-7)


def test_fit_logistic_w_raises_a_named_error_without_an_mle():
  xs = np.column_stack([np.ones(200), np.linspace(-1.0, 1.0, 200)])
  separated = (xs[:, 1] > 0).astype(np.float64)
  with pytest.raises(LogisticConvergenceError):
    fit_logistic_w(xs, separated, np.ones(200))


def test_fit_logistic_w_ignores_the_rows_with_zero_weight():
  # The rows with weight 0 carry the opposite labels: they would change the fit if they counted.
  rng = np.random.default_rng(6)
  xs = np.column_stack([np.ones(200), rng.standard_normal(200)])
  overlap = (rng.uniform(size=200) < expit(1.5 * xs[:, 1])).astype(np.float64)
  keep = np.arange(200) % 2 == 0
  labels = np.where(keep, overlap, 1 - overlap)
  want = fit_logistic(xs[keep], labels[keep])
  got = fit_logistic_w(xs, labels, keep.astype(np.float64))
  np.testing.assert_allclose(got, want, atol=1e-10)
  assert not np.allclose(got, fit_logistic(xs, labels), atol=1e-3)


def test_fit_logistic_w_raises_the_named_error_for_a_singular_design():
  rng = np.random.default_rng(7)
  xs = np.column_stack([np.ones(200), rng.standard_normal(200), np.zeros(200)])
  labels = (rng.uniform(size=200) < 0.5).astype(np.float64)
  with pytest.raises(LogisticConvergenceError):
    fit_logistic(xs, labels)
  with pytest.raises(LogisticConvergenceError):
    fit_logistic_w(xs, labels, np.ones(200))


def test_fit_logistic_w_convergence_ignores_a_zero_weight_row_with_huge_leverage():
  # The frozen fit on the repeated rows never sees a man who was not drawn.
  x_all = np.vstack([phi(frame_t, TERMS), phi(frame_c, TERMS)])
  s_all = np.concatenate([ones_t, np.zeros(N_C)])
  weight = np.concatenate([counts_t, counts_c])
  far = np.zeros((1, x_all.shape[1]))
  far[0, 1] = 1e12
  got = fit_logistic_w(np.vstack([x_all, far]), np.append(s_all, 1.0), np.append(weight, 0.0))
  np.testing.assert_allclose(got, fit_logistic_w(x_all, s_all, weight), atol=1e-10)


def test_entropy_balance_w_gives_zero_weight_to_rows_with_zero_base():
  weights = entropy_balance_w(phi_c, target, base)
  assert (weights[base == 0] == 0).all() and (weights[base > 0] > 0).all()


def test_entropy_balance_w_equals_entropy_balance_on_duplicated_rows():
  weights = entropy_balance_w(phi_c, target, base)
  duplicated = entropy_balance(phi_c[draw_c], target)
  np.testing.assert_allclose(
    weights, np.bincount(draw_c, weights=duplicated, minlength=N_C), atol=1e-8
  )


def test_entropy_balance_w_at_unit_base_is_entropy_balance():
  weights = entropy_balance_w(phi_c, target, ones_c)
  np.testing.assert_allclose(weights, entropy_balance(phi_c, target), atol=1e-12)


def test_entropy_balance_w_returns_none_outside_the_hull_of_the_rows_with_positive_base():
  assert entropy_balance_w(phi_c, target + 100.0, base) is None
  # the mean of every row is balanced by all the rows, and not by two rows alone
  mean = phi_c.mean(axis=0)
  two_rows = np.zeros(N_C)
  two_rows[:2] = 1.0
  assert entropy_balance_w(phi_c, mean, ones_c) is not None
  assert entropy_balance_w(phi_c, mean, two_rows) is None


@pytest.mark.parametrize('seed', [0, 2, 6, 10, 24, 25])
def test_entropy_balance_w_balances_realistic_earnings_columns(seed):
  # Squared earnings in the thousands: trust-ncg stops short of 1e-6, the Newton steps finish.
  rng = np.random.default_rng(seed)
  n = 2000
  columns = phi(_realistic_comparison(rng, n), REALISTIC_TERMS)[:, 1:]
  goal = columns[rng.choice(n, n // 2, replace=False)].mean(axis=0)
  draw_base = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
  weights = entropy_balance_w(columns, goal, draw_base)
  assert weights is not None
  np.testing.assert_allclose(weights @ columns, goal, atol=1e-6)
  assert (weights[draw_base == 0] == 0).all()


@pytest.mark.parametrize(('n', 'seed'), [(60, 51), (60, 99)])
def test_entropy_balance_w_returns_none_when_the_balance_stays_above_the_tolerance(n, seed):
  # Few rows, many columns: the solve ends finite but off target. It must not return weights.
  rng = np.random.default_rng(seed)
  columns = phi(_realistic_comparison(rng, n), REALISTIC_TERMS)[:, 1:]
  goal = columns[rng.choice(n, max(2, n // 10), replace=False)].mean(axis=0)
  assert entropy_balance(columns, goal) is None
  assert entropy_balance_w(columns, goal, np.ones(n)) is None


@pytest.mark.parametrize(('n', 'seed'), [(20, 14), (60, 51), (60, 62), (60, 99)])
def test_entropy_balance_w_at_unit_base_equals_entropy_balance_on_ill_conditioned_columns(n, seed):
  # Few rows, many columns: the solve is ill-conditioned, and a copy of the rows would show in it.
  rng = np.random.default_rng(seed)
  columns = phi(_realistic_comparison(rng, n), REALISTIC_TERMS)[:, 1:]
  goal = columns[rng.choice(n, max(2, n // 10), replace=False)].mean(axis=0)
  frozen_weights = entropy_balance(columns, goal)
  weights = entropy_balance_w(columns, goal, np.ones(n))
  assert (weights is None) == (frozen_weights is None)
  if weights is not None:
    np.testing.assert_array_equal(weights, frozen_weights)
