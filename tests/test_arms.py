"""Tests for arms A0-A2, on synthetic scenario-(a)-like data."""

import numpy as np
import polars as pl
import pytest

from nsw_causal.arms import (
  ArmFit,
  a0_unweighted,
  a1_linear,
  a2_odds,
  a3_calibration,
  a4_augmented,
  att,
  kish_ess,
  max_weight_share,
)
from nsw_causal.basis import phi
from nsw_causal.calibrate import FALLBACK_ORDER, CalibrationError, entropy_balance

N_C = 5000
N_T = 300
SEED = 20261206
TRUTH = 1.5  # simulated truth: E[Y(0) | S = 1]


@pytest.fixture(scope='module')
def synthetic():
  """Membership is logistic in (x1, x2); Y(0) is linear in them with noise."""
  rng = np.random.default_rng(SEED)
  x = rng.normal(size=(40_000, 2))
  eta = -2.0 + 0.8 * x[:, 0] - 0.5 * x[:, 1]
  s = rng.uniform(size=x.shape[0]) < 1 / (1 + np.exp(-eta))
  treated = x[s][:N_T]
  comparison = x[~s][:N_C]
  # Treated truth is computed from the treated covariates, not assumed: Y(0) = 1 + 0.5 x1 + 0.25 x2.
  phi_t = np.column_stack([np.ones(N_T), treated])
  phi_c = np.column_stack([np.ones(N_C), comparison])
  beta = np.array([1.0, 0.5, 0.25])
  y_c = phi_c @ beta + rng.normal(size=N_C)
  truth = float((phi_t @ beta).mean())
  return phi_t, phi_c, y_c, truth


def test_a1_implied_weights_sum_to_one_and_balance(synthetic):
  phi_t, phi_c, y_c, _ = synthetic
  f = a1_linear(phi_t, phi_c, y_c)
  assert np.isclose(f.weights.sum(), 1)
  np.testing.assert_allclose(f.weights @ phi_c, phi_t.mean(0), atol=1e-8)
  assert np.isclose(f.weights @ y_c, f.control_mean)


def test_a1_reports_negative_weights(synthetic):
  phi_t, phi_c, y_c, _ = synthetic
  f = a1_linear(phi_t, phi_c, y_c)
  neg = f.weights < 0
  assert f.info['neg_share'] == pytest.approx(neg.mean())
  assert f.info['neg_mass'] == pytest.approx(-f.weights[neg].sum())
  assert 0 < f.info['neg_share'] < 1


def test_a1_recovers_truth_under_correct_model(synthetic):
  phi_t, phi_c, y_c, truth = synthetic
  f = a1_linear(phi_t, phi_c, y_c)
  assert abs(f.control_mean - truth) < 3 * f.se_if


def test_a2_recovers_truth_under_correct_model(synthetic):
  phi_t, phi_c, y_c, truth = synthetic
  f = a2_odds(phi_t, phi_c, y_c)
  assert abs(f.control_mean - truth) < 3 * f.se_if
  assert np.isclose(f.weights.sum(), 1)
  assert (f.weights > 0).all()
  assert np.isclose(f.weights @ y_c, f.control_mean)


def test_a2_weights_balance_the_basis_approximately(synthetic):
  # ML logistic scores satisfy sum_t phi = sum_c p * phi; odds weights reproduce this exactly
  # when p is fitted on the pooled sample only up to the n_t/n_c scaling, so balance is tight.
  phi_t, phi_c, y_c, _ = synthetic
  f = a2_odds(phi_t, phi_c, y_c)
  np.testing.assert_allclose(f.weights @ phi_c, phi_t.mean(0), atol=0.05)


def test_a0_equals_simple_mean(synthetic):
  _, _, y_c, _ = synthetic
  f = a0_unweighted(y_c)
  assert f.control_mean == pytest.approx(y_c.mean())
  assert f.weights is None
  assert f.se_if == pytest.approx(y_c.std(ddof=0) / np.sqrt(y_c.size))
  assert f.arm == 'A0'


def test_att_subtracts_control_mean_and_combines_se():
  y_t = np.array([3.0, 5.0, 7.0, 9.0])
  fit = ArmFit(arm='A0', control_mean=2.0, weights=None, se_if=0.5, info={})
  estimate, se = att(y_t, fit)
  assert estimate == pytest.approx(4.0)
  assert se == pytest.approx(np.sqrt(y_t.var(ddof=1) / 4 + 0.25))


def test_kish_ess_uniform_equals_n():
  assert kish_ess(np.full(50, 1 / 50)) == pytest.approx(50)


def test_kish_ess_concentrated_weights_is_one():
  w = np.zeros(10)
  w[3] = 1.0
  assert kish_ess(w) == pytest.approx(1)
  assert max_weight_share(w) == pytest.approx(1)


def test_max_weight_share_uniform():
  assert max_weight_share(np.full(20, 0.05)) == pytest.approx(0.05)


A3_TERMS = ['age', 'age2', 'educ', 'educ2', 're75', 're75_2']


def _frame(rng, n, shift=0.0, re75_scale=1.0, re75_shift=0.0):
  """Covariates in dollars (earnings) as the loader keeps them; shifts move the treated mean."""
  return pl.DataFrame(
    {
      'age': rng.normal(30 + shift, 6, n),
      'educ': rng.normal(11 + shift / 4, 2, n),
      're75': rng.normal(8000 + re75_shift, 2000 * re75_scale, n),
    }
  )


def test_a3_balances_exactly():
  rng = np.random.default_rng(SEED)
  frame_t, frame_c = _frame(rng, 200, shift=1.0), _frame(rng, 4000)
  y_c = rng.normal(size=4000)
  fit = a3_calibration(frame_t, frame_c, y_c, A3_TERMS)
  assert fit.arm == 'A3'
  assert np.isclose(fit.weights.sum(), 1)
  assert np.all(fit.weights > 0)
  np.testing.assert_allclose(
    fit.weights @ phi(frame_c, A3_TERMS), phi(frame_t, A3_TERMS).mean(0), atol=1e-6
  )
  assert np.isclose(fit.control_mean, fit.weights @ y_c)


def test_a3_feasible_needs_no_drops():
  rng = np.random.default_rng(SEED)
  frame_t, frame_c = _frame(rng, 200, shift=1.0), _frame(rng, 4000)
  fit = a3_calibration(frame_t, frame_c, rng.normal(size=4000), A3_TERMS)
  assert fit.info['dropped'] == []


def test_a3_fallback_drops_in_order():
  rng = np.random.default_rng(SEED)
  frame_c = _frame(rng, 4000)
  frame_t = _frame(rng, 200)
  # Treated re75 is split evenly between 8000 -/+ 12000: its mean sits inside the comparison
  # range, but its mean square lies above the chord of the comparison (re75, re75^2) points, so
  # the target is outside the convex hull through re75_2 only. Dropping re75_2 makes it feasible.
  spread = np.where(np.arange(200) % 2 == 0, -12_000.0, 12_000.0)
  frame_t = frame_t.with_columns(pl.Series('re75', 8000.0 + spread))
  fit = a3_calibration(frame_t, frame_c, rng.normal(size=4000), A3_TERMS)
  assert fit.info['dropped'] == ['re75_2']
  assert 're75_2' not in fit.info['terms']
  kept = fit.info['terms']
  np.testing.assert_allclose(
    fit.weights @ phi(frame_c, kept), phi(frame_t, kept).mean(0), atol=1e-6
  )


def test_a3_raises_when_all_drops_fail():
  rng = np.random.default_rng(SEED)
  frame_c = _frame(rng, 500)
  frame_t = _frame(rng, 50, re75_shift=50_000)  # mean re75 far outside the comparison range
  with pytest.raises(CalibrationError):
    a3_calibration(frame_t, frame_c, rng.normal(size=500), ['re75', 're75_2'])


def test_entropy_balance_returns_none_outside_hull():
  rng = np.random.default_rng(SEED)
  assert entropy_balance(rng.normal(size=(300, 2)), np.array([10.0, 0.0])) is None


def test_fallback_order_is_pre_stated():
  assert FALLBACK_ORDER == ('re75_2', 're74_2', 'educ2', 'age2')


def _dr_data(quad_membership, quad_outcome):
  """A4 uses one basis, phi = (1, x), for both models, so each model is made wrong by the
  data-generating process: a quadratic membership logit or a quadratic outcome mean."""
  rng = np.random.default_rng(SEED)
  x = rng.normal(size=80_000)
  eta = -2.0 + 0.8 * x + (0.6 * x**2 if quad_membership else 0.0)
  s = rng.uniform(size=x.size) < 1 / (1 + np.exp(-eta))
  xt, xc = x[s][:600], x[~s][:6000]

  def mean_y(v):
    return 1 + 0.5 * v + (0.8 * v**2 if quad_outcome else 0.0)

  def basis(v):
    return np.column_stack([np.ones(v.size), v])

  y_c = mean_y(xc) + rng.normal(size=xc.size)
  return basis(xt), basis(xc), y_c, float(mean_y(xt).mean())


def test_a4_doubly_robust_outcome_right_membership_wrong():
  phi_t, phi_c, y_c, truth = _dr_data(quad_membership=True, quad_outcome=False)
  fit = a4_augmented(phi_t, phi_c, y_c)
  assert fit.arm == 'A4'
  assert abs(fit.control_mean - truth) < 3 * fit.se_if


def test_a4_doubly_robust_membership_right_outcome_wrong():
  phi_t, phi_c, y_c, truth = _dr_data(quad_membership=False, quad_outcome=True)
  fit = a4_augmented(phi_t, phi_c, y_c)
  assert abs(fit.control_mean - truth) < 3 * fit.se_if
  # The outcome model alone is biased here, so the weighted correction does the work.
  a1 = a1_linear(phi_t, phi_c, y_c)
  assert abs(a1.control_mean - truth) > abs(fit.control_mean - truth)


def test_a4_matches_prediction_plus_weighted_residual():
  phi_t, phi_c, y_c, _ = _dr_data(quad_membership=False, quad_outcome=False)
  fit = a4_augmented(phi_t, phi_c, y_c)
  a1, a2 = a1_linear(phi_t, phi_c, y_c), a2_odds(phi_t, phi_c, y_c)
  beta = np.linalg.lstsq(phi_c, y_c, rcond=None)[0]
  residual = y_c - phi_c @ beta
  assert fit.control_mean == pytest.approx(a1.control_mean + a2.weights @ residual)
  assert fit.se_if == pytest.approx(np.sqrt(np.sum(a2.weights**2 * residual**2)))


REALISTIC_TERMS = [
  'age', 'age2', 'educ', 'educ2', 'black', 'hisp', 'married', 'nodegree',
  're74', 're75', 're74_2', 're75_2', 'u74', 'u75',
]  # fmt: skip


def _realistic_comparison(rng, n, earn_scale=14_000.0):
  """CPS-like comparison frame: lognormal earnings in dollars with about 10% zeros."""
  age = rng.integers(18, 56, n).astype(float)
  educ = rng.integers(3, 18, n).astype(float)
  zero74 = rng.uniform(size=n) < 0.1
  zero75 = rng.uniform(size=n) < 0.1
  return pl.DataFrame(
    {
      'age': age,
      'educ': educ,
      'black': (rng.uniform(size=n) < 0.1).astype(float),
      'hisp': (rng.uniform(size=n) < 0.07).astype(float),
      'married': (rng.uniform(size=n) < 0.7).astype(float),
      'nodegree': (educ < 12).astype(float),
      're74': np.where(zero74, 0.0, rng.lognormal(np.log(earn_scale), 0.6, n)),
      're75': np.where(zero75, 0.0, rng.lognormal(np.log(earn_scale), 0.6, n)),
      'u74': zero74.astype(float),
      'u75': zero75.astype(float),
    }
  )


@pytest.mark.parametrize('seed', [0, 17, 21, 22, 29, 15, 18, 27, 28])
def test_a3_feasible_realistic_spread_keeps_all_terms(seed):
  """A target strictly inside the hull (mean of half the comparison rows) must not drop terms."""
  rng = np.random.default_rng(seed)
  n = 16_000
  frame_c = _realistic_comparison(rng, n)
  frame_t = frame_c[rng.choice(n, n // 2, replace=False)]
  fit = a3_calibration(frame_t, frame_c, rng.normal(size=n), REALISTIC_TERMS)
  assert fit.info['dropped'] == []
  np.testing.assert_allclose(
    fit.weights @ phi(frame_c, REALISTIC_TERMS), phi(frame_t, REALISTIC_TERMS).mean(0), atol=1e-6
  )


@pytest.mark.parametrize('seed', [0, 17, 21, 22, 29, 35, 44, 56, 15, 18, 27, 28])
def test_entropy_balance_feasible_realistic_spread(seed):
  from nsw_causal.calibrate import entropy_balance as balance

  rng = np.random.default_rng(seed)
  n = 16_000
  phi_c = phi(_realistic_comparison(rng, n), REALISTIC_TERMS)[:, 1:]
  target = phi_c[rng.choice(n, n // 2, replace=False)].mean(0)
  w = balance(phi_c, target)
  assert w is not None
  np.testing.assert_allclose(w @ phi_c, target, atol=1e-6)
