"""Tests for arms A0-A2, on synthetic scenario-(a)-like data."""

import numpy as np
import pytest

from nsw_causal.arms import (
  ArmFit,
  a0_unweighted,
  a1_linear,
  a2_odds,
  att,
  kish_ess,
  max_weight_share,
)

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
