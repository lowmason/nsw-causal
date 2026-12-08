"""Tests for the doubly robust A6 (spec R15), on synthetic data only."""

import numpy as np
import pytest

from nsw_causal import arms
from nsw_causal.dr import a6_dr
from tests.test_region_stat import synthetic

# The fixture's true change model: E[y - re75 | x] = 2 - E[re75] + x @ (1, -1), E[re75] = 2.5.
CHANGE_COEF = np.array([-0.5, 1.0, -1.0])


@pytest.fixture
def change():
  """`(bt, bk, dyk)`: treated and comparison basis, and the comparison men's y - re75."""
  basis, re75, y, groups = synthetic()
  t, k = groups['treated'], groups['comparison']
  return basis[t], basis[k], y[k] - re75[k]


def test_a6_dr_with_zero_beta_is_frozen_a6(change):
  bt, bk, dyk = change
  fit = a6_dr(bt, bk, dyk, beta=np.zeros(bt.shape[1]))
  assert fit.control_mean == pytest.approx(arms.a6_cdid(bt, bk, dyk).control_mean, abs=1e-12)


def test_a6_dr_is_doubly_robust(monkeypatch):
  # linear true change model, weights from a deliberately wrong basis (intercept only for the
  # logit): DR recovers the treated-covariate mean of the true model, plain odds weighting does not
  rng = np.random.default_rng(0)
  n_t, n_k = 40, 20_000  # Step 3: the fixture's 300 comparison men miss the 0.05 margin
  xt = rng.normal(size=(n_t, 2))
  xk = rng.normal(loc=(0.5, -0.5), size=(n_k, 2))  # comparison men differ from treated men in x
  bt = np.column_stack([np.ones(n_t), xt])
  bk = np.column_stack([np.ones(n_k), xk])
  re75k = rng.uniform(0, 5, size=n_k)
  dyk = 2 + xk @ np.array([1.0, -1.0]) + rng.normal(size=n_k) - re75k
  truth = bt.mean(0) @ CHANGE_COEF
  real_a2_odds = arms.a2_odds

  def intercept_only(phi_t, phi_c, y_c):
    return real_a2_odds(phi_t[:, :1], phi_c[:, :1], y_c)

  monkeypatch.setattr(arms, 'a2_odds', intercept_only)
  dr_wrong_weights = a6_dr(bt, bk, dyk).control_mean
  a6_wrong_weights = arms.a6_cdid(bt, bk, dyk).control_mean
  assert abs(dr_wrong_weights - truth) < 0.05 and abs(a6_wrong_weights - truth) > 0.3


def test_a6_dr_parts(change):
  bt, bk, dyk = change
  fit = a6_dr(bt, bk, dyk)
  beta = np.linalg.lstsq(bk, dyk, rcond=None)[0]
  w = arms.a2_odds(bt, bk, dyk).weights
  residual = dyk - bk @ beta
  assert fit.arm == 'A6DR'
  assert fit.info['beta'] == pytest.approx(beta, abs=1e-12)
  assert fit.info['prediction'] == pytest.approx(bt.mean(0) @ beta, abs=1e-12)
  assert fit.info['correction'] == pytest.approx(w @ residual, abs=1e-12)
  assert fit.control_mean == pytest.approx(
    fit.info['prediction'] + fit.info['correction'], abs=1e-12
  )
  assert fit.weights == pytest.approx(w, abs=1e-15)
  assert fit.se_if == pytest.approx(np.sqrt(np.sum(w**2 * residual**2)), abs=1e-12)


def test_a6_dr_uses_a_given_beta(change):
  bt, bk, dyk = change
  beta = np.array([0.3, -0.2, 0.7])
  fit = a6_dr(bt, bk, dyk, beta=beta)
  w = arms.a2_odds(bt, bk, dyk).weights
  expected = bt.mean(0) @ beta + w @ (dyk - bk @ beta)
  assert fit.control_mean == pytest.approx(expected, abs=1e-12)
  assert np.array_equal(fit.info['beta'], beta)
  assert fit.se_if == pytest.approx(np.sqrt(np.sum(w**2 * (dyk - bk @ beta) ** 2)), abs=1e-12)


def test_a6_dr_with_right_weights_and_a_wrong_beta_is_consistent():
  # the other half of double robustness: a logit that is right, and an outcome change model
  # that is wrong (beta far from the truth), still recover the treated-covariate mean
  rng = np.random.default_rng(1)
  n = 40_000
  x = rng.normal(size=(n, 2))
  basis = np.column_stack([np.ones(n), x])
  treated = rng.random(n) < 1 / (1 + np.exp(-(-1.5 + x @ np.array([0.6, -0.4]))))
  dy = -0.5 + x @ np.array([1.0, -1.0]) + rng.normal(size=n)
  bt, bk, dyk = basis[treated], basis[~treated], dy[~treated]
  truth = bt.mean(0) @ CHANGE_COEF
  wrong_beta = np.array([3.0, -2.0, 2.0])
  assert abs(a6_dr(bt, bk, dyk, beta=wrong_beta).control_mean - truth) < 0.05
  assert abs(bt.mean(0) @ wrong_beta - truth) > 1.0  # the outcome model alone is far off
