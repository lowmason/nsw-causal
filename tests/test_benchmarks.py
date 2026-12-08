"""Tests for the adjusted benchmark (spec R14) and the pseudo-treated mean (spec R13)."""

import numpy as np
import pytest
from scipy.special import expit

from nsw_causal import arms
from nsw_causal.benchmarks import adjusted_benchmark, pseudo_treated_mean
from tests.test_region_stat import synthetic


@pytest.fixture
def data():
  """`(bt, bc, bk, yt, yc, yk)`: basis and outcomes of the treated, control and comparison men."""
  basis, _, y, groups = synthetic()
  t, c, k = groups['treated'], groups['control'], groups['comparison']
  return basis[t], basis[c], basis[k], y[t], y[c], y[k]


def test_adjusted_benchmark_intercept_only_is_the_difference_in_means(data):
  _, _, _, yt, yc, _ = data
  ones_t, ones_c = np.ones((40, 1)), np.ones((50, 1))
  assert adjusted_benchmark(ones_t, ones_c, yt, yc) == pytest.approx(yt.mean() - yc.mean())


def test_pseudo_treated_mean_balances_the_controls(data):
  _, bc, bk, _, _, yk = data
  fit = arms.a2_odds(bc, bk, yk)
  p_c, p_k = expit(bc @ fit.info['beta']), expit(bk @ fit.info['beta'])
  # the logit score equations give the sum identity exactly, intercept column included;
  # the odds-weighted balance of the covariate means is only approximate under maximum likelihood
  assert (1 - p_c) @ bc == pytest.approx(p_k @ bk, abs=1e-8)
  assert fit.weights @ bk[:, 1:] == pytest.approx(bc[:, 1:].mean(0), abs=1e-2)


def test_adjusted_benchmark_averages_the_control_regression_over_the_treated(data):
  bt, bc, _, yt, yc, _ = data
  beta = np.linalg.lstsq(bc, yc, rcond=None)[0]
  expected = yt.mean() - bt.mean(0) @ beta
  assert adjusted_benchmark(bt, bc, yt, yc) == pytest.approx(expected, abs=1e-12)
  assert abs(expected - (yt.mean() - yc.mean())) > 1e-3  # the adjustment moves it here


def test_adjusted_benchmark_raises_on_a_singular_control_regression(data):
  # every control has the same covariates, so least squares on them has no unique solution
  bt, bc, _, yt, yc, _ = data
  same = np.repeat(bc[:1], bc.shape[0], axis=0)
  with pytest.raises(np.linalg.LinAlgError):
    adjusted_benchmark(bt, same, yt, yc)


def test_adjusted_benchmark_raises_on_collinear_control_columns(data):
  bt, bc, _, yt, yc, _ = data
  collinear_c = np.column_stack([bc, 2 * bc[:, 1]])
  collinear_t = np.column_stack([bt, 2 * bt[:, 1]])
  with pytest.raises(np.linalg.LinAlgError):
    adjusted_benchmark(collinear_t, collinear_c, yt, yc)


def test_adjusted_benchmark_raises_on_a_column_absent_among_the_controls(data):
  # a dummy that no drawn control has: its column is all zero among the controls
  bt, bc, _, yt, yc, _ = data
  dummy_t = np.column_stack([bt, (bt[:, 1] > 0).astype(np.float64)])
  dummy_c = np.column_stack([bc, np.zeros(bc.shape[0])])
  with pytest.raises(np.linalg.LinAlgError):
    adjusted_benchmark(dummy_t, dummy_c, yt, yc)


def test_pseudo_treated_mean_is_the_a2_mean_with_the_controls_as_treated(data):
  _, bc, bk, _, _, yk = data
  w = arms.a2_odds(bc, bk, yk).weights
  assert pseudo_treated_mean(bc, bk, yk) == pytest.approx(float(w @ yk), abs=1e-12)
  assert pseudo_treated_mean(bc, bk, yk) != pytest.approx(yk.mean(), abs=1e-6)
