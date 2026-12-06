"""Tests for the A5 model and its prior predictive check, on synthetic arrays only."""

from pathlib import Path

import jax
import numpy as np
import polars as pl
from numpyro.infer import Predictive

import nsw_causal.a5 as a5
from nsw_causal.a5 import A5Priors, a5_linear_model, basis_scaling, prior_predictive
from nsw_causal.basis import phi
from nsw_causal.design import CONFIG

PRIORS = A5Priors(beta_scale=2.5, intercept_loc=10.0, intercept_scale=5.0, sigma_scale=10.0)


def synthetic_phi(n: int = 120, seed: int = 20261206) -> np.ndarray:
  """A basis from a random frame. `hisp` is constant, to exercise the zero-spread guard."""
  rng = np.random.default_rng(seed)
  re74 = rng.binomial(1, 0.6, n) * rng.gamma(2.0, 5000.0, n)
  re75 = rng.binomial(1, 0.6, n) * rng.gamma(2.0, 5000.0, n)
  frame = pl.DataFrame(
    {
      'age': rng.integers(17, 56, n).astype(float),
      'educ': rng.integers(0, 19, n).astype(float),
      'black': rng.integers(0, 2, n),
      'hisp': np.zeros(n, dtype=np.int64),
      'married': rng.integers(0, 2, n),
      'nodegree': rng.integers(0, 2, n),
      're74': re74,
      're75': re75,
      'u74': (re74 == 0).astype(np.int64),
      'u75': (re75 == 0).astype(np.int64),
    }
  )
  return phi(frame, CONFIG.phi_terms)


def test_a5_model_runs_prior_only():
  assert not jax.config.jax_enable_x64
  x = synthetic_phi()
  n, p = x.shape
  draws = Predictive(a5_linear_model, num_samples=50)(jax.random.key(1), x, None, PRIORS)
  assert draws['y'].shape == (50, n)
  assert draws['intercept'].shape == (50,)
  assert draws['beta'].shape == (50, p - 1)
  assert draws['sigma'].shape == (50,)
  assert draws['coef'].shape == (50, p)
  assert np.all(np.isfinite(np.asarray(draws['y'])))

  # The raw-scale `coef` gives the model's mean at any covariates: phi @ coef.
  center, scale = (np.asarray(v, dtype=np.float64) for v in basis_scaling(x))
  z = (x[:, 1:] - center) / scale
  beta = np.asarray(draws['beta'], dtype=np.float64)
  mu_standardized = np.asarray(draws['intercept'], dtype=np.float64)[:, None] + beta @ z.T
  mu_raw = np.asarray(draws['coef'], dtype=np.float64) @ x.T
  np.testing.assert_allclose(mu_raw, mu_standardized, rtol=1e-3, atol=1e-2)

  summary = prior_predictive(x, PRIORS, n_draws=40, seed=3)
  for triple in (summary.share_negative, summary.q50, summary.q99, summary.share_above_60k):
    assert len(triple) == 3
    assert triple[0] <= triple[1] <= triple[2]
  assert 0.0 <= summary.share_negative[0] and summary.share_negative[2] <= 1.0
  assert 0.0 <= summary.share_above_60k[0] and summary.share_above_60k[2] <= 1.0


def test_prior_predictive_reproducible():
  x = synthetic_phi()
  first = prior_predictive(x, PRIORS, n_draws=200, seed=7)
  again = prior_predictive(x, PRIORS, n_draws=200, seed=7)
  other = prior_predictive(x, PRIORS, n_draws=200, seed=8)
  assert first == again
  assert first != other
  assert (first.n_draws, first.seed) == (200, 7)


def test_prior_predictive_statistics_in_thousands():
  # Every simulated man earns about $100,000: all above $60,000, none negative.
  x = synthetic_phi()
  tight = A5Priors(beta_scale=1e-4, intercept_loc=100.0, intercept_scale=1e-4, sigma_scale=1e-3)
  summary = prior_predictive(x, tight, n_draws=20, seed=11)
  assert summary.share_above_60k == (1.0, 1.0, 1.0)
  assert summary.share_negative == (0.0, 0.0, 0.0)
  assert all(abs(v - 100.0) < 0.1 for v in summary.q50 + summary.q99)


def test_prior_predictive_triples_span_draws():
  # Each sample sits at its own intercept ~ N(10, 5^2), so statistics taken within each sample
  # and then summarized over draws give q50 near 10 -/+ 1.645 * 5. Statistics taken per man
  # across draws would give about (10, 10, 10), and a share below zero near 0.023 per slot.
  x = synthetic_phi()
  spread_only_in_intercept = A5Priors(
    beta_scale=1e-4, intercept_loc=10.0, intercept_scale=5.0, sigma_scale=1e-3
  )
  summary = prior_predictive(x, spread_only_in_intercept, n_draws=2000, seed=20261207)
  for got, want in zip(summary.q50, (1.78, 10.0, 18.22), strict=True):
    assert abs(got - want) < 1.0
  for got, want in zip(summary.q99, summary.q50, strict=True):
    assert abs(got - want) < 0.05
  assert summary.share_negative == (0.0, 0.0, 0.0)


def test_a5_model_fit_time_scaling_on_subset():
  x = synthetic_phi()
  subset = x[:30]
  fit_scaling = basis_scaling(x)
  key = jax.random.key(5)

  # A default call equals a call that passes the scaling of its own basis, up to float32 rounding.
  default = Predictive(a5_linear_model, num_samples=20)(key, x, None, PRIORS)
  explicit = Predictive(a5_linear_model, num_samples=20)(key, x, None, PRIORS, scaling=fit_scaling)
  for site in ('intercept', 'beta', 'sigma', 'coef', 'y'):
    np.testing.assert_allclose(
      np.asarray(default[site]), np.asarray(explicit[site]), rtol=1e-5, atol=1e-5
    )

  # Predict on a subset with the fit draws and a near-zero sigma, so y is about the mean.
  samples = {
    'intercept': default['intercept'],
    'beta': default['beta'],
    'sigma': np.full(20, 1e-6, dtype=np.float32),
  }
  on_subset = Predictive(a5_linear_model, posterior_samples=samples, return_sites=['y', 'coef'])
  passed = on_subset(key, subset, None, PRIORS, scaling=fit_scaling)
  expected = np.asarray(default['coef'], dtype=np.float64) @ subset.T
  np.testing.assert_allclose(np.asarray(passed['y']), expected, rtol=1e-3, atol=1e-2)
  np.testing.assert_allclose(np.asarray(passed['coef']), np.asarray(default['coef']), rtol=1e-5)

  # Without the fit-time scaling, the subset is rescaled by its own spread: the trap.
  rescaled = on_subset(key, subset, None, PRIORS)
  assert not np.allclose(np.asarray(rescaled['y']), expected, rtol=1e-3, atol=1e-2)


def test_a5_uses_jax_random_key():
  source = Path(a5.__file__).read_text()
  assert 'PRNGKey' not in source
  assert 'jax.random.key(' in source
