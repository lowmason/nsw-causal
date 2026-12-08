"""Tests for A5's two-part model with unequal log-scale variance (plan 5, Task 5; R17).

Synthetic arrays only. No outcome is loaded.
"""

import math
from statistics import NormalDist

import jax
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro import handlers
from numpyro.infer import Predictive
from numpyro.infer.util import log_density
from scipy.special import expit

import nsw_causal.a5_het as a5_het
from nsw_causal.a5 import (
  _diagnostics,
  a5_control_mean,
  a5_two_part_model,
  basis_scaling,
  two_part_priors,
)
from nsw_causal.a5_het import (
  HET_PARAMETERS,
  LOG_SIGMA_BETA_SCALE,
  LOG_SIGMA_INTERCEPT_SCALE,
  LOG_SIGMA_LOC,
  a5_two_part_het_model,
  fit_a5_het,
  het_mean,
)
from nsw_causal.design import A5_PRIORS

# D3's center, computed apart from the module: log of s * Phi^-1(0.75), s = 10 / 13.65.
D3_LOC = math.log(10.0 / 13.65 * NormalDist().inv_cdf(0.75))

# --- The retransformation ------------------------------------------------------------------------


def _retransformation_inputs(d: int = 50, n_t: int = 30, p: int = 4):
  """Per-draw coefficients on a basis with an intercept column, and a per-draw sigma s."""
  rng = np.random.default_rng(20261208)
  phi_t = np.column_stack([np.ones(n_t), rng.normal(size=(n_t, p - 1))])
  logit = rng.normal(0.0, 0.5, (d, p))
  amount = rng.normal(0.0, 0.3, (d, p))
  amount[:, 0] += 2.0
  s = rng.uniform(0.3, 1.2, d)
  return d, p, logit, amount, s, phi_t


def test_het_mean_reduces_to_constant_variance():
  d, p, logit, amount, s, phi_t = _retransformation_inputs()
  # log_sigma_coef = (log s, 0, ..., 0): the frozen two-part retransformation
  out = het_mean(
    logit, amount, np.column_stack([np.full(d, np.log(s)), np.zeros((d, p - 1))]), phi_t
  )
  expected = expit(logit @ phi_t.T) * np.exp(amount @ phi_t.T + s[:, None] ** 2 / 2)
  assert out == pytest.approx(expected, rel=1e-12)


def test_het_mean_uses_each_man_s_own_sigma():
  d, p, logit, amount, _, phi_t = _retransformation_inputs()
  rng = np.random.default_rng(1)
  log_sigma = np.column_stack([np.full(d, -0.4), rng.normal(0.0, 0.3, (d, p - 1))])
  out = het_mean(logit, amount, log_sigma, phi_t)
  assert out.shape == (d, phi_t.shape[0])
  for draw in (0, d - 1):
    for man, x in enumerate(phi_t):
      sigma = math.exp(x @ log_sigma[draw])
      want = expit(x @ logit[draw]) * math.exp(x @ amount[draw] + sigma**2 / 2)
      assert out[draw, man] == pytest.approx(want, rel=1e-12)
  # The slopes move the mean: the same draws with the slopes at zero give other values.
  flat = log_sigma.copy()
  flat[:, 1:] = 0.0
  assert np.abs(het_mean(logit, amount, flat, phi_t) / out - 1.0).max() > 0.05


# --- The model -----------------------------------------------------------------------------------


def test_d3_priors_center_on_the_frozen_sigma_prior():
  # D3: s0 ~ Normal(log m, 0.5), m the median of the frozen HalfNormal(0.7326) prior on sigma.
  s = two_part_priors(A5_PRIORS).amount_sigma_scale
  assert s == pytest.approx(10.0 / 13.65, rel=1e-15)
  m = math.exp(LOG_SIGMA_LOC)
  # The HalfNormal(s) CDF at its median: erf(m / (s * sqrt 2)) = 1 / 2.
  assert math.erf(m / (s * math.sqrt(2.0))) == pytest.approx(0.5, abs=1e-12)
  assert round(m, 3) == 0.494
  assert LOG_SIGMA_LOC == pytest.approx(D3_LOC, abs=1e-12)
  assert (LOG_SIGMA_INTERCEPT_SCALE, LOG_SIGMA_BETA_SCALE) == (0.5, 0.05)


def _basis(n: int = 60, seed: int = 7) -> np.ndarray:
  """Intercept plus three columns on different scales."""
  rng = np.random.default_rng(seed)
  body = rng.normal(size=(n, 3)) * np.array([1.0, 5.0, 0.2]) + np.array([0.0, 30.0, 1.0])
  return np.column_stack([np.ones(n), body])


def _hurdle_outcomes(n: int, seed: int = 8) -> np.ndarray:
  """About 40% exact zeros, positive amounts otherwise, in $1,000s."""
  rng = np.random.default_rng(seed)
  return np.where(rng.random(n) < 0.6, rng.lognormal(2.0, 0.8, n), 0.0)


def _trace(model, *args, params: dict | None = None, **kwargs):
  fn = handlers.seed(model, jax.random.key(0))
  if params is not None:
    fn = handlers.substitute(fn, data=params)
  return handlers.trace(fn).get_trace(*args, **kwargs)


SHARED = {
  'logit_intercept': 0.3,
  'logit_beta': np.array([0.4, -0.2, 0.1]),
  'amount_intercept': 2.0,
  'amount_beta': np.array([0.1, 0.05, -0.1]),
}


def test_het_model_priors_are_d3_beside_the_frozen_two_part_priors():
  x = _basis()
  k = x.shape[1] - 1
  het = _trace(a5_two_part_het_model, x, None, A5_PRIORS)
  frozen = _trace(a5_two_part_model, x, None, A5_PRIORS)
  assert 'amount_sigma' not in het
  points = (np.zeros(k), np.full(k, 0.5), np.array([-1.0, 0.3, 2.0]))
  for value in (-1.0, math.log(0.58), 0.4):
    got = float(het['log_sigma_intercept']['fn'].log_prob(value))
    assert got == pytest.approx(float(dist.Normal(D3_LOC, 0.5).log_prob(value)), rel=1e-6)
  for value in points:
    got = float(het['log_sigma_beta']['fn'].log_prob(value))
    assert got == pytest.approx(float(dist.Normal(0.0, 0.05).log_prob(value).sum()), rel=1e-6)
  # The logit and amount parts keep the frozen two-part priors.
  for site in ('logit_intercept', 'amount_intercept'):
    for value in (-1.0, 0.0, 2.5):
      want = float(frozen[site]['fn'].log_prob(value))
      assert float(het[site]['fn'].log_prob(value)) == pytest.approx(want, rel=1e-6)
  for site in ('logit_beta', 'amount_beta'):
    for value in points:
      want = float(frozen[site]['fn'].log_prob(value))
      assert float(het[site]['fn'].log_prob(value)) == pytest.approx(want, rel=1e-6)


def test_het_model_runs_prior_only():
  x = _basis(120)
  n, p = x.shape
  draws = Predictive(a5_two_part_het_model, num_samples=200)(jax.random.key(2), x, None, A5_PRIORS)
  for site in ('logit_coef', 'amount_coef', 'log_sigma_coef'):
    assert draws[site].shape == (200, p)
  assert draws['log_sigma_intercept'].shape == (200,)
  assert draws['log_sigma_beta'].shape == (200, p - 1)
  positive = np.asarray(draws['positive'], dtype=np.float64)
  amount = np.asarray(draws['amount'], dtype=np.float64)
  y = np.asarray(draws['y'], dtype=np.float64)
  assert y.shape == (200, n)
  assert set(np.unique(positive)) <= {0.0, 1.0}
  assert 0.0 < np.mean(positive == 0.0) < 1.0
  finite = np.isfinite(amount)
  assert finite.mean() > 0.99 and np.all(amount[finite] > 0.0)
  np.testing.assert_array_equal(y[finite], (positive * amount)[finite])

  # The raw-scale `log_sigma_coef` gives log sigma at any covariates: phi @ coef.
  center, scale = (np.asarray(v, dtype=np.float64) for v in basis_scaling(x))
  z = (x[:, 1:] - center) / scale
  standardized = (
    np.asarray(draws['log_sigma_intercept'], dtype=np.float64)[:, None]
    + np.asarray(draws['log_sigma_beta'], dtype=np.float64) @ z.T
  )
  raw = np.asarray(draws['log_sigma_coef'], dtype=np.float64) @ x.T
  np.testing.assert_allclose(raw, standardized, rtol=1e-3, atol=1e-3)


def test_het_model_gives_each_man_his_own_sigma():
  x = _basis()
  beta = np.array([0.3, -0.2, 0.1])
  params = SHARED | {'log_sigma_intercept': 0.2, 'log_sigma_beta': beta}
  center, scale = (np.asarray(v, dtype=np.float64) for v in basis_scaling(x))
  z = (x[:, 1:] - center) / scale
  want_sigma = np.exp(0.2 + z @ beta)
  want_mu = SHARED['amount_intercept'] + z @ SHARED['amount_beta']
  assert want_sigma.max() / want_sigma.min() > 2.0

  # Drawing outcomes and fitting them use the same per-man scale.
  drawn = _trace(a5_two_part_het_model, x, None, A5_PRIORS, params=params)['amount']['fn']
  np.testing.assert_allclose(drawn.scale, want_sigma, rtol=1e-5)
  np.testing.assert_allclose(drawn.loc, want_mu, rtol=1e-5)
  y = _hurdle_outcomes(x.shape[0])
  fitted = _trace(a5_two_part_het_model, x, y, A5_PRIORS, params=params)['amount']['fn']
  np.testing.assert_allclose(fitted.base_dist.scale, want_sigma, rtol=1e-5)
  np.testing.assert_allclose(fitted.base_dist.loc, want_mu, rtol=1e-5)
  np.testing.assert_array_equal(np.asarray(fitted._mask), y > 0.0)

  # A prediction on another basis with the fit-time scaling uses the fit-time z.
  x_other = x[:7].copy()
  x_other[:, 1:] += 1.0
  want_other = np.exp(0.2 + ((x_other[:, 1:] - center) / scale) @ beta)
  model, scaling = a5_two_part_het_model, basis_scaling(x)
  scaled = _trace(model, x_other, None, A5_PRIORS, params=params, scaling=scaling)
  np.testing.assert_allclose(scaled['amount']['fn'].scale, want_other, rtol=1e-5)
  own = _trace(model, x_other, None, A5_PRIORS, params=params)
  assert not np.allclose(own['amount']['fn'].scale, want_other, rtol=1e-3)


def test_het_likelihood_is_the_frozen_two_part_at_zero_slopes():
  x = _basis()
  k = x.shape[1] - 1
  y = _hurdle_outcomes(x.shape[0])
  assert 0.2 < np.mean(y == 0.0) < 0.6
  s = 0.7
  het_params = SHARED | {'log_sigma_intercept': math.log(s), 'log_sigma_beta': np.zeros(k)}
  het, _ = log_density(a5_two_part_het_model, (x, y, A5_PRIORS), {}, het_params)
  frozen, _ = log_density(a5_two_part_model, (x, y, A5_PRIORS), {}, SHARED | {'amount_sigma': s})
  het_prior = (
    dist.Normal(D3_LOC, 0.5).log_prob(math.log(s))
    + dist.Normal(0.0, 0.05).log_prob(np.zeros(k)).sum()
  )
  frozen_prior = dist.HalfNormal(two_part_priors(A5_PRIORS).amount_sigma_scale).log_prob(s)
  assert float(het - het_prior) == pytest.approx(float(frozen - frozen_prior), rel=1e-5)
  # A slope enters the likelihood.
  slopes = SHARED | {'log_sigma_intercept': math.log(s), 'log_sigma_beta': np.array([0.5, 0, 0])}
  with_slope, _ = log_density(a5_two_part_het_model, (x, y, A5_PRIORS), {}, slopes)
  slope_prior = (
    het_prior + dist.Normal(0.0, 0.05).log_prob(0.5) - dist.Normal(0.0, 0.05).log_prob(0)
  )
  assert float(with_slope - slope_prior) != pytest.approx(float(het - het_prior), rel=1e-4)


# --- The fit -------------------------------------------------------------------------------------


def _het_data(n_c: int, n_t: int, seed: int = 41):
  """Two-part data on a basis [1, x], x ~ N(0, 1), with log sigma = -0.5 + 0.6 x.

  P(Y > 0) = expit(0.3 + 0.5 x); log Y | Y > 0 ~ Normal(1.5 + 0.4 x, sigma(x)), in $1,000s.
  The treated men's x is centered at 0.5.
  """
  rng = np.random.default_rng(seed)
  x_c = rng.normal(size=n_c)
  x_t = rng.normal(0.5, 1.0, n_t)
  works = rng.random(n_c) < expit(0.3 + 0.5 * x_c)
  sigma = np.exp(-0.5 + 0.6 * x_c)
  y_c = np.where(works, np.exp(rng.normal(1.5 + 0.4 * x_c, sigma)), 0.0)
  phi_c = np.column_stack([np.ones(n_c), x_c])
  phi_t = np.column_stack([np.ones(n_t), x_t])
  return phi_c, phi_t, y_c


@pytest.fixture(scope='module')
def quick_fit():
  """A short fit, with the names that `fit_a5_het` passes to `_diagnostics` recorded."""
  phi_c, phi_t, y_c = _het_data(300, 40)
  seen = []

  def recording(idata, names):
    seen.append(tuple(names))
    return _diagnostics(idata, names)

  with pytest.MonkeyPatch.context() as patch:
    patch.setattr(a5_het, '_diagnostics', recording)
    fit = fit_a5_het(
      phi_t, phi_c, y_c, A5_PRIORS, seed=11, num_warmup=150, num_samples=100, num_chains=2
    )
  return fit, phi_t, seen


def _flat(posterior, site: str) -> np.ndarray:
  values = np.asarray(posterior[site].values, dtype=np.float64)
  return values.reshape(-1, *values.shape[2:])


def test_fit_a5_het_fast_smoke(quick_fit):
  fit, phi_t, seen = quick_fit
  p = phi_t.shape[1]
  assert fit.model == 'two_part_het' and fit.seed == 11
  assert fit.mu_t_draws.shape == (200, 40)
  assert np.all(np.isfinite(fit.mu_t_draws)) and np.all(fit.mu_t_draws > 0.0)
  np.testing.assert_allclose(fit.control_mean_draws, fit.mu_t_draws.mean(axis=1), rtol=1e-12)
  posterior = fit.idata['posterior']
  assert 'amount_sigma' not in posterior
  logit, amount, log_sigma = (
    _flat(posterior, f'{part}_coef') for part in ('logit', 'amount', 'log_sigma')
  )
  assert log_sigma.shape == (200, p)
  np.testing.assert_array_equal(fit.logit_coef_draws, logit)
  np.testing.assert_array_equal(fit.coef_draws, amount)
  np.testing.assert_allclose(fit.mu_t_draws, het_mean(logit, amount, log_sigma, phi_t), rtol=1e-12)
  # sigma_draws: sigma at the comparison men's mean of phi, where z = 0.
  np.testing.assert_allclose(
    fit.sigma_draws, np.exp(_flat(posterior, 'log_sigma_intercept')), rtol=1e-12
  )

  # The treated men's means, rebuilt from the standardized draws on the fit-time scaling.
  phi_c, _, _ = _het_data(300, 40)
  center, scale = (np.asarray(v, dtype=np.float64) for v in basis_scaling(phi_c))
  z_t = (phi_t[:, 1:] - center) / scale

  def part(name):
    return _flat(posterior, f'{name}_intercept')[:, None] + _flat(posterior, f'{name}_beta') @ z_t.T

  expected = expit(part('logit')) * np.exp(part('amount') + np.exp(2 * part('log_sigma')) / 2)
  np.testing.assert_allclose(fit.mu_t_draws, expected, rtol=2e-3)
  draws = a5_control_mean(fit, n_t=40, seed=3)
  assert draws.shape == (200,) and np.all(np.isfinite(draws))


def test_fit_a5_het_diagnostics_cover_every_parameter(quick_fit):
  fit, _, seen = quick_fit
  names = (
    'logit_intercept',
    'logit_beta',
    'amount_intercept',
    'amount_beta',
    'log_sigma_intercept',
    'log_sigma_beta',
  )
  assert seen == [names]
  assert HET_PARAMETERS == names
  assert fit.diagnostics == _diagnostics(fit.idata, names)
  assert set(fit.diagnostics) == {'max_rhat', 'min_bulk_ess', 'n_divergences'}


def test_fit_a5_het_follows_its_seed(quick_fit):
  fit, _, _ = quick_fit
  phi_c, phi_t, y_c = _het_data(300, 40)
  options = {'num_warmup': 150, 'num_samples': 100, 'num_chains': 2}
  again = fit_a5_het(phi_t, phi_c, y_c, A5_PRIORS, seed=11, **options)
  np.testing.assert_array_equal(again.mu_t_draws, fit.mu_t_draws)
  other = fit_a5_het(phi_t, phi_c, y_c, A5_PRIORS, seed=12, **options)
  assert not np.array_equal(other.mu_t_draws, fit.mu_t_draws)


def test_fit_a5_het_refuses_negative_earnings():
  phi_c, phi_t, y_c = _het_data(50, 5)
  y_c[0] = -1.0
  with pytest.raises(ValueError, match='negative'):
    fit_a5_het(phi_t, phi_c, y_c, A5_PRIORS, seed=1)


@pytest.mark.slow
def test_fit_a5_het_recovers_unequal_variance():
  # synthetic two-part data, log sigma = -0.5 + 0.6 x; 2 chains, 500/500, seed 1
  phi_c, phi_t, y_c = _het_data(2000, 50)
  fit = fit_a5_het(
    phi_t, phi_c, y_c, A5_PRIORS, seed=1, num_warmup=500, num_samples=500, num_chains=2
  )
  posterior_mean_slope = float(_flat(fit.idata['posterior'], 'log_sigma_coef')[:, 1].mean())
  assert 0.3 < posterior_mean_slope < 0.9 and fit.diagnostics['n_divergences'] == 0
