"""Tests for the A5 model and its prior predictive check, on synthetic arrays only."""

import math
from pathlib import Path

import jax
import numpy as np
import polars as pl
import pytest
from numpyro.infer import Predictive
from scipy.special import expit

import nsw_causal.a5 as a5
from nsw_causal.a5 import (
  A5_SWITCH_RULE,
  A5Fit,
  A5Priors,
  TwoPartPriors,
  a5_att,
  a5_control_mean,
  a5_linear_model,
  a5_two_part_model,
  basis_scaling,
  fit_a5,
  predictive_check,
  prior_predictive,
  switch_to_two_part,
  two_part_priors,
)
from nsw_causal.basis import phi
from nsw_causal.design import A5_PRIORS, CONFIG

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


def test_a5_priors_match_memo_p1b():
  # DESIGN_MEMO.md section 4 (Lowell, L2): m_a = 13.65, s_a = 9, s_beta = 2.5, s_sigma = 10.
  assert A5_PRIORS.intercept_loc == 13.65
  assert A5_PRIORS.intercept_scale == 9.0
  assert A5_PRIORS.beta_scale == 2.5
  assert A5_PRIORS.sigma_scale == 10.0


def _linear_data(n_c: int, n_t: int, seed: int = 7):
  """Comparison rows with a linear mean, plus treated rows with a different spread."""
  rng = np.random.default_rng(seed)
  phi_c = synthetic_phi(n_c, seed=seed)
  phi_t = synthetic_phi(n_t, seed=seed + 1)
  phi_t[:, 1] = phi_t[:, 1] * 3.0 + 40.0  # age: wider and shifted, so its spread differs
  truth = np.zeros(phi_c.shape[1])
  truth[0] = 6.0
  truth[1] = 0.05  # per year of age
  truth[3] = 0.3  # per year of educ
  y_c = phi_c @ truth + rng.normal(0.0, 3.0, n_c)
  return phi_c, phi_t, y_c, float((phi_t @ truth).mean())


def _quick_fit(phi_c, phi_t, y_c, **kwargs) -> A5Fit:
  options = {'num_warmup': 150, 'num_samples': 100, 'num_chains': 2} | kwargs
  return fit_a5(phi_t, phi_c, y_c, A5_PRIORS, seed=11, **options)


def test_fit_a5_recovers_linear_truth_fast_smoke():
  phi_c, phi_t, y_c, _ = _linear_data(200, 40)
  fit = _quick_fit(phi_c, phi_t, y_c)
  assert fit.control_mean_draws.shape == (200,)
  assert set(fit.diagnostics) == {'max_rhat', 'min_bulk_ess', 'n_divergences'}
  assert np.isfinite(fit.diagnostics['max_rhat'])
  assert fit.diagnostics['n_divergences'] >= 0
  assert 'posterior' in fit.idata.children


@pytest.mark.slow
def test_fit_a5_recovers_linear_truth():
  phi_c, phi_t, y_c, true_mean = _linear_data(2000, 100)
  fit = fit_a5(phi_t, phi_c, y_c, A5_PRIORS, seed=5, num_chains=2)
  low, high = np.percentile(fit.control_mean_draws, [2.5, 97.5])
  assert low < true_mean < high
  assert fit.diagnostics['max_rhat'] < 1.01
  assert fit.diagnostics['min_bulk_ess'] > 400
  assert fit.diagnostics['n_divergences'] == 0


def test_a5_control_mean_shape():
  phi_c, phi_t, y_c, _ = _linear_data(200, 40)
  fit = _quick_fit(phi_c, phi_t, y_c)
  draws = a5_control_mean(fit, n_t=40, seed=3)
  assert draws.shape == fit.control_mean_draws.shape
  assert np.all(np.isfinite(draws))
  np.testing.assert_array_equal(draws, a5_control_mean(fit, n_t=40, seed=3))
  assert not np.array_equal(draws, a5_control_mean(fit, n_t=40, seed=4))
  with pytest.raises(ValueError, match='n_t'):
    a5_control_mean(fit, n_t=41, seed=3)


def test_a5_control_mean_uses_fit_time_scaling():
  """Treated men's basis has a different spread: the mean must still be phi_t.mean(0) @ coef."""
  phi_c, phi_t, y_c, _ = _linear_data(200, 40)
  fit = _quick_fit(phi_c, phi_t, y_c)
  posterior = fit.idata['posterior']
  coef = np.asarray(posterior['coef'].values, dtype=np.float64).reshape(-1, phi_c.shape[1])
  expected = coef @ phi_t.mean(axis=0)
  np.testing.assert_allclose(fit.control_mean_draws, expected, rtol=1e-3, atol=1e-3)
  # The scaling-free path (the basis's own spread) gives different, wrong draws.
  wrong = Predictive(a5_linear_model, posterior_samples=_flat_samples(posterior))(
    jax.random.key(0), phi_t, None, A5_PRIORS
  )['y'].mean(axis=1)
  assert np.abs(np.asarray(wrong) - expected).max() > 1.0
  right = Predictive(a5_linear_model, posterior_samples=_flat_samples(posterior))(
    jax.random.key(0), phi_t, None, A5_PRIORS, scaling=basis_scaling(phi_c)
  )
  assert right['coef'].shape == coef.shape
  # Dirichlet weights average to the equal-weight mean, and each draw stays inside the men's range.
  boot = a5_control_mean(fit, n_t=40, seed=9)
  mu_t = coef @ phi_t.T
  assert np.all(boot >= mu_t.min(axis=1) - 1e-6)
  assert np.all(boot <= mu_t.max(axis=1) + 1e-6)
  assert abs(float((boot - expected).mean())) < 0.5


def _flat_samples(posterior) -> dict:
  keys = ('intercept', 'beta', 'sigma')
  return {k: np.asarray(posterior[k].values).reshape(-1, *posterior[k].shape[2:]) for k in keys}


def _hurdle_data(n: int, seed: int = 21):
  rng = np.random.default_rng(seed)
  x = synthetic_phi(n, seed=seed)
  employed = rng.binomial(1, 0.4, n)
  return x, employed * rng.gamma(2.0, 4.0, n)  # 60% exact zeros, $1,000s


def test_predictive_check_flags_zero_mass():
  x, y = _hurdle_data(400)
  fit = _quick_fit(x, synthetic_phi(40, seed=22), y)
  check = predictive_check(fit, x, y, seed=0)
  assert check['observed_share_zero'] == pytest.approx(float((y == 0).mean()))
  assert check['observed_share_zero'] > 0.5
  assert check['predicted_share_zero'] < check['observed_share_zero'] - 0.15
  assert check['observed_q90'] == pytest.approx(float(np.quantile(y, 0.9)))
  assert check['observed_q99'] == pytest.approx(float(np.quantile(y, 0.99)))
  assert np.isfinite(check['predicted_q90']) and np.isfinite(check['predicted_q99'])


def test_predictive_check_matches_closed_form_and_observed_spread():
  from scipy.stats import norm

  phi_c, phi_t, y_c, _ = _linear_data(400, 40)
  fit = _quick_fit(phi_c, phi_t, y_c)
  check = predictive_check(fit, phi_c, y_c, seed=0)
  mu = fit.coef_draws @ phi_c.T
  closed = float(norm.cdf(-mu / fit.sigma_draws[:, None]).mean())
  assert check['predicted_share_zero'] == pytest.approx(closed, abs=0.02)
  assert check['predicted_share_zero'] > 0.0
  assert check['predicted_q90'] == pytest.approx(check['observed_q90'], abs=1.0)
  assert check['predicted_q99'] == pytest.approx(check['observed_q99'], abs=1.5)


def test_predictive_check_and_fit_record_seeds():
  phi_c, phi_t, y_c, _ = _linear_data(200, 40)
  fit = _quick_fit(phi_c, phi_t, y_c)
  assert fit.seed == 11
  a = predictive_check(fit, phi_c, y_c, seed=1)
  assert a == predictive_check(fit, phi_c, y_c, seed=1)
  assert a['seed'] == 1
  other = predictive_check(fit, phi_c, y_c, seed=2)
  assert {k: v for k, v in a.items() if k != 'seed'} != {
    k: v for k, v in other.items() if k != 'seed'
  }


# --- Second model: two-part (plan Task 18) ------------------------------------------------------

LOGIT_TRUTH = {0: -1.5, 1: 0.03, 3: 0.05}  # log-odds of Y > 0: intercept, per year of age, of educ
AMOUNT_TRUTH = {0: 1.0, 1: 0.02, 3: 0.06}  # log of earnings in $1,000s when Y > 0
SIGMA_TRUTH = 0.8  # SD of the log amount


def _vector(p: int, entries: dict[int, float]) -> np.ndarray:
  out = np.zeros(p)
  for index, value in entries.items():
    out[index] = value
  return out


TREATED_SHIFT = ((1, 2, 8.0), (3, 4, 3.0))  # (column, its square, shift): age +8, educ +3 years


def _two_part_data(n_c: int, n_t: int, seed: int = 31):
  """Comparison rows from the two-part family (about half exact zeros), and treated rows.

  The treated men are shifted 8 years older and 3 years more schooled than the comparison men,
  squares recomputed, so their true mean lies about a third above the comparison men's mean
  outcome. A fit that ignores or flattens the slopes misses it by more than the tolerance. The
  shift takes the oldest to 63 and the most schooled to 21, a little past the comparison range.

  The truth is the closed-form mean over the treated men of P(Y > 0 | X) E[Y | Y > 0, X], with
  E[Y | Y > 0, X] = exp(mu(X) + sigma^2 / 2) for a log-normal amount. The outcomes draw from a
  stream of their own: `synthetic_phi` uses `default_rng(seed)`, and sharing it would tie Y > 0
  to the draw that sets RE74 > 0, an effect of u74 that the truth leaves out.
  """
  rng = np.random.default_rng([seed, 1])
  phi_c = synthetic_phi(n_c, seed=seed)
  phi_t = synthetic_phi(n_t, seed=seed + 1)
  for column, square, shift in TREATED_SHIFT:
    phi_t[:, column] += shift
    phi_t[:, square] = phi_t[:, column] ** 2
  logit = _vector(phi_c.shape[1], LOGIT_TRUTH)
  amount = _vector(phi_c.shape[1], AMOUNT_TRUTH)
  works = rng.random(n_c) < expit(phi_c @ logit)
  y_c = np.where(works, np.exp(rng.normal(phi_c @ amount, SIGMA_TRUTH)), 0.0)
  mean_t = expit(phi_t @ logit) * np.exp(phi_t @ amount + SIGMA_TRUTH**2 / 2)
  return phi_c, phi_t, y_c, float(mean_t.mean())


def test_two_part_priors_carry_the_linear_priors_to_the_log_scale():
  tp = two_part_priors(A5_PRIORS)
  assert isinstance(tp, TwoPartPriors)
  # Amount part: the delta method at m_a = 13.65, d log y = dy / m_a.
  assert tp.amount_intercept_loc == pytest.approx(math.log(13.65))
  assert tp.amount_intercept_scale == pytest.approx(9.0 / 13.65)
  assert tp.amount_beta_scale == pytest.approx(2.5 / 13.65)
  assert tp.amount_sigma_scale == pytest.approx(10.0 / 13.65)
  # Logit part: fixed weakly informative scales on the log-odds.
  assert (tp.logit_intercept_loc, tp.logit_intercept_scale, tp.logit_beta_scale) == (0.0, 2.5, 1.0)


def test_a5_two_part_model_runs_prior_only():
  assert not jax.config.jax_enable_x64
  x = synthetic_phi()
  n, p = x.shape
  draws = Predictive(a5_two_part_model, num_samples=200)(jax.random.key(2), x, None, A5_PRIORS)
  y = np.asarray(draws['y'], dtype=np.float64)
  assert y.shape == (200, n)
  for site in ('logit_coef', 'amount_coef'):
    assert draws[site].shape == (200, p)
  assert draws['amount_sigma'].shape == (200,)
  assert np.all(np.isfinite(y)) and np.all(y >= 0.0)
  np.testing.assert_array_equal(
    y, np.asarray(draws['positive'], dtype=np.float64) * np.asarray(draws['amount'])
  )
  assert 0.0 < np.mean(y == 0.0) < 1.0

  # The raw-scale coefficients give each part's linear predictor at any covariates: phi @ coef.
  center, scale = (np.asarray(v, dtype=np.float64) for v in basis_scaling(x))
  z = (x[:, 1:] - center) / scale
  for part in ('logit', 'amount'):
    standardized = (
      np.asarray(draws[f'{part}_intercept'], dtype=np.float64)[:, None]
      + np.asarray(draws[f'{part}_beta'], dtype=np.float64) @ z.T
    )
    raw = np.asarray(draws[f'{part}_coef'], dtype=np.float64) @ x.T
    np.testing.assert_allclose(raw, standardized, rtol=1e-3, atol=1e-2)


def test_fit_a5_two_part_fast_smoke():
  phi_c, phi_t, y_c, _ = _two_part_data(300, 40)
  fit = _quick_fit(phi_c, phi_t, y_c, model='two_part')
  p = phi_c.shape[1]
  assert fit.model == 'two_part'
  assert fit.mu_t_draws.shape == (200, 40)
  assert np.all(np.isfinite(fit.mu_t_draws)) and np.all(fit.mu_t_draws > 0.0)
  np.testing.assert_allclose(fit.control_mean_draws, fit.mu_t_draws.mean(axis=1))
  assert fit.logit_coef_draws.shape == (200, p)
  assert fit.coef_draws.shape == (200, p)  # the log-amount part
  assert fit.sigma_draws.shape == (200,) and np.all(fit.sigma_draws > 0.0)
  assert set(fit.diagnostics) == {'max_rhat', 'min_bulk_ess', 'n_divergences'}
  assert np.isfinite(fit.diagnostics['max_rhat'])
  posterior = fit.idata['posterior']
  for site in ('logit_intercept', 'logit_beta', 'amount_intercept', 'amount_beta', 'amount_sigma'):
    assert site in posterior

  # The treated men's means, rebuilt from the standardized draws on the fit-time scaling:
  # expit(eta) * exp(mu + sigma^2 / 2).
  center, scale = (np.asarray(v, dtype=np.float64) for v in basis_scaling(phi_c))
  z_t = (phi_t[:, 1:] - center) / scale

  def flat(site):
    values = np.asarray(posterior[site].values, dtype=np.float64)
    return values.reshape(-1, *values.shape[2:])

  eta = flat('logit_intercept')[:, None] + flat('logit_beta') @ z_t.T
  mu = flat('amount_intercept')[:, None] + flat('amount_beta') @ z_t.T
  expected = expit(eta) * np.exp(mu + flat('amount_sigma')[:, None] ** 2 / 2)
  np.testing.assert_allclose(fit.mu_t_draws, expected, rtol=2e-3)
  draws = a5_control_mean(fit, n_t=40, seed=3)
  assert draws.shape == (200,) and np.all(np.isfinite(draws))


def test_fit_a5_default_is_the_linear_model():
  phi_c, phi_t, y_c, _ = _linear_data(200, 40)
  default = _quick_fit(phi_c, phi_t, y_c)
  linear = _quick_fit(phi_c, phi_t, y_c, model='linear')
  assert default.model == 'linear' and default.logit_coef_draws is None
  for name in ('control_mean_draws', 'coef_draws', 'sigma_draws', 'mu_t_draws'):
    np.testing.assert_array_equal(getattr(default, name), getattr(linear, name))


def test_fit_a5_rejects_unknown_model_and_negative_earnings():
  phi_c, phi_t, y_c, _ = _two_part_data(100, 10)
  with pytest.raises(ValueError, match='model'):
    fit_a5(phi_t, phi_c, y_c, A5_PRIORS, seed=1, model='probit')
  negative = y_c.copy()
  negative[0] = -1.0
  with pytest.raises(ValueError, match='negative'):
    fit_a5(phi_t, phi_c, negative, A5_PRIORS, seed=1, model='two_part')


def test_normal_checks_refuse_a_two_part_fit():
  phi_c, phi_t, y_c, _ = _two_part_data(200, 20)
  fit = _quick_fit(phi_c, phi_t, y_c, model='two_part')
  with pytest.raises(ValueError, match='linear'):
    predictive_check(fit, phi_c, y_c, seed=0)
  with pytest.raises(ValueError, match='linear'):
    switch_to_two_part(fit, phi_c, y_c, seed=0)


@pytest.mark.slow
def test_two_part_recovers_hurdle_truth():
  # Tolerance: the truth inside the central 95% posterior interval, and the posterior mean within
  # 10% of the truth. The treated men's truth sits more than 25% above the comparison men's mean
  # outcome, so a fit that ignores the covariates fails both.
  phi_c, phi_t, y_c, true_mean = _two_part_data(2000, 100)
  assert 0.4 < np.mean(y_c == 0.0) < 0.6
  assert true_mean - y_c.mean() > 0.25 * true_mean
  fit = fit_a5(phi_t, phi_c, y_c, A5_PRIORS, seed=5, num_chains=2, model='two_part')
  low, high = np.percentile(fit.control_mean_draws, [2.5, 97.5])
  assert low < true_mean < high
  assert abs(fit.control_mean_draws.mean() - true_mean) < 0.1 * true_mean
  assert fit.diagnostics['max_rhat'] < 1.01
  assert fit.diagnostics['min_bulk_ess'] > 400
  assert fit.diagnostics['n_divergences'] == 0


# --- The switch rule ----------------------------------------------------------------------------


def _fixed_fit(n_draws: int, p: int, mean: float, sigma: float) -> A5Fit:
  """A Normal-model fit whose every draw has mean `mean` at every man and SD `sigma`."""
  coef = np.zeros((n_draws, p))
  coef[:, 0] = mean
  return A5Fit(
    control_mean_draws=np.full(n_draws, mean),
    idata=None,
    diagnostics={},
    coef_draws=coef,
    sigma_draws=np.full(n_draws, sigma),
    mu_t_draws=np.full((n_draws, 1), mean),
    seed=0,
  )


def test_switch_rule_is_pre_specified():
  assert A5_SWITCH_RULE.level == 0.90
  assert 'zeros' in A5_SWITCH_RULE.statistic and 'near-treated' in A5_SWITCH_RULE.statistic


def test_switch_rule_interval_matches_closed_form():
  # Mean 0, SD 1: each man is at or below zero with probability 1/2, so each draw's share among
  # n = 400 men is Binomial(400, 1/2) / 400, and its 5% and 95% quantiles are near
  # 0.5 -/+ 1.645 * 0.025.
  x = synthetic_phi(400, seed=3)
  fit = _fixed_fit(4000, x.shape[1], mean=0.0, sigma=1.0)
  half = np.where(np.arange(400) < 200, 0.0, 5.0)
  check = switch_to_two_part(fit, x, half, seed=1)
  low, high = check.interval
  assert low == pytest.approx(0.5 - 1.645 * 0.025, abs=0.006)
  assert high == pytest.approx(0.5 + 1.645 * 0.025, abs=0.006)
  assert (check.level, check.seed, check.n_draws, check.n_near) == (0.90, 1, 4000, 400)
  assert check.observed_share_zero == 0.5 and not check.switch
  # The draw-average of the per-draw shares is predictive_check's predicted share, same seed.
  assert check.predicted_share_zero == pytest.approx(
    predictive_check(fit, x, half, seed=1)['predicted_share_zero']
  )
  # Outside the interval on either side, the rule fires.
  more = np.where(np.arange(400) < 240, 0.0, 5.0)
  fewer = np.where(np.arange(400) < 160, 0.0, 5.0)
  assert switch_to_two_part(fit, x, more, seed=1).switch
  assert switch_to_two_part(fit, x, fewer, seed=1).switch
  # The observed side counts outcomes at or below zero, as the predicted side does.
  negative = np.where(np.arange(400) < 200, -1.0, 5.0)
  check = switch_to_two_part(fit, x, negative, seed=1)
  assert check.observed_share_zero == 0.5 and not check.switch


def test_switch_rule_fires_on_hurdle_data():
  x, y = _hurdle_data(400)
  fit = _quick_fit(x, synthetic_phi(40, seed=22), y)
  check = switch_to_two_part(fit, x, y, seed=0)
  assert check.observed_share_zero == pytest.approx(float((y == 0).mean()))
  assert check.observed_share_zero > 0.5
  low, high = check.interval
  assert 0.0 <= low <= high <= 1.0
  assert check.observed_share_zero > high
  assert check.switch


def test_switch_rule_holds_on_data_the_normal_model_fits():
  # A linear Gaussian outcome far above zero: no observed zeros, almost none predicted.
  phi_c, phi_t, y_c, _ = _linear_data(400, 40)
  fit = _quick_fit(phi_c, phi_t, y_c)
  check = switch_to_two_part(fit, phi_c, y_c, seed=0)
  assert check.observed_share_zero == 0.0
  assert check.interval[0] == 0.0
  assert not check.switch


# --- The ATT draws (plan 2, Task 5) -------------------------------------------------------------


def _random_fit(n_draws: int = 50, n_t: int = 6, seed: int = 41) -> A5Fit:
  """A Normal-model fit whose treated means differ across men and draws."""
  rng = np.random.default_rng(seed)
  mu_t = rng.gamma(2.0, 3.0, size=(n_draws, n_t))
  return A5Fit(
    control_mean_draws=mu_t.mean(axis=1),
    idata=None,
    diagnostics={},
    coef_draws=np.zeros((n_draws, 2)),
    sigma_draws=np.ones(n_draws),
    mu_t_draws=mu_t,
    seed=0,
  )


def test_a5_att_shares_weights_with_control_mean():
  n_draws, n_t, s = 50, 6, 20261211
  fit = _random_fit(n_draws, n_t)
  y_t = np.random.default_rng(5).gamma(2.0, 4.0, n_t)
  w = np.random.default_rng(s).dirichlet(np.ones(n_t), size=n_draws)
  expected = w @ y_t - a5_control_mean(fit, n_t, s)
  np.testing.assert_allclose(a5_att(fit, y_t, s), expected, rtol=1e-12, atol=1e-12)


def test_a5_att_is_the_weighted_gap_per_draw():
  n_draws, n_t, s = 40, 5, 7
  fit = _random_fit(n_draws, n_t, seed=8)
  y_t = np.random.default_rng(9).gamma(2.0, 4.0, n_t)
  att = a5_att(fit, y_t, s)
  assert att.shape == (n_draws,)
  w = np.random.default_rng(s).dirichlet(np.ones(n_t), size=n_draws)
  np.testing.assert_allclose(att, np.sum(w * (y_t - fit.mu_t_draws), axis=1), rtol=1e-12)
  # Each draw has its own weights: not the equal-weight gap, and not one vector for every draw.
  equal = y_t.mean() - fit.control_mean_draws
  assert not np.allclose(att, equal)
  shared = (y_t - fit.mu_t_draws) @ w[0]
  assert not np.allclose(att, shared)
  # The seed sets the weights.
  np.testing.assert_array_equal(att, a5_att(fit, y_t, s))
  assert not np.allclose(att, a5_att(fit, y_t, s + 1))


def test_a5_att_rejects_a_mismatched_y_t():
  fit = _random_fit(20, 6)
  with pytest.raises(ValueError, match='y_t'):
    a5_att(fit, np.ones(7), 1)
  with pytest.raises(ValueError, match='y_t'):
    a5_att(fit, np.ones((6, 1)), 1)
