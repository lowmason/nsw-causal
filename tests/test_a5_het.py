"""Tests for A5's two-part model with unequal log-scale variance (plan 5, Task 5; R17), and for
the non-sampling logic of `scripts/nsw_a5_both.py`.

Synthetic arrays only, plus the committed results files. No outcome is loaded.
"""

import dataclasses
import datetime
import functools
import hashlib
import importlib.util
import math
import os
import sys
from pathlib import Path
from statistics import NormalDist

import jax
import numpy as np
import numpyro.distributions as dist
import polars as pl
import pytest
from numpyro import handlers
from numpyro.infer import Predictive
from numpyro.infer.util import log_density
from scipy.special import expit

import nsw_causal.a5_het as a5_het
from nsw_causal import nsw
from nsw_causal.a5 import (
  A5Fit,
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

RESULTS = Path(__file__).resolve().parents[1] / 'reports' / 'nsw' / 'results'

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


# --- The script `scripts/nsw_a5_both.py` (its non-sampling logic) -------------------------------
#
# The script's `main` loads outcomes and is never called here. Each test that loads the script
# blocks every outcome route and the access-log writer, so a wrong call fails instead of loading.

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'nsw_a5_both.py'


@functools.cache
def _load_script():
  spec = importlib.util.spec_from_file_location('nsw_a5_both', SCRIPT)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


@pytest.fixture
def script(monkeypatch):
  def refuse(*args, **kwargs):
    raise RuntimeError('a test tried to load outcomes or write the access log')

  monkeypatch.setattr(nsw, 'load_outcomes', refuse)
  monkeypatch.setattr(nsw, 'log_access', refuse)
  return _load_script()


def test_script_settings_are_pinned(script):
  assert script.SEEDS == {
    'linear': (20261210, 20261211),
    'two_part': (20261213, 20261214),
    'two_part_het': (20261215, 20261216),
  }
  assert (script.NUM_WARMUP, script.NUM_SAMPLES, script.NUM_CHAINS) == (1000, 1000, 4)
  assert script.MODELS == {
    'R': ('linear', 'two_part', 'two_part_het'),
    'R_psid': ('linear', 'two_part'),
  }
  assert script.LOADS == (('treated', 'cps'), ('treated', 'psid'))
  assert 'control' not in script.PURPOSE.lower()
  assert script.RETAINED_CONTROL_MEAN == {'R': 4.87165, 'R_psid': 5.86621}


def test_script_records_are_the_printed_lines(script):
  records = (
    script.RECORD_R_TWO_PART_CM,
    script.RECORD_R_NORMAL_DIAGNOSTICS,
    script.RECORD_PSID_NORMAL_CM,
    script.RECORD_R_TWO_PART_DIAGNOSTICS,
    script.RECORD_PSID_NORMAL_DIAGNOSTICS,
    script.RECORD_R_TWO_PART_B,
    script.RECORD_PSID_NORMAL_B,
  )
  for record in records:
    assert script.record_cells(record) == record.cells
  assert (script.RECORD_R_TWO_PART_CM.path, script.RECORD_R_TWO_PART_CM.line) == ('a5.md', 24)
  assert (script.RECORD_R_NORMAL_DIAGNOSTICS.path, script.RECORD_R_NORMAL_DIAGNOSTICS.line) == (
    'a5.md',
    33,
  )
  assert (script.RECORD_PSID_NORMAL_CM.path, script.RECORD_PSID_NORMAL_CM.line) == ('psid.md', 251)
  # The held-fixed control means are the printed retained control means.
  bench = (RESULTS / 'benchmark.md').read_text().splitlines()[25]
  psid = (RESULTS / 'psid.md').read_text().splitlines()[184]
  assert bench.startswith('| retained control mean | 4871.65 |')
  assert psid.startswith('| retained control mean | 5866.21 |')


def test_record_cells_refuses_another_row(script):
  wrong = dataclasses.replace(script.RECORD_R_TWO_PART_CM, line=25)
  with pytest.raises(AssertionError, match='a5.md:25'):
    script.record_cells(wrong)


def test_summarize_matches_the_notebooks(script):
  draws = np.random.default_rng(5).normal(6.0, 0.4, 4000)
  out = script.summarize(draws)
  dollars = draws * 1000.0
  assert list(out) == list(script.SUMMARY_KEYS)
  assert out['mean'] == pytest.approx(dollars.mean(), rel=1e-12)
  assert out['median'] == pytest.approx(np.median(dollars), rel=1e-12)
  assert out['sd'] == pytest.approx(dollars.std(ddof=1), rel=1e-12)
  for key, q in (('lo90', 0.05), ('hi90', 0.95), ('lo95', 0.025), ('hi95', 0.975)):
    assert out[key] == pytest.approx(np.quantile(dollars, q), rel=1e-12)


def test_row_mismatches_compare_six_digits_in_order(script):
  summary = dict(
    zip(
      script.SUMMARY_KEYS,
      (6359.694, 6344.65, 439.7041, 5666.79, 7105.03, 5541.81, 7272.71),
      strict=True,
    )
  )
  recorded = (
    '6359.69',
    '6344.65',
    '439.704',
    '5666.79',
    '7105.03',
    '5541.81',
    '7272.71',
    'estimate',
  )
  assert script.row_mismatches('x', summary, recorded) == []
  off = summary | {'hi95': 7272.72}
  assert script.row_mismatches('x', off, recorded) == ['x: hi95 is 7272.72, the record has 7272.71']
  swapped = summary | {'lo90': summary['lo95'], 'lo95': summary['lo90']}
  assert len(script.row_mismatches('x', swapped, recorded)) == 2
  assert len(script.row_mismatches('x', summary | {'mean': 6359.70}, recorded)) == 1


def test_diagnostics_mismatches(script):
  recorded = ('20261210', '1.00202', '2093.26', '0', 'False')
  good = {'max_rhat': 1.002024, 'min_bulk_ess': 2093.2649, 'n_divergences': 0}
  assert script.diagnostics_mismatches('x', 20261210, good, recorded) == []
  assert script.diagnostics_mismatches('x', 20261211, good, recorded) == [
    'x: seed is 20261211, the record has 20261210'
  ]
  for key, value in (('max_rhat', 1.00203), ('min_bulk_ess', 2093.3), ('n_divergences', 1)):
    assert len(script.diagnostics_mismatches('x', 20261210, good | {key: value}, recorded)) == 1


def _log(*rows: str) -> bytes:
  return (nsw.LOG_HEADER + ''.join(row + '\n' for row in rows)).encode()


OLD_ROW = '| 2026-12-08T14:17:27+00:00 | treated, control, cps | earlier | granted | 05da363 |'


def _row(samples: str, purpose: str, status: str = 'granted') -> str:
  return f'| 2026-12-08T16:00:00+00:00 | {samples} | {purpose} | {status} | abcdef0 |'


def test_check_access_log_accepts_the_two_rows(script):
  before = _log(OLD_ROW)
  new = (_row('treated, cps', script.PURPOSE), _row('treated, psid', script.PURPOSE))
  assert script.check_access_log(before, _log(OLD_ROW, *new)) == list(new)


def test_check_access_log_refuses_each_wrong_log(script):
  before = _log(OLD_ROW)
  cps, psid = _row('treated, cps', script.PURPOSE), _row('treated, psid', script.PURPOSE)
  wrong = {
    'old byte changed': _log(OLD_ROW.replace('earlier', 'later'), cps, psid),
    'one row': _log(OLD_ROW, cps),
    'three rows': _log(OLD_ROW, cps, psid, psid),
    'order': _log(OLD_ROW, psid, cps),
    'refused': _log(OLD_ROW, cps, _row('treated, psid', script.PURPOSE, 'refused')),
    'purpose': _log(OLD_ROW, cps, _row('treated, psid', 'another purpose')),
    'controls': _log(OLD_ROW, _row('treated, control, cps', script.PURPOSE), psid),
  }
  for name, after in wrong.items():
    with pytest.raises(AssertionError):
      script.check_access_log(before, after)
      pytest.fail(name)


def test_changed_digests(script):
  before = {'a.parquet': '1', 'b.parquet': '2'}
  assert script.changed_digests(before, dict(before)) == []
  assert script.changed_digests(before, {'a.parquet': '1', 'b.parquet': '3'}) == ['b.parquet']
  assert script.changed_digests(before, {'a.parquet': '1'}) == ['b.parquet']
  assert script.changed_digests(before, before | {'c.parquet': '4'}) == ['c.parquet']


def test_comparison_outcomes_refuse_controls_and_gaps(script):
  frame = pl.DataFrame(
    {
      'sample': pl.Series(['control', 'cps', 'cps', 'treated'], dtype=nsw.SAMPLE_DTYPE),
      'row': pl.Series([0, 0, 1, 0], dtype=pl.UInt32),
      'group': ['control', 'comparison', 'comparison', 'treated'],
    }
  )
  groups = {'control': np.array([0]), 'comparison': np.array([1, 2]), 'treated': np.array([3])}
  data = script.RegionData('R', frame, groups, np.ones((1, 2)), np.ones((2, 2)))

  def outcomes(samples, values):
    return pl.DataFrame(
      {
        'sample': pl.Series([s for s, _ in samples], dtype=nsw.SAMPLE_DTYPE),
        'row': pl.Series([r for _, r in samples], dtype=pl.UInt32),
        'y': values,
      }
    )

  keys = [('cps', 0), ('cps', 1), ('treated', 0)]
  y_c = script.comparison_outcomes(data, outcomes(keys, [1.5, 0.0, 2.0]))
  np.testing.assert_array_equal(y_c, [1.5, 0.0])
  with pytest.raises(AssertionError, match='control'):
    script.comparison_outcomes(data, outcomes([('control', 0), *keys], [9.0, 1.5, 0.0, 2.0]))
  with pytest.raises(AssertionError, match='treated'):
    script.comparison_outcomes(data, outcomes(keys[:2], [1.5, 0.0]))
  with pytest.raises(AssertionError, match='comparison'):
    script.comparison_outcomes(data, outcomes(keys, [1.5, -0.1, 2.0]))


def test_fit_models_use_each_model_s_seeds(script, monkeypatch):
  calls = []

  def fake_fit(model):
    def fit(phi_t, phi_c, y_c, priors, seed, **options):
      calls.append(('fit', model if model else options.pop('model'), seed, options))
      return A5Fit(
        control_mean_draws=np.zeros(3),
        idata=None,
        diagnostics={'max_rhat': 1.0, 'min_bulk_ess': 500.0, 'n_divergences': 0},
        coef_draws=np.zeros((3, 2)),
        sigma_draws=np.ones(3),
        mu_t_draws=np.full((3, phi_t.shape[0]), float(seed)),
        seed=seed,
        model=calls[-1][1],
      )

    return fit

  def fake_cm(fit, n_t, seed):
    calls.append(('cm', fit.model, seed, n_t))
    return np.full(3, fit.seed + seed / 1e9)

  monkeypatch.setattr(script, 'fit_a5', fake_fit(None))
  monkeypatch.setattr(script, 'fit_a5_het', fake_fit('two_part_het'))
  monkeypatch.setattr(script, 'a5_control_mean', fake_cm)
  frame = pl.DataFrame({'x': [0.0]})
  settings = script.Settings(num_warmup=7, num_samples=5, num_chains=2)
  for name, n_models in (('R', 3), ('R_psid', 2)):
    calls.clear()
    data = script.RegionData(name, frame, {}, np.ones((4, 2)), np.ones((6, 2)))
    runs = script.fit_models(data, np.ones(6), settings)
    assert list(runs) == list(script.MODELS[name])
    assert len(calls) == 2 * n_models
    for model, run in runs.items():
      fit_seed, cm_seed = script.SEEDS[model]
      assert ('fit', model, fit_seed, {'num_warmup': 7, 'num_samples': 5, 'num_chains': 2}) in calls
      assert ('cm', model, cm_seed, 4) in calls
      assert (run.region, run.model, run.fit_seed, run.cm_seed) == (name, model, fit_seed, cm_seed)
      np.testing.assert_array_equal(run.cm_draws, np.full(3, fit_seed + cm_seed / 1e9))
      held = script.RETAINED_CONTROL_MEAN[name]
      np.testing.assert_array_equal(run.b_draws, held - run.cm_draws)


def _run(script, region, model, cm_mean, seed_shift=0):
  fit_seed, cm_seed = script.SEEDS[model]
  draws = np.random.default_rng(fit_seed + seed_shift).normal(cm_mean, 0.4, 4000)
  diagnostics = {'max_rhat': 1.002, 'min_bulk_ess': 2000.0, 'n_divergences': 0}
  return script.ModelRun(region, model, fit_seed, cm_seed, diagnostics, draws, 12.0)


def _runs(script, het_mean=5.9):
  r = {
    'linear': _run(script, 'R', 'linear', 6.1),
    'two_part': _run(script, 'R', 'two_part', 6.36),
    'two_part_het': _run(script, 'R', 'two_part_het', het_mean),
  }
  psid = {
    'linear': _run(script, 'R_psid', 'linear', 7.58),
    'two_part': _run(script, 'R_psid', 'two_part', 7.2),
  }
  return {'R': r, 'R_psid': psid}


def test_reproduction_errors_name_each_failed_record(script):
  runs = _runs(script)
  errors = script.reproduction_errors(runs)
  assert any(e.startswith('R two-part control mean (a5.md:24)') for e in errors)
  assert any(e.startswith('R Normal diagnostics (a5.md:33)') for e in errors)
  assert any(e.startswith('R_psid Normal control mean (psid.md:251)') for e in errors)
  assert not any('two_part_het' in e for e in errors)


def test_retransformation_reading(script):
  toward = script.retransformation_reading(-1488.04, -1000.0)
  assert 'The change is \\$488.' in toward
  assert 'toward zero' in toward and '33%' in toward and '−\\$1,000 remains' in toward
  away = script.retransformation_reading(-1488.04, -1700.0)
  assert 'The change is −\\$212.' in away and 'away from zero' in away
  past = script.retransformation_reading(-1488.04, 250.0)
  assert 'past zero' in past
  same = script.retransformation_reading(-1488.04, -1488.04)
  assert 'leaves b̂ where it was' in same


def test_render_reports_every_model_with_no_verdict(script):
  runs = _runs(script)
  text = script.render(runs, 'abc1234', ['| row one |', '| row two |'], written='2026-12-08')
  flat = ' '.join(text.split())
  assert '*exploratory*' in text and 'A5 gets **no verdict** (spec §8.2)' in flat
  assert text.count('**No verdict.**') == 2
  assert '4,000 posterior draws per model' in text
  assert '200 posterior draws per model' in script.render(
    runs, 'abc1234', [], script.Settings(100, 100, 2), written='2026-12-08'
  )
  for banned in ('Duan', 'Manning', 'Mullahy', 'smearing'):
    assert banned not in text
  assert 'git HEAD `abc1234`' in text and '`| row one |`' in text and '`| row two |`' in text
  r_section = text.split('## R: ')[1].split('## ')[0]
  psid_section = text.split('## R_psid: ')[1].split('## ')[0]
  for name in script.MODEL_NAMES.values():
    assert r_section.count(f'| {name} |') == 2
  assert psid_section.count('unequal log-scale variance |') == 0
  assert psid_section.count('| Normal baseline |') == 2
  b_two_part = script.summarize(runs['R']['two_part'].b_draws)['mean']
  b_het = script.summarize(runs['R']['two_part_het'].b_draws)['mean']
  assert script.retransformation_reading(b_two_part, b_het) in text
  # Each b̂ row is the held-fixed control mean minus the control-mean draws.
  b_row = script.summarize(4.87165 - runs['R']['two_part'].cm_draws)
  assert (
    '| b̂ | two-part model | ' + ' | '.join(script.six(b_row[k]) for k in script.SUMMARY_KEYS)
    in text
  )
  assert '\\$4,871.65 (held fixed)' in text and '\\$5,866.21 (held fixed)' in text
  for region, model, seeds in (
    ('R', 'Normal baseline', '20261210 | 20261211'),
    ('R', 'two-part model', '20261213 | 20261214'),
    ('R', 'two-part model, unequal log-scale variance', '20261215 | 20261216'),
    ('R_psid', 'two-part model', '20261213 | 20261214'),
  ):
    assert f'| {region} | {model} | {seeds} | 1.002 | 2000 | 0 | 12 |' in text
  assert 'log 0.4941' in text and 'Normal(0, 0.05)' in text


def test_render_cites_the_prior_gate_beside_its_figures(script, monkeypatch):
  monkeypatch.setattr(script, '_raw_digests', lambda root: [])
  text = script.render(_runs(script), 'abc1234', [], written='2026-12-08')
  prior = next(line for line in text.splitlines() if 'a5_het.a5_two_part_het_model' in line)
  assert r'\$564,000 (*estimate*, [`a5_het_prior.md`](a5_het_prior.md)).' in prior
  assert prior in (RESULTS / 'a5_both.md').read_text().splitlines()
  deviations = (RESULTS.parent / 'DEVIATIONS.md').read_text().splitlines()
  row = next(line for line in deviations if 'A5 under both outcome models' in line)
  assert r'\$564,000 ([`a5_het_prior.md`](results/a5_het_prior.md)).' in row
  assert (RESULTS / 'a5_het_prior.md').is_file()


def _record_cells_of(script, runs):
  """A `record_cells` that returns this run's own values for each record, as printed."""

  def summary_cells(run, attribute):
    summary = script.summarize(getattr(run, attribute))
    return tuple(script.six(summary[key]) for key in script.SUMMARY_KEYS)

  def diagnostic_cells(run, selected):
    d = run.diagnostics
    return (
      str(run.fit_seed),
      script.six(d['max_rhat']),
      script.six(d['min_bulk_ess']),
      str(d['n_divergences']),
      selected,
    )

  table = {
    ('a5.md', 24): summary_cells(runs['R']['two_part'], 'cm_draws'),
    ('a5.md', 33): diagnostic_cells(runs['R']['linear'], 'False'),
    ('psid.md', 251): (*summary_cells(runs['R_psid']['linear'], 'cm_draws'), 'estimate'),
    ('a5.md', 34): diagnostic_cells(runs['R']['two_part'], 'True'),
    ('psid.md', 261): diagnostic_cells(runs['R_psid']['linear'], 'True'),
    ('benchmark.md', 68): summary_cells(runs['R']['two_part'], 'b_draws'),
    ('psid.md', 253): (*summary_cells(runs['R_psid']['linear'], 'b_draws'), 'estimate'),
  }
  return lambda record, root=None: table[(record.path, record.line)]


def test_reproduction_errors_compare_the_right_runs(script, monkeypatch):
  runs = _runs(script)
  monkeypatch.setattr(script, 'record_cells', _record_cells_of(script, runs))
  assert script.reproduction_errors(runs) == []
  # Each check reads its own run: moving one run breaks only its own check.
  for region, model, prefix in (
    ('R', 'two_part', 'R two-part control mean'),
    ('R', 'linear', 'R Normal diagnostics'),
    ('R_psid', 'linear', 'R_psid Normal control mean'),
  ):
    moved = {name: dict(models) for name, models in runs.items()}
    run = runs[region][model]
    moved[region][model] = dataclasses.replace(
      run,
      cm_draws=run.cm_draws + 0.01,
      diagnostics=run.diagnostics | {'min_bulk_ess': 1999.0},
    )
    errors = script.reproduction_errors(moved)
    assert errors and all(error.startswith(prefix) for error in errors)


def test_render_marks_the_asserted_checks(script, monkeypatch):
  def checks(text):
    section = text.split('## Checks before the file was written')[1]
    rows = [line for line in section.splitlines() if line.startswith('| `')]
    cells = [[cell.strip() for cell in row.strip().strip('|').split('|')] for row in rows]
    return {row[0]: (row[2], row[5]) for row in cells}

  runs = _runs(script)
  asserted = {'`a5.md:24`', '`a5.md:33`', '`psid.md:251`'}
  shown = {'`a5.md:34`', '`psid.md:261`', '`benchmark.md:68`', '`psid.md:253`'}
  found = checks(script.render(runs, 'abc1234', [], written='2026-12-08'))
  assert set(found) == asserted | shown
  assert {key for key, (flag, _) in found.items() if flag == 'yes'} == asserted
  assert {equal for _, equal in found.values()} == {'no'}
  monkeypatch.setattr(script, 'record_cells', _record_cells_of(script, runs))
  found = checks(script.render(runs, 'abc1234', [], written='2026-12-08'))
  assert {equal for _, equal in found.values()} == {'yes'}


def _main_setup(script, monkeypatch, tmp_path, *, rows=2, errors=(), touch=False):
  """`main` with every outcome route, fit and region replaced, on a temporary log and folder."""
  log = tmp_path / nsw.ACCESS_LOG
  log.parent.mkdir(parents=True)
  log.write_bytes(_log(OLD_ROW))
  processed = tmp_path / 'processed'
  processed.mkdir()
  (processed / 'a.parquet').write_bytes(b'one')
  output = tmp_path / 'a5_both.md'
  calls = []

  def fake_load():
    calls.append('load')
    with log.open('a') as handle:
      for samples in script.LOADS[:rows]:
        handle.write(_row(', '.join(samples), script.PURPOSE) + '\n')
    return {'cps': 'cps outcomes', 'psid': 'psid outcomes'}

  def fake_fit_models(data, y_c, settings):
    calls.append(('fit', data, y_c, settings))
    if touch:
      (processed / 'a.parquet').write_bytes(b'two')
    return _runs(script)[data]

  monkeypatch.setattr(script, 'ROOT', tmp_path)
  monkeypatch.setattr(script, 'PROCESSED_DIR', processed)
  monkeypatch.setattr(script, 'OUTPUT', output)
  monkeypatch.setattr(script, 'region_data', lambda name: name)
  monkeypatch.setattr(script, 'load_outcomes', fake_load)
  monkeypatch.setattr(script, 'comparison_outcomes', lambda data, outcomes: (data, outcomes))
  monkeypatch.setattr(script, 'fit_models', fake_fit_models)
  monkeypatch.setattr(script, 'reproduction_errors', lambda runs: list(errors))
  monkeypatch.setattr(script, '_git', lambda *args: 'abc1234')
  return output, calls


def test_main_writes_after_every_check(script, monkeypatch, tmp_path):
  output, calls = _main_setup(script, monkeypatch, tmp_path)
  settings = script.Settings(10, 20, 2)
  script.main(settings)
  assert calls == [
    'load',
    ('fit', 'R', ('R', 'cps outcomes'), settings),
    ('fit', 'R_psid', ('R_psid', 'psid outcomes'), settings),
  ]
  text = output.read_text()
  for samples in script.LOADS:
    assert f'`{_row(", ".join(samples), script.PURPOSE)}`' in text
  assert '40 posterior draws per model' in text


@pytest.mark.parametrize(
  ('options', 'message', 'fitted'),
  [
    ({'rows': 1}, 'gained 1 rows', False),
    (
      {'errors': ('R two-part control mean: mean differs',)},
      'checks failed before any write',
      True,
    ),
    ({'touch': True}, 'processed parquets changed', True),
  ],
)
def test_main_writes_nothing_when_a_check_fails(
  script, monkeypatch, tmp_path, options, message, fitted
):
  output, calls = _main_setup(script, monkeypatch, tmp_path, **options)
  with pytest.raises(AssertionError, match=message):
    script.main(script.Settings(10, 20, 2))
  assert not output.exists()
  assert any(call[0] == 'fit' for call in calls if isinstance(call, tuple)) == fitted


def test_main_refuses_a_purpose_naming_the_controls(script, monkeypatch, tmp_path):
  output, calls = _main_setup(script, monkeypatch, tmp_path)
  monkeypatch.setattr(script, 'PURPOSE', 'A5 with control outcomes')
  with pytest.raises(AssertionError, match='names the controls'):
    script.main(script.Settings(10, 20, 2))
  assert calls == [] and not output.exists()


def test_main_refuses_x64(script, monkeypatch, tmp_path):
  output, calls = _main_setup(script, monkeypatch, tmp_path)
  config = type('Config', (), {'jax_enable_x64': True})()
  monkeypatch.setattr(script, 'jax', type('Jax', (), {'config': config})())
  with pytest.raises(AssertionError, match='x64'):
    script.main(script.Settings(10, 20, 2))
  assert calls == [] and not output.exists()


def test_load_outcomes_makes_the_two_pinned_loads(script, monkeypatch):
  calls = []

  def fake(samples, purpose, **kwargs):
    calls.append((samples, purpose, kwargs))
    return f'{samples[1]} frame'

  monkeypatch.setattr(script, 'outcomes_thousands', fake)
  assert script.load_outcomes() == {'cps': 'cps frame', 'psid': 'psid frame'}
  assert calls == [
    (('treated', 'cps'), script.PURPOSE, {}),
    (('treated', 'psid'), script.PURPOSE, {}),
  ]


def test_region_data_checks_the_sizes_and_splits_the_basis(script, monkeypatch):
  spec = script.REGIONS['R']
  sizes = spec.sizes
  groups = ['treated'] * sizes['treated'] + ['control'] * sizes['control']
  groups += ['comparison'] * sizes['comparison']
  n = len(groups)
  rng = np.random.default_rng(3)
  columns = {term: rng.normal(size=n) for term in ('age', 'educ', 'black', 'hisp', 'married')}
  columns |= {term: rng.normal(size=n) for term in ('nodegree', 're74', 're75', 'u74', 'u75')}
  frame = pl.DataFrame(columns | {'group': groups})
  seen = []

  def fake_frame(region_spec, root):
    seen.append((region_spec.name, root))
    return frame

  monkeypatch.setattr(script, 'covariate_frame', fake_frame)
  data = script.region_data('R')
  assert seen == [('R', script.ROOT)]
  basis = script.phi(frame, spec.phi_terms)
  np.testing.assert_array_equal(data.phi_t, basis[: sizes['treated']])
  np.testing.assert_array_equal(data.phi_c, basis[sizes['treated'] + sizes['control'] :])
  monkeypatch.setattr(script, 'covariate_frame', lambda region_spec, root: frame.slice(1))
  with pytest.raises(AssertionError, match='group sizes'):
    script.region_data('R')


def test_raw_digests_refuse_a_changed_file(script, tmp_path):
  folder = tmp_path / nsw.RAW_DIR
  folder.mkdir(parents=True)
  (folder / 'a.txt').write_bytes(b'one')
  (folder / 'b.txt').write_bytes(b'two')
  digest = {
    name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in ('a.txt', 'b.txt')
  }
  (folder / 'SHA256SUMS').write_text(''.join(f'{d}  {name}\n' for name, d in digest.items()))
  lines = script._raw_digests(tmp_path)
  assert lines == [f'  - `{nsw.RAW_DIR / name}` `{d}`' for name, d in digest.items()]
  (folder / 'b.txt').write_bytes(b'changed')
  with pytest.raises(AssertionError, match='b.txt'):
    script._raw_digests(tmp_path)


@pytest.mark.parametrize('het_mean', [5.9, 6.9])  # b̂ moves toward zero, or away as on R
def test_render_states_no_verdict_and_labels_each_section(script, het_mean):
  runs = _runs(script, het_mean=het_mean)
  text = script.render(runs, 'abc1234', [], written='2026-12-08')
  lines = text.splitlines()
  assert ('toward zero' if het_mean < 6.36 else 'away from zero') in text
  # Each row through its closing ` |`: no verdict or reading cell follows the numbers.
  for region_runs in runs.values():
    for model, run in region_runs.items():
      name = script.MODEL_NAMES[model]
      for quantity, draws in (('control mean', run.cm_draws), ('b̂', run.b_draws)):
        summary = script.summarize(draws)
        cells = ' | '.join(script.six(summary[key]) for key in script.SUMMARY_KEYS)
        assert f'| {quantity} | {name} | {cells} |' in lines
  # The *exploratory* label on each heading that holds new numbers.
  for heading in (
    '## R: control mean and b̂ (dollars of RE78), no verdict (*exploratory*)',
    '## R_psid: control mean and b̂ (dollars of RE78), no verdict (*exploratory*)',
    '## The retransformation check on R (*exploratory*)',
  ):
    assert heading in lines
  # "verdict" and "threshold" appear only where the text says there is none; no margin, delta
  # or verdict wording, and no unread lead (R3), appears anywhere.
  flat = ' '.join(text.split())
  allowed = (
    'A5 gets **no verdict**',
    'No frozen value, verdict, region file',
    'no verdict (*exploratory*)',
    '**No verdict.**',
    'no threshold and no verdict',
  )
  for phrase in allowed:
    assert phrase in flat
    flat = flat.replace(phrase, '')
  banned = ('verdict', 'threshold', 'δ', 'delta', 'within', '3,400', 'agrees', 'inconsistent')
  banned += ('inconclusive', 'margin', 'Duan', 'Manning', 'Mullahy', 'smearing')
  for word in banned:
    assert word.lower() not in flat.lower(), word


# The prior predictive gate of plan 5, D3 (`scripts/nsw_a5_het_prior.py`).

PRIOR_SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'nsw_a5_het_prior.py'


@functools.cache
def _load_prior_script():
  spec = importlib.util.spec_from_file_location('nsw_a5_het_prior', PRIOR_SCRIPT)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


@pytest.fixture
def prior_script(monkeypatch):
  def refuse(*args, **kwargs):
    raise RuntimeError('a test tried to load outcomes or write the access log')

  monkeypatch.setattr(nsw, 'load_outcomes', refuse)
  monkeypatch.setattr(nsw, 'log_access', refuse)
  return _load_prior_script()


def test_prior_gate_settings_are_pinned(prior_script):
  assert prior_script.SEEDS == (20261206, 1, 2, 3, 4)
  assert prior_script.PINNED_SEED == 20261206
  assert prior_script.N_DRAWS == 1000
  assert prior_script.REGION == 'R'
  assert prior_script.GATE == 'no heavier predictive tail than the frozen two-part prior'


def test_prior_gate_passes_only_when_both_tails_are_no_higher(prior_script):
  tail, passes = prior_script.Tail, prior_script.passes
  frozen = tail(80.0, 500.0)
  assert passes(frozen, tail(79.0, 400.0))
  assert passes(frozen, tail(80.0, 500.0))  # equal is not heavier
  assert not passes(frozen, tail(80.3, 400.0))  # heavier at the median draw only
  assert not passes(frozen, tail(79.0, 501.0))  # heavier at the 95th-percentile draw only
  assert not passes(frozen, tail(81.0, 600.0))


def test_prior_gate_tail_is_each_draw_s_q99_at_two_draws(prior_script):
  # 20 draws of 201 men: draw d holds d * (0, 0.005, ..., 1), so its 99th percentile is 0.99 d.
  y = np.arange(1, 21, dtype=np.float64)[:, None] * np.linspace(0.0, 1.0, 201)[None, :]
  tail = prior_script.tail(y)
  assert tail.median == pytest.approx(0.99 * 10.5)  # the median of d = 1, ..., 20
  assert tail.p95 == pytest.approx(0.99 * 19.05)  # linear: 95% of the way from d = 1 to d = 20


def test_prior_gate_earnings_mask_zeros_and_keep_overflow_on_top(prior_script):
  positive = np.array([[1.0, 0.0, 1.0, 0.0]], dtype=np.float32)
  amount = np.array([[2.5, 7.0, np.inf, np.inf]], dtype=np.float32)
  y = prior_script.earnings(positive, amount)
  assert y.dtype == np.float64
  assert y.tolist() == [[2.5, 0.0, prior_script.OVERFLOW, 0.0]]


def test_prior_gate_formats_dollars(prior_script):
  assert prior_script.dollars(79.9198627471923) == '\\$79,900'
  assert prior_script.dollars(81.2666735839843) == '\\$81,300'
  assert prior_script.dollars(412.51135919189176) == '\\$413,000'
  assert prior_script.dollars(563.6802960205064) == '\\$564,000'
  assert prior_script.gap(74.4905942535399, 74.78985374450667) == '\\$300'
  assert prior_script.gap(81.2666735839843, 79.9198627471923) == '−\\$1,300'


def _prior_rows(prior_script):
  tail, row = prior_script.Tail, prior_script.SeedRow
  return [
    row(20261206, tail(81.0, 560.0), tail(80.0, 410.0)),
    row(1, tail(76.0, 480.0), tail(75.0, 400.0)),
    row(3, tail(74.49, 498.0), tail(74.79, 380.0)),
    row(4, tail(78.0, 480.0), tail(77.0, 490.0)),
  ]


def test_prior_gate_reading_names_each_miss(prior_script):
  assert prior_script.reading(_prior_rows(prior_script)) == (
    'On R, the gate passes at the pinned seed 20261206. It passes at seed 1. At seed 3 it fails: '
    'the unequal-variance tail is higher by \\$300 in the median draw. At seed 4 it fails: the '
    'unequal-variance tail is higher by \\$10,000 in the 95th-percentile draw. (*estimate*s, '
    '*exploratory*.)'
  )


def test_prior_gate_render_states_the_gate_and_the_priors(prior_script):
  text = prior_script.render(_prior_rows(prior_script), 'abc1234', 15992, written='2026-12-08')
  lines = text.splitlines()
  assert lines[0].endswith('(after G5, *exploratory*)')
  flat = ' '.join(text.split())
  assert 'Run from git HEAD `abc1234`' in flat
  assert 'Gate (plan 5, D3): "no heavier predictive tail than the frozen two-part prior"' in flat
  assert 'Normal(log 0.4941, 0.5)' in flat and 'each slope ~ Normal(0, 0.05)' in flat
  assert 'sigma HalfNormal(0.7326)' in flat
  assert 'Seeds: 20261206, 1, 2, 3 and 4.' in flat
  assert 'its 15,992 retained comparison men' in flat
  assert (
    '| 3 | \\$74,500 | \\$74,800 | \\$300 | \\$498,000 | \\$380,000 | −\\$118,000 | fails |'
    in lines
  )
  assert prior_script.reading(_prior_rows(prior_script)) in lines


def test_prior_gate_refuses_a_frame_with_re78(prior_script, monkeypatch):
  frame = pl.DataFrame({'group': ['comparison'], 're78': [1.0]})
  monkeypatch.setattr(prior_script, 'covariate_frame', lambda spec, root: frame)
  with pytest.raises(AssertionError, match='re78'):
    prior_script.comparison_basis()


def _prior_main_setup(prior_script, monkeypatch, tmp_path, *, log_grows=False):
  log = tmp_path / nsw.ACCESS_LOG
  log.parent.mkdir(parents=True)
  log.write_text('| header |\n')
  output = tmp_path / 'a5_het_prior.md'
  calls = []

  def basis():
    calls.append('basis')
    return np.zeros((7, 3))

  def rows(phi_c):
    if log_grows:
      log.write_text('| header |\n| a load |\n')
    return _prior_rows(prior_script)

  def git(*args):
    calls.append(('git', *args))
    return 'abc1234'

  monkeypatch.setattr(prior_script, 'ROOT', tmp_path)
  monkeypatch.setattr(prior_script, 'OUTPUT', output)
  monkeypatch.setattr(prior_script, 'comparison_basis', basis)
  monkeypatch.setattr(prior_script, 'gate_rows', rows)
  monkeypatch.setattr(prior_script, '_git', git)
  return output, calls


def test_prior_gate_main_writes_after_its_checks(prior_script, monkeypatch, tmp_path):
  output, calls = _prior_main_setup(prior_script, monkeypatch, tmp_path)
  day = type('Day', (), {'today': staticmethod(lambda: datetime.date(2026, 12, 8))})
  monkeypatch.setattr(prior_script, 'date', day)
  prior_script.main()
  assert calls == ['basis', ('git', 'rev-parse', 'HEAD')]
  # The whole rendered text, with the head, the 7 comparison men of the basis and the run day.
  expected = prior_script.render(_prior_rows(prior_script), 'abc1234', 7, written='2026-12-08')
  assert output.read_text() == expected
  assert 'its 7 retained comparison men' in expected and 'on 2026-12-08.' in expected


def test_prior_gate_main_refuses_a_changed_access_log(prior_script, monkeypatch, tmp_path):
  output, _ = _prior_main_setup(prior_script, monkeypatch, tmp_path, log_grows=True)
  with pytest.raises(AssertionError, match='reads no outcome'):
    prior_script.main()
  assert not output.exists()


def test_prior_gate_main_refuses_x64(prior_script, monkeypatch, tmp_path):
  output, calls = _prior_main_setup(prior_script, monkeypatch, tmp_path)
  config = type('Config', (), {'jax_enable_x64': True})()
  monkeypatch.setattr(prior_script, 'jax', type('Jax', (), {'config': config})())
  with pytest.raises(AssertionError, match='x64'):
    prior_script.main()
  assert calls == [] and not output.exists()


_REAL_LOADTXT = np.loadtxt  # bound at import, before the conftest guard replaces it


def _covariate_loadtxt(fname, *args, **kwargs):
  """As in test_region_frames: a real raw file is read only through `usecols` without re78."""
  real_raw = nsw.REPO_ROOT / nsw.RAW_DIR
  if isinstance(fname, str | os.PathLike) and Path(fname).resolve().is_relative_to(real_raw):
    usecols = kwargs.get('usecols')
    if usecols is None or 9 in list(usecols) or -1 in list(usecols):
      raise RuntimeError(f'a test tried to read the outcome column of {Path(fname).name}')
  return _REAL_LOADTXT(fname, *args, **kwargs)


def test_prior_gate_reproduces_the_quoted_figures(prior_script, monkeypatch):
  # Covariates only: the real raw files are read through usecols that leave out re78 (column 9).
  monkeypatch.setattr(np, 'loadtxt', _covariate_loadtxt)
  # The figures of plan 5 D3, `a5_both.md`, REPORT.md and DEVIATIONS.md were drawn with x64 off.
  assert not jax.config.jax_enable_x64
  rows = prior_script.gate_rows(prior_script.comparison_basis())
  lines = prior_script.table_rows(rows)
  assert lines[0].startswith(
    '| 20261206 (pinned) | \\$81,300 | \\$79,900 | −\\$1,300 | \\$564,000 | \\$413,000 |'
  )
  assert [row.seed for row in rows] == [20261206, 1, 2, 3, 4]
  assert [prior_script.passes(row.frozen, row.het) for row in rows] == [1, 1, 1, 0, 1]
  assert prior_script.gap(rows[3].frozen.median, rows[3].het.median) == '\\$300'
  assert rows[3].het.p95 <= rows[3].frozen.p95  # seed 3 misses at the median draw only
  committed = (RESULTS / 'a5_het_prior.md').read_text().splitlines()
  assert [line for line in committed if line.startswith(('| 2', '| 1', '| 3', '| 4'))] == lines
  assert prior_script.reading(rows) in committed
