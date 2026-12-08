"""A5's two-part model with unequal log-scale variance: the retransformation check (plan 5, R17).

The frozen two-part model (`a5.a5_two_part_model`) gives the log amount one residual standard
deviation, so its mean for man i is expit(eta_i) * exp(mu_i + sigma^2 / 2). This module lets that
standard deviation vary with the covariates: log sigma_i = s0 + z_i @ s, on the same standardized
basis z as the logit and amount parts. The mean is then expit(eta_i) * exp(mu_i + sigma_i^2 / 2).
The check asks how much of A5's bias on R the constant-variance retransformation explains. It is
*exploratory*: it runs after G5 and changes no frozen value.

Priors (D3, Lowell, 2026-12-08): s0 ~ Normal(log m, 0.5), with m = 0.494 the median of the frozen
HalfNormal prior on the log amount's SD, and each slope ~ Normal(0, 0.05) per standard deviation
of its basis term among the comparison men. Lowell chose these after the prior predictive check of
plan 5, Task 5 Step 3, whose gate is no heavier predictive tail than the frozen two-part prior.
The first draft, Normal(log 0.58, 0.75) and Normal(0, 0.25) centered at the frozen prior's mean,
and the narrower Normal(log 0.58, 0.5) and Normal(0, 0.05) both had heavier tails. The logit and
amount parts keep the frozen two-part priors. Earnings are in $1,000s. The scaling rule of
`a5.py` holds: to predict on another basis, pass the fit-time `scaling`, or use the raw-basis
`<part>_coef` draws (`log_sigma_coef` among them).

`jax_enable_x64` stays off, as in every module (spec §4).
"""

import math

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.handlers import mask
from numpyro.infer import MCMC, NUTS
from scipy.special import expit
from scipy.stats import halfnorm

from nsw_causal.a5 import (
  A5Fit,
  A5Priors,
  TwoPartPriors,
  _diagnostics,
  _linear_part,
  basis_scaling,
  two_part_priors,
)
from nsw_causal.design import A5_PRIORS

# D3. The intercept is centered at log m, m the median of the frozen prior on the log amount's SD,
# HalfNormal(s) with s = A5_PRIORS.sigma_scale / A5_PRIORS.intercept_loc = 10 / 13.65 = 0.7326
# (`two_part_priors`). The median of HalfNormal(s) is s * Phi^-1(0.75) = 0.7326 * 0.6745 = 0.4941,
# computed here from s without rounding. The intercept scale 0.5 puts 95% of the prior mass on
# sigma at the comparison men's mean of phi from about 0.19 to 1.32. A slope one prior SD from
# zero, 0.05, multiplies sigma by about 1.05 per standard deviation of its basis term.
FROZEN_SIGMA_MEDIAN = float(halfnorm.median(scale=two_part_priors(A5_PRIORS).amount_sigma_scale))
LOG_SIGMA_LOC = math.log(FROZEN_SIGMA_MEDIAN)
LOG_SIGMA_INTERCEPT_SCALE = 0.5
LOG_SIGMA_BETA_SCALE = 0.05

# The parameters the sampler diagnostics cover.
HET_PARAMETERS = (
  'logit_intercept',
  'logit_beta',
  'amount_intercept',
  'amount_beta',
  'log_sigma_intercept',
  'log_sigma_beta',
)


def a5_two_part_het_model(
  phi_c: jnp.ndarray,
  y_c: jnp.ndarray | None,
  priors: A5Priors | TwoPartPriors,
  *,
  scaling: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> None:
  """`a5.a5_two_part_model` with the log amount's SD sigma_i = exp(s0 + z_i @ s) for each man.

  P(Y > 0 | X) = expit(phi @ logit_coef). Given Y > 0, log Y ~ Normal(phi @ amount_coef,
  sigma_i), with log sigma_i = phi @ log_sigma_coef. All three parts use the one fit-time scaling
  of `basis_scaling(phi_c)`. The amount part's likelihood counts only the rows with Y > 0.

  `priors` is an `A5Priors`, carried over by `two_part_priors`, or a `TwoPartPriors`, for the
  logit and amount parts. The variance part takes the D3 priors. Pass `y_c=None` to draw
  outcomes: sites `positive`, `amount` and `y = positive * amount`.
  """
  tp = priors if isinstance(priors, TwoPartPriors) else two_part_priors(priors)
  center, scale = basis_scaling(phi_c) if scaling is None else map(jnp.asarray, scaling)
  z = (jnp.asarray(phi_c)[:, 1:] - center) / scale
  eta = _linear_part(
    'logit',
    z,
    center,
    scale,
    tp.logit_intercept_loc,
    (tp.logit_intercept_scale, tp.logit_beta_scale),
  )
  mu = _linear_part(
    'amount',
    z,
    center,
    scale,
    tp.amount_intercept_loc,
    (tp.amount_intercept_scale, tp.amount_beta_scale),
  )
  log_sigma = _linear_part(
    'log_sigma',
    z,
    center,
    scale,
    LOG_SIGMA_LOC,
    (LOG_SIGMA_INTERCEPT_SCALE, LOG_SIGMA_BETA_SCALE),
  )
  sigma = jnp.exp(log_sigma)
  with numpyro.plate('obs', z.shape[0]):
    if y_c is None:
      positive = numpyro.sample('positive', dist.Bernoulli(logits=eta))
      amount = numpyro.sample('amount', dist.LogNormal(mu, sigma))
      numpyro.deterministic('y', positive * amount)
      return
    y = jnp.asarray(y_c)
    is_positive = y > 0.0
    numpyro.sample('positive', dist.Bernoulli(logits=eta), obs=is_positive.astype(y.dtype))
    with mask(mask=is_positive):
      # The 1.0 stands in for the zeros, whose terms the mask drops.
      numpyro.sample('amount', dist.LogNormal(mu, sigma), obs=jnp.where(is_positive, y, 1.0))


def het_mean(
  logit_coef: np.ndarray, amount_coef: np.ndarray, log_sigma_coef: np.ndarray, phi_t: np.ndarray
) -> np.ndarray:
  """(draws, n_t) means E[Y | X] of the unequal-variance model at each row of `phi_t`.

  expit(phi_t @ logit) * exp(phi_t @ amount + exp(2 * phi_t @ log_sigma) / 2), per draw, in
  float64. Each `*_coef` is (draws, p) on the raw basis, intercept first. With the log-sigma
  slopes at zero and its intercept at log s, it is the frozen two-part mean
  expit(eta) * exp(mu + s^2 / 2).
  """
  phi_t = np.asarray(phi_t, dtype=np.float64)
  eta, mu, log_sigma = (
    np.asarray(coef, dtype=np.float64) @ phi_t.T
    for coef in (logit_coef, amount_coef, log_sigma_coef)
  )
  return expit(eta) * np.exp(mu + np.exp(2.0 * log_sigma) / 2.0)


def fit_a5_het(
  phi_t: np.ndarray,
  phi_c: np.ndarray,
  y_c: np.ndarray,
  priors: A5Priors,
  seed: int,
  num_warmup: int = 1000,
  num_samples: int = 1000,
  num_chains: int = 4,
) -> A5Fit:
  """Fit `a5_two_part_het_model` to the comparison men and standardize over the treated men.

  As `a5.fit_a5`: NUTS with chains run one after another, earnings >= 0 in $1,000s, and the
  treated men's means from the raw-basis coefficients in float64 (`het_mean`). The `A5Fit` has
  `model='two_part_het'`, `coef_draws` and `logit_coef_draws` of the amount and logit parts,
  and `sigma_draws` the SD of the log amount at the comparison men's mean of phi,
  exp(log_sigma_intercept), where z = 0. The variance coefficients `log_sigma_coef` are in
  `idata`. The diagnostics cover `HET_PARAMETERS`.
  """
  if np.any(np.asarray(y_c) < 0.0):
    raise ValueError('the two-part model needs earnings >= 0; y_c has negative values')
  mcmc = MCMC(
    NUTS(a5_two_part_het_model),
    num_warmup=num_warmup,
    num_samples=num_samples,
    num_chains=num_chains,
    chain_method='sequential',
    progress_bar=False,
  )
  mcmc.run(jax.random.key(seed), jnp.asarray(phi_c), jnp.asarray(y_c), priors)
  idata = az.from_numpyro(mcmc)
  samples = {
    name: np.asarray(value, dtype=np.float64) for name, value in mcmc.get_samples().items()
  }
  mu_t = het_mean(samples['logit_coef'], samples['amount_coef'], samples['log_sigma_coef'], phi_t)
  return A5Fit(
    control_mean_draws=mu_t.mean(axis=1),
    idata=idata,
    diagnostics=_diagnostics(idata, HET_PARAMETERS),
    coef_draws=samples['amount_coef'],
    sigma_draws=np.exp(samples['log_sigma_intercept']),
    mu_t_draws=mu_t,
    seed=seed,
    model='two_part_het',
    logit_coef_draws=samples['logit_coef'],
  )
