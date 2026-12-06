"""Arm A5: posterior standardization in NumPyro (spec §7.4). This module holds the model only.

Earnings are in $1,000s (spec §7.2). The model centers and scales the basis columns after the
intercept by the means and standard deviations of the basis it is fit to, so one prior scale fits
every coefficient. The posterior `intercept` and `beta` belong to that fit-time scaling.

To predict on another basis, such as a subset of comparison men or the treated men, do one of:

- pass the fit-time scaling: `a5_linear_model(phi_new, None, priors, scaling=basis_scaling(phi_c))`,
  for example through `Predictive(..., posterior_samples=...)`;
- use `coef`, the same coefficients on the raw basis, intercept first: the mean at any covariates
  is `phi @ coef`.

A call on another basis without `scaling` rescales by that basis's own spread and gives wrong draws.

`jax_enable_x64` stays off, as in every module (spec §4).
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import Predictive

ABOVE_60K = 60.0  # $60,000 in $1,000s
PERCENTILES = (5.0, 50.0, 95.0)

Triple = tuple[float, float, float]


@dataclass(frozen=True)
class A5Priors:
  """Prior settings in $1,000s.

  - intercept ~ Normal(intercept_loc, intercept_scale): mean earnings at the comparison mean of phi.
  - each coefficient ~ Normal(0, beta_scale): change in mean earnings per standard deviation of
    its basis term among comparison men.
  - sigma ~ HalfNormal(sigma_scale): residual standard deviation.
  """

  beta_scale: float
  intercept_loc: float
  intercept_scale: float
  sigma_scale: float


@dataclass(frozen=True)
class PriorPredSummary:
  """Four statistics of each simulated sample, as 5th, 50th and 95th percentiles over draws.

  `q50` and `q99` are the sample's median and 99th percentile, in $1,000s. `share_negative` is
  the share below zero, and `share_above_60k` the share above $60,000.
  """

  share_negative: Triple
  q50: Triple
  q99: Triple
  share_above_60k: Triple
  n_draws: int
  seed: int


def basis_scaling(phi_c) -> tuple[jnp.ndarray, jnp.ndarray]:
  """Center and scale of the basis columns after the intercept, from the comparison men.

  A column with no spread gets scale 1, so it becomes all zeros instead of NaN.
  """
  body = jnp.asarray(phi_c)[:, 1:]
  spread = body.std(axis=0)
  return body.mean(axis=0), jnp.where(spread > 0, spread, 1.0)


def a5_linear_model(
  phi_c: jnp.ndarray,
  y_c: jnp.ndarray | None,
  priors: A5Priors,
  *,
  scaling: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> None:
  """Normal likelihood, mean linear in phi: A1's mean structure (spec §7.4).

  `phi_c` is the basis, intercept first. Pass `y_c=None` to draw outcomes. `scaling` is the
  (center, scale) pair of `basis_scaling`. Leave it None to fit, which computes it from `phi_c`.
  To predict on another basis, pass the pair computed on the fit-time basis.
  """
  center, scale = basis_scaling(phi_c) if scaling is None else map(jnp.asarray, scaling)
  z = (jnp.asarray(phi_c)[:, 1:] - center) / scale
  intercept = numpyro.sample('intercept', dist.Normal(priors.intercept_loc, priors.intercept_scale))
  beta = numpyro.sample(
    'beta', dist.Normal(0.0, priors.beta_scale).expand([z.shape[1]]).to_event(1)
  )
  sigma = numpyro.sample('sigma', dist.HalfNormal(priors.sigma_scale))
  slopes = beta / scale
  numpyro.deterministic('coef', jnp.concatenate([(intercept - center @ slopes)[None], slopes]))
  with numpyro.plate('obs', z.shape[0]):
    numpyro.sample('y', dist.Normal(intercept + z @ beta, sigma), obs=y_c)


def _triple(values: np.ndarray) -> Triple:
  low, mid, high = np.percentile(values, PERCENTILES)
  return float(low), float(mid), float(high)


def prior_predictive(
  phi_c: np.ndarray, priors: A5Priors, n_draws: int, seed: int
) -> PriorPredSummary:
  """Draw `n_draws` samples of comparison outcomes from the prior and summarize them."""
  predictive = Predictive(a5_linear_model, num_samples=n_draws, return_sites=['y'])
  draws = predictive(jax.random.key(seed), jnp.asarray(phi_c), None, priors)['y']
  y = np.asarray(draws, dtype=np.float64)
  q50, q99 = np.quantile(y, [0.5, 0.99], axis=1)
  return PriorPredSummary(
    share_negative=_triple(np.mean(y < 0.0, axis=1)),
    q50=_triple(q50),
    q99=_triple(q99),
    share_above_60k=_triple(np.mean(y > ABOVE_60K, axis=1)),
    n_draws=n_draws,
    seed=seed,
  )
