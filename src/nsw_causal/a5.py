"""Arm A5: posterior standardization in NumPyro (spec §7.4): the model, its fit and its checks.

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

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, Predictive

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


@dataclass(frozen=True)
class A5Fit:
  """A fitted A5 model.

  - `control_mean_draws`: equal-weight posterior draws of the mean of E[Y(0) | X] over the treated
    men, `phi_t.mean(0) @ coef` per draw, in $1,000s.
  - `idata`: ArviZ 1.x DataTree of the posterior and sample stats.
  - `diagnostics`: `max_rhat`, `min_bulk_ess` and `n_divergences`, over the model parameters.
  - `coef_draws`: (draws, p) raw-basis coefficients, chains stacked, intercept first.
  - `sigma_draws`: (draws,) residual standard deviations.
  - `mu_t_draws`: (draws, n_t) mean of E[Y(0) | X] for each treated man, `phi_t @ coef`.
  - `seed`: the seed passed to `fit_a5`.

  Spec §7.4 intervals for E[Y(0) | S = 1] come from `a5_control_mean`. `control_mean_draws`
  conditions on the treated men's covariates and omits their sampling uncertainty.
  """

  control_mean_draws: np.ndarray
  idata: object
  diagnostics: dict
  coef_draws: np.ndarray
  sigma_draws: np.ndarray
  mu_t_draws: np.ndarray
  seed: int


def _diagnostics(idata) -> dict:
  """Max R-hat, min bulk ESS and divergence count (ArviZ 1.x `rhat`, `ess`, DataTree)."""
  names = ['intercept', 'beta', 'sigma']
  rhat = az.rhat(idata, var_names=names)
  ess = az.ess(idata, var_names=names, method='bulk')
  return {
    'max_rhat': float(max(float(rhat[name].max()) for name in names)),
    'min_bulk_ess': float(min(float(ess[name].min()) for name in names)),
    'n_divergences': int(idata['sample_stats']['diverging'].sum()),
  }


def fit_a5(
  phi_t: np.ndarray,
  phi_c: np.ndarray,
  y_c: np.ndarray,
  priors: A5Priors,
  seed: int,
  num_warmup: int = 1000,
  num_samples: int = 1000,
  num_chains: int = 4,
) -> A5Fit:
  """Fit A5 to the comparison men and standardize over the treated men's basis `phi_t`.

  Chains run one after another, so the fit is the same on any machine. The treated men's mean
  uses `phi @ coef`, which does not depend on any basis's own spread.
  """
  mcmc = MCMC(
    NUTS(a5_linear_model),
    num_warmup=num_warmup,
    num_samples=num_samples,
    num_chains=num_chains,
    chain_method='sequential',
    progress_bar=False,
  )
  mcmc.run(jax.random.key(seed), jnp.asarray(phi_c), jnp.asarray(y_c), priors)
  idata = az.from_numpyro(mcmc)
  samples = mcmc.get_samples()
  coef = np.asarray(samples['coef'], dtype=np.float64)
  mu_t = coef @ np.asarray(phi_t, dtype=np.float64).T
  return A5Fit(
    control_mean_draws=mu_t.mean(axis=1),
    idata=idata,
    diagnostics=_diagnostics(idata),
    coef_draws=coef,
    sigma_draws=np.asarray(samples['sigma'], dtype=np.float64),
    mu_t_draws=mu_t,
    seed=seed,
  )


def a5_control_mean(fit: A5Fit, n_t: int, seed: int) -> np.ndarray:
  """Posterior draws of E[Y(0) | S = 1] by Bayesian bootstrap over the treated men (spec §7.4).

  Each posterior draw gets its own Dirichlet(1, ..., 1) weights over the `n_t` treated men.
  """
  n_draws, n_fit = fit.mu_t_draws.shape
  if n_t != n_fit:
    raise ValueError(f'n_t={n_t} does not match the {n_fit} treated men the fit used')
  weights = np.random.default_rng(seed).dirichlet(np.ones(n_t), size=n_draws)
  return np.einsum('dn,dn->d', weights, fit.mu_t_draws)


def predictive_check(
  fit: A5Fit, phi_c_near: np.ndarray, y_c_near: np.ndarray, seed: int = 0
) -> dict:
  """Posterior predictive share of zeros and 0.9 / 0.99 quantiles against the observed values.

  The Normal model puts no mass on exact zeros, so the predicted share is the share of predicted
  outcomes at or below zero, averaged over draws. Predicted quantiles are averaged over draws.
  `phi_c_near` is on the raw basis, so `coef` applies directly. Pre-freeze, use simulated
  outcomes only.
  """
  y_obs = np.asarray(y_c_near, dtype=np.float64)
  mean = fit.coef_draws @ np.asarray(phi_c_near, dtype=np.float64).T
  noise = np.random.default_rng(seed).standard_normal(mean.shape)
  y_rep = mean + fit.sigma_draws[:, None] * noise
  q90, q99 = np.quantile(y_rep, [0.9, 0.99], axis=1)
  return {
    'seed': seed,
    'observed_share_zero': float(np.mean(y_obs == 0.0)),
    'predicted_share_zero': float(np.mean(y_rep <= 0.0)),
    'observed_q90': float(np.quantile(y_obs, 0.9)),
    'observed_q99': float(np.quantile(y_obs, 0.99)),
    'predicted_q90': float(q90.mean()),
    'predicted_q99': float(q99.mean()),
  }
