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

The second model (plan Task 18, spec §7.4) is `a5_two_part_model`: a logit model for any
earnings (Y > 0) and a log-normal model for the amount when positive. It follows the same scaling
rule, part by part (`logit_coef`, `amount_coef`). `A5_SWITCH_RULE` and `switch_to_two_part` decide,
from the Normal baseline's fit, whether the analysis switches to it.

`jax_enable_x64` stays off, as in every module (spec §4).
"""

import math
from dataclasses import dataclass

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.handlers import mask
from numpyro.infer import MCMC, NUTS, Predictive
from scipy.special import expit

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


# Logit part of the two-part model. The linear priors carry no scale for log-odds, so these are
# fixed weakly informative scales. Intercept: 95% of the prior mass on shares of positive earnings
# from about 0.7% to 99.3% at the comparison mean of phi. Coefficients: an odds ratio between
# about 0.14 and 7 per standard deviation of a basis term.
LOGIT_INTERCEPT_SCALE = 2.5
LOGIT_BETA_SCALE = 1.0


@dataclass(frozen=True)
class TwoPartPriors:
  """Priors of the two-part model, the same families as `A5Priors`.

  - logit part, the log-odds of Y > 0: intercept ~ Normal(logit_intercept_loc,
    logit_intercept_scale) at the comparison mean of phi; each coefficient ~ Normal(0,
    logit_beta_scale) per standard deviation of its basis term among comparison men.
  - amount part, log of earnings in $1,000s when Y > 0: intercept ~ Normal(amount_intercept_loc,
    amount_intercept_scale); each coefficient ~ Normal(0, amount_beta_scale) per standard
    deviation; residual SD of the log amount ~ HalfNormal(amount_sigma_scale).
  """

  logit_intercept_loc: float
  logit_intercept_scale: float
  logit_beta_scale: float
  amount_intercept_loc: float
  amount_intercept_scale: float
  amount_beta_scale: float
  amount_sigma_scale: float


def two_part_priors(priors: A5Priors) -> TwoPartPriors:
  """Carry the linear model's priors to the two-part model's scales.

  Amount part: the delta method at the linear prior's center m_a, d log y = dy / m_a. The
  intercept is centered at log m_a, and each $1,000s scale s becomes s / m_a on the log scale.
  With P1b (m_a = 13.65, s_a = 9, s_beta = 2.5, s_sigma = 10) this gives intercept
  Normal(2.61, 0.66), coefficients Normal(0, 0.18) and sigma HalfNormal(0.73).

  Logit part: `LOGIT_INTERCEPT_SCALE` and `LOGIT_BETA_SCALE`, with the intercept centered at 0
  (even odds).
  """
  m = priors.intercept_loc
  return TwoPartPriors(
    logit_intercept_loc=0.0,
    logit_intercept_scale=LOGIT_INTERCEPT_SCALE,
    logit_beta_scale=LOGIT_BETA_SCALE,
    amount_intercept_loc=math.log(m),
    amount_intercept_scale=priors.intercept_scale / m,
    amount_beta_scale=priors.beta_scale / m,
    amount_sigma_scale=priors.sigma_scale / m,
  )


def _linear_part(
  name: str, z: jnp.ndarray, center: jnp.ndarray, scale: jnp.ndarray, loc: float, scales
) -> jnp.ndarray:
  """Intercept and slopes on the standardized basis `z`, plus `<name>_coef` on the raw basis.

  `scales` is (intercept scale, coefficient scale). Returns the linear predictor at `z`.
  """
  intercept_scale, beta_scale = scales
  intercept = numpyro.sample(f'{name}_intercept', dist.Normal(loc, intercept_scale))
  beta = numpyro.sample(
    f'{name}_beta', dist.Normal(0.0, beta_scale).expand([z.shape[1]]).to_event(1)
  )
  slopes = beta / scale
  numpyro.deterministic(
    f'{name}_coef', jnp.concatenate([(intercept - center @ slopes)[None], slopes])
  )
  return intercept + z @ beta


def a5_two_part_model(
  phi_c: jnp.ndarray,
  y_c: jnp.ndarray | None,
  priors: A5Priors | TwoPartPriors,
  *,
  scaling: tuple[jnp.ndarray, jnp.ndarray] | None = None,
) -> None:
  """Two-part model: logit for any earnings, log-normal for the amount when positive (spec §7.4).

  P(Y > 0 | X) = expit(phi @ logit_coef). Given Y > 0, log Y ~ Normal(phi @ amount_coef,
  amount_sigma), Y in $1,000s. Both parts use A1's basis and the one fit-time scaling of
  `basis_scaling(phi_c)`, as `a5_linear_model` does. The amount part's likelihood counts only the
  rows with Y > 0 (a mask, so the shapes stay fixed under JIT).

  `priors` is an `A5Priors`, carried over by `two_part_priors`, or a `TwoPartPriors`. Pass
  `y_c=None` to draw outcomes: sites `positive`, `amount` and `y = positive * amount`.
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
  sigma = numpyro.sample('amount_sigma', dist.HalfNormal(tp.amount_sigma_scale))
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
  - `coef_draws`: (draws, p) raw-basis coefficients, chains stacked, intercept first. For the
    two-part model, those of the log amount's mean.
  - `sigma_draws`: (draws,) residual standard deviations: of Y in $1,000s for the linear model, of
    log Y for the two-part model.
  - `mu_t_draws`: (draws, n_t) mean of E[Y(0) | X] for each treated man. Linear model:
    `phi_t @ coef`. Two-part model: expit(phi_t @ logit_coef) * exp(phi_t @ coef + sigma^2 / 2).
  - `seed`: the seed passed to `fit_a5`.
  - `model`: `'linear'` or `'two_part'`, the model `fit_a5` fit.
  - `logit_coef_draws`: (draws, p) raw-basis coefficients of the log-odds of Y > 0 for the
    two-part model, None for the linear model.

  Spec §7.4 intervals for E[Y(0) | S = 1] come from `a5_control_mean`, for either model.
  `control_mean_draws` conditions on the treated men's covariates and omits their sampling
  uncertainty.
  """

  control_mean_draws: np.ndarray
  idata: object
  diagnostics: dict
  coef_draws: np.ndarray
  sigma_draws: np.ndarray
  mu_t_draws: np.ndarray
  seed: int
  model: str = 'linear'
  logit_coef_draws: np.ndarray | None = None


# Each model and the parameters its diagnostics cover.
A5_MODELS = {
  'linear': (a5_linear_model, ('intercept', 'beta', 'sigma')),
  'two_part': (
    a5_two_part_model,
    ('logit_intercept', 'logit_beta', 'amount_intercept', 'amount_beta', 'amount_sigma'),
  ),
}


def _diagnostics(idata, names: tuple[str, ...]) -> dict:
  """Max R-hat, min bulk ESS and divergence count (ArviZ 1.x `rhat`, `ess`, DataTree)."""
  names = list(names)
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
  model: str = 'linear',
) -> A5Fit:
  """Fit A5 to the comparison men and standardize over the treated men's basis `phi_t`.

  `model` is `'linear'` (the Normal baseline, `a5_linear_model`) or `'two_part'` (the
  pre-specified alternative, `a5_two_part_model`, which needs earnings >= 0). `priors` is the
  `A5Priors` for either model. Chains run one after another, so the fit is the same on any
  machine. The treated men's means use `phi @ coef` per part, in float64, so they do not depend on
  any basis's own spread.
  """
  if model not in A5_MODELS:
    raise ValueError(f'unknown model {model!r}; expected one of {sorted(A5_MODELS)}')
  if model == 'two_part' and np.any(np.asarray(y_c) < 0.0):
    raise ValueError('the two-part model needs earnings >= 0; y_c has negative values')
  model_fn, parameters = A5_MODELS[model]
  mcmc = MCMC(
    NUTS(model_fn),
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
  phi_t = np.asarray(phi_t, dtype=np.float64)
  if model == 'linear':
    coef, sigma, logit_coef = samples['coef'], samples['sigma'], None
    mu_t = coef @ phi_t.T
  else:
    coef, sigma, logit_coef = samples['amount_coef'], samples['amount_sigma'], samples['logit_coef']
    mu_t = expit(logit_coef @ phi_t.T) * np.exp(coef @ phi_t.T + sigma[:, None] ** 2 / 2)
  return A5Fit(
    control_mean_draws=mu_t.mean(axis=1),
    idata=idata,
    diagnostics=_diagnostics(idata, parameters),
    coef_draws=coef,
    sigma_draws=sigma,
    mu_t_draws=mu_t,
    seed=seed,
    model=model,
    logit_coef_draws=logit_coef,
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


def a5_att(fit: A5Fit, y_t: np.ndarray, seed: int) -> np.ndarray:
  """Posterior draws of the ATT, sum_i w_di (y_i - mu_t,di), with freeze §3.2's interval.

  `y_t` holds the treated men's outcomes in $1,000s, in the order of the `phi_t` the fit used.
  The Dirichlet(1, ..., 1) weights are those `a5_control_mean` draws for the same `seed`, so the
  ATT draws equal the weighted treated mean minus `a5_control_mean(fit, n_t, seed)`, draw by draw.
  """
  n_draws, n_t = fit.mu_t_draws.shape
  y_t = np.asarray(y_t, dtype=np.float64)
  if y_t.shape != (n_t,):
    raise ValueError(f'y_t has shape {y_t.shape}; the fit used {n_t} treated men')
  weights = np.random.default_rng(seed).dirichlet(np.ones(n_t), size=n_draws)
  return np.einsum('dn,dn->d', weights, y_t[None, :] - fit.mu_t_draws)


def _normal_replicates(fit: A5Fit, phi_c_near: np.ndarray, seed: int) -> np.ndarray:
  """(draws, n) replicated outcomes of the Normal model: phi @ coef + sigma * N(0, 1) per draw."""
  if fit.model != 'linear':
    raise ValueError(f'this check needs the linear (Normal) model; the fit is {fit.model!r}')
  mean = fit.coef_draws @ np.asarray(phi_c_near, dtype=np.float64).T
  noise = np.random.default_rng(seed).standard_normal(mean.shape)
  return mean + fit.sigma_draws[:, None] * noise


def predictive_check(
  fit: A5Fit, phi_c_near: np.ndarray, y_c_near: np.ndarray, *, seed: int
) -> dict:
  """Posterior predictive share of zeros and 0.9 / 0.99 quantiles against the observed values.

  The Normal model puts no mass on exact zeros, so the predicted share is the share of predicted
  outcomes at or below zero, averaged over draws. Predicted quantiles are averaged over draws.
  `phi_c_near` is on the raw basis, so `coef` applies directly. The seed has no default:
  DESIGN_FREEZE.md section 6.2 pins one for G4, so the caller passes it by name. Pre-freeze, use
  simulated outcomes only. A check of the Normal model: a two-part fit raises ValueError.
  """
  y_obs = np.asarray(y_c_near, dtype=np.float64)
  y_rep = _normal_replicates(fit, phi_c_near, seed)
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


@dataclass(frozen=True)
class SwitchRule:
  """The pre-specified rule for A5's second model (spec §7.4, plan Task 18; Lowell confirmed it at
  L2).

  Fit the Normal baseline. Among the near-treated comparison men, take the posterior predictive
  distribution of the share of zeros: in each posterior draw, replicate their outcomes and take
  the share at or below zero (the Normal model has no mass at exactly zero). Switch to the
  two-part model when the observed share falls outside the central `level` interval of those
  per-draw shares, the 5% and 95% quantiles for 0.90. The bounds belong to the interval.
  """

  level: float = 0.90
  statistic: str = 'share of zeros among near-treated comparison men'


A5_SWITCH_RULE = SwitchRule()


@dataclass(frozen=True)
class SwitchCheck:
  """The switch rule applied to one Normal fit.

  - `observed_share_zero`: share of the near-treated comparison men with outcome at or below
    zero. Earnings are never negative, so on earnings it is the share of exact zeros.
  - `interval`: (low, high), the central `level` posterior predictive interval of that share.
  - `predicted_share_zero`: the mean of the per-draw shares, as in `predictive_check`.
  - `switch`: True when `observed_share_zero` is below `low` or above `high`.
  """

  observed_share_zero: float
  interval: tuple[float, float]
  predicted_share_zero: float
  switch: bool
  level: float
  n_near: int
  n_draws: int
  seed: int


def switch_to_two_part(
  fit: A5Fit,
  phi_c_near: np.ndarray,
  y_c_near: np.ndarray,
  seed: int,
  rule: SwitchRule = A5_SWITCH_RULE,
) -> SwitchCheck:
  """Apply `rule` to the Normal fit `fit` and the near-treated comparison men.

  `phi_c_near` (raw basis) and `y_c_near` ($1,000s) are the near-treated comparison men; the
  caller selects them. The replicates are those of `predictive_check` for the same `seed`. The
  observed side counts outcomes at or below zero, as the predicted side does, so a simulated
  outcome that can go negative is judged on the same event. A two-part fit raises ValueError.
  Pre-freeze, use simulated outcomes only.
  """
  y_obs = np.asarray(y_c_near, dtype=np.float64)
  shares = np.mean(_normal_replicates(fit, phi_c_near, seed) <= 0.0, axis=1)
  tail = (1.0 - rule.level) / 2.0
  low, high = (float(q) for q in np.quantile(shares, [tail, 1.0 - tail]))
  observed = float(np.mean(y_obs <= 0.0))
  return SwitchCheck(
    observed_share_zero=observed,
    interval=(low, high),
    predicted_share_zero=float(shares.mean()),
    switch=bool(observed < low or observed > high),
    level=rule.level,
    n_near=int(y_obs.size),
    n_draws=int(shares.size),
    seed=seed,
  )
