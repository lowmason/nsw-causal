"""Simulation scenarios of spec §8.1, in the forms Lowell approved at L2.

Source: `reports/nsw/DESIGN_MEMO.md`, "Simulation scenarios". Every coefficient, law and constant
here is an *assumption* of the simulation, copied from the memo. Outcomes are in $1,000s, as in
phi (spec §7.2). The covariate frame keeps earnings in dollars, so every earnings term outside
`phi` (the square roots of (b), `black` x RE74 of (c), RE74 in tau) divides by 1,000 first.

Each replication keeps the real covariate rows and draws membership S and the potential outcomes
anew. The draws read only the ten covariates: the loader's `s`, `a`, `sample` and `row` columns
are never used. Each scenario is one `Scenario` in `SCENARIOS`; a shocked RE75 travels in
`SimData.re75_obs`, and a ceiling on the comparison record travels in `SimData.y_obs_c`.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import numpy as np
import polars as pl
from scipy.optimize import bisect
from scipy.special import expit, logit
from scipy.stats import norm

from nsw_causal.basis import phi
from nsw_causal.design import PHI_TERMS

N_MEMBERS = 445.0  # the intercept rule's target: the 445 NSW men of the design frame
EARNINGS_SCALE = 1000.0

# The memo's phi: the intercept and all 14 terms, whatever `CONFIG.phi_terms` keeps for the arms.
DGP_TERMS: tuple[str, ...] = PHI_TERMS

# Scenario (a). Y(0) mean in $1,000s; membership log-odds. Unlisted terms are 0.
BETA: dict[str, float] = {
  'intercept': 1.0,
  'age': 0.15,
  'age2': -0.002,
  'educ': 0.25,
  'black': -1.0,
  'hisp': -0.5,
  'married': 1.0,
  'nodegree': -0.5,
  're74': 0.30,
  're75': 0.50,
}
GAMMA: dict[str, float] = {  # the intercept alpha comes from the intercept rule
  'age': -0.05,
  'educ': -0.15,
  'black': 2.5,
  'hisp': 1.0,
  'married': -1.0,
  'nodegree': 0.5,
  're74': -0.10,
  're75': -0.10,
  'u74': 0.5,
  'u75': 0.5,
}
SIGMA = 5.0  # residual SD of Y(0), $1,000s

# The effect, every scenario: tau(X) = 1.0 + 1.0 nodegree + 0.5 black - 0.03 RE74 ($1,000s).
TAU: dict[str, float] = {'intercept': 1.0, 'nodegree': 1.0, 'black': 0.5, 're74': -0.03}

# Scenario (b): a hurdle on psi(X), earnings in $1,000s under the square roots.
PSI_TERMS: tuple[str, ...] = (
  'intercept',
  'age',
  'educ',
  'black',
  'hisp',
  'married',
  'nodegree',
  'sqrt_re74',
  'sqrt_re75',
  'u74',
  'u75',
)
THETA: dict[str, float] = {  # probit for Y(0) > 0
  'intercept': -0.3,
  'age': 0.01,
  'educ': 0.05,
  'black': -0.2,
  'married': 0.2,
  'nodegree': -0.1,
  'sqrt_re74': 0.10,
  'sqrt_re75': 0.20,
  'u74': -0.2,
  'u75': -0.3,
}
OMEGA: dict[str, float] = {  # mean of the log amount
  'intercept': 0.5,
  'age': 0.01,
  'educ': 0.04,
  'black': -0.1,
  'hisp': -0.05,
  'married': 0.1,
  'nodegree': -0.05,
  'sqrt_re74': 0.10,
  'sqrt_re75': 0.20,
}
SIGMA_V = 0.8  # SD of the log amount

# Scenario (c): two membership terms outside phi.
BLACK_RE74 = 0.10  # x black x RE74 ($1,000s)
AGE_U75 = -0.05  # x (age - AGE_CENTER) x u75
AGE_CENTER = 25.0

# Scenario (g): a transitory shock to RE75 ($1,000s) that raises the log-odds of membership.
SHOCK_MEAN = 2.0  # xi ~ Exponential, mean $2,000
SHOCK_LOGIT = 0.5  # log-odds of membership per $1,000 of drop

# Scenario (e): U ~ N(0, 1), independent of X, for each man in each replication.
U_OUTCOME = 2.0  # $1,000s of Y(0) per SD of U
U_LOGIT = 1.0  # log-odds of membership per SD of U


# Scenario (d): Kang-Schafer style. D(X) is (a)'s intercept, age, age2, educ, black, hisp, married
# and nodegree, with (a)'s coefficients. Earnings in the logs are in $1,000s.
D_TERMS: tuple[str, ...] = ('age', 'age2', 'educ', 'black', 'hisp', 'married', 'nodegree')
LOG_RE74_Y, LOG_RE75_Y, AE_Y = 1.5, 2.5, 0.01  # Y(0)
LOG_RE74_S, LOG_RE75_S, AE_S = -0.4, -0.4, 0.02  # membership log-odds
AE_AGE, AE_EDUC = 30.0, 11.0  # AE = (age - 30)(educ - 11)

# Scenario (f): a comparison man's recorded outcome is min(Y(0), c78), in $1,000s.
CEILING_C78 = 26.2  # 1978 Social Security taxable maximum, $17,700, in 1982 dollars


@dataclass(frozen=True)
class SimData:
  """One replication. Arrays follow the rows of the covariate frame.

  - `s`: bool membership, drawn.
  - `y0`, `y1`: potential outcomes, $1,000s.
  - `y_obs_c`: recorded outcomes of the comparison men (rows with `s` False, in row order).
  - `re75_obs`: the RE75 the analyst sees, in dollars like the frame, when a scenario shocks it
    (scenario g); None otherwise.
  - `truth` (*simulated truth*): `att`, the mean of y1 - y0 over members; `ate_pooled`, the mean
    of y1 - y0 over all rows; `control_mean`, the mean of y0 over members.
  """

  s: np.ndarray
  y0: np.ndarray
  y1: np.ndarray
  y_obs_c: np.ndarray
  re75_obs: np.ndarray | None
  truth: dict


@dataclass(frozen=True)
class Scenario:
  name: str
  draw: Callable[[pl.DataFrame, np.random.Generator], SimData]


def solve_intercept(eta: np.ndarray, target: float = N_MEMBERS) -> float:
  """The alpha with sum_i expit(alpha + eta_i) = target, by bisection (memo, intercept rule).

  The sum rises with alpha, so the root is unique. At alpha = logit(target / n) - max(eta) - 1,
  every term is below target / n, and at logit(target / n) - min(eta) + 1 every term is above it,
  so the root lies between them.
  """
  eta = np.asarray(eta, dtype=np.float64)
  center = logit(target / eta.size)
  low, high = center - eta.max() - 1.0, center - eta.min() + 1.0
  return float(bisect(lambda a: expit(a + eta).sum() - target, low, high, xtol=1e-12, maxiter=200))


def _vector(coefficients: Mapping[str, float], terms: tuple[str, ...]) -> np.ndarray:
  unknown = set(coefficients).difference(terms)
  if unknown:
    raise ValueError(f'coefficients for unknown terms: {sorted(unknown)}')
  return np.array([coefficients.get(term, 0.0) for term in terms])


def _phi(frame: pl.DataFrame) -> np.ndarray:
  return phi(frame, DGP_TERMS)


def _columns(frame: pl.DataFrame, *names: str) -> np.ndarray:
  """Covariates as float64 columns. Earnings come back in $1,000s."""
  exprs = [
    pl.col(name).cast(pl.Float64).truediv(EARNINGS_SCALE)
    if name in ('re74', 're75')
    else pl.col(name).cast(pl.Float64)
    for name in names
  ]
  return frame.select(exprs).to_numpy().reshape(frame.height, len(names))


def tau(frame: pl.DataFrame) -> np.ndarray:
  """The effect Y(1) - Y(0) of every row: 1.0 + 1.0 nodegree + 0.5 black - 0.03 RE74 ($1,000s)."""
  x = _columns(frame, 'nodegree', 'black', 're74')
  return np.column_stack([np.ones(frame.height), x]) @ _vector(
    TAU, ('intercept', 'nodegree', 'black', 're74')
  )


def _psi(frame: pl.DataFrame) -> np.ndarray:
  x = _columns(frame, 'age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 're75')
  u = _columns(frame, 'u74', 'u75')
  return np.column_stack([np.ones(frame.height), x[:, :6], np.sqrt(x[:, 6:8]), u])


def _members(eta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  """Draw S with logit P(S = 1) = alpha + eta, alpha from the intercept rule on this eta."""
  alpha = solve_intercept(eta)
  return rng.random(eta.size) < expit(alpha + eta)


def _sim_data(
  frame: pl.DataFrame,
  s: np.ndarray,
  y0: np.ndarray,
  y_obs_c: np.ndarray | None = None,
  re75_obs: np.ndarray | None = None,
) -> SimData:
  y1 = y0 + tau(frame)
  effect = y1 - y0
  truth = {
    'att': float(effect[s].mean()),
    'ate_pooled': float(effect.mean()),
    'control_mean': float(y0[s].mean()),
  }
  observed_c = y0[~s] if y_obs_c is None else y_obs_c
  return SimData(s=s, y0=y0, y1=y1, y_obs_c=observed_c, re75_obs=re75_obs, truth=truth)


def _linear_y0(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  return x @ _vector(BETA, ('intercept', *DGP_TERMS)) + rng.normal(0.0, SIGMA, x.shape[0])


def _gamma_index(x: np.ndarray) -> np.ndarray:
  return x @ _vector(GAMMA, ('intercept', *DGP_TERMS))


def _draw_a(frame: pl.DataFrame, rng: np.random.Generator) -> SimData:
  """(a): Y(0) linear in phi plus N(0, 5^2) noise; log-odds linear in phi. S first, then noise."""
  x = _phi(frame)
  s = _members(_gamma_index(x), rng)
  return _sim_data(frame, s, _linear_y0(x, rng))


def _draw_b(frame: pl.DataFrame, rng: np.random.Generator) -> SimData:
  """(b): Y(0) = W exp(V), W ~ Bernoulli(Phi(theta'psi)), V ~ N(omega'psi, 0.8^2). S as (a).

  Draw order: S, then W, then V.
  """
  s = _members(_gamma_index(_phi(frame)), rng)
  psi = _psi(frame)
  works = rng.random(frame.height) < norm.cdf(psi @ _vector(THETA, PSI_TERMS))
  amount = np.exp(rng.normal(psi @ _vector(OMEGA, PSI_TERMS), SIGMA_V))
  return _sim_data(frame, s, np.where(works, amount, 0.0))


def _draw_c(frame: pl.DataFrame, rng: np.random.Generator) -> SimData:
  """(c): Y(0) as (a). Log-odds add 0.10 black x RE74 - 0.05 (age - 25) u75. S, then noise."""
  x = _phi(frame)
  age, black, re74, u75 = _columns(frame, 'age', 'black', 're74', 'u75').T
  extra = BLACK_RE74 * black * re74 + AGE_U75 * (age - AGE_CENTER) * u75
  s = _members(_gamma_index(x) + extra, rng)
  return _sim_data(frame, s, _linear_y0(x, rng))


def _draw_e(frame: pl.DataFrame, rng: np.random.Generator) -> SimData:
  """(e): U ~ N(0, 1) enters Y(0) with 2.0 and the log-odds with 1.0.

  Draw order: U, then S (alpha solved after U), then the noise of Y(0).
  """
  x = _phi(frame)
  u = rng.standard_normal(frame.height)
  s = _members(_gamma_index(x) + U_LOGIT * u, rng)
  return _sim_data(frame, s, _linear_y0(x, rng) + U_OUTCOME * u)


def _draw_g(frame: pl.DataFrame, rng: np.random.Generator) -> SimData:
  """(g): a transitory shock xi ~ Exponential(mean 2.0, $1,000s) to RE75, gone by 1978.

  RE75 shocked = max(0, RE75 - xi), drop d = min(xi, RE75). Y(0) is (a)'s form on the unshocked
  covariates. Log-odds are (a)'s plus 0.5 d. The analyst sees only the shocked RE75, which
  travels in `re75_obs` (dollars). Draw order: xi, then S (alpha solved after xi), then noise.
  """
  x = _phi(frame)
  re75 = _columns(frame, 're75')[:, 0]
  xi = rng.exponential(SHOCK_MEAN, frame.height)
  drop = np.minimum(xi, re75)
  s = _members(_gamma_index(x) + SHOCK_LOGIT * drop, rng)
  return _sim_data(frame, s, _linear_y0(x, rng), re75_obs=(re75 - drop) * EARNINGS_SCALE)


def _restrict(coefficients: Mapping[str, float], terms: tuple[str, ...]) -> np.ndarray:
  """The coefficients of (a) on `terms` only: (d) keeps (a)'s values for D(X) and drops the rest."""
  return _vector({term: value for term, value in coefficients.items() if term in terms}, terms)


def _d_parts(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """D(X) with its intercept, then (log(1 + RE74), log(1 + RE75), AE) and (u74, u75)."""
  age, educ, re74, re75, u74, u75 = _columns(frame, 'age', 'educ', 're74', 're75', 'u74', 'u75').T
  extras = np.column_stack([np.log1p(re74), np.log1p(re75), (age - AE_AGE) * (educ - AE_EDUC)])
  return phi(frame, D_TERMS), extras, np.column_stack([u74, u75])


def _draw_d(frame: pl.DataFrame, rng: np.random.Generator) -> SimData:
  """(d): both true models linear in log(1 + RE74), log(1 + RE75) and AE, not in phi's terms.

  Y(0) = beta_D' D + 1.5 log(1 + RE74) + 2.5 log(1 + RE75) + 0.01 AE + N(0, 5^2). Log-odds are
  alpha + gamma_D' D + 0.5 u74 + 0.5 u75 - 0.4 log(1 + RE74) - 0.4 log(1 + RE75) + 0.02 AE.
  Draw order: S, then noise.
  """
  d, extras, u = _d_parts(frame)
  d_terms = ('intercept', *D_TERMS)
  eta = (
    d @ _restrict(GAMMA, d_terms)
    + u @ np.array([GAMMA['u74'], GAMMA['u75']])
    + extras @ np.array([LOG_RE74_S, LOG_RE75_S, AE_S])
  )
  s = _members(eta, rng)
  mean = d @ _restrict(BETA, d_terms) + extras @ np.array([LOG_RE74_Y, LOG_RE75_Y, AE_Y])
  return _sim_data(frame, s, mean + rng.normal(0.0, SIGMA, frame.height))


def _draw_f(frame: pl.DataFrame, rng: np.random.Generator) -> SimData:
  """(f): (a), but a comparison man's recorded outcome is min(Y(0), c78). Members are not capped.

  The truth stays the ATT of the uncapped Y(1) - Y(0): `_sim_data` computes it from y0 and y1.
  """
  data = _draw_a(frame, rng)
  return replace(data, y_obs_c=np.minimum(data.y0[~data.s], CEILING_C78))


SCENARIOS: dict[str, Scenario] = {
  'a': Scenario('a', _draw_a),
  'b': Scenario('b', _draw_b),
  'c': Scenario('c', _draw_c),
  'd': Scenario('d', _draw_d),
  'e': Scenario('e', _draw_e),
  'f': Scenario('f', _draw_f),
  'g': Scenario('g', _draw_g),
}

# Figures the memo states for the 16,437 real rows (*estimate*s from covariates only).
MEMO_FIGURES: dict[str, float] = {
  'alpha of the (a) law': -0.768,
  'expected ATT under the (a) law': 2.06,
  'mean tau over all rows': 0.95,
  'smallest tau': 0.22,
  'largest tau': 2.5,
  '(b) zero share of Y(0), CPS-1 rows': 0.095,
  '(b) zero share of Y(0), real NSW rows': 0.47,
  '(b) zero share of Y(0), expected (a) members': 0.47,
  'expected (a) members from real NSW rows': 170.0,
  'largest (a) membership probability': 0.81,
  'Kish ESS of the (a) probabilities': 1300.0,
}


def memo_checks(frame: pl.DataFrame, nsw_rows: np.ndarray) -> pl.DataFrame:
  """The memo's covariate-only figures, recomputed from this module's forms (no outcomes).

  `nsw_rows` marks the real NSW rows. It splits the (b) zero shares and is never used by a draw.
  Expected values weight each row by its (a) membership probability.
  """
  nsw = np.asarray(nsw_rows, dtype=bool)
  eta = _gamma_index(_phi(frame))
  p = expit(solve_intercept(eta) + eta)
  effect = tau(frame)
  zero = 1.0 - norm.cdf(_psi(frame) @ _vector(THETA, PSI_TERMS))
  values = [
    solve_intercept(eta),
    p @ effect / p.sum(),
    effect.mean(),
    effect.min(),
    effect.max(),
    zero[~nsw].mean(),
    zero[nsw].mean(),
    p @ zero / p.sum(),
    p[nsw].sum(),
    p.max(),
    p.sum() ** 2 / np.sum(p**2),
  ]
  return pl.DataFrame(
    {
      'figure': list(MEMO_FIGURES),
      'simulator': [float(v) for v in values],
      'memo': list(MEMO_FIGURES.values()),
    }
  )
