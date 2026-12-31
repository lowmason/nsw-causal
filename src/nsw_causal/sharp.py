"""Sharp bounds of Dorn and Guo for the A2 control mean (R19; plan 6, Task 5).

Dorn and Guo (2023), read in full as arXiv v3 (`specs/nsw-refrences.md`, the Dorn and Guo entry,
parts (a) to (c)). Their correction (part (d), read on 2026-12-31) changes no formula used here.

The frozen bounds (`sensitivity.msm_bounds`) let each comparison man's A2 odds o_j move by a
factor h_j in [1/Lambda, Lambda]. The sharp bounds keep that box and add the two sample balance
moments of eq. (33) (Appendix A.2, page 21) as constraints:

  nu- = min sum(o h y) / sum(o)  subject to  sum(o h) = sum(o), sum(o h q-) = sum(o q-)
  nu+ = max sum(o h y) / sum(o)  subject to  sum(o h) = sum(o), sum(o h q+) = sum(o q+)

q- and q+ are each man's fitted conditional quantiles of y at tau- = 1/(1 + Lambda) and
tau+ = Lambda/(1 + Lambda). The ATT's upper bound, ybar_t - nu-, uses the (1 - tau)-quantile, and
its lower bound, ybar_t - nu+, uses the tau-quantile, with tau = tau+ (entry part (a)). With the
first constraint the objective is the normalized weighted mean sum(o h y) / sum(o h), so each LP
is linear and is solved directly by HiGHS. The paper's Lemma 1 (for the treated mean) puts the
optimum's cutoff at a refitted quantile line, not at q itself, and its Lemma 3 says that a cutoff
at q gives only a one-sided bound (entry part (a, continued)). So the code never cuts at q.
h = 1 is feasible in both LPs, so nu- <= the A2 mean <= nu+. Both LPs only add constraints to the
frozen box, so the sharp bounds lie inside the frozen ones (the paper states this nesting for the
treated mean as property (iii), section 4.1). At Lambda = 1 the box is {1}, and the sharp bounds
are the frozen ones.

Ties and the point mass at zero (entry part (c)): the LP value is unique even when its h is not,
so men tied at a cutoff need no tie rule. The LP does not give them all 1/Lambda. It is free to
give them intermediate h, as the proof of Lemma 1 (Appendix C.7) does through its subgradient
condition. When h is degenerate, HiGHS's h is taken as is. The paper's sharpness and coverage
results assume a bounded density of y that is positive near both quantiles (Condition 2), and
RE78, with its mass at zero, does not meet it. The Lambda = 1 collapse and the nesting are
algebraic and need no such condition.

The quantile model (entry part (b)) is an unweighted linear quantile regression of y on the
design of A2's propensity model, phi(CONFIG.phi_terms), among the comparison men. It is fitted on
the whole comparison group, with no sample splitting, which the authors recommend even for a
linear fit. In each frozen stratified replicate both models are refit on the drawn comparison men
(D2). tau changes with Lambda, so the models change too, and the sharp interval need not be
monotone in Lambda.

Outcomes are in $1,000s, as everywhere in the estimators.
"""

import math
from concurrent.futures import ProcessPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context

import numpy as np
import polars as pl
import scipy.stats
from scipy.optimize import OptimizeResult, linprog

import nsw_causal.arms as arm_module
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.design import CONFIG
from nsw_causal.lower_bound import BoundTest
from nsw_causal.realdata import bootstrap_groups
from nsw_causal.sensitivity import (
  MIN_REPLICATES,
  MsmReplicates,
  _smallest_lambda,
  collect_replicates,
  msm_bounds,
)

# HiGHS's presolve takes seconds on the one-row LP of an intercept-only fit and only slows the
# others; without it the dual simplex finds the same optima. On the badly scaled phi design of R it
# can stop short of an optimum (HiGHS status 15: 1 or 2 of 8,000 replicate refits on made-up
# outcomes in Task 6's preflight), so `_highs` solves such an LP once more with presolve on.
HIGHS_OPTIONS = {'presolve': False}
RETRY_OPTIONS = {'presolve': True}


@dataclass(frozen=True)
class SharpReplicates:
  """The frozen A2 replicates and what the quantile refits need.

  `rows[i]` holds the drawn comparison positions (in the frame, in draw order) of the replicate
  that gave `reps.odds[i]`, so `basis[rows[i]]` is that replicate's design and `reps.y[i]` its
  outcomes. `basis` is phi(CONFIG.phi_terms) of the whole frame.
  """

  reps: MsmReplicates
  rows: list[np.ndarray]
  basis: np.ndarray

  def __post_init__(self) -> None:
    if len(self.rows) != len(self.reps.odds):
      raise ValueError(f'{len(self.rows)} rows for {len(self.reps.odds)} kept replicates')
    for i, (rows, odds) in enumerate(zip(self.rows, self.reps.odds, strict=True)):
      if np.shape(rows) != np.shape(odds):
        raise ValueError(f'replicate {i}: rows {np.shape(rows)} but odds {np.shape(odds)}')


def _highs(what: str, c: np.ndarray, a_eq: np.ndarray, b_eq: np.ndarray, bounds) -> OptimizeResult:
  """`linprog(method='highs')` with `HIGHS_OPTIONS`, retried once with presolve on.

  When the first solve is optimal (status 0), its result is returned as is, so every LP that
  solves with presolve off gives the same result as before the retry existed. Otherwise the same
  LP is solved once more with `RETRY_OPTIONS`, and that result is returned if it is optimal.
  Raises `RuntimeError` ('the {what} LP failed: ' and HiGHS's message, which names its status)
  when the retry is not optimal either.
  """
  res = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method='highs', options=HIGHS_OPTIONS)
  if res.status != 0:
    res = linprog(c, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method='highs', options=RETRY_OPTIONS)
  if res.status != 0:
    raise RuntimeError(f'the {what} LP failed: {res.message}')
  return res


def _taus(lam: float) -> tuple[float, float]:
  """(tau-, tau+) = (1/(1 + lam), lam/(1 + lam))."""
  return 1.0 / (1.0 + lam), lam / (1.0 + lam)


def linear_quantile(
  x: np.ndarray, y: np.ndarray, tau: float, count: np.ndarray | None = None
) -> np.ndarray:
  """Coefficients b of the linear tau-quantile regression of y on the columns of x.

  b minimizes sum(count * rho_tau(y - x b)), with rho_tau(r) = r (tau - 1{r < 0}), so `count`
  rows of weight 1 equal one row of weight `count` and a replicate can fit on its unique rows.
  x carries its own intercept column. The fit is not odds-weighted. The LP is solved exactly by
  HiGHS in its dual form: max y'd subject to x'd = 0 and (tau - 1) count <= d <= tau count, whose
  equality multipliers are -b. When the fit has several optima, HiGHS's answer is taken as is.
  A solve that is not optimal is retried once with presolve on (`_highs`). Raises `RuntimeError`
  when HiGHS does not report an optimum on the retry either.
  """
  x = np.asarray(x, dtype=np.float64)
  y = np.asarray(y, dtype=np.float64)
  if not 0.0 < tau < 1.0:
    raise ValueError(f'tau must lie in (0, 1), got {tau}')
  if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.size or y.size == 0:
    raise ValueError(f'x {x.shape} must be 2-d with one row per entry of y {y.shape}')
  weight = np.ones(y.size) if count is None else np.asarray(count, dtype=np.float64)
  if weight.shape != y.shape:
    raise ValueError(f'count {weight.shape} must have the shape of y {y.shape}')
  if not (np.isfinite(weight).all() and (weight > 0.0).all()):
    raise ValueError('count must be positive and finite')
  if not (np.isfinite(x).all() and np.isfinite(y).all()):
    raise ValueError('x and y must be finite')
  bounds = np.column_stack([(tau - 1.0) * weight, tau * weight])
  res = _highs('quantile', -y, x.T, np.zeros(x.shape[1]), bounds)
  return -np.asarray(res.eqlin.marginals, dtype=np.float64)


def _sharp_side(odds: np.ndarray, y: np.ndarray, q: np.ndarray, lam: float, sense: float) -> float:
  """min (sense = 1) or max (sense = -1) of sum(o h y) / sum(o h) over h in [1/lam, lam]^n with
  sum(o h) = sum(o) and sum(o h q) = sum(o q), by HiGHS (`_highs`: a solve that is not optimal
  is retried once with presolve on). The value is read at HiGHS's h, put back in the box, so it
  is the normalized mean at a box-feasible h."""
  w = odds / odds.sum()
  a_eq = np.vstack([w, w * q])
  # The right-hand side is a_eq @ 1, so h = 1 is feasible as HiGHS sums.
  res = _highs('sharp-bound', sense * (w * y), a_eq, a_eq.sum(axis=1), (1.0 / lam, lam))
  wh = w * np.clip(res.x, 1.0 / lam, lam)
  # NumPy's pairwise sums, not BLAS dot products, whose rounding moves with the arrays' memory
  # alignment and so with the worker count.
  return float(np.sum(wh * y) / np.sum(wh))


def sharp_bounds(
  odds: np.ndarray, y: np.ndarray, q_minus: np.ndarray, q_plus: np.ndarray, lam: float
) -> tuple[float, float]:
  """(nu-, nu+): the LPs of eq. (33) on the comparison men (module docstring).

  nu- balances `q_minus`, the fitted tau- = 1/(1 + lam) quantiles, and nu+ balances `q_plus`, the
  fitted tau+ = lam/(1 + lam) quantiles. At lam == 1 it returns `msm_bounds(odds, y, 1.0)`
  exactly and solves nothing. Above 1, each LP value is clipped into the frozen bounds
  `msm_bounds(odds, y, lam)` and to its side of the Lambda = 1 value, so that the solver's
  tolerance can never break the nesting and the order that the algebra guarantees. Raises
  `ValueError` on bad input, as `msm_bounds` does.
  """
  frozen = msm_bounds(odds, y, lam)
  odds = np.asarray(odds, dtype=np.float64)
  y = np.asarray(y, dtype=np.float64)
  quantiles = {'q_minus': q_minus, 'q_plus': q_plus}
  for name, q in quantiles.items():
    q = np.asarray(q, dtype=np.float64)
    if q.shape != odds.shape:
      raise ValueError(f'{name} {q.shape} must have the shape of odds {odds.shape}')
    if not np.isfinite(q).all():
      raise ValueError(f'{name} must be finite')
    quantiles[name] = q
  if lam == 1.0:
    return frozen
  one_lo, one_hi = msm_bounds(odds, y, 1.0)
  lo = _sharp_side(odds, y, quantiles['q_minus'], lam, 1.0)
  hi = _sharp_side(odds, y, quantiles['q_plus'], lam, -1.0)
  return max(min(lo, one_lo), frozen[0]), min(max(hi, one_hi), frozen[1])


def sharp_point_bounds(
  odds: np.ndarray, basis_k: np.ndarray, y_k: np.ndarray, lam: float
) -> tuple[float, float]:
  """`sharp_bounds` with both quantile models fitted on the comparison men.

  `basis_k` holds one design row per comparison man (A2's phi(CONFIG.phi_terms) rows), `y_k`
  their outcomes and `odds` their A2 odds. The tau- and tau+ models are `linear_quantile` fits of
  y_k on basis_k, not odds-weighted. At lam == 1 nothing is fitted and the frozen bounds are
  returned.
  """
  frozen = msm_bounds(odds, y_k, lam)
  basis_k = np.asarray(basis_k, dtype=np.float64)
  y_k = np.asarray(y_k, dtype=np.float64)
  if basis_k.ndim != 2 or basis_k.shape[0] != y_k.size:
    raise ValueError(f'basis_k {basis_k.shape} needs one row per comparison man ({y_k.size})')
  if lam == 1.0:
    return frozen
  tau_minus, tau_plus = _taus(lam)
  q_minus = basis_k @ linear_quantile(basis_k, y_k, tau_minus)
  q_plus = basis_k @ linear_quantile(basis_k, y_k, tau_plus)
  return sharp_bounds(odds, y_k, q_minus, q_plus, lam)


def collect_sharp_replicates(
  frame: pl.DataFrame, y: np.ndarray, seed: int, n_boot: int = 2000
) -> SharpReplicates:
  """`collect_replicates(frame, y, seed, n_boot)`, with each kept replicate's drawn comparison
  positions.

  The draws are replayed through `stratified_bootstrap` with the same groups and seed. For each
  kept replicate the A2 refit on the replayed draw must give the odds of `collect_replicates`
  bit for bit; otherwise `RuntimeError`. The basis is phi(CONFIG.phi_terms) of the frame.
  """
  reps = collect_replicates(frame, y, seed, n_boot)
  y = np.asarray(y, dtype=np.float64)
  draws: list[tuple[np.ndarray, np.ndarray]] = []

  def record(draw: dict[str, np.ndarray]) -> dict[str, float]:
    draws.append((np.asarray(draw['treated']), np.asarray(draw['comparison'])))
    return {}

  stratified_bootstrap(bootstrap_groups(frame), record, n_boot, seed=seed)
  basis = phi(frame, CONFIG.phi_terms)
  kept = np.setdiff1d(np.arange(n_boot), np.asarray(reps.failed, dtype=np.int64))
  rows = []
  for i, rep in enumerate(kept):
    t, k = draws[rep]
    beta = arm_module.a2_odds(basis[t], basis[k], y[k]).info['beta']
    if not np.array_equal(np.exp(basis[k] @ beta), reps.odds[i]):
      raise RuntimeError(f'replicate {rep}: the replayed draw does not reproduce the A2 odds')
    rows.append(k)
  return SharpReplicates(reps=reps, rows=rows, basis=basis)


def _replicate(
  basis: np.ndarray, lam: float, job: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> tuple[float, float]:
  """One replicate's sharp bounds: both quantile models refit on its drawn comparison men, on
  their unique rows weighted by their draw counts."""
  odds, y, rows = job
  positions, first, count = np.unique(rows, return_index=True, return_counts=True)
  x_unique, y_unique, x = basis[positions], y[first], basis[rows]
  tau_minus, tau_plus = _taus(lam)
  q_minus = x @ linear_quantile(x_unique, y_unique, tau_minus, count)
  q_plus = x @ linear_quantile(x_unique, y_unique, tau_plus, count)
  return sharp_bounds(odds, y, q_minus, q_plus, lam)


def _pool(workers: int) -> AbstractContextManager[ProcessPoolExecutor | None]:
  """A pool of spawned processes, or no pool for one worker."""
  if workers <= 1:
    return nullcontext(None)
  return ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'))


def _replicate_bounds(
  sreps: SharpReplicates, lam: float, workers: int, pool: ProcessPoolExecutor | None
) -> np.ndarray:
  """(n_kept, 2): (nu-, nu+) of each kept replicate, in replicate order.

  At lam == 1 these are `msm_bounds(odds, y, 1.0)` and nothing is fitted. Otherwise `_replicate`
  runs here when `pool` is None, or in `pool`, a pool of `workers` processes, whose `map` keeps
  the replicate order.
  """
  reps = sreps.reps
  if lam == 1.0:
    out = [msm_bounds(odds, y, 1.0) for odds, y in zip(reps.odds, reps.y, strict=True)]
    return np.array(out, dtype=np.float64)
  fn = partial(_replicate, sreps.basis, lam)
  jobs = list(zip(reps.odds, reps.y, sreps.rows, strict=True))
  if pool is None:
    return np.array([fn(job) for job in jobs], dtype=np.float64)
  chunksize = max(1, len(jobs) // (4 * workers))
  return np.array(list(pool.map(fn, jobs, chunksize=chunksize)), dtype=np.float64)


def _require_replicates(n_kept: int, n_failed: int) -> None:
  if n_kept < MIN_REPLICATES:
    raise ValueError(
      f'the sharp bounds need at least {MIN_REPLICATES} replicates with a successful A2 refit; '
      f'{n_kept} of {n_kept + n_failed} succeeded'
    )


def _interval(
  sreps: SharpReplicates,
  lam: float,
  alpha: float,
  workers: int,
  pool: ProcessPoolExecutor | None,
) -> tuple[float, float]:
  """The sharp CI_Lambda of `sharp_ci_lambda`, computed here (`pool` None) or in `pool`."""
  if not lam >= 1.0:
    raise ValueError(f'lam must be at least 1, got {lam}')
  _require_replicates(len(sreps.reps.odds), sreps.reps.n_failed)
  bounds = _replicate_bounds(sreps, lam, workers, pool)
  ybar_t = np.asarray(sreps.reps.ybar_t, dtype=np.float64)
  tau_minus = ybar_t - bounds[:, 1]
  tau_plus = ybar_t - bounds[:, 0]
  return (
    float(np.quantile(tau_minus, alpha / 2.0)),
    float(np.quantile(tau_plus, 1.0 - alpha / 2.0)),
  )


def sharp_ci_lambda(
  sreps: SharpReplicates, lam: float, alpha: float = 0.05, *, workers: int = 1
) -> tuple[float, float]:
  """CI_Lambda of `sensitivity.ci_lambda` with the sharp bounds of each kept replicate.

  [Q_{alpha/2}(ybar_t_b - nu+_b), Q_{1-alpha/2}(ybar_t_b - nu-_b)], NumPy's default quantile
  rule. The lower end needs only the tau+ model and the upper end only the tau- model. Each
  replicate refits both models on its drawn comparison men (D2). The replicates are mapped over
  `workers` spawned processes in replicate order, so the result does not depend on `workers`. At
  lam == 1 it equals `ci_lambda(sreps.reps, 1.0, alpha)` and fits nothing.
  """
  with _pool(workers) as pool:
    return _interval(sreps, lam, alpha, workers, pool)


def sharp_lambda_star(
  sreps: SharpReplicates,
  low: float,
  high: float,
  alpha: float = 0.05,
  tol: float = 1e-3,
  *,
  workers: int = 1,
) -> float:
  """The smallest Lambda in [low, high] with 0 in the sharp CI_Lambda, to within `tol`.

  The sharp interval need not be monotone in Lambda, so the bracket comes from the caller (D6:
  `low` is the frozen Lambda*, `high` a Lambda whose sharp interval holds 0). Returns `low` when
  its interval already holds 0. Otherwise bisects and returns the bracket's upper end, where the
  interval holds 0. One pool of `workers` serves every step. Raises `ValueError` unless
  1 <= low < high and the interval at `high` holds 0.
  """
  if not 1.0 <= low < high:
    raise ValueError(f'need 1 <= low < high, got low = {low}, high = {high}')
  with _pool(workers) as pool:

    def holds(lam: float) -> bool:
      lo, hi = _interval(sreps, lam, alpha, workers, pool)
      return lo <= 0.0 <= hi

    if not holds(high):
      raise ValueError(f'the sharp interval at high = {high} does not hold 0')
    if holds(low):
      return low
    while high - low > tol:
      mid = 0.5 * (low + high)
      if holds(mid):
        high = mid
      else:
        low = mid
    return high


def sharp_lambda_b(
  odds: np.ndarray,
  basis_k: np.ndarray,
  y_c: np.ndarray,
  ybar_c: float,
  tol: float = 1e-3,
  cap: float = 96.0,
) -> float | None:
  """Lambda_b of `sensitivity.lambda_b` with the sharp point bounds: the smallest Lambda with
  nu-(Lambda) <= ybar_c <= nu+(Lambda), by `_smallest_lambda`. None means "> cap"."""

  def holds(lam: float) -> bool:
    lo, hi = sharp_point_bounds(odds, basis_k, y_c, lam)
    return lo <= ybar_c <= hi

  return _smallest_lambda(holds, tol, cap)


def sharp_bound_test(
  odds: np.ndarray,
  basis_k: np.ndarray,
  y_c: np.ndarray,
  ybar_c: float,
  sreps: SharpReplicates,
  ybar_c_reps: np.ndarray,
  lam: float,
  alpha: float = 0.05,
) -> BoundTest:
  """`lower_bound.bound_test` with the sharp bounds: the point bounds from `sharp_point_bounds`
  on the full-group odds, and each kept replicate's from its own refit. At lam == 1 it equals
  `bound_test(odds, y_c, ybar_c, sreps.reps, ybar_c_reps, 1.0, alpha)`.

  Raises `ValueError` as `bound_test` does: `ybar_c_reps` not aligned with the kept replicates,
  fewer than `MIN_REPLICATES` kept, a control mean not finite, or an SD of 0.
  """
  ybar_c_reps = np.asarray(ybar_c_reps, dtype=np.float64)
  n_kept = len(sreps.reps.odds)
  if ybar_c_reps.shape != (n_kept,):
    raise ValueError(f'ybar_c_reps has shape {ybar_c_reps.shape}; reps keeps {n_kept} replicates')
  if n_kept < MIN_REPLICATES:
    raise ValueError(f'the test needs at least {MIN_REPLICATES} kept replicates, got {n_kept}')
  if not (math.isfinite(ybar_c) and np.isfinite(ybar_c_reps).all()):
    raise ValueError('ybar_c and ybar_c_reps must be finite')
  nu_minus, nu_plus = sharp_point_bounds(odds, basis_k, y_c, lam)
  per_rep = _replicate_bounds(sreps, lam, 1, None)
  b_minus, b_plus = ybar_c - nu_plus, ybar_c - nu_minus
  sd_minus = float(np.std(ybar_c_reps - per_rep[:, 1], ddof=1))
  sd_plus = float(np.std(ybar_c_reps - per_rep[:, 0], ddof=1))
  if not (sd_minus > 0.0 and sd_plus > 0.0):
    raise ValueError(f'an SD is 0 at Lambda = {lam}: sd- = {sd_minus}, sd+ = {sd_plus}')
  t_plus = b_plus / sd_plus
  t_minus = -b_minus / sd_minus
  z = float(scipy.stats.norm.ppf(alpha / 2.0))
  return BoundTest(
    lam=float(lam),
    b_minus=float(b_minus),
    b_plus=float(b_plus),
    sd_minus=sd_minus,
    sd_plus=sd_plus,
    t_minus=float(t_minus),
    t_plus=float(t_plus),
    reject=bool(min(t_plus, t_minus) < z),
  )


def sharp_lower_bound(
  odds: np.ndarray,
  basis_k: np.ndarray,
  y_c: np.ndarray,
  ybar_c: float,
  sreps: SharpReplicates,
  ybar_c_reps: np.ndarray,
  alpha: float = 0.05,
  tol: float = 1e-3,
  cap: float = 96.0,
) -> float | None:
  """The smallest Lambda in [1, cap] that `sharp_bound_test` does not reject, to within `tol`,
  by `_smallest_lambda`. None means "> cap"."""

  def holds(lam: float) -> bool:
    return not sharp_bound_test(odds, basis_k, y_c, ybar_c, sreps, ybar_c_reps, lam, alpha).reject

  return _smallest_lambda(holds, tol, cap)
