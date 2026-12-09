"""Weighted versions of the frozen bootstrap arms A0-A4 and A6 (plan 6, Task 2).

Each function takes non-negative weights aligned with the rows: `u_t` on the treated men and
`u_c` on the comparison men. At unit weights it gives the frozen arm of `nsw_causal.arms`. At
count weights, the bincount of one stratified draw with zeros for the men not drawn, it gives the
frozen arm run on the drawn rows, repeated. Fractional random weights are the third use. The
weight on a man is the weight on all his copies together, so `ArmFit.weights` sums to one over
the comparison men and is 0 where `u_c` is 0.

The influence-function SE of a weighted arm is not defined: `se_if` is NaN. Everything runs in
NumPy/SciPy float64, outside JAX. Every expression keeps the frozen operation order, so a weight
of 1 changes no float.
"""

import math
import warnings
from collections.abc import Sequence

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax

from nsw_causal import calibrate, trim
from nsw_causal.arms import ArmFit
from nsw_causal.basis import phi
from nsw_causal.calibrate import FALLBACK_ORDER, CalibrationError
from nsw_causal.trim import LogisticConvergenceError


def _f64(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
  return tuple(np.asarray(a, dtype=np.float64) for a in arrays)


def _with_positive_weight(weight: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
  """The rows of each array with positive weight, or the arrays as given when every row has one.

  Strictly positive weights (unit and fractional-random weights) change no array, so the solvers
  below see the same floats as the frozen ones.
  """
  keep = weight > 0
  if keep.all():
    return arrays
  return tuple(a[keep] for a in arrays)


def weighted_lstsq(x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> np.ndarray:
  """Weighted least-squares coefficients: lstsq on the rows scaled by the root of the weight.

  A row with weight 0 drops out. The minimum-norm solution is kept for a rank-deficient design,
  as in the frozen A1.
  """
  x, y, weight = _f64(x, y, weight)
  root = np.sqrt(weight)
  return np.linalg.lstsq(x * root[:, None], y * root, rcond=None)[0]


def _newton_step(x: np.ndarray, y: np.ndarray, weight: np.ndarray, beta: np.ndarray) -> np.ndarray:
  p = expit(x @ beta)
  hessian = (x * (weight * (p * (1.0 - p)))[:, None]).T @ x
  return np.linalg.solve(hessian, x.T @ (weight * (p - y)))


def fit_logistic_w(x: np.ndarray, s: np.ndarray, weight: np.ndarray) -> np.ndarray:
  """Weighted maximum-likelihood logistic coefficients, by the rule of `trim.fit_logistic`.

  BFGS on the weighted negative log-likelihood with its analytic gradient, then up to
  `trim.NEWTON_STEPS` Newton steps. The fit has converged when one more Newton step would move no
  fitted log-odds by more than `trim.LOGIT_ATOL`, measured over the rows with positive weight, as
  the frozen fit on the repeated rows would see them. Otherwise it raises
  LogisticConvergenceError. `x` carries its own intercept column.
  """
  x, s, weight = _f64(x, s, weight)
  x, s, weight = _with_positive_weight(weight, x, s, weight)

  def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
    eta = x @ beta
    value = np.sum(weight * (np.logaddexp(0.0, eta) - s * eta))
    return float(value), x.T @ (weight * (expit(eta) - s))

  beta = minimize(objective, np.zeros(x.shape[1]), jac=True, method='BFGS').x
  for _ in range(trim.NEWTON_STEPS + 1):
    try:
      step = _newton_step(x, s, weight, beta)
    except np.linalg.LinAlgError as error:
      raise LogisticConvergenceError(f'logistic fit has a singular Hessian: {error}') from error
    if not np.all(np.isfinite(step)):
      break
    if np.max(np.abs(x @ step)) <= trim.LOGIT_ATOL:
      return beta
    beta = beta - step
  raise LogisticConvergenceError(
    f'logistic fit did not converge: log-odds still move after {trim.NEWTON_STEPS} Newton steps'
  )


def _tilted(lam: np.ndarray, x: np.ndarray, log_base: np.ndarray) -> np.ndarray:
  return softmax(x @ lam + log_base)


def _dual(lam: np.ndarray, x: np.ndarray, log_base: np.ndarray) -> float:
  return float(logsumexp(x @ lam + log_base))


def _grad(lam: np.ndarray, x: np.ndarray, log_base: np.ndarray) -> np.ndarray:
  return _tilted(lam, x, log_base) @ x


def _hess(lam: np.ndarray, x: np.ndarray, log_base: np.ndarray) -> np.ndarray:
  w = _tilted(lam, x, log_base)
  mean = w @ x
  return (x * w[:, None]).T @ x - np.outer(mean, mean)


def entropy_balance_w(
  phi_c: np.ndarray, target: np.ndarray, base: np.ndarray, tol: float = 1e-8
) -> np.ndarray | None:
  """Weights w ~ base * exp(phi_c @ lam), summing to one, with w @ phi_c == target.

  The solver is that of `calibrate.entropy_balance`, on the dual with the log of the base weights
  as an offset: columns centered at `target`, scaled by their base-weighted standard deviation,
  trust-ncg, then Newton steps to `calibrate.BALANCE_ATOL`. Rows with base 0 are left out of the
  solve and get weight 0. `phi_c` and `target` exclude the intercept column. Returns None when
  the balance error exceeds `calibrate.BALANCE_ATOL`, which includes a target outside the convex
  hull of the rows with positive base.
  """
  phi_c, target, base = _f64(phi_c, target, base)
  positive = base > 0
  phi_p, base_p = _with_positive_weight(base, phi_c, base)
  log_base = np.log(base_p)
  x = phi_p - target
  scale = np.sqrt(
    np.average((x - np.average(x, axis=0, weights=base_p)) ** 2, axis=0, weights=base_p)
  )
  scale[scale == 0] = 1.0
  xs = x / scale

  def balance_error(w: np.ndarray) -> float:
    return float(np.max(np.abs(w @ phi_p - target)))

  with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    result = minimize(
      _dual,
      np.zeros(xs.shape[1]),
      args=(xs, log_base),
      jac=_grad,
      hess=_hess,
      method='trust-ncg',
      tol=tol,
      options={'maxiter': 500},
    )
  lam = result.x
  w = _tilted(lam, xs, log_base)
  for _ in range(calibrate.NEWTON_STEPS):  # finish the solve, as the frozen balance does
    if balance_error(w) <= calibrate.BALANCE_ATOL:
      break
    try:
      step = np.linalg.solve(_hess(lam, xs, log_base), _grad(lam, xs, log_base))
    except np.linalg.LinAlgError:
      return None
    lam = lam - step
    w = _tilted(lam, xs, log_base)
  if not np.all(np.isfinite(w)) or balance_error(w) > calibrate.BALANCE_ATOL:
    return None
  full = np.zeros(base.size)
  full[positive] = w
  return full


def a0_w(y_c: np.ndarray, u_c: np.ndarray) -> ArmFit:
  """A0: the u_c-weighted comparison mean."""
  y_c, u_c = _f64(y_c, u_c)
  return ArmFit('A0', float(np.average(y_c, weights=u_c)), None, math.nan, {})


def a1_w(
  phi_t: np.ndarray, phi_c: np.ndarray, y_c: np.ndarray, u_t: np.ndarray, u_c: np.ndarray
) -> ArmFit:
  """A1: weighted least squares of y on phi among comparison men, at the u_t-weighted treated mean.

  The implied weights are u_c * (phi_c (phi_c' U phi_c)^-1 phibar_t), summing to one and balancing
  phi. `neg_share` is the u_c-weighted share of comparison men with a negative weight and
  `neg_mass` the total absolute weight on them.
  """
  phi_t, phi_c, y_c, u_t, u_c = _f64(phi_t, phi_c, y_c, u_t, u_c)
  phibar_t = np.average(phi_t, axis=0, weights=u_t)
  w = u_c * (phi_c @ np.linalg.solve(phi_c.T @ (u_c[:, None] * phi_c), phibar_t))
  beta = weighted_lstsq(phi_c, y_c, u_c)
  negative = w < 0
  info = {
    'neg_share': float(np.average(negative, weights=u_c)),
    'neg_mass': float(-w[negative].sum()),
  }
  return ArmFit('A1', float(phibar_t @ beta), w, math.nan, info)


def a2_w(
  phi_t: np.ndarray, phi_c: np.ndarray, y_c: np.ndarray, u_t: np.ndarray, u_c: np.ndarray
) -> ArmFit:
  """A2: comparison men weighted by u_c times the fitted odds, normalized to sum to one.

  The logistic model of treated (1) against comparison (0) on phi is fitted with the weights
  (u_t, u_c) by `fit_logistic_w`.
  """
  phi_t, phi_c, y_c, u_t, u_c = _f64(phi_t, phi_c, y_c, u_t, u_c)
  x = np.vstack([phi_t, phi_c])
  s = np.concatenate([np.ones(phi_t.shape[0]), np.zeros(phi_c.shape[0])])
  beta = fit_logistic_w(x, s, np.concatenate([u_t, u_c]))
  weighted_odds = u_c * np.exp(phi_c @ beta)
  w = weighted_odds / weighted_odds.sum()
  return ArmFit('A2', float(w @ y_c), w, math.nan, {'beta': beta})


def a3_w(
  frame_t: pl.DataFrame,
  frame_c: pl.DataFrame,
  y_c: np.ndarray,
  terms: Sequence[str],
  u_t: np.ndarray,
  u_c: np.ndarray,
) -> ArmFit:
  """A3: entropy-balancing weights, with base u_c, that match the u_t-weighted treated means.

  As the frozen A3, a failed balance drops terms one at a time in FALLBACK_ORDER (skipping terms
  not present), each drop recorded in `info['dropped']`. Raises CalibrationError if all drops fail.
  """
  y_c, u_t, u_c = _f64(y_c, u_t, u_c)
  kept = list(terms)
  dropped: list[str] = []
  remaining = iter(FALLBACK_ORDER)
  while True:
    phi_t = phi(frame_t, kept)[:, 1:]  # intercept excluded: weights sum to one by construction
    phi_c = phi(frame_c, kept)[:, 1:]
    w = entropy_balance_w(phi_c, np.average(phi_t, axis=0, weights=u_t), u_c)
    if w is not None:
      return ArmFit('A3', float(w @ y_c), w, math.nan, {'dropped': dropped, 'terms': kept})
    drop = next((t for t in remaining if t in kept), None)
    if drop is None:
      raise CalibrationError(f'no calibration weights after dropping {dropped}')
    kept.remove(drop)
    dropped.append(drop)


def a4_w(
  phi_t: np.ndarray, phi_c: np.ndarray, y_c: np.ndarray, u_t: np.ndarray, u_c: np.ndarray
) -> ArmFit:
  """A4: A1's prediction plus the A2-weighted mean of the weighted-least-squares residuals."""
  phi_c, y_c, u_c = _f64(phi_c, y_c, u_c)
  outcome = a1_w(phi_t, phi_c, y_c, u_t, u_c)
  weighting = a2_w(phi_t, phi_c, y_c, u_t, u_c)
  residual = y_c - phi_c @ weighted_lstsq(phi_c, y_c, u_c)
  correction = float(weighting.weights @ residual)
  info = {'prediction': outcome.control_mean, 'correction': correction}
  return ArmFit('A4', outcome.control_mean + correction, weighting.weights, math.nan, info)


def a6_w(
  phi_d_t: np.ndarray, phi_d_c: np.ndarray, dy_c: np.ndarray, u_t: np.ndarray, u_c: np.ndarray
) -> ArmFit:
  """A6: A2's weights on phi_D, applied to the change score DeltaY of the comparison men."""
  fit = a2_w(phi_d_t, phi_d_c, dy_c, u_t, u_c)
  return ArmFit('A6', fit.control_mean, fit.weights, math.nan, fit.info)
