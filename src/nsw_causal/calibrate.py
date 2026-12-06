"""Entropy-balancing calibration weights for arm A3 (spec §7.4). SciPy float64, outside JAX."""

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

FALLBACK_ORDER = ('re75_2', 're74_2', 'educ2', 'age2')
BALANCE_ATOL = 1e-6
NEWTON_STEPS = 5  # cap: an infeasible target still ends in None, never a non-balancing answer


class CalibrationError(RuntimeError):
  """No calibration weights exist for the terms left after every fallback drop."""


def _balance_error(w: np.ndarray, phi_c: np.ndarray, target: np.ndarray) -> float:
  return float(np.max(np.abs(w @ phi_c - target)))


def _dual(lam: np.ndarray, x: np.ndarray) -> float:
  return float(logsumexp(x @ lam))


def _grad(lam: np.ndarray, x: np.ndarray) -> np.ndarray:
  return softmax(x @ lam) @ x


def _hess(lam: np.ndarray, x: np.ndarray) -> np.ndarray:
  w = softmax(x @ lam)
  mean = w @ x
  return (x * w[:, None]).T @ x - np.outer(mean, mean)


def entropy_balance(phi_c: np.ndarray, target: np.ndarray, tol: float = 1e-8) -> np.ndarray | None:
  """Weights w ~ exp(phi_c @ lam), summing to one, with w @ phi_c == target.

  `phi_c` and `target` exclude the intercept column (the normalization already makes the
  weights sum to one, and with the intercept the Hessian is singular). Columns are centered
  at `target` and solved through the dual min_lam log sum_i exp(x_i' lam) by trust-ncg with
  the analytic gradient and Hessian. Returns None when the balance error exceeds 1e-6 after
  the solver stops, which includes a target outside the convex hull of the rows.
  """
  phi_c = np.asarray(phi_c, dtype=np.float64)
  target = np.asarray(target, dtype=np.float64)
  x = phi_c - target
  scale = x.std(axis=0)
  scale[scale == 0] = 1.0
  xs = x / scale
  with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    result = minimize(
      _dual,
      np.zeros(xs.shape[1]),
      args=(xs,),
      jac=_grad,
      hess=_hess,
      method='trust-ncg',
      tol=tol,
      options={'maxiter': 500},
    )
  lam = result.x
  w = softmax(xs @ lam)
  for _ in range(NEWTON_STEPS):  # finish the solve: the solver's tol bounds the scaled gradient
    if _balance_error(w, phi_c, target) <= BALANCE_ATOL:
      break
    try:
      step = np.linalg.solve(_hess(lam, xs), _grad(lam, xs))
    except np.linalg.LinAlgError:
      return None
    lam = lam - step
    w = softmax(xs @ lam)
  if not np.all(np.isfinite(w)) or _balance_error(w, phi_c, target) > BALANCE_ATOL:
    return None
  return w
