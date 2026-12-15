"""Studentized and bias-corrected (BCa) bootstrap intervals for Stage 6 (spec section on intervals).

The percentile interval stays in `bootstrap.percentile_ci`. These functions take replicate draws
and return `(lo, hi)`, or `(nan, nan)` when the interval cannot be formed.
"""

import numpy as np
from scipy.special import ndtr, ndtri

METHODS = ('pct', 'stud', 'bca')
LEVELS = (0.90, 0.95)

_NAN = (float('nan'), float('nan'))


def acceleration(d: np.ndarray) -> float:
  """BCa acceleration from per-unit influence contributions `d` on the full sample."""
  d = np.asarray(d, dtype=float)
  return float(np.sum(d**3) / (6.0 * np.sum(d**2) ** 1.5))


def studentized_ci(
  point: float, se: float, draws: np.ndarray, se_draws: np.ndarray, level: float
) -> tuple[float, float]:
  """Bootstrap-t interval; pairs with a non-finite draw or a non-finite or non-positive se drop."""
  draws = np.asarray(draws, dtype=float)
  se_draws = np.asarray(se_draws, dtype=float)
  keep = np.isfinite(draws) & np.isfinite(se_draws) & (se_draws > 0.0)
  if keep.sum() < 2:
    return _NAN
  t = (draws[keep] - point) / se_draws[keep]
  a = 1.0 - level
  q_hi, q_lo = np.quantile(t, [1.0 - a / 2.0, a / 2.0])
  return float(point - q_hi * se), float(point - q_lo * se)


def bca_ci(point: float, draws: np.ndarray, accel: float, level: float) -> tuple[float, float]:
  """BCa interval from finite draws, with SciPy's tie rule for the bias correction."""
  draws = np.asarray(draws, dtype=float)
  draws = draws[np.isfinite(draws)]
  if draws.size < 2:
    return _NAN
  p0 = (np.sum(draws < point) + np.sum(draws <= point)) / (2.0 * draws.size)
  if p0 <= 0.0 or p0 >= 1.0:
    return _NAN
  z0 = ndtri(p0)
  a = 1.0 - level
  ends = []
  for z in (ndtri(a / 2.0), ndtri(1.0 - a / 2.0)):
    num = z0 + z
    ends.append(float(ndtr(z0 + num / (1.0 - accel * num))))
  lo, hi = np.quantile(draws, ends)
  return float(lo), float(hi)
