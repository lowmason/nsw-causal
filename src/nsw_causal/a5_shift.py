"""Exploratory A5 shift on R (plan 10). Fits use $1,000s. Share rules use dollars."""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import expit, ndtr

from nsw_causal.a5 import A5Fit

PARTS = ('participation', 'amount', 'variance')
CEILING = 25.564  # Just below the maximum in re78_audit.md, line 30.
type Cells = dict[tuple[bool, bool, bool], np.ndarray]


@dataclass(frozen=True)
class PartDraws:
  """Raw-basis coefficients (draws, p), intercept first, chains stacked in order."""

  logit: np.ndarray
  amount: np.ndarray
  log_sigma: np.ndarray


def part_draws(fit: A5Fit) -> PartDraws:
  """Put constant and varying log standard deviations on the same basis."""
  if fit.model == 'two_part':
    log_sigma = np.zeros_like(fit.coef_draws)
    log_sigma[:, 0] = np.log(fit.sigma_draws)
  elif fit.model == 'two_part_het':
    values = np.asarray(fit.idata['posterior']['log_sigma_coef'].values, dtype=np.float64)
    log_sigma = values.reshape(-1, *values.shape[2:])
  else:
    raise ValueError('the split needs a two-part model')
  return PartDraws(fit.logit_coef_draws, fit.coef_draws, log_sigma)


def _factors(draws: PartDraws, phi_t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  probability = expit(draws.logit @ phi_t.T)
  amount = np.exp(draws.amount @ phi_t.T)
  variance = np.exp(2 * (draws.log_sigma @ phi_t.T))
  return probability, amount, np.exp(variance / 2)


def swap_cells(frozen: PartDraws, het: PartDraws, phi_t: np.ndarray) -> Cells:
  """Pair like-numbered draws. True takes that factor from the unequal-variance fit."""
  if len(frozen.logit) != len(het.logit):
    raise ValueError('both fits must have the same number of draws')
  factors = _factors(frozen, phi_t), _factors(het, phi_t)
  return {
    (p, a, v): factors[p][0] * factors[a][1] * factors[v][2]
    for p, a, v in product((False, True), repeat=3)
  }


def split(cells: Cells) -> dict[str, np.ndarray]:
  """Shapley contributions for each draw and man, averaged over the six switch orders."""
  parts = {}
  for i, name in enumerate(PARTS):
    change = np.zeros_like(cells[(False,) * 3], dtype=float)
    for before in cells:
      if before[i]:
        continue
      after = before[:i] + (True,) + before[i + 1 :]
      # Each pair occurs twice if the part switches first or last, once otherwise.
      weight = 1 / 6 if sum(before) == 1 else 1 / 3
      change += weight * (cells[after] - cells[before])
    parts[name] = change
  return parts


def zero_at_cents(rise: float) -> bool:
  """Use the same dollar precision for the share rule and the displayed change."""
  return round(float(rise), 2) == 0


def largest_men_share(per_man: np.ndarray, k: int, *, rise: float) -> float | None:
  """Share of the endpoint change due to the k largest individual changes, in dollars."""
  if zero_at_cents(rise):
    return None
  return float(np.sort(per_man)[-k:].sum() / (len(per_man) * rise))


def cause_reading(parts: Mapping[str, float], *, rise: float) -> str | None:
  """Name the unique largest share above half of the signed endpoint change in dollars.

  Two parts can both exceed half when the third goes against the change.
  """
  if zero_at_cents(rise):
    return None
  largest = max(parts.values()) if rise > 0 else min(parts.values())
  leaders = [name for name, value in parts.items() if value == largest]
  return leaders[0] if len(leaders) == 1 and largest / rise > 0.5 else None


@dataclass(frozen=True)
class CalibrationRow:
  """One weighted observation and the posterior mean and central interval of predictions."""

  name: str
  observed: float
  predicted: float
  lo90: float
  hi90: float


def calibration(
  draws: PartDraws,
  phi_c: np.ndarray,
  y_c: np.ndarray,
  w: np.ndarray,
  ceiling: float = CEILING,
) -> list[CalibrationRow]:
  """Compare with CPS earnings under normalized A2 odds weights.

  Condition worker rows on observed positive earnings. Only the residual second moment
  on the observed side depends on the draw, through its fitted log mean.
  """
  workers = y_c > 0
  y = y_c[workers]
  log_y = np.log(y)
  w_pos = w[workers] / w[workers].sum()
  n = len(draws.logit)
  predicted = np.empty((6, n))
  residual = np.empty(n)
  for start in range(0, n, 200):
    block = slice(start, start + 200)
    prob = expit(draws.logit[block] @ phi_c.T)
    mu = draws.amount[block] @ phi_c.T
    sigma = np.exp(draws.log_sigma[block] @ phi_c.T)
    earnings = np.exp(mu + sigma**2 / 2)
    mu_pos, sigma_pos = mu[:, workers], sigma[:, workers]
    residual[block] = (log_y - mu_pos) ** 2 @ w_pos
    predicted[:, block] = (
      prob @ w,
      mu_pos @ w_pos,
      sigma_pos**2 @ w_pos,
      earnings[:, workers] @ w_pos,
      ndtr((mu_pos - np.log(ceiling)) / sigma_pos) @ w_pos,
      (prob * earnings) @ w,
    )

  observed = (
    ('share with earnings', w @ workers),
    ('mean log earnings, workers', w_pos @ log_y),
    ('variance of log earnings, workers', residual.mean()),
    ('mean earnings, workers', w_pos @ y),
    ('share at or above the ceiling, workers', w_pos @ (y >= ceiling)),
    ('mean earnings, all', w @ y_c),
  )
  rows = []
  for (name, value), samples in zip(observed, predicted, strict=True):
    lo, hi = np.quantile(samples, [0.05, 0.95])
    rows.append(CalibrationRow(name, float(value), float(samples.mean()), float(lo), float(hi)))
  return rows
