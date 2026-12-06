"""Estimator arms A0-A4 and A6 for E[Y(0) | S = 1] from comparison units (spec §7.4).

Each arm takes NumPy arrays: `phi_t` and `phi_c` from `nsw_causal.basis.phi` (intercept first,
earnings in $1,000s) and the comparison outcomes `y_c`. `att` subtracts the control mean from
the treated mean. Everything runs in NumPy/SciPy float64, outside JAX.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from nsw_causal.basis import phi
from nsw_causal.calibrate import FALLBACK_ORDER, CalibrationError, entropy_balance
from nsw_causal.trim import fit_logistic


@dataclass(frozen=True)
class ArmFit:
  """One arm's estimate of E[Y(0) | S = 1], with its influence-function SE."""

  arm: str
  control_mean: float
  weights: np.ndarray | None  # on comparison units, summing to 1; None for A0
  se_if: float  # sqrt(sum w_i^2 (y_i - mu)^2), the nuisance treated as known
  info: dict = field(default_factory=dict)


def _weighted_se(w: np.ndarray, residual: np.ndarray) -> float:
  return float(np.sqrt(np.sum(w**2 * residual**2)))


def a0_unweighted(y_c: np.ndarray) -> ArmFit:
  """A0: the unweighted comparison mean."""
  y_c = np.asarray(y_c, dtype=np.float64)
  mean = float(y_c.mean())
  w = np.full(y_c.size, 1 / y_c.size)
  return ArmFit('A0', mean, None, _weighted_se(w, y_c - mean), {})


def a1_linear(phi_t: np.ndarray, phi_c: np.ndarray, y_c: np.ndarray) -> ArmFit:
  """A1: least squares of y on phi among comparison units, averaged over treated units.

  The estimate equals w @ y_c with implied weights w = Phi_c (Phi_c' Phi_c)^-1 phibar_t (D4).
  These sum to one and balance phi exactly, and can be negative: `neg_share` is the share of
  comparison units with w < 0 and `neg_mass` is the total absolute weight on them.
  """
  phi_t = np.asarray(phi_t, dtype=np.float64)
  phi_c = np.asarray(phi_c, dtype=np.float64)
  y_c = np.asarray(y_c, dtype=np.float64)
  phibar_t = phi_t.mean(axis=0)
  w = phi_c @ np.linalg.solve(phi_c.T @ phi_c, phibar_t)
  beta = np.linalg.lstsq(phi_c, y_c, rcond=None)[0]
  mean = float(phibar_t @ beta)
  negative = w < 0
  info = {'neg_share': float(negative.mean()), 'neg_mass': float(-w[negative].sum())}
  return ArmFit('A1', mean, w, _weighted_se(w, y_c - phi_c @ beta), info)


def a2_odds(phi_t: np.ndarray, phi_c: np.ndarray, y_c: np.ndarray) -> ArmFit:
  """A2: comparison units weighted by fitted odds p / (1 - p), normalized to sum to one.

  The logistic model of treated (1) against comparison (0) on phi is fitted by maximum
  likelihood with the solver of the trimming comparator.
  """
  phi_t = np.asarray(phi_t, dtype=np.float64)
  phi_c = np.asarray(phi_c, dtype=np.float64)
  y_c = np.asarray(y_c, dtype=np.float64)
  x = np.vstack([phi_t, phi_c])
  s = np.concatenate([np.ones(phi_t.shape[0]), np.zeros(phi_c.shape[0])])
  beta = fit_logistic(x, s)
  odds = np.exp(phi_c @ beta)  # p / (1 - p) = exp(eta)
  w = odds / odds.sum()
  mean = float(w @ y_c)
  return ArmFit('A2', mean, w, _weighted_se(w, y_c - mean), {'beta': beta})


def a3_calibration(
  frame_t: pl.DataFrame, frame_c: pl.DataFrame, y_c: np.ndarray, terms: Sequence[str]
) -> ArmFit:
  """A3: entropy-balancing weights that match the treated means of phi exactly.

  Takes frames because the fallback rebuilds phi with fewer terms. If the balance problem has
  no solution, terms are dropped one at a time in FALLBACK_ORDER (skipping terms not present)
  and each drop is recorded in `info['dropped']`. Raises CalibrationError if all drops fail.
  """
  y_c = np.asarray(y_c, dtype=np.float64)
  kept = list(terms)
  dropped: list[str] = []
  remaining = iter(FALLBACK_ORDER)
  while True:
    phi_t = phi(frame_t, kept)[:, 1:]  # intercept excluded: weights sum to one by construction
    phi_c = phi(frame_c, kept)[:, 1:]
    w = entropy_balance(phi_c, phi_t.mean(axis=0))
    if w is not None:
      mean = float(w @ y_c)
      info = {'dropped': dropped, 'terms': kept}
      return ArmFit('A3', mean, w, _weighted_se(w, y_c - mean), info)
    drop = next((t for t in remaining if t in kept), None)
    if drop is None:
      raise CalibrationError(f'no calibration weights after dropping {dropped}')
    kept.remove(drop)
    dropped.append(drop)


def a4_augmented(phi_t: np.ndarray, phi_c: np.ndarray, y_c: np.ndarray) -> ArmFit:
  """A4: A1's averaged prediction plus the A2-weighted mean of the A1 residuals.

  The SE comes from the A2 weights times the A1 residuals, the nuisances treated as known.
  """
  phi_c = np.asarray(phi_c, dtype=np.float64)
  y_c = np.asarray(y_c, dtype=np.float64)
  outcome = a1_linear(phi_t, phi_c, y_c)
  weighting = a2_odds(phi_t, phi_c, y_c)
  beta = np.linalg.lstsq(phi_c, y_c, rcond=None)[0]
  residual = y_c - phi_c @ beta
  correction = float(weighting.weights @ residual)
  info = {'prediction': outcome.control_mean, 'correction': correction}
  mean = outcome.control_mean + correction
  return ArmFit('A4', mean, weighting.weights, _weighted_se(weighting.weights, residual), info)


def att(y_t: np.ndarray, fit: ArmFit) -> tuple[float, float]:
  """(estimate, SE): treated mean minus the control mean, SE = sqrt(s_t^2 / n_t + se_if^2)."""
  y_t = np.asarray(y_t, dtype=np.float64)
  estimate = float(y_t.mean() - fit.control_mean)
  se = float(np.sqrt(y_t.var(ddof=1) / y_t.size + fit.se_if**2))
  return estimate, se


def a6_cdid(phi_d_t: np.ndarray, phi_d_c: np.ndarray, dy_c: np.ndarray) -> ArmFit:
  """A6: conditional difference-in-differences (spec §7.4).

  The outcome is the change score DeltaY = outcome - RE75, in $1,000s. The weights are A2's odds
  weights on phi_D, the basis without RE75 terms (`CONFIG.phi_d_terms`), and `control_mean` is
  their weighted mean of DeltaY over comparison units. The SE treats the weights as known.
  """
  fit = a2_odds(phi_d_t, phi_d_c, dy_c)
  return ArmFit('A6', fit.control_mean, fit.weights, fit.se_if, fit.info)


def att_a6(dy_t: np.ndarray, fit: ArmFit) -> tuple[float, float]:
  """(estimate, SE) for A6: treated mean DeltaY minus the weighted comparison mean of DeltaY.

  The SE is that of `att`: the treated DeltaY sampling variance plus the influence-function SE.
  """
  return att(dy_t, fit)


def kish_ess(w: np.ndarray) -> float:
  """Kish effective sample size (sum w)^2 / sum w^2."""
  w = np.asarray(w, dtype=np.float64)
  return float(w.sum() ** 2 / np.sum(w**2))


def max_weight_share(w: np.ndarray) -> float:
  """The largest weight as a share of the total weight."""
  w = np.asarray(w, dtype=np.float64)
  return float(np.max(np.abs(w)) / w.sum())
