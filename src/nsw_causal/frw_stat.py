"""Weighted versions of the frozen replicate statistics, for `frw.frw_bootstrap` (plan 6, Task 3).

Each `frw_*` function returns a `WStat`: it takes weights per group key (`treated`, `control`,
`comparison`), aligned with the positions of `realdata.bootstrap_groups(frame)`, and returns the
keys of the frozen statistic with the same meanings, except `fingerprint`. The positions never
change under FRW, so everything that depends on them alone is built once, outside the replicate.

- `frw_arm_stat` is `realdata.arm_stat`, `frw_placebo_stat` is `realdata.placebo_stat`,
  `frw_pretrend_stat` is `realdata.pretrend_stat` and `frw_a2_a6_stat` is `sampledef.a2_a6_stat`.
- At unit weights each equals its frozen statistic. At `frw.count_weights` of one stratified draw
  each equals the frozen statistic on that draw, up to the solvers' own tolerances.
- Each fit catches `sampledef.FAILURES` on its own. A failed fit gives NaN in its keys and
  `fail_<x> = 1.0`, and leaves the other fits alone. `linalg_<x>` is 1.0 when the failure was a
  `numpy.linalg.LinAlgError` (a singular A1 fit, for one) and 0.0 otherwise. Any other error stops
  the run. `bench_adj` is not a fit with a failure flag, as in the frozen statistic.

Outcomes and earnings are in $1,000s, as in the frozen statistics.
"""

import math
from collections.abc import Callable, Sequence

import numpy as np
import polars as pl

from nsw_causal import weighted_arms
from nsw_causal.arms import ArmFit
from nsw_causal.basis import phi
from nsw_causal.design import CONFIG
from nsw_causal.frw import WStat
from nsw_causal.realdata import (
  ARMS_BOOT,
  EARNINGS_SCALE,
  GROUPS,
  PRETREND_TERMS,
  bootstrap_groups,
)
from nsw_causal.sampledef import FAILURES


def _try(fit: Callable[..., ArmFit], *args) -> tuple[ArmFit | None, float]:
  """`fit(*args)` and 0.0, or None and the `linalg_` flag when it raises one of `FAILURES`."""
  try:
    return fit(*args), 0.0
  except FAILURES as error:
    return None, float(isinstance(error, np.linalg.LinAlgError))


def _require_finite(y: np.ndarray, groups: dict[str, np.ndarray], keys: Sequence[str]) -> None:
  for key in keys:
    if not np.isfinite(y[groups[key]]).all():
      raise ValueError(f'y is missing or not finite for some {key} men')


def _require_rows(frame: pl.DataFrame, **arrays: np.ndarray) -> None:
  for name, array in arrays.items():
    if np.shape(array)[0] != frame.height:
      raise ValueError(f'{name} has {np.shape(array)[0]} rows; the frame has {frame.height}')


def _earnings(frame: pl.DataFrame, column: str) -> np.ndarray:
  return frame.get_column(column).to_numpy().astype(np.float64) / EARNINGS_SCALE


def _a2_contrast(
  basis: np.ndarray, outcome: np.ndarray, t: np.ndarray, k: np.ndarray
) -> Callable[[np.ndarray, np.ndarray], tuple[float, float, float]]:
  """A function of the weights `(u_t, u_k)` on the treated rows `t` and comparison rows `k`.

  It returns the u_t-weighted treated mean of `outcome` minus the A2-weighted comparison mean,
  then the failure flag and the `linalg_` flag.
  """
  basis_t, basis_k, outcome_t, outcome_k = basis[t], basis[k], outcome[t], outcome[k]

  def contrast(u_t: np.ndarray, u_k: np.ndarray) -> tuple[float, float, float]:
    fit, linalg = _try(weighted_arms.a2_w, basis_t, basis_k, outcome_k, u_t, u_k)
    if fit is None:
      return math.nan, 1.0, linalg
    return float(np.average(outcome_t, weights=u_t)) - fit.control_mean, 0.0, linalg

  return contrast


def frw_arm_stat(
  frame: pl.DataFrame,
  y: np.ndarray,
  arms: Sequence[str] = ARMS_BOOT,
  *,
  with_benchmark: bool = False,
) -> WStat:
  """`realdata.arm_stat` for weights: `ybar_t`, `ybar_t_dy` and per arm `cm_<arm>`, `att_<arm>`,
  `fail_<arm>` and `linalg_<arm>` (and, with A3, `a3_dropped`).

  The treated means are weighted by the treated weights, and each arm is the weighted arm of
  `weighted_arms` with the treated and comparison weights. With `with_benchmark` it also returns
  `ybar_c`, `bench`, `bench_adj` (weighted least squares of y on [phi, a] among the NSW men, the
  treated and control weights together) and `b_<arm>`. Without it, `y` is never read at control
  positions. Raises `ValueError` for an unknown arm, a `y` of the wrong shape, or a `y` that is
  not finite for the men it reads.
  """
  unknown = sorted(set(arms).difference(ARMS_BOOT))
  if unknown:
    raise ValueError(f'unknown arms {unknown}; expected names from {ARMS_BOOT}')
  y = np.asarray(y, dtype=np.float64)
  if y.shape != (frame.height,):
    raise ValueError(f'y has shape {y.shape}; the frame has {frame.height} rows')
  groups = bootstrap_groups(frame)
  _require_finite(y, groups, GROUPS if with_benchmark else ('treated', 'comparison'))
  arms = tuple(arms)
  t, c, k = groups['treated'], groups['control'], groups['comparison']
  basis, basis_d = phi(frame, CONFIG.phi_terms), phi(frame, CONFIG.phi_d_terms)
  dy = y - _earnings(frame, 're75')
  y_t, y_k, dy_t, dy_k = y[t], y[k], dy[t], dy[k]
  basis_t, basis_k, basis_d_t, basis_d_k = basis[t], basis[k], basis_d[t], basis_d[k]
  frame_t, frame_k = frame[t], frame[k]
  if with_benchmark:
    nsw_rows = np.concatenate([t, c])
    a = frame.get_column('a').to_numpy().astype(np.float64)
    design = np.column_stack([basis[nsw_rows], a[nsw_rows]])
    y_c, y_nsw = y[c], y[nsw_rows]

  def fit_arm(arm: str, u_t: np.ndarray, u_k: np.ndarray) -> ArmFit:
    match arm:
      case 'A0':
        return weighted_arms.a0_w(y_k, u_k)
      case 'A1':
        return weighted_arms.a1_w(basis_t, basis_k, y_k, u_t, u_k)
      case 'A2':
        return weighted_arms.a2_w(basis_t, basis_k, y_k, u_t, u_k)
      case 'A3':
        return weighted_arms.a3_w(frame_t, frame_k, y_k, CONFIG.phi_terms, u_t, u_k)
      case 'A4':
        return weighted_arms.a4_w(basis_t, basis_k, y_k, u_t, u_k)
      case 'A6':
        return weighted_arms.a6_w(basis_d_t, basis_d_k, dy_k, u_t, u_k)
    raise ValueError(f'unknown arm {arm!r}')

  def stat(w: dict[str, np.ndarray]) -> dict[str, float]:
    u_t, u_c, u_k = w['treated'], w['control'], w['comparison']
    ybar_t = float(np.average(y_t, weights=u_t))
    ybar_t_dy = float(np.average(dy_t, weights=u_t))
    out = {'ybar_t': ybar_t, 'ybar_t_dy': ybar_t_dy}
    if with_benchmark:
      ybar_c = float(np.average(y_c, weights=u_c))
      coef = weighted_arms.weighted_lstsq(design, y_nsw, np.concatenate([u_t, u_c]))
      out |= {'ybar_c': ybar_c, 'bench': ybar_t - ybar_c, 'bench_adj': float(coef[-1])}
    for arm in arms:
      fit, linalg = _try(fit_arm, arm, u_t, u_k)
      cm = math.nan if fit is None else fit.control_mean
      att = (ybar_t_dy if arm == 'A6' else ybar_t) - cm
      out |= {
        f'cm_{arm}': cm,
        f'att_{arm}': att,
        f'fail_{arm}': float(fit is None),
        f'linalg_{arm}': linalg,
      }
      if arm == 'A3':
        out['a3_dropped'] = math.nan if fit is None else float(len(fit.info['dropped']))
      if with_benchmark:
        out[f'b_{arm}'] = att - out['bench']
    return out

  return stat


def frw_placebo_stat(frame: pl.DataFrame) -> WStat:
  """`realdata.placebo_stat` for weights: `delta_p`, `exp_p`, `fail_A2` and `linalg_A2`.

  The outcome is RE75 / 1000 and the basis phi(CONFIG.phi_d_terms). `delta_p` is the weighted
  treated mean minus the A2-weighted comparison mean and `exp_p` the weighted treated mean minus
  the weighted control mean. No outcome is read.
  """
  groups = bootstrap_groups(frame)
  t, c, k = groups['treated'], groups['control'], groups['comparison']
  re75 = _earnings(frame, 're75')
  contrast = _a2_contrast(phi(frame, CONFIG.phi_d_terms), re75, t, k)
  re75_t, re75_c = re75[t], re75[c]

  def stat(w: dict[str, np.ndarray]) -> dict[str, float]:
    delta_p, failed, linalg = contrast(w['treated'], w['comparison'])
    exp_p = float(
      np.average(re75_t, weights=w['treated']) - np.average(re75_c, weights=w['control'])
    )
    return {'delta_p': delta_p, 'exp_p': exp_p, 'fail_A2': failed, 'linalg_A2': linalg}

  return stat


def frw_pretrend_stat(frame: pl.DataFrame) -> WStat:
  """`realdata.pretrend_stat` for weights: `pretrend`, `fail_pretrend` and `linalg_pretrend`.

  The outcome is (RE75 - RE74) / 1000 and the A2 weights use phi(PRETREND_TERMS). No outcome is
  read.
  """
  groups = bootstrap_groups(frame)
  change = _earnings(frame, 're75') - _earnings(frame, 're74')
  contrast = _a2_contrast(
    phi(frame, PRETREND_TERMS), change, groups['treated'], groups['comparison']
  )

  def stat(w: dict[str, np.ndarray]) -> dict[str, float]:
    pretrend, failed, linalg = contrast(w['treated'], w['comparison'])
    return {'pretrend': pretrend, 'fail_pretrend': failed, 'linalg_pretrend': linalg}

  return stat


def frw_a2_a6_stat(
  frame: pl.DataFrame, basis: np.ndarray, basis_d: np.ndarray, y: np.ndarray, re75: np.ndarray
) -> WStat:
  """`sampledef.a2_a6_stat` for weights: `ybar_t`, `ybar_c`, `bench`, then for A2 and A6 in turn
  `cm_<arm>`, `att_<arm>`, `b_<arm>`, `fail_<arm>` and `linalg_<arm>`.

  `basis` is phi and `basis_d` is phi_D, one row per man of `frame`. `y` and `re75` are RE78 and
  RE75 in $1,000s, in the rows of `frame`. Raises `ValueError` when an array does not have the
  rows of `frame`, or when `y` is not finite for some man.
  """
  _require_rows(frame, y=y, re75=re75, basis=basis, basis_d=basis_d)
  groups = bootstrap_groups(frame)
  y = np.asarray(y, dtype=np.float64)
  _require_finite(y, groups, GROUPS)
  t, c, k = groups['treated'], groups['control'], groups['comparison']
  dy = y - np.asarray(re75, dtype=np.float64)
  y_t, y_c, y_k, dy_t, dy_k = y[t], y[c], y[k], dy[t], dy[k]
  basis_t, basis_k, basis_d_t, basis_d_k = basis[t], basis[k], basis_d[t], basis_d[k]

  def stat(w: dict[str, np.ndarray]) -> dict[str, float]:
    u_t, u_c, u_k = w['treated'], w['control'], w['comparison']
    ybar_t = float(np.average(y_t, weights=u_t))
    ybar_t_dy = float(np.average(dy_t, weights=u_t))
    ybar_c = float(np.average(y_c, weights=u_c))
    bench = ybar_t - ybar_c
    out = {'ybar_t': ybar_t, 'ybar_c': ybar_c, 'bench': bench}
    fits = {
      'A2': (ybar_t, weighted_arms.a2_w, (basis_t, basis_k, y_k)),
      'A6': (ybar_t_dy, weighted_arms.a6_w, (basis_d_t, basis_d_k, dy_k)),
    }
    for arm, (level, fit_arm, inputs) in fits.items():
      fit, linalg = _try(fit_arm, *inputs, u_t, u_k)
      cm = math.nan if fit is None else fit.control_mean
      att = level - cm
      out |= {
        f'cm_{arm}': cm,
        f'att_{arm}': att,
        f'b_{arm}': att - bench,
        f'fail_{arm}': float(fit is None),
        f'linalg_{arm}': linalg,
      }
    return out

  return stat
