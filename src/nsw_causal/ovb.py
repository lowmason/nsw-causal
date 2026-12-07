"""Omitted-variable-bias analysis of a least-squares coefficient (spec §9, optional).

Cinelli, C. and Hazlett, C. (2020), "Making sense of sensitivity: extending omitted variable
bias", JRSS-B 82(1), 39-67, doi 10.1111/rssb.12348. "(n)" below is an equation of the article
and "S(n)" an equation of its on-line supplement (rssb12348-sup-0001-supinfo.pdf). The paper's
sections: the partial R^2 form of the bias is §4.1 (8)-(13), the robustness value is §4.3.1
(18)-(20), the bounds from observed covariates are §4.4 (21)-(22), and the derivations are in
supplement A (28)-(48) and B (49)-(84).

`partial_r2` and `robustness_value` take a t-statistic and its degrees of freedom.
`benchmark_bounds` takes the regression's estimate, standard error and degrees of freedom and the
benchmark's two partial R^2 values. `fit_ovb` runs the least squares that produces those inputs,
with a group of covariates as the benchmark. Partial R^2 and RV are unitless. The estimate, the
standard error and the adjusted estimate carry the outcome's units.

The standard error is the classical least-squares one, which is what (9) assumes.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class BenchmarkBounds:
  """`benchmark_bounds` output: the implied sensitivity parameters and the adjusted result."""

  r2_dz_x: float  # R^2_{D~Z|X}, the confounder's partial R^2 with the treatment
  r2_yz_dx: float  # upper bound on R^2_{Y~Z|D,X}, its partial R^2 with the outcome
  estimate: float  # the coefficient after the worst-case bias, toward zero
  se: float  # the standard error of that coefficient
  t: float  # estimate / se


@dataclass(frozen=True)
class OvbFit:
  """`fit_ovb` output: the treatment coefficient and the benchmark group's partial R^2 values."""

  estimate: float  # coefficient of A in least squares of y on [A, basis]
  se: float  # classical standard error
  t: float  # estimate / se
  dof: int  # n - (1 + number of basis columns)
  r2_dxj: float  # R^2_{D~G|X_-G}: the group's partial R^2 in A on the basis
  r2_yxj: float  # R^2_{Y~G|D,X_-G}: the group's partial R^2 in y on [A, basis]


def partial_r2(t: float, dof: int) -> float:
  """The partial R^2 of a regressor from its t-statistic: t^2 / (t^2 + dof) (S(28), A.1)."""
  _check_dof(dof, 1)
  return t * t / (t * t + dof)


def robustness_value(t: float, dof: int, q: float = 1.0, alpha: float | None = None) -> float:
  """The robustness value RV_q of the coefficient with t-statistic `t` and `dof` (§4.3.1).

  With f_q = q |t| / sqrt(dof), the partial Cohen's f of the treatment with the outcome times
  the share q of the estimate that would count as a problem, RV_q = (sqrt(f_q^4 + 4 f_q^2) -
  f_q^2) / 2 (18). A confounder that explains RV_q of the residual variance of both the
  treatment and the outcome is just strong enough to remove the share q of the estimate.

  With `alpha`, the adjusted form (19)-(20): f_{q,alpha} = f_q - f*, where f* = |t*| /
  sqrt(dof - 1) and t* is the two-sided critical value of a t-test at level alpha with dof - 1
  degrees of freedom. RV_{q,alpha} is then the strength that makes the adjusted t-test not
  reject H0: tau = (1 - q) tau_res. It is 0 when f_{q,alpha} is not positive. In the rare cases
  where (20) is at most 1 - 1/f_q^2, the paper sets RV_{q,alpha} = (f_q^2 - f*^2) / (1 + f_q^2)
  (S(46)-(48)). The article's sentence prints the bound as "1 - f_q^2", which is a misprint of
  1 - 1/f_q^2: the sentence before it and S(46) both use 1 - 1/f_q^2.
  """
  _check_dof(dof, 1 if alpha is None else 2)
  f_q = q * abs(t) / math.sqrt(dof)
  if alpha is None:
    return _rv_from_f(f_q)
  f_star = stats.t.ppf(1.0 - alpha / 2.0, dof - 1) / math.sqrt(dof - 1)
  f_q_alpha = f_q - f_star
  if f_q_alpha <= 0.0:
    return 0.0
  rv = _rv_from_f(f_q_alpha)
  if rv <= 1.0 - 1.0 / f_q**2:
    return (f_q**2 - f_star**2) / (1.0 + f_q**2)
  return rv


def benchmark_bounds(
  estimate: float,
  se: float,
  dof: int,
  r2_dxj: float,
  r2_yxj: float,
  k_d: float = 1.0,
  k_y: float = 1.0,
) -> BenchmarkBounds:
  """The strength of a confounder at most k times a benchmark, and the adjusted result (§4.4).

  `estimate`, `se` and `dof` are the coefficient, its standard error and the degrees of freedom
  of the restricted regression. `r2_dxj` is the benchmark's partial R^2 with the treatment given
  the other covariates, R^2_{D~X_j|X_-j}, and `r2_yxj` its partial R^2 with the outcome given
  the treatment and the other covariates, R^2_{Y~X_j|D,X_-j}. `k_d` and `k_y` are (21)'s k_D and
  k_Y (S(59), S(73)): the confounder's partial R^2 over the benchmark's. The confounder is
  taken as orthogonal to X (§4.4; S, B).

  1. R^2_{D~Z|X} = k_D f^2_{D~X_j|X_-j}, with f^2 = R^2 / (1 - R^2) (22, S(29), S(64)).
  2. R^2_{Y~Z|D,X} <= eta^2 f^2_{Y~X_j|X_-j,D} (22, S(84)), where eta = (sqrt(k_Y) +
     |f_{K_D} f_{D~X_j|X_-j}|) / sqrt(1 - f_{K_D}^2 f_{D~X_j|X_-j}^2) and f_{K_D} = sqrt(k_D)
     R_{D~X_j|X_-j} / sqrt(1 - k_D R^2_{D~X_j|X_-j}) (S(78)). The bound is tight.
  3. The bias is |bias| = se sqrt(dof) sqrt(R^2_{Y~Z|D,X} R^2_{D~Z|X} / (1 - R^2_{D~Z|X})) (13).
     The adjusted estimate is sign(estimate) (|estimate| - |bias|): the confounder acts toward
     zero (S, B.2). The result can cross zero. The adjusted standard error is
     se sqrt((1 - R^2_{Y~Z|D,X}) / (1 - R^2_{D~Z|X})) sqrt(dof / (dof - 1)) (12).

  For a group of covariates as the benchmark, S(66)-(69) give step 1 with the group's partial
  R^2. The paper derives step 2 for one covariate and says to extend it to several by applying
  the recursive definition of partial correlation. This function plugs the group's partial R^2
  values into step 2 as well, with the square root of `r2_dxj` as R_{D~X_j|X_-j}. That is an
  adaptation, not the paper's own formula (*assumption*).

  Raises `ValueError` for invalid inputs and for k values the data rule out: S(65) requires
  R^2_{D~Z|X} < 1, and the bound on R^2_{Y~Z|D,X} must be below 1. The result is never clipped.
  """
  _check_dof(dof, 2)
  if not se > 0.0:
    raise ValueError(f'se must be positive, got {se}')
  for name, r2 in (('r2_dxj', r2_dxj), ('r2_yxj', r2_yxj)):
    if not 0.0 <= r2 < 1.0:
      raise ValueError(f'{name} must be in [0, 1), got {r2}')
  for name, k in (('k_d', k_d), ('k_y', k_y)):
    if not k >= 0.0:
      raise ValueError(f'{name} must not be negative, got {k}')
  f2_d = r2_dxj / (1.0 - r2_dxj)
  r2_dz_x = k_d * f2_d
  if r2_dz_x >= 1.0:
    raise ValueError(
      f'k_d = {k_d} is ruled out by the data: R^2_(D~Z|X) = {r2_dz_x} is not below 1 (S(65))'
    )
  f2_kd = k_d * r2_dxj / (1.0 - k_d * r2_dxj)
  eta = (math.sqrt(k_y) + math.sqrt(f2_kd * f2_d)) / math.sqrt(1.0 - f2_kd * f2_d)
  r2_yz_dx = eta**2 * r2_yxj / (1.0 - r2_yxj)
  if r2_yz_dx >= 1.0:
    raise ValueError(
      f'k_y = {k_y} is ruled out by the data: the bound on R^2_(Y~Z|D,X) is {r2_yz_dx}, not below 1'
    )
  bias = se * math.sqrt(dof) * math.sqrt(r2_yz_dx * r2_dz_x / (1.0 - r2_dz_x))
  direction = (estimate > 0.0) - (estimate < 0.0)
  adjusted = estimate - direction * bias
  se_adjusted = se * math.sqrt((1.0 - r2_yz_dx) / (1.0 - r2_dz_x)) * math.sqrt(dof / (dof - 1.0))
  return BenchmarkBounds(r2_dz_x, r2_yz_dx, adjusted, se_adjusted, adjusted / se_adjusted)


def fit_ovb(y: np.ndarray, a: np.ndarray, basis: np.ndarray, group: Sequence[int]) -> OvbFit:
  """Least squares of `y` on [`a`, `basis`], and the partial R^2 values of a benchmark group.

  `basis` holds an intercept in column 0 (as `basis.phi` returns), so no second intercept is
  added. `group` lists the columns of `basis`, never column 0, that form the benchmark X_j.
  The two partial R^2 values come from the regressions the paper specifies (S, B.2):

  - `r2_dxj`, R^2_{D~G|X_-G}: `a` on `basis`, against `a` on `basis` without the group;
  - `r2_yxj`, R^2_{Y~G|D,X_-G}: `y` on [`a`, `basis`], against `y` on [`a`, `basis` without the
    group].

  Each is (RSS reduced - RSS full) / RSS reduced. Raises `ValueError` for a bad group, a shape
  mismatch, a non-finite value, an `a` that is not 0 or 1, or a design of less than full rank.
  """
  y = np.asarray(y, dtype=np.float64)
  a = np.asarray(a, dtype=np.float64)
  basis = np.asarray(basis, dtype=np.float64)
  if basis.ndim != 2 or y.shape != (basis.shape[0],) or a.shape != y.shape:
    raise ValueError(f'shape mismatch: y {y.shape}, a {a.shape}, basis {basis.shape}')
  if not (np.isfinite(y).all() and np.isfinite(basis).all()):
    raise ValueError('y and basis must be finite')
  if not np.isin(a, (0.0, 1.0)).all():
    raise ValueError('a must be 0 or 1')
  columns = _check_group(group, basis.shape[1])
  design = np.column_stack([a, basis])
  if np.linalg.matrix_rank(design) < design.shape[1]:
    raise ValueError('the design [a, basis] is not of full column rank')
  dof = design.shape[0] - design.shape[1]
  if dof < 1:
    raise ValueError(
      f'no residual degrees of freedom: {design.shape[0]} rows, {design.shape[1]} columns'
    )
  q, r = np.linalg.qr(design)
  coef = np.linalg.solve(r, q.T @ y)
  rss_full = _rss(design, y)
  r_inv = np.linalg.inv(r)
  # (X'X)^-1 = R^-1 R^-T, so its [0, 0] entry is the squared norm of row 0 of R^-1.
  se = math.sqrt(rss_full / dof * float(r_inv[0] @ r_inv[0]))
  basis_reduced = np.delete(basis, columns, axis=1)
  r2_dxj = _partial_r2_of_group(_rss(basis, a), _rss(basis_reduced, a))
  r2_yxj = _partial_r2_of_group(rss_full, _rss(np.column_stack([a, basis_reduced]), y))
  return OvbFit(float(coef[0]), se, float(coef[0]) / se, dof, r2_dxj, r2_yxj)


def _rv_from_f(f: float) -> float:
  return 0.5 * (math.sqrt(f**4 + 4.0 * f**2) - f**2)


def _check_dof(dof: int, minimum: int) -> None:
  if not dof >= minimum:
    raise ValueError(f'dof must be at least {minimum}, got {dof}')


def _check_group(group: Sequence[int], width: int) -> list[int]:
  columns = sorted(set(group))
  if not group:
    raise ValueError('the group is empty')
  if len(columns) != len(group):
    raise ValueError(f'the group repeats a column: {list(group)}')
  if columns[0] == 0:
    raise ValueError('the group must not hold the intercept, column 0')
  if columns[0] < 0 or columns[-1] >= width:
    raise ValueError(f'the group {list(group)} has a column outside 1..{width - 1}')
  return columns


def _rss(design: np.ndarray, target: np.ndarray) -> float:
  coef = np.linalg.lstsq(design, target, rcond=None)[0]
  return float(np.sum((target - design @ coef) ** 2))


def _partial_r2_of_group(rss_full: float, rss_reduced: float) -> float:
  return (rss_reduced - rss_full) / rss_reduced
