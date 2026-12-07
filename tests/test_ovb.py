"""Tests for `ovb`, the omitted-variable-bias analysis of Cinelli and Hazlett (2020; spec §9).

Synthetic data and closed-form inputs only. No real file is read. Equation numbers are the
paper's: "(n)" is the article, "S(n)" the on-line supplement (doi 10.1111/rssb.12348).
"""

import math

import numpy as np
import pytest
from scipy import stats

from nsw_causal.ovb import benchmark_bounds, fit_ovb, partial_r2, robustness_value

# -- partial_r2 -------------------------------------------------------------------------------


def test_partial_r2_closed_form() -> None:
  # S(28): R^2 = t^2 / (t^2 + dof).
  assert partial_r2(3.0, 16) == pytest.approx(9.0 / 25.0, rel=1e-14)
  assert partial_r2(-3.0, 16) == pytest.approx(9.0 / 25.0, rel=1e-14)
  assert partial_r2(0.0, 16) == 0.0
  assert partial_r2(1.0, 1) == pytest.approx(0.5, rel=1e-14)


def test_dof_must_be_large_enough() -> None:
  with pytest.raises(ValueError, match='dof'):
    partial_r2(2.0, 0)
  with pytest.raises(ValueError, match='dof'):
    robustness_value(2.0, 0)
  # alpha uses dof - 1 degrees of freedom, so it needs dof >= 2.
  assert robustness_value(2.0, 1) > 0.0
  with pytest.raises(ValueError, match='dof'):
    robustness_value(2.0, 1, alpha=0.05)


# -- robustness_value -------------------------------------------------------------------------


def test_rv_closed_form() -> None:
  t, dof = 4.0, 100
  f_q = abs(t) / math.sqrt(dof)  # 0.4
  by_hand = 0.5 * (math.sqrt(f_q**4 + 4.0 * f_q**2) - f_q**2)  # (18)
  assert robustness_value(t, dof) == pytest.approx(by_hand, rel=1e-13)
  assert robustness_value(t, dof) == pytest.approx(0.3279215610874228, rel=1e-12)
  # S(34): RV solves RV^2 + f^2 RV - f^2 = 0.
  rv = robustness_value(t, dof)
  assert rv**2 + f_q**2 * rv - f_q**2 == pytest.approx(0.0, abs=1e-14)


def test_rv_zero_when_t_zero() -> None:
  assert robustness_value(0.0, 100) == 0.0
  assert robustness_value(0.0, 100, q=0.5) == 0.0
  assert robustness_value(0.0, 100, alpha=0.05) == 0.0


def test_rv_scales_with_q_and_ignores_the_sign_of_t() -> None:
  # f_q = q |t| / sqrt(dof): halving q is the same as halving |t|.
  assert robustness_value(8.0, 100, q=0.5) == pytest.approx(robustness_value(4.0, 100), rel=1e-13)
  assert robustness_value(-4.0, 100) == robustness_value(4.0, 100)
  assert robustness_value(4.0, 100, q=0.5) < robustness_value(4.0, 100, q=1.0)


def test_rv_makes_the_bias_equal_q_times_the_estimate() -> None:
  # (13) with R^2_{Y~Z|D,X} = R^2_{D~Z|X} = RV_q: |bias| = se sqrt(dof) RV / sqrt(1 - RV).
  t, dof, q, estimate = 3.5, 250, 0.8, 2.0
  se = estimate / t
  rv = robustness_value(t, dof, q=q)
  bias = se * math.sqrt(dof) * math.sqrt(rv * rv / (1.0 - rv))
  assert bias == pytest.approx(q * estimate, rel=1e-12)


@pytest.mark.parametrize(
  ('t', 'dof', 'q', 'alpha'), [(6.0, 400, 1.0, 0.05), (-5.0, 150, 0.7, 0.10)]
)
def test_rv_alpha_makes_the_adjusted_t_equal_the_critical_value(
  t: float, dof: int, q: float, alpha: float
) -> None:
  # (19)-(20): at RV_{q,alpha} the adjusted statistic of H0: tau = (1 - q) tau_res sits on the
  # two-sided critical value with dof - 1 degrees of freedom. (12) with equal R^2 gives (37).
  estimate = abs(t) * 0.3
  se = estimate / abs(t)
  rv = robustness_value(t, dof, q=q, alpha=alpha)
  bias = se * math.sqrt(dof) * math.sqrt(rv * rv / (1.0 - rv))
  se_adjusted = se * math.sqrt(dof / (dof - 1.0))
  critical = stats.t.ppf(1.0 - alpha / 2.0, dof - 1)
  assert (q * estimate - bias) / se_adjusted == pytest.approx(critical, rel=1e-10)


def test_rv_alpha_is_more_conservative_and_the_sign_of_t_does_not_matter() -> None:
  plain = robustness_value(4.0, 100)
  adjusted = robustness_value(4.0, 100, alpha=0.05)
  assert 0.0 < adjusted < plain
  assert robustness_value(-4.0, 100, alpha=0.05) == adjusted
  # A larger alpha gives a smaller critical value, so a larger RV.
  assert robustness_value(4.0, 100, alpha=0.20) > adjusted


def test_rv_alpha_is_zero_when_f_q_alpha_is_negative() -> None:
  # t = 1 with dof = 100: f_q = 0.1 is below f* = 1.98 / sqrt(99) = 0.199, so (19) is negative.
  assert robustness_value(1.0, 100, alpha=0.05) == 0.0


def test_rv_alpha_rare_case_uses_the_second_form() -> None:
  # dof = 5, t = 2 sqrt(5): f_q = 2. f* = t*_{0.025,4} / 2 = 1.3882. (20) gives 0.45262, which is
  # below 1 - 1/f_q^2 = 0.75, so the rare-case form S(48) applies: (f_q^2 - f*^2) / (1 + f_q^2).
  dof = 5
  f_star = stats.t.ppf(0.975, dof - 1) / math.sqrt(dof - 1)
  expected = (4.0 - f_star**2) / 5.0
  assert expected == pytest.approx(0.41457, abs=1e-5)
  assert robustness_value(2.0 * math.sqrt(dof), dof, alpha=0.05) == pytest.approx(
    expected, rel=1e-12
  )


def test_rv_alpha_ordinary_case_keeps_eq_20_even_when_f_q_exceeds_one() -> None:
  # dof = 20, f_q = 1.5: (20) gives 0.62473, above 1 - 1/f_q^2 = 0.5556. The second form would
  # give 0.62136, so the two differ and (20) must stand.
  dof = 20
  f_star = stats.t.ppf(0.975, dof - 1) / math.sqrt(dof - 1)
  f_qa = 1.5 - f_star
  expected = 0.5 * (math.sqrt(f_qa**4 + 4.0 * f_qa**2) - f_qa**2)
  assert expected == pytest.approx(0.62473, abs=1e-5)
  assert robustness_value(1.5 * math.sqrt(dof), dof, alpha=0.05) == pytest.approx(
    expected, rel=1e-12
  )


# -- benchmark_bounds -------------------------------------------------------------------------

# Inputs with round intermediate values: R^2_{D~X_j|X_-j} = 0.2 gives f^2 = 0.25 and
# f_{K_D} = sqrt(0.2) / sqrt(0.8) = 0.5, and R^2_{Y~X_j|D,X_-j} = 0.2 gives f^2 = 0.25.
ESTIMATE, SE, DOF = 3.0, 0.5, 100
R2_D, R2_Y = 0.2, 0.2


def test_benchmark_k_zero_leaves_estimate() -> None:
  out = benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y, k_d=0.0, k_y=0.0)
  assert out.r2_dz_x == 0.0
  assert out.r2_yz_dx == 0.0
  assert out.estimate == ESTIMATE
  # (12) with both R^2 = 0 still carries the loss of one degree of freedom.
  assert out.se == pytest.approx(SE * math.sqrt(DOF / (DOF - 1.0)), rel=1e-14)
  assert out.t == pytest.approx(ESTIMATE / out.se, rel=1e-14)


def test_benchmark_k_one_closed_form() -> None:
  out = benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y)  # k_D = k_Y = 1
  # S(64): R^2_{D~Z|X} = k_D f^2 = 0.25.
  assert out.r2_dz_x == pytest.approx(0.25, rel=1e-13)
  # S(78), S(84): f_{K_D} = 0.5, f_{K_D} f_D = 0.25, eta = (1 + 0.25) / sqrt(1 - 0.0625),
  # eta^2 = 5/3, and the bound is eta^2 * 0.25 = 5/12.
  assert out.r2_yz_dx == pytest.approx(5.0 / 12.0, rel=1e-13)
  # (13): |bias| = se sqrt(dof) sqrt(R^2_Y R^2_D / (1 - R^2_D)) = 0.5 * 10 * sqrt(5/36).
  bias = 0.5 * 10.0 * math.sqrt(5.0 / 36.0)
  assert out.estimate == pytest.approx(3.0 - bias, rel=1e-13)
  assert out.estimate == pytest.approx(1.1366, abs=1e-4)
  # (12): se sqrt((1 - R^2_Y) / (1 - R^2_D)) sqrt(dof / (dof - 1)).
  se = 0.5 * math.sqrt((7.0 / 12.0) / 0.75) * math.sqrt(100.0 / 99.0)
  assert out.se == pytest.approx(se, rel=1e-13)
  assert out.t == pytest.approx(out.estimate / se, rel=1e-13)


def test_benchmark_negative_estimate_moves_toward_zero() -> None:
  up = benchmark_bounds(-ESTIMATE, SE, DOF, R2_D, R2_Y)
  down = benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y)
  assert up.estimate == pytest.approx(-down.estimate, rel=1e-13)
  assert -ESTIMATE < up.estimate < 0.0
  assert up.se == down.se
  assert up.t == pytest.approx(-down.t, rel=1e-13)


def test_benchmark_k_y_moves_only_the_outcome_bound() -> None:
  base = benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y)
  wide = benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y, k_y=2.0)
  assert wide.r2_dz_x == base.r2_dz_x
  # eta = (sqrt(2) + 0.25) / sqrt(0.9375), and the bound is eta^2 * 0.25.
  eta = (math.sqrt(2.0) + 0.25) / math.sqrt(0.9375)
  assert wide.r2_yz_dx == pytest.approx(eta**2 * 0.25, rel=1e-13)
  assert wide.estimate < base.estimate


def test_benchmark_k_d_moves_both_bounds() -> None:
  base = benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y)
  wide = benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y, k_d=2.0)
  # R^2_{D~Z|X} = 2 * 0.25 = 0.5. f_{K_D} = sqrt(2 * 0.2) / sqrt(1 - 0.4), f_{K_D} f_D = ...
  assert wide.r2_dz_x == pytest.approx(0.5, rel=1e-13)
  f_kd2 = (2.0 * 0.2) / (1.0 - 2.0 * 0.2)
  f_d2 = 0.2 / 0.8
  eta = (1.0 + math.sqrt(f_kd2 * f_d2)) / math.sqrt(1.0 - f_kd2 * f_d2)
  assert wide.r2_yz_dx == pytest.approx(eta**2 * 0.25, rel=1e-12)
  assert wide.r2_yz_dx > base.r2_yz_dx


def test_benchmark_rejects_k_the_data_rule_out() -> None:
  # S(65): k_D <= 1 / f^2 = 4 here, so k_D = 4.5 implies R^2_{D~Z|X} > 1. The boundary k_D = 4
  # implies R^2_{D~Z|X} = 1 and the bias is undefined.
  with pytest.raises(ValueError, match='ruled out'):
    benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y, k_d=4.5)
  with pytest.raises(ValueError, match='ruled out'):
    benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y, k_d=4.0)
  # A huge k_Y pushes the outcome bound past 1.
  with pytest.raises(ValueError, match='ruled out'):
    benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y, k_y=50.0)
  # k_D = 2.5 is allowed: R^2_{D~Z|X} = 0.625.
  assert benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y, k_d=2.5).r2_dz_x == pytest.approx(0.625)


def test_benchmark_zero_estimate_stays_zero() -> None:
  # With no effect there is no direction to reduce, so the bias leaves the estimate at 0.
  out = benchmark_bounds(0.0, SE, DOF, R2_D, R2_Y)
  assert out.estimate == 0.0
  assert out.t == 0.0
  assert out.r2_dz_x == pytest.approx(0.25, rel=1e-13)


def test_benchmark_one_k_zero_at_a_time() -> None:
  # k_D = 0: the confounder is unrelated to the treatment given X, so R^2_{D~Z|X} = 0 and there
  # is no bias, but the outcome bound is eta^2 f^2 with eta = sqrt(k_Y): k_Y * 0.25.
  no_d = benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y, k_d=0.0, k_y=1.0)
  assert no_d.r2_dz_x == 0.0
  assert no_d.r2_yz_dx == pytest.approx(0.25, rel=1e-13)
  assert no_d.estimate == ESTIMATE
  # k_Y = 0: eta = |f_{K_D} f_D| / sqrt(1 - f_{K_D}^2 f_D^2) = 0.25 / sqrt(0.9375), and the
  # bound is eta^2 * 0.25 = 1/60. The bias is still positive.
  no_y = benchmark_bounds(ESTIMATE, SE, DOF, R2_D, R2_Y, k_d=1.0, k_y=0.0)
  assert no_y.r2_dz_x == pytest.approx(0.25, rel=1e-13)
  assert no_y.r2_yz_dx == pytest.approx(1.0 / 60.0, rel=1e-13)
  assert 0.0 < no_y.estimate < ESTIMATE


@pytest.mark.parametrize(
  ('kwargs', 'message'),
  [
    ({'se': 0.0}, 'se'),
    ({'se': -1.0}, 'se'),
    ({'dof': 1}, 'dof'),
    ({'r2_dxj': 1.0}, 'r2_dxj'),
    ({'r2_dxj': -0.1}, 'r2_dxj'),
    ({'r2_yxj': 1.0}, 'r2_yxj'),
    ({'r2_yxj': -0.1}, 'r2_yxj'),
    ({'k_d': -1.0}, 'k_d'),
    ({'k_y': -1.0}, 'k_y'),
  ],
)
def test_benchmark_rejects_invalid_inputs(kwargs: dict[str, float], message: str) -> None:
  # The message names the input, so a later failure (a math domain error) cannot stand in.
  args = {'estimate': ESTIMATE, 'se': SE, 'dof': DOF, 'r2_dxj': R2_D, 'r2_yxj': R2_Y} | kwargs
  with pytest.raises(ValueError, match=message):
    benchmark_bounds(**args)


# -- fit_ovb ----------------------------------------------------------------------------------


def make_data(
  n: int = 60, seed: int = 20261207
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
  """y, a, a basis (intercept, then 5 columns), and a group of 2 columns that are not adjacent."""
  rng = np.random.default_rng(seed)
  body = rng.normal(size=(n, 5))
  basis = np.column_stack([np.ones(n), body])
  a = (rng.normal(size=n) + 0.6 * body[:, 3] - 0.4 * body[:, 4] > 0.0).astype(np.float64)
  y = 1.0 + 2.0 * a + body @ np.array([0.5, -0.3, 0.8, 1.0, 0.4]) + rng.normal(size=n)
  return y, a, basis, [2, 5]


def residuals(target: np.ndarray, design: np.ndarray) -> np.ndarray:
  return target - design @ np.linalg.lstsq(design, target, rcond=None)[0]


def test_fit_ovb_matches_frisch_waugh() -> None:
  y, a, basis, group = make_data()
  fit = fit_ovb(y, a, basis, group)
  n, p = basis.shape[0], basis.shape[1] + 1
  assert fit.dof == n - p
  # Frisch-Waugh: the coefficient on A is the slope of y on A's residual after the basis.
  a_res = residuals(a, basis)
  coef = float(a_res @ y / (a_res @ a_res))
  design = np.column_stack([a, basis])
  sigma2 = float(np.sum(residuals(y, design) ** 2) / (n - p))
  se = math.sqrt(sigma2 / float(a_res @ a_res))
  assert fit.estimate == pytest.approx(coef, rel=1e-10)
  assert fit.se == pytest.approx(se, rel=1e-10)
  assert fit.t == pytest.approx(coef / se, rel=1e-10)
  assert fit.t == pytest.approx(fit.estimate / fit.se, rel=1e-14)


def test_fit_ovb_group_partial_r2_matches_residual_regressions() -> None:
  y, a, basis, group = make_data()
  fit = fit_ovb(y, a, basis, group)
  rest = [j for j in range(basis.shape[1]) if j not in group]
  # R^2_{D~G|X_-G}: A on the basis, then the group after the rest of the basis.
  d_rest = basis[:, rest]
  d_res = residuals(a, d_rest)
  g_res = np.column_stack([residuals(basis[:, j], d_rest) for j in group])
  explained = float(np.sum((g_res @ np.linalg.lstsq(g_res, d_res, rcond=None)[0]) ** 2))
  assert fit.r2_dxj == pytest.approx(explained / float(d_res @ d_res), rel=1e-9)
  # R^2_{Y~G|D,X_-G}: the same with A kept in the outcome model.
  y_rest = np.column_stack([a, basis[:, rest]])
  y_res = residuals(y, y_rest)
  gy_res = np.column_stack([residuals(basis[:, j], y_rest) for j in group])
  explained_y = float(np.sum((gy_res @ np.linalg.lstsq(gy_res, y_res, rcond=None)[0]) ** 2))
  assert fit.r2_yxj == pytest.approx(explained_y / float(y_res @ y_res), rel=1e-9)
  assert 0.0 < fit.r2_dxj < 1.0 and 0.0 < fit.r2_yxj < 1.0


def test_fit_ovb_one_column_group_equals_t_statistic_form() -> None:
  # S(28): the partial R^2 of one covariate is t^2 / (t^2 + dof), from its own coefficient.
  y, a, basis, _ = make_data()
  n = basis.shape[0]
  fit = fit_ovb(y, a, basis, [4])
  full = np.column_stack([a, basis])
  coef = np.linalg.lstsq(full, y, rcond=None)[0]
  dof = n - full.shape[1]
  sigma2 = float(np.sum((y - full @ coef) ** 2) / dof)
  cov = sigma2 * np.linalg.inv(full.T @ full)
  t_y = coef[1 + 4] / math.sqrt(cov[1 + 4, 1 + 4])
  assert fit.r2_yxj == pytest.approx(partial_r2(t_y, dof), rel=1e-9)
  coef_d = np.linalg.lstsq(basis, a, rcond=None)[0]
  dof_d = n - basis.shape[1]
  cov_d = float(np.sum((a - basis @ coef_d) ** 2) / dof_d) * np.linalg.inv(basis.T @ basis)
  t_d = coef_d[4] / math.sqrt(cov_d[4, 4])
  assert fit.r2_dxj == pytest.approx(partial_r2(t_d, dof_d), rel=1e-9)


def test_fit_ovb_group_order_does_not_matter() -> None:
  y, a, basis, _ = make_data()
  assert fit_ovb(y, a, basis, [5, 2]) == fit_ovb(y, a, basis, [2, 5])
  # A bad column is refused wherever it sits in the group.
  for bad in ([6, 4], [4, 6], [4, 0], [0, 4], [-1, 4], [4, -1], [4, 2, 4], [2, 4, 4]):
    with pytest.raises(ValueError, match='group'):
      fit_ovb(y, a, basis, bad)


def test_fit_ovb_rejects_bad_inputs() -> None:
  y, a, basis, group = make_data()
  with pytest.raises(ValueError, match='intercept'):
    fit_ovb(y, a, basis, [0, 4])
  with pytest.raises(ValueError, match='intercept'):
    fit_ovb(y, a, basis, [4, 0])
  with pytest.raises(ValueError, match='group'):
    fit_ovb(y, a, basis, [])
  with pytest.raises(ValueError, match='group'):
    fit_ovb(y, a, basis, [4, 4])
  with pytest.raises(ValueError, match='group'):
    fit_ovb(y, a, basis, [4, 6])
  with pytest.raises(ValueError, match='shape'):
    fit_ovb(y[:-1], a, basis, group)
  with pytest.raises(ValueError, match='finite'):
    fit_ovb(np.where(np.arange(y.size) == 3, np.nan, y), a, basis, group)
  with pytest.raises(ValueError, match='0 or 1'):
    fit_ovb(y, a + 1.0, basis, group)
  deficient = np.column_stack([basis, basis[:, 1] + basis[:, 2]])
  with pytest.raises(ValueError, match='rank'):
    fit_ovb(y, a, deficient, group)


def test_fit_ovb_needs_a_residual_degree_of_freedom() -> None:
  # 7 rows and 7 columns in [a, basis]: the fit is exact and dof = 0.
  y, a, basis, group = make_data(n=7)
  with pytest.raises(ValueError, match='degrees of freedom'):
    fit_ovb(y, a, basis, group)
  y, a, basis, group = make_data(n=8)
  assert fit_ovb(y, a, basis, group).dof == 1


def test_fit_ovb_group_may_hold_the_last_column() -> None:
  y, a, basis, _ = make_data()
  last = basis.shape[1] - 1
  fit = fit_ovb(y, a, basis, [last])
  assert 0.0 < fit.r2_dxj < 1.0 and 0.0 < fit.r2_yxj < 1.0
  with pytest.raises(ValueError, match='group'):
    fit_ovb(y, a, basis, [-1])


def test_fit_ovb_rejects_other_bad_arrays() -> None:
  y, a, basis, group = make_data()
  with pytest.raises(ValueError, match='shape'):
    fit_ovb(y, a[:-1], basis, group)
  with pytest.raises(ValueError, match='shape'):
    fit_ovb(y, a, basis[:, 0], group)
  with pytest.raises(ValueError, match='finite'):
    fit_ovb(y, a, np.where(basis == basis[2, 3], np.inf, basis), group)
