"""The De Bartolomeis lower bound (plan 4, Task 4; R8). Synthetic data only. Values in $1,000s."""

import dataclasses
import math

import numpy as np
import polars as pl
import pytest
import scipy.stats

from nsw_causal.lower_bound import bound_test, kept_reps, lower_bound, support_inclusion
from nsw_causal.readings import Z_975
from nsw_causal.realdata import GROUP_DTYPE
from nsw_causal.sensitivity import MsmReplicates, _smallest_lambda, msm_bounds

N_MEN = 200
N_REPS = 50
# The far case: ybar_c sits 1.3 below the Lambda = 1 control mean. The brief's 1.5 still rejects
# at Lambda = 3 (T+ = -2.115), so the controller's ruling set the gap to 1.3 (bound 2.4238).
FAR = -1.3
NEAR = -0.3  # |T| at Lambda = 1 is about 0.95: nonzero, so the sign of T- shows, and accepted
BAND = -0.55  # |T| at Lambda = 1 lies between z_.95 and z_.975 (about 1.74)
HIGH = 1.5  # ybar_c far above the Lambda = 1 control mean: the T- side rejects
Z_025 = float(scipy.stats.norm.ppf(0.025))  # z_{alpha/2} at alpha = .05, about -1.96


def make_case(
  shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, MsmReplicates, np.ndarray]:
  """The brief's fixture, with ybar_c the Lambda = 1 control mean plus `shift`.

  200 comparison men, resampled 50 times; the control mean per replicate is drawn around ybar_c.
  The draws do not depend on `shift`, so every case shares the men and the replicates.
  """
  rng = np.random.default_rng(0)
  odds = rng.uniform(0.5, 2.0, N_MEN)
  y_c = rng.normal(5.0, 1.0, N_MEN)
  draws = rng.integers(0, N_MEN, size=(N_REPS, N_MEN))
  reps = MsmReplicates(
    odds=[odds[d] for d in draws], y=[y_c[d] for d in draws], ybar_t=np.zeros(N_REPS)
  )
  ybar_c = msm_bounds(odds, y_c, 1.0)[0] + shift
  ybar_c_reps = rng.normal(ybar_c, 0.3, N_REPS)
  return odds, y_c, ybar_c, reps, ybar_c_reps


# The near case: ybar_c sits 0.3 below the Lambda = 1 control mean.
odds, y_c, ybar_c, reps, ybar_c_reps = make_case(NEAR)
FAR_CASE = make_case(FAR)
BAND_CASE = make_case(BAND)
HIGH_CASE = make_case(HIGH)

# One replicate's odds and outcomes, under the names the plan's `kept_reps` test uses.
o, y = odds[:2], y_c[:2]


def covariate_frame() -> pl.DataFrame:
  """Retained men: 5 treated, 1 control, 6 comparison. u74 and u75 follow re74 and re75.

  Treated patterns (black, hisp, married, nodegree, u74, u75):
  - (1, 0, 0, 1, 1, 1): 2 treated, 2 comparison men.
  - (0, 1, 1, 0, 0, 0): Hispanic and married. No comparison man; one control man.
  - (1, 0, 0, 1, 1, 0): differs from the first only in u75. No comparison man.
  - (1, 0, 0, 0, 0, 0): 1 treated, 1 comparison man.
  One comparison man is Hispanic and unmarried and one is married and not Hispanic, both with
  the second pattern's other values. One comparison pattern, all zeros, has no treated man.

  Ranges, treated against comparison: age [20, 35] in [20, 50], equal minima; educ [8, 12]
  against [9, 16], below; re74 [0, 9] against [0, 5], above; re75 [0, 4] in [0, 4], equal at
  both ends. The control man's educ (5) and re74 (20) would cover the treated men if control men
  counted as comparison men.
  """
  rows = [
    # group, age, educ, black, hisp, married, nodegree, re74, re75
    ('treated', 20.0, 9.0, 1, 0, 0, 1, 0.0, 0.0),
    ('treated', 25.0, 10.0, 1, 0, 0, 1, 0.0, 0.0),
    ('treated', 30.0, 12.0, 0, 1, 1, 0, 2.0, 1.0),
    ('treated', 35.0, 8.0, 1, 0, 0, 1, 0.0, 4.0),
    ('treated', 28.0, 11.0, 1, 0, 0, 0, 9.0, 3.0),
    ('control', 33.0, 5.0, 0, 1, 1, 0, 20.0, 1.0),
    ('comparison', 20.0, 9.0, 1, 0, 0, 1, 0.0, 0.0),
    ('comparison', 50.0, 14.0, 1, 0, 0, 1, 0.0, 0.0),
    ('comparison', 40.0, 12.0, 0, 1, 0, 0, 2.0, 1.0),
    ('comparison', 45.0, 12.0, 0, 0, 1, 0, 2.0, 1.0),
    ('comparison', 30.0, 10.0, 1, 0, 0, 0, 5.0, 4.0),
    ('comparison', 22.0, 16.0, 0, 0, 0, 0, 1.0, 2.0),
  ]
  schema = ['group', 'age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 're75']
  return pl.DataFrame(rows, schema=schema, orient='row').with_columns(
    pl.col('group').cast(GROUP_DTYPE),
    pl.col('black', 'hisp', 'married', 'nodegree').cast(pl.Int8),
    pl.col('re74').eq(0).cast(pl.Int8).alias('u74'),
    pl.col('re75').eq(0).cast(pl.Int8).alias('u75'),
  )


frame = covariate_frame()


def two_point_reps(highs: list[float]) -> MsmReplicates:
  """One replicate per entry: odds (1, 1) and outcomes (0, high)."""
  n = len(highs)
  return MsmReplicates(
    odds=[np.ones(2) for _ in range(n)],
    y=[np.array([0.0, high]) for high in highs],
    ybar_t=np.zeros(n),
  )


# --- the plan's tests -------------------------------------------------------------------------


def test_lambda_one_is_the_standardized_difference():
  t = bound_test(odds, y_c, ybar_c, reps, ybar_c_reps, 1.0)
  assert t.b_minus == pytest.approx(t.b_plus)
  assert t.t_plus == pytest.approx(-t.t_minus)
  assert t.reject == (abs(t.b_plus) / t.sd_plus > Z_975)


def test_far_benchmark_rejects_at_one_and_accepts_later():  # ybar_c far below the A2 control mean
  assert bound_test(*FAR_CASE, 1.0).reject and not bound_test(*FAR_CASE, 3.0).reject


def test_lower_bound_first_acceptance():
  lb = lower_bound(*FAR_CASE)
  assert not bound_test(*FAR_CASE, lb).reject and bound_test(*FAR_CASE, lb - 2e-3).reject


def test_kept_reps():
  reps = MsmReplicates(odds=[o] * 3, y=[y] * 3, ybar_t=np.zeros(3), failed=(1, 3))
  assert kept_reps(reps).tolist() == [0, 2, 4]


def test_bound_test_rejects_misaligned_replicates():
  with pytest.raises(ValueError):
    bound_test(odds, y_c, ybar_c, reps, ybar_c_reps[:-1], 1.0)


def test_support_inclusion_flags_missing_pattern_and_refuses_outcome():
  out = support_inclusion(frame)  # one treated man is Hispanic and married; no comparison man is
  row = out.filter(pl.col('hisp').eq(1) & pl.col('married').eq(1))
  assert row.item(0, 'n_comparison') == 0
  assert out.filter(pl.col('covariate').eq('age')).item(0, 'inside')
  with pytest.raises(ValueError):
    support_inclusion(frame.with_columns(pl.lit(0.0).alias('re78')))


# --- bound_test -------------------------------------------------------------------------------


def test_bound_test_matches_its_definition():
  case_odds, case_y, case_ybar, case_reps, case_ybar_reps = FAR_CASE
  lam = 2.0
  nu_minus, nu_plus = msm_bounds(case_odds, case_y, lam)
  per_rep = np.array(
    [msm_bounds(a, b, lam) for a, b in zip(case_reps.odds, case_reps.y, strict=True)]
  )
  b_minus, b_plus = case_ybar - nu_plus, case_ybar - nu_minus
  sd_minus = float(np.std(case_ybar_reps - per_rep[:, 1], ddof=1))
  sd_plus = float(np.std(case_ybar_reps - per_rep[:, 0], ddof=1))
  t_minus, t_plus = -b_minus / sd_minus, b_plus / sd_plus
  t = bound_test(*FAR_CASE, lam)
  assert t.lam == lam
  assert t.b_minus == pytest.approx(b_minus, rel=1e-12)
  assert t.b_plus == pytest.approx(b_plus, rel=1e-12)
  assert t.sd_minus == pytest.approx(sd_minus, rel=1e-12)
  assert t.sd_plus == pytest.approx(sd_plus, rel=1e-12)
  assert t.t_minus == pytest.approx(t_minus, rel=1e-12)
  assert t.t_plus == pytest.approx(t_plus, rel=1e-12)
  assert t.t_plus < Z_025 < t.t_minus  # the low side rejects; the high side does not
  assert t.reject is (min(t_plus, t_minus) < Z_025)
  assert t.reject is True
  with pytest.raises(dataclasses.FrozenInstanceError):
    t.reject = False


def test_far_case_rejects_at_one_on_the_low_side():
  t = bound_test(*FAR_CASE, 1.0)
  assert t.b_plus < 0.0
  assert t.t_plus < Z_025 < 0.0 < t.t_minus


def test_high_benchmark_rejects_through_t_minus():
  t = bound_test(*HIGH_CASE, 1.0)
  assert t.t_minus < Z_025 < 0.0 < t.t_plus
  assert t.reject


def test_level_is_alpha_over_two():
  # |T| at Lambda = 1 is about 1.74: inside z_.975 = 1.96, outside z_.95 = 1.64.
  t = bound_test(*BAND_CASE, 1.0)
  assert abs(scipy.stats.norm.ppf(0.05)) < abs(t.t_plus) < Z_975
  assert not t.reject
  assert bound_test(*BAND_CASE, 1.0, alpha=0.10).reject


def test_reject_is_strict_at_the_critical_value():
  # Identical replicates give nu = 0.5 at Lambda = 1, and b_b = ybar_c_b - 0.5 = (-1, 0, 1),
  # so sd = 1 exactly and T+ = b+ = z_{alpha/2} exactly.
  rep_y, case_reps = np.array([0.0, 1.0]), two_point_reps([1.0, 1.0, 1.0])
  case_ybar_reps = np.array([-0.5, 0.5, 1.5])
  at = bound_test(np.ones(2), rep_y, 0.5 + Z_025, case_reps, case_ybar_reps, 1.0)
  assert at.sd_plus == 1.0 and at.t_plus == Z_025
  assert not at.reject
  below = np.nextafter(0.5 + Z_025, -math.inf)
  assert bound_test(np.ones(2), rep_y, below, case_reps, case_ybar_reps, 1.0).reject


# --- bound_test guards ------------------------------------------------------------------------


def test_bound_test_refuses_a_single_ybar_c_rep():
  # One value would broadcast over 50 replicates without the length check.
  with pytest.raises(ValueError, match='ybar_c_reps'):
    bound_test(odds, y_c, ybar_c, reps, ybar_c_reps[:1], 1.0)
  with pytest.raises(ValueError, match='ybar_c_reps'):
    bound_test(odds, y_c, ybar_c, reps, ybar_c_reps[:-1], 1.0)


def test_bound_test_needs_two_replicates():
  with pytest.raises(ValueError, match='at least 2'):
    bound_test(np.ones(2), np.array([0.0, 1.0]), 0.5, two_point_reps([1.0]), np.zeros(1), 1.0)


def test_bound_test_refuses_non_finite_means():
  with pytest.raises(ValueError, match='finite'):
    bound_test(odds, y_c, math.nan, reps, ybar_c_reps, 1.0)
  bad = ybar_c_reps.copy()
  bad[7] = math.nan
  with pytest.raises(ValueError, match='finite'):
    bound_test(odds, y_c, ybar_c, reps, bad, 1.0)


def test_bound_test_refuses_a_zero_sd():
  full_odds, full_y = np.ones(2), np.array([0.0, 5.0])
  # Both SDs 0: nu = 0.5 in every replicate at Lambda = 1, and ybar_c_b = 0.5.
  with pytest.raises(ValueError, match='SD'):
    bound_test(full_odds, full_y, 2.5, two_point_reps([1.0] * 3), np.full(3, 0.5), 1.0)
  # Outcomes (0, 5j) at Lambda = 2 give nu- = j and nu+ = 4j exactly, for j = 1, 2, 3.
  case_reps, j = two_point_reps([5.0, 10.0, 15.0]), np.array([1.0, 2.0, 3.0])
  # b-_b = ybar_c_b - 4j = 1 in every replicate: sd- = 0, sd+ = 3.
  with pytest.raises(ValueError, match='SD'):
    bound_test(full_odds, full_y, 2.5, case_reps, 4.0 * j + 1.0, 2.0)
  # b+_b = ybar_c_b - j = 1 in every replicate: sd+ = 0, sd- = 3.
  with pytest.raises(ValueError, match='SD'):
    bound_test(full_odds, full_y, 2.5, case_reps, j + 1.0, 2.0)


# --- lower_bound ------------------------------------------------------------------------------


def test_lower_bound_is_one_when_lambda_one_accepts():
  assert lower_bound(odds, y_c, ybar_c, reps, ybar_c_reps) == 1.0
  assert lower_bound(*BAND_CASE) == 1.0


def test_lower_bound_above_one_when_lambda_one_rejects():
  lb = lower_bound(*FAR_CASE)
  assert lb is not None and lb > 1.0
  band = lower_bound(*BAND_CASE, alpha=0.10)
  assert band is not None and band > 1.0


@pytest.mark.parametrize(
  ('case', 'alpha', 'tol', 'cap'),
  [
    (FAR_CASE, 0.05, 1e-3, 96.0),
    (FAR_CASE, 0.05, 0.5, 96.0),
    (FAR_CASE, 0.05, 1e-3, 2.0),
    (BAND_CASE, 0.10, 1e-3, 96.0),
  ],
)
def test_lower_bound_is_the_smallest_lambda_rule(case, alpha, tol, cap):
  def holds(lam: float) -> bool:
    return not bound_test(*case, lam, alpha).reject

  assert lower_bound(*case, alpha=alpha, tol=tol, cap=cap) == _smallest_lambda(holds, tol, cap)


def test_lower_bound_none_past_the_cap():
  assert lower_bound(*FAR_CASE, cap=2.0) is None


# --- kept_reps --------------------------------------------------------------------------------


def kept_and_failed(n_kept: int, failed: tuple[int, ...]) -> MsmReplicates:
  return MsmReplicates(
    odds=[np.ones(2)] * n_kept, y=[np.zeros(2)] * n_kept, ybar_t=np.zeros(n_kept), failed=failed
  )


def test_kept_reps_edges():
  assert kept_reps(kept_and_failed(3, ())).tolist() == [0, 1, 2]
  assert kept_reps(kept_and_failed(3, (0,))).tolist() == [1, 2, 3]
  assert kept_reps(kept_and_failed(3, (3,))).tolist() == [0, 1, 2]
  assert kept_reps(kept_and_failed(2, (0, 1))).tolist() == [2, 3]
  assert kept_reps(kept_and_failed(3, ())).dtype.kind == 'i'


# --- support_inclusion ------------------------------------------------------------------------

BINARY = ['black', 'hisp', 'married', 'nodegree', 'u74', 'u75']


def test_support_inclusion_columns():
  assert support_inclusion(frame).columns == [
    'covariate',
    *BINARY,
    'n_treated',
    'n_comparison',
    'treated_min',
    'treated_max',
    'comparison_min',
    'comparison_max',
    'inside',
  ]


def test_support_inclusion_patterns():
  out = support_inclusion(frame)
  patterns = out.filter(pl.col('covariate').is_null())
  assert patterns.select(*BINARY, 'n_treated', 'n_comparison', 'inside').rows() == [
    (0, 1, 1, 0, 0, 0, 1, 0, False),
    (1, 0, 0, 0, 0, 0, 1, 1, True),
    (1, 0, 0, 1, 1, 0, 1, 0, False),
    (1, 0, 0, 1, 1, 1, 2, 2, True),
  ]
  # The pattern rows come first, then the ranges.
  assert out.get_column('covariate').is_null().head(4).all()


def test_support_inclusion_ranges():
  ranges = support_inclusion(frame).filter(pl.col('covariate').is_not_null())
  cols = ['covariate', 'treated_min', 'treated_max', 'comparison_min', 'comparison_max', 'inside']
  assert ranges.select(cols).rows() == [
    ('age', 20.0, 35.0, 20.0, 50.0, True),
    ('educ', 8.0, 12.0, 9.0, 16.0, False),
    ('re74', 0.0, 9.0, 0.0, 5.0, False),
    ('re75', 0.0, 4.0, 0.0, 4.0, True),
  ]


def test_support_inclusion_needs_treated_and_comparison_men():
  group = pl.col('group').cast(pl.String)
  with pytest.raises(ValueError, match='comparison'):
    support_inclusion(frame.filter(group.ne('comparison')))
  with pytest.raises(ValueError, match='treated'):
    support_inclusion(frame.filter(group.ne('treated')))
