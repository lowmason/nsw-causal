"""Tests for the covariate audit functions, on synthetic frames only."""

import math

import numpy as np
import polars as pl
import pytest

from nsw_causal.audit import (
  BalanceResult,
  ceiling_mass,
  covariate_means,
  permutation_balance,
  zero_counts,
)
from nsw_causal.nsw import SAMPLE_DTYPE

MEAN_COLS = ['age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 're75', 'u74', 'u75']


def make_frame(
  samples: list[str],
  a: list[int] | None = None,
  **cols: list[float],
) -> pl.DataFrame:
  """A frame in the shared schema's shape. Columns not given are filled with zeros."""
  n = len(samples)
  data: dict[str, list] = {
    'sample': samples,
    's': [int(sample in ('treated', 'control')) for sample in samples],
    'a': a if a is not None else [int(sample == 'treated') for sample in samples],
  }
  for col in MEAN_COLS:
    data[col] = cols.get(col, [0.0] * n)
  return (
    pl.DataFrame(data)
    .with_columns(pl.col('sample').cast(SAMPLE_DTYPE))
    .with_columns(pl.int_range(pl.len()).over('sample').alias('row'))
  )


def nsw_frame(x: np.ndarray, a: np.ndarray, names: tuple[str, ...] = ('age', 'educ')):
  """NSW rows only: `x` columns land in `names`, `a` is the 0/1 label."""
  samples = ['treated' if label else 'control' for label in a]
  cols = {name: x[:, i].tolist() for i, name in enumerate(names)}
  return make_frame(samples, a=a.tolist(), **cols)


def t2_reference(x: np.ndarray, a: np.ndarray) -> float:
  """Hotelling's T^2 with the pooled covariance, from the textbook formula."""
  x1, x0 = x[a == 1], x[a == 0]
  n1, n0 = len(x1), len(x0)
  pooled = ((n1 - 1) * np.cov(x1.T) + (n0 - 1) * np.cov(x0.T)) / (n1 + n0 - 2)
  diff = x1.mean(axis=0) - x0.mean(axis=0)
  return float(n1 * n0 / (n1 + n0) * diff @ np.linalg.solve(np.atleast_2d(pooled), diff))


def random_nsw(seed: int, n: int = 400, shift: float = 0.0):
  rng = np.random.default_rng(seed)
  a = rng.permutation(np.arange(n) % 2)
  x = rng.normal(size=(n, 2))
  x[:, 0] += shift * a
  return x, a


# --- plan tests -------------------------------------------------------------------------


def test_permutation_balance_null_not_small():
  x, a = random_nsw(seed=1)
  res = permutation_balance(nsw_frame(x, a), ['age', 'educ'], n_perm=999, seed=7)
  assert res.p_value > 0.05


def test_permutation_balance_detects_shift():
  x, a = random_nsw(seed=2, shift=0.5)
  res = permutation_balance(nsw_frame(x, a), ['age', 'educ'], n_perm=999, seed=7)
  assert res.p_value < 0.01


def test_permutation_balance_reproducible():
  x, a = random_nsw(seed=3, n=100)
  frame = nsw_frame(x, a)
  first = permutation_balance(frame, ['age', 'educ'], n_perm=199, seed=11)
  second = permutation_balance(frame, ['age', 'educ'], n_perm=199, seed=11)
  assert first == second


def test_ceiling_mass_counts_ties():
  # treated max 100.0 twice, 99.5 within $1, 98.9 outside; cps max 50.0 once.
  frame = make_frame(
    ['treated'] * 5 + ['cps'] * 2,
    re74=[100.0, 100.0, 99.5, 98.9, 0.0, 50.0, 10.0],
  )
  out = ceiling_mass(frame, 're74')
  assert out.columns == ['sample', 'maximum', 'n_at_max', 'n_within_1']
  assert out['sample'].to_list() == ['treated', 'cps']
  assert out['maximum'].to_list() == [100.0, 50.0]
  assert out['n_at_max'].to_list() == [2, 1]
  assert out['n_within_1'].to_list() == [3, 1]


def test_zero_counts_and_means_sorted():
  # Rows given out of sample order: psid, treated, cps, treated.
  frame = make_frame(
    ['psid', 'treated', 'cps', 'treated'],
    age=[40.0, 20.0, 30.0, 22.0],
    re74=[0.0, 0.0, 5.0, 3.0],
    re75=[1.0, 0.0, 0.0, 0.0],
    u74=[1.0, 1.0, 0.0, 0.0],
    u75=[0.0, 1.0, 1.0, 1.0],
  )
  means = covariate_means(frame)
  assert means.columns == ['sample', *MEAN_COLS]
  assert means['sample'].to_list() == ['treated', 'cps', 'psid']
  assert means['age'].to_list() == [21.0, 30.0, 40.0]
  assert means['re74'].to_list() == [1.5, 5.0, 0.0]
  zeros = zero_counts(frame)
  assert zeros.columns == ['sample', 'col', 'n_zero', 'share']
  assert zeros['sample'].to_list() == ['treated'] * 2 + ['cps'] * 2 + ['psid'] * 2
  assert zeros['col'].to_list() == ['re74', 're75'] * 3
  assert zeros['n_zero'].to_list() == [1, 2, 0, 1, 1, 0]
  assert zeros['share'].to_list() == [0.5, 1.0, 0.0, 1.0, 1.0, 0.0]


# --- added tests ------------------------------------------------------------------------


def test_balance_result_fields_record_inputs():
  x, a = random_nsw(seed=4, n=60)
  res = permutation_balance(nsw_frame(x, a), ['age', 'educ'], n_perm=49, seed=5)
  assert isinstance(res, BalanceResult)
  assert (res.n_perm, res.seed) == (49, 5)


def test_statistic_matches_textbook_hotelling():
  x, a = random_nsw(seed=5, n=80, shift=0.3)
  res = permutation_balance(nsw_frame(x, a), ['age', 'educ'], n_perm=9, seed=1)
  assert math.isclose(res.stat, t2_reference(x, a), rel_tol=1e-9)


def test_statistic_single_column_is_squared_t():
  # One covariate: T^2 is the squared pooled two-sample t statistic.
  x, a = random_nsw(seed=6, n=50, shift=0.4)
  res = permutation_balance(nsw_frame(x[:, :1], a, ('age',)), ['age'], n_perm=9, seed=1)
  assert math.isclose(res.stat, t2_reference(x[:, :1], a), rel_tol=1e-9)


def test_statistic_uses_requested_columns_only():
  x, a = random_nsw(seed=7, n=60, shift=0.4)
  frame = nsw_frame(x, a).with_columns(pl.col('educ').mul(100.0).add(pl.col('age')).alias('re75'))
  res = permutation_balance(frame, ['age'], n_perm=9, seed=1)
  assert math.isclose(res.stat, t2_reference(x[:, :1], a), rel_tol=1e-9)


def test_p_value_is_plus_one_ratio_matching_brute_force():
  # Re-draw the permutations by the brief's scheme, over rows in `sample, row` order.
  x, a = random_nsw(seed=8, n=40, shift=0.6)
  frame = nsw_frame(x, a)
  n_perm, seed = 99, 3
  res = permutation_balance(frame, ['age', 'educ'], n_perm=n_perm, seed=seed)
  ordered = frame.sort('sample', 'row')
  xs = ordered.select('age', 'educ').to_numpy()
  as_ = ordered['a'].to_numpy()
  rng = np.random.default_rng(seed)
  labels = rng.permuted(np.tile(as_, (n_perm, 1)), axis=1)
  count = sum(t2_reference(xs, label) >= res.stat * (1 - 1e-9) for label in labels)
  assert res.p_value == (1 + count) / (1 + n_perm)


def test_p_value_floor_and_ceiling():
  # A huge shift: no permutation reaches the observed T^2, so p is the floor.
  x, a = random_nsw(seed=9, n=60, shift=8.0)
  res = permutation_balance(nsw_frame(x, a), ['age', 'educ'], n_perm=99, seed=2)
  assert res.p_value == 1 / 100


def test_p_value_counts_ties_with_the_observed_statistic():
  # Equal arm means: the observed T^2 is exactly zero, so every permuted T^2 ties or beats it.
  x = np.array([[1.0], [2.0], [3.0], [4.0]] * 2)
  a = np.array([1, 0, 0, 1] * 2)
  res = permutation_balance(nsw_frame(x, a, ('age',)), ['age'], n_perm=99, seed=4)
  assert res.stat == pytest.approx(0.0, abs=1e-12)
  assert res.p_value == 1.0


def test_permutation_is_within_nsw_only():
  # CPS and PSID rows, whatever their covariates, change nothing.
  x, a = random_nsw(seed=10, n=60, shift=0.3)
  base = nsw_frame(x, a)
  extra = make_frame(['cps'] * 5 + ['psid'] * 5, age=[900.0] * 10, educ=[-50.0] * 10)
  mixed = pl.concat([base, extra]).sample(fraction=1.0, shuffle=True, seed=1)
  plain = permutation_balance(base, ['age', 'educ'], n_perm=99, seed=6)
  both = permutation_balance(mixed, ['age', 'educ'], n_perm=99, seed=6)
  assert math.isclose(plain.stat, both.stat, rel_tol=1e-9)
  assert plain.p_value == both.p_value


def test_row_order_does_not_change_the_result():
  x, a = random_nsw(seed=11, n=60, shift=0.3)
  frame = nsw_frame(x, a)
  shuffled = frame.sample(fraction=1.0, shuffle=True, seed=2)
  one = permutation_balance(frame, ['age', 'educ'], n_perm=99, seed=1)
  two = permutation_balance(shuffled, ['age', 'educ'], n_perm=99, seed=1)
  assert math.isclose(one.stat, two.stat, rel_tol=1e-9)
  assert one.p_value == two.p_value


def test_different_seeds_give_different_permutations():
  x, a = random_nsw(seed=12, n=40, shift=0.3)
  frame = nsw_frame(x, a)
  ps = {permutation_balance(frame, ['age', 'educ'], n_perm=99, seed=s).p_value for s in range(8)}
  assert len(ps) > 1


@pytest.mark.parametrize('arm', [0, 1])
def test_empty_arm_raises(arm):
  x, a = random_nsw(seed=13, n=20)
  frame = nsw_frame(x, a).filter(pl.col('a').eq(arm))
  with pytest.raises(ValueError, match='both arms'):
    permutation_balance(frame, ['age', 'educ'], n_perm=9, seed=1)


def test_no_nsw_rows_raises():
  frame = make_frame(['cps', 'psid', 'cps'], a=[0, 0, 0], age=[1.0, 2.0, 3.0])
  with pytest.raises(ValueError, match='both arms'):
    permutation_balance(frame, ['age'], n_perm=9, seed=1)


def test_nonpositive_n_perm_raises():
  x, a = random_nsw(seed=14, n=20)
  with pytest.raises(ValueError, match='n_perm'):
    permutation_balance(nsw_frame(x, a), ['age'], n_perm=0, seed=1)


def test_constant_column_raises_singular():
  x, a = random_nsw(seed=15, n=30)
  x[:, 1] = 4.0
  with pytest.raises(ValueError, match='singular'):
    permutation_balance(nsw_frame(x, a), ['age', 'educ'], n_perm=9, seed=1)


def test_ceiling_mass_boundary_exactly_one_below_counts():
  frame = make_frame(['cps'] * 4, re75=[1000.0, 999.0, 998.99, 5.0])
  out = ceiling_mass(frame, 're75')
  assert out['n_at_max'].to_list() == [1]
  assert out['n_within_1'].to_list() == [2]


def test_ceiling_mass_sorted_and_per_sample_maximum():
  frame = make_frame(['psid', 'cps', 'psid', 'control'], re74=[7.0, 70.0, 7.0, 700.0])
  out = ceiling_mass(frame, 're74')
  assert out['sample'].to_list() == ['control', 'cps', 'psid']
  assert out['maximum'].to_list() == [700.0, 70.0, 7.0]
  assert out['n_at_max'].to_list() == [1, 1, 2]
  assert out['n_within_1'].to_list() == [1, 1, 2]


def test_zero_counts_custom_columns_and_empty_sample_absent():
  frame = make_frame(['cps', 'cps', 'cps'], age=[0.0, 0.0, 4.0], educ=[1.0, 2.0, 3.0])
  out = zero_counts(frame, cols=('age', 'educ'))
  assert out['sample'].to_list() == ['cps', 'cps']
  assert out['col'].to_list() == ['age', 'educ']
  assert out['n_zero'].to_list() == [2, 0]
  assert out['share'].to_list() == pytest.approx([2 / 3, 0.0])


def test_covariate_means_single_row_sample():
  frame = make_frame(['psid'], age=[41.0], u74=[1.0])
  out = covariate_means(frame)
  assert out.height == 1
  assert out['age'].to_list() == [41.0]
  assert out['u74'].to_list() == [1.0]


def test_statistic_with_unequal_arms_matches_textbook():
  rng = np.random.default_rng(21)
  a = np.array([1] * 12 + [0] * 48)
  x = rng.normal(size=(60, 3)) + 0.4 * a[:, None]
  frame = nsw_frame(x, a, ('age', 'educ', 're75'))
  res = permutation_balance(frame, ['age', 'educ', 're75'], n_perm=9, seed=1)
  assert math.isclose(res.stat, t2_reference(x, a), rel_tol=1e-9)


def test_zero_counts_only_exact_zeros_count():
  frame = make_frame(['cps'] * 4, age=[-1.0, 0.0, 0.5, 0.0])
  out = zero_counts(frame, cols=('age',))
  assert out['n_zero'].to_list() == [2]
  assert out['share'].to_list() == [0.5]


def test_zero_counts_sorted_by_sample_then_column_whatever_the_argument_order():
  frame = make_frame(
    ['psid', 'cps', 'treated', 'psid', 'cps', 'treated'],
    re74=[0.0] * 6,
    re75=[1.0] * 6,
    age=[0.0] * 6,
  )
  out = zero_counts(frame, cols=('re75', 'age', 're74'))
  assert out['sample'].to_list() == ['treated'] * 3 + ['cps'] * 3 + ['psid'] * 3
  assert out['col'].to_list() == ['age', 're74', 're75'] * 3
