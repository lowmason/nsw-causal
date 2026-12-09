"""Tests for `frw`: the weight law, the resampler, count weights and the D4 agreement rule.

Cheap statistics only. Nothing here fits an arm; `tests/test_frw_stat.py` does that.
"""

import math

import numpy as np
import pytest
from polars.testing import assert_frame_equal

from nsw_causal.bootstrap import percentile_ci, stratified_bootstrap
from nsw_causal.frw import (
  Agreement,
  agreement,
  count_weights,
  endpoint_mc_se,
  frw_bootstrap,
  frw_weights,
)

VALUES = np.linspace(1.0, 9.0, 34) ** 2


@pytest.fixture
def groups():
  """Three groups of different sizes at positions 0 to 33."""
  return {
    'treated': np.arange(0, 6),
    'control': np.arange(6, 14),
    'comparison': np.arange(14, 34),
  }


@pytest.fixture
def stat(groups):
  """The weighted mean of a fixed vector in each group. It never returns NaN."""

  def stat(w):
    return {
      f'm_{key}': float(np.average(VALUES[groups[key]], weights=w[key])) for key in sorted(groups)
    }

  return stat


@pytest.fixture
def rng():
  return np.random.default_rng(20261208)


def reference_endpoint_se(values, level, n_resample, seed):
  """D4 by hand: the SD (ddof 1) of each endpoint over resamples with replacement."""
  rng = np.random.default_rng(seed)
  ends = np.array(
    [
      percentile_ci(rng.choice(values, size=values.size, replace=True), level)
      for _ in range(n_resample)
    ]
  )
  return float(ends[:, 0].std(ddof=1)), float(ends[:, 1].std(ddof=1))


# --- frw_weights ----------------------------------------------------------------------------


def test_frw_weights_have_mean_one_in_each_group():
  w = frw_weights({'treated': 7, 'control': 50, 'comparison': 300}, np.random.default_rng(1))
  assert all(v.mean() == pytest.approx(1.0) and (v > 0).all() for v in w.values())


def test_frw_weights_are_exponential_draws_over_the_group_mean_in_sorted_key_order():
  sizes = {'treated': 7, 'control': 50, 'comparison': 300}
  w = frw_weights(sizes, np.random.default_rng(5))
  assert list(w) == ['comparison', 'control', 'treated']
  rng = np.random.default_rng(5)
  for key in ('comparison', 'control', 'treated'):
    draws = rng.exponential(1.0, sizes[key])
    assert w[key].shape == (sizes[key],)
    np.testing.assert_allclose(w[key], draws / draws.mean(), rtol=1e-12)


def test_frw_weights_do_not_depend_on_the_order_of_the_sizes():
  one = frw_weights({'treated': 7, 'control': 50, 'comparison': 30}, np.random.default_rng(2))
  two = frw_weights({'comparison': 30, 'control': 50, 'treated': 7}, np.random.default_rng(2))
  for key in one:
    np.testing.assert_array_equal(one[key], two[key])


def test_frw_weights_before_scaling_are_unit_exponential_draws():
  # Exp(1) has variance 1 once scaled to mean 1. Uniform draws give 1/3 and Gamma(2) gives 1/2.
  w = frw_weights({'comparison': 100_000}, np.random.default_rng(3))['comparison']
  assert w.var() == pytest.approx(1.0, abs=0.05)
  assert (w > 0).all()


def test_frw_weights_for_one_man_are_one():
  w = frw_weights({'treated': 1, 'control': 3}, np.random.default_rng(4))
  np.testing.assert_array_equal(w['treated'], [1.0])


def test_frw_weights_reject_an_empty_group():
  with pytest.raises(ValueError, match='control'):
    frw_weights({'treated': 3, 'control': 0}, np.random.default_rng(4))


# --- frw_bootstrap --------------------------------------------------------------------------


def test_frw_bootstrap_is_reproducible_and_order_free(groups, stat):
  assert_frame_equal(frw_bootstrap(groups, stat, 5, seed=3), frw_bootstrap(groups, stat, 5, seed=3))
  # replicate 2 is the same whether 3 or 5 replicates are drawn
  assert frw_bootstrap(groups, stat, 5, seed=3).row(2) == frw_bootstrap(
    groups, stat, 3, seed=3
  ).row(2)


def test_frw_bootstrap_gives_replicate_r_the_weights_of_child_r(groups):
  # One sequential rng for all replicates would also pass the order-free test above.
  seen = []

  def record(w):
    seen.append({key: v.copy() for key, v in w.items()})
    return {'x': 0.0}

  frw_bootstrap(groups, record, 4, seed=3)
  children = np.random.SeedSequence(3).spawn(4)
  assert len(seen) == 4
  for rep, child in enumerate(children):
    rng = np.random.default_rng(child)
    for key in sorted(groups):
      draws = rng.exponential(1.0, len(groups[key]))
      assert seen[rep][key].shape == (len(groups[key]),)
      np.testing.assert_allclose(seen[rep][key], draws / draws.mean(), rtol=1e-12)


def test_frw_bootstrap_gives_every_group_weights_of_mean_one_in_every_replicate(groups):
  def means(w):
    return {f'mean_{key}': float(w[key].mean()) for key in sorted(w)}

  draws = frw_bootstrap(groups, means, 25, seed=7)
  for key in groups:
    np.testing.assert_allclose(draws.get_column(f'mean_{key}').to_numpy(), 1.0, rtol=1e-12)


def test_frw_bootstrap_returns_rep_first_then_the_stat_keys_sorted_by_rep(groups, stat):
  draws = frw_bootstrap(groups, stat, 6, seed=3)
  assert draws.columns == ['rep', 'm_comparison', 'm_control', 'm_treated']
  assert draws.get_column('rep').to_list() == [0, 1, 2, 3, 4, 5]
  assert draws.get_column('m_treated').n_unique() == 6


def test_frw_bootstrap_draws_2000_replicates_by_default(groups, stat):
  assert frw_bootstrap(groups, stat, seed=3).height == 2000


def test_frw_bootstrap_keeps_a_replicate_whose_statistic_is_nan(groups):
  def stat(w):
    return {'x': math.nan if w['treated'][0] > 1.0 else 1.0}

  draws = frw_bootstrap(groups, stat, 40, seed=3)
  assert draws.height == 40
  assert 0 < draws.get_column('x').is_nan().sum() < 40


# --- count_weights --------------------------------------------------------------------------


def test_count_weights_count_each_position_in_the_order_of_its_group():
  groups = {'treated': np.array([2, 4, 6]), 'control': np.array([0, 1])}
  draw = {'treated': np.array([4, 4, 2]), 'control': np.array([1, 1])}
  w = count_weights(groups, draw)
  assert list(w) == ['treated', 'control']
  np.testing.assert_array_equal(w['treated'], [1.0, 2.0, 0.0])
  np.testing.assert_array_equal(w['control'], [0.0, 2.0])
  assert all(v.dtype == np.float64 for v in w.values())


def test_count_weights_follow_the_group_order_when_the_positions_are_not_sorted():
  groups = {'a': np.array([9, 3, 5])}
  w = count_weights(groups, {'a': np.array([5, 9, 9])})
  np.testing.assert_array_equal(w['a'], [2.0, 0.0, 1.0])


def test_count_weights_reject_a_position_outside_the_group():
  groups = {'a': np.array([9, 3, 5])}
  with pytest.raises(ValueError, match='a'):
    count_weights(groups, {'a': np.array([5, 4, 9])})


def test_count_weights_of_a_stratified_draw_give_its_weighted_mean(groups):
  seen = []

  def record(draw):
    seen.append(draw)
    return {'x': 0.0}

  stratified_bootstrap(groups, record, 1, seed=20261209)
  draw = seen[0]
  w = count_weights(groups, draw)
  for key in groups:
    assert w[key].sum() == len(groups[key])
    assert np.average(VALUES[groups[key]], weights=w[key]) == pytest.approx(
      VALUES[draw[key]].mean(), abs=1e-12
    )


# --- endpoint_mc_se -------------------------------------------------------------------------


@pytest.mark.parametrize('level', [0.90, 0.95])
def test_endpoint_mc_se_is_the_sd_of_each_endpoint_over_resamples(rng, level):
  values = rng.exponential(size=300)
  expected = reference_endpoint_se(values, level, 200, 20261218)
  got = endpoint_mc_se(values, level, n_resample=200, seed=20261218)
  assert got == pytest.approx(expected, rel=1e-9)
  assert got[0] != got[1]


def test_endpoint_mc_se_resamples_1000_times_by_default(rng):
  values = rng.normal(size=300)
  assert endpoint_mc_se(values, 0.95, seed=20261218) == endpoint_mc_se(
    values, 0.95, n_resample=1000, seed=20261218
  )


def test_endpoint_mc_se_depends_on_the_seed_and_repeats_for_one_seed(rng):
  values = rng.normal(size=300)
  one = endpoint_mc_se(values, 0.95, n_resample=100, seed=1)
  assert one == endpoint_mc_se(values, 0.95, n_resample=100, seed=1)
  assert one != endpoint_mc_se(values, 0.95, n_resample=100, seed=2)


def test_endpoint_mc_se_has_the_size_of_a_quantile_standard_error(rng):
  # SE of the 2.5% quantile of N(0, 1) with n = 2000 is sqrt(p (1 - p) / n) / f(q) = 0.060.
  se_lo, se_hi = endpoint_mc_se(rng.normal(size=2000), 0.95, seed=20261218)
  assert 0.04 < se_lo < 0.09
  assert 0.04 < se_hi < 0.09


def test_endpoint_mc_se_of_a_constant_is_zero():
  assert endpoint_mc_se(np.full(50, 2.5), 0.95, seed=1) == (0.0, 0.0)


# --- agreement ------------------------------------------------------------------------------


def test_agreement_accepts_two_draws_of_one_law_and_rejects_a_shift(rng):
  a, b = rng.normal(size=2000), rng.normal(size=2000)
  assert agreement('x', a, b, 0.95, seed=20261218).ok
  assert not agreement('x', a, b + 1.0, 0.95, seed=20261218).ok


def test_agreement_rejects_a_shift_down_as_well_as_up(rng):
  a, b = rng.normal(size=2000), rng.normal(size=2000)
  assert not agreement('x', a, b - 1.0, 0.95, seed=20261218).ok


def test_agreement_reports_the_endpoints_and_the_d4_tolerances(rng):
  frozen, frw = rng.exponential(size=2000), 1.05 * rng.exponential(size=300)
  level, seed = 0.90, 20261218
  got = agreement('att_A2', frozen, frw, level, seed=seed)
  f_lo, f_hi = percentile_ci(frozen, level)
  w_lo, w_hi = percentile_ci(frw, level)
  sf_lo, sf_hi = reference_endpoint_se(frozen, level, 1000, seed)
  sw_lo, sw_hi = reference_endpoint_se(frw, level, 1000, seed)
  assert (got.column, got.level) == ('att_A2', level)
  assert got.frozen_lo == pytest.approx(f_lo, rel=1e-12)
  assert got.frozen_hi == pytest.approx(f_hi, rel=1e-12)
  assert got.frw_lo == pytest.approx(w_lo, rel=1e-12)
  assert got.frw_hi == pytest.approx(w_hi, rel=1e-12)
  assert got.tol_lo == pytest.approx(3.0 * math.hypot(sf_lo, sw_lo), rel=1e-9)
  assert got.tol_hi == pytest.approx(3.0 * math.hypot(sf_hi, sw_hi), rel=1e-9)
  assert got.ok == (abs(w_lo - f_lo) <= got.tol_lo and abs(w_hi - f_hi) <= got.tol_hi)
  assert isinstance(got, Agreement)


def test_agreement_takes_the_multiplier_k(rng):
  a, b = rng.normal(size=2000), rng.normal(size=2000)
  assert agreement('x', a, b + 1.0, 0.95, k=100.0, seed=20261218).ok
  assert not agreement('x', a, b, 0.95, k=0.0, seed=20261218).ok
  loose, tight = (agreement('x', a, b, 0.95, k=k, seed=20261218) for k in (6.0, 3.0))
  assert loose.tol_lo == pytest.approx(2 * tight.tol_lo, rel=1e-12)
  assert loose.tol_hi == pytest.approx(2 * tight.tol_hi, rel=1e-12)


def test_agreement_drops_the_non_finite_replicates_from_both_draws(rng):
  # NaN marks a failed replicate. `summarize_boot` also leaves out an infinite value.
  a, b = rng.normal(size=500), rng.normal(size=500)
  with_nan_a = np.insert(a, [3, 40], [np.nan, np.inf])
  with_nan_b = np.append(b, [np.nan, -np.inf, np.nan])
  assert agreement('x', with_nan_a, with_nan_b, 0.95, seed=1) == agreement('x', a, b, 0.95, seed=1)


def test_agreement_fails_when_only_the_upper_endpoint_moves(rng):
  a = rng.normal(size=2000)
  stretched = np.where(a > 0, 3.0 * a, a)  # the lower endpoint is untouched
  got = agreement('x', a, stretched, 0.95, seed=20261218)
  assert abs(got.frw_lo - got.frozen_lo) <= got.tol_lo
  assert abs(got.frw_hi - got.frozen_hi) > got.tol_hi
  assert not got.ok


def test_agreement_fails_when_only_the_lower_endpoint_moves(rng):
  a = rng.normal(size=2000)
  stretched = np.where(a < 0, 3.0 * a, a)  # the upper endpoint is untouched
  got = agreement('x', a, stretched, 0.95, seed=20261218)
  assert abs(got.frw_hi - got.frozen_hi) <= got.tol_hi
  assert abs(got.frw_lo - got.frozen_lo) > got.tol_lo
  assert not got.ok


def test_agreement_accepts_equal_constant_draws():
  # No Monte Carlo error and no difference: the tolerance is 0 and the gap is 0.
  got = agreement('x', np.full(50, 2.0), np.full(80, 2.0), 0.95, seed=1)
  assert (got.tol_lo, got.tol_hi) == (0.0, 0.0)
  assert got.ok


def test_agreement_is_a_frozen_record(rng):
  got = agreement('x', rng.normal(size=100), rng.normal(size=100), 0.95, seed=1)
  with pytest.raises(AttributeError):
    got.ok = False  # type: ignore[misc]
