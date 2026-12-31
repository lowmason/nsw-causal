"""Tests for the studentized and BCa intervals of Stage 6 (synthetic data only)."""

import math

import numpy as np
import pytest
import scipy.stats

from nsw_causal.bootstrap import percentile_ci
from nsw_causal.intervals import LEVELS, METHODS, acceleration, bca_ci, studentized_ci


def test_acceleration_equals_jackknife_for_a_mean():
  x = np.random.default_rng(1).gamma(2.0, size=40)
  loo = (x.sum() - x) / (x.size - 1)
  L = loo.mean() - loo
  jack = np.sum(L**3) / (6 * np.sum(L**2) ** 1.5)
  assert acceleration((x - x.mean()) / x.size) == pytest.approx(jack, rel=1e-12)


def test_bca_matches_scipy_on_a_mean():
  x = np.random.default_rng(2).lognormal(size=60)
  res = scipy.stats.bootstrap(
    (x,),
    np.mean,
    method='BCa',
    n_resamples=1999,
    confidence_level=0.95,
    rng=np.random.default_rng(3),
  )
  lo, hi = bca_ci(x.mean(), res.bootstrap_distribution, acceleration((x - x.mean()) / x.size), 0.95)
  assert (lo, hi) == pytest.approx(tuple(res.confidence_interval), abs=1e-9)


def test_bca_reduces_to_percentile():
  draws = np.random.default_rng(4).permutation(np.arange(1000.0))
  assert bca_ci(499.5, draws, 0.0, 0.90) == pytest.approx(percentile_ci(draws, 0.90), abs=1e-12)


def test_bca_not_formed_when_all_draws_on_one_side():
  assert all(math.isnan(v) for v in bca_ci(0.0, np.arange(1.0, 50.0), 0.0, 0.95))


def test_studentized_orientation():
  t = np.r_[np.linspace(-1.0, 0.0, 90), np.linspace(0.0, 8.0, 10)]  # long upper tail of t
  lo, hi = studentized_ci(1.0, 0.5, 1.0 + 0.5 * t, np.full(t.size, 0.5), 0.95)
  assert 1.0 - lo > hi - 1.0
  assert lo == pytest.approx(1.0 - np.quantile(t, 0.975) * 0.5)


def test_studentized_drops_bad_pairs():
  draws = np.array([1.0, np.nan, 2.0, 3.0])
  se = np.array([1.0, 1.0, 0.0, 1.0])
  # only pairs 0 and 3 count; fewer than 2 pairs -> (nan, nan)
  lo, hi = studentized_ci(2.0, 1.0, draws, se, 0.90)
  t = np.array([-1.0, 1.0])
  assert lo == pytest.approx(2.0 - np.quantile(t, 0.95))
  assert hi == pytest.approx(2.0 - np.quantile(t, 0.05))
  one = studentized_ci(2.0, 1.0, draws[:2], se[:2], 0.90)
  assert all(math.isnan(v) for v in one)
  neg = studentized_ci(2.0, 1.0, np.array([1.0, 2.0, 3.0]), np.array([1.0, -1.0, np.inf]), 0.9)
  assert all(math.isnan(v) for v in neg)


def test_bca_drops_nonfinite_draws_and_needs_two():
  draws = np.random.default_rng(5).normal(size=200)
  padded = np.r_[draws, np.nan, np.inf, -np.inf]
  assert bca_ci(0.1, padded, 0.05, 0.9) == pytest.approx(bca_ci(0.1, draws, 0.05, 0.9))
  assert all(math.isnan(v) for v in bca_ci(0.0, np.array([1.0, np.nan]), 0.0, 0.9))


def test_bca_tie_rule_counts_half_of_ties():
  # 3 below, 4 equal, 3 above: p0 = (3 + 7) / 20 = 0.5, so z0 = 0 and BCa is the percentile
  draws = np.array([0.0, 1.0, 2.0] + [5.0] * 4 + [8.0, 9.0, 10.0])
  assert bca_ci(5.0, draws, 0.0, 0.9) == pytest.approx(percentile_ci(draws, 0.9), abs=1e-12)


def test_bca_acceleration_and_bias_shift_the_interval():
  draws = np.random.default_rng(6).normal(size=1000)
  base = bca_ci(0.3, draws, 0.0, 0.95)
  acc = bca_ci(0.3, draws, 0.1, 0.95)
  assert acc[0] > base[0] and acc[1] > base[1]
  assert base[0] < base[1]


def test_constants():
  assert METHODS == ('pct', 'stud', 'bca')
  assert LEVELS == (0.90, 0.95)


def test_studentized_scales_each_draw_by_its_own_se():
  draws = np.array([2.0, 4.0, 3.0])
  se_draws = np.array([1.0, 2.0, 4.0])
  # t = (draws - 1) / se_draws = [1, 1.5, 0.5]; the point se only scales the result
  lo, hi = studentized_ci(1.0, 10.0, draws, se_draws, 0.90)
  t = np.array([1.0, 1.5, 0.5])
  assert lo == pytest.approx(1.0 - np.quantile(t, 0.95) * 10.0)
  assert hi == pytest.approx(1.0 - np.quantile(t, 0.05) * 10.0)


def test_bca_needs_two_finite_draws_even_when_p0_is_inside():
  assert all(math.isnan(v) for v in bca_ci(1.0, np.array([1.0, np.nan]), 0.0, 0.9))
  assert all(math.isnan(v) for v in bca_ci(1.0, np.array([1.0]), 0.0, 0.9))


def test_bca_not_formed_when_all_draws_below_the_point():
  assert all(math.isnan(v) for v in bca_ci(100.0, np.arange(1.0, 50.0), 0.0, 0.95))
