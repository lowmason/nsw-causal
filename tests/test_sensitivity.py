"""Tests for `sensitivity`, the marginal sensitivity model for A2 (spec §9; memo lines 470-540).

Synthetic data only. No real file is read.
"""

import itertools
import math

import numpy as np
import polars as pl
import pytest

from nsw_causal import arms as arm_module
from nsw_causal import sensitivity
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.design import CONFIG
from nsw_causal.realdata import arm_stat, bootstrap_groups, retained_frame, summarize_boot
from nsw_causal.sensitivity import (
  GRID,
  REDUCED_TERMS,
  MsmReplicates,
  calibration_ratios,
  ci_lambda,
  collect_replicates,
  lambda_b,
  lambda_star,
  msm_bounds,
)
from nsw_causal.trim import LogisticConvergenceError, fit_logistic
from tests.test_realdata import DROPPED, SIZES, make_covariates, make_region, make_y

LAMBDAS = (1.3, 2.0, 4.5)
REAL_A2_ODDS = arm_module.a2_odds


@pytest.fixture(scope='module')
def frame() -> pl.DataFrame:
  covariates = make_covariates(SIZES, 20261207)
  return retained_frame(covariates, make_region(covariates, DROPPED))


def vertex_bounds(odds: np.ndarray, y: np.ndarray, lam: float) -> tuple[float, float]:
  """min and max of sum(o h y) / sum(o h) over all 2^n vertices h of [1/lam, lam]^n."""
  values = []
  for corner in itertools.product((1.0 / lam, lam), repeat=odds.size):
    w = odds * np.asarray(corner)
    values.append(float(w @ y / w.sum()))
  return min(values), max(values)


def tied_data(seed: int) -> tuple[np.ndarray, np.ndarray]:
  """n = 8: three zeros and a repeated top value, as RE78 has; odds in a moderate range."""
  rng = np.random.default_rng(seed)
  y = np.array([0.0, 0.0, 0.0, 2.5, 7.1, 25.5647, 25.5647, 4.0])
  rng.shuffle(y)
  return rng.uniform(0.2, 3.0, size=8), y


def fail_a2_on(monkeypatch: pytest.MonkeyPatch, calls: set[int]) -> None:
  """Make `a2_odds` raise `LogisticConvergenceError` on the calls numbered in `calls` (counting
  from 0 since this call) and run the real fit on the others."""
  seen = itertools.count()

  def wrapper(*args, **kwargs):
    if next(seen) in calls:
      raise LogisticConvergenceError('synthetic failure')
    return REAL_A2_ODDS(*args, **kwargs)

  monkeypatch.setattr(sensitivity.arm_module, 'a2_odds', wrapper)


def two_point_reps(ybar_t: float, n_boot: int = 3) -> MsmReplicates:
  """Identical replicates: odds (1, 1), y (0, 1).

  Then nu+ = L^2 / (L^2 + 1) and nu- = 1 / (L^2 + 1) at Lambda = L.
  """
  return MsmReplicates(
    odds=[np.ones(2) for _ in range(n_boot)],
    y=[np.array([0.0, 1.0]) for _ in range(n_boot)],
    ybar_t=np.full(n_boot, ybar_t),
  )


# --- msm_bounds -------------------------------------------------------------------------------


def test_grid_pin():
  assert GRID == (1.0, 1.25, 1.5, 2.0, 3.0)


def test_msm_bounds_match_vertex_enumeration():
  rng = np.random.default_rng(11)
  odds = rng.uniform(0.1, 5.0, size=8)
  y = rng.normal(5.0, 3.0, size=8)
  for lam in LAMBDAS:
    lo, hi = msm_bounds(odds, y, lam)
    v_lo, v_hi = vertex_bounds(odds, y, lam)
    assert abs(lo - v_lo) <= 1e-12
    assert abs(hi - v_hi) <= 1e-12


def test_msm_bounds_match_vertex_enumeration_with_ties():
  for seed in (1, 2, 3):
    odds, y = tied_data(seed)
    for lam in LAMBDAS:
      lo, hi = msm_bounds(odds, y, lam)
      v_lo, v_hi = vertex_bounds(odds, y, lam)
      assert abs(lo - v_lo) <= 1e-12, (seed, lam)
      assert abs(hi - v_hi) <= 1e-12, (seed, lam)


def test_msm_bounds_lambda_one_equals_a2():
  rng = np.random.default_rng(12)
  odds = rng.uniform(0.1, 5.0, size=50)
  y = rng.gamma(2.0, 3.0, size=50)
  lo, hi = msm_bounds(odds, y, 1.0)
  expected = float((odds / odds.sum()) @ y)
  assert abs(lo - expected) <= 1e-12
  assert abs(hi - expected) <= 1e-12


def test_msm_bounds_nested_in_lambda():
  rng = np.random.default_rng(13)
  odds = rng.uniform(0.1, 5.0, size=40)
  y = rng.gamma(2.0, 3.0, size=40)
  bounds = [msm_bounds(odds, y, lam) for lam in (1.0, *GRID[1:], 6.0, 96.0)]
  for (lo_a, hi_a), (lo_b, hi_b) in itertools.pairwise(bounds):
    assert lo_b <= lo_a <= hi_a <= hi_b
    assert lo_b < lo_a and hi_a < hi_b


def test_msm_bounds_scale_invariant_in_odds():
  rng = np.random.default_rng(14)
  odds = rng.uniform(0.1, 5.0, size=30)
  y = rng.gamma(2.0, 3.0, size=30)
  for lam in LAMBDAS:
    base = msm_bounds(odds, y, lam)
    for scale in (1e-3, 7.0, 1e4):
      scaled = msm_bounds(odds * scale, y, lam)
      assert scaled == pytest.approx(base, abs=1e-12)


def test_msm_bounds_ignore_input_order():
  odds, y = tied_data(4)
  order = np.argsort(-y, kind='stable')
  for lam in LAMBDAS:
    assert msm_bounds(odds[order], y[order], lam) == pytest.approx(
      msm_bounds(odds, y, lam), abs=1e-12
    )


def test_msm_bounds_reject_bad_input():
  odds, y = np.ones(3), np.arange(3.0)
  with pytest.raises(ValueError):
    msm_bounds(odds, y, 0.9)
  with pytest.raises(ValueError):
    msm_bounds(odds, y[:2], 2.0)
  with pytest.raises(ValueError):
    msm_bounds(np.array([1.0, -1.0, 1.0]), y, 2.0)
  with pytest.raises(ValueError):
    msm_bounds(odds, np.array([0.0, np.nan, 1.0]), 2.0)
  with pytest.raises(ValueError):
    msm_bounds(np.ones(0), np.ones(0), 2.0)


# --- ci_lambda, lambda_star, lambda_b ----------------------------------------------------------


def test_ci_lambda_matches_definition():
  rng = np.random.default_rng(15)
  reps = MsmReplicates(
    odds=[rng.uniform(0.2, 4.0, size=25) for _ in range(40)],
    y=[rng.gamma(2.0, 3.0, size=25) for _ in range(40)],
    ybar_t=rng.normal(7.0, 1.0, size=40),
  )
  for lam in (1.0, 2.0):
    bounds = np.array([msm_bounds(o, y, lam) for o, y in zip(reps.odds, reps.y, strict=True)])
    tau_minus = reps.ybar_t - bounds[:, 1]
    tau_plus = reps.ybar_t - bounds[:, 0]
    lo, hi = ci_lambda(reps, lam, alpha=0.1)
    assert lo == pytest.approx(np.quantile(tau_minus, 0.05), abs=1e-12)
    assert hi == pytest.approx(np.quantile(tau_plus, 0.95), abs=1e-12)


def test_ci_lambda_nested_over_grid():
  rng = np.random.default_rng(16)
  reps = MsmReplicates(
    odds=[rng.uniform(0.2, 4.0, size=25) for _ in range(60)],
    y=[rng.gamma(2.0, 3.0, size=25) for _ in range(60)],
    ybar_t=rng.normal(7.0, 1.0, size=60),
  )
  intervals = [ci_lambda(reps, lam) for lam in GRID]
  for (lo_a, hi_a), (lo_b, hi_b) in itertools.pairwise(intervals):
    assert lo_b <= lo_a <= hi_a <= hi_b


def test_lambda_star_edge_cases():
  # 0 in CI_1: nu at Lambda = 1 is 0.5, so a treated mean of 0.5 gives an ATT of exactly 0.
  assert lambda_star(two_point_reps(0.5)) == 1.0
  # A treated mean above every y: no Lambda brings nu+ up to it.
  assert lambda_star(two_point_reps(1.5)) is None
  assert lambda_star(two_point_reps(-0.5)) is None


def test_lambda_star_bisection_tolerance():
  # nu+ = 0.8 at Lambda = 2 (above the treated mean, the positive-ATT side).
  for tol in (1e-3, 1e-6):
    found = lambda_star(two_point_reps(0.8), tol=tol)
    assert 2.0 <= found <= 2.0 + tol
  # nu- = 0.2 at Lambda = 2 (the negative-ATT side).
  found = lambda_star(two_point_reps(0.2))
  assert 2.0 <= found <= 2.0 + 1e-3


def test_lambda_star_doubles_bracket_beyond_three():
  # nu+ = 0.99 at Lambda = sqrt(99), between 6 and 12.
  found = lambda_star(two_point_reps(0.99))
  assert np.sqrt(99.0) <= found <= np.sqrt(99.0) + 1e-3
  # nu+ reaches 0.9999 only at Lambda = sqrt(9999) > 96.
  assert lambda_star(two_point_reps(0.9999)) is None
  # Just inside the cap: Lambda = 90.
  target = 90.0**2 / (90.0**2 + 1.0)
  found = lambda_star(two_point_reps(target))
  assert 90.0 <= found <= 90.0 + 1e-3


def test_lambda_star_contains_zero_at_result():
  rng = np.random.default_rng(17)
  reps = MsmReplicates(
    odds=[rng.uniform(0.2, 4.0, size=30) for _ in range(50)],
    y=[rng.gamma(2.0, 3.0, size=30) for _ in range(50)],
    ybar_t=rng.normal(9.0, 0.5, size=50),
  )
  found = lambda_star(reps)
  assert found is not None and found > 1.0
  lo, hi = ci_lambda(reps, found)
  assert lo <= 0.0 <= hi
  lo, hi = ci_lambda(reps, found - 2e-3)
  assert not lo <= 0.0 <= hi


def test_lambda_b_rules():
  odds, y = np.ones(2), np.array([0.0, 1.0])
  assert lambda_b(odds, y, 0.5) == 1.0
  assert 2.0 <= lambda_b(odds, y, 0.8) <= 2.0 + 1e-3
  assert 2.0 <= lambda_b(odds, y, 0.2) <= 2.0 + 1e-3
  assert np.sqrt(99.0) <= lambda_b(odds, y, 0.99) <= np.sqrt(99.0) + 1e-3
  assert lambda_b(odds, y, 0.9999) is None
  assert lambda_b(odds, y, 1.2) is None


# --- collect_replicates ----------------------------------------------------------------------


def test_collect_replicates_ignores_control_outcomes(frame):
  y = make_y(frame)
  is_control = frame.get_column('group').eq('control').to_numpy()
  y_nan, y_big = y.copy(), y.copy()
  y_nan[is_control] = np.nan
  y_big[is_control] = 1e9
  a = collect_replicates(frame, y_nan, seed=5, n_boot=6)
  b = collect_replicates(frame, y_big, seed=5, n_boot=6)
  np.testing.assert_array_equal(a.ybar_t, b.ybar_t)
  for left, right in zip(a.odds + a.y, b.odds + b.y, strict=True):
    assert np.isfinite(left).all()
    np.testing.assert_array_equal(left, right)


def test_collect_replicates_reproduces_arm_stat_replicates(frame):
  y = make_y(frame)
  n_boot, seed = 12, 20261209
  reps = collect_replicates(frame, y, seed=seed, n_boot=n_boot)
  step3 = stratified_bootstrap(
    bootstrap_groups(frame), arm_stat(frame, y, ('A2',)), n_boot, seed=seed
  )
  assert len(reps.odds) == len(reps.y) == reps.ybar_t.size == n_boot
  assert step3.get_column('fail_A2').sum() == 0
  assert reps.n_failed == 0 and reps.failed == ()
  np.testing.assert_allclose(reps.ybar_t, step3.get_column('ybar_t').to_numpy(), rtol=0, atol=1e-10)
  cm = np.array([msm_bounds(o, yk, 1.0)[0] for o, yk in zip(reps.odds, reps.y, strict=True)])
  np.testing.assert_allclose(cm, step3.get_column('cm_A2').to_numpy(), rtol=0, atol=1e-10)
  n_comparison = bootstrap_groups(frame)['comparison'].size
  assert all(o.shape == (n_comparison,) and (o > 0).all() for o in reps.odds)


def test_collect_replicates_counts_failed_refits(frame, monkeypatch):
  y = make_y(frame)
  n_boot, seed, failing = 12, 20261209, {0, 5, 11}
  fail_a2_on(monkeypatch, failing)
  reps = collect_replicates(frame, y, seed=seed, n_boot=n_boot)
  assert reps.n_failed == 3 and reps.failed == (0, 5, 11) and reps.n_boot == n_boot
  assert len(reps.odds) == len(reps.y) == reps.ybar_t.size == n_boot - len(failing)
  # Step 3 draws the same replicates, so the same calls fail there.
  fail_a2_on(monkeypatch, failing)
  step3 = stratified_bootstrap(
    bootstrap_groups(frame), arm_stat(frame, y, ('A2',)), n_boot, seed=seed
  )
  failed_step3 = step3.get_column('fail_A2').to_numpy() == 1.0
  assert np.flatnonzero(failed_step3).tolist() == list(reps.failed)
  ok = ~failed_step3
  # Each kept replicate has its own treated mean, odds and outcomes.
  np.testing.assert_allclose(
    reps.ybar_t, step3.get_column('ybar_t').to_numpy()[ok], rtol=0, atol=1e-10
  )
  cm = np.array([msm_bounds(o, yk, 1.0)[0] for o, yk in zip(reps.odds, reps.y, strict=True)])
  np.testing.assert_allclose(cm, step3.get_column('cm_A2').to_numpy()[ok], rtol=0, atol=1e-10)
  # CI at Lambda = 1 is the percentile interval of the non-NaN att_A2, as step 3 reports it.
  row = summarize_boot({'att_A2': math.nan}, step3, ['att_A2']).row(0, named=True)
  assert row['n_failed'] == reps.n_failed
  lo, hi = ci_lambda(reps, 1.0)
  assert lo == pytest.approx(row['lo95'], abs=1e-10)
  assert hi == pytest.approx(row['hi95'], abs=1e-10)
  # The intervals still nest in Lambda over the kept replicates.
  lo2, hi2 = ci_lambda(reps, 2.0)
  assert lo2 <= lo <= hi <= hi2


def test_collect_replicates_without_failures_reports_none(frame):
  reps = collect_replicates(frame, make_y(frame), seed=3, n_boot=4)
  assert reps.n_failed == 0 and reps.failed == () and reps.n_boot == 4


@pytest.mark.parametrize('failing', [{0, 1, 2, 3}, {0, 1, 3}], ids=['all', 'one_left'])
def test_collect_replicates_raises_when_too_few_refits_succeed(frame, monkeypatch, failing):
  fail_a2_on(monkeypatch, failing)
  with pytest.raises(ValueError, match='at least 2'):
    collect_replicates(frame, make_y(frame), seed=1, n_boot=4)


def test_ci_lambda_raises_when_too_few_replicates_are_kept():
  one = MsmReplicates(
    odds=[np.ones(2)], y=[np.array([0.0, 1.0])], ybar_t=np.array([0.5]), failed=(1, 2)
  )
  none = MsmReplicates(odds=[], y=[], ybar_t=np.array([]), failed=(0, 1))
  for reps in (one, none):
    with pytest.raises(ValueError, match='at least 2'):
      ci_lambda(reps, 1.0)
    with pytest.raises(ValueError, match='at least 2'):
      lambda_star(reps)


def test_collect_replicates_rejects_missing_outcomes(frame):
  y = make_y(frame)
  y[bootstrap_groups(frame)['comparison'][0]] = np.nan
  with pytest.raises(ValueError):
    collect_replicates(frame, y, seed=1, n_boot=2)
  with pytest.raises(ValueError):
    collect_replicates(frame, make_y(frame)[:-1], seed=1, n_boot=2)


# --- calibration_ratios ----------------------------------------------------------------------


def gaussian_frame(n: int, seed: int) -> pl.DataFrame:
  """Gaussian covariates, equal covariance in both groups and different means (n men in all)."""
  rng = np.random.default_rng(seed)
  n_t = n // 5
  cov = np.array(
    [
      [1.0, 0.3, 0.2, 0.1],
      [0.3, 1.0, 0.2, 0.2],
      [0.2, 0.2, 1.0, 0.5],
      [0.1, 0.2, 0.5, 1.0],
    ]
  )
  scale = np.array([5.0, 2.0, 3000.0, 3000.0])
  center = np.array([30.0, 11.0, 8000.0, 8000.0])
  shift = np.array([-0.3, -0.2, -0.4, -0.5])
  z_t = rng.multivariate_normal(shift, cov, size=n_t)
  z_c = rng.multivariate_normal(np.zeros(4), cov, size=n - n_t)
  x = center + scale * np.vstack([z_t, z_c])
  group = ['treated'] * n_t + ['comparison'] * (n - n_t)
  return pl.DataFrame(
    {
      'age': x[:, 0],
      'educ': x[:, 1],
      're74': x[:, 2],
      're75': x[:, 3],
      'group': pl.Series(group, dtype=pl.Enum(('treated', 'control', 'comparison'))),
    }
  )


def test_calibration_ratios_mean_one_under_correct_models():
  gframe = gaussian_frame(20_000, 18)
  r = calibration_ratios(gframe, ('age', 'educ', 're74', 're75'), ('age', 'educ', 're74'))
  n_comparison = int(gframe.get_column('group').eq('comparison').sum())
  assert r.shape == (n_comparison,)
  assert (r > 0).all()
  assert abs(r.mean() - 1.0) <= 0.05


def test_calibration_ratios_are_odds_over_odds():
  gframe = gaussian_frame(3_000, 19)
  full, reduced = ('age', 'educ', 're74', 're75'), ('age', 'educ')
  r = calibration_ratios(gframe, full, reduced)
  r_same = calibration_ratios(gframe, full, full)
  np.testing.assert_allclose(r_same, 1.0, rtol=0, atol=1e-9)
  # re75 differs between the groups, so dropping it must move the odds.
  assert np.abs(np.log(r)).max() > 0.1
  r_flip = calibration_ratios(gframe, reduced, full)
  np.testing.assert_allclose(r * r_flip, 1.0, rtol=1e-9, atol=0)


def test_calibration_default_terms():
  assert REDUCED_TERMS == tuple(
    t for t in CONFIG.phi_terms if t not in CONFIG.sensitivity_calibration_terms
  )
  assert 're75' not in REDUCED_TERMS and 'u75' not in REDUCED_TERMS
  assert 're74' in REDUCED_TERMS


def test_calibration_ratios_match_direct_logistic_fits():
  gframe = gaussian_frame(3_000, 20)
  full, reduced = ('age', 'educ', 're74', 're75'), ('age', 're74')
  group = gframe.get_column('group').cast(pl.String)
  s = group.eq('treated').to_numpy().astype(np.float64)
  k = np.flatnonzero(group.eq('comparison').to_numpy())

  def log_odds(terms):
    basis = phi(gframe, terms)
    return basis[k] @ fit_logistic(basis, s)

  expected = np.exp(log_odds(full) - log_odds(reduced))
  np.testing.assert_allclose(calibration_ratios(gframe, full, reduced), expected, rtol=1e-6)
