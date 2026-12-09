"""Tests for `sharp`, the Dorn and Guo sharp bounds on the A2 control mean (R19; plan 6, Task 5).

Synthetic outcomes only, and no outcome is loaded. One regression test reads the real covariates of
region R through `region_frames.covariate_frame`, which reads no outcome and writes no
`ACCESS_LOG.md` row. That test alone replaces the conftest guard with a stricter one, as
`tests/test_region_frames.py` does: a real raw file is read only through `usecols` that leave out
re78, and every outcome route raises.
"""

import itertools
import math
import os
from pathlib import Path

import numpy as np
import pytest
import scipy.optimize
import scipy.stats

import nsw_causal.arms as arm_module
from nsw_causal import nsw, region_frames, sharp
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.design import CONFIG
from nsw_causal.lower_bound import BoundTest, bound_test, lower_bound
from nsw_causal.realdata import bootstrap_groups, retained_frame
from nsw_causal.region_frames import REGIONS, covariate_frame
from nsw_causal.sensitivity import (
  MsmReplicates,
  _a2_odds_on,
  ci_lambda,
  collect_replicates,
  lambda_b,
  msm_bounds,
)
from nsw_causal.sharp import (
  SharpReplicates,
  collect_sharp_replicates,
  linear_quantile,
  sharp_bound_test,
  sharp_bounds,
  sharp_ci_lambda,
  sharp_lambda_b,
  sharp_lambda_star,
  sharp_lower_bound,
  sharp_point_bounds,
)
from tests.test_realdata import DROPPED, SIZES, make_covariates, make_region, make_y
from tests.test_sensitivity import fail_a2_on

# --- Fixtures of the plan's tests --------------------------------------------------------------
# One sample of N comparison men. `y` is Uniform(0, 1) and independent of the covariates, so it
# serves the plan's tests that use it with `o, xk` and with `ones, xk1` alike.

N = 20000
_rng = np.random.default_rng(5)
_z1 = _rng.normal(size=N)
_z2 = _rng.uniform(size=N)
_d = _rng.integers(0, 2, size=N).astype(np.float64)
xk = np.column_stack([np.ones(N), _z1, _z2, _d])
o = np.exp(0.5 * _z1 - 0.4 * _d + 0.3 * _z2)
y = _rng.uniform(size=N)
qm = 0.2 + 0.05 * _z1
qp = 0.8 + 0.05 * _z1
ones = np.ones(N)
xk1 = np.ones((N, 1))
y_dep = 3.0 + 2.0 * _z1 + 1.5 * _d + 0.1 * _rng.normal(size=N)
# P(zero) = 0.3 + 0.15 tanh(z1): 30% zeros on average, more where z1 is large.
_zero = _rng.uniform(size=N) < 0.3 + 0.15 * np.tanh(_z1)
y_30pct_zeros = np.where(_zero, 0.0, _rng.gamma(2.0, 1.0 + _z2 + 0.5 * _d))
x = np.column_stack([np.ones(N), _rng.normal(size=N), _rng.uniform(size=N)])
count = _rng.integers(1, 4, size=N)
if (7 * int(count.sum())) % 10 == 0:  # keep 0.7 * sum(count) off the integers: a unique optimum
  count[0] += 1


def width(bounds: tuple[float, float]) -> float:
  return bounds[1] - bounds[0]


# --- A synthetic region and its frozen stratified replicates ------------------------------------

BOOT_SEED, N_BOOT = 20261209, 8
_covariates = make_covariates(SIZES, 20261207)
FRAME = retained_frame(_covariates, make_region(_covariates, DROPPED))
Y_FRAME = make_y(FRAME)
COMPARISON = bootstrap_groups(FRAME)['comparison']


def replayed_rows(seed: int, n_boot: int) -> list[np.ndarray]:
  """The drawn comparison positions of every replicate of FRAME, from the frozen resampler."""
  drawn: list[np.ndarray] = []

  def record(draw: dict[str, np.ndarray]) -> dict[str, float]:
    drawn.append(np.asarray(draw['comparison']))
    return {}

  stratified_bootstrap(bootstrap_groups(FRAME), record, n_boot, seed=seed)
  return drawn


def hand_sreps(seed: int, n_boot: int) -> SharpReplicates:
  """SharpReplicates built from the frozen code alone, so the plan's `sreps` does not depend on
  `collect_sharp_replicates`."""
  reps = collect_replicates(FRAME, Y_FRAME, seed=seed, n_boot=n_boot)
  drawn = replayed_rows(seed, n_boot)
  kept = [r for r in range(n_boot) if r not in reps.failed]
  return SharpReplicates(
    reps=reps, rows=[drawn[r] for r in kept], basis=phi(FRAME, CONFIG.phi_terms)
  )


sreps = hand_sreps(BOOT_SEED, N_BOOT)


def reference_rep_bounds(s: SharpReplicates, lam: float) -> np.ndarray:
  """Each kept replicate's sharp bounds, fitted on its drawn rows with the duplicates kept."""
  return np.array(
    [
      sharp_point_bounds(odds, s.basis[rows], yk, lam)
      for odds, yk, rows in zip(s.reps.odds, s.reps.y, s.rows, strict=True)
    ],
    dtype=np.float64,
  )


def reference_ci(s: SharpReplicates, lam: float, alpha: float = 0.05) -> tuple[float, float]:
  bounds = reference_rep_bounds(s, lam)
  return (
    float(np.quantile(s.reps.ybar_t - bounds[:, 1], alpha / 2.0)),
    float(np.quantile(s.reps.ybar_t - bounds[:, 0], 1.0 - alpha / 2.0)),
  )


# --- Independent references ---------------------------------------------------------------------


def lp_by_vertices(
  odds: np.ndarray, yy: np.ndarray, q: np.ndarray, lam: float, sense: float, balance_q: bool = True
) -> float:
  """min (sense 1) or max (sense -1) of sum(o h y) / sum(o) over h in [1/lam, lam]^n with
  sum(o h) = sum(o) and, when `balance_q`, sum(o h q) = sum(o q).

  Lists every basic solution: k basic entries solved from the k equations, the rest at a bound.
  """
  a = np.vstack([odds, odds * q] if balance_q else [odds])
  b = a.sum(axis=1)
  k, n = a.shape
  values = []
  for basic in itertools.combinations(range(n), k):
    m = a[:, basic]
    if abs(np.linalg.det(m)) < 1e-12:
      continue
    rest = [i for i in range(n) if i not in basic]
    for corner in itertools.product((1.0 / lam, lam), repeat=n - k):
      h = np.empty(n)
      h[rest] = corner
      h[list(basic)] = np.linalg.solve(m, b - a[:, rest] @ np.asarray(corner))
      if (h >= 1.0 / lam - 1e-12).all() and (h <= lam + 1e-12).all():
        values.append(float((odds * h) @ yy / odds.sum()))
  assert values, 'no feasible vertex'
  return min(values) if sense > 0 else max(values)


def qr_by_subsets(xx: np.ndarray, yy: np.ndarray, tau: float, c: np.ndarray) -> np.ndarray:
  """The minimizer of sum(c * check_tau(y - x b)): an optimum interpolates p rows, so every
  p-subset is tried. Asserts that the optimum is unique."""
  n, p = xx.shape
  fits = []
  for rows in itertools.combinations(range(n), p):
    m = xx[list(rows)]
    if abs(np.linalg.det(m)) < 1e-12:
      continue
    beta = np.linalg.solve(m, yy[list(rows)])
    r = yy - xx @ beta
    fits.append((float(c @ np.where(r >= 0.0, tau * r, (tau - 1.0) * r)), beta))
  best = min(loss for loss, _ in fits)
  optima = [beta for loss, beta in fits if loss <= best + 1e-9]
  assert all(np.allclose(beta, optima[0], atol=1e-9) for beta in optima), 'several optima'
  return optima[0]


def small_case(seed: int, n: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """odds, y and two cutoffs that track y, so the second balance moment matters."""
  rng = np.random.default_rng(seed)
  odds = rng.uniform(0.2, 3.0, n)
  yy = rng.normal(5.0, 3.0, n)
  return odds, yy, yy - rng.uniform(0.5, 2.0, n), yy + rng.uniform(0.5, 2.0, n)


def refuse(*args, **kwargs):
  raise AssertionError('nothing is fitted or solved at Lambda = 1')


def refuse_outcomes(*args, **kwargs):
  raise AssertionError('a test tried to load outcomes or write the access log')


def misaligned(a: np.ndarray, offset: int) -> np.ndarray:
  """A copy of `a` whose data starts `offset` bytes past a 64-byte boundary, as an array
  unpickled in a worker process may."""
  buf = np.empty(a.nbytes + 128, dtype=np.uint8)
  start = (-buf.ctypes.data) % 64 + offset
  out = buf[start : start + a.nbytes].view(a.dtype).reshape(a.shape)
  out[...] = a
  return out


# --- The plan's tests (Task 5, Step 1) -----------------------------------------------------------


def test_sharp_equals_frozen_at_lambda_one():
  assert sharp_bounds(o, y, qm, qp, 1.0) == msm_bounds(o, y, 1.0)


@pytest.mark.parametrize('lam', [1.25, 1.5, 2.0, 3.0])
def test_sharp_lies_inside_frozen(lam):
  lo, hi = sharp_point_bounds(o, xk, y, lam)
  flo, fhi = msm_bounds(o, y, lam)
  assert flo - 1e-12 <= lo <= hi <= fhi + 1e-12


def test_sharp_equals_frozen_when_y_is_independent_of_x():
  # y ~ Uniform(0, 1), constant odds, intercept-only quantile model, n = 20000: upper bound 2/3 at Lambda = 2  # noqa: E501 (the plan's comment, kept as written)
  assert sharp_point_bounds(ones, xk1, y, 2.0)[1] == pytest.approx(2 / 3, abs=0.01)


def test_sharp_is_narrower_when_y_depends_on_x():
  assert width(sharp_point_bounds(o, xk, y_dep, 2.0)) < 0.8 * width(msm_bounds(o, y_dep, 2.0))


def test_sharp_lower_moves_with_a_mass_at_zero():
  lo, _ = sharp_point_bounds(o, xk, y_30pct_zeros, 2.0)
  assert (
    msm_bounds(o, y_30pct_zeros, 2.0)[0] - 1e-12 <= lo < msm_bounds(o, y_30pct_zeros, 1.0)[0] - 1e-3
  )


def test_linear_quantile_weighted_rows_equal_duplicated_rows():
  assert linear_quantile(x, y, 0.7, count) == pytest.approx(
    linear_quantile(np.repeat(x, count, 0), np.repeat(y, count), 0.7), abs=1e-8
  )


def test_ci_does_not_depend_on_worker_count():
  assert sharp_ci_lambda(sreps, 1.5, workers=1) == sharp_ci_lambda(sreps, 1.5, workers=2)


def test_replicate_bounds_do_not_depend_on_memory_alignment():
  # A worker unpickles its arrays at another alignment than the parent holds them. BLAS dot
  # products round differently at different alignments, so the bounds must avoid them. n = 4000
  # is about the size of the R comparison group.
  n = 4000
  rows = np.random.default_rng(37).integers(0, n, n)
  job = (o[:n][rows], y_30pct_zeros[:n][rows], rows)
  got = {
    sharp._replicate(misaligned(xk[:n], off), 2.0, tuple(misaligned(a, off) for a in job))
    for off in range(0, 64, 8)
  }
  assert len(got) == 1


# --- sharp_bounds: the LP of eq. (33) -------------------------------------------------------------


@pytest.mark.parametrize('seed', [1, 2, 3])
def test_sharp_bounds_match_vertex_enumeration(seed):
  odds, yy, q_minus, q_plus = small_case(seed)
  for lam in (1.25, 2.0, 3.0):
    lo, hi = sharp_bounds(odds, yy, q_minus, q_plus, lam)
    assert lo == pytest.approx(lp_by_vertices(odds, yy, q_minus, lam, 1.0), abs=1e-10)
    assert hi == pytest.approx(lp_by_vertices(odds, yy, q_plus, lam, -1.0), abs=1e-10)


def test_second_balance_moment_is_in_force():
  odds, yy, q_minus, q_plus = small_case(4)
  lam = 2.0
  lo, hi = sharp_bounds(odds, yy, q_minus, q_plus, lam)
  lo_two = lp_by_vertices(odds, yy, q_minus, lam, 1.0)
  hi_two = lp_by_vertices(odds, yy, q_plus, lam, -1.0)
  lo_one = lp_by_vertices(odds, yy, q_minus, lam, 1.0, balance_q=False)
  hi_one = lp_by_vertices(odds, yy, q_plus, lam, -1.0, balance_q=False)
  # Dropping sum(o h q) = sum(o q) widens both bounds here.
  assert lo_one < lo_two - 1e-3 and hi_two < hi_one - 1e-3
  assert lo == pytest.approx(lo_two, abs=1e-10)
  assert hi == pytest.approx(hi_two, abs=1e-10)


def test_lower_bound_balances_q_minus_and_upper_bound_balances_q_plus():
  odds, yy, q_minus, q_plus = small_case(5)
  lam = 2.0
  lo, hi = sharp_bounds(odds, yy, q_minus, q_plus, lam)
  swapped = sharp_bounds(odds, yy, q_plus, q_minus, lam)
  assert (lo, hi) == pytest.approx(
    (lp_by_vertices(odds, yy, q_minus, lam, 1.0), lp_by_vertices(odds, yy, q_plus, lam, -1.0)),
    abs=1e-10,
  )
  assert abs(swapped[0] - lo) > 1e-3 and abs(swapped[1] - hi) > 1e-3


def test_sharp_bounds_solve_nothing_at_lambda_one(monkeypatch):
  monkeypatch.setattr(sharp, 'linprog', refuse)
  odds, yy, q_minus, q_plus = small_case(10, n=30)
  assert sharp_bounds(odds, yy, q_minus, q_plus, 1.0) == msm_bounds(odds, yy, 1.0)


def test_sharp_bounds_collapse_when_y_lies_in_the_balanced_span():
  rng = np.random.default_rng(6)
  odds = rng.uniform(0.2, 3.0, 50)
  q = rng.normal(2.0, 1.0, 50)
  yy = 2.0 + 3.0 * q
  one_lo, one_hi = msm_bounds(odds, yy, 1.0)
  lo, hi = sharp_bounds(odds, yy, q, q, 2.0)
  assert lo <= one_lo <= one_hi <= hi
  assert lo == pytest.approx(one_lo, abs=1e-9)
  assert hi == pytest.approx(one_hi, abs=1e-9)


@pytest.mark.parametrize('lam', [1.5, 2.0, 3.0])
def test_tied_zeros_at_the_lower_cutoff_share_the_large_weight(lam):
  # q_minus = 0 for every man, as an intercept-only fit gives when the zeros hold at least
  # tau- of the odds mass. Nobody lies below the cutoff, so tied men at 1/lam would leave nu-
  # at the A2 mean. The LP gives the zeros the weight that balances sum(o h) = sum(o).
  rng = np.random.default_rng(31)
  n = 300
  odds = rng.uniform(0.5, 2.0, n)
  yy = np.where(np.arange(n) % 2 == 0, 0.0, rng.gamma(2.0, 2.0, n))
  assert odds[yy == 0.0].sum() / odds.sum() >= 1.0 / (1.0 + lam)
  lo, _ = sharp_bounds(odds, yy, np.zeros(n), np.full(n, 3.0), lam)
  assert lo == pytest.approx(float(odds @ yy) / (lam * odds.sum()), abs=1e-10)
  assert lo < msm_bounds(odds, yy, 1.0)[0] - 0.1


@pytest.mark.parametrize('lam', [1.5, 2.0, 3.0])
def test_tied_top_values_at_the_upper_cutoff_share_the_large_weight(lam):
  rng = np.random.default_rng(32)
  n, top = 300, 25.5647
  odds = rng.uniform(0.5, 2.0, n)
  yy = np.where(np.arange(n) % 2 == 0, top, rng.uniform(0.0, 20.0, n))
  below = yy < top
  total = odds.sum()
  assert odds[~below].sum() / total >= 1.0 / (1.0 + lam)
  _, hi = sharp_bounds(odds, yy, np.zeros(n), np.full(n, top), lam)
  expected = (top * (total - odds[below].sum() / lam) + odds[below] @ yy[below] / lam) / total
  assert hi == pytest.approx(expected, abs=1e-10)
  assert hi > msm_bounds(odds, yy, 1.0)[1] + 0.1


@pytest.mark.parametrize('seed', range(5))
def test_sharp_bounds_order_and_nesting_on_random_inputs(seed):
  rng = np.random.default_rng(100 + seed)
  n = 80
  odds = np.exp(rng.normal(0.0, 1.0, n))
  # A point mass at zero and ties among the rounded positive values.
  yy = np.where(rng.uniform(size=n) < 0.3, 0.0, np.round(rng.gamma(2.0, 3.0, n)))
  q_minus = rng.normal(2.0, 2.0, n)
  q_plus = q_minus + rng.uniform(0.0, 4.0, n)
  one_lo, one_hi = msm_bounds(odds, yy, 1.0)
  for lam in (1.25, 1.5, 2.0, 3.0, 7.5):
    lo, hi = sharp_bounds(odds, yy, q_minus, q_plus, lam)
    f_lo, f_hi = msm_bounds(odds, yy, lam)
    assert f_lo <= lo <= one_lo <= one_hi <= hi <= f_hi, (seed, lam)


def test_sharp_bounds_clip_solver_values_into_the_frozen_bounds(monkeypatch):
  odds, yy, q_minus, q_plus = small_case(7, n=30)
  f_lo, f_hi = msm_bounds(odds, yy, 2.0)

  def outside(odds, y, q, lam, sense):
    return f_lo - 1.0 if sense > 0 else f_hi + 1.0

  monkeypatch.setattr(sharp, '_sharp_side', outside)
  assert sharp_bounds(odds, yy, q_minus, q_plus, 2.0) == (f_lo, f_hi)


def test_sharp_bounds_keep_the_lambda_one_value_between_them(monkeypatch):
  odds, yy, q_minus, q_plus = small_case(8, n=30)
  one_lo, one_hi = msm_bounds(odds, yy, 1.0)
  f_lo, f_hi = msm_bounds(odds, yy, 3.0)
  assert f_lo < one_lo - 0.5 and one_hi + 0.5 < f_hi

  def crossed(odds, y, q, lam, sense):
    return one_hi + 0.5 if sense > 0 else one_lo - 0.5

  monkeypatch.setattr(sharp, '_sharp_side', crossed)
  assert sharp_bounds(odds, yy, q_minus, q_plus, 3.0) == (one_lo, one_hi)


@pytest.mark.parametrize(
  ('args', 'match'),
  [
    ((np.ones(3), np.ones(3), np.ones(3), np.ones(3), 0.9), 'lam must be at least 1'),
    ((np.array([1.0, 0.0, 1.0]), np.ones(3), np.ones(3), np.ones(3), 2.0), 'positive'),
    ((np.array([1.0, -1.0, 1.0]), np.ones(3), np.ones(3), np.ones(3), 2.0), 'positive'),
    ((np.ones(3), np.ones(4), np.ones(3), np.ones(3), 2.0), 'must be equal'),
    ((np.ones(3), np.ones(3), np.ones(4), np.ones(3), 2.0), 'q_minus'),
    ((np.ones(3), np.ones(3), np.ones(3), np.ones(2), 2.0), 'q_plus'),
    ((np.ones(3), np.ones(3), np.ones(4), np.ones(3), 1.0), 'q_minus'),
    ((np.ones(3), np.ones(3), np.array([1.0, np.nan, 1.0]), np.ones(3), 2.0), 'finite'),
    ((np.ones(3), np.ones(3), np.ones(3), np.array([1.0, np.inf, 1.0]), 2.0), 'finite'),
  ],
)
def test_sharp_bounds_reject_bad_input(args, match):
  with pytest.raises(ValueError, match=match):
    sharp_bounds(*args)


def test_a_failed_lp_raises(monkeypatch):
  failed = scipy.optimize.OptimizeResult(status=2, message='synthetic failure', x=None, eqlin=None)
  monkeypatch.setattr(sharp, 'linprog', lambda *args, **kwargs: failed)
  odds, yy, q_minus, q_plus = small_case(9)
  with pytest.raises(RuntimeError, match='synthetic failure'):
    sharp_bounds(odds, yy, q_minus, q_plus, 2.0)
  with pytest.raises(RuntimeError, match='synthetic failure'):
    linear_quantile(np.ones((5, 1)), np.arange(5.0), 0.5)


# --- A solve that is not optimal is retried once with presolve on ------------------------------

REAL_LINPROG = scipy.optimize.linprog
PRESOLVE_OFF, PRESOLVE_ON = {'presolve': False}, {'presolve': True}
# What Task 6's preflight met on R: scipy status 4 with HiGHS status 15.
STATUS_15 = (
  4,
  'The HiGHS status code was not recognized. '
  '(HiGHS Status 15: model_status is Unknown; primal_status is Feasible)',
)
ITERATION_LIMIT = (1, 'Iteration limit reached. (HiGHS Status 14: model_status is Iteration limit)')
# Neither LP can be infeasible or unbounded, so these stand for numerical trouble (scipy 1.18.1).
INFEASIBLE = (
  2,
  'The problem is infeasible. '
  '(HiGHS Status 8: model_status is Infeasible; primal_status is Infeasible)',
)
UNBOUNDED = (
  3,
  'The problem is unbounded. '
  '(HiGHS Status 10: model_status is Unbounded; primal_status is Feasible)',
)


def scripted_linprog(fail: set[int], calls: list, failure: tuple[int, str] = STATUS_15):
  """`linprog` that records every call as (args, kwargs, result). The calls numbered in `fail`,
  from 0, return `failure` (a status and a message); the others are solved by the real linprog."""

  def solve(*args, **kwargs):
    if len(calls) in fail:
      status, message = failure
      res = scipy.optimize.OptimizeResult(status=status, message=message, x=None, eqlin=None)
    else:
      res = REAL_LINPROG(*args, **kwargs)
    calls.append((args, kwargs, res))
    return res

  return solve


def options(calls: list) -> list[dict]:
  return [kwargs['options'] for _, kwargs, _ in calls]


def assert_same_lp(first: tuple, second: tuple) -> None:
  """The two calls solve the same LP; only their options may differ."""
  (args1, kwargs1, _), (args2, kwargs2, _) = first, second
  assert len(args1) == len(args2) and set(kwargs1) == set(kwargs2)
  for a, b in zip(args1, args2, strict=True):
    np.testing.assert_array_equal(a, b)
  for key in kwargs1:
    if key != 'options':
      np.testing.assert_array_equal(np.asarray(kwargs1[key]), np.asarray(kwargs2[key]))


def qr_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  rng = np.random.default_rng(41)
  n = 13
  xx = np.column_stack([np.ones(n), rng.normal(size=n)])
  return xx, 1.0 + 2.0 * xx[:, 1] + rng.standard_t(3, size=n), rng.integers(1, 5, n).astype(float)


@pytest.mark.parametrize(
  'failure',
  [STATUS_15, ITERATION_LIMIT, INFEASIBLE, UNBOUNDED],
  ids=['status 15', 'iterations', 'infeasible', 'unbounded'],
)
def test_linear_quantile_retries_a_solve_that_is_not_optimal_with_presolve_on(monkeypatch, failure):
  calls: list = []
  monkeypatch.setattr(sharp, 'linprog', scripted_linprog({0}, calls, failure))
  xx, yy, c = qr_case()
  beta = linear_quantile(xx, yy, 0.3, c)
  assert options(calls) == [PRESOLVE_OFF, PRESOLVE_ON]
  assert_same_lp(calls[0], calls[1])
  np.testing.assert_array_equal(beta, -calls[1][2].eqlin.marginals)
  np.testing.assert_allclose(beta, qr_by_subsets(xx, yy, 0.3, c), rtol=0, atol=1e-9)


@pytest.mark.parametrize(
  'failure',
  [STATUS_15, ITERATION_LIMIT, INFEASIBLE, UNBOUNDED],
  ids=['status 15', 'iterations', 'infeasible', 'unbounded'],
)
def test_sharp_bounds_retry_a_solve_that_is_not_optimal_with_presolve_on(monkeypatch, failure):
  odds, yy, q_minus, q_plus = small_case(1)
  calls: list = []
  monkeypatch.setattr(sharp, 'linprog', scripted_linprog({0, 2}, calls, failure))
  lo, hi = sharp_bounds(odds, yy, q_minus, q_plus, 2.0)
  assert options(calls) == [PRESOLVE_OFF, PRESOLVE_ON, PRESOLVE_OFF, PRESOLVE_ON]
  assert_same_lp(calls[0], calls[1])
  assert_same_lp(calls[2], calls[3])
  assert lo == pytest.approx(lp_by_vertices(odds, yy, q_minus, 2.0, 1.0), abs=1e-10)
  assert hi == pytest.approx(lp_by_vertices(odds, yy, q_plus, 2.0, -1.0), abs=1e-10)
  # The value is read at the retry's h. The script fails call 0 again after the clear.
  calls.clear()
  value = sharp._sharp_side(odds, yy, q_minus, 2.0, 1.0)
  assert options(calls) == [PRESOLVE_OFF, PRESOLVE_ON]
  wh = odds / odds.sum() * np.clip(calls[1][2].x, 0.5, 2.0)
  assert value == float(np.sum(wh * yy) / np.sum(wh))


def test_a_solve_that_fails_with_presolve_on_too_raises_as_before(monkeypatch):
  odds, yy, q_minus, q_plus = small_case(9)
  calls: list = []
  monkeypatch.setattr(sharp, 'linprog', scripted_linprog({0, 1}, calls))
  with pytest.raises(RuntimeError, match=r'^the sharp-bound LP failed: .*HiGHS Status 15'):
    sharp_bounds(odds, yy, q_minus, q_plus, 2.0)
  assert options(calls) == [PRESOLVE_OFF, PRESOLVE_ON]
  calls.clear()
  with pytest.raises(RuntimeError, match=r'^the quantile LP failed: .*HiGHS Status 15'):
    linear_quantile(*qr_case()[:2], 0.5)
  assert options(calls) == [PRESOLVE_OFF, PRESOLVE_ON]


def test_an_optimal_first_solve_is_used_as_is(monkeypatch):
  calls: list = []
  monkeypatch.setattr(sharp, 'linprog', scripted_linprog(set(), calls))
  xx, yy, c = qr_case()
  beta = linear_quantile(xx, yy, 0.7, c)
  assert options(calls) == [PRESOLVE_OFF]
  np.testing.assert_array_equal(beta, -calls[0][2].eqlin.marginals)
  odds, yy, q_minus, q_plus = small_case(2)
  for sense in (1.0, -1.0):
    calls.clear()
    value = sharp._sharp_side(odds, yy, q_minus, 2.0, sense)
    assert options(calls) == [PRESOLVE_OFF]
    wh = odds / odds.sum() * np.clip(calls[0][2].x, 0.5, 2.0)
    assert value == float(np.sum(wh * yy) / np.sum(wh))
  calls.clear()
  sharp_point_bounds(o, xk, y_30pct_zeros, 2.0)
  assert options(calls) == [PRESOLVE_OFF] * 4


REAL_RAW_DIR = nsw.REPO_ROOT / 'data' / 'raw' / 'nsw'
RE78_COLUMN = 9
_REAL_LOADTXT = np.loadtxt


def covariates_only_loadtxt(fname, *args, **kwargs):
  """`np.loadtxt` that reads a real raw file only through `usecols` that leave out re78."""
  if isinstance(fname, str | os.PathLike) and Path(fname).resolve().is_relative_to(REAL_RAW_DIR):
    usecols = kwargs.get('usecols')
    if usecols is None or RE78_COLUMN in list(usecols) or -1 in list(usecols):
      raise RuntimeError(f'a test tried to read the outcome column of {Path(fname).name}')
  return _REAL_LOADTXT(fname, *args, **kwargs)


def test_replicate_1593_of_r_solves_through_the_retry(monkeypatch):
  # Task 6's preflight: on the real R covariates with made-up outcomes (seed 0), the tau- quantile
  # LP of frozen replicate 1593 at Lambda = 1.5 stops at HiGHS status 15 with presolve off.
  monkeypatch.setattr(np, 'loadtxt', covariates_only_loadtxt)
  for module, name in (
    (nsw, 'load_outcomes'),
    (nsw, 'log_access'),
    (region_frames, 'read_lalonde_outcomes'),
  ):
    monkeypatch.setattr(module, name, refuse_outcomes)
  frame = covariate_frame(REGIONS['R'])
  groups = bootstrap_groups(frame)
  rng = np.random.default_rng(0)
  n = frame.height
  yy = np.where(rng.random(n) < 0.3, 0.0, rng.gamma(2.0, 3.0, n))
  basis = phi(frame, CONFIG.phi_terms)
  rep = np.random.default_rng(np.random.SeedSequence(BOOT_SEED).spawn(1594)[1593])
  draw = {
    name: rep.choice(np.asarray(groups[name]), size=len(groups[name]), replace=True)
    for name in sorted(groups)
  }
  t, k = draw['treated'], draw['comparison']
  odds = np.exp(basis[k] @ arm_module.a2_odds(basis[t], basis[k], yy[k]).info['beta'])
  calls: list = []
  monkeypatch.setattr(sharp, 'linprog', scripted_linprog(set(), calls))
  lo, hi = sharp._replicate(basis, 1.5, (odds, yy[k], k))
  assert [(kw['options'], res.status) for _, kw, res in calls[:2]] == [
    (PRESOLVE_OFF, 4),
    (PRESOLVE_ON, 0),
  ]
  assert all(res.status == 0 for _, _, res in calls[1:])
  # Task 6's diagnostic printed these after the same retry (task-6-diag4.log, seed 0).
  assert (lo, hi) == pytest.approx((2.78383716, 5.62600356), abs=1e-8)
  f_lo, f_hi = msm_bounds(odds, yy[k], 1.5)
  assert f_lo <= lo <= hi <= f_hi


# --- linear_quantile ---------------------------------------------------------------------------


@pytest.mark.parametrize('tau', [0.3, 0.7])
@pytest.mark.parametrize('weighted', [False, True], ids=['unweighted', 'count'])
def test_linear_quantile_matches_subset_enumeration(tau, weighted):
  rng = np.random.default_rng(17)
  n = 13
  xx = np.column_stack([np.ones(n), rng.normal(size=n)])
  yy = 1.0 + 2.0 * xx[:, 1] + rng.standard_t(3, size=n)
  c = rng.integers(1, 5, size=n).astype(np.float64) if weighted else np.ones(n)
  beta = linear_quantile(xx, yy, tau, c if weighted else None)
  np.testing.assert_allclose(beta, qr_by_subsets(xx, yy, tau, c), rtol=0, atol=1e-9)


@pytest.mark.parametrize('tau', [0.3, 0.5, 0.7])
def test_linear_quantile_intercept_only_is_the_sample_quantile(tau):
  yy = np.random.default_rng(18).normal(size=21)
  beta = linear_quantile(np.ones((21, 1)), yy, tau)
  assert beta.shape == (1,)
  assert beta[0] == pytest.approx(np.sort(yy)[math.ceil(tau * 21) - 1], abs=1e-12)


@pytest.mark.parametrize(
  ('args', 'match'),
  [
    ((np.ones((4, 1)), np.arange(4.0), 0.0), 'tau'),
    ((np.ones((4, 1)), np.arange(4.0), 1.0), 'tau'),
    ((np.ones(4), np.arange(4.0), 0.5), 'one row per entry'),
    ((np.ones((5, 1)), np.arange(4.0), 0.5), 'one row per entry'),
    ((np.ones((4, 1)), np.array([0.0, 1.0, np.nan, 3.0]), 0.5), 'finite'),
    ((np.ones((4, 1)), np.arange(4.0), 0.5, np.ones(3)), 'count'),
    ((np.ones((4, 1)), np.arange(4.0), 0.5, np.array([1.0, 0.0, 1.0, 1.0])), 'count'),
  ],
)
def test_linear_quantile_rejects_bad_input(args, match):
  with pytest.raises(ValueError, match=match):
    linear_quantile(*args)


# --- sharp_point_bounds ------------------------------------------------------------------------


@pytest.mark.parametrize('lam', [1.25, 2.0, 3.0])
def test_sharp_point_bounds_fit_unweighted_quantiles_at_tau_minus_and_tau_plus(lam):
  # Two covariates and a spread that grows with the second: with one covariate every linear
  # cutoff gives the same balance constraint, and the two models could not be told apart.
  rng = np.random.default_rng(19)
  n = 13
  xx = np.column_stack([np.ones(n), rng.normal(size=n), rng.uniform(0.0, 2.0, size=n)])
  yy = 1.0 + xx[:, 1] + (0.3 + xx[:, 2]) * rng.normal(size=n)
  odds = np.exp(1.5 * xx[:, 1] + rng.normal(size=n))
  q_minus = xx @ qr_by_subsets(xx, yy, 1.0 / (1.0 + lam), np.ones(n))
  q_plus = xx @ qr_by_subsets(xx, yy, lam / (1.0 + lam), np.ones(n))
  expected = sharp_bounds(odds, yy, q_minus, q_plus, lam)
  assert sharp_point_bounds(odds, xx, yy, lam) == pytest.approx(expected, abs=1e-9)
  # The two models differ enough here that a swap or an odds-weighted fit would show.
  assert np.abs(np.subtract(expected, sharp_bounds(odds, yy, q_plus, q_minus, lam))).max() > 1e-6


def test_sharp_point_bounds_fit_nothing_at_lambda_one(monkeypatch):
  monkeypatch.setattr(sharp, 'linear_quantile', refuse)
  assert sharp_point_bounds(o, xk, y, 1.0) == msm_bounds(o, y, 1.0)


def test_sharp_point_bounds_reject_a_basis_of_another_length():
  with pytest.raises(ValueError, match='basis_k'):
    sharp_point_bounds(np.ones(5), np.ones((4, 2)), np.arange(5.0), 2.0)
  with pytest.raises(ValueError, match='basis_k'):
    sharp_point_bounds(np.ones(5), np.ones(5), np.arange(5.0), 2.0)


# --- collect_sharp_replicates and SharpReplicates ------------------------------------------------


def test_collect_sharp_replicates_keeps_the_draws_of_collect_replicates():
  got = collect_sharp_replicates(FRAME, Y_FRAME, seed=BOOT_SEED, n_boot=N_BOOT)
  ref = collect_replicates(FRAME, Y_FRAME, seed=BOOT_SEED, n_boot=N_BOOT)
  assert got.reps.failed == ref.failed == ()
  np.testing.assert_array_equal(got.reps.ybar_t, ref.ybar_t)
  for left, right in zip(got.reps.odds + got.reps.y, ref.odds + ref.y, strict=True):
    np.testing.assert_array_equal(left, right)
  drawn = replayed_rows(BOOT_SEED, N_BOOT)
  assert len(got.rows) == N_BOOT
  for i, rows in enumerate(got.rows):
    np.testing.assert_array_equal(rows, drawn[i])
    assert np.isin(rows, COMPARISON).all()
    np.testing.assert_array_equal(Y_FRAME[rows], got.reps.y[i])
  np.testing.assert_array_equal(got.basis, phi(FRAME, CONFIG.phi_terms))


def test_collect_sharp_replicates_keeps_the_rows_of_kept_replicates_only(monkeypatch):
  fail_a2_on(monkeypatch, {1, 4})
  got = collect_sharp_replicates(FRAME, Y_FRAME, seed=BOOT_SEED, n_boot=N_BOOT)
  assert got.reps.failed == (1, 4)
  drawn = replayed_rows(BOOT_SEED, N_BOOT)
  kept = [0, 2, 3, 5, 6, 7]
  assert len(got.rows) == len(got.reps.odds) == len(kept)
  for i, r in enumerate(kept):
    np.testing.assert_array_equal(got.rows[i], drawn[r])
    np.testing.assert_array_equal(Y_FRAME[got.rows[i]], got.reps.y[i])


def test_collect_sharp_replicates_refuses_odds_it_cannot_reproduce(monkeypatch):
  real = sharp.collect_replicates

  def nudged(*args, **kwargs):
    reps = real(*args, **kwargs)
    return MsmReplicates(
      odds=[*reps.odds[:-1], reps.odds[-1] * (1.0 + 1e-12)],
      y=reps.y,
      ybar_t=reps.ybar_t,
      failed=reps.failed,
    )

  monkeypatch.setattr(sharp, 'collect_replicates', nudged)
  with pytest.raises(RuntimeError, match='odds'):
    collect_sharp_replicates(FRAME, Y_FRAME, seed=BOOT_SEED, n_boot=4)


def test_sharp_replicates_need_one_row_set_per_kept_replicate():
  with pytest.raises(ValueError, match='rows'):
    SharpReplicates(reps=sreps.reps, rows=sreps.rows[:-1], basis=sreps.basis)
  with pytest.raises(ValueError, match='rows'):
    SharpReplicates(reps=sreps.reps, rows=[r[:-1] for r in sreps.rows], basis=sreps.basis)


# --- sharp_ci_lambda and sharp_lambda_star -------------------------------------------------------


def test_sharp_ci_equals_frozen_ci_at_lambda_one(monkeypatch):
  monkeypatch.setattr(sharp, 'linear_quantile', refuse)
  assert sharp_ci_lambda(sreps, 1.0) == ci_lambda(sreps.reps, 1.0)
  assert sharp_ci_lambda(sreps, 1.0, alpha=0.2) == ci_lambda(sreps.reps, 1.0, alpha=0.2)


@pytest.mark.parametrize('lam', [1.25, 3.0])
def test_sharp_ci_refits_the_quantiles_on_each_replicate_draw(lam):
  assert sharp_ci_lambda(sreps, lam) == pytest.approx(reference_ci(sreps, lam), abs=1e-9)
  assert sharp_ci_lambda(sreps, lam, alpha=0.3) == pytest.approx(
    reference_ci(sreps, lam, alpha=0.3), abs=1e-9
  )


def test_sharp_ci_lies_inside_the_frozen_ci():
  for lam in (1.25, 1.5, 2.0, 3.0):
    lo, hi = sharp_ci_lambda(sreps, lam)
    f_lo, f_hi = ci_lambda(sreps.reps, lam)
    assert f_lo <= lo <= hi <= f_hi, lam


def test_sharp_ci_rejects_bad_input():
  with pytest.raises(ValueError, match='lam must be at least 1'):
    sharp_ci_lambda(sreps, 0.5)
  one = SharpReplicates(
    reps=MsmReplicates(
      odds=sreps.reps.odds[:1], y=sreps.reps.y[:1], ybar_t=sreps.reps.ybar_t[:1], failed=(1,)
    ),
    rows=sreps.rows[:1],
    basis=sreps.basis,
  )
  with pytest.raises(ValueError, match='at least 2'):
    sharp_ci_lambda(one, 2.0)


# Two intervals that exclude 0: one wholly above it and one wholly below it.
ABOVE, BELOW = (0.5, 1.0), (-1.0, -0.5)


def fake_interval(threshold: float, calls: list, outside: tuple[float, float] = ABOVE):
  """An interval that holds 0 exactly when lam >= threshold, and is `outside` below it."""

  def interval(s, lam, alpha, workers, pool=None):
    calls.append((lam, alpha))
    return (-1.0, 1.0) if lam >= threshold else outside

  return interval


@pytest.mark.parametrize('outside', [ABOVE, BELOW], ids=['above', 'below'])
@pytest.mark.parametrize('tol', [1e-3, 1e-2])
def test_sharp_lambda_star_bisects_to_the_first_acceptance(monkeypatch, tol, outside):
  calls: list = []
  monkeypatch.setattr(sharp, '_interval', fake_interval(1.37, calls, outside))
  got = sharp_lambda_star(sreps, 1.0752, 1.5, alpha=0.1, tol=tol)
  assert 1.37 <= got <= 1.37 + tol
  assert calls and all(alpha == 0.1 for _, alpha in calls)
  assert all(1.0752 <= lam <= 1.5 for lam, _ in calls)


def test_sharp_lambda_star_returns_low_when_low_already_holds(monkeypatch):
  monkeypatch.setattr(sharp, '_interval', fake_interval(1.0, []))
  assert sharp_lambda_star(sreps, 1.0752, 1.5) == 1.0752


@pytest.mark.parametrize('outside', [ABOVE, BELOW], ids=['above', 'below'])
def test_sharp_lambda_star_refuses_a_high_end_that_excludes_zero(monkeypatch, outside):
  monkeypatch.setattr(sharp, '_interval', fake_interval(2.0, [], outside))
  with pytest.raises(ValueError, match='high'):
    sharp_lambda_star(sreps, 1.0752, 1.5)
  with pytest.raises(ValueError, match='low'):
    sharp_lambda_star(sreps, 1.5, 1.5)


@pytest.mark.parametrize('side', ['above', 'below'])
def test_sharp_lambda_star_on_real_intervals(side):
  # Shift the treated means so that CI_1 lies wholly above or wholly below 0 and the bisection
  # has work to do.
  ci_one = ci_lambda(sreps.reps, 1.0)
  shift = 0.5 - ci_one[0] if side == 'above' else -0.5 - ci_one[1]
  reps = sreps.reps
  shifted = SharpReplicates(
    reps=MsmReplicates(odds=reps.odds, y=reps.y, ybar_t=reps.ybar_t + shift, failed=reps.failed),
    rows=sreps.rows,
    basis=sreps.basis,
  )

  def holds(lam: float) -> bool:
    lo, hi = sharp_ci_lambda(shifted, lam)
    return lo <= 0.0 <= hi

  assert not holds(1.0)
  high = 1.0
  while not holds(high):
    high *= 2.0
  got = sharp_lambda_star(shifted, 1.0, high, tol=0.05)
  assert 1.0 < got <= high and holds(got)


# --- sharp_lambda_b, sharp_bound_test and sharp_lower_bound --------------------------------------

_rng_b = np.random.default_rng(23)
N_B = 60
XB = np.column_stack([np.ones(N_B), _rng_b.normal(size=N_B)])
YB = 2.0 + XB[:, 1] + _rng_b.gamma(2.0, 1.0, size=N_B)
OB = np.exp(0.8 * XB[:, 1] + 0.3 * _rng_b.normal(size=N_B))


def test_sharp_lambda_b_is_one_at_the_a2_mean():
  assert sharp_lambda_b(OB, XB, YB, msm_bounds(OB, YB, 1.0)[0]) == 1.0


def test_sharp_lambda_b_finds_the_lambda_where_the_sharp_upper_bound_reaches_ybar_c():
  ybar_c = sharp_point_bounds(OB, XB, YB, 2.0)[1]
  got = sharp_lambda_b(OB, XB, YB, ybar_c)
  assert 2.0 <= got <= 2.0 + 1e-3
  # The frozen bounds reach the same value much earlier.
  assert lambda_b(OB, YB, ybar_c) < 1.95


def test_sharp_lambda_b_finds_the_lambda_where_the_sharp_lower_bound_reaches_ybar_c():
  # A control mean below the A2 mean: only the lower bound can reach it.
  ybar_c = sharp_point_bounds(OB, XB, YB, 2.0)[0]
  assert ybar_c < msm_bounds(OB, YB, 1.0)[0]
  got = sharp_lambda_b(OB, XB, YB, ybar_c)
  assert 2.0 <= got <= 2.0 + 1e-3
  # The frozen bounds reach the same value much earlier.
  assert lambda_b(OB, YB, ybar_c) < 1.95


def test_sharp_lambda_b_is_none_beyond_the_cap():
  assert sharp_lambda_b(OB, XB, YB, float(YB.max()) + 1.0, cap=4.0) is None
  # A ybar_c that the sharp upper bound reaches at Lambda = 6: past a cap of 4, within 96.
  ybar_c = sharp_point_bounds(OB, XB, YB, 6.0)[1]
  assert sharp_lambda_b(OB, XB, YB, ybar_c, cap=4.0) is None
  assert 6.0 <= sharp_lambda_b(OB, XB, YB, ybar_c) <= 6.0 + 1e-3


def a2_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
  """Full-group A2 odds, basis rows and outcomes of FRAME's comparison men, a retained control
  mean and one control mean per kept replicate (all synthetic)."""
  odds = _a2_odds_on(FRAME, CONFIG.phi_terms)
  basis_k = phi(FRAME, CONFIG.phi_terms)[COMPARISON]
  y_c = Y_FRAME[COMPARISON]
  per_rep = np.array(
    [msm_bounds(od, yk, 1.0)[0] for od, yk in zip(sreps.reps.odds, sreps.reps.y, strict=True)]
  )
  noise = np.random.default_rng(29).normal(0.0, 0.3, per_rep.size)
  return odds, basis_k, y_c, msm_bounds(odds, y_c, 1.0)[0], per_rep + noise


def test_sharp_bound_test_equals_bound_test_at_lambda_one(monkeypatch):
  odds, basis_k, y_c, ybar_c, ybar_c_reps = a2_inputs()
  monkeypatch.setattr(sharp, 'linear_quantile', refuse)
  got = sharp_bound_test(odds, basis_k, y_c, ybar_c, sreps, ybar_c_reps, 1.0)
  assert got == bound_test(odds, y_c, ybar_c, sreps.reps, ybar_c_reps, 1.0)


@pytest.mark.parametrize(('lam', 'alpha'), [(1.25, 0.05), (3.0, 0.2)])
def test_sharp_bound_test_uses_the_sharp_bounds(lam, alpha):
  odds, basis_k, y_c, ybar_c, ybar_c_reps = a2_inputs()
  nu_minus, nu_plus = sharp_point_bounds(odds, basis_k, y_c, lam)
  per_rep = reference_rep_bounds(sreps, lam)
  sd_minus = float(np.std(ybar_c_reps - per_rep[:, 1], ddof=1))
  sd_plus = float(np.std(ybar_c_reps - per_rep[:, 0], ddof=1))
  t_plus, t_minus = (ybar_c - nu_minus) / sd_plus, -(ybar_c - nu_plus) / sd_minus
  got = sharp_bound_test(odds, basis_k, y_c, ybar_c, sreps, ybar_c_reps, lam, alpha)
  assert got.lam == lam
  assert (got.b_minus, got.b_plus) == pytest.approx((ybar_c - nu_plus, ybar_c - nu_minus), abs=1e-9)
  assert (got.sd_minus, got.sd_plus) == pytest.approx((sd_minus, sd_plus), abs=1e-9)
  assert (got.t_minus, got.t_plus) == pytest.approx((t_minus, t_plus), abs=1e-8)
  assert got.reject == (min(t_plus, t_minus) < scipy.stats.norm.ppf(alpha / 2.0))


@pytest.mark.parametrize('side', ['minus', 'plus'])
def test_sharp_bound_test_uses_the_two_sided_critical_value(side):
  # One t statistic at -1.8, between z(0.05) = -1.64 and z(0.025) = -1.96, and then at -2.0,
  # past z(0.025). At alpha = 0.05 the test rejects only the second.
  odds, basis_k, y_c, _, ybar_c_reps = a2_inputs()
  lam = 1.25
  nu_minus, nu_plus = sharp_point_bounds(odds, basis_k, y_c, lam)
  per_rep = reference_rep_bounds(sreps, lam)
  sd_minus = float(np.std(ybar_c_reps - per_rep[:, 1], ddof=1))
  sd_plus = float(np.std(ybar_c_reps - per_rep[:, 0], ddof=1))
  for t, reject in ((1.8, False), (2.0, True)):
    ybar_c = nu_plus + t * sd_minus if side == 'minus' else nu_minus - t * sd_plus
    got = sharp_bound_test(odds, basis_k, y_c, ybar_c, sreps, ybar_c_reps, lam)
    assert min(got.t_minus, got.t_plus) == pytest.approx(-t, abs=1e-9)
    assert got.reject == reject


def test_sharp_bound_test_rejects_far_from_the_bounds():
  odds, basis_k, y_c, ybar_c, ybar_c_reps = a2_inputs()
  far = sharp_bound_test(odds, basis_k, y_c, ybar_c + 50.0, sreps, ybar_c_reps + 50.0, 1.25)
  near = sharp_bound_test(odds, basis_k, y_c, ybar_c, sreps, ybar_c_reps, 1.25)
  assert far.reject and not near.reject


def test_sharp_bound_test_rejects_bad_input(monkeypatch):
  odds, basis_k, y_c, ybar_c, ybar_c_reps = a2_inputs()
  with pytest.raises(ValueError, match='ybar_c_reps'):
    sharp_bound_test(odds, basis_k, y_c, ybar_c, sreps, ybar_c_reps[:-1], 2.0)
  with pytest.raises(ValueError, match='finite'):
    sharp_bound_test(odds, basis_k, y_c, math.nan, sreps, ybar_c_reps, 2.0)
  bad = ybar_c_reps.copy()
  bad[0] = math.inf
  with pytest.raises(ValueError, match='finite'):
    sharp_bound_test(odds, basis_k, y_c, ybar_c, sreps, bad, 2.0)
  one = SharpReplicates(
    reps=MsmReplicates(odds=sreps.reps.odds[:1], y=sreps.reps.y[:1], ybar_t=sreps.reps.ybar_t[:1]),
    rows=sreps.rows[:1],
    basis=sreps.basis,
  )
  with pytest.raises(ValueError, match='at least 2'):
    sharp_bound_test(odds, basis_k, y_c, ybar_c, one, ybar_c_reps[:1], 2.0)
  n_kept = len(sreps.reps.odds)
  monkeypatch.setattr(
    sharp, '_replicate_bounds', lambda *args, **kwargs: np.tile([1.0, 2.0], (n_kept, 1))
  )
  with pytest.raises(ValueError, match='SD is 0'):
    sharp_bound_test(odds, basis_k, y_c, ybar_c, sreps, np.full(n_kept, 3.0), 2.0)


def test_sharp_lower_bound_is_one_when_the_test_accepts_at_one():
  odds, basis_k, y_c, ybar_c, ybar_c_reps = a2_inputs()
  args = (sreps.reps, ybar_c_reps)
  assert lower_bound(odds, y_c, ybar_c, *args) == 1.0
  assert sharp_lower_bound(odds, basis_k, y_c, ybar_c, sreps, ybar_c_reps) == 1.0


def test_sharp_lower_bound_searches_over_sharp_bound_test(monkeypatch):
  calls: list = []

  def fake(odds, basis_k, y_c, ybar_c, s, ybar_c_reps, lam, alpha=0.05):
    calls.append(alpha)
    nan = math.nan
    return BoundTest(lam, nan, nan, nan, nan, nan, nan, reject=lam < 1.6)

  monkeypatch.setattr(sharp, 'sharp_bound_test', fake)
  args = (OB, XB, YB, 1.0, sreps, np.zeros(len(sreps.reps.odds)))
  got = sharp_lower_bound(*args, alpha=0.1)
  assert 1.6 <= got <= 1.6 + 1e-3
  assert calls and all(alpha == 0.1 for alpha in calls)
  assert sharp_lower_bound(*args, cap=1.5) is None
