"""Tests for the scaled draws and the simulated experiment of Stage 6 (synthetic frames only)."""

import numpy as np
import pytest
from scipy.special import expit

import nsw_causal.simrun as simrun
from nsw_causal.simulate import U_LOGIT, _gamma_index, _phi, solve_intercept
from nsw_causal.simulate_low import (
  BART_SLOTS,
  BOOT_SLOT,
  DATA_SLOT,
  K_LOW,
  N_REP,
  P_TREATED,
  PILOT_FIRST_CHILD,
  ROOT_SEED,
  SCENARIO_BASE,
  SPLIT_SLOT,
  arm_split,
  draw_replication,
  draw_scaled,
  replication_seed,
  scenario_k,
)


def _kish(p: np.ndarray) -> float:
  return float(p.sum() ** 2 / (p**2).sum())


def test_constants():
  assert (ROOT_SEED, N_REP, PILOT_FIRST_CHILD) == (20261219, 1000, 1000)
  assert DATA_SLOT == simrun._DATA == 0
  assert (SPLIT_SLOT, BART_SLOTS, BOOT_SLOT) == (1, (2, 3), 4)
  assert P_TREATED == 185 / 445
  assert SCENARIO_BASE == {'a': 'a', 'a_low': 'a', 'e_low': 'e'}
  assert K_LOW is None


def test_scenario_k_is_one_for_a_and_k_low_otherwise():
  assert scenario_k('a', 1.7) == 1.0
  assert scenario_k('a_low', 1.7) == 1.7
  assert scenario_k('e_low', 1.7) == 1.7


def test_replication_seed_equals_spawn():
  kids = np.random.SeedSequence(ROOT_SEED).spawn(5)
  for r in range(5):
    got = replication_seed(ROOT_SEED, r).generate_state(4).tolist()
    assert got == kids[r].generate_state(4).tolist()


@pytest.mark.parametrize(('frozen', 'name'), [('a', 'a'), ('e', 'e_low')])
def test_k1_reproduces_frozen_draws(frame3000, frozen, name):
  seed = np.random.SeedSequence(20261206).spawn(3)[2]
  old, _ = simrun.draw_replicate(frozen, frame3000, seed)
  new = draw_replication(frame3000, name, 1.0, seed)
  for field in ('s', 'y0', 'y1', 'y_obs_c'):
    assert np.array_equal(getattr(old, field), getattr(new, field))
  assert old.truth == new.truth


def test_a_ignores_k_low(frame3000):
  seed = replication_seed(ROOT_SEED, 3)
  one = draw_replication(frame3000, 'a', 1.0, seed)
  other = draw_replication(frame3000, 'a', 2.5, seed)
  assert np.array_equal(one.s, other.s)
  assert np.array_equal(one.y0, other.y0)


def test_a_low_uses_k_low_and_differs_from_a(frame3000):
  seed = replication_seed(ROOT_SEED, 3)
  base = draw_replication(frame3000, 'a', 2.0, seed)
  low = draw_replication(frame3000, 'a_low', 2.0, seed)
  assert not np.array_equal(base.s, low.s)
  direct = draw_scaled(frame3000, np.random.default_rng(simrun._sub_seed(seed, 0)), 'a', 2.0)
  assert np.array_equal(low.s, direct.s)
  assert np.array_equal(low.y0, direct.y0)


def test_e_low_scales_the_u_term_with_k(frame3000):
  # The membership index of (e) is k * (gamma + U_LOGIT * u): u is drawn first, so the same rng
  # gives the same u, and a replay of the index must reproduce s.
  k = 2.0
  seed = replication_seed(ROOT_SEED, 5)
  got = draw_replication(frame3000, 'e_low', k, seed)
  rng = np.random.default_rng(simrun._sub_seed(seed, 0))
  x = _phi(frame3000.select(simrun.COVARIATES))
  u = rng.standard_normal(frame3000.height)
  eta = k * (_gamma_index(x) + U_LOGIT * u)
  expect = rng.random(eta.size) < expit(solve_intercept(eta) + eta)
  assert np.array_equal(got.s, expect)


def test_scaled_draw_keeps_445_expected_members(frame3000):
  x = _phi(frame3000.select(simrun.COVARIATES))
  for k in (0.5, 2.0):
    eta = k * _gamma_index(x)
    assert expit(solve_intercept(eta) + eta).sum() == pytest.approx(445)
  for k in (0.5, 2.0):
    counts = [
      int(draw_scaled(frame3000, np.random.default_rng(seed), 'a', k).s.sum()) for seed in range(20)
    ]
    assert abs(np.mean(counts) - 445) < 15


def test_larger_k_concentrates_membership(frame3000):
  x = _phi(frame3000.select(simrun.COVARIATES))
  ess = []
  for k in (1.0, 2.0):
    eta = k * _gamma_index(x)
    ess.append(_kish(expit(solve_intercept(eta) + eta)))
  assert ess[1] < ess[0]


def test_arm_split_only_members_and_ratio():
  s = np.r_[np.ones(4450, bool), np.zeros(1000, bool)]
  t = arm_split(s, replication_seed(ROOT_SEED, 0))
  assert not t[~s].any()
  assert t.sum() / s.sum() == pytest.approx(185 / 445, abs=0.02)


def test_arm_split_is_reproducible_and_independent_of_data_slot():
  s = np.r_[np.ones(4450, bool), np.zeros(1000, bool)]
  seed = replication_seed(ROOT_SEED, 0)
  first = arm_split(s, seed)
  assert np.array_equal(first, arm_split(s, seed))
  data_slot = np.random.default_rng(simrun._sub_seed(seed, DATA_SLOT)).random(s.size) < P_TREATED
  assert not np.array_equal(first, data_slot & s)
  split_slot = np.random.default_rng(simrun._sub_seed(seed, SPLIT_SLOT)).random(s.size) < P_TREATED
  assert np.array_equal(first, split_slot & s)


def test_arm_split_draws_over_all_rows_not_only_members():
  # rng.random(n) runs over every row, so the draw for row i does not depend on s.
  seed = replication_seed(ROOT_SEED, 2)
  s1 = np.r_[np.ones(100, bool), np.zeros(100, bool)]
  s2 = np.r_[np.ones(50, bool), np.zeros(50, bool), np.ones(50, bool), np.zeros(50, bool)]
  t1, t2 = arm_split(s1, seed), arm_split(s2, seed)
  common = np.flatnonzero(s1 & s2)
  assert np.array_equal(t1[common], t2[common])
