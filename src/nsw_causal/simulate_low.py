"""Scaled draws for the low-overlap scenarios of Stage 6 and the simulated experiment.

Spec `specs/nsw-benchmark-stage6-simulation.md`: scenarios `a_low` and `e_low` multiply the whole
membership log-odds index of (a) and (e) by one factor k. The intercept is re-solved by
`simulate.solve_intercept` so the expected member count stays at 445, and the outcome laws are
unchanged. Every coefficient is read from `simulate`; none is typed here. Scenario `a` is the
frozen draw (k = 1). Each replication also splits its members into treated men and experimental
controls (*assumption*: each member is treated with probability 185/445).
"""

import numpy as np
import polars as pl

from nsw_causal import simrun
from nsw_causal.simulate import (
  U_LOGIT,
  U_OUTCOME,
  SimData,
  _gamma_index,
  _linear_y0,
  _members,
  _phi,
  _sim_data,
)

ROOT_SEED = 20261219
N_REP = 1000
PILOT_FIRST_CHILD = 1000  # pilots use children 1000 and up, so they never touch a run's draws

# Spawn-key slots of a replication's seed. The data slot is the frozen one.
DATA_SLOT = simrun._DATA
SPLIT_SLOT = 1
BART_SLOTS = (2, 3)
BOOT_SLOT = 4

P_TREATED = 185 / 445  # the real ratio of treated men to NSW members

SCENARIO_BASE: dict[str, str] = {'a': 'a', 'a_low': 'a', 'e_low': 'e'}
K_LOW: float | None = 1.5  # approved k, plan D6 (a_low median ESS 165.8 at the freeze BART setting)


def scenario_k(name: str, k_low: float) -> float:
  """The scale of scenario `name`: 1 for the frozen (a), `k_low` for the low-overlap scenarios."""
  return 1.0 if name == 'a' else k_low


def replication_seed(root: int, rep: int) -> np.random.SeedSequence:
  """Child `rep` of `SeedSequence(root).spawn(...)`, built without spawning the others."""
  return np.random.SeedSequence(root, spawn_key=(rep,))


def draw_scaled(frame: pl.DataFrame, rng: np.random.Generator, base: str, k: float) -> SimData:
  """Scenario `base` ('a' or 'e') with its membership log-odds multiplied by `k`.

  Draw order as frozen: (a) S then noise; (e) U, then S, then noise.
  """
  x = _phi(frame)
  if base == 'a':
    s = _members(k * _gamma_index(x), rng)
    return _sim_data(frame, s, _linear_y0(x, rng))
  if base == 'e':
    u = rng.standard_normal(frame.height)
    s = _members(k * (_gamma_index(x) + U_LOGIT * u), rng)
    return _sim_data(frame, s, _linear_y0(x, rng) + U_OUTCOME * u)
  raise ValueError(f'unknown base scenario: {base!r}')


def draw_replication(
  covariates: pl.DataFrame, name: str, k_low: float, seed: np.random.SeedSequence
) -> SimData:
  """The data draw of one replication of scenario `name`, on the data slot of its seed."""
  frame = covariates.select(simrun.COVARIATES)
  rng = np.random.default_rng(simrun._sub_seed(seed, DATA_SLOT))
  return draw_scaled(frame, rng, SCENARIO_BASE[name], scenario_k(name, k_low))


def arm_split(s: np.ndarray, seed: np.random.SeedSequence) -> np.ndarray:
  """Treated men among the members: each member is treated with probability 185/445.

  The uniform draw runs over all rows on the split slot, then is AND-ed with `s`.
  """
  rng = np.random.default_rng(simrun._sub_seed(seed, SPLIT_SLOT))
  return (rng.random(s.size) < P_TREATED) & s
