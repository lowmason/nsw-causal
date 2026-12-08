"""Fractional random weights (FRW) for the bootstrap statistics (plan 6, Task 3; D4 and D5).

`frw_weights` gives each man an Exp(1) draw divided by the mean of the draws in his group, so every
group's weights have mean 1 and the group sizes stay fixed (D5). `frw_bootstrap` runs a weighted
statistic over replicates, replicate r on child r of `SeedSequence(seed).spawn(n_boot)`, serially,
as `bootstrap.stratified_bootstrap` does. `count_weights` turns one stratified draw into the
weights that make a weighted statistic equal the frozen one on that draw.

`agreement` is the D4 rule. For each endpoint of the percentile interval at `level`,
|FRW - frozen| <= k * sqrt(se_FRW**2 + se_frozen**2), with k = 3. Each se is the SD (ddof 1, as
`realdata.summarize_boot`'s `boot_sd`) of that endpoint over `n_resample` resamples, with
replacement, of the finite replicate values. D4 gives one seed, so both draws use the same `seed`.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl

from nsw_causal.bootstrap import percentile_ci

# Takes, per group key, weights aligned with `groups[key]`; returns the replicate's statistics.
WStat = Callable[[dict[str, np.ndarray]], dict[str, float]]


def frw_weights(sizes: dict[str, int], rng: np.random.Generator) -> dict[str, np.ndarray]:
  """Per group, `size` Exp(1) draws divided by their mean. Groups are drawn in sorted key order.

  Raises `ValueError` for a group with no man: its mean is undefined.
  """
  weights = {}
  for key in sorted(sizes):
    if sizes[key] < 1:
      raise ValueError(f'group {key!r} has {sizes[key]} men; weights need at least one')
    draws = rng.exponential(1.0, sizes[key])
    weights[key] = draws / draws.mean()
  return weights


def frw_bootstrap(
  groups: dict[str, np.ndarray],
  stat: WStat,
  n_boot: int = 2000,
  *,
  seed: int,
) -> pl.DataFrame:
  """One row per replicate: `rep` plus the keys `stat` returns, sorted by `rep`.

  Replicate r uses child r of `SeedSequence(seed).spawn(n_boot)`, so its weights do not depend on
  the other replicates or on `n_boot`. `stat` gets weights aligned with each `groups[key]`.
  """
  sizes = {name: len(positions) for name, positions in groups.items()}
  rows = []
  for rep, child in enumerate(np.random.SeedSequence(seed).spawn(n_boot)):
    weights = frw_weights(sizes, np.random.default_rng(child))
    rows.append({'rep': rep, **stat(weights)})
  return pl.DataFrame(rows).sort('rep')


def count_weights(
  groups: dict[str, np.ndarray], draw: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
  """Per group, how often each man (in the order of `groups[key]`) is in the draw, as float64.

  A weighted statistic on these weights is the frozen statistic on the drawn rows. Raises
  `ValueError` when a draw holds a position that is not in its group.
  """
  weights = {}
  for key, positions in groups.items():
    positions, drawn = np.asarray(positions), np.asarray(draw[key])
    if not np.isin(drawn, positions).all():
      raise ValueError(f'group {key!r}: the draw holds a position outside the group')
    order = np.argsort(positions)
    index = order[np.searchsorted(positions[order], drawn)]
    weights[key] = np.bincount(index, minlength=positions.size).astype(np.float64)
  return weights


def endpoint_mc_se(
  values: np.ndarray, level: float, *, n_resample: int = 1000, seed: int
) -> tuple[float, float]:
  """The Monte Carlo SE of the lower and upper endpoint of the percentile interval (D4).

  Each is the SD (ddof 1) of that endpoint over `n_resample` resamples of `values`, with
  replacement and the same size. `values` must be finite.
  """
  values = np.asarray(values, dtype=np.float64)
  rng = np.random.default_rng(seed)
  ends = np.array(
    [
      percentile_ci(rng.choice(values, size=values.size, replace=True), level)
      for _ in range(n_resample)
    ]
  )
  se_lo, se_hi = ends.std(axis=0, ddof=1)
  return float(se_lo), float(se_hi)


@dataclass(frozen=True)
class Agreement:
  """One column's D4 check at one level: the two intervals, the tolerances and the verdict."""

  column: str
  level: float
  frozen_lo: float
  frozen_hi: float
  frw_lo: float
  frw_hi: float
  tol_lo: float
  tol_hi: float
  ok: bool


def _finite(draws: np.ndarray) -> np.ndarray:
  """The finite values, as `realdata.summarize_boot` takes them for its intervals."""
  draws = np.asarray(draws, dtype=np.float64)
  return draws[np.isfinite(draws)]


def agreement(
  column: str, frozen: np.ndarray, frw: np.ndarray, level: float, *, k: float = 3.0, seed: int
) -> Agreement:
  """D4: do the FRW and the frozen percentile intervals agree within Monte Carlo error?

  Both draw arrays drop their non-finite values (NaN for a failed replicate) first. `ok` holds when
  both endpoints are within `k * sqrt(se_frw**2 + se_frozen**2)` of each other.
  """
  frozen, frw = _finite(frozen), _finite(frw)
  frozen_lo, frozen_hi = percentile_ci(frozen, level)
  frw_lo, frw_hi = percentile_ci(frw, level)
  se_frozen_lo, se_frozen_hi = endpoint_mc_se(frozen, level, seed=seed)
  se_frw_lo, se_frw_hi = endpoint_mc_se(frw, level, seed=seed)
  tol_lo = k * math.hypot(se_frw_lo, se_frozen_lo)
  tol_hi = k * math.hypot(se_frw_hi, se_frozen_hi)
  ok = abs(frw_lo - frozen_lo) <= tol_lo and abs(frw_hi - frozen_hi) <= tol_hi
  return Agreement(column, level, frozen_lo, frozen_hi, frw_lo, frw_hi, tol_lo, tol_hi, ok)
