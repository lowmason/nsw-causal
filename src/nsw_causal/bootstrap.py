"""Stratified bootstrap with a fixed region (spec §7.4).

The caller passes row indices already restricted to the retained region. This module only
resamples within each named group, with replacement, and calls `stat` once per replicate, so the
estimate, the benchmark and the bias come from the same replicate.
"""

from collections.abc import Callable

import numpy as np
import polars as pl


def stratified_bootstrap(
  groups: dict[str, np.ndarray],
  stat: Callable[[dict[str, np.ndarray]], dict[str, float]],
  n_boot: int = 2000,
  *,
  seed: int,
) -> pl.DataFrame:
  """One row per replicate: `rep` plus the keys `stat` returns, sorted by `rep`.

  Replicate r uses child r of `SeedSequence(seed).spawn(n_boot)`, so its draw does not depend on
  the other replicates. Group sizes are preserved in every replicate.
  """
  names = sorted(groups)
  rows = []
  for rep, child in enumerate(np.random.SeedSequence(seed).spawn(n_boot)):
    rng = np.random.default_rng(child)
    draw = {
      name: rng.choice(np.asarray(groups[name]), size=len(groups[name]), replace=True)
      for name in names
    }
    rows.append({'rep': rep, **stat(draw)})
  return pl.DataFrame(rows).sort('rep')


def percentile_ci(draws: np.ndarray, level: float) -> tuple[float, float]:
  """Equal-tailed percentile interval at coverage `level` (for example 0.95)."""
  if not 0.0 < level < 1.0:
    raise ValueError(f'level must be in (0, 1), got {level}')
  tail = (1.0 - level) / 2.0
  lo, hi = np.quantile(np.asarray(draws, dtype=float), [tail, 1.0 - tail])
  return float(lo), float(hi)
