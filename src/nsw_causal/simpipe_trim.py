"""Phase 1 core of Stage 6: trimming one replication with BART, stored so any q can be rebuilt.

Spec `specs/nsw-benchmark-stage6-simulation.md`, "Trimming" and "Build". BART sees membership `s`
only (D2): `bart_frame` labels every simulated member `treated` and every non-member `cps`, with
one row number per covariate row. For each fit, `TrimShares` stores per row the count of draws
with e >= c and the posterior mean. Together these give `trim.retained_region` exactly for any q,
without a refit (`region_from_shares`). `fit_and_check` applies the frozen stability rule
(`DESIGN_FREEZE.md` line 211) at q = 0.5 only. Nothing here turns on `jax_enable_x64`.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl

from nsw_causal.design import CONFIG
from nsw_causal.nsw import NSW_SAMPLES, SAMPLE_DTYPE
from nsw_causal.odds_region import FROZEN_CUT
from nsw_causal.simrun import COVARIATES
from nsw_causal.trim import (
  MembershipFit,
  OverlapError,
  Region,
  _build_region,
  fit_membership_bart,
  retained_region,
)

C_CPS = FROZEN_CUT['cps']
Q_STABILITY = 0.5  # the stability rule is applied at q = 0.5 only, as plan 7 did for R21
MAX_CHANGED = 5  # more NSW men changing status than this doubles ndpost and nskip once


@dataclass(frozen=True)
class BartSettings:
  ndpost: int
  nskip: int
  chains: int

  def doubled(self) -> 'BartSettings':
    return BartSettings(2 * self.ndpost, 2 * self.nskip, self.chains)


def bart_frame(covariates: pl.DataFrame, s: np.ndarray) -> pl.DataFrame:
  """The frame BART fits: `COVARIATES`, then `sample`, `row` and `s`.

  `sample` is `treated` where `s`, else `cps`. `row` is the covariate row, 0..n-1. Any `sample`,
  `s`, `a` or `row` already in `covariates` is dropped first.
  """
  s = np.asarray(s, dtype=bool)
  if s.shape != (covariates.height,):
    raise ValueError(f's has shape {s.shape}, expected ({covariates.height},)')
  return covariates.select(COVARIATES).with_columns(
    pl.Series('sample', np.where(s, 'treated', 'cps'), dtype=pl.String).cast(SAMPLE_DTYPE),
    pl.Series('row', np.arange(covariates.height), dtype=pl.UInt32),
    pl.Series('s', s.astype(np.int8), dtype=pl.Int8),
  )


@dataclass(frozen=True)
class TrimShares:
  """One fit's per-row summaries. Entry j of `count` and `mean` belongs to row j of `rows`.

  `rows` is the fit's own `rows` (sample, row), in the fit's order.
  """

  rows: pl.DataFrame
  count: np.ndarray  # int32: the number of draws with e >= c
  n_draws: int
  mean: np.ndarray  # the fit's posterior mean, in the fit's dtype
  seed: int


def shares_from_fit(fit: MembershipFit, c: float) -> TrimShares:
  """Store the count of draws at or above `c`, and the mean, for each row of `fit`.

  The draws are compared with `c` exactly as `trim.retained_region` compares them, so ties at c
  count the same way.
  """
  return TrimShares(
    rows=fit.rows,
    count=(fit.draws >= c).sum(axis=0).astype(np.int32),
    n_draws=int(fit.draws.shape[0]),
    mean=fit.mean,
    seed=fit.settings['seed'],
  )


def region_from_shares(shares: TrimShares, c: float, q: float) -> Region:
  """`trim.retained_region` at (c, q), rebuilt from the stored count and mean.

  `c` must be the cut the shares were stored at. count / n_draws in float64 equals the frozen
  rule's mean of booleans exactly, so the NSW drops at q are the same.
  """
  drop_nsw = shares.count / shares.n_draws >= q
  return _build_region(shares.rows, drop_nsw, shares.mean, c, q, shares.seed)


def nsw_changed(a: Region, b: Region) -> int:
  """The number of NSW men whose `kept` differs between two regions. Comparison men never count."""
  other = b.keep.select('sample', 'row', pl.col('kept').alias('kept_b'))
  pair = a.keep.join(other, on=('sample', 'row'), validate='1:1')
  is_nsw = pl.col('sample').cast(pl.String).is_in(list(NSW_SAMPLES))
  return pair.filter(is_nsw & pl.col('kept').ne(pl.col('kept_b'))).height


@dataclass(frozen=True)
class TrimResult:
  """The two kept fits of one replication. The region comes from `first`.

  `changed_nsw` is the NSW count of the one stability check, made on the fits at the original
  settings: when `doubled`, it is the count (above `MAX_CHANGED`) that triggered the doubling.
  It is None when either region at `Q_STABILITY` raised `OverlapError`.
  """

  first: TrimShares
  second: TrimShares
  settings: BartSettings
  doubled: bool
  changed_nsw: int | None


def fit_and_check(
  frame: pl.DataFrame,
  seeds: tuple[int, int],
  settings: BartSettings,
  c: float = C_CPS,
  fitter: Callable[..., MembershipFit] = fit_membership_bart,
) -> TrimResult:
  """Fit BART with both seeds and apply the stability rule once, at `Q_STABILITY`.

  If either region is empty (`OverlapError`), nothing is doubled and `changed_nsw` is None. If
  more than `MAX_CHANGED` NSW men change status, both seeds are refitted once at
  `settings.doubled()` and those fits are kept, with no further check.
  """

  def fit_pair(at: BartSettings) -> tuple[MembershipFit, MembershipFit]:
    first, second = (
      fitter(
        frame,
        CONFIG.bart_covariates,
        seed,
        ndpost=at.ndpost,
        nskip=at.nskip,
        chains=at.chains,
      )
      for seed in seeds
    )
    return first, second

  first, second = fit_pair(settings)
  try:
    changed = nsw_changed(
      retained_region(first, c, Q_STABILITY), retained_region(second, c, Q_STABILITY)
    )
  except OverlapError:
    changed = None
  doubled = changed is not None and changed > MAX_CHANGED
  if doubled:
    settings = settings.doubled()
    first, second = fit_pair(settings)
  return TrimResult(
    first=shares_from_fit(first, c),
    second=shares_from_fit(second, c),
    settings=settings,
    doubled=doubled,
    changed_nsw=changed,
  )
