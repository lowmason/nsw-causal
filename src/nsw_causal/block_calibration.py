"""Block calibration of Lambda (spec requirement 20; plan 6, D3). It reads no outcome.

The frozen calibration (`sensitivity.calibration_ratios`, memo line 531) refits the A2 odds model
without the RE75 terms and reports, for each comparison man, r_j: his A2 odds on the full phi
over his A2 odds on the reduced phi. R20 joins it with one ratio for each block of D3: the odds
model is refit with the block's terms left out of phi. The `re75` block is the frozen ratio.

Per block, `block_summary` gives the frozen uncentered summary of r (the quantiles in
`QUANTILES`, the mean, and the share of r in [1/Lambda, Lambda] for each Lambda it is given) and
D3's added column `spread_centered`: the median over the men of max(r/g, g/r), with g the
geometric mean of r. It is 1 when r is constant and never below 1. A reduced fit that raises one
of `sampledef.FAILURES` gives a row marked failed, with its reason, not a crash.

The ratios are odds over odds, with no unit.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

from nsw_causal.design import CONFIG
from nsw_causal.sampledef import FAILURES
from nsw_causal.sensitivity import calibration_ratios

# D3: one block per source covariate, in this order.
BLOCKS: dict[str, tuple[str, ...]] = {
  'age': ('age', 'age2'),
  'educ': ('educ', 'educ2'),
  'black': ('black',),
  'hisp': ('hisp',),
  'married': ('married',),
  'nodegree': ('nodegree',),
  're74': ('re74', 're74_2', 'u74'),
  're75': ('re75', 're75_2', 'u75'),
}
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)  # the frozen calibration's (sensitivity.md:47)
QUANTILE_KEYS = ('q05', 'q25', 'q50', 'q75', 'q95')


def reduced_terms(block: str) -> tuple[str, ...]:
  """`CONFIG.phi_terms` without the terms of `block`, in phi order. KeyError for another name."""
  dropped = BLOCKS[block]
  return tuple(term for term in CONFIG.phi_terms if term not in dropped)


def block_ratios(frame: pl.DataFrame, block: str) -> np.ndarray:
  """r_j for each comparison man in `frame`: the frozen ratio with `block` left out of phi."""
  return calibration_ratios(frame, CONFIG.phi_terms, reduced_terms(block))


def _require_ratios(r: np.ndarray) -> np.ndarray:
  r = np.asarray(r, dtype=np.float64)
  if r.ndim != 1 or r.size == 0:
    raise ValueError(f'the ratios must be a non-empty 1-d array, got shape {r.shape}')
  if not (np.isfinite(r).all() and (r > 0).all()):
    raise ValueError('the ratios must be positive and finite')
  return r


def share_key(lam: float) -> str:
  """The summary key of the share at `lam`, with Lambda printed as the frozen table prints it."""
  return f'share_{lam:g}'


def share_in_box(r: np.ndarray, lam: float) -> float:
  """The share of r in the closed box [1/lam, lam], as the frozen calibration computes it. At
  lam = 1 the box is the single point 1."""
  r = np.asarray(r, dtype=np.float64)
  return float(np.mean((r >= 1.0 / lam) & (r <= lam)))


def spread_centered(r: np.ndarray) -> float:
  """D3: the median over the men of max(r/g, g/r), with g the geometric mean of r."""
  r = _require_ratios(r)
  g = float(np.exp(np.mean(np.log(r))))
  return float(np.median(np.maximum(r / g, g / r)))


def block_summary(r: np.ndarray, lambdas: Sequence[float]) -> dict[str, float]:
  """D3's summary of r: `q05` to `q95` (NumPy's linear rule), the uncentered `mean`,
  `share_<lam>` for each lam in `lambdas`, and `spread_centered`. Raises `ValueError` unless r
  is a non-empty 1-d array of positive, finite ratios."""
  r = _require_ratios(r)
  summary = {key: float(q) for key, q in zip(QUANTILE_KEYS, np.quantile(r, QUANTILES), strict=True)}
  summary['mean'] = float(r.mean())
  for lam in lambdas:
    summary[share_key(lam)] = share_in_box(r, lam)
  summary['spread_centered'] = spread_centered(r)
  return summary


@dataclass(frozen=True, eq=False)
class BlockRow:
  """One block on one region. When a fit raised one of `sampledef.FAILURES`, `ratios` and
  `summary` are None and `error` holds the exception's type and message."""

  block: str
  ratios: np.ndarray | None
  summary: dict[str, float] | None
  error: str | None = None

  @property
  def failed(self) -> bool:
    return self.error is not None


def block_row(frame: pl.DataFrame, block: str, lambdas: Sequence[float]) -> BlockRow:
  """The ratios of `block` and their summary on `lambdas`, or a row marked failed when a fit
  raises one of `sampledef.FAILURES`. Any other exception propagates."""
  try:
    r = block_ratios(frame, block)
  except FAILURES as error:
    return BlockRow(block, None, None, f'{type(error).__name__}: {error}')
  return BlockRow(block, r, block_summary(r, lambdas))


def block_rows(frame: pl.DataFrame, lambdas: Sequence[float]) -> dict[str, BlockRow]:
  """`block_row` for every block, in `BLOCKS` order."""
  return {block: block_row(frame, block, lambdas) for block in BLOCKS}
