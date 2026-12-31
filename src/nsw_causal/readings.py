"""Second-reading rules for the benchmark report (plan 4, Task 2). Values in $1,000s.

Every rule here is a second reading set beside a frozen label. It never replaces the frozen
label, which stays as recorded. The standardized difference is an adaptation: the bias and the
benchmark share the treated men, so the RCT-DUPLICATE measure is not used as its authors define
it. The report says so. Intervals are checked as in `verdicts._check`.
"""

import math

import numpy as np
import scipy.stats

from nsw_causal.verdicts import (
  AGREES,
  DELTA_P,
  INCONCLUSIVE,
  INCONSISTENT,
  MATERIAL,
  PASS,
  _check,
)

# Steiner and Wong's four correspondence outcomes, keyed by the frozen bias verdict.
CORRESPONDENCE: dict[tuple[str, ...], str] = {
  (AGREES,): 'equivalence',
  (INCONSISTENT,): 'difference',
  (INCONSISTENT, AGREES): 'trivial difference',
  (INCONCLUSIVE,): 'indeterminacy',
}

DELTA_NET = 1.35  # $1,350 net-of-transfer margin, half of $2,700 (LaLonde 1986, note 6)
Z_975 = float(scipy.stats.norm.ppf(0.975))

DIFFERENCE = 'detected difference'
NOT_SUPPORTED = 'not supported by the pre-trend'
SUPPORTED = 'pre-trend interval contains zero'
NO_PRETREND = 'no pre-trend contrast'


def correspondence(verdict: tuple[str, ...]) -> str:
  """Map a frozen bias verdict to its correspondence outcome. Raises KeyError otherwise."""
  return CORRESPONDENCE[verdict]


def sign_preserving_delta(bench_point: float) -> float:
  """The sign-preserving margin: the size of the benchmark point estimate."""
  if not math.isfinite(bench_point):
    raise ValueError(f'bench_point must be finite, got {bench_point}')
  return abs(bench_point)


def effect_in_ci(effect: float, bench_ci95: tuple[float, float]) -> bool:
  """The effect estimate lies in the benchmark's 95% interval, endpoints included."""
  lo, hi = _check(bench_ci95, 'bench_ci95')
  return lo <= effect <= hi


def standardized_difference(b_point: float, b_draws: np.ndarray) -> tuple[float, int]:
  """The bias point over the sd (ddof 1) of its finite joint draws, and the draws used."""
  draws = np.asarray(b_draws, dtype=float)
  finite = draws[np.isfinite(draws)]
  if finite.size < 2:
    raise ValueError(f'need at least 2 finite draws, got {finite.size}')
  sd = float(np.std(finite, ddof=1))
  if sd == 0.0:
    raise ValueError('the draws have zero sd')
  return b_point / sd, int(finite.size)


def std_diff_agrees(z: float) -> bool:
  """The standardized difference is below 1.96 in size, strictly."""
  return abs(z) < Z_975


def placebo_second_reading(ci90: tuple[float, float], delta_p: float = DELTA_P) -> str:
  """Freeze §4 with one added branch: a 90% interval that excludes zero and is not inside
  +-delta_P is a detected difference. Order: PASS, MATERIAL, DIFFERENCE, INCONCLUSIVE."""
  lo, hi = _check(ci90, 'ci90')
  if -delta_p < lo and hi < delta_p:
    return PASS
  if hi < -delta_p or lo > delta_p:
    return MATERIAL
  if lo > 0 or hi < 0:
    return DIFFERENCE
  return INCONCLUSIVE


def brackets(bench: float, est_a: float, est_b: float) -> bool:
  """The benchmark lies between two estimates, endpoints included, in either order."""
  return min(est_a, est_b) <= bench <= max(est_a, est_b)


def pretrend_gate(pretrend_ci90: tuple[float, float] | None) -> str:
  """Mark an A6 verdict when the pre-trend contrast's 90% interval excludes zero."""
  if pretrend_ci90 is None:
    return NO_PRETREND
  lo, hi = _check(pretrend_ci90, 'pretrend_ci90')
  return NOT_SUPPORTED if lo > 0 or hi < 0 else SUPPORTED
