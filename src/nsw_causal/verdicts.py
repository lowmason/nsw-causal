"""Verdict rules for the bias (spec §8.2) and the placebo (freeze §4). Margins in $1,000s.

Boundaries (plan Review Focus 4, default G8): "lies inside [-delta, delta]" includes the
endpoints, and "excludes zero" means L > 0 or U < 0. The placebo rule keeps the strict
inequalities of freeze §4.
"""

import math

DELTA = 3.4  # $3,400 (freeze §2)
DELTA_P = 1.0  # $1,000 (freeze §4)

INCONSISTENT = 'inconsistent'
AGREES = 'agrees within delta'
INCONCLUSIVE = 'inconclusive'
PASS = 'pass'
MATERIAL = 'material discrepancy'


def _check(interval: tuple[float, float], name: str) -> tuple[float, float]:
  lo, hi = interval
  if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
    raise ValueError(f'{name} must be a finite interval with lo <= hi, got {interval}')
  return lo, hi


def bias_verdict(
  ci95: tuple[float, float], ci90: tuple[float, float], delta: float = DELTA
) -> tuple[str, ...]:
  """Spec §8.2: 'inconsistent' when the 95% interval excludes zero, 'agrees within delta' when
  the 90% interval lies inside [-delta, delta]. Both can hold. Neither gives ('inconclusive',)."""
  lo95, hi95 = _check(ci95, 'ci95')
  lo90, hi90 = _check(ci90, 'ci90')
  verdict = []
  if lo95 > 0 or hi95 < 0:
    verdict.append(INCONSISTENT)
  if -delta <= lo90 and hi90 <= delta:
    verdict.append(AGREES)
  return tuple(verdict) or (INCONCLUSIVE,)


def placebo_verdict(ci90: tuple[float, float], delta_p: float = DELTA_P) -> str:
  """Freeze §4: 'pass' when -delta_P < L_P and U_P < delta_P, 'material discrepancy' when
  U_P < -delta_P or L_P > delta_P, else 'inconclusive'."""
  lo, hi = _check(ci90, 'ci90')
  if -delta_p < lo and hi < delta_p:
    return PASS
  if hi < -delta_p or lo > delta_p:
    return MATERIAL
  return INCONCLUSIVE
