"""Marginal sensitivity model for the primary arm A2 (spec §9; memo "Sensitivity model for odds
weights"; Zhao, Small and Bhattacharya 2019, checked in `reports/nsw/results/paper_check.md`).

Each comparison man's A2 odds weight o_j may move by a factor h_j in [1/Lambda, Lambda]. The
control mean sum(o h y) / sum(o h) then ranges over [nu-, nu+], which `msm_bounds` finds by the
threshold rule (memo lines 496-508; the paper's Proposition 4.5). The ATT bounds are the treated
mean minus nu+ and minus nu-. `ci_lambda` takes the percentile interval of those bounds over one
shared set of bootstrap replicates (memo lines 518-522), so the intervals nest in Lambda and
`lambda_star` can bisect. The set holds the replicates whose A2 refit succeeded; `MsmReplicates`
counts the others. `lambda_b` applies the same rules to the point bounds after unblinding.

Outcomes are in $1,000s, as everywhere in the estimators.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl

import nsw_causal.arms as arm_module
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.design import CONFIG
from nsw_causal.realdata import bootstrap_groups
from nsw_causal.simrun import ARM_FAILURES

GRID = (1.0, 1.25, 1.5, 2.0, 3.0)  # spec §9
FIRST_BRACKET = 3.0  # plan G7: the upper bracket starts at the top of the grid and doubles
MIN_REPLICATES = 2  # fewer successful refits cannot form an interval (`realdata.summarize_boot`)
REDUCED_TERMS = tuple(t for t in CONFIG.phi_terms if t not in CONFIG.sensitivity_calibration_terms)


@dataclass(frozen=True)
class MsmReplicates:
  """Per successful replicate: the A2 odds and outcomes of the drawn comparison men, and the
  treated mean. The three are aligned: entry i of each belongs to the same replicate.

  `failed` holds the indices (0-based, in draw order) of the replicates whose A2 refit failed.
  They are left out of `odds`, `y` and `ybar_t`, so `ci_lambda` never sees them.
  """

  odds: list[np.ndarray]
  y: list[np.ndarray]
  ybar_t: np.ndarray
  failed: tuple[int, ...] = ()

  @property
  def n_failed(self) -> int:
    """The number of replicates whose A2 refit failed."""
    return len(self.failed)

  @property
  def n_boot(self) -> int:
    """The number of replicates drawn: the kept ones plus the failed ones."""
    return len(self.odds) + len(self.failed)


def _require_interval(n_kept: int, n_failed: int) -> None:
  """Raise `ValueError` unless `n_kept` replicates are enough to form an interval."""
  if n_kept < MIN_REPLICATES:
    raise ValueError(
      f'CI_Lambda needs at least {MIN_REPLICATES} replicates with a successful A2 refit; '
      f'{n_kept} of {n_kept + n_failed} succeeded'
    )


def msm_bounds(odds: np.ndarray, y: np.ndarray, lam: float) -> tuple[float, float]:
  """(nu-, nu+): the min and max of sum(o h y) / sum(o h) over h in [1/lam, lam]^n.

  One sort by y, then cumulative sums over all n + 1 splits: 1/lam on the k smallest y and lam
  on the rest gives the candidates for nu+; lam and 1/lam swapped gives those for nu-. Splits
  inside a run of tied y values are feasible points too, so ties cannot push a bound past the
  true extreme.
  """
  odds = np.asarray(odds, dtype=np.float64)
  y = np.asarray(y, dtype=np.float64)
  if not lam >= 1.0:
    raise ValueError(f'lam must be at least 1, got {lam}')
  if odds.ndim != 1 or odds.shape != y.shape or odds.size == 0:
    raise ValueError(f'odds {odds.shape} and y {y.shape} must be equal, non-empty 1-d arrays')
  if not (np.isfinite(odds).all() and (odds > 0).all() and np.isfinite(y).all()):
    raise ValueError('odds must be positive and finite, and y finite')
  order = np.argsort(y, kind='stable')
  o, oy = odds[order], odds[order] * y[order]
  # Totals of the k smallest, k = 0..n.
  low_o = np.concatenate([[0.0], np.cumsum(o)])
  low_oy = np.concatenate([[0.0], np.cumsum(oy)])
  high_o, high_oy = low_o[-1] - low_o, low_oy[-1] - low_oy
  inv = 1.0 / lam
  upper = (inv * low_oy + lam * high_oy) / (inv * low_o + lam * high_o)
  lower = (lam * low_oy + inv * high_oy) / (lam * low_o + inv * high_o)
  return float(lower.min()), float(upper.max())


def collect_replicates(
  frame: pl.DataFrame, y: np.ndarray, seed: int, n_boot: int = 2000
) -> MsmReplicates:
  """A2 refit on each stratified replicate of `bootstrap_groups(frame)` (freeze §6.2).

  The draws are those of `arm_stat` in step 3: the same resampler, seed and groups, and the A2
  fit on phi(CONFIG.phi_terms). The control group is drawn but never read. A replicate whose A2
  refit raises one of `ARM_FAILURES` is recorded in `failed` and left out of the other fields;
  every replicate is still drawn, so the kept ones are those of step 3. Raises `ValueError` when
  fewer than `MIN_REPLICATES` refits succeed.
  """
  y = np.asarray(y, dtype=np.float64)
  if y.shape != (frame.height,):
    raise ValueError(f'y has shape {y.shape}; the frame has {frame.height} rows')
  groups = bootstrap_groups(frame)
  for key in ('treated', 'comparison'):
    if not np.isfinite(y[groups[key]]).all():
      raise ValueError(f'y is missing or not finite for some {key} men')
  basis = phi(frame, CONFIG.phi_terms)
  odds_list: list[np.ndarray] = []
  y_list: list[np.ndarray] = []
  ybar_list: list[float] = []
  failed: list[int] = []

  def stat(draw: dict[str, np.ndarray]) -> dict[str, float]:
    t, k = np.asarray(draw['treated']), np.asarray(draw['comparison'])
    rep = len(odds_list) + len(failed)
    try:
      fit = arm_module.a2_odds(basis[t], basis[k], y[k])
    except ARM_FAILURES:
      failed.append(rep)
      return {'ybar_t': math.nan}
    odds_list.append(np.exp(basis[k] @ fit.info['beta']))
    y_list.append(y[k])
    ybar_list.append(float(y[t].mean()))
    return {'ybar_t': ybar_list[-1]}

  stratified_bootstrap(groups, stat, n_boot, seed=seed)
  _require_interval(len(odds_list), len(failed))
  return MsmReplicates(
    odds=odds_list, y=y_list, ybar_t=np.array(ybar_list, dtype=np.float64), failed=tuple(failed)
  )


def ci_lambda(reps: MsmReplicates, lam: float, alpha: float = 0.05) -> tuple[float, float]:
  """CI_Lambda = [Q_{alpha/2}(tau-_b), Q_{1-alpha/2}(tau+_b)] (memo lines 518-522).

  tau-_b = ybar_t_b - nu+_b and tau+_b = ybar_t_b - nu-_b, each with its own replicate's treated
  mean. Quantiles use NumPy's default linear rule, as `bootstrap.percentile_ci` does. Only the
  replicates in `reps` count, that is, those whose A2 refit succeeded: at Lambda = 1 this is the
  percentile interval of the non-NaN `att_A2` draws. Raises `ValueError` when fewer than
  `MIN_REPLICATES` replicates are kept.
  """
  _require_interval(len(reps.odds), reps.n_failed)
  bounds = np.array(
    [msm_bounds(o, y, lam) for o, y in zip(reps.odds, reps.y, strict=True)], dtype=np.float64
  )
  ybar_t = np.asarray(reps.ybar_t, dtype=np.float64)
  tau_minus = ybar_t - bounds[:, 1]
  tau_plus = ybar_t - bounds[:, 0]
  return (
    float(np.quantile(tau_minus, alpha / 2.0)),
    float(np.quantile(tau_plus, 1.0 - alpha / 2.0)),
  )


def _smallest_lambda(holds: Callable[[float], bool], tol: float, cap: float) -> float | None:
  """The smallest Lambda in [1, cap] where `holds` turns true, to within `tol` (plan G7).

  1.0 when it holds at 1. Otherwise the upper bracket starts at 3 and doubles up to `cap`;
  None when it still fails at `cap`. Bisection returns the bracket's upper end, where `holds` is
  true. `holds` must be monotone in Lambda, as nested bounds make it.
  """
  if holds(1.0):
    return 1.0
  low, high = 1.0, min(FIRST_BRACKET, cap)
  while not holds(high):
    if high >= cap:
      return None
    low, high = high, min(2.0 * high, cap)
  while high - low > tol:
    mid = 0.5 * (low + high)
    if holds(mid):
      high = mid
    else:
      low = mid
  return high


def lambda_star(
  reps: MsmReplicates, alpha: float = 0.05, tol: float = 1e-3, cap: float = 96.0
) -> float | None:
  """Lambda*: the smallest Lambda with 0 in CI_Lambda. None means "> cap"."""

  def holds(lam: float) -> bool:
    lo, hi = ci_lambda(reps, lam, alpha)
    return lo <= 0.0 <= hi

  return _smallest_lambda(holds, tol, cap)


def lambda_b(
  odds: np.ndarray, y_c: np.ndarray, ybar_c: float, tol: float = 1e-3, cap: float = 96.0
) -> float | None:
  """Lambda_b: the smallest Lambda with nu-(Lambda) <= ybar_c <= nu+(Lambda), on the point
  bounds of the full-group odds `odds` and comparison outcomes `y_c`. None means "> cap"."""

  def holds(lam: float) -> bool:
    lo, hi = msm_bounds(odds, y_c, lam)
    return lo <= ybar_c <= hi

  return _smallest_lambda(holds, tol, cap)


def _a2_odds_on(frame: pl.DataFrame, terms: Sequence[str]) -> np.ndarray:
  """Fitted A2 odds of the comparison men in `frame`, on phi(terms), with their scale kept."""
  group = frame.get_column('group').cast(pl.String)
  t = np.flatnonzero(group.eq('treated').to_numpy())
  k = np.flatnonzero(group.eq('comparison').to_numpy())
  if t.size == 0 or k.size == 0:
    raise ValueError('the frame needs treated and comparison men')
  basis = phi(frame, terms)
  fit = arm_module.a2_odds(basis[t], basis[k], np.zeros(k.size))
  return np.exp(basis[k] @ fit.info['beta'])


def calibration_ratios(
  frame: pl.DataFrame,
  full_terms: Sequence[str] = CONFIG.phi_terms,
  reduced_terms: Sequence[str] = REDUCED_TERMS,
) -> np.ndarray:
  """r_j for each comparison man in `frame` (in frame order): his A2 odds on `full_terms` over
  his A2 odds on `reduced_terms` (memo line 531). Under correct models r has mean 1 over the
  comparison men."""
  return _a2_odds_on(frame, full_terms) / _a2_odds_on(frame, reduced_terms)
