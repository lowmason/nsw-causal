"""The De Bartolomeis lower bound on confounding strength (plan 4, Task 4; R8).

De Bartolomeis, Abad, Donhauser and Yang (2024), PMLR version: Algorithm 1 (Section 3.1) and the
bound of Section 3.2 (equation (3) in PMLR, equation (2) in arXiv v4).

The bias is b = ATT - benchmark on one region. The treated mean cancels, so at Lambda the bias
bounds are b- = ybar_c - nu+ and b+ = ybar_c - nu-. Here (nu-, nu+) = `msm_bounds` on the
full-group A2 odds and comparison outcomes, and ybar_c is the retained control mean. In each kept
replicate, b-_b = ybar_c_b - nu+_b and b+_b = ybar_c_b - nu-_b. sd- and sd+ are their SDs
(ddof 1). T+ = b+ / sd+ and T- = -b- / sd-. The test rejects H0(Lambda) when
min(T+, T-) < z_{alpha/2}, the alpha/2-quantile of the standard normal, about -1.96 at
alpha = .05 (Algorithm 1, step 5). The bound is the smallest Lambda that the test does not
reject, found by the bracketing rule of `sensitivity._smallest_lambda` (plan G7). At Lambda = 1,
T+ = -T- = b / sd, so the bound is 1 exactly when |b| / sd <= 1.96: the R6 standardized
difference.

Three adaptations of the paper:
- The estimand is the ATT on the region, where the paper has an ATE over the trial population.
- The bounds are the parametric MSM bounds from the A2 odds, where the paper uses B-Learner,
  DVDS or QB.
- The SD is the joint-replicate SD: the control mean and the bounds come from the same stratified
  replicate, where the paper uses the independent-sample formula.

`support_inclusion` checks, on covariates only, whether the comparison men cover the treated
men's covariates (the paper's Assumption 2.3 read on the retained region). It refuses a frame
with `re78`.

Outcomes are in $1,000s, as everywhere in the estimators.
"""

import math
from dataclasses import dataclass

import numpy as np
import polars as pl
import scipy.stats

from nsw_causal.sensitivity import MIN_REPLICATES, MsmReplicates, _smallest_lambda, msm_bounds

BINARY = ('black', 'hisp', 'married', 'nodegree', 'u74', 'u75')
CONTINUOUS = ('age', 'educ', 're74', 're75')
SUPPORT_COLUMNS = (
  'covariate',
  *BINARY,
  'n_treated',
  'n_comparison',
  'treated_min',
  'treated_max',
  'comparison_min',
  'comparison_max',
  'inside',
)


@dataclass(frozen=True)
class BoundTest:
  """The test of H0(Lambda) at one Lambda: the bias bounds, their SDs, the two statistics and
  the decision."""

  lam: float
  b_minus: float
  b_plus: float
  sd_minus: float
  sd_plus: float
  t_minus: float
  t_plus: float
  reject: bool


def kept_reps(reps: MsmReplicates) -> np.ndarray:
  """The draw indices of the kept replicates, in draw order: `range(reps.n_boot)` minus
  `reps.failed`. Entry i of `reps.odds` belongs to replicate `kept_reps(reps)[i]`."""
  keep = np.ones(reps.n_boot, dtype=bool)
  keep[np.asarray(reps.failed, dtype=np.int64)] = False
  return np.flatnonzero(keep)


def bound_test(
  odds: np.ndarray,
  y_c: np.ndarray,
  ybar_c: float,
  reps: MsmReplicates,
  ybar_c_reps: np.ndarray,
  lam: float,
  alpha: float = 0.05,
) -> BoundTest:
  """Test H0(lam) (Algorithm 1). `ybar_c_reps[i]` is the control mean of the replicate that
  gave `reps.odds[i]`.

  Raises `ValueError` when `ybar_c_reps` is not aligned with the kept replicates, when fewer
  than `MIN_REPLICATES` are kept, when a control mean is not finite, or when an SD is 0.
  """
  ybar_c_reps = np.asarray(ybar_c_reps, dtype=np.float64)
  n_kept = len(reps.odds)
  if ybar_c_reps.shape != (n_kept,):
    raise ValueError(f'ybar_c_reps has shape {ybar_c_reps.shape}; reps keeps {n_kept} replicates')
  if n_kept < MIN_REPLICATES:
    raise ValueError(f'the test needs at least {MIN_REPLICATES} kept replicates, got {n_kept}')
  if not (math.isfinite(ybar_c) and np.isfinite(ybar_c_reps).all()):
    raise ValueError('ybar_c and ybar_c_reps must be finite')
  nu_minus, nu_plus = msm_bounds(odds, y_c, lam)
  per_rep = np.array(
    [msm_bounds(o, y, lam) for o, y in zip(reps.odds, reps.y, strict=True)], dtype=np.float64
  )
  b_minus, b_plus = ybar_c - nu_plus, ybar_c - nu_minus
  sd_minus = float(np.std(ybar_c_reps - per_rep[:, 1], ddof=1))
  sd_plus = float(np.std(ybar_c_reps - per_rep[:, 0], ddof=1))
  if not (sd_minus > 0.0 and sd_plus > 0.0):
    raise ValueError(f'an SD is 0 at Lambda = {lam}: sd- = {sd_minus}, sd+ = {sd_plus}')
  t_plus = b_plus / sd_plus
  t_minus = -b_minus / sd_minus
  z = float(scipy.stats.norm.ppf(alpha / 2.0))
  return BoundTest(
    lam=float(lam),
    b_minus=float(b_minus),
    b_plus=float(b_plus),
    sd_minus=sd_minus,
    sd_plus=sd_plus,
    t_minus=float(t_minus),
    t_plus=float(t_plus),
    reject=bool(min(t_plus, t_minus) < z),
  )


def lower_bound(
  odds: np.ndarray,
  y_c: np.ndarray,
  ybar_c: float,
  reps: MsmReplicates,
  ybar_c_reps: np.ndarray,
  alpha: float = 0.05,
  tol: float = 1e-3,
  cap: float = 96.0,
) -> float | None:
  """The smallest Lambda in [1, cap] that `bound_test` does not reject, to within `tol`.
  None means "> cap"."""

  def holds(lam: float) -> bool:
    return not bound_test(odds, y_c, ybar_c, reps, ybar_c_reps, lam, alpha).reject

  return _smallest_lambda(holds, tol, cap)


def support_inclusion(frame: pl.DataFrame) -> pl.DataFrame:
  """Do the comparison men cover the treated men's covariates? Covariates only.

  First one row per binary pattern of `BINARY` among the treated men, sorted, with
  `n_treated`, `n_comparison` and `inside` (some comparison man shares the pattern). Then one
  row per `CONTINUOUS` covariate, with the treated and comparison min and max, and `inside`:
  the treated range lies in the comparison range, endpoints included. Control men are not
  read. Columns are `SUPPORT_COLUMNS`; each kind of row leaves the other kind's columns null.

  Raises `ValueError` when the frame has a `re78` column, or no treated or comparison man.
  """
  if 're78' in frame.columns:
    raise ValueError('support_inclusion reads covariates only; the frame has a re78 column')
  group = pl.col('group').cast(pl.String)
  treated = frame.filter(group.eq('treated'))
  comparison = frame.filter(group.eq('comparison'))
  for name, men in (('treated', treated), ('comparison', comparison)):
    if men.is_empty():
      raise ValueError(f'the frame has no {name} man')
  patterns = (
    treated.group_by(BINARY)
    .agg(pl.len().alias('n_treated'))
    .join(comparison.group_by(BINARY).agg(pl.len().alias('n_comparison')), on=BINARY, how='left')
    .with_columns(pl.col('n_comparison').fill_null(0))
    .with_columns(pl.col('n_comparison').gt(0).alias('inside'))
    .sort(BINARY)
  )
  ranges = pl.DataFrame(
    {
      'covariate': list(CONTINUOUS),
      'treated_min': [treated.get_column(c).min() for c in CONTINUOUS],
      'treated_max': [treated.get_column(c).max() for c in CONTINUOUS],
      'comparison_min': [comparison.get_column(c).min() for c in CONTINUOUS],
      'comparison_max': [comparison.get_column(c).max() for c in CONTINUOUS],
    },
    schema_overrides={c: pl.Float64 for c in SUPPORT_COLUMNS if c.endswith(('_min', '_max'))},
  ).with_columns(
    pl.col('comparison_min')
    .le(pl.col('treated_min'))
    .and_(pl.col('treated_max').le(pl.col('comparison_max')))
    .alias('inside')
  )
  return pl.concat([patterns, ranges], how='diagonal').select(SUPPORT_COLUMNS)
