"""Membership model and trimming region R (spec §7.2, audit Q7).

`fit_membership_bart` fits probit BART for `s`, membership of the NSW sample, with bartz
`mc_gbart(type='pbart')`. bartz refuses `jax_enable_x64`, so this module never turns it on.
`retained_region` applies steps 2 and 3 to the draws, `region_stability` compares two fits (step 4),
and `fit_membership_logistic` with `logistic_region` give the logistic comparator.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
import polars as pl
from bartz.BART import mc_gbart
from scipy.optimize import minimize
from scipy.special import expit

from nsw_causal.basis import phi
from nsw_causal.nsw import NSW_SAMPLES

BART_COVARIATES: tuple[str, ...] = (
  'age',
  'educ',
  'black',
  'hisp',
  'married',
  'nodegree',
  're74',
  're75',
  'u74',
  'u75',
)
NTREE = 50  # bartz's default for pbart (spec §4), passed explicitly so `settings` is exact
KEEPEVERY = 10  # bartz's default thinning for pbart
# The response, and the arm label that R must be blind to (spec §7.3, D2).
EXCLUDED = ('s', 'a')


@dataclass(frozen=True)
class MembershipFit:
  """Posterior draws of each man's membership probability.

  Column j of `draws` and entry j of `mean` belong to row j of `rows`.
  """

  draws: np.ndarray  # (ndpost * chains, n), the chains stacked on the draw axis
  mean: np.ndarray  # (n,), the posterior mean over all draws
  rows: pl.DataFrame  # sample, row
  settings: dict


def fit_membership_bart(
  frame: pl.DataFrame,
  covariates: Sequence[str],
  seed: int,
  ndpost: int = 1000,
  nskip: int = 1000,
  chains: int = 4,
) -> MembershipFit:
  """Fit probit BART for `s` on `covariates`, taken as given, with earnings in dollars.

  Rows are sorted by `sample, row` first, so a seed gives the same fit whatever the input
  order. Each chain discards `nskip` burn-in iterations and keeps `ndpost` draws, one every
  `KEEPEVERY` iterations. bartz's `ndpost` counts draws over all chains, so it receives
  `ndpost * chains`. The cutpoints are evenly spaced over each covariate's range, so a
  change of earnings units would not change the bins.
  """
  if isinstance(covariates, str):
    raise ValueError(f'covariates must be a sequence of names, not the string {covariates!r}')
  excluded = sorted(set(EXCLUDED).intersection(covariates))
  if excluded:
    raise ValueError(f'covariates must not include {excluded}: s is the response, a the arm')
  ordered = frame.sort('sample', 'row')
  s = ordered.get_column('s')
  if not (s.eq(1).any() and s.eq(0).any()):
    raise ValueError('the frame needs both NSW rows (s == 1) and comparison rows (s == 0)')
  fit = mc_gbart(
    ordered.select(list(covariates)).to_numpy().astype(np.float32),
    s.to_numpy().astype(np.float32),
    type='pbart',
    ntree=NTREE,
    ndpost=ndpost * chains,
    nskip=nskip,
    keepevery=KEEPEVERY,
    mc_cores=chains,
    seed=seed,
    printevery=None,
  )
  draws = np.asarray(fit.prob_train)
  settings = {
    'library': f'bartz {version("bartz")}',
    'type': 'pbart',
    'covariates': tuple(covariates),
    'seed': seed,
    'ndpost': ndpost,
    'nskip': nskip,
    'chains': chains,
    'ntree': NTREE,
    'keepevery': KEEPEVERY,
  }
  return MembershipFit(
    draws=draws, mean=draws.mean(axis=0), rows=ordered.select('sample', 'row'), settings=settings
  )


class OverlapError(ValueError):
  """No NSW man or no comparison man is retained, so there is no common-support region."""


@dataclass(frozen=True)
class Region:
  """The retained region R: one row per man, with the rule's inputs.

  `seed` is the membership fit's seed, or NO_SEED for a point-probability (logistic) region.
  """

  keep: pl.DataFrame  # sample, row, kept (bool), reason (str)
  c: float
  q: float
  seed: int


NO_SEED = -1
KEPT = 'retained'
NSW_DROPPED = 'nsw: membership share at or above c reaches q'
COMPARISON_DROPPED = 'comparison: mean membership below the lowest retained NSW man'


def _build_region(
  rows: pl.DataFrame, drop_nsw: np.ndarray, mean: np.ndarray, c: float, q: float, seed: int
) -> Region:
  """Apply step 3 to the NSW drops of step 2 and package the result."""
  is_nsw = rows.get_column('sample').is_in(list(NSW_SAMPLES)).to_numpy()
  keep_nsw = is_nsw & ~drop_nsw

  def counts(n_dropped_comparison: int) -> str:
    return (
      f'(NSW {is_nsw.sum()}, comparison {(~is_nsw).sum()}; '
      f'step 2 dropped {(is_nsw & drop_nsw).sum()} NSW men, '
      f'step 3 dropped {n_dropped_comparison} comparison men; c={c}, q={q})'
    )

  if not keep_nsw.any():
    raise OverlapError(f'no NSW man is retained {counts(0)}')
  floor = mean[keep_nsw].min()
  drop_comparison = ~is_nsw & (mean < floor)
  if not (~is_nsw & ~drop_comparison).any():
    raise OverlapError(f'no comparison man is retained {counts(drop_comparison.sum())}')
  kept = keep_nsw | (~is_nsw & ~drop_comparison)
  reason = np.where(kept, KEPT, np.where(is_nsw, NSW_DROPPED, COMPARISON_DROPPED))
  keep = rows.select('sample', 'row').with_columns(
    pl.Series('kept', kept, dtype=pl.Boolean), pl.Series('reason', reason, dtype=pl.String)
  )
  return Region(keep=keep.sort('sample', 'row'), c=c, q=q, seed=seed)


def retained_region(fit: MembershipFit, c: float, q: float) -> Region:
  """Spec §7.2 steps 2 and 3 on the posterior draws.

  An NSW man is dropped if the share of his draws with e >= c is at least q. A comparison man
  is dropped if his posterior mean is below the smallest posterior mean among retained NSW men.
  Only `fit` is read, never the arm label, so R is blind to arm (D2). Raises `OverlapError` if
  either group ends empty.
  """
  share = np.mean(fit.draws >= c, axis=0)
  return _build_region(fit.rows, share >= q, fit.mean, c, q, fit.settings['seed'])


def region_stability(a: Region, b: Region) -> int:
  """The number of men whose retained status differs between two regions (spec §7.2 step 4)."""
  joined = a.keep.select('sample', 'row', 'kept').join(
    b.keep.select('sample', 'row', pl.col('kept').alias('kept_b')), on=('sample', 'row'), how='full'
  )
  if joined.get_column('kept').is_null().any() or joined.get_column('kept_b').is_null().any():
    raise ValueError('the two regions must cover the same men')
  return int(joined.filter(pl.col('kept').ne(pl.col('kept_b'))).height)


LOGIT_ATOL = 1e-8  # converged: one more Newton step moves no fitted log-odds by more than this
NEWTON_STEPS = 10  # cap on the steps that finish the BFGS solve


class LogisticConvergenceError(RuntimeError):
  """The logistic fit found no maximum-likelihood estimate, for example under separation."""


def _newton_step(x: np.ndarray, y: np.ndarray, beta: np.ndarray) -> np.ndarray:
  p = expit(x @ beta)
  hessian = (x * (p * (1.0 - p))[:, None]).T @ x
  return np.linalg.solve(hessian, x.T @ (p - y))


def fit_logistic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
  """Maximum-likelihood logistic coefficients for a design matrix `x` and 0/1 response `y`.

  BFGS on the negative log-likelihood with its analytic gradient, in SciPy float64 (JAX stays
  at float32), then up to NEWTON_STEPS Newton steps. With squared earnings terms in the
  thousands, BFGS can stop on precision loss at the optimum, short of its gradient tolerance, so
  its own flag is not the test. The fit has converged when one more Newton step would move no
  fitted log-odds by more than LOGIT_ATOL. Otherwise it raises LogisticConvergenceError.
  `x` carries its own intercept column.
  """
  x = np.asarray(x, dtype=np.float64)
  y = np.asarray(y, dtype=np.float64)

  def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
    eta = x @ beta
    return float(np.sum(np.logaddexp(0.0, eta) - y * eta)), x.T @ (expit(eta) - y)

  beta = minimize(objective, np.zeros(x.shape[1]), jac=True, method='BFGS').x
  for _ in range(NEWTON_STEPS + 1):
    try:
      step = _newton_step(x, y, beta)
    except np.linalg.LinAlgError as error:
      raise LogisticConvergenceError(f'logistic fit has a singular Hessian: {error}') from error
    if not np.all(np.isfinite(step)):
      break
    if np.max(np.abs(x @ step)) <= LOGIT_ATOL:
      return beta
    beta = beta - step
  raise LogisticConvergenceError(
    f'logistic fit did not converge: log-odds still move after {NEWTON_STEPS} Newton steps'
  )


def fit_membership_logistic(frame: pl.DataFrame, terms: Sequence[str]) -> np.ndarray:
  """Fitted P(s = 1) from maximum-likelihood logistic regression on phi(terms).

  Probabilities follow the row order of `frame`.
  """
  x = phi(frame, terms)
  y = frame.get_column('s').to_numpy().astype(np.float64)
  return expit(x @ fit_logistic(x, y))


def logistic_region(p: np.ndarray, frame: pl.DataFrame, c: float) -> Region:
  """Steps 2 and 3 with point probabilities: an NSW man is dropped if p >= c.

  `p[j]` belongs to row j of `frame`. A point estimate has one value per man, so the share of
  draws is 0 or 1 and any q in (0, 1] gives this rule: Region.q is recorded as 1.0.
  """
  p = np.asarray(p, dtype=np.float64)
  rows = frame.select('sample', 'row')
  return _build_region(rows, p >= c, p, c, 1.0, NO_SEED)
