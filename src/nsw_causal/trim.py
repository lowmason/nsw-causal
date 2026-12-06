"""Membership model for the trimming region R (spec §7.2 step 1, audit Q7).

`fit_membership_bart` fits probit BART for `s`, membership of the NSW sample, with bartz
`mc_gbart(type='pbart')`. bartz refuses `jax_enable_x64`, so this module never turns it on.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
import polars as pl
from bartz.BART import mc_gbart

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
