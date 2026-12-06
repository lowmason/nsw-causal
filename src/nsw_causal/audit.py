"""Covariate audit of the NSW frames (spec §8.1, audit Q1 to Q4).

Every function reads the shared frame schema from `nsw_causal.nsw.load_covariates`.
None touches `re78`.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import polars as pl

MEAN_COLUMNS = ('age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 're75', 'u74', 'u75')
CEILING_TOLERANCE = 1.0  # dollars


class BalanceResult(NamedTuple):
  """Hotelling's T^2 on the arm mean differences and its permutation p-value."""

  stat: float
  p_value: float
  n_perm: int
  seed: int


def covariate_means(frame: pl.DataFrame) -> pl.DataFrame:
  """One row per sample with the mean of each covariate, sorted by sample."""
  return frame.group_by('sample').agg(pl.col(*MEAN_COLUMNS).mean()).sort('sample')


def zero_counts(frame: pl.DataFrame, cols: Sequence[str] = ('re74', 're75')) -> pl.DataFrame:
  """Count and share of zeros in each column, by sample. Sorted by sample, then column."""
  parts = [
    frame.group_by('sample').agg(
      pl.lit(col).alias('col'),
      pl.col(col).eq(0).sum().alias('n_zero'),
      pl.col(col).eq(0).mean().alias('share'),
    )
    for col in cols
  ]
  return pl.concat(parts).sort('sample', 'col')


def ceiling_mass(frame: pl.DataFrame, col: str) -> pl.DataFrame:
  """By sample: the maximum of `col`, the rows at the maximum, and the rows within $1 of it."""
  top = pl.col(col).max()
  return (
    frame.group_by('sample')
    .agg(
      top.alias('maximum'),
      pl.col(col).eq(top).sum().alias('n_at_max'),
      pl.col(col).ge(top.sub(CEILING_TOLERANCE)).sum().alias('n_within_1'),
    )
    .sort('sample')
  )


def _hotelling(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
  """T^2 with the pooled covariance, for each row of `labels` (1 = treated, 0 = control)."""
  n = len(x)
  centered = x - x.mean(axis=0)
  total = centered.T @ centered
  n1 = labels.sum(axis=1)
  n0 = n - n1
  diff = labels @ x / n1[:, None] - (1 - labels) @ x / n0[:, None]
  weight = n1 * n0 / n
  within = total[None, :, :] - weight[:, None, None] * diff[:, :, None] * diff[:, None, :]
  solved = np.linalg.solve(within, diff[:, :, None])[:, :, 0]
  return weight * (n - 2) * np.einsum('ij,ij->i', diff, solved)


def permutation_balance(
  frame: pl.DataFrame, cols: Sequence[str], n_perm: int, seed: int
) -> BalanceResult:
  """Permutation test of joint covariate balance between `a == 1` and `a == 0`.

  Only NSW rows (`s == 1`) enter. The statistic is Hotelling's T^2 on the mean differences
  with the pooled covariance. Rows are ordered by `sample, row`. Labels are permuted within
  those rows, and p = (1 + #{T^2_perm >= T^2}) / (1 + n_perm).
  """
  if n_perm < 1:
    raise ValueError(f'n_perm must be at least 1, not {n_perm}')
  # Sorted, so the seed draws the same permutations whatever the row order.
  nsw = frame.filter(pl.col('s').eq(1)).sort('sample', 'row')
  labels = nsw['a'].to_numpy().astype(float)
  if labels.sum() == 0 or labels.sum() == len(labels):
    raise ValueError('permutation_balance needs NSW rows in both arms')
  x = nsw.select(list(cols)).to_numpy().astype(float)
  rng = np.random.default_rng(seed)
  permuted = rng.permuted(np.tile(labels, (n_perm, 1)), axis=1)
  try:
    stat = float(_hotelling(x, labels[None, :])[0])
    null = _hotelling(x, permuted)
  except np.linalg.LinAlgError as error:
    raise ValueError('the pooled covariance is singular') from error
  p_value = (1 + int(np.sum(null >= stat))) / (1 + n_perm)
  return BalanceResult(stat=stat, p_value=p_value, n_perm=n_perm, seed=seed)
