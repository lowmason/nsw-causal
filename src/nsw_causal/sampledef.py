"""Sample-definition pieces (spec requirements 22 and 23).

Requirement 23, a check that reads no outcome. Smith and Todd (2005) state the Dehejia-Wahba
(DW) sample rule: every man randomly assigned January to April 1976, plus later men only with
zero earnings in months 13 to 24 before assignment. So every DW man with RE74 > 0 is an early
assignee. An early assignee with RE74 = 0 cannot be told from a late one. The files identify
the early sample only if no early assignee has RE74 = 0.

Facts from Smith and Todd (2005) S322 and S324 are *confirmed* in `reports/nsw/DATA_AUDIT.md:163`.

Requirement 22, the DW subsample without the 1974 terms. `NO74_PHI`, `NO74_PHI_D` and
`NO74_BART` are the frozen term lists with the re74 terms removed. `a2_a6_stat` is the A2/A6
replicate statistic of `notebooks/nsw_10_lalonde.py`. It takes the outcomes as an argument and
loads none itself.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polars as pl

from nsw_causal import arms
from nsw_causal.design import CONFIG, RE74_TERMS
from nsw_causal.simrun import ARM_FAILURES

GROUPS: tuple[str, ...] = ('treated', 'control')
EARLY_RA: dict[str, int] = {'treated': 108, 'control': 142}
DW_SIZES: dict[str, int] = {'treated': 185, 'control': 260}

NO74_PHI: tuple[str, ...] = tuple(t for t in CONFIG.phi_terms if t not in RE74_TERMS)
NO74_PHI_D: tuple[str, ...] = tuple(t for t in CONFIG.phi_d_terms if t not in RE74_TERMS)
NO74_BART: tuple[str, ...] = tuple(c for c in CONFIG.bart_covariates if c not in ('re74', 'u74'))
# Exploratory only: a singular fit also counts as a failed replicate, as in the R_L run.
FAILURES: tuple[type[BaseException], ...] = (*ARM_FAILURES, np.linalg.LinAlgError)


@dataclass(frozen=True)
class EarlyAssignmentCount:
  group: str
  n_dw: int
  n_re74_positive: int
  n_early_ra: int

  @property
  def n_late(self) -> int:
    """Later assignees. All have RE74 = 0 by the DW rule."""
    return self.n_dw - self.n_early_ra

  @property
  def n_early_zero(self) -> int:
    """Early assignees with RE74 = 0, who the files cannot tell from late ones."""
    return self.n_early_ra - self.n_re74_positive

  @property
  def consistent(self) -> bool:
    """Every man with RE74 > 0 must be an early assignee."""
    return self.n_re74_positive <= self.n_early_ra

  @property
  def identified(self) -> bool:
    return self.n_early_zero == 0


def early_assignment_counts(covariates: pl.DataFrame) -> list[EarlyAssignmentCount]:
  """Count, per group, the men with RE74 > 0 against Smith and Todd's early-RA size.

  Reads only `sample` and `u74`. Raises `ValueError` on an outcome column or on a group size
  that differs from `DW_SIZES`.
  """
  if 're78' in covariates.columns:
    raise ValueError('the early-assignment check reads no outcome: drop the re78 column')
  counts = []
  for group in GROUPS:
    rows = covariates.filter(pl.col('sample').eq(group))
    if rows.height != DW_SIZES[group]:
      raise ValueError(f'{group}: {rows.height} rows, expected {DW_SIZES[group]}')
    counts.append(
      EarlyAssignmentCount(
        group=group,
        n_dw=rows.height,
        n_re74_positive=rows.filter(pl.col('u74').eq(0)).height,
        n_early_ra=EARLY_RA[group],
      )
    )
  return counts


def require_consistent(counts: list[EarlyAssignmentCount]) -> None:
  """Stop when a group has more RE74 > 0 men than early assignees.

  That would mean the reading of the DW rule is wrong, and the finding cannot rest on it.
  """
  bad = [k.group for k in counts if not k.consistent]
  if bad:
    raise RuntimeError(f'RE74 > 0 men exceed the early-RA size in {bad}: the DW reading is wrong')


def a2_a6_stat(
  basis: np.ndarray, basis_d: np.ndarray, y: np.ndarray, re75: np.ndarray
) -> Callable[[dict[str, np.ndarray]], dict[str, float]]:
  """The replicate statistic of `nsw_10_lalonde.stat`, for `bootstrap.stratified_bootstrap`.

  `basis` is phi and `basis_d` is phi_D, one row per retained man. `y` and `re75` are RE78 and
  RE75 in $1,000s. The returned function takes a draw of row positions under `treated`,
  `control` and `comparison`. It returns `ybar_t`, `ybar_c`, `bench` (`ybar_t - ybar_c`), then
  for A2 and A6 in turn `cm_<arm>`, `att_<arm>`, `b_<arm>` (`att - bench`) and `fail_<arm>`.
  A2 weights RE78 by odds on phi. A6 weights RE78 - RE75 by odds on phi_D and subtracts that
  mean from the treated mean of RE78 - RE75. An arm that raises one of `FAILURES` gets NaN and
  `fail_<arm> = 1.0`. Any other exception propagates.
  """

  def stat(draw: dict[str, np.ndarray]) -> dict[str, float]:
    dt, dc, dk = draw['treated'], draw['control'], draw['comparison']
    ybar_t = float(y[dt].mean())
    ybar_t_dy = float((y[dt] - re75[dt]).mean())
    ybar_c = float(y[dc].mean())
    bench = ybar_t - ybar_c
    out = {'ybar_t': ybar_t, 'ybar_c': ybar_c, 'bench': bench}
    for name in ('A2', 'A6'):
      try:
        if name == 'A2':
          cm = arms.a2_odds(basis[dt], basis[dk], y[dk]).control_mean
          att = ybar_t - cm
        else:
          cm = arms.a6_cdid(basis_d[dt], basis_d[dk], y[dk] - re75[dk]).control_mean
          att = ybar_t_dy - cm
        failed = 0.0
      except FAILURES:
        cm = att = math.nan
        failed = 1.0
      out |= {
        f'cm_{name}': cm,
        f'att_{name}': att,
        f'b_{name}': att - bench,
        f'fail_{name}': failed,
      }
    return out

  return stat
