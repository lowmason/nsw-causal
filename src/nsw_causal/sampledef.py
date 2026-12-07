"""Sample-definition checks that read no outcome (spec requirement 23).

Smith and Todd (2005) state the Dehejia-Wahba (DW) sample rule: every man randomly assigned
January to April 1976, plus later men only with zero earnings in months 13 to 24 before
assignment. So every DW man with RE74 > 0 is an early assignee. An early assignee with
RE74 = 0 cannot be told from a late one. The files identify the early sample only if no early
assignee has RE74 = 0.

Facts from Smith and Todd (2005) S322 and S324 are *confirmed* in `reports/nsw/DATA_AUDIT.md:163`.
"""

from dataclasses import dataclass

import polars as pl

GROUPS: tuple[str, ...] = ('treated', 'control')
EARLY_RA: dict[str, int] = {'treated': 108, 'control': 142}
DW_SIZES: dict[str, int] = {'treated': 185, 'control': 260}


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
