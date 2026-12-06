"""Outcome-model basis phi(X) (spec §7.2). Earnings enter in $1,000s."""

from collections.abc import Sequence

import numpy as np
import polars as pl

_EARNINGS_SCALE = 1000.0
_SQUARES = {'age2': 'age', 'educ2': 'educ', 're74_2': 're74', 're75_2': 're75'}
_EARNINGS = ('re74', 're75')


def _column(name: str) -> pl.Expr:
  source = _SQUARES.get(name, name)
  expr = pl.col(source).cast(pl.Float64)
  if source in _EARNINGS:
    expr = expr.truediv(_EARNINGS_SCALE)
  return expr.pow(2).alias(name) if name in _SQUARES else expr.alias(name)


def phi(frame: pl.DataFrame, terms: Sequence[str]) -> np.ndarray:
  """Return an n x (1 + len(terms)) float64 array, intercept first.

  Terms: age, age2, educ, educ2, black, hisp, married, nodegree, re74, re75, re74_2,
  re75_2, u74, u75. Earnings are divided by 1,000 before squaring.
  """
  body = frame.select([_column(t) for t in terms]).to_numpy().astype(np.float64)
  return np.column_stack([np.ones(frame.height), body.reshape(frame.height, len(terms))])
