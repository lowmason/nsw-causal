"""The replicate statistic of the new estimates on a region (spec R13 to R16).

`region_stat` returns the stored A2/A6 columns of `sampledef.a2_a6_stat` and the new columns
from the same draw, so each new contrast uses the estimate, the benchmark and the bias of one
replicate (R2). It takes the outcomes as an argument and loads none itself.
"""

import math
from collections.abc import Callable

import numpy as np

from nsw_causal import benchmarks, dr, sampledef
from nsw_causal.realdata import Stat


def _guarded(fit: Callable[[], float]) -> tuple[float, float]:
  """(value, failure flag): NaN and 1.0 when the fit raises one of `sampledef.FAILURES`."""
  try:
    return fit(), 0.0
  except sampledef.FAILURES:
    return math.nan, 1.0


def region_stat(basis: np.ndarray, basis_d: np.ndarray, y: np.ndarray, re75: np.ndarray) -> Stat:
  """The statistic for `bootstrap.stratified_bootstrap`, a superset of `sampledef.a2_a6_stat`.

  `basis` is phi and `basis_d` is phi_D, one row per retained man. `y` and `re75` are RE78 and
  RE75 in $1,000s. The returned function takes a draw of row positions under `treated` (t),
  `control` (c) and `comparison` (k). It returns every key of `sampledef.a2_a6_stat` with the
  same values, then:

  - `ybar_t_dy`: the treated mean of y - re75.
  - `cm_pt`, `fail_pt`: `benchmarks.pseudo_treated_mean(basis[c], basis[k], y[k])`.
    `b_pt = ybar_c - cm_pt` is the bias with the controls as pseudo-treated, and
    `gap_pt = cm_pt - cm_A2` comes from the two fits, not from the two biases (R13).
  - `bench_or`, `fail_or`: `benchmarks.adjusted_benchmark(basis[t], basis[c], y[t], y[c])`, and
    `b_or_A2`, `b_or_A6`: `att_A2 - bench_or` and `att_A6 - bench_or` (R14).
  - `cm_A6DR`, `att_A6DR`, `b_A6DR`, `fail_A6DR`: `dr.a6_dr(basis_d[t], basis_d[k], dy[k])` with
    dy = y - re75, `att_A6DR = ybar_t_dy - cm_A6DR` and `b_A6DR = att_A6DR - bench` (R15, R16).

  Each new fit catches `sampledef.FAILURES` on its own: its keys get NaN and its `fail_<name>`
  gets 1.0, and the other keys are unchanged. Any other exception propagates.
  """
  stored = sampledef.a2_a6_stat(basis, basis_d, y, re75)
  dy = y - re75

  def stat(draw: dict[str, np.ndarray]) -> dict[str, float]:
    t, c, k = draw['treated'], draw['control'], draw['comparison']
    out = stored(draw)
    ybar_t_dy = float(dy[t].mean())
    cm_pt, fail_pt = _guarded(lambda: benchmarks.pseudo_treated_mean(basis[c], basis[k], y[k]))
    bench_or, fail_or = _guarded(
      lambda: benchmarks.adjusted_benchmark(basis[t], basis[c], y[t], y[c])
    )
    cm_dr, fail_dr = _guarded(lambda: dr.a6_dr(basis_d[t], basis_d[k], dy[k]).control_mean)
    att_dr = ybar_t_dy - cm_dr
    return out | {
      'ybar_t_dy': ybar_t_dy,
      'cm_pt': cm_pt,
      'b_pt': out['ybar_c'] - cm_pt,
      'gap_pt': cm_pt - out['cm_A2'],
      'fail_pt': fail_pt,
      'bench_or': bench_or,
      'b_or_A2': out['att_A2'] - bench_or,
      'b_or_A6': out['att_A6'] - bench_or,
      'fail_or': fail_or,
      'cm_A6DR': cm_dr,
      'att_A6DR': att_dr,
      'b_A6DR': att_dr - out['bench'],
      'fail_A6DR': fail_dr,
    }

  return stat
