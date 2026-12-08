"""Two contrasts that use the experimental controls (spec R13 and R14).

- `adjusted_benchmark` (R14): the treated mean minus the controls' least-squares prediction,
  averaged over the treated men's covariates. The treated mean enters as in the unadjusted
  benchmark, so the cancellation of the treated mean in a bias contrast is kept. It is not
  `bench_adj`, the pooled regression of y on [1, A, phi] among the NSW men (plan G9, in
  `realdata.arm_stat`), which R14 rejects for bias contrasts because it breaks that
  cancellation. The form is used on its algebra: no source is cited for it (R14).
- `pseudo_treated_mean` (R13): the comparison men reweighted to the controls' covariates by
  A2's odds weights, with the controls in the place of the treated men.

Inputs are NumPy arrays: phi from `nsw_causal.basis.phi` (intercept first) and outcomes in
$1,000s.
"""

import numpy as np

from nsw_causal import arms


def adjusted_benchmark(
  phi_t: np.ndarray, phi_c: np.ndarray, y_t: np.ndarray, y_c: np.ndarray
) -> float:
  """The treated mean minus `arms.a1_linear`'s control mean, with the controls as comparison.

  Raises `np.linalg.LinAlgError` when `phi_c` has less than full column rank: least squares on
  the controls then has no unique solution. A singular fit is one of `sampledef.FAILURES`.
  """
  phi_c = np.asarray(phi_c, dtype=np.float64)
  rank = np.linalg.matrix_rank(phi_c)
  if rank < phi_c.shape[1]:
    raise np.linalg.LinAlgError(
      f"the controls' regression is singular: rank {rank} of {phi_c.shape[1]} columns"
    )
  y_t = np.asarray(y_t, dtype=np.float64)
  return float(y_t.mean() - arms.a1_linear(phi_t, phi_c, y_c).control_mean)


def pseudo_treated_mean(phi_c: np.ndarray, phi_k: np.ndarray, y_k: np.ndarray) -> float:
  """`arms.a2_odds`'s control mean with the controls `phi_c` in the place of the treated men.

  `phi_k` and `y_k` are the comparison men's basis and outcomes.
  """
  return arms.a2_odds(phi_c, phi_k, y_k).control_mean
