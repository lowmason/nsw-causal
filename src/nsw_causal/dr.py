"""The doubly robust A6 (spec R15): A6's odds weights plus a regression of the change score.

Source: Sant'Anna and Zhao (2020), "Doubly robust difference-in-differences estimators",
*Journal of Econometrics* 219(1), 101-122, read in full as arXiv v3 (`specs/nsw-refrences.md`,
"Third readings"). Page numbers are the printed pages of arXiv v3.

- The panel estimand tau^{dr,p} (equations 2.6 and 2.7, page 8) weights the change
  DeltaY - mu_{0,Delta}(X) by w_1 = D / E[D] on treated units and, on comparison units, by the
  odds p(X) / (1 - p(X)) normalized to sum to one. mu_{0,Delta}(X) models the mean change among
  comparison units given X and is fitted on comparison units only (page 8).
- The sample estimator (equations 3.1 and 3.2, pages 12-13) puts empirical means and fitted
  models in their place. Its control mean is then the treated mean of mu_{0,Delta}(X), plus the
  odds-weighted comparison mean of DeltaY - mu_{0,Delta}(X). The paper does not print this form
  as an equation. It follows from (2.6) and (3.1) by algebra, and it is the form computed here.
- Double robustness (Theorem 1(a), page 9): the estimand is the ATT if either the propensity
  model or the outcome change model is right.

This is the paper's generic estimator, with A2's logit maximum likelihood for the weights and
ordinary least squares for mu_{0,Delta}(X) = phi_D' beta. It is not the paper's improved
estimator (Section 3.1, pages 14-16), so the inference result of its Theorem 2 does not cover
`se_if`, which treats both fits as known, as `arms.a4_augmented` does. With beta = 0 the
estimator is the frozen A6.
"""

import numpy as np

from nsw_causal import arms


def a6_dr(
  phi_d_t: np.ndarray,
  phi_d_c: np.ndarray,
  dy_c: np.ndarray,
  *,
  beta: np.ndarray | None = None,
) -> arms.ArmFit:
  """A6DR: the treated mean of phi_D' beta plus the A2-weighted mean of the comparison residuals.

  `phi_d_t` and `phi_d_c` are phi_D of the treated and comparison units, and `dy_c` is the
  comparison units' change score, in $1,000s. With `beta=None`, beta is least squares of `dy_c`
  on `phi_d_c`. The weights are A2's odds weights on phi_D, as in `arms.a6_cdid`. `info` holds
  `beta`, `prediction` (the treated mean of phi_D' beta) and `correction` (the weighted mean of
  the residuals dy_c - phi_d_c @ beta). The SE is the weights times those residuals.
  """
  phi_d_t = np.asarray(phi_d_t, dtype=np.float64)
  phi_d_c = np.asarray(phi_d_c, dtype=np.float64)
  dy_c = np.asarray(dy_c, dtype=np.float64)
  if beta is None:
    beta = np.linalg.lstsq(phi_d_c, dy_c, rcond=None)[0]
  weighting = arms.a2_odds(phi_d_t, phi_d_c, dy_c)
  residual = dy_c - phi_d_c @ beta
  prediction = float(phi_d_t.mean(axis=0) @ beta)
  correction = float(weighting.weights @ residual)
  info = {'beta': beta, 'prediction': prediction, 'correction': correction}
  se = arms._weighted_se(weighting.weights, residual)
  return arms.ArmFit('A6DR', prediction + correction, weighting.weights, se, info)
