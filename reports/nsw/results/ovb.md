# Omitted-variable bias for the coefficient of A (spec §9, optional)

Written by `notebooks/nsw_06_sensitivity.py` on 2026-12-07. This is the omitted-variable-bias analysis of Cinelli and Hazlett (2020), with 1975 earnings as the benchmark covariate. Its target is a regression coefficient, not an arm. The conditions under which that coefficient is the ATT are in the next section. The experimental controls are not in the regression, and their outcomes were not loaded. This file gives no verdict.

- Paper: Cinelli, C. and Hazlett, C. (2020), "Making sense of sensitivity: extending omitted variable bias", JRSS-B 82(1), 39-67, doi 10.1111/rssb.12348. "(n)" is an equation of the article and "S(n)" an equation of its on-line supplement. The bias and the standard error are (12) and (13) (§4.1). The robustness value is (18) and its form with a t-test level is (19) and (20) (§4.3.1). The bounds from an observed covariate are (21) and (22) (§4.4), derived in S(59) to S(84). The partial R² from a t-statistic is S(28).
- Command: `uv run python notebooks/nsw_06_sensitivity.py`, run from the head `3d9bbf3` (the notebook and these results are committed on top of it).
- Outcome load: the same single load as `sensitivity.md`: `treated, cps`, purpose `G4 step 4 sensitivity`. The OVB section reuses that frame and adds no load.
- Region: `region_cps.parquet`, SHA-256 `ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8` (freeze §5.4). The regression has 4,133 men: 154 retained treated men and 3,979 retained CPS-SSA-1 men (freeze §5.3). The retained controls are not in it.
- Regression: least squares of RE78 on A and phi of `age, age2, educ, educ2, black, hisp, married, nodegree, re74, re75, re74_2, re75_2, u74, u75`, where phi holds an intercept. It has 16 columns and 4,117 residual degrees of freedom. The standard error is the classical least-squares one, which is what the paper's equation (9) assumes (*assumption*).
- Benchmark X_j: the group of the 1975-earnings terms, `re75, re75_2, u75`, at k_D = k_Y = 1 (*assumption*: the unobserved confounder explains no more of the treatment and the outcome than those terms do). The confounder is taken as orthogonal to the covariates, as in the paper (*assumption*).
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.

Labels: the coefficient, its standard error and t, the partial R² values, the robustness values and the adjusted results are *estimate*s. The degrees of freedom are *closed form*. The benchmark strength k, the level α and the share q are *assumption*s.

## When the coefficient is the ATT (spec §9)

The target of this analysis is the coefficient β of A in least squares of y on A and phi, over the retained treated and CPS men on R. This section states when β is the ATT. The result is population algebra from the Frisch-Waugh theorem (*closed form*). It is derived here, not taken from the paper.

Notation. Ã is the residual of A after its linear projection on phi, which holds an intercept. g(phi) = E[Y(0) | phi]. τ₁(phi) = E[Y(1) − Y(0) | A = 1, phi]. The ATT is E[τ₁(phi) | A = 1]. Assume unconfoundedness given phi, E[Y(0) | A, phi] = g(phi) (*assumption*). Then

`β = E[Ã A τ₁(phi)] / E[Ã²] + E[Ã g(phi)] / E[Ã²]` (*closed form*).

The second term is a bias from the outcome model.

β is the ATT when all of these hold (*assumption*s):

1. Unconfoundedness given phi. This is the condition that the sensitivity analysis probes.
2. The effect on the treated does not vary with phi: τ₁(phi) is a constant τ. A constant effect is one case. The ATT is then τ, and the first term is τ.
3. The second term is 0. This happens in either of two cases. (a) E[Y(0) | phi] is linear in phi, so Ã is orthogonal to g(phi). (b) E[A | phi] is linear in phi, so E[Ã | phi] = 0.

A constant effect alone is not enough. If neither E[Y(0) | phi] nor E[A | phi] is linear in phi, the second term is not 0 even when the effect is constant, and β is τ plus that bias. If the effect varies with phi, the first term is a weighted sum of the effects τ₁(phi), with weights E[Ã A | phi] / E[Ã²]. These weights add to 1 and are not the weights of the ATT, so β is in general not the ATT. The numbers below describe β of this regression. They do not describe arm A2 or any other arm, and they do not show whether conditions 2 and 3 hold in these data.

## The regression (dollars of RE78)

1982 dollars. The coefficient and its standard error are in $1,000s inside the code and multiplied by 1,000 here. The t-statistic and the degrees of freedom have no unit.

| quantity | value | label |
|---|---|---|
| coefficient of A, dollars | 1113.69 | estimate |
| standard error, dollars | 593.264 | estimate |
| t-statistic of A | 1.87722 | estimate |
| residual degrees of freedom | 4117 | closed form |
| men in the regression | 4133 | closed form |

## Robustness of the coefficient

All three are unitless. RV (equation (18)) is the partial R², with both A and y, of a confounder that would bring the coefficient to zero: a confounder with both partial R² values below 0.02883 cannot do it. The α form (equations (19) and (20)) is the strength at which the 95% t-test, with the loss of one degree of freedom, no longer rejects a zero coefficient. It is 0. The two-sided critical value at that level, with 4,116 degrees of freedom, is 1.9605, and |t| of A is 1.8772. The t-statistic is below the critical value, so the coefficient is not significant before any confounder acts, and equation (19) gives 0.

| quantity | value | label |
|---|---|---|
| partial R² of A with y given phi, t² / (t² + dof) | 0.000855223 | estimate |
| RV, q = 1 | 0.0288319 | estimate |
| RV, q = 1, α = 0.05 | 0 | estimate |

## The 1x benchmark: re75, re75_2, u75

The adjusted coefficient is the coefficient after the largest bias that a confounder at most as strong as the benchmark can cause, in the direction of zero (equation (13)). The adjusted standard error is equation (12). The two bounds (0.01692 and 0.09023) are not both below RV at q = 1 (0.02883) and not both below RV at α = 0.05 (0). The adjusted coefficient does not keep the sign of the coefficient. For a group of covariates the paper derives the treatment bound (S(66) to S(69)) and gives the outcome bound for one covariate (S(73) to S(84)). The group's partial R² values stand in for the single covariate's in the outcome bound, as the paper's remark on extending to several covariates suggests. That step is an adaptation (*assumption*).

| quantity | value | label |
|---|---|---|
| benchmark partial R² with treatment: R²(A ~ group, given the other phi columns) | 0.0166377 | estimate |
| benchmark partial R² with outcome: R²(y ~ group, given A and the other phi columns) | 0.08023 | estimate |
| k_D, k_Y | 1, 1 | assumption |
| confounder partial R² with treatment, R²(D ~ Z, given X): k_D f², S(64) | 0.0169192 | estimate |
| upper bound on the confounder partial R² with outcome, R²(Y ~ Z, given D and X): eta² f², S(84) | 0.0902308 | estimate |
| adjusted coefficient, dollars | -386.378 | estimate |
| adjusted standard error, dollars | 570.784 | estimate |
| adjusted t-statistic | -0.676925 | estimate |
