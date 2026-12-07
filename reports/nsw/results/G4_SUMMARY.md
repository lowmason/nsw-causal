# G4 summary for Checkpoint L7: spec §8.3 steps 1 to 4 on CPS-SSA-1

Claude wrote this file on 2026-12-07 for Lowell. It copies the committed results of spec §8.3 steps 2, 3 and 4 into one place. Lowell reads it before he writes `reports/nsw/BLINDED_STATEMENT.md`. The file holds tables, sources and factual observations. It holds no verdict on the estimates and no advice on how far to rely on them. It holds no draft, outline or wording for the blinded statement (spec §4). The last section lists the open points that need Lowell's ruling.

Labels follow the project convention. An *estimate* is a number computed from the data. A *closed form* result is exact algebra or a fixed rule. An *assumption* is a choice or belief that these data do not test. Every dollar figure is in 1982 dollars. Every table below is copied from the named source file, with the same values and labels. The comparison sample is CPS-SSA-1. PSID-1 estimates are not in this packet. Section 2 holds PSID-1 zero and ceiling counts only.

Two regions appear. R is the retained region for the estimates and the sensitivity analysis. R_P is the retained region for the placebo and the pre-trend check. Both come from the design freeze (`reports/nsw/DESIGN_FREEZE.md` §5).

## Sources

| Section | Source file | Spec §8.3 step | Written by |
|---|---|---|---|
| 1. Placebo | `reports/nsw/results/placebo.md` | 2 | `notebooks/nsw_03_placebo.py` |
| 2. RE78 zeros and ceiling | `reports/nsw/results/re78_audit.md` | 3 | `notebooks/nsw_04_estimates.py` |
| 3. Estimates A0 to A4 and A6 | `reports/nsw/results/estimates.md` | 3 | `notebooks/nsw_04_estimates.py` |
| 4. A5 | `reports/nsw/results/a5.md` | 3 | `notebooks/nsw_05_a5.py` |
| 5. Pre-trend check for A6 | `reports/nsw/results/pretrend.md` | 3 | `notebooks/nsw_04_estimates.py` |
| 6. Sensitivity analysis | `reports/nsw/results/sensitivity.md`, `reports/nsw/results/paper_check.md` | 4 | `notebooks/nsw_06_sensitivity.py` |
| 7. Omitted-variable bias | `reports/nsw/results/ovb.md` | 4 (optional) | `notebooks/nsw_06_sensitivity.py` |
| 8. Cuts | the files of sections 1 to 7 | 2 to 4 | |
| 9. Deviations | `reports/nsw/DEVIATIONS.md` | all | |
| 10. Item-2 score | `reports/nsw/results/prediction_scores.md` | 2 | |
| 11. Spec §8.3 step 5 | `specs/nsw-benchmark-spec.md`, line 324 | 5 | |
| 12. Access log | `reports/nsw/ACCESS_LOG.md` | all | |

## 1. Placebo on R_P (spec §8.3 step 2)

Source: `reports/nsw/results/placebo.md`. The outcome is RE75, which is a covariate, so no outcome was loaded. The placebo is a pre-registered diagnostic, not a blinded test (spec §8.3 step 2). RE75 values were visible during design. The tolerance delta_P is \$1,000 (*assumption*, freeze §4). The bootstrap has 2000 stratified replicates and seed 20261209 (*assumption*s).

Retained men in R_P (*estimate*, freeze §5.3).

| group | n |
|---|---|
| treated | 154 |
| control | 207 |
| comparison | 6547 |

Placebo contrast and experimental contrast, in dollars of RE75 (*estimate*). The A2 placebo contrast is the treated mean of RE75 minus the A2-weighted comparison mean on R_P. The experimental contrast is the treated mean minus the experimental controls' mean. Interval columns are percentile bootstrap intervals.

| contrast | point | lo90 | hi90 | lo95 | hi95 | n_failed | boot_sd |
|---|---|---|---|---|---|---|---|
| A2 placebo contrast | -1379.04 | -2166.22 | -686.959 | -2334.3 | -562.661 | 0 | 452.209 |
| experimental contrast | 227.921 | -348.036 | 807.073 | -481.596 | 915.251 | 0 | 356.305 |

Placebo verdict by the freeze §4 rule, with delta_P = \$1,000 (*estimate* for the values, the rule is the freeze's).

| quantity | value |
|---|---|
| Delta_P point | -1379.04 |
| L_P (90%) | -2166.22 |
| U_P (90%) | -686.959 |
| -delta_P < L_P | False |
| U_P < delta_P | True |
| U_P < -delta_P | False |
| L_P > delta_P | False |
| verdict | inconclusive |
| point below zero | True |

RE75 means on R_P, in dollars (*estimate*, full groups).

| quantity | dollars |
|---|---|
| treated mean | 1774.1 |
| experimental controls mean | 1546.18 |
| comparison mean, unweighted (A0) | 7965.36 |
| comparison mean, A2-weighted | 3153.14 |

A2 weight diagnostics on R_P (*estimate*). Kish ESS is the effective sample size of the weights, (sum w)^2 / sum w^2. `max_weight_share` is the largest weight over the sum of the weights.

| arm | n_treated | n_comparison | kish_ess | max_weight_share |
|---|---|---|---|---|
| A2 | 154 | 6547 | 148.35 | 0.0304618 |

Failed replicates (*estimate*): A2 had 0 failed replicates of 2000. The limit is 20.

## 2. RE78 zeros and ceiling, full samples (spec §8.3 step 3)

Source: `reports/nsw/results/re78_audit.md`. This is the first G4 load of 1978 earnings. The G0 row of the access log (section 12) is an earlier load, for the check of published figures. This load covers the treated men, the CPS-SSA-1 men and the PSID-1 men, on the full samples and not on the regions. The experimental controls are not in it.

Zeros in RE78, by sample (*estimate*).

| sample | n | n_zero | share |
|---|---|---|---|
| treated | 185 | 45 | 0.243243 |
| cps | 15992 | 2172 | 0.135818 |
| psid | 2490 | 286 | 0.114859 |

Ceiling check on RE78, by sample, in dollars (*estimate*). `n_at_max` counts the men at the maximum. `n_within_1` counts the men within \$1 of it.

| sample | n | maximum | n_at_max | n_within_1 |
|---|---|---|---|---|
| treated | 185 | 60307.9 | 1 | 1 |
| cps | 15992 | 25564.7 | 4145 | 4145 |
| psid | 2490 | 121174 | 1 | 1 |

## 3. Estimates A0 to A4 and A6 on R (spec §8.3 step 3)

Source: `reports/nsw/results/estimates.md`. The outcome is RE78 for the treated men and the CPS-SSA-1 men in R. The file holds no verdict, no bias and no comparison with the experiment. The bootstrap has 2000 stratified replicates and seed 20261209 (*assumption*s). The region is fixed and every nuisance model is refitted in each replicate. Identification of each arm rests on its own *assumption*s (spec §7.4). These tables test none of them.

Retained men in R (*estimate*, freeze §5.3).

| group | n |
|---|---|
| treated | 154 |
| control | 204 |
| comparison | 3979 |

ATT estimates by arm, in dollars of RE78 (*estimate*). `point` is the statistic on the full groups. `lo90` and `hi90` are the 90% percentile interval. `lo95` and `hi95` are the 95% interval. `boot_sd` is the bootstrap SD. `n_failed` counts replicates with no value. The ATT of A0 to A4 is the treated mean of RE78 minus the arm's comparison mean. The ATT of A6 is the treated mean of RE78 - RE75 minus the A2-weighted comparison mean of RE78 - RE75.

| arm | what | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|---|
| A0 | unweighted comparison mean | -1978.44 | -3086.54 | -763.83 | -3279.45 | -543.575 | 706.89 | 0 |
| A1 | linear outcome model: least squares of y on phi, averaged over treated men | 1300.19 | 83.9467 | 2533.58 | -108.995 | 2806.56 | 750.651 | 0 |
| A2 | odds weights: logistic of treated against comparison on phi | 1925.43 | 654.978 | 3340.31 | 370.923 | 3552.7 | 818.714 | 0 |
| A3 | entropy-balancing calibration weights on phi | 1654.02 | 434.081 | 2947.02 | 173.126 | 3215.23 | 781.565 | 0 |
| A4 | augmented: A1 prediction plus the A2-weighted mean of the A1 residuals | 1665.18 | 400.49 | 3026.08 | 136.605 | 3231.21 | 807.243 | 0 |
| A6 | conditional DiD: A2 odds weights on phi_D, outcome RE78 - RE75 | 2230.17 | 983.976 | 3575.38 | 705.352 | 3823.81 | 795.522 | 0 |

Comparison means by arm, in dollars (*estimate*). The A6 row is the weighted comparison mean of the change RE78 - RE75, not a level of RE78. The source says not to compare the A6 row with the others.

| arm | what | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|---|
| A0 | unweighted comparison mean | 8887.39 | 8662.55 | 9109.23 | 8618.62 | 9153.17 | 135.221 | 0 |
| A1 | linear outcome model: least squares of y on phi, averaged over treated men | 5608.76 | 5059.48 | 6198.59 | 4928.86 | 6287.12 | 343.893 | 0 |
| A2 | odds weights: logistic of treated against comparison on phi | 4983.53 | 4212.29 | 5733.87 | 4097.37 | 5855.5 | 466.369 | 0 |
| A3 | entropy-balancing calibration weights on phi | 5254.93 | 4576.18 | 5929.61 | 4446.94 | 6067.32 | 413.316 | 0 |
| A4 | augmented: A1 prediction plus the A2-weighted mean of the A1 residuals | 5243.77 | 4484.53 | 6025.09 | 4329.84 | 6177.58 | 470.045 | 0 |
| A6 | conditional DiD: A2 odds weights on phi_D, outcome RE78 - RE75 | 2838.32 | 2242.43 | 3463.92 | 2162.18 | 3592.4 | 364.351 | 0 |

Treated means, in dollars (*estimate*).

| quantity | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|
| treated mean RE78 | 6908.95 | 5817.49 | 8074.8 | 5677.15 | 8325.4 | 693.977 | 0 |
| treated mean of RE78 - RE75 | 5068.5 | 3924.49 | 6308.25 | 3713.87 | 6570.39 | 735.301 | 0 |

Weight diagnostics on the full groups (*estimate*). `neg_share` and `neg_mass` apply to A1 only. They give the share of comparison men with a negative weight and the total absolute weight on them. A4 uses the A2 weights. A0 has equal weights.

| arm | n_treated | n_comparison | kish_ess | max_weight_share | neg_share | neg_mass |
|---|---|---|---|---|---|---|
| A1 | 154 | 3979 | 644.014 | 0.00270803 | 0.366926 | 0.416161 |
| A2 | 154 | 3979 | 156.176 | 0.0304329 |  |  |
| A3 | 154 | 3979 | 229.613 | 0.0217149 |  |  |
| A6 | 154 | 3979 | 166.228 | 0.0279487 |  |  |

Failed replicates and A3 drops (*estimate*, of 2000 replicates). No arm had a failed replicate. A3 dropped no term in the point fit and in none of the 2000 replicates (freeze §6.1 fallback).

| arm | n_boot | n_failed | limit |
|---|---|---|---|
| A0 | 2000 | 0 |  |
| A1 | 2000 | 0 |  |
| A2 | 2000 | 0 | 20 |
| A3 | 2000 | 0 |  |
| A4 | 2000 | 0 |  |
| A6 | 2000 | 0 | 20 |

## 4. Arm A5 on R (spec §8.3 step 3)

Source: `reports/nsw/results/a5.md`. A5 is posterior standardization in NumPyro (spec §7.4, freeze §3). The outcome is RE78 for the treated men and the CPS-SSA-1 men in R. A5 is never inside the stratified bootstrap (freeze §3.2). The source says its posterior interval is not on the same footing as the shared bootstrap, so A5 gets no verdict (spec §8.2). The sampler is NUTS with 1000 warmup and 1000 samples in each of 4 chains (*assumption*). The seeds and priors are *assumption*s.

ATT and control mean of the selected model, in dollars of RE78. The ATT and its intervals are *exploratory*, because they depend on the post-freeze change `a5_att` (Lowell, L7, 2026-12-07). The other rows are *estimate*s. The selected model is the two-part model, with 4,000 posterior draws. `mean` and `median` are the posterior mean and median. The posterior mean is the point estimate. `lo90`/`hi90` and `lo95`/`hi95` are central posterior intervals. Each draw carries its own Dirichlet(1, ..., 1) weights over the treated men.

| quantity | mean | median | sd | lo90 | hi90 | lo95 | hi95 |
|---|---|---|---|---|---|---|---|
| ATT | 560.337 | 528.206 | 776.967 | -649.396 | 1871.82 | -876.446 | 2130.83 |
| control mean, E[Y(0) given S = 1] | 6359.69 | 6344.65 | 439.704 | 5666.79 | 7105.03 | 5541.81 | 7272.71 |
| Dirichlet-weighted treated mean | 6920.03 | 6871.78 | 660.152 | 5924.03 | 8075.37 | 5726.69 | 8327.72 |

Sampler diagnostics (*estimate*). They check the computation. They are not evidence about identification (spec §4).

| model | seed | max_rhat | min_bulk_ess | n_divergences | selected |
|---|---|---|---|---|---|
| Normal baseline | 20261210 | 1.00202 | 2093.26 | 0 | False |
| two-part model | 20261213 | 1.00274 | 2700.61 | 0 | True |

Predictive check of the Normal baseline on N25 (*estimate*). N25 is the set of 142 near-treated CPS men (freeze §3.5).

| statistic | observed | predicted |
|---|---|---|
| share of zeros | 0.338028 | 0.2285 |
| 90th percentile (dollars) | 12688.8 | 13977.2 |
| 99th percentile (dollars) | 25385.3 | 20576.7 |

Switch rule from the Normal baseline to the two-part model (freeze §3.3). The shares and the interval are *estimate*s. The rule and its level are *assumption*s.

| item | value |
|---|---|
| statistic | share of zeros among near-treated comparison men |
| level | 0.9 |
| observed share of zeros | 0.338028 |
| interval low | 0.169014 |
| interval high | 0.288732 |
| predicted share (mean of draws) | 0.2285 |
| N25 men | 142 |
| posterior draws | 4000 |
| seed | 20261212 |
| switch fired | yes |
| selected model | two-part model |

What the A5 interval includes and leaves out, from `a5.md`:

- It includes the posterior uncertainty of the outcome model's parameters and the Bayesian bootstrap over the treated men (spec line 276, freeze §3.2).
- It leaves out the uncertainty of region R (the BART trimming is held fixed), the choice of N25, the switch decision, the choice of basis, and any failure of the causal assumptions.
- No prior sensitivity run was made. The source says that the likelihood is expected to dominate the coefficients, and labels that expectation *assumption*, not checked.

## 5. Pre-trend check for A6 on R_P (spec §8.3 step 3, §8.2)

Source: `reports/nsw/results/pretrend.md`. This is a diagnostic with no verdict (spec §8.2). The trimming of R_P used RE74, and there is one pre-period. RE74 and RE75 are covariates, so no outcome was loaded. The statistic is the treated mean of (RE75 - RE74) minus the A2-weighted comparison mean of (RE75 - RE74), on R_P. The weights use phi_D without the RE74 terms: `age, age2, educ, educ2, black, hisp, married, nodegree` and an intercept (freeze §4). Retained men: 154 treated, 207 control, 6,547 comparison.

Pre-trend contrast, in dollars of RE75 - RE74 (*estimate*).

| contrast | point | lo90 | hi90 | lo95 | hi95 | n_failed | boot_sd |
|---|---|---|---|---|---|---|---|
| A2-weighted contrast of RE75 - RE74 | -464.583 | -1074.17 | 159.327 | -1184.03 | 260.779 | 0 | 375.912 |

Means of RE75 - RE74 on R_P, in dollars (*estimate*, full groups).

| quantity | dollars |
|---|---|
| treated mean of RE75 - RE74 | -743.305 |
| comparison mean, unweighted | 359.501 |
| comparison mean, A2-weighted | -278.722 |

A2 weight diagnostics for the pre-trend check (*estimate*).

| arm | n_treated | n_comparison | kish_ess | max_weight_share |
|---|---|---|---|---|
| A2 on phi of the pre-trend terms | 154 | 6547 | 648.971 | 0.00496333 |

## 6. Sensitivity analysis for A2 on R (spec §8.3 step 4, §9)

Sources: `reports/nsw/results/sensitivity.md` and `reports/nsw/results/paper_check.md`. The model is the marginal sensitivity model for odds weights (`reports/nsw/DESIGN_MEMO.md`, section "Sensitivity model for odds weights"). Λ bounds how far each comparison man's A2 odds weight can move, as a factor in [1/Λ, Λ]. The bootstrap uses the same 2000 replicates as step 3. The bounds, intervals, Λ\*, calibration ratios and counts are *estimate*s. The grid, the coverage level, the seed and the bisection rules are *assumption*s (spec §9, freeze §6.2 and §9, plan G7). The coverage of CI_Λ rests on the paper's theorem with the adaptations in `paper_check.md` (*assumption*). The file holds no benchmark and no verdict.

Bounds on the ATT and CI_Λ by Λ, in dollars of RE78 (*estimate*). `nu_minus` and `nu_plus` are the point bounds on the A2 control mean over the full groups. `att_minus` is the treated mean minus `nu_plus`. `att_plus` is the treated mean minus `nu_minus`. `ci_lo` and `ci_hi` are CI_Λ at 95%. `zero_in_ci` says whether CI_Λ contains 0. The treated mean is 6908.95. At Λ = 1 the bounds collapse to the A2 estimate.

| lambda | nu_minus | nu_plus | att_minus | att_plus | ci_lo | ci_hi | zero_in_ci |
|---|---|---|---|---|---|---|---|
| 1 | 4983.53 | 4983.53 | 1925.43 | 1925.43 | 370.923 | 3552.7 | False |
| 1.25 | 3917.68 | 6161.29 | 747.665 | 2991.27 | -813.12 | 4591.19 | True |
| 1.5 | 3158.33 | 7179.82 | -270.873 | 3750.62 | -1873 | 5302.97 | True |
| 2 | 2161.29 | 8934.67 | -2025.72 | 4747.66 | -3647.49 | 6231.83 | True |
| 3 | 1178.36 | 11535 | -4626.05 | 5730.59 | -6208.87 | 7132.78 | True |

Λ\* (*estimate*) is the smallest Λ at which CI_Λ contains 0, from the shared replicates.

Λ\* = 1.0752

Λ_b needs the experimental control mean on R, which stays locked until spec §8.3 step 6. It is not computed (`sensitivity.md`: "Λ_b: after unblinding (Task 9)").

Calibration: quantiles of r_j (*estimate*). For each retained CPS man, r_j is his A2 odds on the full phi over his A2 odds on phi without `re75, re75_2, u75`. The mean of r is 1.187. The source calls the reading informal (spec §9) and says an unmeasured factor need not relate to the other covariates as RE75 does (*assumption*).

| quantile | r |
|---|---|
| 0.05 | 0.146056 |
| 0.25 | 0.63914 |
| 0.5 | 0.980479 |
| 0.75 | 1.14369 |
| 0.95 | 2.59578 |

Calibration: share of r_j in [1/Λ, Λ] (*estimate*). It is the share of the retained CPS men whose r_j lies in [1/Λ, Λ].

| lambda | share_in_box |
|---|---|
| 1 | 0 |
| 1.25 | 0.473486 |
| 1.5 | 0.608193 |
| 2 | 0.742649 |
| 3 | 0.85147 |

Memo row 6 check, RE78 ceiling in R (*estimate*). Memo threat row 6 (`DESIGN_MEMO.md`, line 187) asks for the count of capped CPS men in R and their weight share. A man is at the ceiling when his RE78 is within \$0.01 of the full-sample CPS maximum. The share is the sum of their A2 point weights, normalized to sum to 1 over the retained CPS men.

| quantity | value |
|---|---|
| ceiling (CPS RE78 maximum, re78_audit.md), dollars | 25564.7 |
| CPS men at the ceiling, full sample | 4145 |
| retained CPS men in R | 3979 |
| retained CPS men in R at the ceiling | 291 |
| their share of the A2 point weights | 0.0101567 |

Paper check of the sensitivity model (plan G6), verdict by point (`paper_check.md`). The paper is Zhao, Small and Bhattacharya, arXiv:1711.11286v2. The source states: no point fails.

| Point | Verdict |
|---|---|
| 1. The MSM carries over with Y(0) alone and the label "treated against comparison" | holds with a stated adaptation |
| 2. The multiplicative box `[ô_j/Λ, Λô_j]` for ATT odds weights | holds |
| 3. The percentile-bootstrap theorem's conditions, for A2 and for A3 | holds with stated adaptations for A2. A3 is outside the theorem as stated and is not relied on |
| 4. The threshold solution matches the paper's linear-fractional algorithm | holds |

The adaptations that `paper_check.md` states and labels:

- Point 1: the two-group design. The bounds are the same for one pooled sample or two separate samples (*closed form*).
- Point 3, adaptation 1: stratified resampling at fixed group sizes. The paper does not prove it (*assumption*).
- Point 3, adaptation 2: R is held fixed in the bootstrap. The inference is conditional on R (*assumption*).
- Point 3, adaptation 3: A2 is a logistic model, so Λ bounds h against the best logistic fit and not against the true propensity. Λ then covers the logistic model's misspecification and the unmeasured confounding together (Remark 4.2, *closed form* reading).
- Point 3, adaptation 4: the paper's regularity conditions (Assumption C.1) are checked item by item. Item 1 is *estimate* for the sample and *assumption* for the population. Item 2 is *estimate*. Item 3 follows from bounded X. Compactness of the parameter space is the paper's own technical *assumption*.

## 7. Omitted-variable bias for the coefficient of A (spec §9, optional)

Source: `reports/nsw/results/ovb.md`. This is the analysis of Cinelli and Hazlett (2020) with the 1975-earnings terms as the benchmark covariates. Its target is a regression coefficient, not an arm. The regression has 4,133 men: 154 retained treated men and 3,979 retained CPS-SSA-1 men. It is least squares of RE78 on A and phi, with 16 columns. The standard error is the classical least-squares one (*assumption*). The source gives no verdict.

Conditions under which the coefficient is the ATT (`ovb.md`, derived in the file, *closed form* algebra with *assumption*s). The coefficient β is the ATT when all three hold: (1) unconfoundedness given phi, (2) the effect on the treated does not vary with phi, and (3) the second term of the decomposition is 0, which happens if E[Y(0) | phi] is linear in phi or E[A | phi] is linear in phi. The source states that the numbers below describe β of this regression. They do not describe arm A2 or any other arm. They do not show whether conditions 2 and 3 hold in these data.

The regression, in dollars of RE78 (1982 dollars).

| quantity | value | label |
|---|---|---|
| coefficient of A, dollars | 1113.69 | estimate |
| standard error, dollars | 593.264 | estimate |
| t-statistic of A | 1.87722 | estimate |
| residual degrees of freedom | 4117 | closed form |
| men in the regression | 4133 | closed form |

Robustness of the coefficient. All three values are unitless. RV (equation (18) of the paper) is the partial R² with both A and y of a confounder that would bring the coefficient to zero. The α form (equations (19) and (20)) is the strength at which the 95% t-test no longer rejects a zero coefficient.

| quantity | value | label |
|---|---|---|
| partial R² of A with y given phi, t² / (t² + dof) | 0.000855223 | estimate |
| RV, q = 1 | 0.0288319 | estimate |
| RV, q = 1, α = 0.05 | 0 | estimate |

The 1x benchmark with `re75, re75_2, u75`. The benchmark strength k_D = k_Y = 1 is an *assumption*. The confounder is taken as orthogonal to the covariates, as in the paper (*assumption*). The outcome-side bound for a group of covariates is an adaptation of the paper's single-covariate bound (*assumption*).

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

## 8. Cuts (plan decision D5)

No cut was made. Lowell ruled at L7 (2026-12-07): no cut now, and the PSID-1 cut (Task 11) is decided after Task 10.

- A6 ran and is in section 3 (`estimates.md`: "A6: run (not cut)").
- A5 ran and is in section 4 (`a5.md`).
- The optional omitted-variable-bias analysis (Task 7) ran and is in section 7 (`ovb.md`).
- The sensitivity analysis ran for A2 and is in section 6 (`sensitivity.md`). Λ_b waits for step 6.
- PSID-1 estimates (Task 11) belong to G5 and have not run. PSID-1 RE78 was loaded once, for the zero and ceiling counts in section 2 (`re78_audit.md`).

## 9. Deviations to date

Source: `reports/nsw/DEVIATIONS.md`, rows copied. The file's rule: results that depend on a change carry the label *exploratory*.

| Date | Change | Files | Timing (spec §8.3 step) | Reason | Label |
|---|---|---|---|---|---|
| 2026-12-06 | `a5.predictive_check` takes `seed` as a keyword-only argument with no default. Before, the signature was `seed: int = 0`, so a call that left out the seed ran with seed 0. Now that call raises `TypeError`. | `src/nsw_causal/a5.py`, `tests/test_a5.py`, `tests/test_freeze_pins.py` | After step 1 (design frozen), before step 2 (placebo). No outcome was loaded. | D4. Freeze §6.2 pins `predictive_check(..., seed=20261212)`, but the code default was 0. Every G4 call passes 20261212 explicitly, so no result depends on the change. | *exploratory* |
| 2026-12-07 | added `a5_att` to apply freeze §3.2's interval to the ATT; no frozen value changed; during step 3. `a5_att(fit, y_t, seed)` returns the ATT draws $\sum_i w_{di}(y_i - \mu_{t,di})$, with the Dirichlet weights that `a5_control_mean` draws for the same seed. `a5_control_mean` is unchanged. | `src/nsw_causal/a5.py`, `tests/test_a5.py` | During step 3 (non-experimental estimates), before the A5 fit on real outcomes. | Freeze §3.2 gives the A5 interval for the control mean only. The ATT needs the same weights applied to the treated men's outcomes too. No seed, prior or sampler setting changed. | *exploratory* |

## 10. Proposed score of real-data item 2 (Claude's proposal; Lowell rules at L7)

Source: `reports/nsw/results/prediction_scores.md`. Every score in that file is a proposal. Lowell rules on each one.

Lowell's item 2 (memo §5, "Real data") predicts a negative A2 placebo contrast on R_P. Lowell ruled on 2026-12-06 that the sign is scored at G4, when the placebo runs.

The reading is the plan's default G11 (`specs/plans/2-nsw-benchmark-spec.md`), and it is Claude's proposal too. Item 2 is a hit when the A2 placebo point estimate is below zero. The verdict under freeze §4 is an observation and does not change the score.

| quantity | value |
|---|---|
| A2 placebo contrast, point (*estimate*) | -\$1,379 |
| proposed score | hit |

The proposed score is Claude's proposal. Lowell rules at L7.

## 11. Spec §8.3 step 5, quoted

Source: `specs/nsw-benchmark-spec.md`, line 324.

> 5. **Blinded statement**, `reports/nsw/BLINDED_STATEMENT.md`, 300 words at most, committed before step 6. It says what you would tell a decision-maker about the effect, and how far you would trust it, from steps 1 to 4 alone.

## 12. Access log to date

Source: `reports/nsw/ACCESS_LOG.md`, rows copied.

| time | samples | purpose | status | head |
|---|---|---|---|---|
| 2026-12-06T04:35:41+00:00 | treated, control, cps, psid | G0 reproduce | granted | f265f0d |
| 2026-12-07T05:12:11+00:00 | treated, cps, psid | G4 step 3 RE78 audit | granted | 2615169 |
| 2026-12-07T05:12:11+00:00 | treated, cps | G4 step 3 estimates | granted | 2615169 |
| 2026-12-07T05:35:21+00:00 | treated, cps | G4 step 3 A5 | granted | 94f4754 |
| 2026-12-07T05:52:04+00:00 | treated, cps | G4 step 4 sensitivity | granted | 6ce6d8d |
| 2026-12-07T06:16:48+00:00 | treated, cps | G4 step 4 sensitivity | granted | 65b8d39 |
| 2026-12-07T06:18:27+00:00 | treated, cps | G4 step 4 sensitivity | granted | 8f9a754 |
| 2026-12-07T06:33:05+00:00 | treated, cps | G4 step 4 sensitivity | granted | 3d9bbf3 |

## Open points for Lowell at L7

Each item is a fact with its source. Lowell rules on each one.

1. **Item-2 score and cuts.** The proposed score of item 2 is "hit" (section 10, `prediction_scores.md`). No cut was made (section 8). Ruling (Lowell, L7, 2026-12-07): item 2 is a hit. No cut now. The PSID-1 cut is decided after Task 10.
2. **The CPS RE78 ceiling** (`re78_audit.md`, `sensitivity.md` "Memo row 6 check", `DESIGN_MEMO.md`).
   - In the CPS-SSA-1 file, 4,145 of 15,992 men sit at the maximum RE78 of \$25,564.7. That is 25.9% (4,145 / 15,992 = 0.2592, arithmetic on the audit counts). The treated sample and the PSID-1 sample have one man each at their maximum (`re78_audit.md`).
   - The memo's scenario (f) assumes a ceiling c_78 = 26.2 in \$1,000s, which is \$26,200 (`DESIGN_MEMO.md`, line 674). It is the 1978 Social Security taxable maximum of \$17,700 in 1982 dollars, 17.7 x 96.5 / 65.2 = 26.1970859, rounded (*closed form*). The two ceilings differ by \$635.3 (26,200 - 25,564.7, arithmetic).
   - In R, 291 of the 3,979 retained CPS men sit at the cap. Their share of the A2 point weights is 0.0101567 (`sensitivity.md`).
   - The source states the mechanism of memo row 6: the cap lowers these men's recorded RE78, so with positive weights it pulls the A2 control mean down by their weight times the earnings cut off (*closed form*).
   - Ruling (Lowell, L7, 2026-12-07): accepted as recorded.
3. **The label of the A5 ATT.** `a5.md` labels the A5 ATT *estimate*. The ATT uses `a5_att`, which was added after the freeze during step 3. The `DEVIATIONS.md` row of 2026-12-07 labels that change *exploratory*, and the file's rule is that results that depend on a change carry the label *exploratory*. No prior sensitivity run was made for A5 (`a5.md`). Ruling (Lowell, L7, 2026-12-07): the ATT and its intervals carry *exploratory*. `a5.md`, `nsw_05_a5.py` and section 4 now say so. The control mean stays *estimate*.
4. **The sensitivity analysis** (`sensitivity.md`, `paper_check.md`).
   - The coverage of CI_Λ rests on the paper's theorem with adaptations (*assumption*, `sensitivity.md`). The adaptations that `paper_check.md` labels *assumption* are the stratified resampling and the fixed R (point 3, adaptations 1 and 2). The paper proves neither. It labels the two-group mapping of the bounds *closed form* (point 1).
   - Λ is relative to the best logistic fit, not to the true propensity. It absorbs the logistic model's misspecification together with unmeasured confounding (`paper_check.md`, point 3, adaptation 3).
   - The mean of r_j is 1.187 (`sensitivity.md`). The source says that if both models were right, r would have mean 1 over comparison men.
   - A3 is outside the paper's theorem as stated. No A3 bounds were computed (`paper_check.md`, point 3).
   - Ruling (Lowell, L7, 2026-12-07): accepted as recorded. Its caveats go into `REPORT.md` (Task 10).
5. **The omitted-variable-bias analysis** (`ovb.md`).
   - The outcome-side bound for the group `re75, re75_2, u75` is an adaptation of the paper's single-covariate bound. The source labels it *assumption*.
   - Minor wording point. In its section "When the coefficient is the ATT", `ovb.md` says the second term "is not 0" when neither E[Y(0) | phi] nor E[A | phi] is linear in phi. The exact statement is "need not be 0".
   - Ruling (Lowell, L7, 2026-12-07): accepted as recorded. Its caveats go into `REPORT.md` (Task 10).
6. **The access log** (`ACCESS_LOG.md`, section 12). It has 8 rows, all `granted`. Row 1 is the G0 row and is the only row that names `control`. The other 7 rows are the G4 loads: 3 in step 3 and 4 in step 4. Six of the 7 list `treated, cps`. The seventh, the step 3 audit row, lists `treated, cps, psid`. The purpose `G4 step 4 sensitivity` appears 4 times, at heads `6ce6d8d`, `65b8d39`, `8f9a754` and `3d9bbf3`. `sensitivity.md` says its own run added one row.
   - Ruling (Lowell, L7, 2026-12-07): accepted as recorded.

G4 signed off (Lowell, 2026-12-7)
