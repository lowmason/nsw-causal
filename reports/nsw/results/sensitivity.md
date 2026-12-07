# Marginal sensitivity model for A2 on R (spec §8.3 step 4, §9)

Written by `notebooks/nsw_06_sensitivity.py` on 2026-12-07. The model and its derivation are in `reports/nsw/DESIGN_MEMO.md`, section "Sensitivity model for odds weights". The paper check (plan G6) is `reports/nsw/results/paper_check.md`: no point fails, and points 1 and 3 hold with stated adaptations. Λ bounds how far each comparison man's A2 odds weight can move, as a factor in [1/Λ, Λ]. Because A2 is a parametric model, Λ also absorbs any misspecification of the logistic model (paper check, point 3). The experimental controls are in the bootstrap draws but their outcomes were not loaded. This file holds no benchmark and no verdict.

- Command: `uv run python notebooks/nsw_06_sensitivity.py`, run from the head `3d9bbf3` (the notebook and these results are committed on top of it).
- Outcome load: `treated, cps`, purpose `G4 step 4 sensitivity`. It added one `granted` row to `reports/nsw/ACCESS_LOG.md`, which does not name the controls.
- Region: `region_cps.parquet`, SHA-256 `ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8` (freeze §5.4). Retained men: 154 treated, 204 control, 3,979 comparison (freeze §5.3).
- Primary arm: A2, odds weights from a logistic model of treated against comparison men on phi of `age, age2, educ, educ2, black, hisp, married, nodegree, re74, re75, re74_2, re75_2, u74, u75` and an intercept.
- Bootstrap: 2000 stratified replicates, seed 20261209, group keys `treated`, `control` and `comparison` (freeze §6.2), A2 refitted in each, with no failed refit. The same replicates serve every Λ, including the bisection points. Seed and count are *assumption*s.
- Replicate identity: the replicates are those of step 3. Largest absolute difference from `boot_r_cps_step3.parquet`: 0 for the treated mean (`ybar_t`) and 6.75e-14 for the Λ = 1 control mean (`cm_A2`), both in \$1,000s, against a limit of 1e-10. CI_1 equals the 95% percentile interval of A2 in `estimates.md`.
- Interval: CI_Λ is the 95% interval [Q_0.025(τ⁻_b), Q_0.975(τ⁺_b)] (memo; freeze §9 item 5), with NumPy's linear quantile rule, as the project's other percentile intervals.
- Λ\*: plan G7 rules: 1 if 0 is in CI_1; otherwise the upper bracket starts at 3 and doubles up to 96; bisection to 0.001, reporting the bracket end where 0 is in the interval. Run time 6 s.
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): `nswre74_treated.txt` `e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3`; `nswre74_control.txt` `a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5`; `cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`; `psid_controls.txt` `73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc`.
- Run time: 15 s for the 2,000 A2 refits.

Labels: the bounds, intervals, Λ\*, the calibration ratios and the counts are *estimate*s. The grid, the coverage level, the seed and the bisection rules are *assumption*s (spec §9, freeze §6.2 and §9, plan G7). The coverage of CI_Λ rests on the paper's theorem with the adaptations in the paper check (*assumption*).

## Bounds on the ATT and CI_Λ by Λ (dollars of RE78)

*estimate*, 1982 dollars. `nu_minus` and `nu_plus` are the point bounds on the A2 control mean over the full groups. `att_minus` = treated mean − `nu_plus` and `att_plus` = treated mean − `nu_minus`. `ci_lo` and `ci_hi` are CI_Λ at 95%. `zero_in_ci` says whether CI_Λ contains 0. Treated mean: 6908.95. At Λ = 1 the bounds collapse to the A2 estimate.

| lambda | nu_minus | nu_plus | att_minus | att_plus | ci_lo | ci_hi | zero_in_ci |
|---|---|---|---|---|---|---|---|
| 1 | 4983.53 | 4983.53 | 1925.43 | 1925.43 | 370.923 | 3552.7 | False |
| 1.25 | 3917.68 | 6161.29 | 747.665 | 2991.27 | -813.12 | 4591.19 | True |
| 1.5 | 3158.33 | 7179.82 | -270.873 | 3750.62 | -1873 | 5302.97 | True |
| 2 | 2161.29 | 8934.67 | -2025.72 | 4747.66 | -3647.49 | 6231.83 | True |
| 3 | 1178.36 | 11535 | -4626.05 | 5730.59 | -6208.87 | 7132.78 | True |

## Λ*

*estimate*. The smallest Λ at which CI_Λ contains 0, from the shared replicates. "> 96" would mean that CI_96 still excludes 0 (plan G7).

Λ\* = 1.0752

## Λ_b

Λ_b needs the experimental control mean on R, which stays locked until spec §8.3 step 6. It is not computed here.

Λ_b: after unblinding (Task 9)

## Calibration: quantiles of r_j

*estimate*. For each retained CPS man, r_j is his A2 odds on the full phi over his A2 odds on phi without `re75, re75_2, u75`, that is on `age, age2, educ, educ2, black, hisp, married, nodegree, re74, re74_2, u74` (memo line 531). If both models were right, r would be the Y(0)-free analogue of h for 1975 earnings, with mean 1 over comparison men. Mean of r: 1.187. The reading is informal (spec §9): an unmeasured factor need not relate to the other covariates as RE75 does (*assumption*).

| quantile | r |
|---|---|
| 0.05 | 0.146056 |
| 0.25 | 0.63914 |
| 0.5 | 0.980479 |
| 0.75 | 1.14369 |
| 0.95 | 2.59578 |

## Calibration: share of r_j in [1/Λ, Λ]

*estimate*. The share of the retained CPS men whose r_j lies in [1/Λ, Λ]. A small share at some Λ means that, for most men, dropping 1975 earnings moves the odds by more than that factor.

| lambda | share_in_box |
|---|---|
| 1 | 0 |
| 1.25 | 0.473486 |
| 1.5 | 0.608193 |
| 2 | 0.742649 |
| 3 | 0.85147 |

## Memo row 6 check (RE78 ceiling in R)

*estimate*. Memo threat row 6 (`DESIGN_MEMO.md:187`) asks for the count of capped CPS men in R and their weight share. A man is at the ceiling when his RE78 is within \$0.01 of the full-sample CPS maximum. That maximum rounds to the value `re78_audit.md` prints, and the full-sample count at it equals the audit's `n_at_max`; the notebook asserts both. The share is the sum of their A2 point weights, normalized to sum to 1 over the retained CPS men. The cap lowers these men's recorded RE78, so with positive weights it pulls the A2 control mean down by their weight times the earnings cut off (memo row 6, *closed form*).

| quantity | value |
|---|---|
| ceiling (CPS RE78 maximum, re78_audit.md), dollars | 25564.7 |
| CPS men at the ceiling, full sample | 4145 |
| retained CPS men in R | 3979 |
| retained CPS men in R at the ceiling | 291 |
| their share of the A2 point weights | 0.0101567 |

## Λ_b after unblinding (spec §8.3 step 6)

Appended by `notebooks/nsw_07_benchmark.py` on 2026-12-07, run from the head `fce01f9`. Command: `uv run python notebooks/nsw_07_benchmark.py`. The section "Λ_b" above was written before the unblinding and is left as it was.

### Λ_b

*estimate*. Λ_b is the smallest Λ at which the point bounds [nu_minus, nu_plus] on the A2 control mean contain the retained experimental control mean (`sensitivity.lambda_b`). It uses the full-group A2 odds on phi, as computed in `nsw_06_sensitivity.py`, and the rules of plan G7: 1 if the bounds at Λ = 1 already contain it, otherwise an upper bracket from 3 that doubles up to 96, then bisection to 0.001, reporting the bracket end where the bounds contain it. "> 96" would mean they still do not at Λ = 96. These are point bounds, with no sampling interval. The grid, cap and tolerance are *assumption*s.

| quantity | value |
|---|---|
| retained control mean ybar_c, dollars | 4871.65 |
| A2 point control mean (Λ = 1), dollars | 4983.53 |
| Λ_b | 1.0225 |
| nu_minus at Λ_b, dollars | 4871.64 |
| nu_plus at Λ_b, dollars | 5096.52 |
