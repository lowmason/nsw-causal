# PSID-1 through the frozen pipeline (spec §8.4)

Written by `notebooks/nsw_08_psid.py` on 2026-12-07.

**Not blinded.** This run came after the CPS-SSA-1 benchmark was opened (spec §8.3 step 6). The experimental control outcomes were already read for CPS-SSA-1, so nothing here is a blinded result.

**Only c changed** (spec §8.4, freeze §1 and §9 item 3): c = 0.8 for PSID-1, against 0.9 for CPS-SSA-1. Every other setting is the frozen one: BART seeds, sampler settings, q, the stability rule, phi, phi_D, the arms, the bootstrap seed and group keys, the A5 priors and seeds, the sensitivity grid and the verdict rules.

**Regions.** R_psid and R_P,psid are PSID-1's own regions, built from the 445 NSW men and the 2,490 PSID-1 men. They are not the CPS-SSA-1 regions R and R_P. Every contrast below names its region. Within a contrast the estimate, the benchmark and the bias use the same region (same-population rule). No number here is compared with a CPS-SSA-1 number as if they shared a population.

- Command: `uv run python notebooks/nsw_08_psid.py`, run from the head `ed7f800` (the notebook and these results are committed on top of it).
- Outcome load: `treated, control, psid`, purpose `G5 PSID-1 run`, with `allow_control=True`, after `BLINDED_STATEMENT.md` was on `refs/heads/main`. It added one `granted` row to `reports/nsw/ACCESS_LOG.md`. The placebo and the pre-trend check load no outcome.
- Retained men: R_psid 64 treated, 69 control, 857 comparison; R_P,psid 71 treated, 79 control, 1,051 comparison.
- Region files (SHA-256, *closed form*): `data/processed/nsw/region_psid.parquet` `cfb70c1b6f93af014ce5698d50413c26ffc8c69beda360761eeef00f58f086be`; `data/processed/nsw/region_placebo_psid.parquet` `dc2b6cc92aa8f7991317b02c4d8f9ca53ae33bfe60449d8a2fe1802de80270d2`; `data/processed/nsw/near_treated_psid.parquet` `9f6b685702b45204a6cde75b09262d22d1ed3dfc15f5a12f5faf5a588b73b42b`.
- Stability rule (freeze §5.5): no region flagged.
- Bootstrap: 2000 stratified replicates, seed 20261209, group keys `treated`, `control` and `comparison` (freeze §6.2), every nuisance model refitted in each replicate.
- δ = \$3,400 and δ_P = \$1,000 (freeze §2, §4).
- Packages: bartz 0.15.0, numpyro 0.22.0, jax 0.12.1, arviz 1.3.0, numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): `nswre74_treated.txt` `e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3`; `nswre74_control.txt` `a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5`; `cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`; `psid_controls.txt` `73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc`.
- Run time: 12 s for the placebo and pre-trend bootstraps, 26 s for the step-3 bootstrap, 7 s for the A5 Normal baseline, 7 s for the sensitivity refits and Λ\*.
- Replicates: `reports/nsw/results/boot_r_psid.parquet` holds one row per replicate of step 3, as `stratified_bootstrap` returned it, in \$1,000s.

Labels: counts, scores, weights, contrasts, intervals, bias values, A5 control means, sensitivity values and diagnostics are *estimate*s. The A5 ATT is *exploratory* (L7). Digests are *closed form*. c, q, seeds, replicate counts, δ, δ_P, priors and verdict rules are *assumption*s. All dollars are 1982 dollars.

## Region stability between the two BART seeds (freeze §5.5)

*estimate*. `changed_nsw`: NSW men whose retained status differs between seeds 20261207 and 20261208. More than 5 doubles ndpost and nskip once. `flagged`: still more than the limit after doubling; the run continues on the doubled fit (G13). `changed_psid_info`: PSID men whose status differs, information only. `floor_seed1` and `floor_seed2`: the lowest posterior-mean score among retained NSW men.

| region | ndpost | nskip | changed_nsw | changed_treated | changed_control | changed_psid_info | floor_seed1 | floor_seed2 | doubled | flagged |
|---|---|---|---|---|---|---|---|---|---|---|
| R_psid | 2000 | 2000 | 1 | 0 | 1 | 18 | 0.00543373 | 0.00520787 | False | False |
| R_P,psid | 2000 | 2000 | 0 | 0 | 0 | 8 | 0.00249323 | 0.00257995 | False | False |

## BART settings and seeds

*assumption* (chosen settings); `seconds` is the wall time of each fit (*estimate*).

| region | library | type | covariates | seed | ndpost | nskip | chains | ntree | keepevery | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| R_psid | bartz 0.15.0 | pbart | age, educ, black, hisp, married, nodegree, re74, re75, u74, u75 | 20261207 | 2000 | 2000 | 4 | 50 | 10 | 26.6 |
| R_psid | bartz 0.15.0 | pbart | age, educ, black, hisp, married, nodegree, re74, re75, u74, u75 | 20261208 | 2000 | 2000 | 4 | 50 | 10 | 23.8 |
| R_P,psid | bartz 0.15.0 | pbart | age, educ, black, hisp, married, nodegree, re74, u74 | 20261207 | 2000 | 2000 | 4 | 50 | 10 | 25.7 |
| R_P,psid | bartz 0.15.0 | pbart | age, educ, black, hisp, married, nodegree, re74, u74 | 20261208 | 2000 | 2000 | 4 | 50 | 10 | 24.3 |

## R_psid: counts by sample and reason

*estimate*. c = 0.8, q = 0.5.

| sample | kept | reason | n |
|---|---|---|---|
| treated | False | nsw: membership share at or above c reaches q | 121 |
| treated | True | retained | 64 |
| control | False | nsw: membership share at or above c reaches q | 191 |
| control | True | retained | 69 |
| psid | False | comparison: mean membership below the lowest retained NSW man | 1633 |
| psid | True | retained | 857 |

## R_P,psid: counts by sample and reason

*estimate*. c = 0.8, q = 0.5.

| sample | kept | reason | n |
|---|---|---|---|
| treated | False | nsw: membership share at or above c reaches q | 114 |
| treated | True | retained | 71 |
| control | False | nsw: membership share at or above c reaches q | 181 |
| control | True | retained | 79 |
| psid | False | comparison: mean membership below the lowest retained NSW man | 1439 |
| psid | True | retained | 1051 |

## Borderline NSW men

*estimate*. NSW men whose share of BART draws at or above c lies in [0.3, 0.7].

| region | n_borderline_nsw |
|---|---|
| R_psid | 34 |
| R_P,psid | 27 |

## R_psid: profile of retained and dropped men (means; earnings in $1,000s)

*estimate*.

| sample | kept | n | mean_score | age | educ | black | hisp | married | nodegree | re74 | re75 | u74 | u75 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| treated | False | 121 | 0.937391 | 24.5702 | 10.2231 | 0.917355 | 0.0495868 | 0.0909091 | 0.809917 | 0.418832 | 0.544697 | 0.900826 | 0.752066 |
| treated | True | 64 | 0.453196 | 28.1719 | 10.5781 | 0.703125 | 0.078125 | 0.375 | 0.515625 | 5.26566 | 3.39878 | 0.34375 | 0.3125 |
| control | False | 191 | 0.945113 | 24.1675 | 9.90052 | 0.863874 | 0.0994764 | 0.078534 | 0.890052 | 0.362561 | 0.231375 | 0.910995 | 0.811518 |
| control | True | 69 | 0.497038 | 27.5072 | 10.6087 | 0.724638 | 0.130435 | 0.362319 | 0.681159 | 6.93591 | 4.13339 | 0.304348 | 0.333333 |
| psid | False | 1633 | 0.000706609 | 36.8953 | 12.6969 | 0.0716473 | 0.0153092 | 0.95346 | 0.225352 | 23.655 | 23.6085 | 0.0306185 | 0.039804 |
| psid | True | 857 | 0.0992898 | 30.9545 | 11.0117 | 0.591599 | 0.0653442 | 0.700117 | 0.45741 | 11.3757 | 10.4025 | 0.192532 | 0.214702 |

## R_P,psid: profile of retained and dropped men (means; earnings in $1,000s)

*estimate*. RE75 and u75 are left out, as in `nsw_02_design.py`.

| sample | kept | n | mean_score | age | educ | black | hisp | married | nodegree | re74 | u74 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| treated | False | 114 | 0.941445 | 24.7281 | 10.2193 | 0.894737 | 0.0614035 | 0.105263 | 0.798246 | 0.0227622 | 0.973684 |
| treated | True | 71 | 0.409091 | 27.5634 | 10.5493 | 0.760563 | 0.056338 | 0.323944 | 0.56338 | 5.42375 | 0.28169 |
| control | False | 181 | 0.948691 | 24.2099 | 9.8674 | 0.856354 | 0.104972 | 0.0883978 | 0.889503 | 0.0583746 | 0.966851 |
| control | True | 79 | 0.486802 | 26.9873 | 10.5949 | 0.759494 | 0.113924 | 0.303797 | 0.708861 | 6.80077 | 0.253165 |
| psid | False | 1439 | 0.000409245 | 37.2912 | 12.8631 | 0.0465601 | 0.00972898 | 0.984017 | 0.18624 | 24.3765 | 0.0201529 |
| psid | True | 1051 | 0.0917184 | 31.509 | 11.0951 | 0.529971 | 0.0637488 | 0.705043 | 0.468126 | 12.6544 | 0.176974 |

## N25: the near-treated PSID men (freeze §3.5)

*estimate* for the count and the cut; *closed form* for the digest. N25 is the retained PSID men in R_psid whose posterior-mean score is at least the cut. No count is pinned for PSID-1 (G13).

| item | value |
|---|---|
| N25 men | 72 |
| cut (25th percentile of retained NSW scores, linear) | 0.2976 |
| SHA-256 | 9f6b685702b45204a6cde75b09262d22d1ed3dfc15f5a12f5faf5a588b73b42b |
| BART | seed 20261207, the fit that defines R_psid (ndpost 2000, nskip 2000) |

## R_psid: weights of A1, A2, A3 and A6 on the full groups

*estimate*. Kish ESS = (sum w)^2 / sum w^2. `max_weight_share`: largest |w| over sum w. `neg_share` and `neg_mass`: A1 only. `a3_dropped`: A3 fallback drops, in order (`re75_2, re74_2, educ2, age2`). `error`: the failure, if the arm has no weights. The weights do not depend on the outcome.

| arm | n_treated | n_comparison | kish_ess | max_weight_share | neg_share | neg_mass | a3_dropped | error |
|---|---|---|---|---|---|---|---|---|
| A1 | 64 | 857 | 221.672 | 0.0103825 | 0.331389 | 0.202401 |  |  |
| A2 | 64 | 857 | 51.303 | 0.0967297 |  |  |  |  |
| A3 | 64 | 857 | 127.935 | 0.0411385 |  |  | none |  |
| A6 | 64 | 857 | 122.942 | 0.0313151 |  |  |  |  |

## R_psid: standardized differences on phi, treated against weighted PSID men

*estimate*. (treated mean - weighted comparison mean) / sqrt((var_t + var_c) / 2), with unweighted variances in R_psid. A0 is the unweighted PSID mean. A1 and A3 balance phi by construction (A3 except dropped terms). A6 weights are A2 weights on phi_D. Earnings in $1,000s. nan marks a term with no variance.

| term | treated_mean | A0 | A1 | A2 | A3 | A6 |
|---|---|---|---|---|---|---|
| age | 28.1719 | -0.315259 | 1.16727e-14 | 0.138337 | 1.61945e-10 | 0.0841853 |
| age2 | 864.516 | -0.298664 | -5.74218e-16 | 0.131358 | 1.65227e-10 | 0.0835393 |
| educ | 10.5781 | -0.169347 | -1.38773e-14 | 0.0604118 | -7.71313e-11 | -0.0072962 |
| educ2 | 117.797 | -0.203422 | 6.83987e-15 | 0.0619512 | -7.06238e-11 | 0.00252678 |
| black | 0.703125 | 0.234094 | 2.79643e-15 | -0.0727073 | -5.4028e-11 | -0.103911 |
| hisp | 0.078125 | 0.0493194 | -2.24921e-15 | -0.0846371 | 2.07968e-11 | 0.0155325 |
| married | 0.375 | -0.686709 | 8.67652e-15 | 0.171732 | 8.19298e-11 | 0.106158 |
| nodegree | 0.515625 | 0.116176 | -1.32935e-15 | -0.115014 | 6.75235e-11 | -0.0418179 |
| re74 | 5.26566 | -0.743385 | -8.86098e-15 | 0.135645 | -1.02331e-10 | 0.0711359 |
| re75 | 3.39878 | -0.963558 | 4.58224e-15 | 0.0776559 | -7.73965e-11 | -0.346098 |
| re74_2 | 74.5952 | -0.567713 | 1.12327e-14 | 0.059577 | -5.63669e-11 | 0.0335765 |
| re75_2 | 32.545 | -0.732846 | -1.23415e-14 | 0.0257066 | -3.21086e-11 | -0.253587 |
| u74 | 0.34375 | 0.344742 | 8.85868e-16 | -0.266554 | 1.9246e-10 | -0.129849 |
| u75 | 0.3125 | 0.222308 | -5.04741e-16 | 0.00241673 | 1.90294e-10 | -0.0434138 |

## Placebo on R_P,psid (dollars of RE75)

*estimate*. `A2 placebo contrast`: treated mean of RE75 minus the A2-weighted PSID mean, A2 on phi_D. `experimental contrast`: treated mean minus control mean. Percentile intervals over the replicates; `n_failed` counts replicates with no value. RE75 is a covariate, so no outcome was loaded for this check.

| contrast | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|
| A2 placebo contrast | -2761.59 | -3917.6 | -1585.22 | -4216.35 | -1431.2 | 695.74 | 44 |
| experimental contrast | -388.045 | -1522.15 | 832.595 | -1773.31 | 1139.6 | 724.184 | 0 |

## Placebo verdict (freeze §4)

Rule (freeze §4), δ_P = \$1,000: "pass" when -δ_P < L_P and U_P < δ_P; "material discrepancy" when U_P < -δ_P or L_P > δ_P; else "inconclusive". The verdict is withheld if A2 failed in more than 20 replicates (G10). A diagnostic, not a blinded test.

| quantity | value |
|---|---|
| Delta_P point | -2,762 |
| L_P (90%) | -3,918 |
| U_P (90%) | -1,585 |
| A2 failed replicates | 44 of 2000 |
| verdict | withheld (G10) |

## Pre-trend check on R_P,psid (dollars of RE75 - RE74), no verdict

*estimate*. Treated mean of RE75 - RE74 minus the A2-weighted PSID mean, A2 on phi of `age, age2, educ, educ2, black, hisp, married, nodegree`. No verdict (spec §8.2).

| point | lo90 | hi90 | lo95 | hi95 | n_failed | boot_sd |
|---|---|---|---|---|---|---|
| -2008.14 | -3227.95 | -818.625 | -3458.38 | -604.298 | 44 | 723.05 |

## R_psid: benchmark (dollars of RE78)

*estimate*. The retained treated and control men of R_psid. `point`: the statistic on the full groups. `lo90`/`hi90`, `lo95`/`hi95`: percentile intervals. Verdicts use the unadjusted benchmark. Plan G9 check: |adjusted - unadjusted| = \$116, bootstrap SD of the benchmark \$1,095: the flag is off.

| quantity | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|
| retained treated mean | 5994.58 | 4685.13 | 7387.7 | 4473.54 | 7707.94 | 829.459 | 0 |
| retained control mean | 5866.21 | 4728.09 | 6988.21 | 4550.18 | 7319.97 | 708.911 | 0 |
| benchmark, treated mean minus control mean | 128.368 | -1616.25 | 2010.52 | -2014.28 | 2352.77 | 1094.77 | 0 |
| regression-adjusted benchmark (check only) | 11.9254 | -1989.09 | 1753.25 | -2383.1 | 2233.58 | 1154.11 | 0 |

## R_psid: ATT by arm (dollars of RE78)

*estimate*. ATT of A0 to A4: treated mean of RE78 minus the arm's PSID mean. ATT of A6: treated mean of RE78 - RE75 minus the A2-weighted PSID mean of RE78 - RE75 on phi_D. `n_failed`: replicates where the arm raised one of `simrun.ARM_FAILURES` (NaN there).

| quantity | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|
| A0: unweighted comparison mean | -7849.23 | -9352.61 | -6274.37 | -9672.35 | -5942.9 | 936.332 | 0 |
| A1: linear outcome model on phi | -1723.6 | -3489.13 | 272.811 | -3825.39 | 611.39 | 1126.4 | 0 |
| A2: odds weights on phi (primary arm) | -847.711 | -2868.32 | 1013.9 | -3248.31 | 1390.55 | 1198.61 | 3 |
| A3: entropy-balancing calibration weights on phi | -1739.68 | -3513.37 | 119.594 | -3944.74 | 411.015 | 1124.03 | 0 |
| A4: augmented: A1 plus A2-weighted A1 residuals | -1368.62 | -3413.96 | 501.854 | -3789.44 | 859.781 | 1196.76 | 3 |
| A6: conditional DiD: A2 odds weights on phi_D, outcome RE78 - RE75 | 394.861 | -1261.75 | 2127.14 | -1491.77 | 2387.75 | 1013.97 | 3 |

## R_psid: bias b̂ by arm (dollars of RE78)

*estimate*. b̂ = the arm's ATT minus the benchmark, in the same replicate, on R_psid. Positive b̂: the arm overstates the effect. A0, A1, A3 and A4 get no verdict (spec §8.2).

| quantity | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|
| A0: unweighted comparison mean | -7977.6 | -9296.48 | -6656.77 | -9577.46 | -6324.1 | 828.572 | 0 |
| A1: linear outcome model on phi | -1851.96 | -3523.92 | 53.7848 | -3922.55 | 424.613 | 1109.4 | 0 |
| A2: odds weights on phi (primary arm) | -976.08 | -3136.72 | 1033.64 | -3560.29 | 1381.84 | 1268.57 | 3 |
| A3: entropy-balancing calibration weights on phi | -1868.05 | -3761.11 | 75.1091 | -4197.28 | 445.164 | 1159.41 | 0 |
| A4: augmented: A1 plus A2-weighted A1 residuals | -1496.98 | -3636.75 | 405.48 | -4055.8 | 775.628 | 1233.21 | 3 |
| A6: conditional DiD: A2 odds weights on phi_D, outcome RE78 - RE75 | 266.493 | -1467.9 | 1990.03 | -1793.76 | 2324.49 | 1049.44 | 3 |

## R_psid: verdicts, A2 and A6 only (spec §8.2; freeze §2)

Spec §8.2 with δ = \$3,400: "inconsistent" when the 95% interval excludes zero; "agrees within δ" when the 90% interval lies inside [-δ, δ] (endpoints included); else "inconclusive". The verdicts use unrounded values. **No multiplicity correction is applied** (spec §8.2). The run is not blinded.

| arm | b_hat | 95% interval | 90% interval | n_failed | 95% excludes 0 | 90% inside [-δ, δ] | verdict |
|---|---|---|---|---|---|---|---|
| A2 | -976 | [-3,560, 1,382] | [-3,137, 1,034] | 3 of 2000 | no | yes | agrees within delta |
| A6 | 266 | [-1,794, 2,324] | [-1,468, 1,990] | 3 of 2000 | no | yes | agrees within delta |

## R_psid: failed replicates (plan G10)

*estimate*. Only A2 and A6 carry the limit. A failure depends on the covariates of the drawn men only, not on the outcome. A3 fails when no calibration weights exist after all fallback drops.

| arm | n_boot | n_failed | limit |
|---|---|---|---|
| A0 | 2000 | 0 |  |
| A1 | 2000 | 0 |  |
| A2 | 2000 | 3 | 20 |
| A3 | 2000 | 0 |  |
| A4 | 2000 | 3 |  |
| A6 | 2000 | 3 | 20 |

## R_psid: A3 fallback drops (freeze §6.1)

*estimate*. Replicates by the number of A3 terms dropped. A null `terms_dropped` marks a replicate where A3 failed. Replicates with at least one term dropped: 0. Terms dropped on the full groups: none.

| terms_dropped | replicates |
|---|---|
| 0 | 2000 |

## R_psid: A5, posterior standardization (no verdict)

From the Normal baseline (linear), 4,000 posterior draws, control-mean and ATT seed 20261211. `mean` is the point estimate. Central 90% and 95% posterior intervals in dollars. Each draw has its own Dirichlet(1, ..., 1) weights over the retained treated men. The control mean is *estimate*. The ATT is *exploratory* (`a5_att`, added after the freeze; Lowell, L7). The b line is the retained control mean (\$5,866, held fixed) minus each control-mean draw: *estimate*, **no verdict** (spec §8.2). Its interval omits the controls' sampling variance and is not on the footing of the bootstrap rows.

| quantity | mean | median | sd | lo90 | hi90 | lo95 | hi95 | label |
|---|---|---|---|---|---|---|---|---|
| control mean, E[Y(0) given S = 1] | 7577.13 | 7572.79 | 802.383 | 6233.15 | 8898.77 | 6015.58 | 9153.05 | estimate |
| ATT (a5_att) | -1588.27 | -1596.37 | 1062.32 | -3339.76 | 173.251 | -3673.9 | 458.512 | exploratory |
| b: retained control mean minus control-mean draw | -1710.92 | -1706.58 | 802.383 | -3032.56 | -366.937 | -3286.84 | -149.364 | estimate, no verdict |

## R_psid: A5 sampler diagnostics

*estimate*. NUTS, 1000 warmup and 1000 samples in each of 4 chains (freeze §3.2). Reported as found, not tuned. They check computation, not identification (spec §4).

| model | seed | max_rhat | min_bulk_ess | n_divergences | selected |
|---|---|---|---|---|---|
| Normal baseline | 20261210 | 1.00228 | 2556.91 | 0 | True |

## R_psid: A5 predictive check and switch rule on N25 (freeze §3.3)

*estimate*; the rule and its level (0.9) are *assumption*s. The rule switches to the two-part model when the observed share of zeros among the N25 men falls outside the central 90% interval of the Normal model's per-draw replicated shares.

| item | value |
|---|---|
| observed share of zeros | 0.333333 |
| predicted share (mean of draws) | 0.272882 |
| interval low | 0.180556 |
| interval high | 0.361111 |
| observed 90th percentile (dollars) | 16734.2 |
| predicted 90th percentile (dollars) | 17737.2 |
| observed 99th percentile (dollars) | 25259.7 |
| predicted 99th percentile (dollars) | 26218.4 |
| N25 men | 72 |
| seed | 20261212 |
| switch fired | no |
| selected model | Normal baseline |

## R_psid: sensitivity of the A2 ATT, bounds and CI_Λ by Λ (dollars of RE78)

*estimate*. `att_minus`/`att_plus`: point bounds on the A2 ATT over the full groups. `ci_lo`/`ci_hi`: CI_Λ at 95% over the replicates whose A2 refit succeeded. `n_failed` of `n_boot`: A2 refits that failed and are left out of CI_Λ (ruling 3). Checks run: the failed replicates are exactly those with `fail_A2` = 1 in step 3; on the others the treated means and Λ = 1 control means match step 3 (largest differences 0 and 4.97e-14, in $1,000s); CI_1 equals the 95% interval of the non-NaN `att_A2` values.

| lambda | att_minus | att_plus | ci_lo | ci_hi | zero_in_ci | n_failed | n_boot |
|---|---|---|---|---|---|---|---|
| 1 | -847.711 | -847.711 | -3248.31 | 1390.55 | True | 3 | 2000 |
| 1.25 | -2351.91 | 490.635 | -4972.42 | 2467.5 | True | 3 | 2000 |
| 1.5 | -3693.81 | 1440.68 | -6520.62 | 3293.32 | True | 3 | 2000 |
| 2 | -5966.29 | 2685.44 | -8962.62 | 4438.94 | True | 3 | 2000 |
| 3 | -9282.25 | 4013.96 | -13137.6 | 5721.01 | True | 3 | 2000 |

## R_psid: Λ*, Λ_b and calibration ratios

*estimate*. Λ\*: the smallest Λ with 0 in CI_Λ (plan G7: bracket from 3, doubling to 96, bisection to 0.001; "> 96" if never). Λ_b: the smallest Λ at which the point bounds on the A2 control mean contain the retained control mean of R_psid. r_j: each retained PSID man's A2 odds on phi over his A2 odds on phi without `re75, re75_2, u75` (reduced terms `age, age2, educ, educ2, black, hisp, married, nodegree, re74, re74_2, u74`).

| quantity | value |
|---|---|
| Λ* | 1.0000 |
| A2 failed refits (n_failed of n_boot) | 3 of 2000 |
| Λ_b | 1.1738 |
| nu_minus at Λ_b, dollars | 5862.93 |
| nu_plus at Λ_b, dollars | 7907.35 |
| retained control mean, dollars | 5866.21 |
| A2 point control mean (Λ = 1), dollars | 6842.29 |
| r_j quantile 0.05 | 0.136173 |
| r_j quantile 0.25 | 0.313724 |
| r_j quantile 0.5 | 0.75306 |
| r_j quantile 0.75 | 1.1669 |
| r_j quantile 0.95 | 3.72239 |
| share of r_j in [1/Λ, Λ], Λ = 1 | 0 |
| share of r_j in [1/Λ, Λ], Λ = 1.25 | 0.26021 |
| share of r_j in [1/Λ, Λ], Λ = 1.5 | 0.367561 |
| share of r_j in [1/Λ, Λ], Λ = 2 | 0.493582 |
| share of r_j in [1/Λ, Λ], Λ = 3 | 0.66161 |
