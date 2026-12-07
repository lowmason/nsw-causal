# Estimates A0 to A4 and A6 on R (spec §8.3 step 3)

Written by `notebooks/nsw_04_estimates.py` on 2026-12-07. The outcome is RE78 for the treated men and the CPS-SSA-1 men in region R. The experimental controls are in the bootstrap draws but their outcomes were not loaded. No benchmark exists yet, so this file holds no verdict, no bias and no comparison with the experiment.

- Command: `uv run python notebooks/nsw_04_estimates.py`, run from the head `2615169` (the notebook and these results are committed on top of it).
- A6: run (not cut). A5 is not in this file. It is never inside the stratified bootstrap (freeze §3.2).
- Bootstrap: 2000 stratified replicates, seed 20261209, group keys `treated`, `control` and `comparison` (freeze §6.2). The region is fixed and every nuisance model is refitted in each replicate. Both seed and count are *assumption*s.
- Region: `region_cps.parquet`, SHA-256 `ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8` (freeze §5.4).
- Basis of A0 to A4: phi of `age, age2, educ, educ2, black, hisp, married, nodegree, re74, re75, re74_2, re75_2, u74, u75` and an intercept (spec §7.2). Basis of A6: phi_D of `age, age2, educ, educ2, black, hisp, married, nodegree, re74, re74_2, u74` and an intercept (freeze §1).
- Outcome loads: `treated, cps, psid`, purpose `G4 step 3 RE78 audit`; `treated, cps`, purpose `G4 step 3 estimates`. Each added one `granted` row to `reports/nsw/ACCESS_LOG.md`, and no row names the controls. The notebook checked both rows before it wrote any file.
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): `nswre74_treated.txt` `e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3`; `nswre74_control.txt` `a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5`; `cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`; `psid_controls.txt` `73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc`.
- Run time: 69 s for the bootstrap.
- Replicates: `reports/nsw/results/boot_r_cps_step3.parquet` holds one row per replicate, as `stratified_bootstrap` returned it. Columns: `rep`, `fingerprint` (crc32 of the drawn indices), `ybar_t`, `ybar_t_dy`, and for each arm `cm_<arm>`, `att_<arm>` and `fail_<arm>`, plus `a3_dropped`. All values are in \$1,000s, as the estimators work.

Labels: counts, estimates, intervals, weights and weight diagnostics are *estimate*s. The SHA-256 digests are *closed form*. The seed and the replicate count are *assumption*s. Identification of each arm rests on its own *assumption*s (spec §7.4). These tables test none of them.

## Retained men in R

*estimate*. Freeze §5.3 counts: 154 treated, 204 controls, 3,979 CPS men.

| group | n |
|---|---|
| treated | 154 |
| control | 204 |
| comparison | 3979 |

## ATT estimates by arm (dollars of RE78)

*estimate*, 1982 dollars. `point` is the statistic on the full groups. `lo90` and `hi90` are the 90% percentile interval, `lo95` and `hi95` the 95% interval, `boot_sd` the bootstrap SD (ddof 1), and `n_failed` the count of replicates with no value (NaN). The ATT of A0 to A4 is the treated mean of RE78 minus the arm's comparison mean. The ATT of A6 is the treated mean of RE78 - RE75 minus the A2-weighted comparison mean of RE78 - RE75. No verdict.

| arm | what | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|---|
| A0 | unweighted comparison mean | -1978.44 | -3086.54 | -763.83 | -3279.45 | -543.575 | 706.89 | 0 |
| A1 | linear outcome model: least squares of y on phi, averaged over treated men | 1300.19 | 83.9467 | 2533.58 | -108.995 | 2806.56 | 750.651 | 0 |
| A2 | odds weights: logistic of treated against comparison on phi | 1925.43 | 654.978 | 3340.31 | 370.923 | 3552.7 | 818.714 | 0 |
| A3 | entropy-balancing calibration weights on phi | 1654.02 | 434.081 | 2947.02 | 173.126 | 3215.23 | 781.565 | 0 |
| A4 | augmented: A1 prediction plus the A2-weighted mean of the A1 residuals | 1665.18 | 400.49 | 3026.08 | 136.605 | 3231.21 | 807.243 | 0 |
| A6 | conditional DiD: A2 odds weights on phi_D, outcome RE78 - RE75 | 2230.17 | 983.976 | 3575.38 | 705.352 | 3823.81 | 795.522 | 0 |

## Comparison means by arm (dollars)

*estimate*. The arm's estimate of E[Y(0) | S = 1]. For A0 to A4 it is a level of RE78. For A6 it is the weighted comparison mean of the change RE78 - RE75, not a level of RE78. Do not compare the A6 row with the others.

| arm | what | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|---|
| A0 | unweighted comparison mean | 8887.39 | 8662.55 | 9109.23 | 8618.62 | 9153.17 | 135.221 | 0 |
| A1 | linear outcome model: least squares of y on phi, averaged over treated men | 5608.76 | 5059.48 | 6198.59 | 4928.86 | 6287.12 | 343.893 | 0 |
| A2 | odds weights: logistic of treated against comparison on phi | 4983.53 | 4212.29 | 5733.87 | 4097.37 | 5855.5 | 466.369 | 0 |
| A3 | entropy-balancing calibration weights on phi | 5254.93 | 4576.18 | 5929.61 | 4446.94 | 6067.32 | 413.316 | 0 |
| A4 | augmented: A1 prediction plus the A2-weighted mean of the A1 residuals | 5243.77 | 4484.53 | 6025.09 | 4329.84 | 6177.58 | 470.045 | 0 |
| A6 | conditional DiD: A2 odds weights on phi_D, outcome RE78 - RE75 | 2838.32 | 2242.43 | 3463.92 | 2162.18 | 3592.4 | 364.351 | 0 |

## Treated means (dollars)

*estimate*. The treated mean enters every arm's ATT. The bootstrap interval reflects the resampling of the treated men.

| quantity | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|
| treated mean RE78 | 6908.95 | 5817.49 | 8074.8 | 5677.15 | 8325.4 | 693.977 | 0 |
| treated mean of RE78 - RE75 | 5068.5 | 3924.49 | 6308.25 | 3713.87 | 6570.39 | 735.301 | 0 |

## Weight diagnostics on the full groups

*estimate*, from one fit of each arm on the full groups with the bases above (the fits that give `point`). Kish ESS = (sum w)^2 / sum w^2. `max_weight_share` is the largest |weight| over the sum of the weights. `neg_share` and `neg_mass` apply to A1 only: the share of comparison men with a negative weight, and the total absolute weight on them. A4 uses the A2 weights. A0 has equal weights. The A1, A2 and A3 rows agree with `reports/nsw/figures/design_tables.md` to its printed precision. The bootstrap does not store per-replicate diagnostics.

| arm | n_treated | n_comparison | kish_ess | max_weight_share | neg_share | neg_mass |
|---|---|---|---|---|---|---|
| A1 | 154 | 3979 | 644.014 | 0.00270803 | 0.366926 | 0.416161 |
| A2 | 154 | 3979 | 156.176 | 0.0304329 |  |  |
| A3 | 154 | 3979 | 229.613 | 0.0217149 |  |  |
| A6 | 154 | 3979 | 166.228 | 0.0279487 |  |  |

## A3 fallback drops (freeze §6.1)

*estimate*, of 2000 replicates. The fallback drops one term at a time in the order `re75_2, re74_2, educ2, age2` until the balance problem has a solution. A replicate that drops a term still gives an A3 value. A replicate that fails has no value.

| quantity | value |
|---|---|
| terms dropped on the full groups (point) | none |
| replicates with at least one term dropped | 0 |
| replicates where A3 failed (no weights) | 0 |

## Replicates by number of A3 terms dropped

*estimate*. A null `terms_dropped` marks the replicates where A3 failed.

| terms_dropped | replicates |
|---|---|
| 0 | 2000 |

## Failed replicates (plan G10)

*estimate*. A replicate fails when the arm raises one of `simrun.ARM_FAILURES`. Its `att_` and `cm_` values are NaN and the intervals use the other replicates. More than the limit for A2 or A6 stops the run. Only A2 and A6 carry the limit.

| arm | n_boot | n_failed | limit |
|---|---|---|---|
| A0 | 2000 | 0 |  |
| A1 | 2000 | 0 |  |
| A2 | 2000 | 0 | 20 |
| A3 | 2000 | 0 |  |
| A4 | 2000 | 0 |  |
| A6 | 2000 | 0 | 20 |
