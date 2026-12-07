# Placebo on R_P (spec §8.3 step 2)

Written by `notebooks/nsw_03_placebo.py` on 2026-12-06. The placebo is a pre-registered diagnostic, not a blinded test (spec §8.3 step 2): RE75 is a covariate, so its values were visible during design. No outcome was loaded, and `reports/nsw/ACCESS_LOG.md` is unchanged. A failed placebo does not reopen the design (spec §8.3).

- Command: `uv run python notebooks/nsw_03_placebo.py`, run from the head `fdb343d` (the notebook and these results are committed on top of it).
- Bootstrap: 2000 stratified replicates, seed 20261209, group keys `treated`, `control` and `comparison` (freeze §6.2). The region is fixed and the A2 weights are refitted in each replicate. Both seed and count are *assumption*s.
- Region: `region_placebo_cps.parquet`, SHA-256 `481b4b574d786c77e30b35e164ee7a34abc208db02e7df64af1ddeb96044f2d1` (freeze §5.4).
- A2 basis: phi of `age, age2, educ, educ2, black, hisp, married, nodegree, re74, re74_2, u74` and an intercept (freeze §1, §4).
- Tolerance: delta_P = \$1,000 in 1982 dollars (*assumption*, freeze §4).
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): `nswre74_treated.txt` `e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3`; `nswre74_control.txt` `a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5`; `cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`.
- Run time: 31 s for the bootstrap.
- Replicates: `reports/nsw/results/placebo_boot.parquet` holds one row per replicate, with `rep`, `delta_p`, `exp_p` and `fail_A2`. `delta_p` and `exp_p` are in \$1,000s, as the estimators work; the tables here print dollars.

Labels: counts, contrasts, intervals, weights and the weight diagnostics are *estimate*s. The SHA-256 digests are *closed form*. The seed, the replicate count and delta_P are *assumption*s. The verdict rule is the freeze's.

## Retained men in R_P

*estimate*. Freeze §5.3 counts: 154 treated, 207 controls, 6,547 CPS men.

| group | n |
|---|---|
| treated | 154 |
| control | 207 |
| comparison | 6547 |

## Placebo contrast and experimental contrast (dollars of RE75)

*estimate*. `A2 placebo contrast` is the treated mean of RE75 minus the A2-weighted comparison mean on R_P (Delta_P). `experimental contrast` is the treated mean minus the experimental controls' mean. `point` is the statistic on the full groups. `lo90` and `hi90` are the 90% percentile interval, `lo95` and `hi95` the 95% interval, `boot_sd` the bootstrap SD (ddof 1), and `n_failed` the count of replicates with no value (NaN).

| contrast | point | lo90 | hi90 | lo95 | hi95 | n_failed | boot_sd |
|---|---|---|---|---|---|---|---|
| A2 placebo contrast | -1379.04 | -2166.22 | -686.959 | -2334.3 | -562.661 | 0 | 452.209 |
| experimental contrast | 227.921 | -348.036 | 807.073 | -481.596 | 915.251 | 0 | 356.305 |

## Placebo verdict (freeze §4)

Rule (freeze §4), with delta_P = \$1,000: "pass" when -delta_P < L_P and U_P < delta_P; "material discrepancy" when U_P < -delta_P or L_P > delta_P; otherwise "inconclusive". All inequalities are strict. The last row is the sign reading of plan G11 for real-data item 2 (scored in `prediction_scores.md`).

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

## Experimental contrast against zero

*estimate*, dollars. Under randomization the treated-versus-control contrast in RE75 is centered at zero (memo §5, real-data item 2). No verdict is attached to it.

| interval | lo | hi | contains_zero |
|---|---|---|---|
| 90% | -348.036 | 807.073 | True |
| 95% | -481.596 | 915.251 | True |

## RE75 means on R_P (dollars)

*estimate*, on the full groups. The A2 placebo contrast is the first row minus the last. The unweighted comparison mean is shown for context only.

| quantity | dollars |
|---|---|
| treated mean | 1774.1 |
| experimental controls mean | 1546.18 |
| comparison mean, unweighted (A0) | 7965.36 |
| comparison mean, A2-weighted | 3153.14 |

## A2 weight diagnostics on the full groups

*estimate*, from one A2 fit with the placebo basis on the full groups (the fit that gives `point`). Kish ESS = (sum w)^2 / sum w^2. `max_weight_share` is the largest weight over the sum of the weights. The bootstrap does not store per-replicate diagnostics.

| arm | n_treated | n_comparison | kish_ess | max_weight_share |
|---|---|---|---|---|
| A2 | 154 | 6547 | 148.35 | 0.0304618 |

## Failed replicates (plan G10)

*estimate*. A replicate fails when A2 raises one of `simrun.ARM_FAILURES`. Its `delta_p` is NaN and the interval uses the other replicates. More than the limit stops the run.

| arm | n_boot | n_failed | limit |
|---|---|---|---|
| A2 | 2000 | 0 | 20 |
