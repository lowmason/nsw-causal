# The Stage 3 estimators on five regions (after G5, *exploratory*)

Written by `scripts/nsw_new_estimates.py` (plan 5, Task 4). Every number and label here is
*exploratory*. The analyses are logged in `DEVIATIONS.md` ("After G5", the four rows dated
2026-12-08), which was committed before the loads. No frozen value, verdict, region file or earlier
results file changes. Every number names its region: R, R_psid, R_L, R_N or R_P.
Edited by hand on 2026-12-31 (plan 9): *confirm* removed after the source was read. No number changed.

- Command: `uv run python scripts/nsw_new_estimates.py`, run from git HEAD `05da36324574e5a49d14f6a0c997b6317c4b4fe0`. The script and these results are committed on
  top of it.
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Outcome loads, purpose `post-G5 exploratory new estimators (R13-R16)`, in this order. Each wrote one `granted` row in
  `ACCESS_LOG.md`. One load serves several analyses.
  1. `treated, control, cps` through `nsw.load_outcomes`: R, R_N, R_P and the CPS men of R_L.
  2. `treated, control, psid` through `nsw.load_outcomes`: R_psid.
  3. `lalonde treated, lalonde control`: `nsw.log_access` wrote the row before
     `region_frames.read_lalonde_outcomes` read the two LaLonde files. R_L.
- The three rows, as logged:
  - `| 2026-12-08T14:17:27+00:00 | treated, control, cps | post-G5 exploratory new estimators (R13-R16) | granted | 05da363 |`
  - `| 2026-12-08T14:17:27+00:00 | treated, control, psid | post-G5 exploratory new estimators (R13-R16) | granted | 05da363 |`
  - `| 2026-12-08T14:17:27+00:00 | lalonde treated, lalonde control | post-G5 exploratory new estimators (R13-R16) | granted | 05da363 |`
- Raw files (SHA-256, *closed form*, checked against their `SHA256SUMS`):
  - `data/raw/nsw/cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`
  - `data/raw/nsw/nswre74_control.txt` `a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5`
  - `data/raw/nsw/nswre74_treated.txt` `e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3`
  - `data/raw/nsw/psid_controls.txt` `73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc`
  - `data/raw/nsw_lalonde/nsw_control.txt` `8fd745ed2c3426bb77e34b395fb84d456d346ba545af58a65b4963160b0699fd`
  - `data/raw/nsw_lalonde/nsw_treated.txt` `ab65cd58de17a78b692e66e4d714219259ac180428f24c42ddbb928cfb1820fe`
- Region files (SHA-256, *closed form*, checked against the pinned digests):
  - R: `region_cps.parquet` `ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8`
  - R_psid: `region_psid.parquet` `cfb70c1b6f93af014ce5698d50413c26ffc8c69beda360761eeef00f58f086be`
  - R_L: `region_lalonde_cps.parquet` `1db7de9ecd52c8963a84cfd1e00b87a83c2e4b77f30ed60348f1a8f53f095911`
  - R_N: `region_dw_no74_cps.parquet` `f1b9b9b23101a4cf098ec48ca6d115e6f54d9d8f2ce7e014f9a48cf6bec38e58`
  - R_P: `region_placebo_cps.parquet` `481b4b574d786c77e30b35e164ee7a34abc208db02e7df64af1ddeb96044f2d1`
- Bootstrap: 2,000 stratified replicates, seed 20261209, groups `treated`, `control` and
  `comparison` (`realdata.bootstrap_groups`). These are the draws of the stored replicates. A
  replicate in which a fit raises one of `sampledef.FAILURES` (which includes `LinAlgError`) is
  NaN for that fit and counts as failed. Intervals are percentile intervals
  (`realdata.summarize_boot`).
- Replicates: `reports/nsw/results/boot_new_<region>.parquet`, one row per replicate, in
  \$1,000s. Each file holds the point values (the statistic on the full groups) as JSON in its
  key-value metadata, under the key `point`.
- Units: the estimators work in \$1,000s. The tables print 1982 dollars, with cents, so that the
  R13 identity can be checked on the printed values.
- Labels: every point, interval and reading is an *estimate*, and *exploratory*. δ = \$3,400,
  the seed and the replicate count are *assumption*s. The digests and counts are *closed form*.
- Same population: each contrast uses the estimate, the benchmark and the bias of one region and
  one replicate. The regions are set side by side and are never combined.
- G10: an estimate with more than 20 failed replicates gets no reading. The failed counts
  print beside each estimate.
- `bench_or` is not `bench_adj`. `bench_or` is the treated mean minus the controls'
  least-squares outcome model on phi, averaged over the treated men's covariates, so the treated
  mean still cancels in a bias contrast. `bench_adj` is the pooled regression of RE78 on [1, A,
  phi] among the NSW men (plan 2, G9), a check only. Requirement 14 rejects `bench_adj` for bias
  contrasts because it breaks the cancellation. The form of `bench_or` is used on its algebra,
  with no citation.
- The doubly robust A6 follows Sant'Anna and Zhao (2020), "Doubly robust
  difference-in-differences estimators", *Journal of Econometrics* 219(1), 101-122, read in full
  as arXiv v3 (`specs/nsw-refrences.md`). It is their generic estimator, with A2's logit maximum
  likelihood for the odds weights on phi_D and least squares of RE78 − RE75 on phi_D among the
  comparison men. With the regression set to zero it is the frozen A6.

## Checks before any file was written (*exploratory*)

All six passed. (1) Every stored column listed in the table below reproduces in each replicate, with the same NaN rows, within 1e-10. On R_P, `fail_delta_p` is the placebo's own failure flag, stored as `fail_A2` in `placebo_boot.parquet`. (2) The doubly robust A6 with its regression set to zero equals the frozen A6 on the full groups, within 1e-12. (3) b̂ of A2 = pseudo-treated b̂ + gap in each replicate and at the point, within 1e-10, and on the printed dollars (R13). (4) `bench_or` differs from `bench_adj` on R and R_psid (R14). (5) The access log kept its old bytes and gained exactly the three rows of the header. (6) Every `data/processed/nsw/*.parquet` kept its SHA-256. The largest differences, in \$1,000s, are *closed form* checks of the code.

| region | stored columns compared | largest difference | beta = 0 gap | largest identity residual | bootstrap seconds |
|---|---|---|---|---|---|
| R | `rep`, `bench`, `ybar_c`, `cm_A2`, `att_A2`, `b_A2`, `cm_A6`, `att_A6`, `b_A6`, `ybar_t`, `fail_A2`, `fail_A6`, `fingerprint` | 0 | 0 | 4.4e-16 | 59 |
| R_psid | `rep`, `bench`, `ybar_c`, `cm_A2`, `att_A2`, `b_A2`, `cm_A6`, `att_A6`, `b_A6`, `ybar_t`, `fail_A2`, `fail_A6`, `fingerprint` | 0 | 0 | 4.4e-16 | 25 |
| R_L | `rep`, `bench`, `ybar_c`, `cm_A2`, `att_A2`, `b_A2`, `cm_A6`, `att_A6`, `b_A6`, `ybar_t`, `fail_A2`, `fail_A6` | 0 | 0 | 0 | 95 |
| R_N | `rep`, `bench`, `ybar_c`, `cm_A2`, `att_A2`, `b_A2`, `cm_A6`, `att_A6`, `b_A6`, `ybar_t`, `fail_A2`, `fail_A6` | 0 | 0 | 4.4e-16 | 70 |
| R_P | `rep`, `delta_p`, `exp_p`, `fail_delta_p` | 0 | 0 | 0 | 134 |

## R13: the bias with the controls as pseudo-treated (*exploratory*)

The comparison men are reweighted to the experimental controls' covariates by A2's odds weights on phi, with the controls in the place of the treated men. The pseudo-treated b̂ is the controls' mean RE78 minus that weighted mean. The gap is the pseudo-treated weighted mean minus the frozen A2 weighted mean, from the two fits. The gap measures chance imbalance between the two experimental arms. In each replicate, b̂ of A2 = pseudo-treated b̂ + gap. The results get intervals and no verdict (plan 5, D2).

| region | quantity | point (\$) | lo90 (\$) | hi90 (\$) | lo95 (\$) | hi95 (\$) | failed |
|---|---|---|---|---|---|---|---|
| R | b̂ of A2 (frozen arm) | -111.87 | -1,071.43 | 898.62 | -1,259.45 | 1,050.10 | 0 |
| R | pseudo-treated b̂ | -144.74 | -1,268.59 | 1,034.05 | -1,484.17 | 1,256.98 | 0 |
| R | gap: cm_pt − cm_A2 | 32.87 | -673.38 | 735.49 | -786.17 | 857.75 | 0 |
| R_psid | b̂ of A2 (frozen arm) | -976.08 | -3,136.72 | 1,033.64 | -3,560.29 | 1,381.84 | 3 |
| R_psid | pseudo-treated b̂ | -930.12 | -3,136.63 | 1,098.71 | -3,569.54 | 1,483.23 | 0 |
| R_psid | gap: cm_pt − cm_A2 | -45.96 | -2,178.47 | 2,134.70 | -2,621.86 | 2,635.91 | 3 |
| R_L | b̂ of A2 (frozen arm) | -1,424.52 | -2,192.23 | -636.78 | -2,320.27 | -459.15 | 0 |
| R_L | pseudo-treated b̂ | -1,267.45 | -2,029.84 | -527.51 | -2,173.05 | -371.17 | 0 |
| R_L | gap: cm_pt − cm_A2 | -157.07 | -728.61 | 371.54 | -814.23 | 479.55 | 0 |
| R_N | b̂ of A2 (frozen arm) | -507.09 | -1,455.92 | 455.81 | -1,624.34 | 635.69 | 0 |
| R_N | pseudo-treated b̂ | -484.82 | -1,469.49 | 471.62 | -1,643.29 | 647.08 | 0 |
| R_N | gap: cm_pt − cm_A2 | -22.27 | -588.08 | 556.58 | -679.88 | 676.06 | 0 |

The identity on the printed point values: each value is rounded from its own unrounded number, and the last column is the printed b̂ of A2 minus the printed pseudo-treated b̂ minus the printed gap.

| region | b̂ of A2 (\$) | pseudo-treated b̂ (\$) | gap (\$) | printed residual (\$) |
|---|---|---|---|---|
| R | -111.87 | -144.74 | 32.87 | 0.00 |
| R_psid | -976.08 | -930.12 | -45.96 | 0.00 |
| R_L | -1,424.52 | -1,267.45 | -157.07 | 0.00 |
| R_N | -507.09 | -484.82 | -22.27 | 0.00 |

## R14: an adjusted benchmark that keeps the cancellation (*exploratory*)

`bench_or` is the treated mean minus the controls' least-squares outcome model on phi, averaged over the treated men's covariates. `A2 ATT minus bench_or` and `A6 ATT minus bench_or` are the frozen arms' estimates against it, beside their frozen b̂. They get intervals and no verdict (plan 5, D2). A replicate in which the controls' regression is singular counts as failed for `bench_or` and the two contrasts with it.

| region | quantity | point (\$) | lo90 (\$) | hi90 (\$) | lo95 (\$) | hi95 (\$) | failed |
|---|---|---|---|---|---|---|---|
| R | benchmark: treated mean minus control mean | 2,037.30 | 816.06 | 3,433.38 | 593.49 | 3,623.54 | 0 |
| R | adjusted benchmark `bench_or` | 2,114.01 | 769.14 | 3,619.65 | 551.84 | 3,905.89 | 0 |
| R | b̂ of A2 (frozen arm) | -111.87 | -1,071.43 | 898.62 | -1,259.45 | 1,050.10 | 0 |
| R | A2 ATT minus `bench_or` | -188.58 | -1,270.20 | 919.52 | -1,545.27 | 1,084.29 | 0 |
| R | b̂ of A6 (frozen arm) | 192.88 | -722.13 | 1,154.40 | -899.96 | 1,305.14 | 0 |
| R | A6 ATT minus `bench_or` | 116.17 | -973.90 | 1,200.52 | -1,185.20 | 1,391.37 | 0 |
| R_psid | benchmark: treated mean minus control mean | 128.37 | -1,616.25 | 2,010.52 | -2,014.28 | 2,352.77 | 0 |
| R_psid | adjusted benchmark `bench_or` | -93.65 | -2,271.74 | 2,791.40 | -2,934.95 | 3,580.05 | 0 |
| R_psid | b̂ of A2 (frozen arm) | -976.08 | -3,136.72 | 1,033.64 | -3,560.29 | 1,381.84 | 3 |
| R_psid | A2 ATT minus `bench_or` | -754.06 | -3,834.80 | 1,656.05 | -4,480.38 | 2,183.70 | 3 |
| R_psid | b̂ of A6 (frozen arm) | 266.49 | -1,467.90 | 1,990.03 | -1,793.76 | 2,324.49 | 3 |
| R_psid | A6 ATT minus `bench_or` | 488.51 | -2,298.43 | 2,733.53 | -3,074.12 | 3,195.34 | 3 |
| R_L | benchmark: treated mean minus control mean | 1,003.61 | 177.70 | 1,871.54 | 4.76 | 2,069.87 | 0 |
| R_L | adjusted benchmark `bench_or` | 1,004.06 | 146.37 | 1,897.62 | 5.14 | 2,093.25 | 0 |
| R_L | b̂ of A2 (frozen arm) | -1,424.52 | -2,192.23 | -636.78 | -2,320.27 | -459.15 | 0 |
| R_L | A2 ATT minus `bench_or` | -1,424.98 | -2,181.62 | -682.25 | -2,335.35 | -553.39 | 0 |
| R_L | b̂ of A6 (frozen arm) | -437.96 | -1,224.89 | 423.63 | -1,396.29 | 534.99 | 0 |
| R_L | A6 ATT minus `bench_or` | -438.42 | -1,178.72 | 357.51 | -1,341.80 | 484.19 | 0 |
| R_N | benchmark: treated mean minus control mean | 2,073.17 | 916.01 | 3,316.37 | 646.06 | 3,543.62 | 0 |
| R_N | adjusted benchmark `bench_or` | 2,136.57 | 891.01 | 3,477.95 | 644.08 | 3,784.45 | 0 |
| R_N | b̂ of A2 (frozen arm) | -507.09 | -1,455.92 | 455.81 | -1,624.34 | 635.69 | 0 |
| R_N | A2 ATT minus `bench_or` | -570.49 | -1,604.14 | 414.78 | -1,786.18 | 620.59 | 0 |
| R_N | b̂ of A6 (frozen arm) | 784.57 | -80.83 | 1,637.51 | -240.38 | 1,813.42 | 0 |
| R_N | A6 ATT minus `bench_or` | 721.17 | -233.18 | 1,615.45 | -403.79 | 1,787.78 | 0 |

`bench_or` beside `bench_adj` on R and R_psid, the two regions whose stored replicates carry `bench_adj` (assert 4). The `bench_adj` point is `realdata.arm_stat` on the full groups, and its interval comes from the stored replicates.

| region | bench (\$) | bench_or (\$) | bench_adj (\$) | bench_adj 95% (\$) |
|---|---|---|---|---|
| R | 2,037.30 | 2,114.01 | 1,991.30 | [492.57, 3,690.96] |
| R_psid | 128.37 | -93.65 | 11.93 | [-2,383.10, 2,233.58] |

## R15: the doubly robust A6 (*exploratory*)

A6's odds weights on phi_D plus a least-squares regression of RE78 − RE75 on phi_D among the comparison men, beside the frozen A6. The doubly robust A6 gets the readings of a verdict arm (plan 5, D2): the verdict at \$3,400 and its R5 label, the verdicts at the net-of-transfer margin of \$1,350 and at the sign-preserving margin (the size of the benchmark point), the effect inside the benchmark's 95% interval, the adapted standardized difference with its finite replicates, and the pre-trend gate (R11). The pre-trend records: R from `pretrend.md:20` (computed on R_P), R_psid from `psid.md:176` (computed on R_P,psid). R_L has no 1974 earnings, and R_N has no pre-trend run.

| region | quantity | point (\$) | lo90 (\$) | hi90 (\$) | lo95 (\$) | hi95 (\$) | failed |
|---|---|---|---|---|---|---|---|
| R | ATT of A6 (frozen arm) | 2,230.17 | 983.98 | 3,575.38 | 705.35 | 3,823.81 | 0 |
| R | b̂ of A6 (frozen arm) | 192.88 | -722.13 | 1,154.40 | -899.96 | 1,305.14 | 0 |
| R | ATT of the doubly robust A6 | 2,111.57 | 877.40 | 3,448.66 | 610.11 | 3,720.13 | 0 |
| R | b̂ of the doubly robust A6 | 74.27 | -834.33 | 1,042.93 | -1,024.79 | 1,220.19 | 0 |
| R_psid | ATT of A6 (frozen arm) | 394.86 | -1,261.75 | 2,127.14 | -1,491.77 | 2,387.75 | 3 |
| R_psid | b̂ of A6 (frozen arm) | 266.49 | -1,467.90 | 1,990.03 | -1,793.76 | 2,324.49 | 3 |
| R_psid | ATT of the doubly robust A6 | 133.98 | -1,476.40 | 1,840.99 | -1,784.06 | 2,080.51 | 3 |
| R_psid | b̂ of the doubly robust A6 | 5.61 | -1,735.12 | 1,680.53 | -2,043.85 | 1,995.36 | 3 |
| R_L | ATT of A6 (frozen arm) | 565.65 | -402.83 | 1,505.37 | -547.97 | 1,698.48 | 0 |
| R_L | b̂ of A6 (frozen arm) | -437.96 | -1,224.89 | 423.63 | -1,396.29 | 534.99 | 0 |
| R_L | ATT of the doubly robust A6 | 503.99 | -465.95 | 1,438.07 | -603.63 | 1,655.08 | 0 |
| R_L | b̂ of the doubly robust A6 | -499.62 | -1,283.56 | 337.66 | -1,455.02 | 487.70 | 0 |
| R_N | ATT of A6 (frozen arm) | 2,857.74 | 1,767.20 | 4,095.47 | 1,542.88 | 4,345.20 | 0 |
| R_N | b̂ of A6 (frozen arm) | 784.57 | -80.83 | 1,637.51 | -240.38 | 1,813.42 | 0 |
| R_N | ATT of the doubly robust A6 | 2,803.35 | 1,716.00 | 4,036.13 | 1,504.71 | 4,281.30 | 0 |
| R_N | b̂ of the doubly robust A6 | 730.18 | -131.45 | 1,588.81 | -291.13 | 1,747.86 | 0 |

Readings of the doubly robust A6. `failed` counts its failed replicates (G10).

| region | failed | verdict at \$3,400 | R5 label | at \$1,350 | sign margin (\$) | at sign margin | effect in 95% CI | std diff | n used | below 1.96 | pre-trend gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R | 0 | agrees within delta | equivalence | agrees within delta | 2,037.30 | agrees within delta | yes | 0.13 | 2,000 | yes | pre-trend interval contains zero |
| R_psid | 3 | agrees within delta | equivalence | inconclusive | 128.37 | inconclusive | yes | 0.01 | 1,997 | yes | not supported by the pre-trend (44 of 2,000 failed; G10 limit 20) |
| R_L | 0 | agrees within delta | equivalence | agrees within delta | 1,003.61 | inconclusive | yes | -1.01 | 2,000 | yes | no pre-trend contrast |
| R_N | 0 | agrees within delta | equivalence | inconclusive | 2,073.17 | agrees within delta | yes | 1.41 | 2,000 | yes | no pre-trend contrast |

## R16: A6 and the doubly robust A6 on R_P (*exploratory*)

R_P is the placebo region, built without 1975 earnings. The benchmark is recomputed on R_P as the retained treated mean minus the retained control mean, and every R_P estimate is against that benchmark. The R_P rows are printed beside the R rows. No difference is taken between the two regions. R_P,psid is not used (plan 5, D1). The pre-trend record of R_P is `pretrend.md:20`.

| region | quantity | point (\$) | lo90 (\$) | hi90 (\$) | lo95 (\$) | hi95 (\$) | failed |
|---|---|---|---|---|---|---|---|
| R_P | benchmark: treated mean minus control mean | 1,740.83 | 582.38 | 2,894.49 | 361.63 | 3,085.71 | 0 |
| R_P | ATT of A6 (frozen arm) | 1,945.94 | 825.44 | 3,081.15 | 652.06 | 3,347.15 | 0 |
| R_P | b̂ of A6 (frozen arm) | 205.11 | -716.92 | 1,181.34 | -933.00 | 1,332.46 | 0 |
| R_P | ATT of the doubly robust A6 | 1,864.60 | 744.36 | 2,997.18 | 586.64 | 3,253.81 | 0 |
| R_P | b̂ of the doubly robust A6 | 123.76 | -784.93 | 1,086.61 | -1,000.53 | 1,250.39 | 0 |
| R | benchmark: treated mean minus control mean | 2,037.30 | 816.06 | 3,433.38 | 593.49 | 3,623.54 | 0 |
| R | ATT of A6 (frozen arm) | 2,230.17 | 983.98 | 3,575.38 | 705.35 | 3,823.81 | 0 |
| R | b̂ of A6 (frozen arm) | 192.88 | -722.13 | 1,154.40 | -899.96 | 1,305.14 | 0 |
| R | ATT of the doubly robust A6 | 2,111.57 | 877.40 | 3,448.66 | 610.11 | 3,720.13 | 0 |
| R | b̂ of the doubly robust A6 | 74.27 | -834.33 | 1,042.93 | -1,024.79 | 1,220.19 | 0 |

Readings of the doubly robust A6 on R_P, beside R.

| region | failed | verdict at \$3,400 | R5 label | at \$1,350 | sign margin (\$) | at sign margin | effect in 95% CI | std diff | n used | below 1.96 | pre-trend gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R_P | 0 | agrees within delta | equivalence | agrees within delta | 1,740.83 | agrees within delta | yes | 0.22 | 2,000 | yes | pre-trend interval contains zero |
| R | 0 | agrees within delta | equivalence | agrees within delta | 2,037.30 | agrees within delta | yes | 0.13 | 2,000 | yes | pre-trend interval contains zero |
