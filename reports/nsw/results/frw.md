# The frozen statistics with fractional random weights (after G5, *exploratory*)

Written by `scripts/nsw_frw.py` (plan 6, Task 4), requirement 18 of `specs/nsw-benchmark.md`.
Every number here is *exploratory*. The analysis is logged in `DEVIATIONS.md` ("After G5", the row
dated 2026-12-08 on the FRW rerun), which was committed before the loads. No frozen value, verdict,
region file or earlier results file changes, and no new number gets a verdict. Every number names
its region: R, R_psid, R_L, R_P or R_P,psid. The PSID-1 placebo verdict on R_P,psid stays
withheld (R4): that region gets intervals and failed counts only, and its placebo and pre-trend
rows read "withheld (R4)".

- Command: `uv run python scripts/nsw_frw.py`, run from git HEAD `56a6abbd2bcf6f235363446255ac45d8fd07cde3`. The script and these results are committed on
  top of it.
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Outcome loads, purpose `post-G5 exploratory fractional-random-weight bootstrap (R18)`, in this order. Each wrote one `granted` row in
  `ACCESS_LOG.md`. One load serves several statistics. R_P and R_P,psid load no outcome.
  1. `treated, control, cps` through `nsw.load_outcomes`: R and the CPS men of R_L.
  2. `treated, control, psid` through `nsw.load_outcomes`: R_psid.
  3. `lalonde treated, lalonde control`: `nsw.log_access` wrote the row before
     `region_frames.read_lalonde_outcomes` read the two LaLonde files. R_L.
- The three rows, as logged:
  - `| 2026-12-08T22:48:48+00:00 | treated, control, cps | post-G5 exploratory fractional-random-weight bootstrap (R18) | granted | 56a6abb |`
  - `| 2026-12-08T22:48:48+00:00 | treated, control, psid | post-G5 exploratory fractional-random-weight bootstrap (R18) | granted | 56a6abb |`
  - `| 2026-12-08T22:48:48+00:00 | lalonde treated, lalonde control | post-G5 exploratory fractional-random-weight bootstrap (R18) | granted | 56a6abb |`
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
  - R_P: `region_placebo_cps.parquet` `481b4b574d786c77e30b35e164ee7a34abc208db02e7df64af1ddeb96044f2d1`
  - R_P,psid: `region_placebo_psid.parquet` `dc2b6cc92aa8f7991317b02c4d8f9ca53ae33bfe60449d8a2fe1802de80270d2`
- The FRW scheme (D5): replicate r uses child r of `np.random.SeedSequence(20261217)`
  `.spawn(2000)`. Each man gets an Exp(1) draw divided by the mean of the draws in his group
  (`treated`, `control` or `comparison`), the groups drawn in sorted key order. So every man keeps
  a strictly positive weight, the weights of each group have mean 1, and the group sizes stay
  fixed. A fit that raises one of `sampledef.FAILURES`, which includes `LinAlgError`, gives NaN
  for that fit and counts as a failed replicate. The other fits of that replicate stay.
  `simrun.ARM_FAILURES` and the frozen statistics are unchanged.
- The frozen scheme: `bootstrap.stratified_bootstrap`, 2,000 replicates, seed 20261209,
  groups from `realdata.bootstrap_groups`. The stored replicates are `boot_r_cps_step6.parquet`
  (R), `boot_r_psid.parquet` (R_psid), `boot_r_lalonde.parquet` (R_L) and `placebo_boot.parquet`
  (the placebo on R_P). The script ran the frozen bootstrap again on covariates for the statistics
  with no stored replicates: the pre-trend on R_P (`boot_frozen_R_P.parquet`) and the placebo and
  the pre-trend on R_P,psid (`boot_frozen_R_P_psid.parquet`).
- Intervals: percentile intervals at 90% and 95% over the finite replicates, for both schemes
  (`realdata.summarize_boot`).
- The agreement rule (D4, with D7): on R, R_P and R_L, for each endpoint, |FRW − frozen| ≤
  3·√(se_FRW² + se_frozen²), each se from 1,000 resamples of the finite replicate values, seed
  20261218. 88 checks in all. A failed row is a finding, printed and reported, and nothing is
  tuned.
- Source: Xu, Gotwalt, Hong, King and Meeker (2020), "Applications of the fractional-random-weight
  bootstrap", *The American Statistician* 74(4), 345–358, read in full as the authors' accepted
  manuscript (`specs/nsw-refrences.md`). Their weight vector is a uniform Dirichlet draw multiplied
  by n, which Exp(1) draws divided by their mean give (their eq. (3)). They state the scheme for
  data in which some resamples leave a parameter inestimable, such as logistic regression with
  rare events, because every unit keeps a positive weight in every replicate. They draw one weight
  vector over all units, and their intervals are bias-corrected percentile intervals. The
  normalization within each group, its use with the stratified groups and the plain percentile
  intervals are the project's adaptation, which the paper does not discuss.
- Replicates: `reports/nsw/results/boot_frw_<region>.parquet` (R_P,psid as `R_P_psid`), one row
  per replicate, in \$1,000s, with `fail_<fit>` and `linalg_<fit>` flags. The key-value metadata
  holds `point` (the FRW statistic at unit weights) and `frozen_point` (the frozen statistic on the
  full groups) as JSON. `point` leaves out the `linalg_` flags, which are 0 at unit weights, and
  `frozen_point` leaves out the `fingerprint` of the full groups.
- Units: the estimators work in \$1,000s. The tables print 1982 dollars, with cents.
- Labels: every point, interval and count of failed replicates is an *estimate*, and
  *exploratory*. The seeds, the replicate counts and k = 3 are *assumption*s. The digests and
  group sizes are *closed form*.
- Same population: within a region, the estimate, the benchmark and the bias come from one
  region and one replicate. The regions are set side by side and are never combined.
- G10: an estimate with more than 20 failed replicates gets no reading. This file gives
  no reading on any region. The failed counts print beside each interval.

## Checks before any file was written (*exploratory*)

All five asserts of plan 6, Task 4 Step 4 passed before any file was written. The differences are in \$1,000s and are *closed form* checks of the code.

1. Unit weights: every key of the FRW statistic equals the frozen statistic on the full groups (`realdata.arm_stat`, `placebo_stat`, `pretrend_stat`, `sampledef.a2_a6_stat`) within 1e-10. Largest difference: R 0, R_psid 0, R_L 0, R_P 2.2e-16, R_P,psid 0.
2. Count weights: replicates 0 to 9 of the frozen scheme were drawn again (`stratified_bootstrap`, seed 20261209). On R, 10 of 10 fingerprints equal the stored `fingerprint`. At the count weights of each draw the FRW statistic gives the stored values (`boot_r_cps_step6.parquet` on R, `placebo_boot.parquet` on R_P) within 1e-08, and `att_A3` and `b_A3` within 1e-06 (D8). A3's dropped terms are the frozen arm's on 10 of 10 draws, and their counts the stored `a3_dropped` (D8). Largest difference per fit: On R: bench 1.8e-15, bench_adj 4e-15, A0 2.7e-15, A1 8.8e-14, A2 1.3e-09, A3 2.6e-08, A4 5.7e-10, A6 1.7e-09, a3_dropped 0. On R_P: A2 2.3e-09, exp_p 6.7e-16.
3. Records: the frozen replicates regenerated on covariates reproduce `pretrend.md:20`, `psid.md:155`, `psid.md:156`, `psid.md:176` at the printed digits.
4. The access log kept its old bytes and gained exactly the three `granted` rows of the header.
5. Every `data/processed/nsw/*.parquet` (8 files) kept its SHA-256.

Run time of the 2,000 replicates (FRW, and frozen where regenerated): R 58 s, R_psid 30 s, R_L 53 s, R_P 75 s, R_P,psid 24 s.

## R: CPS-SSA-1, the frozen bootstrap arms and the benchmark (*exploratory*)

*estimate*, in dollars of RE78. Frozen: `boot_r_cps_step6.parquet`, 2,000 stratified replicates, seed 20261209. FRW: `boot_frw_R.parquet`, 2,000 replicates, seed 20261217. `point` is the frozen statistic on the full groups. The FRW statistic at unit weights equals it within 1e-10 (assert 1). `failed` counts the replicates with no value (NaN). `FRW LinAlgError` counts the FRW replicates in which that fit raised `LinAlgError`. Each of them is also a failed replicate. `n/a` marks a quantity that is not a fit.

| quantity | point (\$) | frozen 90% (\$) | frozen 95% (\$) | frozen failed | FRW 90% (\$) | FRW 95% (\$) | FRW failed | FRW LinAlgError |
|---|---|---|---|---|---|---|---|---|
| `bench`, benchmark: treated mean minus control mean | 2,037.30 | 816.06 to 3,433.38 | 593.49 to 3,623.54 | 0 | 819.35 to 3,271.02 | 535.86 to 3,587.76 | 0 | n/a |
| `bench_adj`, adjusted benchmark `bench_adj` (plan 2, G9 check) | 1,991.30 | 710.89 to 3,373.80 | 492.57 to 3,690.96 | 0 | 781.93 to 3,182.45 | 538.34 to 3,474.25 | 0 | n/a |
| `att_A0`, ATT of A0 | -1,978.44 | -3,086.54 to -763.83 | -3,279.45 to -543.57 | 0 | -3,046.17 to -813.59 | -3,200.58 to -551.69 | 0 | 0 |
| `b_A0`, b̂ of A0 | -4,015.74 | -4,693.25 to -3,347.20 | -4,814.43 to -3,143.10 | 0 | -4,684.87 to -3,308.75 | -4,811.73 to -3,156.83 | 0 | 0 |
| `att_A1`, ATT of A1 | 1,300.19 | 83.95 to 2,533.58 | -108.99 to 2,806.56 | 0 | 166.39 to 2,566.45 | -72.80 to 2,882.85 | 0 | 0 |
| `b_A1`, b̂ of A1 | -737.11 | -1,538.66 to 83.21 | -1,687.18 to 263.05 | 0 | -1,564.69 to 124.87 | -1,709.54 to 299.65 | 0 | 0 |
| `att_A2`, ATT of A2 | 1,925.43 | 654.98 to 3,340.31 | 370.92 to 3,552.70 | 0 | 736.80 to 3,296.10 | 489.80 to 3,588.68 | 0 | 0 |
| `b_A2`, b̂ of A2 | -111.87 | -1,071.43 to 898.62 | -1,259.45 to 1,050.10 | 0 | -1,035.43 to 860.55 | -1,194.42 to 1,035.74 | 0 | 0 |
| `att_A3`, ATT of A3 | 1,654.02 | 434.08 to 2,947.02 | 173.13 to 3,215.23 | 0 | 508.32 to 2,952.08 | 234.05 to 3,254.30 | 0 | 0 |
| `b_A3`, b̂ of A3 | -383.28 | -1,280.40 to 537.61 | -1,467.39 to 730.79 | 0 | -1,254.71 to 559.85 | -1,447.68 to 706.58 | 0 | 0 |
| `att_A4`, ATT of A4 | 1,665.18 | 400.49 to 3,026.08 | 136.61 to 3,231.21 | 0 | 469.32 to 3,004.58 | 187.09 to 3,305.67 | 0 | 0 |
| `b_A4`, b̂ of A4 | -372.12 | -1,353.53 to 617.03 | -1,587.30 to 807.15 | 0 | -1,341.35 to 626.26 | -1,536.78 to 758.74 | 0 | 0 |
| `att_A6`, ATT of A6 | 2,230.17 | 983.98 to 3,575.38 | 705.35 to 3,823.81 | 0 | 1,005.22 to 3,529.95 | 782.33 to 3,864.28 | 0 | 0 |
| `b_A6`, b̂ of A6 | 192.88 | -722.13 to 1,154.40 | -899.96 to 1,305.14 | 0 | -738.09 to 1,147.81 | -933.63 to 1,311.95 | 0 | 0 |

A3 dropped terms per replicate on R, mean (*exploratory*): frozen 0.000, FRW 0.000. A3 drops a term, in `calibrate.FALLBACK_ORDER`, when its balance problem has no solution.

## R_psid: PSID-1, the frozen bootstrap arms and the benchmark (*exploratory*)

*estimate*, in dollars of RE78. Frozen: `boot_r_psid.parquet`, 2,000 stratified replicates, seed 20261209. FRW: `boot_frw_R_psid.parquet`, 2,000 replicates, seed 20261217. `point` is the frozen statistic on the full groups. The FRW statistic at unit weights equals it within 1e-10 (assert 1). `failed` counts the replicates with no value (NaN). `FRW LinAlgError` counts the FRW replicates in which that fit raised `LinAlgError`. Each of them is also a failed replicate. `n/a` marks a quantity that is not a fit.

| quantity | point (\$) | frozen 90% (\$) | frozen 95% (\$) | frozen failed | FRW 90% (\$) | FRW 95% (\$) | FRW failed | FRW LinAlgError |
|---|---|---|---|---|---|---|---|---|
| `bench`, benchmark: treated mean minus control mean | 128.37 | -1,616.25 to 2,010.52 | -2,014.28 to 2,352.77 | 0 | -1,642.65 to 1,888.87 | -1,930.23 to 2,225.20 | 0 | n/a |
| `bench_adj`, adjusted benchmark `bench_adj` (plan 2, G9 check) | 11.93 | -1,989.09 to 1,753.25 | -2,383.10 to 2,233.58 | 0 | -1,809.82 to 1,565.42 | -2,158.42 to 1,841.06 | 0 | n/a |
| `att_A0`, ATT of A0 | -7,849.23 | -9,352.61 to -6,274.37 | -9,672.35 to -5,942.90 | 0 | -9,267.72 to -6,253.95 | -9,545.08 to -5,927.35 | 0 | 0 |
| `b_A0`, b̂ of A0 | -7,977.60 | -9,296.48 to -6,656.77 | -9,577.46 to -6,324.10 | 0 | -9,289.19 to -6,462.56 | -9,501.53 to -6,199.23 | 0 | 0 |
| `att_A1`, ATT of A1 | -1,723.60 | -3,489.13 to 272.81 | -3,825.39 to 611.39 | 0 | -3,402.14 to 142.35 | -3,772.69 to 451.61 | 0 | 0 |
| `b_A1`, b̂ of A1 | -1,851.96 | -3,523.92 to 53.78 | -3,922.55 to 424.61 | 0 | -3,494.41 to 205.04 | -3,844.53 to 523.38 | 0 | 0 |
| `att_A2`, ATT of A2 | -847.71 | -2,868.32 to 1,013.90 | -3,248.31 to 1,390.55 | 3 | -3,337.02 to 982.78 | -4,274.55 to 1,359.24 | 0 | 0 |
| `b_A2`, b̂ of A2 | -976.08 | -3,136.72 to 1,033.64 | -3,560.29 to 1,381.84 | 3 | -3,400.24 to 1,078.48 | -4,231.59 to 1,398.36 | 0 | 0 |
| `att_A3`, ATT of A3 | -1,739.68 | -3,513.37 to 119.59 | -3,944.74 to 411.01 | 0 | -3,625.11 to 74.07 | -3,945.69 to 367.11 | 0 | 0 |
| `b_A3`, b̂ of A3 | -1,868.05 | -3,761.11 to 75.11 | -4,197.28 to 445.16 | 0 | -3,634.24 to 181.77 | -3,971.26 to 514.55 | 0 | 0 |
| `att_A4`, ATT of A4 | -1,368.62 | -3,413.96 to 501.85 | -3,789.44 to 859.78 | 3 | -3,802.08 to 410.35 | -4,379.41 to 813.96 | 0 | 0 |
| `b_A4`, b̂ of A4 | -1,496.98 | -3,636.75 to 405.48 | -4,055.80 to 775.63 | 3 | -3,728.34 to 452.81 | -4,485.96 to 847.27 | 0 | 0 |
| `att_A6`, ATT of A6 | 394.86 | -1,261.75 to 2,127.14 | -1,491.77 to 2,387.75 | 3 | -1,148.74 to 2,078.59 | -1,447.20 to 2,388.17 | 0 | 0 |
| `b_A6`, b̂ of A6 | 266.49 | -1,467.90 to 1,990.03 | -1,793.76 to 2,324.49 | 3 | -1,286.99 to 2,119.67 | -1,661.11 to 2,433.31 | 0 | 0 |

A3 dropped terms per replicate on R_psid, mean (*exploratory*): frozen 0.000, FRW 0.000. A3 drops a term, in `calibrate.FALLBACK_ORDER`, when its balance problem has no solution.

## R_L: LaLonde's full male sample with CPS-SSA-1, A2, A6 and the benchmark (*exploratory*)

*estimate*, in dollars of RE78. Frozen: `boot_r_lalonde.parquet`, 2,000 stratified replicates, seed 20261209. FRW: `boot_frw_R_L.parquet`, 2,000 replicates, seed 20261217. `point` is the frozen statistic on the full groups. The FRW statistic at unit weights equals it within 1e-10 (assert 1). `failed` counts the replicates with no value (NaN). `FRW LinAlgError` counts the FRW replicates in which that fit raised `LinAlgError`. Each of them is also a failed replicate. `n/a` marks a quantity that is not a fit.

| quantity | point (\$) | frozen 90% (\$) | frozen 95% (\$) | frozen failed | FRW 90% (\$) | FRW 95% (\$) | FRW failed | FRW LinAlgError |
|---|---|---|---|---|---|---|---|---|
| `bench`, benchmark: treated mean minus control mean | 1,003.61 | 177.70 to 1,871.54 | 4.76 to 2,069.87 | 0 | 148.94 to 1,857.24 | 14.72 to 2,033.20 | 0 | n/a |
| `att_A2`, ATT of A2 | -420.91 | -1,351.16 to 506.92 | -1,531.26 to 702.00 | 0 | -1,331.53 to 515.96 | -1,529.76 to 731.67 | 0 | 0 |
| `b_A2`, b̂ of A2 | -1,424.52 | -2,192.23 to -636.78 | -2,320.27 to -459.15 | 0 | -2,226.23 to -675.95 | -2,380.27 to -510.35 | 0 | 0 |
| `att_A6`, ATT of A6 | 565.65 | -402.83 to 1,505.37 | -547.97 to 1,698.48 | 0 | -379.66 to 1,560.66 | -592.42 to 1,744.93 | 0 | 0 |
| `b_A6`, b̂ of A6 | -437.96 | -1,224.89 to 423.63 | -1,396.29 to 534.99 | 0 | -1,266.94 to 355.39 | -1,423.52 to 464.35 | 0 | 0 |

## R_P: the CPS-SSA-1 placebo region, the placebo and the pre-trend contrast (*exploratory*)

*estimate*, in dollars of RE75 (the placebo and the experimental contrast) and of RE75 − RE74 (the pre-trend). Frozen: `placebo_boot.parquet` and `boot_frozen_R_P.parquet` (regenerated on covariates), 2,000 stratified replicates, seed 20261209. FRW: `boot_frw_R_P.parquet`, 2,000 replicates, seed 20261217. `point` is the frozen statistic on the full groups. The FRW statistic at unit weights equals it within 1e-10 (assert 1). `failed` counts the replicates with no value (NaN). `FRW LinAlgError` counts the FRW replicates in which that fit raised `LinAlgError`. Each of them is also a failed replicate. `n/a` marks a quantity that is not a fit.

| quantity | point (\$) | frozen 90% (\$) | frozen 95% (\$) | frozen failed | FRW 90% (\$) | FRW 95% (\$) | FRW failed | FRW LinAlgError |
|---|---|---|---|---|---|---|---|---|
| `delta_p`, A2 placebo contrast (RE75) | -1,379.04 | -2,166.22 to -686.96 | -2,334.30 to -562.66 | 0 | -2,163.86 to -738.39 | -2,358.31 to -636.22 | 0 | 0 |
| `exp_p`, experimental contrast (RE75) | 227.92 | -348.04 to 807.07 | -481.60 to 915.25 | 0 | -364.70 to 829.86 | -466.19 to 933.69 | 0 | n/a |
| `pretrend`, A2 pre-trend contrast (RE75 − RE74) | -464.58 | -1,074.17 to 159.33 | -1,184.03 to 260.78 | 0 | -1,101.68 to 132.90 | -1,297.58 to 236.77 | 0 | 0 |

## R_P,psid: the PSID-1 placebo region, the placebo and the pre-trend contrast (*exploratory*)

*estimate*, in dollars of RE75 (the placebo and the experimental contrast) and of RE75 − RE74 (the pre-trend). Frozen: `boot_frozen_R_P_psid.parquet` (regenerated on covariates), 2,000 stratified replicates, seed 20261209. FRW: `boot_frw_R_P_psid.parquet`, 2,000 replicates, seed 20261217. `point` is the frozen statistic on the full groups. The FRW statistic at unit weights equals it within 1e-10 (assert 1). `failed` counts the replicates with no value (NaN). `FRW LinAlgError` counts the FRW replicates in which that fit raised `LinAlgError`. Each of them is also a failed replicate. `n/a` marks a quantity that is not a fit.

| quantity | point (\$) | frozen 90% (\$) | frozen 95% (\$) | frozen failed | FRW 90% (\$) | FRW 95% (\$) | FRW failed | FRW LinAlgError | verdict |
|---|---|---|---|---|---|---|---|---|---|
| `delta_p`, A2 placebo contrast (RE75) | -2,761.59 | -3,917.60 to -1,585.22 | -4,216.35 to -1,431.20 | 44 | -3,821.87 to -1,660.06 | -4,061.73 to -1,425.82 | 0 | 0 | withheld (R4) |
| `exp_p`, experimental contrast (RE75) | -388.04 | -1,522.15 to 832.60 | -1,773.31 to 1,139.60 | 0 | -1,533.55 to 813.91 | -1,757.06 to 1,103.39 | 0 | n/a | n/a |
| `pretrend`, A2 pre-trend contrast (RE75 − RE74) | -2,008.14 | -3,227.95 to -818.62 | -3,458.38 to -604.30 | 44 | -3,205.70 to -870.96 | -3,429.39 to -649.06 | 0 | 0 | withheld (R4) |

G10 (plan 2): more than 20 failed replicates on R_P,psid, `delta_p`: 44 under the frozen scheme, `pretrend`: 44 under the frozen scheme. A reading of these estimates would be withheld, and this file gives no reading.

R4: the PSID-1 placebo verdict stays withheld. R_P,psid gets intervals and failed counts only. No row here gets a verdict label, though the placebo now has an FRW interval.

## Agreement of the FRW and frozen intervals on CPS-SSA-1 (D4, *exploratory*)

The rule (D4): for each endpoint of the percentile interval at 90% and at 95%, |FRW − frozen| ≤ 3·√(se_FRW² + se_frozen²). Each se is the SD (ddof 1) of that endpoint over 1,000 resamples, with replacement, of the finite replicate values, seed 20261218 (`frw.agreement`). It runs on R, R_P and R_L, the CPS-SSA-1 regions: every `att_` and `b_` column, `bench` and `bench_adj` on R (14), `delta_p`, `exp_p` and `pretrend` on R_P (3), and `att_A2`, `att_A6`, `b_A2`, `b_A6` and `bench` on R_L (5). That is 88 checks: 22 columns, 2 levels and 2 endpoints. At k = 3 one or more may fail by chance alone (D7). A row holds when both its endpoints hold. `gap` is |FRW − frozen| and `tol` the bound, at each end. Each region is checked on its own replicates. *estimate*, dollars.

86 of 88 endpoint checks hold. 2 of 44 rows fail. Each is a finding, reported to Lowell (D7): R `bench` at 90%, R `bench_adj` at 90%. Nothing was tuned.

| region | quantity | level | frozen (\$) | FRW (\$) | gap lo (\$) | tol lo (\$) | gap hi (\$) | tol hi (\$) | within tolerance |
|---|---|---|---|---|---|---|---|---|---|
| R | `bench` | 90% | 816.06 to 3,433.38 | 819.35 to 3,271.02 | 3.29 | 133.07 | 162.36 | 147.57 | no (a finding, D7) |
| R | `bench` | 95% | 593.49 to 3,623.54 | 535.86 to 3,587.76 | 57.63 | 212.73 | 35.78 | 247.28 | yes |
| R | `bench_adj` | 90% | 710.89 to 3,373.80 | 781.93 to 3,182.45 | 71.04 | 123.17 | 191.35 | 178.28 | no (a finding, D7) |
| R | `bench_adj` | 95% | 492.57 to 3,690.96 | 538.34 to 3,474.25 | 45.77 | 218.86 | 216.71 | 228.75 | yes |
| R | `att_A0` | 90% | -3,086.54 to -763.83 | -3,046.17 to -813.59 | 40.37 | 130.88 | 49.76 | 171.89 | yes |
| R | `att_A0` | 95% | -3,279.45 to -543.57 | -3,200.58 to -551.69 | 78.88 | 134.84 | 8.11 | 226.62 | yes |
| R | `b_A0` | 90% | -4,693.25 to -3,347.20 | -4,684.87 to -3,308.75 | 8.38 | 75.87 | 38.45 | 103.26 | yes |
| R | `b_A0` | 95% | -4,814.43 to -3,143.10 | -4,811.73 to -3,156.83 | 2.70 | 82.38 | 13.73 | 172.26 | yes |
| R | `att_A1` | 90% | 83.95 to 2,533.58 | 166.39 to 2,566.45 | 82.44 | 168.77 | 32.87 | 188.57 | yes |
| R | `att_A1` | 95% | -108.99 to 2,806.56 | -72.80 to 2,882.85 | 36.20 | 135.77 | 76.29 | 263.05 | yes |
| R | `b_A1` | 90% | -1,538.66 to 83.21 | -1,564.69 to 124.87 | 26.02 | 87.17 | 41.67 | 98.90 | yes |
| R | `b_A1` | 95% | -1,687.18 to 263.05 | -1,709.54 to 299.65 | 22.36 | 129.79 | 36.60 | 143.74 | yes |
| R | `att_A2` | 90% | 654.98 to 3,340.31 | 736.80 to 3,296.10 | 81.82 | 140.07 | 44.22 | 183.07 | yes |
| R | `att_A2` | 95% | 370.92 to 3,552.70 | 489.80 to 3,588.68 | 118.88 | 205.09 | 35.98 | 220.98 | yes |
| R | `b_A2` | 90% | -1,071.43 to 898.62 | -1,035.43 to 860.55 | 36.00 | 112.46 | 38.06 | 91.03 | yes |
| R | `b_A2` | 95% | -1,259.45 to 1,050.10 | -1,194.42 to 1,035.74 | 65.02 | 155.78 | 14.36 | 156.24 | yes |
| R | `att_A3` | 90% | 434.08 to 2,947.02 | 508.32 to 2,952.08 | 74.24 | 121.69 | 5.06 | 169.40 | yes |
| R | `att_A3` | 95% | 173.13 to 3,215.23 | 234.05 to 3,254.30 | 60.92 | 203.63 | 39.07 | 202.79 | yes |
| R | `b_A3` | 90% | -1,280.40 to 537.61 | -1,254.71 to 559.85 | 25.69 | 116.63 | 22.24 | 98.75 | yes |
| R | `b_A3` | 95% | -1,467.39 to 730.79 | -1,447.68 to 706.58 | 19.71 | 144.80 | 24.21 | 147.04 | yes |
| R | `att_A4` | 90% | 400.49 to 3,026.08 | 469.32 to 3,004.58 | 68.83 | 157.03 | 21.50 | 177.58 | yes |
| R | `att_A4` | 95% | 136.61 to 3,231.21 | 187.09 to 3,305.67 | 50.49 | 186.09 | 74.46 | 209.67 | yes |
| R | `b_A4` | 90% | -1,353.53 to 617.03 | -1,341.35 to 626.26 | 12.18 | 135.88 | 9.23 | 104.45 | yes |
| R | `b_A4` | 95% | -1,587.30 to 807.15 | -1,536.78 to 758.74 | 50.52 | 148.60 | 48.41 | 185.80 | yes |
| R | `att_A6` | 90% | 983.98 to 3,575.38 | 1,005.22 to 3,529.95 | 21.25 | 165.46 | 45.42 | 175.47 | yes |
| R | `att_A6` | 95% | 705.35 to 3,823.81 | 782.33 to 3,864.28 | 76.98 | 254.76 | 40.47 | 219.63 | yes |
| R | `b_A6` | 90% | -722.13 to 1,154.40 | -738.09 to 1,147.81 | 15.96 | 105.47 | 6.59 | 114.82 | yes |
| R | `b_A6` | 95% | -899.96 to 1,305.14 | -933.63 to 1,311.95 | 33.67 | 181.47 | 6.81 | 163.23 | yes |
| R_P | `delta_p` | 90% | -2,166.22 to -686.96 | -2,163.86 to -738.39 | 2.36 | 112.11 | 51.43 | 74.25 | yes |
| R_P | `delta_p` | 95% | -2,334.30 to -562.66 | -2,358.31 to -636.22 | 24.02 | 144.05 | 73.56 | 100.81 | yes |
| R_P | `exp_p` | 90% | -348.04 to 807.07 | -364.70 to 829.86 | 16.66 | 70.74 | 22.78 | 70.26 | yes |
| R_P | `exp_p` | 95% | -481.60 to 915.25 | -466.19 to 933.69 | 15.40 | 108.80 | 18.44 | 114.46 | yes |
| R_P | `pretrend` | 90% | -1,074.17 to 159.33 | -1,101.68 to 132.90 | 27.51 | 95.61 | 26.43 | 75.27 | yes |
| R_P | `pretrend` | 95% | -1,184.03 to 260.78 | -1,297.58 to 236.77 | 113.55 | 121.45 | 24.01 | 78.28 | yes |
| R_L | `bench` | 90% | 177.70 to 1,871.54 | 148.94 to 1,857.24 | 28.76 | 89.23 | 14.30 | 126.38 | yes |
| R_L | `bench` | 95% | 4.76 to 2,069.87 | 14.72 to 2,033.20 | 9.97 | 114.38 | 36.67 | 123.97 | yes |
| R_L | `att_A2` | 90% | -1,351.16 to 506.92 | -1,331.53 to 515.96 | 19.63 | 114.42 | 9.04 | 138.13 | yes |
| R_L | `att_A2` | 95% | -1,531.26 to 702.00 | -1,529.76 to 731.67 | 1.50 | 150.80 | 29.67 | 140.57 | yes |
| R_L | `b_A2` | 90% | -2,192.23 to -636.78 | -2,226.23 to -675.95 | 34.00 | 100.97 | 39.18 | 121.23 | yes |
| R_L | `b_A2` | 95% | -2,320.27 to -459.15 | -2,380.27 to -510.35 | 60.00 | 151.24 | 51.20 | 131.50 | yes |
| R_L | `att_A6` | 90% | -402.83 to 1,505.37 | -379.66 to 1,560.66 | 23.17 | 117.15 | 55.29 | 118.11 | yes |
| R_L | `att_A6` | 95% | -547.97 to 1,698.48 | -592.42 to 1,744.93 | 44.45 | 140.33 | 46.44 | 167.98 | yes |
| R_L | `b_A6` | 90% | -1,224.89 to 423.63 | -1,266.94 to 355.39 | 42.05 | 96.04 | 68.24 | 112.88 | yes |
| R_L | `b_A6` | 95% | -1,396.29 to 534.99 | -1,423.52 to 464.35 | 27.24 | 149.57 | 70.64 | 116.79 | yes |

## A1 and `LinAlgError` under both schemes (*exploratory*)

A1 and `LinAlgError` (*exploratory*): under the FRW scheme no A1 fit raised `LinAlgError`, in the 2,000 replicates on R or the 2,000 on R_psid. Under the frozen scheme no A1 fit raised it either. `realdata.arm_stat` catches only `simrun.ARM_FAILURES`, which leaves out `LinAlgError`, so such a fit would have stopped the frozen run. The stored replicates hold all 2,000 on R and on R_psid, with `fail_A1` = 0 on R and 0 on R_psid. `simrun.ARM_FAILURES` is unchanged.
