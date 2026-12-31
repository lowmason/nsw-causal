# R21 second region on the offset-corrected odds scale (after G5, *exploratory*)

Written by `scripts/nsw_odds_region_run.py` (plan 7, Stage 5). Every number and label here is
*exploratory*, and every row names its region: R_O (CPS-SSA-1), R_O,psid (PSID-1), R_O,P and
R_O,P,psid (their placebo regions). No frozen value, verdict, region file or earlier results file
changes.
Edited by hand on 2026-12-31 (plan 9): *confirm* removed after the source was read. No number changed.

- Command: `uv run python scripts/nsw_odds_region_run.py`, run from git HEAD (branch commit)
  `225b06b4813a495e4419799b97898baee45353cf`.
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Pick: density ratio r* = 85.083, logged in `reports/nsw/DEVIATIONS.md` ("After G5", the R21 row
  dated 2026-12-09) and committed before any outcome load: c = 0.70305 for CPS-SSA-1, c = 0.93829 for PSID-1 (*closed form*).
- Seeds: the regions were built with BART seeds 20261207 (defines the region) and
  20261208 (stability refit) by `scripts/nsw_odds_region.py build`. Bootstrap:
  2,000 stratified replicates, seed 20261209, groups `treated`, `control` and `comparison`.
  The seeds and the replicate count are *assumption*s.
- Region files (SHA-256 checked against `region_frames.REGIONS`, *closed form*), with the
  retained group sizes:
  - R_O: `region_odds_cps.parquet` `c4b3fd613b0938277427201945b86ee0d4ea64071554cb2a0a7be09c21f6a4b8`, treated 110, control 133, comparison 3,979
  - R_O,psid: `region_odds_psid.parquet` `59331f4bd14ebd8575c243392e19f8b894143c25faec52071239af1fc8d2c4bc`, treated 104, control 121, comparison 857
  - R_O,P: `region_odds_placebo_cps.parquet` `6f1c4e8de07c26bf75929841e8740a25ec0a41b4f8f8e837dde4392a71ddb39f`, treated 109, control 134, comparison 6,547
  - R_O,P,psid: `region_odds_placebo_psid.parquet` `ae96c60084945b581a0db599dc0788ebc50bf02feca7d469122ce61337a4d3bd`, treated 106, control 127, comparison 1,051
- Outcome loads, one per main region, each through `realdata.outcomes_thousands` with `allow_control=True`. Each wrote one `granted` row in `ACCESS_LOG.md`:
  - `| 2026-12-13T20:48:11+00:00 | treated, control, cps | After G5 R21 second region R_O | granted | 225b06b |`
  - `| 2026-12-13T20:49:19+00:00 | treated, control, psid | After G5 R21 second region R_O,psid | granted | 225b06b |`
- Units: the estimators work in \$1,000s. The tables print 1982 dollars.
- Labels: every point, interval, verdict and reading is an *estimate*, and *exploratory*.
  δ = \$3,400 and δ_P = \$1,000 are frozen
  *assumption*s. The digests are *closed form*. The sizes are *estimate*s.
  (Corrected by hand on 2026-12-31, plan 9: the run wrote *closed form* for the sizes too.)
- Same population (R2): each bias contrast uses the estimate, the benchmark and the bias of one
  region and one replicate. The placebo uses its own placebo region, whose benchmark is its own.
  The regions are set side by side and never combined.
- G10 (plan 2; plan 7, D2): a verdict, and every reading of it, is withheld when its estimate
  fails in more than 20 replicates. This holds on every new region, the PSID-1 placebo
  included.
- The net-of-transfer margin of \$1,350 is half of LaLonde's \$2,700 cost with wages treated
  as a transfer (LaLonde 1986, note 6, page 605). The sign-preserving margin is the size of the
  benchmark point estimate on the same region.
- The standardized difference is the bias point over the standard deviation of its joint
  replicates (ddof 1, finite draws only). It adapts the RCT-DUPLICATE measure: the bias and the
  benchmark share the treated men, so the two estimates are not independent and the measure is
  an adaptation, not the authors' test.
- The correspondence labels (R5) name Steiner and Wong's four outcomes: "agrees within delta" is
  equivalence, "inconsistent" is difference, "inconsistent, agrees within delta" is trivial
  difference, and "inconclusive" is indeterminacy.
- Bracketing (R10) is suggestive only. Ding and Li (2019) give the bracketing result, but their
  two testable conditions (Condition 1, stationarity, and Condition 2, stochastic monotonicity;
  pages 609-610) were not checked here, and the intervals overlap widely.

## Checks before the file was written (*exploratory*)

All passed: the pick gate on the committed `reports/nsw/DEVIATIONS.md`; the group sizes of the six frames (four regions) equal `REGIONS`; `ACCESS_LOG.md` kept its old bytes and gained exactly the two `granted` rows above; every `data/processed/nsw/*.parquet` kept its SHA-256. Run time per main region: R_O 87 s, R_O,psid 21 s.

## The regions and the frozen match (*exploratory*)

`same as frozen` compares `sample, row, kept, reason` with the frozen region of the same sample and kind (`odds_region.same_as_frozen`, *closed form*). When a main region is the frozen one, its A2 b̂ is compared with the frozen point and stored replicates within 1e-10.

| region | file | frozen region | frozen file | same as frozen | A2 b̂ equals the frozen within 1e-10 |
|---|---|---|---|---|---|
| R_O | `region_odds_cps.parquet` | R | `region_cps.parquet` | no | n/a: not the same region |
| R_O,psid | `region_odds_psid.parquet` | R_psid | `region_psid.parquet` | no | n/a: not the same region |
| R_O,P | `region_odds_placebo_cps.parquet` | R_P | `region_placebo_cps.parquet` | no | n/a: placebo region |
| R_O,P,psid | `region_odds_placebo_psid.parquet` | R_P,psid | `region_placebo_psid.parquet` | no | n/a: placebo region |

- R_O is not the frozen region R.
- R_O,psid is not the frozen region R_psid.
- R_O,P is not the frozen region R_P.
- R_O,P,psid is not the frozen region R_P,psid.

## Estimates and bias on R_O and R_O,psid (*exploratory*)

The frozen arms A2 and A6 and the benchmark on each main region (*estimate*). Each b̂ is the arm's ATT minus the benchmark in the same replicate. `point` is the statistic on the full groups. The intervals are percentile intervals, and `failed` counts the replicates in which the fit raised.

| region | quantity | point (\$) | lo90 (\$) | hi90 (\$) | lo95 (\$) | hi95 (\$) | failed |
|---|---|---|---|---|---|---|---|
| R_O | benchmark: treated mean minus control mean | 1,092 | -224 | 2,356 | -491 | 2,582 | 0 |
| R_O | ATT of A2 | 617 | -492 | 1,799 | -695 | 2,038 | 4 |
| R_O | b̂ of A2 (A2 minus the benchmark) | -474 | -1,473 | 690 | -1,690 | 916 | 4 |
| R_O | ATT of A6 | 1,016 | -129 | 2,149 | -354 | 2,350 | 4 |
| R_O | b̂ of A6 (A6 minus the benchmark) | -76 | -1,104 | 1,052 | -1,356 | 1,253 | 4 |
| R_O,psid | benchmark: treated mean minus control mean | 1,347 | -92 | 2,841 | -326 | 3,075 | 0 |
| R_O,psid | ATT of A2 | 1,990 | -81 | 3,816 | -478 | 4,083 | 4 |
| R_O,psid | b̂ of A2 (A2 minus the benchmark) | 642 | -1,282 | 2,391 | -1,760 | 2,627 | 4 |
| R_O,psid | ATT of A6 | 2,778 | 1,222 | 4,425 | 982 | 4,708 | 4 |
| R_O,psid | b̂ of A6 (A6 minus the benchmark) | 1,431 | -33 | 3,003 | -273 | 3,348 | 4 |

## R5 and R6: the frozen verdict, the correspondence labels and the readings (*exploratory*)

The frozen verdict at δ = \$3,400 (spec §8.2) and, beside it, R5's correspondence label and R6's three readings: the verdict at the net-of-transfer margin \$1,350, the verdict at the sign-preserving margin, and the two RCT-DUPLICATE measures: the ATT inside the benchmark's 95% interval, and the adapted standardized difference below 1.96 in size. The standardized difference is an adaptation because the bias and the benchmark share the treated men. The frozen verdicts of R and R_psid stay as recorded.

| region | arm | failed | frozen verdict at \$3,400 | R5 label | at \$1,350 | sign margin (\$) | at sign margin | effect in 95% CI | std diff | below 1.96 |
|---|---|---|---|---|---|---|---|---|---|---|
| R_O | A2 | 4 | agrees within delta | equivalence | inconclusive | 1,092 | inconclusive | yes | -0.71 | yes |
| R_O | A6 | 4 | agrees within delta | equivalence | agrees within delta | 1,092 | inconclusive | yes | -0.11 | yes |
| R_O,psid | A2 | 4 | agrees within delta | equivalence | inconclusive | 1,347 | inconclusive | yes | 0.57 | yes |
| R_O,psid | A6 | 4 | agrees within delta | equivalence | inconclusive | 1,347 | inconclusive | yes | 1.55 | yes |

## R10: bracketing (*exploratory*)

Whether the benchmark lies between the A2 and A6 effect estimates, endpoints included. The reading is suggestive only: Ding and Li's Conditions 1 and 2 (stationarity and stochastic monotonicity; pages 609-610) were not checked here, and the intervals overlap widely.

| region | benchmark (\$) | A2 (\$) | A6 (\$) | benchmark between |
|---|---|---|---|---|
| R_O | 1,092 | 617 | 1,016 | no |
| R_O,psid | 1,347 | 1,990 | 2,778 | no |

- R_O: the benchmark does not lie between the A2 and the A6 effect estimates (*estimate*, *exploratory*).
- R_O,psid: the benchmark does not lie between the A2 and the A6 effect estimates (*estimate*, *exploratory*).

## R11: the pre-trend gate on A6 (*exploratory*)

The pre-trend contrast is the treated mean of RE75 − RE74 minus its A2-weighted comparison mean, with weights on phi_D without the RE74 terms (`realdata.pretrend_stat`). It reads no outcome. When its 90% interval excludes zero, the A6 verdict is marked "not supported by the pre-trend" (R11). The contrast of each main region is computed on its placebo region (`computed on`), as the frozen check ran on R_P and R_P,psid (freeze §4): the placebo region was built without re75, which is part of the pre-trend outcome, and the main region's membership model uses it (*exploratory*). A failed count above the G10 limit prints beside the gate.

| region | computed on | pre-trend (\$) | 90% interval (\$) | failed | A6 frozen verdict | pre-trend gate |
|---|---|---|---|---|---|---|
| R_O | R_O,P | -1,032 | [-1,837, -277] | 0 | agrees within delta | not supported by the pre-trend |
| R_O,psid | R_O,P,psid | -1,055 | [-2,008, -156] | 3 | agrees within delta | not supported by the pre-trend |

## R7: the placebo on R_O,P and R_O,P,psid (*exploratory*)

The placebo on each new placebo region (freeze §4): RE75 as the outcome, A2 weights on phi_D, no outcome read. The frozen rule gives "pass", "material discrepancy" or "inconclusive" at δ_P = \$1,000. R7 reads the interval a second time: a 90% interval that excludes zero and is not inside ±δ_P is a detected difference. G10 applies on both regions, the PSID-1 placebo included (plan 7, D2).

| region | placebo δ_P (\$) | 90% interval (\$) | failed | frozen rule | R7 second reading |
|---|---|---|---|---|---|
| R_O,P | -1,655 | [-2,385, -985] | 0 | inconclusive | detected difference |
| R_O,P,psid | -1,570 | [-3,054, -289] | 3 | inconclusive | detected difference |

## R8 and R9: sensitivity, the lower bound and the fine-grid check (*exploratory*)

Λ is the marginal-sensitivity-model bound on the odds ratio between the odds the A2 model gives and the true comparison-man odds. Λ* is the smallest Λ whose sensitivity interval for the ATT contains zero (*estimate*). Λ_b is the smallest Λ whose point bounds on the control mean contain the observed control mean (*estimate*). The R8 lower bound is the smallest Λ that the test inversion of De Bartolomeis et al. does not reject, with sampling error from the same replicates (*estimate*). The frozen Λ* and Λ_b of R and R_psid stay as recorded. Each estimate is *exploratory*.

R9: Λ also absorbs misspecification of the logistic odds model, so a Λ* near 1 means fragile to any departure, not to confounding alone.

| region | kept A2 refits | failed A2 refits | Λ* | Λ_b | R8 lower bound |
|---|---|---|---|---|---|
| R_O | 1,996 | 4 | 1.0000 | 1.0947 | 1.0000 |
| R_O,psid | 1,996 | 4 | 1.0000 | 1.1396 | 1.0000 |

R8 conditions, on covariates only (the support inclusion of their Proposition 3.2; `lower_bound.support_inclusion`, *estimate*):

- R_O: support inclusion fails: `re74`: the treated range [0, 35040.1] is not inside the comparison range [0, 25862.3].
- R_O,psid: support inclusion fails: binary pattern (0, 0, 0, 1, 1, 0): 2 treated men, no comparison man; binary pattern (0, 1, 0, 1, 1, 0): 1 treated man, no comparison man; binary pattern (1, 0, 0, 0, 1, 0): 1 treated man, no comparison man; binary pattern (1, 0, 1, 1, 1, 0): 4 treated men, no comparison man; `age`: the treated range [17, 48] is not inside the comparison range [18, 55].

| region | covariate | treated min | treated max | comparison min | comparison max | inside |
|---|---|---|---|---|---|---|
| R_O | `age` | 17 | 48 | 16 | 55 | yes |
| R_O | `educ` | 4 | 16 | 0 | 18 | yes |
| R_O | `re74` | 0 | 35,040 | 0 | 25,862 | no |
| R_O | `re75` | 0 | 25,142 | 0 | 25,244 | yes |
| R_O,psid | `age` | 17 | 48 | 18 | 55 | no |
| R_O,psid | `educ` | 4 | 16 | 2 | 17 | yes |
| R_O,psid | `re74` | 0 | 35,040 | 0 | 50,941 | yes |
| R_O,psid | `re75` | 0 | 25,142 | 0 | 62,661 | yes |

- R_O: the R8 lower bound is 1. The trial cannot detect confounding at this sample size: the test does not reject the hypothesis of no confounding at Λ = 1. The fine-grid check has nothing to test (R8, *exploratory*).
- R_O,psid: the R8 lower bound is 1. The trial cannot detect confounding at this sample size: the test does not reject the hypothesis of no confounding at Λ = 1. The fine-grid check has nothing to test (R8, *exploratory*).

Reproduction checks (the refits equal the step draws; they ran before this file was written):

- R_O, assert 1: 1,996 kept replicates and 4 failed A2 refits; the step draws keep 1,996 (`fail_A2` = 0), same indices: True
- R_O, assert 2: largest gap from the step draws, in thousands of dollars: `ybar_t` 0, `cm_A2` 8.44e-14 (limit 1e-10)
- R_O,psid, assert 1: 1,996 kept replicates and 4 failed A2 refits; the step draws keep 1,996 (`fail_A2` = 0), same indices: True
- R_O,psid, assert 2: largest gap from the step draws, in thousands of dollars: `ybar_t` 0, `cm_A2` 3.82e-14 (limit 1e-10)
