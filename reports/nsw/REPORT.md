# NSW benchmark: report on CPS-SSA-1

Designed and directed by Lowell Mason; implemented with Claude Code. Design decisions, predictions and the blinded statement are Lowell's own.

The A5 shift analysis (plan 10) was implemented with OpenAI Codex.

**Status.** Claude's draft of 2026-12-07, for Lowell's G5 review at Checkpoint L8. It reports spec §8.3 steps 1 to 6 for the CPS-SSA-1 comparison sample. Lowell ruled on the scores of real-data items 1 and 3 at L8 (2026-12-07). The PSID-1 section reports the replication on PSID-1 (spec §8.4). It ran after the unblinding, so it is not blinded. Lowell signed off G5 on 2026-12-07 (see the last line). After the sign-off, Claude added the comparison with Imbens and Xu at Lowell's request: the section "Comparison with Imbens and Xu", with one-line pointers to it on page one, beside the blinded statement and in "Limitations". Lowell reviewed those additions, with the matching text in `BRIEF.md` and the README, and signed them off on 2026-12-07. Later on 2026-12-07, at Lowell's request, Claude added three *exploratory* analyses: "LaLonde's full male sample", "The 2×2 sample decomposition" and, inside the comparison section, "Omitted-variable bias beside Figure B3". Lowell approved the omitted-variable-bias part and the LaLonde section on 2026-12-07. Lowell signed off the 2×2 section with Stage 1 on 2026-12-07. Later on 2026-12-07, Claude added Stage 2's second readings (`specs/completed/nsw-benchmark.md` requirements 5 to 12). Each is a block headed "Second reading (added after the sign-off, *exploratory*)" at the end of the section it qualifies. Their numbers come from `results/second_readings.md`, `results/lower_bound.md` and `results/prediction_rules.md`. The blocks change no frozen verdict or label. Lowell signed off Stage 2 on 2026-12-07. On 2026-12-08, Claude added Stage 3's new estimates (`specs/completed/nsw-benchmark.md` requirements 13 to 17). Each is a block headed "New estimate (added after the sign-off, *exploratory*)" at the end of the section it qualifies. Their numbers come from `results/new_estimates.md` and `results/a5_both.md`. The blocks change no frozen value, verdict or label. Lowell signed off Stage 3 on 2026-12-08. On 2026-12-09, Claude added Stage 4's resampling and sensitivity results (`specs/completed/nsw-benchmark.md` requirements 18 to 20). Each is a block headed "Resampling and sensitivity (added after the sign-off, *exploratory*)" at the end of the section it qualifies. Their numbers come from `results/frw.md`, `results/sharp_bounds.md` and `results/block_calibration.md`. The runs were on 2026-12-08 (requirement 18) and 2026-12-09 (requirements 19 and 20). The blocks change no frozen value, verdict or label. Lowell signed off Stage 4 on 2026-12-09. On 2026-12-13, Claude added Stage 5's second region (`specs/completed/nsw-benchmark.md` requirement 21). Each part is a block headed "Second region (added after the sign-off, *exploratory*)" at the end of the section it qualifies: "The placebo", "Sensitivity analysis", "The benchmark and the verdicts" and "PSID-1". Their numbers come from `results/odds_region.md`. Lowell picked the cut on 2026-12-09, and the run was on 2026-12-13. The blocks change no frozen value, verdict or label. Lowell signed off Stage 5 on 2026-12-13. On 2026-12-21, Claude added Stage 6's simulation of the whole pipeline (`specs/completed/nsw-benchmark.md` requirement 24), in the section "The whole pipeline under simulation". Lowell signed off Stage 6 on 2026-12-31. Stage 7 then corrected wording in this report (requirement 25). It changed no number or verdict. It corrected one label, in `results/odds_region.md` (`DEVIATIONS.md`, "After G5", the row on requirement 25). On 2026-12-31, after Lowell's ruling, Claude added the smallest margin for equivalence beside the "inconclusive" second readings. It changes no verdict. Lowell signed off Stage 7 on 2026-12-31.

On 2026-12-31, OpenAI Codex implemented the *exploratory* analysis of the A5 shift on R ([`a5_shift.md`](results/a5_shift.md)). It changes no frozen value, verdict or label.

**Sources.** Every number of this project comes from a committed file, cited beside it. Imbens and Xu's numbers come from their tutorial, their repository's data files and their paper, cited in the section "Comparison with Imbens and Xu". This report computes no new result. A difference or a ratio of reported numbers is marked "arithmetic". The spec is [`specs/nsw-benchmark-spec.md`](../../specs/nsw-benchmark-spec.md). The freeze is [`DESIGN_FREEZE.md`](DESIGN_FREEZE.md) and the memo is [`DESIGN_MEMO.md`](DESIGN_MEMO.md).

**Labels.** The project labels apply to every number:

- *estimate*: computed from the data files.
- *closed form*: exact algebra, a fixed rule or a digest.
- *simulated truth*: the known truth of a simulation.
- *assumption*: a chosen setting, or a claim that these data do not test.
- *exploratory*: a result that depends on a change made after the design freeze (spec §8.3).

All dollars are 1982 dollars. Real-data figures are in dollars. Simulation figures are in \$1,000s, as in their source.

## Page one: question, estimand, assumptions and verdicts

**Question.** Without the experiment, would covariate adjustment on the CPS-SSA-1 comparison sample have recovered the National Supported Work (NSW) program's effect on 1978 earnings? And would the analyst have known whether to trust it?

**Estimand.** τ_R is the average effect of assignment to NSW on 1978 earnings (RE78) for NSW men whose covariates fall in the retained region R (spec §6.3). R holds 154 treated men, 204 experimental controls and 3,979 CPS-SSA-1 men (*estimate*, freeze §5.3). Assignment was randomized within R, so the experimental contrast on R is the benchmark for τ_R (spec §8.2). Every contrast on this page uses R, except the placebo, which uses R_P.

**Identifying assumptions, in plain words.**

- Arms A0 to A5, including the primary arm A2, rest on one assumption: no unmeasured confounding. Among men with the same recorded covariates, CPS men earn on average in 1978 what the NSW men would have earned without the program (memo D1, *assumption*).
- These arms also need overlap: every retained NSW man has comparable CPS men. Region R is built for this (spec §7.2).
- Earnings must mean the same thing in the NSW interviews and in the Social Security records, for the outcome and for the earnings history (memo D1, threat rows 4 and 5, *assumption*).
- Arm A6 rests on a different assumption: conditional parallel trends. Among men with the same covariates other than 1975 earnings, the change in earnings from 1975 to 1978 without the program is on average the same in both samples (spec §7.4, *assumption*).

**Verdicts and intervals.** The verdict rules are spec §8.2 with δ = \$3,400, and freeze §4 for the placebo with δ_P = \$1,000 (*assumption*s). b̂ is an arm's estimate minus the benchmark. A positive b̂ means the arm overstates the effect.

| Quantity | Region | Point | 90% interval | 95% interval | Verdict | Source |
|---|---|---|---|---|---|---|
| Benchmark: treated mean minus control mean | R | \$2,037 | [\$816, \$3,433] | [\$593, \$3,624] | none (it is the reference) | [`benchmark.md`](results/benchmark.md) |
| A2 (primary arm) ATT | R | \$1,925 | [\$655, \$3,340] | [\$371, \$3,553] | none (verdicts use b̂) | [`estimates.md`](results/estimates.md) |
| A2 bias b̂ | R | −\$112 | [−\$1,071, \$899] | [−\$1,259, \$1,050] | agrees within δ | [`benchmark.md`](results/benchmark.md) |
| A6 bias b̂ | R | \$193 | [−\$722, \$1,154] | [−\$900, \$1,305] | agrees within δ | [`benchmark.md`](results/benchmark.md) |
| A2 placebo contrast, outcome RE75 | R_P | −\$1,379 | [−\$2,166, −\$687] | [−\$2,334, −\$563] | inconclusive | [`placebo.md`](results/placebo.md) |

All values in the table are *estimate*s. The verdict rules are *assumption*s.

**Sensitivity.** No verdict rule was pre-registered for the sensitivity analysis (spec §9, freeze §9). It gives three numbers instead (*estimate*s, [`sensitivity.md`](results/sensitivity.md)):

- Λ\* = 1.0752. This is the smallest Λ at which the 95% sensitivity interval CI_Λ for the A2 ATT contains 0. Λ bounds how far each CPS man's A2 odds weight can move, as a factor in [1/Λ, Λ].
- CI_Λ at Λ = 1.25 is [−\$813, \$4,591].
- Λ_b = 1.0225. This is the smallest Λ at which the point bounds on the A2 control mean contain the experimental control mean.

**What these verdicts do and do not say.**

- "Agrees within δ" means that the 90% interval of b̂ lies inside [−\$3,400, \$3,400]. It is not proof that b is zero, and it is not proof of the identifying assumption (spec §2, anti-goals).
- Neither b̂ interval excludes zero, so neither arm is "inconsistent".
- The two verdicts answer two pre-registered questions, one for each identifying assumption. No multiplicity correction is applied (spec §8.2).
- The other arms get estimates and intervals but no verdict. A5's posterior interval is not on the footing of the shared bootstrap, so A5 never gets a verdict (spec §8.2).

**Beside Imbens and Xu.** These verdicts are this project's own, under its pre-registered rules. The section "Comparison with Imbens and Xu" sets them beside Imbens and Xu's reading of the same data, each study on its own population. They warn that the Dehejia–Wahba subsample with CPS is unusual in how well it recovers the benchmark. So the agreement above does not show that the method works in general.

**Second reading (added after the sign-off, *exploratory*).** Λ\* above reads the sensitivity of the A2 ATT on R. Λ also absorbs misspecification of the logistic odds model. So a Λ\* near 1 means that the A2 interval is fragile to any departure, not to confounding alone. The lower bound on confounding strength on R is 1.0000, so at this sample size the trial cannot detect confounding on R (*exploratory*, see "Sensitivity analysis"). The placebo on R_P has a second reading, "detected difference" (*exploratory*, see "The placebo"). Other second readings sit at the end of the sections they qualify. None changes a frozen verdict or label in the table above.

**Later additions (*exploratory*).** Four further sets of results sit in the sections they qualify. None changes the table above.

- New estimates are in "Arm A5 under the Bayesian reporting rule", "The benchmark and the verdicts", "A2 beside A6", "PSID-1", "LaLonde's full male sample" and "The 2×2 sample decomposition".
- Fractional random weights, the sharp bounds and the block calibration are in the blocks headed "Resampling and sensitivity". On R, the sharp Λ\* is 1.0964, beside the frozen 1.0752 (*estimate*s).
- A second region, built with one cut on the odds scale, is in the blocks headed "Second region".
- Verdict rates and interval coverage under simulation are in "The whole pipeline under simulation".

## Regions and who was trimmed

Source: [`figures/design_tables.md`](figures/design_tables.md), sections "R: counts by sample and reason", "R_P: counts by sample and reason", "R: profile of retained and dropped men" and "R_P: profile of retained and dropped men". The freeze copies the counts (freeze §5.3). All counts and means are *estimate*s. The settings are *assumption*s.

**The trimming rule** (spec §7.2, freeze §5.2). Probit BART models membership of the NSW sample. It is fit on all 445 NSW men and all 15,992 CPS-SSA-1 men. It does not use arm labels or outcomes.

1. An NSW man is dropped if the posterior probability that his membership score is at least c = 0.9 reaches q = 0.5.
2. A CPS man is dropped if his posterior-mean score is below the lowest score among retained NSW men.

R uses the covariates `age, educ, black, hisp, married, nodegree, re74, re75, u74, u75`. R_P, the placebo region, uses the same list without `re75` and `u75`.

**Counts.**

| Region | Sample | Kept | Dropped |
|---|---|---|---|
| R | treated | 154 | 31 |
| R | control | 204 | 56 |
| R | CPS-SSA-1 | 3,979 | 12,013 |
| R_P | treated | 154 | 31 |
| R_P | control | 207 | 53 |
| R_P | CPS-SSA-1 | 6,547 | 9,445 |

**Who was dropped from R.**

- The 31 dropped treated men and the 56 dropped controls are all Black, not Hispanic, unmarried and without a degree. All had zero earnings in both 1974 and 1975. Their mean scores are 0.9492 and 0.9474.
- The 154 retained treated men have mean age 25.83 and mean education 10.52 years. The share Black is 0.8117. Their mean earnings were 2.517 in 1974 and 1.84 in 1975, in \$1,000s.
- The 12,013 dropped CPS men are older and earned more than the 3,979 retained CPS men. Their mean age is 35.36 against 26.77. Their mean RE74 is 16.62 against 6.172, and their mean RE75 is 16.34 against 5.523, in \$1,000s.

**Who was dropped from R_P.** The 31 dropped treated men and the 53 dropped controls are all Black, unmarried and without a degree, with zero 1974 earnings. The 9,445 dropped CPS men have mean age 37.26 and mean RE74 18.46 (\$1,000s).

**What this means for the estimand.** τ_R describes NSW men like the 154 retained treated men. It does not describe the dropped NSW men, who had no earnings in 1974 and 1975. Every estimate, the benchmark and every b̂ in this report use R. The placebo and the pre-trend check use R_P (same-population rule, spec §6.3).

**Design-stage checks** (*estimate*s, `design_tables.md` and freeze §5.5):

- A second BART seed changed the status of 1 NSW man in R and of 0 in R_P. The rule allows 5.
- A logistic membership model on phi would drop 93 NSW men from R, against 87 for BART ("R: BART region beside the logistic region").
- The A2 weights on R have a Kish effective sample size of 156.2 of 3,979 CPS men. The largest weight share is 0.0304 ("R: weights of A1, A2 and A3").

## The placebo

Source: [`results/placebo.md`](results/placebo.md). The outcome is RE75 on R_P. The A2 odds weights use phi without `re75`, `re75_2` and `u75`. The bootstrap has 2,000 stratified replicates with seed 20261209 (*assumption*s, freeze §6.2).

**The placebo is a pre-registered diagnostic, not a blinded test.** RE75 is a covariate, so its values were visible during design (spec §8.3 step 2). A failed placebo does not reopen the design (spec §8.3).

| Contrast on R_P, dollars of RE75 | Point | 90% interval | 95% interval |
|---|---|---|---|
| A2 placebo contrast: treated mean minus A2-weighted CPS mean | −\$1,379 | [−\$2,166, −\$687] | [−\$2,334, −\$563] |
| Experimental contrast: treated mean minus control mean | \$228 | [−\$348, \$807] | [−\$482, \$915] |

All values are *estimate*s.

- Verdict: **inconclusive** (freeze §4 rule, δ_P = \$1,000). The lower end, −\$2,166, is below −δ_P, so the pass rule fails. The upper end, −\$687, is above −δ_P, so the material-discrepancy rule fails.
- The treated men's mean RE75 is \$1,774. The A2-weighted CPS mean is \$3,153 and the unweighted CPS mean is \$7,965.
- The experimental contrast's intervals contain zero.

**A6's pre-trend check** (source: [`results/pretrend.md`](results/pretrend.md)). The outcome is RE75 − RE74 on R_P, with A2 weights on phi_D without the RE74 terms. The contrast is −\$465, with 90% interval [−\$1,074, \$159] and 95% interval [−\$1,184, \$261] (*estimate*s). It gets no verdict, because R_P's trimming used RE74 and there is one pre-period (spec §8.2).

**Second reading (added after the sign-off, *exploratory*).** Source: [`second_readings.md`](results/second_readings.md), section "R7" (`specs/completed/nsw-benchmark.md` requirement 7). The frozen label above stays as recorded: "inconclusive". This note points to a second reading of the same interval on R_P. The reading adds one branch to the freeze §4 rule. A 90% interval that excludes zero and is not inside ±δ_P is a "detected difference", which is a failed design check. δ_P stays at \$1,000 (*assumption*).

| Contrast | Region | 90% interval | Frozen label | Second reading | Label |
|---|---|---|---|---|---|
| A2 placebo contrast, CPS-SSA-1 | R_P | [−\$2,166, −\$687] | inconclusive | detected difference | interval *estimate* as recorded, reading *exploratory* |

- On R_P, the interval excludes zero, and its lower end lies below −\$1,000. So the second reading on R_P is "detected difference" (*exploratory*).
- The PSID-1 placebo on R_P,psid gets no second reading. Its verdict stays withheld (see "PSID-1").

### Resampling and sensitivity (added after the sign-off, *exploratory*)

Source: [`frw.md`](results/frw.md), sections "R_P: the CPS-SSA-1 placebo region, the placebo and the pre-trend contrast" and "Agreement of the FRW and frozen intervals on CPS-SSA-1" (`specs/completed/nsw-benchmark.md` requirement 18). This block reruns the placebo and the pre-trend contrast on R_P with a second bootstrap scheme. Every number in it is on R_P and is *exploratory*. The frozen label "inconclusive", its second reading and the intervals above stay as recorded. The new intervals get no verdict and no reading.

**The fractional-random-weight (FRW) bootstrap** (plan 6, D5). Each FRW replicate keeps every man and gives him a strictly positive random weight. The weight is an Exp(1) draw divided by the mean of the draws in his group: `treated`, `control` or `comparison`. So the weights of each group have mean 1, and the group sizes stay fixed. The scheme follows Xu et al. (2020), read in full (`specs/nsw-refrences.md`). The normalization within each group is the project's adaptation, which the paper does not discuss. The FRW run has 2,000 replicates with seed 20261217 (*assumption*s). A fit that raises one of `sampledef.FAILURES`, which includes `LinAlgError`, counts as a failed replicate for that fit. The scheme was set after the sign-off, so every FRW result is *exploratory*. The frozen scheme stays the stratified bootstrap with seed 20261209.

**The agreement rule** (plan 6, D4 and D7). The rule compares each end of an FRW interval with the same end of the frozen interval, at 90% and at 95%. An end holds when the gap \|FRW − frozen\| is at most k·√(se_FRW² + se_frozen²), with k = 3. Each se is the SD of that end over 1,000 resamples of the finite replicate values, with seed 20261218 (*assumption*s). A row holds when both its ends hold. The rule runs only on the CPS-SSA-1 regions R, R_P and R_L, as one family of 88 checks. At k = 3, one or more checks may fail by chance alone (`frw.md:175`). A failed row is a finding, reported to Lowell, and nothing is tuned. The rule was set after the sign-off, so its counts are *exploratory*. The count for the whole family is in "The estimates".

All values in the table are *estimate*s, in dollars of RE75 for the two placebo rows and of RE75 − RE74 for the pre-trend row (`frw.md:155–157`). The point is the frozen statistic on the full groups, as recorded.

| Region | Quantity | Point | Frozen 90% | FRW 90% | Frozen 95% | FRW 95% | Failed replicates, frozen / FRW | Label |
|---|---|---|---|---|---|---|---|---|
| R_P | A2 placebo contrast (`delta_p`) | −\$1,379.04 | [−\$2,166.22, −\$686.96] | [−\$2,163.86, −\$738.39] | [−\$2,334.30, −\$562.66] | [−\$2,358.31, −\$636.22] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_P | experimental contrast (`exp_p`) | \$227.92 | [−\$348.04, \$807.07] | [−\$364.70, \$829.86] | [−\$481.60, \$915.25] | [−\$466.19, \$933.69] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_P | pre-trend contrast, RE75 − RE74 (`pretrend`) | −\$464.58 | [−\$1,074.17, \$159.33] | [−\$1,101.68, \$132.90] | [−\$1,184.03, \$260.78] | [−\$1,297.58, \$236.77] | 0 / 0 | frozen as recorded, FRW *exploratory* |

- On R_P, no replicate failed under either scheme, and no FRW fit raised `LinAlgError` (`frw.md:155–157`, *exploratory*).
- On R_P, each of the six agreement rows (three quantities at two levels) holds at both ends (`frw.md:209–214`, *exploratory*).
- On R_P, the FRW statistic at unit weights equals the frozen statistic on the full groups (`frw.md`, check 1, *exploratory*). The run drew the frozen pre-trend replicates on R_P again, from covariates. They reproduce `pretrend.md:20` at the printed digits (`frw.md`, check 3).

### Second region (added after the sign-off, *exploratory*)

Source: [`odds_region.md`](results/odds_region.md), sections "R7" and "R11" (`specs/completed/nsw-benchmark.md` requirement 21). R21 builds a second region for CPS-SSA-1 on the offset-corrected odds scale (see "The benchmark and the verdicts"). It has its own placebo region, R_O,P, built at the new cut without `re75`, as R_P was built (freeze §4). R_O,P holds 109 treated men, 134 controls and 6,547 CPS-SSA-1 men (*estimate*). R_O,P is not the frozen region R_P (`odds_region.md`, "The regions and the frozen match"). Every number in this block is on R_O,P and is *exploratory*. The frozen label "inconclusive" on R_P, its second reading and the intervals above stay as recorded. They appear below only as the frozen counterpart. No number on R_O,P is compared with a number on R_P. The rules are those of this section, with δ_P = \$1,000 (*assumption*).

| Region | Contrast | Point | 90% interval | Failed replicates | Frozen rule (δ_P = \$1,000) | R7 second reading | Label |
|---|---|---|---|---|---|---|---|
| R_O,P | A2 placebo contrast, outcome RE75 | −\$1,655 | [−\$2,385, −\$985] | 0 of 2,000 | inconclusive | detected difference | *estimate*, *exploratory* |
| R_O,P | pre-trend contrast, RE75 − RE74 | −\$1,032 | [−\$1,837, −\$277] | 0 of 2,000 | none (spec §8.2) | n/a | *estimate*, *exploratory* |
| R_P (frozen counterpart) | A2 placebo contrast, outcome RE75 | −\$1,379 | [−\$2,166, −\$687] | 0 of 2,000 | inconclusive | detected difference | as recorded above |
| R_P (frozen counterpart) | pre-trend contrast, RE75 − RE74 | −\$465 | [−\$1,074, \$159] | 0 of 2,000 | none (spec §8.2) | n/a | as recorded above |

- On R_O,P, no replicate failed, so G10 does not withhold the label (*exploratory*).
- On R_O,P, the placebo's 90% interval excludes zero and is not inside ±δ_P. So the R7 second reading on R_O,P is "detected difference", a failed design check (*exploratory*).
- On R_O,P, the pre-trend 90% interval excludes zero (*estimate*, *exploratory*). The R11 gate reads it for the A6 verdict on R_O, as the frozen check on R_P serves R (freeze §4, `DESIGN_FREEZE.md:154`). The gate is in "The benchmark and the verdicts".
- The PSID-1 placebo region R_O,P,psid is at the end of "PSID-1".

## The estimates

Source: [`results/estimates.md`](results/estimates.md). Region R. The outcome is RE78. The bootstrap has 2,000 stratified replicates with seed 20261209. Every nuisance model is refitted in each replicate. No replicate failed for any arm. A3 dropped no term (freeze §6.1).

| Arm | Control-mean estimator | ATT | 90% interval | 95% interval | Kish ESS |
|---|---|---|---|---|---|
| A0 | unweighted CPS mean | −\$1,978 | [−\$3,087, −\$764] | [−\$3,279, −\$544] | equal weights |
| A1 | linear outcome model on phi | \$1,300 | [\$84, \$2,534] | [−\$109, \$2,807] | 644.0 |
| A2 | odds weights on phi (primary) | \$1,925 | [\$655, \$3,340] | [\$371, \$3,553] | 156.2 |
| A3 | exponential-tilt weights (generalized raking) that balance phi | \$1,654 | [\$434, \$2,947] | [\$173, \$3,215] | 229.6 |
| A4 | A1 plus the A2-weighted mean of A1 residuals | \$1,665 | [\$400, \$3,026] | [\$137, \$3,231] | A2's weights |
| A6 | A2 odds weights on phi_D, outcome RE78 − RE75 | \$2,230 | [\$984, \$3,575] | [\$705, \$3,824] | 166.2 |

All values are *estimate*s. A0 to A5 rest on the same identifying assumption, so their agreement is not evidence for it (spec §7.4). A3 balances the full phi here, because it dropped no squared term. When both of A4's models are wrong, its bias is a product of the two model errors. Its sampling error is first order. A1's implied weights are negative for 36.7% of the CPS men in R (`neg_share` 0.366926).

**The CPS ceiling on RE78** (G4_SUMMARY open point 2, accepted by Lowell at L7). Sources: [`results/re78_audit.md`](results/re78_audit.md), [`results/sensitivity.md`](results/sensitivity.md) ("Memo row 6 check") and [`DESIGN_MEMO.md`](DESIGN_MEMO.md) threat row 6.

- In the full CPS-SSA-1 file, 4,145 of 15,992 men sit at the maximum RE78 of \$25,564.7 (*estimate*). That is 25.9% (arithmetic). The treated, control and PSID-1 samples each have one man at their maximum.
- The memo's simulation scenario (f) assumes a ceiling c_78 = 26.2 in \$1,000s, which is \$26,200 (*assumption*, memo line 674). The two ceilings differ by \$635.3 (arithmetic).
- In R, 291 of the 3,979 retained CPS men sit at the cap. Their share of the A2 point weights is 0.0102 (0.0101567, *estimate*).
- Mechanism (memo row 6, *closed form*): the cap lowers these men's recorded RE78. With positive weights, it pulls the A2 control mean down by their weight times the earnings cut off. That raises the A2 ATT. The files do not record the earnings above the cap, so the weight share does not bound the size of the shift.

**RE78 zeros** (full samples, *estimate*s, `re78_audit.md`). 45 of 185 treated men, 92 of 260 controls and 2,172 of 15,992 CPS men had zero 1978 earnings.

### Resampling and sensitivity (added after the sign-off, *exploratory*)

Source: [`frw.md`](results/frw.md), sections "R: CPS-SSA-1, the frozen bootstrap arms and the benchmark", "Agreement of the FRW and frozen intervals on CPS-SSA-1" and "A1 and `LinAlgError` under both schemes" (`specs/completed/nsw-benchmark.md` requirement 18). This block reruns the frozen bootstrap statistics on R with the FRW bootstrap. The scheme and the agreement rule are defined in "The placebo". Every number in this block names its region and is *exploratory*. The estimates, the benchmark, the b̂ values and the verdicts of this report stay as recorded. The FRW intervals get no verdict.

All values in the table are *estimate*s, in dollars of RE78 (`frw.md:97–110`). The point is the frozen statistic on the full groups, as recorded. At unit weights the FRW statistic equals it (`frw.md`, check 1).

| Region | Quantity | Point | Frozen 90% | FRW 90% | Frozen 95% | FRW 95% | Failed replicates, frozen / FRW | Label |
|---|---|---|---|---|---|---|---|---|
| R | benchmark: treated mean minus control mean (`bench`) | \$2,037.30 | [\$816.06, \$3,433.38] | [\$819.35, \$3,271.02] | [\$593.49, \$3,623.54] | [\$535.86, \$3,587.76] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | regression-adjusted benchmark (`bench_adj`, plan 2, G9 check) | \$1,991.30 | [\$710.89, \$3,373.80] | [\$781.93, \$3,182.45] | [\$492.57, \$3,690.96] | [\$538.34, \$3,474.25] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | ATT of A0 | −\$1,978.44 | [−\$3,086.54, −\$763.83] | [−\$3,046.17, −\$813.59] | [−\$3,279.45, −\$543.57] | [−\$3,200.58, −\$551.69] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | b̂ of A0 | −\$4,015.74 | [−\$4,693.25, −\$3,347.20] | [−\$4,684.87, −\$3,308.75] | [−\$4,814.43, −\$3,143.10] | [−\$4,811.73, −\$3,156.83] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | ATT of A1 | \$1,300.19 | [\$83.95, \$2,533.58] | [\$166.39, \$2,566.45] | [−\$108.99, \$2,806.56] | [−\$72.80, \$2,882.85] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | b̂ of A1 | −\$737.11 | [−\$1,538.66, \$83.21] | [−\$1,564.69, \$124.87] | [−\$1,687.18, \$263.05] | [−\$1,709.54, \$299.65] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | ATT of A2 | \$1,925.43 | [\$654.98, \$3,340.31] | [\$736.80, \$3,296.10] | [\$370.92, \$3,552.70] | [\$489.80, \$3,588.68] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | b̂ of A2 | −\$111.87 | [−\$1,071.43, \$898.62] | [−\$1,035.43, \$860.55] | [−\$1,259.45, \$1,050.10] | [−\$1,194.42, \$1,035.74] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | ATT of A3 | \$1,654.02 | [\$434.08, \$2,947.02] | [\$508.32, \$2,952.08] | [\$173.13, \$3,215.23] | [\$234.05, \$3,254.30] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | b̂ of A3 | −\$383.28 | [−\$1,280.40, \$537.61] | [−\$1,254.71, \$559.85] | [−\$1,467.39, \$730.79] | [−\$1,447.68, \$706.58] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | ATT of A4 | \$1,665.18 | [\$400.49, \$3,026.08] | [\$469.32, \$3,004.58] | [\$136.61, \$3,231.21] | [\$187.09, \$3,305.67] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | b̂ of A4 | −\$372.12 | [−\$1,353.53, \$617.03] | [−\$1,341.35, \$626.26] | [−\$1,587.30, \$807.15] | [−\$1,536.78, \$758.74] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | ATT of A6 | \$2,230.17 | [\$983.98, \$3,575.38] | [\$1,005.22, \$3,529.95] | [\$705.35, \$3,823.81] | [\$782.33, \$3,864.28] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R | b̂ of A6 | \$192.88 | [−\$722.13, \$1,154.40] | [−\$738.09, \$1,147.81] | [−\$899.96, \$1,305.14] | [−\$933.63, \$1,311.95] | 0 / 0 | frozen as recorded, FRW *exploratory* |

**Agreement on R, R_P and R_L** (plan 6, D4 and D7).

- 86 of the 88 endpoint checks hold, and 2 of the 44 rows fail (`frw.md:177`, R, R_P and R_L, *exploratory*).
- Both failed rows are on R, at the 90% level, and each fails at its upper end. They are findings, reported to Lowell (D7). Nothing was tuned (`frw.md:177`, *exploratory*).
- `frw.md` states no cause for the two findings, and this report adds none.

| Region | Quantity | Level | Frozen | FRW | `gap hi` | `tol hi` | Upper end holds | Label |
|---|---|---|---|---|---|---|---|---|
| R | `bench` | 90% | [\$816.06, \$3,433.38] | [\$819.35, \$3,271.02] | \$162.36 | \$147.57 | no | finding (D7), *exploratory* |
| R | `bench_adj` | 90% | [\$710.89, \$3,373.80] | [\$781.93, \$3,182.45] | \$191.35 | \$178.28 | no | finding (D7), *exploratory* |

`gap hi` is \|FRW − frozen\| at the upper end, and `tol hi` is the bound of the rule there (`frw.md:181`, `:183`). On R, the lower ends of both rows hold: `gap lo` is \$3.29 against `tol lo` \$133.07 for `bench`, and \$71.04 against \$123.17 for `bench_adj` (*exploratory*). On R, the 95% rows of `bench` and `bench_adj` hold at both ends (`frw.md:182`, `:184`, *exploratory*).

**Failed replicates and `LinAlgError` on R.**

- On R, no replicate failed under either scheme, and no FRW fit raised `LinAlgError` (`frw.md:97–110`, *exploratory*).
- On R, A3 dropped no term in any replicate of either scheme (`frw.md:112`, *exploratory*).
- On R and on R_psid, no A1 fit raised `LinAlgError` in the 2,000 replicates of either scheme (`frw.md:228`, *exploratory*). The frozen run catches only `simrun.ARM_FAILURES`, which leaves out `LinAlgError`, so such a fit would have stopped that run. `simrun.ARM_FAILURES` is unchanged.
- Before it wrote, the run drew the first ten frozen replicates on R again. At the count weights of each draw, which weight each man by the number of times the draw picks him, the FRW statistic gives the stored values (`frw.md`, check 2, *exploratory*).

## Arm A5 under the Bayesian reporting rule

Source: [`results/a5.md`](results/a5.md). Spec §4 asks A5 to list its causal assumptions, likelihood, prior and estimand separately. It also asks which conclusions the data inform and which rest on assumptions or the prior.

**Causal assumptions** (*assumption*s):

1. No unmeasured confounding on R, the same assumption as A0 to A4.
2. Overlap on R.
3. Consistency and no interference.
4. The outcome model's mean structure, phi, is close enough to the CPS men's mean earnings given covariates, over the treated men's covariates.

**Likelihood.** The Normal baseline is a linear model on phi for the 3,979 CPS men in R. The switch rule (freeze §3.3) checks the share of zero earnings among the 142 near-treated CPS men (N25). The observed share, 0.338, fell outside the model's 90% interval [0.169, 0.289] (*estimate*s). So the rule switched to the pre-specified two-part model: a logit for any earnings, and a log-normal amount when earnings are positive.

**Prior** (*assumption*s, freeze §3.4). Logit part: intercept Normal(0, 2.5) and coefficients Normal(0, 1) per SD. Amount part: intercept Normal(2.6137, 0.6593), coefficients Normal(0, 0.1832) per SD, and residual SD HalfNormal(0.7326).

**Estimand.** The ATT on R, for the population of treated men like the 154 retained treated men. The control mean is the treated men's mean earnings without the program.

**Results.** Two-part model, NUTS with 4 chains of 1,000 draws, 4,000 posterior draws.

| Quantity, region R | Posterior mean | 90% interval | 95% interval | Label |
|---|---|---|---|---|
| Control mean | \$6,360 | [\$5,667, \$7,105] | [\$5,542, \$7,273] | *estimate* |
| ATT | \$560 | [−\$649, \$1,872] | [−\$876, \$2,131] | *exploratory* |
| b̂: retained control mean minus each control-mean draw | −\$1,488 | [−\$2,233, −\$795] | [−\$2,401, −\$670] | *estimate*, no verdict |

The b̂ row comes from [`benchmark.md`](results/benchmark.md). The refit in step 6 reproduced the G4 control mean at six significant digits. The ATT is *exploratory* because it depends on `a5_att`, added after the freeze (Lowell, L7, 2026-12-07, [`DEVIATIONS.md`](DEVIATIONS.md)).

**What the interval includes.** It includes the posterior uncertainty of the outcome model and a Bayesian bootstrap over the treated men. It leaves out the uncertainty of R, the choice of N25, the switch decision, the choice of basis and any failure of the causal assumptions. The b̂ interval also leaves out the controls' sampling variance, because the control mean is held fixed.

**What the data inform.** The data inform the regression of RE78 on phi among the CPS men in R. That this regression gives the treated men's untreated earnings rests on assumptions 1 to 4. The prior's weight was not measured: no prior sensitivity run was made. The claim that the likelihood dominates is an *assumption*, not checked. The sampler diagnostics (largest R-hat 1.00274, no divergences) and the predictive check test computation and fit. They are not evidence about identification (spec §4).

**New estimate (added after the sign-off, *exploratory*).** Source: [`a5_both.md`](results/a5_both.md) (`specs/completed/nsw-benchmark.md` requirement 17). Every estimate in this block is on R and is *exploratory*. A5 gets no verdict (spec §8.2). The switch decision and the results above stay as recorded. A5 on R_psid is at the end of the section "PSID-1".

**Both outcome models, with no switch rule.** On R, the Normal baseline and the two-part model are both fitted with the frozen priors (freeze §3.1, §3.4). Neither model is selected. The seeds are the frozen ones: Normal fit 20261210 and its control mean 20261211, two-part fit 20261213 and its control mean 20261214 (*assumption*s). Before it wrote, the run reproduced the frozen two-part control-mean row on R at six significant digits (`a5_both.md`, "Checks before the file was written").

- b̂ is the retained control mean on R, \$4,871.65, held fixed, minus each control-mean draw (*estimate* on record, `benchmark.md:26`, used by the *exploratory* run). So the b̂ intervals leave out the controls' sampling variance.
- The held-fixed value is rounded to the cent, so the b̂ rows on R can differ from the frozen record in the cents (`a5_both.md`, *exploratory*).

**The retransformation check.** A third fit on R lets the log-scale variance of the two-part model vary across men (plan 5, D3). The check asks how much of the −\$1,488 on R the constant-variance retransformation explains (*exploratory*).

- The model is log σᵢ = s₀ + zᵢ · s, on the two-part model's standardized basis z. Each man's mean is expit(ηᵢ) · exp(μᵢ + σᵢ² / 2).
- The prior is s₀ ~ Normal(log 0.4941, 0.5), centered at the median of the frozen HalfNormal(0.7326). Each slope ~ Normal(0, 0.05) per SD of its basis term. Lowell set this prior on 2026-12-08 (*assumption*s).
- The fit seed is 20261215, and the control-mean seed is 20261216 (*assumption*s).

| Region | Quantity | Model | Average of retained draws | 90% interval | 95% interval | Label |
|---|---|---|---|---|---|---|
| R | control mean | Normal baseline | \$5,664.11 | [\$5,089.89, \$6,242.4] | [\$4,974.61, \$6,353.63] | *estimate*, *exploratory* |
| R | control mean | two-part model | \$6,359.69 | [\$5,666.79, \$7,105.03] | [\$5,541.81, \$7,272.71] | frozen *estimate* (`a5.md:24`), reproduced by the *exploratory* run |
| R | control mean | two-part model, unequal log-scale variance | \$7,837.81 | [\$6,943.84, \$8,826.1] | [\$6,798.69, \$9,013.51] | *estimate*, *exploratory* |
| R | b̂ | Normal baseline | −\$792.455 | [−\$1,370.75, −\$218.238] | [−\$1,481.98, −\$102.963] | *estimate*, *exploratory*, no verdict |
| R | b̂ | two-part model | −\$1,488.04 | [−\$2,233.38, −\$795.144] | [−\$2,401.06, −\$670.159] | *estimate*, *exploratory*, no verdict |
| R | b̂ | two-part model, unequal log-scale variance | −\$2,966.16 | [−\$3,954.45, −\$2,072.19] | [−\$4,141.86, −\$1,927.04] | *estimate*, *exploratory*, no verdict |

The values are copied as `a5_both.md` prints them, to six significant digits. Each model has 4,000 posterior draws on R. The intervals are central posterior intervals.

**Reading of the check** (`a5_both.md`, "The retransformation check on R"). It has no threshold and no verdict.

- On R, b̂ is −\$1,488 under the two-part model and −\$2,966 under the two-part model with unequal log-scale variance. The change is −\$1,478 (*estimate*s, *exploratory*).
- On R, allowing unequal variance moves b̂ \$1,478 away from zero (*exploratory*). So the constant-variance retransformation accounts for none of the −\$1,488. With unequal variance, b̂ is larger in size.
- The change is the difference between the two averages of retained draws. The original check compared the independent fits without pairing draws.

**Three caveats on the check.**

- **The prior gate held at the pinned seed and missed on one other seed.** The gate asks that the prior's predictive tail be no heavier than the frozen two-part prior's. At the pinned seed 20261206, on the covariates of R, it held. The 99th percentile of earnings is \$79,900 in the median draw against \$81,300. It is \$413,000 in the 95th-percentile draw against \$564,000 (*estimate*s, *exploratory*, `a5_both.md`, [`a5_het_prior.md`](results/a5_het_prior.md)). The gate was also run on four other seeds. It held on three of them. On the fourth, the median draw on R misses the gate by \$300 (*estimate*, *exploratory*, plan 5, D3, `a5_het_prior.md`).

- **The adjustment for the spread of earnings accounted for 62.4% of the rise with equal weights.** Frozen holds the variance of log earnings constant. Unequal lets it vary across men. This comparison is *exploratory* on R. The averages, medians, changes, shares, gaps and bootstrap SD are *estimates* ([`a5_shift.md`](results/a5_shift.md), lines 3–5, 22 and 45–46).

  **What the averages mean.** Under Unequal, predicted dollar earnings have infinite posterior expectation. Under Frozen, the posterior mean is finite and the posterior variance is infinite. Both results hold for the treated mean and for weighted CPS earnings among workers and among all men (*closed form* on R). The Frozen SD in `a5_both.md` describes the retained draws. There is no finite posterior SD to estimate (`a5_shift.md:7–9`).

  The Unequal average of \$7,837.81 and the corresponding bias of −\$2,966.16 describe this run. The dollar averages, contrasts, component shares and empirical dispersion summarize the 4,000 retained draws per model, conditional on the recorded seeds and draw pairing. They cannot estimate a finite posterior mean for Unequal dollar earnings (`a5_shift.md:7`, `a5_both.md:58,61`).

  **Two comparisons with Bayesian bootstrap weights.** The average prediction rose from \$6,359.69 to \$7,837.81, up \$1,478.12. The posterior median rose from \$6,344.65 to \$7,826.61, up \$1,481.96. The difference of medians compares the centers of the two distributions. We do not split it (`a5_shift.md:28–33`).

  **What changed with equal weights.** We split only the \$1,485.57 rise in the average prediction with equal weights on the 154 treated men. The printed bootstrap change minus the equal-weight change is −\$7.45 because of the weights and rounding (`a5_shift.md:26–35`). We paired draws in chain order and averaged each part’s contribution over all six orders of switching from Frozen to Unequal (Shapley split). Each share uses the unrounded change between the fitted endpoints (`a5_shift.md:37–46`, plan 10, D15).

  | Part of the prediction on R | Change | Signed share |
  |---|---:|---:|
  | Adjustment for the spread of earnings, exp(σ² / 2) | +\$927.40 | 62.4% |
  | Typical earnings for a worker, exp(μ) | +\$556.80 | 37.5% |
  | Probability of working | +\$1.37 | 0.1% |

  Only the adjustment for spread exceeded half. At a fixed probability of working and fixed typical earnings, a wider spread raises predicted dollar earnings through exp(σ² / 2). Both models use the same likelihood and prior for working. The small participation contribution serves only as a diagnostic for these draws and their pairing. The split describes how the fitted predictions differ. It measures no causal effect (`a5_shift.md:37–46,103–105`).

  **How well did the models predict CPS earnings?** We applied A2 odds weights to the same CPS men used to fit both models. Both models predicted more than the observed mean of \$4,983.53 (bootstrap SD \$466.369). The absolute gap was \$1,118.38 for Frozen and \$2,620.64 for Unequal. The quantiles of the fitted predictions omit sampling variation in the observed quantities. This check cannot assess unmeasured confounding (`a5_shift.md:68,79,85,87–97,103`).

  Subtracting the signed Frozen gap from the signed Unequal gap gives the \$1,502.26 rise in predictions on the weighted CPS men. The observed mean cancels, so this gives no independent confirmation of the rise. The remainder, −\$16.69, measures how much the change differs between the two covariate distributions (treated minus weighted CPS). The weighted aggregate alone cannot assess that remainder. A nonzero remainder need not mean poor overlap (`a5_shift.md:93,99–101`).

  **At the earnings ceiling.** Among weighted CPS workers, 1.5% earned at least \$25,564 (ceiling, *assumption*). Frozen predicted 6.4% and Unequal 9.5%. Sampling variation can contribute to these gaps. On their own they cannot establish misfit or explain the rise (`a5_shift.md:68–70,78,84`).

- **The slope prior pulls toward constant variance.** Each slope's prior, Normal(0, 0.05), is centered at zero, and zero slopes give constant variance. So the prior shrinks the slopes toward constant variance. The check, if anything, understates how unequal the variance is (*assumption*).

**Sampler diagnostics on R** (*estimate*s, *exploratory*). The largest R-hat is 1.00202, 1.00274 and 1.00333 for the Normal, two-part and unequal-variance fits on R. The smallest bulk ESS is 2093.26, 2700.61 and 2489.74. No fit had a divergence. These check the computation, not identification (spec §4).

## Sensitivity analysis

Sources: [`results/sensitivity.md`](results/sensitivity.md) and [`results/paper_check.md`](results/paper_check.md). The model is the marginal sensitivity model of Zhao, Small and Bhattacharya (2019), adapted to A2's odds weights for the ATT (memo, "Sensitivity model for odds weights"). Region R. The replicates are those of the estimates. The grid, the 95% level, the seed and the bisection rules are *assumption*s.

**Bounds on the A2 ATT and CI_Λ** (*estimate*s).

| Λ | ATT lower bound | ATT upper bound | CI_Λ, 95% | Contains 0 |
|---|---|---|---|---|
| 1 | \$1,925 | \$1,925 | [\$371, \$3,553] | no |
| 1.25 | \$748 | \$2,991 | [−\$813, \$4,591] | yes |
| 1.5 | −\$271 | \$3,751 | [−\$1,873, \$5,303] | yes |
| 2 | −\$2,026 | \$4,748 | [−\$3,647, \$6,232] | yes |
| 3 | −\$4,626 | \$5,731 | [−\$6,209, \$7,133] | yes |

- **Λ\* = 1.0752** (*estimate*). The 95% interval includes zero once each odds weight may move by a factor of about 1.075.
- **Λ_b = 1.0225** (*estimate*, after unblinding). At this Λ the point bounds on the A2 control mean, [\$4,871.64, \$5,096.52], reach the experimental control mean, \$4,871.65. The A2 point control mean is \$4,983.53.
- Λ_b is below Λ\* (arithmetic). Λ_b uses point bounds with no sampling interval.

**Calibration** (informal, spec §9). For each retained CPS man, r_j is his A2 odds on the full phi over his odds on phi without `re75, re75_2, u75` (*estimate*s).

| Quantile of r_j | 0.05 | 0.25 | 0.5 | 0.75 | 0.95 |
|---|---|---|---|---|---|
| r | 0.146 | 0.639 | 0.980 | 1.144 | 2.596 |

| Λ | 1 | 1.25 | 1.5 | 2 | 3 |
|---|---|---|---|---|---|
| Share of r_j in [1/Λ, Λ] | 0 | 0.473 | 0.608 | 0.743 | 0.851 |

At Λ = 1.25, about half of the CPS men's odds move by more than that factor when the 1975 earnings terms are dropped. An unmeasured factor need not relate to the covariates as RE75 does (*assumption*).

**Caveats** (G4_SUMMARY open point 4, accepted by Lowell at L7):

- The coverage of CI_Λ rests on the paper's theorem with adaptations. Two adaptations are *assumption*s that the paper does not prove: stratified resampling at fixed group sizes, and R held fixed in the bootstrap (`paper_check.md`, point 3).
- Λ is relative to the best logistic fit, not to the true membership probability. So Λ absorbs misspecification of the logistic model together with unmeasured confounding (`paper_check.md`, point 3, adaptation 3).
- The mean of r_j is 1.187 (*estimate*). If both odds models were right, its mean over comparison men would be 1 (`sensitivity.md`).
- A3 is outside the paper's theorem as stated. No A3 bounds were computed.

**Second reading (added after the sign-off, *exploratory*).** Source: [`lower_bound.md`](results/lower_bound.md) (`specs/completed/nsw-benchmark.md` requirements 8 and 9). This block adds the lower bound on confounding strength of De Bartolomeis et al. (2024) for arm A2 on R. The bound is the smallest Λ that their test does not reject. The test sets the bias bounds at each Λ against the SD of the same difference over the joint replicates (plan 4, D2). Λ\* and Λ_b above stay as recorded.

| Region | Lower bound | \|b̂\| / sd at Λ = 1 | Λ\* on record | Λ_b on record | Label |
|---|---|---|---|---|---|
| R | 1.0000 | 0.1880 | 1.0752 | 1.0225 | bound and ratio *estimate*s, *exploratory*. Λ\* and Λ_b as recorded above, *estimate*s. |

- **At this sample size the trial cannot detect confounding on R** (*exploratory*). The test accepts Λ = 1, which is no confounding. At Λ = 1 it rejects only for a bias larger than about \$1,167 on R (*estimate*, *exploratory*).
- A bound of 1 does not show that A2 is unconfounded. The paper's guarantee is one-sided. A bound of 1 always satisfies it and is no evidence against confounding.
- The bound lies below Λ_b on R (*exploratory*). Λ_b uses point bounds with no sampling error. The lower bound adds the sampling error of b̂.
- The paper flags a study as confounded when the bound exceeds the smallest Λ at which the sensitivity interval contains zero. Here that Λ is Λ\*. The bound on R does not exceed Λ\*, so the flag is off on R (*exploratory*).
- The paper's conditions were checked before the bound was reported (`lower_bound.md`, "Paper check"). Support inclusion holds by construction, given the lottery and the region rule (memo D2, *assumption*s). Overlap of the treated men by comparison men does not hold in the sample. On R, 2 of 154 treated men have `re74` above every comparison man's value (*estimate*, *exploratory*). The A2 model gives them finite odds by extrapolation. For such men the authors call the bound "optimistic".
- **Λ\* wording (R9).** Λ also absorbs misspecification of the logistic odds model (see the caveats above). So a Λ\* near 1 means that the A2 interval is fragile to any departure, not to confounding alone.

### Omitted-variable bias for a regression coefficient (optional)

Source: [`results/ovb.md`](results/ovb.md). This is the analysis of Cinelli and Hazlett (2020), with the 1975 earnings terms as the benchmark covariates. Its target is the coefficient β of A in least squares of RE78 on A and phi. The regression covers the 154 retained treated men and the 3,979 retained CPS men on R. It describes β, not arm A2. After G5, the same analysis was set beside Imbens and Xu's Figure B3, with `re75` alone as a second benchmark ("Omitted-variable bias beside Figure B3").

- β = \$1,114, standard error \$593, t = 1.877 (*estimate*s).
- Robustness value RV = 0.0288. With the α = 0.05 test, RV is 0 (*estimate*s).
- With a confounder as strong as the 1975 earnings terms (k_D = k_Y = 1, *assumption*), the adjusted coefficient is −\$386, standard error \$571 (*estimate*s).

**Caveats** (G4_SUMMARY open point 5, accepted by Lowell at L7):

- β is the ATT only when three conditions hold (*assumption*s): unconfoundedness given phi, an effect on the treated that does not vary with phi, and a zero second term in the decomposition. The second term is zero when E[Y(0) | phi] or E[A | phi] is linear in phi.
- If neither is linear, the second term need not be 0. `ovb.md` says "is not 0" at this point. The exact statement is "need not be 0".
- The outcome-side bound for the group `re75, re75_2, u75` is an adaptation of the paper's single-covariate bound (*assumption*).

### Resampling and sensitivity (added after the sign-off, *exploratory*)

Sources: [`sharp_bounds.md`](results/sharp_bounds.md) (`specs/completed/nsw-benchmark.md` requirement 19) and [`block_calibration.md`](results/block_calibration.md) (requirement 20). This block adds to the bounds, Λ\*, Λ_b and the calibration of arm A2 at the start of this section. It does not qualify the omitted-variable-bias subsection. Every number in this block is on R and is *exploratory*. Λ\*, Λ_b, the R8 bound and the calibration above stay as recorded. No number here gets a verdict. The same analyses on R_psid are at the end of "PSID-1".

**Sharp bounds (R19).** Dorn and Guo (2023) give sharp bounds for the marginal sensitivity model. The paper was read in full as arXiv v3 (`specs/nsw-refrences.md`). At each Λ, each comparison man's A2 odds weight still moves by a factor in [1/Λ, Λ], as in the frozen bounds. The sharp bounds add two balance constraints from their eq. (33). The moved weights must keep the total odds weight and the odds-weighted fitted quantile of RE78 at their values under the A2 fit. The quantile model is a linear quantile regression of RE78 on phi among the comparison men. It is fit at τ = 1/(1 + Λ) for ν⁻ and at τ = Λ/(1 + Λ) for ν⁺, the lower and upper point bounds on the A2 control mean (*assumption*s). The run reuses the frozen stratified replicates, 2,000 with seed 20261209, and refits the A2 model and both quantile models in each (plan 6, D2). On R it kept 2,000 replicates, and 0 failed, as in the step file (`sharp_bounds.md:24`, *exploratory*).

| Region | Λ\* frozen | Λ\* sharp | Λ_b frozen | Λ_b sharp | R8 bound frozen | R8 bound sharp | Label |
|---|---|---|---|---|---|---|---|
| R | 1.0752 | 1.0964 | 1.0225 | 1.0303 | 1.0000 | 1.0000 | *estimate*s. Λ\* and Λ_b frozen as recorded. R8 bounds and sharp values *exploratory* |

Source: `sharp_bounds.md:66`. Λ\* and Λ_b are bisected to 0.001 (`sharp_bounds.md:26`, *assumption*).

- **At this sample size the trial cannot detect confounding on R, under the frozen and under the sharp bounds** (*exploratory*). The R8 bound is 1 under both (`sharp_bounds.md:71`). At Λ = 1 every weight factor is 1, so the sharp test is the frozen test, and it accepts Λ = 1. A bound of 1 is no evidence that A2 is unconfounded.
- On R, the sharp Λ\* is 1.0964 and the frozen Λ\* is 1.0752. The sharp Λ_b is 1.0303 and the frozen Λ_b is 1.0225 (`sharp_bounds.md:73`, *exploratory*). The sharp bounds lie inside the frozen ones at each Λ, so each sharp value is at least the frozen one, up to the bisection tolerance (`sharp_bounds.md:69`).
- **Λ\* wording (R9).** Λ also absorbs misspecification of the logistic odds model. So a Λ\* near 1 means that the A2 interval is fragile to any departure, not to confounding alone.

All values in the table are *estimate*s, in dollars of RE78 (`sharp_bounds.md:90–94`). The frozen columns are as recorded in `sensitivity.md:25–29`. CI_Λ is the 95% interval on the A2 ATT over the kept replicates.

| Region | Λ | ν⁻ frozen | ν⁻ sharp | ν⁺ frozen | ν⁺ sharp | CI_Λ frozen | CI_Λ sharp | 0 in CI_Λ, frozen / sharp | Label |
|---|---|---|---|---|---|---|---|---|---|
| R | 1 | \$4,983.53 | \$4,983.53 | \$4,983.53 | \$4,983.53 | [\$370.92, \$3,552.70] | [\$370.92, \$3,552.70] | no / no | frozen as recorded, sharp *exploratory* |
| R | 1.25 | \$3,917.68 | \$4,177.17 | \$6,161.29 | \$5,879.12 | [−\$813.12, \$4,591.19] | [−\$557.94, \$4,338.02] | yes / yes | frozen as recorded, sharp *exploratory* |
| R | 1.5 | \$3,158.33 | \$3,582.57 | \$7,179.82 | \$6,678.11 | [−\$1,873.00, \$5,302.97] | [−\$1,465.80, \$4,897.93] | yes / yes | frozen as recorded, sharp *exploratory* |
| R | 2 | \$2,161.29 | \$2,768.69 | \$8,934.67 | \$8,037.35 | [−\$3,647.49, \$6,231.83] | [−\$3,010.82, \$5,646.03] | yes / yes | frozen as recorded, sharp *exploratory* |
| R | 3 | \$1,178.36 | \$1,887.14 | \$11,535.00 | \$10,146.79 | [−\$6,208.87, \$7,132.78] | [−\$5,210.27, \$6,487.91] | yes / yes | frozen as recorded, sharp *exploratory* |

- On R, at Λ = 1 the sharp point bounds and CI_Λ equal the frozen ones exactly. At each larger grid Λ they lie inside the frozen ones (`sharp_bounds.md:114`, *exploratory*).
- **What is guaranteed here.** Dorn and Guo's sharpness and coverage results are their Theorems 3 and 4. They need their Condition 2: a bounded conditional density of the outcome that is positive near both quantiles. RE78 has a point mass at zero, which breaks Condition 2. So on R only the Λ = 1 equality and the nesting inside the frozen bounds are guaranteed, and both are algebraic. It is not shown that the sharp bounds are sharp for RE78, or that the sharp CI_Λ covers the identified set (*assumption*, `sharp_bounds.md:78`).
- **The correction.** Their correction, "Correction", *Journal of the American Statistical Association* 119(548), 3188, was read on 2026-12-31. It changes only the description of two simulation designs on page 2653, not the estimator, the quantile model or the tie rule. So nothing here changes (`sharp_bounds.md:80`).
- **The solver.** HiGHS solves the quantile and the sharp-bound linear programs (LPs) with presolve off. When that first solve is not optimal, the run solves the LP once more with presolve on, and it stops if that solve is not optimal either. The run did not record whether any LP needed the retry (`sharp_bounds.md:17–21`).
- **The search.** The sharp CI_Λ need not be monotone in Λ, because the quantile models are refit at a new τ for each Λ. So on R the sharp Λ\* comes from a bisection between the frozen Λ\*, 1.0752, and 1.25, the first grid Λ whose sharp CI_Λ holds 0 (`sharp_bounds.md:73`, *exploratory*). This bracket departs from plan G7, whose search starts at Λ = 1 (plan 6, D6). The sharp Λ_b and the R8 bounds use the bracket of plan G7.
- On R, the run also checked 10 evenly spaced Λ below the sharp Λ\* and 10 below the sharp Λ_b (`sharp_bounds.md:116`, *exploratory*). Below the sharp Λ\*, no checked Λ has 0 in the sharp CI_Λ. Below the sharp Λ_b, no checked Λ has sharp point bounds that hold the retained control mean, \$4,871.65 (`benchmark.md:26`).

**Block calibration (R20).** The calibration above leaves out the 1975 earnings terms. R20 repeats it for eight covariate blocks, one per source covariate (plan 6, D3, *assumption*s). For each block, the A2 logistic model is refit on phi without the block's terms. For each retained comparison man, r_j is his A2 odds on the full phi over his A2 odds on the reduced phi. The `re75` block leaves out `re75`, `re75_2` and `u75`, so its r_j is the frozen calibration ratio above. On R, its row reproduces the frozen calibration at the printed digits (`block_calibration.md`, check 2, *exploratory*). The run read covariates only and loaded no outcome.

`spread_centered` is the median over the comparison men of max(r/g, g/r), with g the geometric mean of r. It is the median factor by which a man's r_j lies above or below g. It is 1 when r is constant, and never below 1 (`block_calibration.md`, header and "Reading").

R20 adapts the leave-one-covariate-out calibration of Masten, Poirier and Zhang (2024), read in full (`specs/nsw-refrences.md`), in three ways. It leaves out blocks of covariates, not single covariates. It measures the shift on the odds scale of the marginal sensitivity model, not on the probability scale of c-dependence. It works on the project's regions, not on the paper's PSID-1 subsample. No value or conclusion of the paper is used here (`block_calibration.md`).

All values in the table are *estimate*s, *exploratory*, over the 3,979 retained comparison men on R, and they have no unit (`block_calibration.md:63–70`, count at `:39`). On R, the frozen Λ\* is 1.0752, as recorded (`sensitivity.md:35`). The sharp Λ\* is 1.0964, *exploratory* (`sharp_bounds.md:66`).

| Region | Block | Terms left out | `spread_centered` | Frozen Λ\* against it | Sharp Λ\* against it | Share of r_j in [1/Λ\*, Λ\*], frozen Λ\* | Same share, sharp Λ\* | Label |
|---|---|---|---|---|---|---|---|---|
| R | `age` | `age`, `age2` | 1.54983 | below | below | 0.0673536 | 0.084192 | *exploratory* |
| R | `educ` | `educ`, `educ2` | 1.2398 | below | below | 0.213119 | 0.252325 | *exploratory* |
| R | `black` | `black` | 2.93416 | below | below | 0.0261372 | 0.030661 | *exploratory* |
| R | `hisp` | `hisp` | 1.34939 | below | below | 0.226439 | 0.241518 | *exploratory* |
| R | `married` | `married` | 1.51781 | below | below | 0.156069 | 0.173159 | *exploratory* |
| R | `nodegree` | `nodegree` | 1.1777 | below | below | 0.221664 | 0.312893 | *exploratory* |
| R | `re74` | `re74`, `re74_2`, `u74` | 1.41588 | below | below | 0.0663483 | 0.0826841 | *exploratory* |
| R | `re75` | `re75`, `re75_2`, `u75` | 1.35541 | below | below | 0.207841 | 0.246796 | *exploratory* |

- **Reading** (`block_calibration.md:89–100`). On R, the frozen Λ\*, 1.0752, and the sharp Λ\*, 1.0964, lie below `spread_centered` for each of the eight blocks (*exploratory*). The reading makes no other comparison and sets no threshold.
- Like the frozen calibration, the reading is informal. An unmeasured factor need not relate to the covariates as a block does (*assumption*).
- **Λ\* wording (R9).** Λ also absorbs misspecification of the logistic odds model. So a Λ\* near 1 means that the A2 interval is fragile to any departure, not to confounding alone.

### Second region (added after the sign-off, *exploratory*)

Source: [`odds_region.md`](results/odds_region.md), section "R8 and R9" (`specs/completed/nsw-benchmark.md` requirement 21). This block gives Λ\*, Λ_b and the R8 lower bound for arm A2 on R_O, R21's second region for CPS-SSA-1 (see "The benchmark and the verdicts"). It does not qualify the omitted-variable-bias subsection. Every number in this block is on R_O and is *exploratory*. The frozen Λ\* and Λ_b on R and the R8 bound on R stay as recorded. They appear below only as the frozen counterpart. The methods are the frozen bounds of this section. No sharp bounds or block calibration ran on R_O (plan 7, D1). No number here is a verdict.

| Region | Kept A2 refits | Failed A2 refits | Λ\* | Λ_b | R8 lower bound | Label |
|---|---|---|---|---|---|---|
| R_O | 1,996 | 4 | 1.0000 | 1.0947 | 1.0000 | *estimate*s, *exploratory* |
| R (frozen counterpart) | – | – | 1.0752 | 1.0225 | 1.0000 | as recorded above |

- On R_O, the A2 refit failed in 4 of 2,000 replicates, below the G10 limit of 20. The 1,996 kept replicates give Λ\*, Λ_b and the R8 bound (*exploratory*). None of the three is a verdict.
- **At this sample size the trial cannot detect confounding on R_O** (*exploratory*). The R8 lower bound on R_O is 1. The test does not reject the hypothesis of no confounding at Λ = 1. The fine-grid check has nothing to test. A bound of 1 is no evidence that A2 is unconfounded.
- **The overlap check fails on R_O** (*estimate*, *exploratory*). `odds_region.md` names it the support inclusion of Proposition 3.2 (`lower_bound.support_inclusion`). It is the covariate-only check that the second reading above calls overlap of the treated men by comparison men. On R_O it fails on `re74`: the treated range [0, 35040.1] is not inside the comparison range [0, 25862.3]. The ranges of `age`, `educ` and `re75` are inside. The bound is still reported, because the check is a diagnostic beside the bound, not a stop (plan 4, D6). Frozen counterpart: the same check fails on R, where 2 of 154 treated men have `re74` above every comparison man's value (see the second reading above).
- On R_O, Λ\* is 1.0000 and Λ_b is 1.0947 (*estimate*s, *exploratory*). Λ_b uses point bounds with no sampling error.
- **Λ\* wording (R9).** Λ also absorbs misspecification of the logistic odds model. So a Λ\* near 1 means that the A2 interval is fragile to any departure, not to confounding alone. On R_O the interval contains zero before any departure.
- On R_O, the A2 refits equal the stored step draws (`odds_region.md`, "Reproduction checks").

## The benchmark and the verdicts

Source: [`results/benchmark.md`](results/benchmark.md). Region R. This is spec §8.3 step 6, the first read of the experimental controls' 1978 earnings. `BLINDED_STATEMENT.md` was on `main` before the first load (`benchmark.md`, [`ACCESS_LOG.md`](ACCESS_LOG.md)).

**The benchmark** (*estimate*s).

| Quantity, region R | Point | 90% interval | 95% interval |
|---|---|---|---|
| Retained treated mean | \$6,909 | [\$5,817, \$8,075] | [\$5,677, \$8,325] |
| Retained control mean | \$4,872 | [\$4,234, \$5,522] | [\$4,138, \$5,676] |
| Benchmark: treated mean minus control mean | \$2,037 | [\$816, \$3,433] | [\$593, \$3,624] |
| Regression-adjusted benchmark (check only) | \$1,991 | [\$711, \$3,374] | [\$493, \$3,691] |

The two benchmarks differ by \$46. The bootstrap SD of the benchmark is \$802. The gap is smaller than the SD, so the freeze's flag does not apply (freeze §2, plan G9). Verdicts use the unadjusted benchmark.

**Bias b̂ by arm** (*estimate*s). b̂ is the arm's ATT minus the benchmark, in the same replicate. So each b̂ interval includes the sampling variance of the controls.

| Arm | b̂ | 90% interval | 95% interval | Verdict |
|---|---|---|---|---|
| A0 | −\$4,016 | [−\$4,693, −\$3,347] | [−\$4,814, −\$3,143] | none |
| A1 | −\$737 | [−\$1,539, \$83] | [−\$1,687, \$263] | none |
| A2 (primary) | −\$112 | [−\$1,071, \$899] | [−\$1,259, \$1,050] | agrees within δ |
| A3 | −\$383 | [−\$1,280, \$538] | [−\$1,467, \$731] | none |
| A4 | −\$372 | [−\$1,354, \$617] | [−\$1,587, \$807] | none |
| A6 | \$193 | [−\$722, \$1,154] | [−\$900, \$1,305] | agrees within δ |
| A5 (posterior, see above) | −\$1,488 | [−\$2,233, −\$795] | [−\$2,401, −\$670] | none (spec §8.2) |

- A2: the 95% interval contains 0, so it is not "inconsistent". The 90% interval lies inside [−\$3,400, \$3,400], so it "agrees within δ".
- A6: the same holds.
- δ = \$3,400 is half of LaLonde's \$6,800 cost per non-AFDC trainee (freeze §2). δ is an *assumption*.
- No multiplicity correction is applied. The two verdicts answer two pre-registered questions, one for each identifying assumption (spec §8.2).
- The A5 interval is a posterior interval with the control mean held fixed. It is not on the footing of the other rows.

**Second reading (added after the sign-off, *exploratory*).** Source: [`second_readings.md`](results/second_readings.md), sections "R5" and "R6" (`specs/completed/nsw-benchmark.md` requirements 5 and 6). It reads the A2 and A6 verdicts on R again. The frozen verdicts in the table above stay as recorded. The same readings on R_psid, R_L and R_N are at the end of the sections "PSID-1", "LaLonde's full male sample" and "The 2×2 sample decomposition".

**Correspondence labels (R5).** Each verdict label names one outcome of a correspondence test. That test combines a test of difference with a test of equivalence.

- "agrees within δ" is equivalence.
- "inconsistent" is difference.
- "inconsistent, agrees within δ" is trivial difference.
- "inconclusive" is indeterminacy.

The outcome names come from Steiner and Wong (2018) (Table 1, page 227, read in full on 2026-12-31, see `specs/nsw-refrences.md`). They are named here as the source of the labels, not as support. On R, A2 and A6 both map to equivalence (*exploratory*). This report differs from their advice in two ways. First, they read a trivial difference as a failure to replicate the experiment (page 228), and they give the difference test priority (page 241). This report keeps both parts of the frozen verdict: the bias differs from zero, and it is within δ. Only A2 on R_L has this label. Second, they recommend a margin of 0.1 standard deviations or less (page 241). The margins here are in dollars. δ and the net-of-transfer margin come from program cost, and each is more than twice 0.1 standard deviations of 1978 earnings (arithmetic from LaLonde 1986, Table 3, page 608). The sign-preserving margin comes from the benchmark. A wider margin makes the equivalence label easier to reach. So "equivalence" here means only that the bias is within the dollar margin.

**Three readings beside δ (R6).** Each margin takes the place of δ in the frozen rule, with the same 90% and 95% intervals of b̂.

- The net-of-transfer margin is \$1,350. It is half of LaLonde's \$2,700 cost with wages treated as a transfer. The \$2,700 is in note 6 of LaLonde (1986), page 605, in 1982 dollars, for the trainees outside the AFDC group (read on 2026-12-31).
- The sign-preserving margin is the size of the benchmark point on the same region: \$2,037 on R (*estimate*, *exploratory*).
- Two agreement measures follow Wang et al. (2023). The first asks whether the effect estimate lies inside the benchmark's 95% interval. The second asks whether the standardized difference is below 1.96 in size.
- Wang et al. divide the difference of two independent estimates by the root of their summed variances. Here the standardized difference is b̂ over the SD of its joint replicates. The estimate and the benchmark share the treated men, so the measure is an adaptation, not the authors' test.

| Region | Arm | Frozen verdict (\$3,400) | At \$1,350 | At the sign margin | Effect in the benchmark's 95% interval | Standardized difference (finite replicates) | Below 1.96 | Label |
|---|---|---|---|---|---|---|---|---|
| R | A2 | agrees within δ | agrees within δ | agrees within δ | yes | −0.19 (2,000) | yes | *exploratory* |
| R | A6 | agrees within δ | agrees within δ | agrees within δ | yes | 0.34 (2,000) | yes | *exploratory* |

On R, A2 and A6 agree with the benchmark under every reading (*exploratory*).

**The smallest margin for equivalence.** Steiner and Wong (2018) ask for this margin when a result is indeterminate (pages 241 and 243). Here it is the larger end, in size, of the 90% interval of b̂. It is the narrowest margin at which the reading turns from "inconclusive" to "agrees within δ". This report gives it for each arm and region with an "inconclusive" reading at \$1,350 or at the sign margin. R has none. The margin is arithmetic from the printed interval and is rounded like it. It describes the precision of b̂. It is not a margin chosen in advance, so it gives no new verdict.

**New estimate (added after the sign-off, *exploratory*).** Source: [`new_estimates.md`](results/new_estimates.md), sections "R13" and "R14" (`specs/completed/nsw-benchmark.md` requirements 13 and 14). Every estimate in this block is on R and is *exploratory*. The frozen verdicts in the table above stay as recorded. The same estimates on R_psid, R_L and R_N are at the end of the sections "PSID-1", "LaLonde's full male sample" and "The 2×2 sample decomposition".

The run reused the frozen bootstrap: 2,000 stratified replicates with seed 20261209 (*assumption*s). Before it wrote, it reproduced the stored A2 and A6 columns in each replicate (`new_estimates.md`, "Checks before any file was written"). These results get intervals and failed counts, and no verdict (plan 5, D2).

**The bias with the controls as pseudo-treated (R13).** The comparison men are reweighted to the experimental controls' covariates by A2's odds weights on phi. The pseudo-treated b̂ is the controls' mean RE78 minus that weighted mean. The gap is the pseudo-treated weighted mean minus the frozen A2 weighted mean, from the two fits. The gap measures chance imbalance between the two experimental arms. Over the lottery, chance imbalance adds no bias. Given the realized assignment, it is a fixed offset, and the gap estimates it. Both statements need the rule that decides whose earnings are observed to be the same in both arms (*assumption*). In each replicate, b̂ of A2 = pseudo-treated b̂ + gap.

**An adjusted benchmark that keeps the cancellation (R14).** `bench_or` is the treated mean minus the controls' least-squares outcome model on phi, averaged over the treated men's covariates. So the treated mean still cancels in a bias contrast. `bench_or` is not `bench_adj`, the regression-adjusted benchmark in the table above. `bench_adj` is the pooled regression of RE78 on [1, A, phi] among the NSW men (plan 2, G9), a check only. Requirement 14 rejects `bench_adj` for bias contrasts, because it breaks the cancellation. The form of `bench_or` is used on its algebra, with no citation. A replicate in which the controls' regression is singular counts as failed for `bench_or`.

| Requirement | Region | Quantity | Point | 90% interval | 95% interval | Failed replicates | Label |
|---|---|---|---|---|---|---|---|
| R13, R14 | R | b̂ of A2 (frozen arm) | −\$111.87 | [−\$1,071.43, \$898.62] | [−\$1,259.45, \$1,050.10] | 0 | frozen *estimate*, reprinted by the *exploratory* run |
| R13 | R | pseudo-treated b̂ | −\$144.74 | [−\$1,268.59, \$1,034.05] | [−\$1,484.17, \$1,256.98] | 0 | *estimate*, *exploratory* |
| R13 | R | gap: cm_pt − cm_A2 | \$32.87 | [−\$673.38, \$735.49] | [−\$786.17, \$857.75] | 0 | *estimate*, *exploratory* |
| R14 | R | benchmark: treated mean minus control mean | \$2,037.30 | [\$816.06, \$3,433.38] | [\$593.49, \$3,623.54] | 0 | frozen *estimate*, reprinted by the *exploratory* run |
| R14 | R | adjusted benchmark `bench_or` | \$2,114.01 | [\$769.14, \$3,619.65] | [\$551.84, \$3,905.89] | 0 | *estimate*, *exploratory* |
| R14 | R | A2 ATT minus `bench_or` | −\$188.58 | [−\$1,270.20, \$919.52] | [−\$1,545.27, \$1,084.29] | 0 | *estimate*, *exploratory* |
| R14 | R | b̂ of A6 (frozen arm) | \$192.88 | [−\$722.13, \$1,154.40] | [−\$899.96, \$1,305.14] | 0 | frozen *estimate*, reprinted by the *exploratory* run |
| R14 | R | A6 ATT minus `bench_or` | \$116.17 | [−\$973.90, \$1,200.52] | [−\$1,185.20, \$1,391.37] | 0 | *estimate*, *exploratory* |

- The frozen rows repeat to the cent the values that the tables above round to the dollar (R, *exploratory* run).
- On R, b̂ of A2, −\$111.87, equals the pseudo-treated b̂, −\$144.74, plus the gap, \$32.87, on the printed cents (*estimate*s, *exploratory*, `new_estimates.md`, identity table).
- On R, `bench_or` is \$2,114.01 and the pooled `bench_adj` is \$1,991.30 (*estimate*s, *exploratory*). The run checked that the two differ (`new_estimates.md`, assert 4).

### Second region (added after the sign-off, *exploratory*)

Source: [`odds_region.md`](results/odds_region.md) (`specs/completed/nsw-benchmark.md` requirement 21). R21 builds a second region for each sample from the frozen membership model, posterior rule and seeds. The cut is on the membership odds after the sample-size offset is removed. So one cut means the same density ratio in both samples. Lowell picked the density ratio 85.083 on 2026-12-09, before any outcome load on the new regions (`DEVIATIONS.md`, "After G5"). For CPS-SSA-1 it gives c = 0.70305, against the frozen c = 0.9 (*closed form*). The new region is R_O. It holds 110 treated men, 133 controls and 3,979 CPS-SSA-1 men (*estimate*). R_O is not the frozen region R (`odds_region.md`, "The regions and the frozen match"). Only the frozen arms A2 and A6, the benchmark and readings R5, R6 and R8 to R10 ran on R_O. The placebo, R7 and the R11 pre-trend contrast ran on its placebo region R_O,P (plan 7, D1).

Every number in this block is on R_O and is *exploratory*. Each bias contrast uses the estimate, the benchmark and the bias of R_O, in the same replicate. The frozen values and verdicts on R stay as recorded. They appear below only as the frozen counterpart. No number on R_O is compared with a number on R. The rules are those of this section, with δ = \$3,400 (*assumption*). The same analyses on R_O,psid are at the end of "PSID-1".

| Region | Quantity | Point | 90% interval | 95% interval | Failed replicates | Frozen counterpart on R, point | Label |
|---|---|---|---|---|---|---|---|
| R_O | benchmark: treated mean minus control mean | \$1,092 | [−\$224, \$2,356] | [−\$491, \$2,582] | 0 | \$2,037 | *estimate*, *exploratory* |
| R_O | ATT of A2 | \$617 | [−\$492, \$1,799] | [−\$695, \$2,038] | 4 | \$1,925 | *estimate*, *exploratory* |
| R_O | b̂ of A2 | −\$474 | [−\$1,473, \$690] | [−\$1,690, \$916] | 4 | −\$112 | *estimate*, *exploratory* |
| R_O | ATT of A6 | \$1,016 | [−\$129, \$2,149] | [−\$354, \$2,350] | 4 | \$2,230 | *estimate*, *exploratory* |
| R_O | b̂ of A6 | −\$76 | [−\$1,104, \$1,052] | [−\$1,356, \$1,253] | 4 | \$193 | *estimate*, *exploratory* |

- On R_O, A2 and A6 each failed in 4 of 2,000 replicates, below the G10 limit of 20. So their verdicts and readings stand (*exploratory*).

**The verdicts and readings on R_O (R5, R6).** The margins and measures are those of the second reading above. The sign-preserving margin on R_O is \$1,092, the size of the benchmark point there (*estimate*, *exploratory*). The standardized difference is an adaptation, because the bias and the benchmark share the treated men.

| Region | Arm | Failed replicates | Verdict at \$3,400 (frozen rule) | R5 label | At \$1,350 | At the sign margin | Effect in the benchmark's 95% interval | Standardized difference | Below 1.96 | Label |
|---|---|---|---|---|---|---|---|---|---|---|
| R_O | A2 | 4 | agrees within δ | equivalence | inconclusive | inconclusive | yes | −0.71 | yes | *exploratory* |
| R_O | A6 | 4 | agrees within δ | equivalence | agrees within δ | inconclusive | yes | −0.11 | yes | *exploratory* |

- On R_O, A2 and A6 agree within δ under the frozen rule, and both map to equivalence (*exploratory*).
- On R_O, A2 turns "inconclusive" at \$1,350. A6 still agrees within δ there (*exploratory*).
- On R_O, both turn "inconclusive" at the sign margin, \$1,092 (*exploratory*).
- Smallest margin for equivalence on R_O: \$1,473 for A2 and \$1,104 for A6 (arithmetic, *exploratory*).
- Frozen counterpart: on R, A2 and A6 agree with the benchmark under every reading (see the second reading above).

**Bracketing on R_O (R10).** The result of Ding and Li (2019) is in "A2 beside A6".

- On R_O, the benchmark, \$1,092, does not lie between the A2 effect, \$617, and the A6 effect, \$1,016 (*estimate*s, *exploratory*). It lies above both (arithmetic).
- Frozen counterpart: on R, the benchmark lies between the two effects (see "A2 beside A6").
- On R_O, the reading is suggestive because Ding and Li's two testable conditions (Condition 1, stationarity, and Condition 2, stochastic monotonicity; pages 609-610) were not checked here, and the intervals overlap widely.

**Pre-trend gate on A6 on R_O (R11).**

- The pre-trend contrast for R_O is computed on its placebo region R_O,P, as the frozen check ran on R_P (freeze §4, `DESIGN_FREEZE.md:154`). R_O,P was built without `re75`, which is part of the pre-trend outcome.
- On R_O,P, the pre-trend contrast is −\$1,032, with 90% interval [−\$1,837, −\$277], and 0 of 2,000 replicates failed (*estimate*, *exploratory*). The interval excludes zero. So the A6 verdict on R_O is marked "not supported by the pre-trend" (*exploratory*).
- Frozen counterpart: the A6 verdict on R is not marked, because the pre-trend interval on R_P contains zero (see "A2 beside A6").

## The blinded statement beside the benchmark

Lowell wrote [`BLINDED_STATEMENT.md`](BLINDED_STATEMENT.md) after steps 1 to 4 and committed it before step 6. It is his text. This section quotes the two claims that the benchmark can be set against. It reports the comparison in facts only.

The statement opens: "The observational evidence suggests that NSW raised 1978 earnings". It gives the primary estimate as "\$1,925 per treated man, with a 95% bootstrap interval of \$371 to \$3,553".

| Item | In the statement | From the benchmark, region R | Source |
|---|---|---|---|
| Sign of the effect | NSW raised 1978 earnings | Benchmark \$2,037. Its 95% interval [\$593, \$3,624] lies above 0. | `benchmark.md` |
| Primary estimate | A2 ATT \$1,925, 95% interval [\$371, \$3,553] | Benchmark \$2,037. A2 b̂ −\$112, 95% interval [−\$1,259, \$1,050], "agrees within δ". | `benchmark.md` |
| Other adjusted estimates | range \$1,300 to \$2,230 | b̂ of A1, A3, A4 and A6 ranges from −\$737 to \$193 | `benchmark.md` |
| Sensitivity | the 95% interval first includes 0 at Λ = 1.0752 | Λ_b = 1.0225 | `sensitivity.md` |
| Placebo | −\$1,379, inconclusive | The benchmark does not test the placebo. The experimental RE75 contrast on R_P is \$228. | `placebo.md` |

The statement's other sentences concern trust and use, earnings years beyond 1978 and populations outside R. The benchmark gives no figure to set beside them.

The section "Comparison with Imbens and Xu", part "Beside the blinded statement", sets these sentences beside Imbens and Xu's reading.

## A2 beside A6 (done-means 3a)

Sources: [`results/benchmark.md`](results/benchmark.md), [`results/prediction_scores.md`](results/prediction_scores.md) and freeze §2. Region R. Both b̂ come from the same replicates.

**Two expectations, as recorded (plan G12).** This report does not pick one.

1. Spec §5.1 expects A6 to be biased upward if the dip in pre-program earnings is real, and the levels arms to be biased downward. The downward expectation rests on unmeasured disadvantage (memo threat row 1), not on the dip (*assumption*).
2. Lowell's threat-row-2 ruling expects b > 0 for the levels arms from the dip alone (freeze §2, *assumption*).

**Where each b̂ fell** (*estimate*s).

| Arm | b̂ | 95% interval | Side of 0 | Expectation 1 | Expectation 2 (dip alone) |
|---|---|---|---|---|---|
| A2 (levels) | −\$112 | [−\$1,259, \$1,050] | below, interval contains 0 | below (downward) | above (upward) |
| A6 (change) | \$193 | [−\$900, \$1,305] | above, interval contains 0 | above (upward) | no statement for A6 |

- The point values fall on the sides of expectation 1. A2's point value falls on the opposite side from expectation 2.
- Both intervals contain 0. So neither side is established by these data.
- A1, A3 and A4 also have negative point b̂, and their 95% intervals contain 0 as well.
- The gap between A6's b̂ and A2's b̂ is \$305 (arithmetic on the point values). It equals the gap between their ATTs. No interval for this gap was computed.

**What this implies about the dip and about stable differences.**

- A dip would push A6 up. Stable level differences would move the levels arms but cancel in A6, so alone they predict about zero bias for A6. The point values are consistent with stable differences plus an upward push on A6, for example a dip. They are also consistent with no bias in either arm.
- Both b̂ lie within about \$200 of zero, and both 95% intervals are over \$2,000 wide (arithmetic). So these data do not detect a dip effect or a stable-difference effect at this sample size.
- A6's pre-trend check on R_P (−\$465, 95% interval contains 0) is on another region. It is not part of this contrast.

**Second reading (added after the sign-off, *exploratory*).** Source: [`second_readings.md`](results/second_readings.md), sections "R10" and "R11" (`specs/completed/nsw-benchmark.md` requirements 10 and 11). The frozen verdicts stay as recorded.

**Bracketing (R10).** Ding and Li (2019) give a bracketing result for difference-in-differences and lagged-dependent-variable adjustment. Under two testable conditions on the data, the two effects are ordered. The pair brackets the true ATT only if parallel trends holds, or ignorability given the lagged outcome holds. Here A6, the change arm, takes the difference-in-differences role. A2, a levels arm that conditions on 1975 earnings, takes the lagged-outcome role.

- On R, the benchmark, \$2,037, lies between the A2 effect, \$1,925, and the A6 effect, \$2,230 (*estimate*s, *exploratory*).
- On R, the reading is suggestive because Ding and Li's two testable conditions (Condition 1, stationarity, and Condition 2, stochastic monotonicity; pages 609-610) were not checked here, and the intervals overlap widely.

**Pre-trend gate on A6 (R11).** The gate marks an A6 verdict "not supported by the pre-trend" when the 90% interval of the pre-trend contrast excludes zero. For CPS-SSA-1 the pre-trend contrast is on R_P, not on R.

- On R_P, the pre-trend 90% interval, [−\$1,074, \$159], contains zero (*estimate*, as recorded in "The placebo"). So the A6 verdict on R is not marked: its second reading on R is "pre-trend interval contains zero" (*exploratory*).
- The gate sets the interval on R_P beside the verdict on R. It combines no numbers from the two regions.

**New estimate (added after the sign-off, *exploratory*).** Source: [`new_estimates.md`](results/new_estimates.md), sections "R15" and "R16" (`specs/completed/nsw-benchmark.md` requirements 15 and 16). Every estimate in this block names its region, R or R_P, and is *exploratory*. The frozen verdicts stay as recorded. The doubly robust A6 on R_psid, R_L and R_N is at the end of the sections "PSID-1", "LaLonde's full male sample" and "The 2×2 sample decomposition".

**The doubly robust A6 (R15).** It adds to A6's odds weights on phi_D a least-squares regression of RE78 − RE75 on phi_D among the comparison men. Its control mean has two parts. The first is the treated men's mean of the fitted change. The second is the odds-weighted mean of the comparison men's residual change. This form follows by algebra from the panel estimator of Sant'Anna and Zhao (2020), equations 2.6 and 2.7 (page 8) and 3.1 and 3.2 (pages 12–13). The paper does not print it as a separate equation. The page numbers are those of arXiv v3, read in full (`specs/nsw-refrences.md`).

- Under conditional parallel trends and overlap, their Theorem 1(a) (page 9) needs only one of the two models to be right.
- It is their generic estimator, not the improved one of their Section 3.1 (pages 14–16). The weights come from A2's logit maximum likelihood, and the change model from ordinary least squares.
- With the regression set to zero, it is the frozen A6. The run checked this on the full groups (`new_estimates.md`, check 2).
- It gets the readings of a verdict arm (plan 5, D2). An estimate with more than 20 failed replicates would get no reading (plan 2, G10).

**A6 and the doubly robust A6 on R_P (R16).** R_P is the placebo region, built without 1975 earnings. The benchmark is recomputed on R_P as the retained treated mean minus the retained control mean. Every R_P estimate is against that benchmark. The R_P rows are printed beside the R rows. No difference is taken between the two regions. R_P,psid is not used (plan 5, D1).

| Requirement | Region | Quantity | Point | 90% interval | 95% interval | Failed replicates | Label |
|---|---|---|---|---|---|---|---|
| R15, R16 | R | benchmark: treated mean minus control mean | \$2,037.30 | [\$816.06, \$3,433.38] | [\$593.49, \$3,623.54] | 0 | frozen *estimate*, reprinted by the *exploratory* run |
| R15, R16 | R | ATT of A6 (frozen arm) | \$2,230.17 | [\$983.98, \$3,575.38] | [\$705.35, \$3,823.81] | 0 | frozen *estimate*, reprinted by the *exploratory* run |
| R15, R16 | R | b̂ of A6 (frozen arm) | \$192.88 | [−\$722.13, \$1,154.40] | [−\$899.96, \$1,305.14] | 0 | frozen *estimate*, reprinted by the *exploratory* run |
| R15, R16 | R | ATT of the doubly robust A6 | \$2,111.57 | [\$877.40, \$3,448.66] | [\$610.11, \$3,720.13] | 0 | *estimate*, *exploratory* |
| R15, R16 | R | b̂ of the doubly robust A6 | \$74.27 | [−\$834.33, \$1,042.93] | [−\$1,024.79, \$1,220.19] | 0 | *estimate*, *exploratory* |
| R16 | R_P | benchmark: treated mean minus control mean | \$1,740.83 | [\$582.38, \$2,894.49] | [\$361.63, \$3,085.71] | 0 | *estimate*, *exploratory* |
| R16 | R_P | ATT of A6 (frozen arm) | \$1,945.94 | [\$825.44, \$3,081.15] | [\$652.06, \$3,347.15] | 0 | *estimate*, *exploratory* |
| R16 | R_P | b̂ of A6 (frozen arm) | \$205.11 | [−\$716.92, \$1,181.34] | [−\$933.00, \$1,332.46] | 0 | *estimate*, *exploratory* |
| R16 | R_P | ATT of the doubly robust A6 | \$1,864.60 | [\$744.36, \$2,997.18] | [\$586.64, \$3,253.81] | 0 | *estimate*, *exploratory* |
| R16 | R_P | b̂ of the doubly robust A6 | \$123.76 | [−\$784.93, \$1,086.61] | [−\$1,000.53, \$1,250.39] | 0 | *estimate*, *exploratory* |

The readings of the doubly robust A6 use the margins and measures of "The benchmark and the verdicts". The R5 label is the correspondence label.

| Region | Arm | Failed replicates | Verdict at \$3,400 | R5 label | At \$1,350 | Sign margin | At the sign margin | Effect in the benchmark's 95% interval | Standardized difference (finite replicates) | Below 1.96 | Pre-trend gate (R11) | Label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R | doubly robust A6 | 0 | agrees within δ | equivalence | agrees within δ | \$2,037.30 | agrees within δ | yes | 0.13 (2,000) | yes | pre-trend interval contains zero | *exploratory* |
| R_P | doubly robust A6 | 0 | agrees within δ | equivalence | agrees within δ | \$1,740.83 | agrees within δ | yes | 0.22 (2,000) | yes | pre-trend interval contains zero | *exploratory* |

- On R and on R_P, the doubly robust A6 agrees with the benchmark of its own region under every reading (*exploratory*).
- On R and on R_P, the pre-trend gate reads one record, the pre-trend contrast on R_P (`pretrend.md:20`). Its 90% interval contains zero, so neither reading is marked (*exploratory*).
- The R rows and the R_P rows are set side by side. No difference is taken between them (same-population rule).

## Simulation rows beside the predictions (done-means 3)

Sources: [`sim/TABLE.md`](sim/TABLE.md), "Summary by scenario and arm", and memo section "Prediction scoring". Lowell wrote the predictions in memo section 5 before the simulation ran. The memo records each score as Claude's proposal, under a two-tier rule that Lowell chose. Lowell signed off G2 on 2026-12-06 (memo).

The scenarios (memo, "Simulation scenarios", *assumption*s):

- (a) both levels models correct.
- (b) mass at zero and a nonlinear outcome mean.
- (c) a membership interaction outside phi.
- (d) both models mildly wrong.
- (e) an unmeasured cause of membership and earnings.
- (f) comparison outcomes capped at 26.2.
- (g) a transitory shock to RE75.

The simulation shows how each arm behaved under seven chosen processes. It cannot show that an arm is right on the real data. It does not trim (plan 1 F5). Each cell gives the Monte Carlo bias (*estimate*, \$1,000s), the coverage of the 95% interval (*estimate*), Lowell's prediction and its score. The mean truth ATT is about 2.0 in every scenario (*simulated truth*). Prediction codes: U = approximately unbiased, + = biased upward, − = biased downward, ? = biased, direction uncertain.

| Arm | (a) | (b) | (c) | (d) | (e) | (f) | (g) |
|---|---|---|---|---|---|---|---|
| A0 | −12.3040, 0.000, −: hit | −13.1821, 0.000, −: hit | −11.9051, 0.000, −: hit | −9.5995, 0.000, −: hit | −10.7821, 0.000, −: hit | −11.4121, 0.000, −: hit | −11.1757, 0.000, −: hit |
| A1 | −0.0030, 0.960, U: hit | 1.9248, 0.002, ?: hit | −0.0056, 0.973, U: hit | 0.1990, 0.940, ?: hit | 1.5289, 0.000, +: hit | −0.1693, 0.919, ?: hit | 0.3534, 0.816, +: hit |
| A2 | −0.0055, 0.959, U: hit | 0.0041, 0.973, U: hit | 0.0386, 0.968, ?: hit | 0.0148, 0.973, ?: miss | 1.7901, 0.001, +: hit | −0.0021, 0.960, +: miss | 0.2907, 0.893, +: hit |
| A3 | −0.0036, 0.963, U: hit | 0.0066, 0.972, U: hit | −0.0063, 0.973, U: hit | 0.0603, 0.974, ?: hit | 1.7595, 0.001, +: hit | −0.0002, 0.962, +: miss | 0.3274, 0.875, +: hit |
| A4 | −0.0036, 0.956, U: hit | 0.0063, 0.985, U: hit | −0.0063, 0.965, U: hit | 0.0734, 0.961, ?: hit | 1.7634, 0.001, +: hit | −0.0000, 0.956, +: miss | 0.3280, 0.858, +: hit |
| A5 (Normal) | −0.0065, 0.950, U: hit | 2.0092, 0.010, ?: hit | not run | not run | not run | not run | not run |
| A5B (two-part) | not run | 0.0521, 0.970, not scored | not run | not run | not run | not run | not run |
| A6 | 0.3088, 0.834, +: hit | 0.2641, 0.857, +: hit | 0.3963, 0.791, +: hit | 0.1264, 0.938, ?: hit | 2.0734, 0.000, +: hit | 0.3150, 0.830, +: hit | 0.7199, 0.367, +: hit |

Coverage is rounded to three decimals from TABLE.md. A0 to A4 and A6 have 1,000 replications per scenario. A5 and A5B have 200.

**Where each arm works and where it fails** (from the table above):

- A0 is biased downward by 9.6 to 13.2 (\$1,000s) in every scenario.
- A1 works in (a) and (c). It fails in (b), (e) and (g), and has smaller biases in (d) and (f).
- A2, A3 and A4 work in (a) to (d) and in (f), with biases under 0.08. They fail in (e), which has an unmeasured cause, and in (g), the transitory RE75 shock.
- A5 with the Normal model works in (a) and fails in (b). The two-part model A5B, which the real data selected, has bias 0.0521 in (b) and was not scored. The memo's A5 predictions refer to the Normal model.
- A6 is biased upward in every scenario, including (a). Lowell ruled that A6's bias in (a) is a property of the scenario, not an arm failure (freeze §4). Its bias is largest in (e) and (g).

**Totals** (memo, "Prediction scoring"). 49 rows: 40 hits, 4 misses and 5 not scored. The misses are A2 in (d), and A2, A3 and A4 in (f). Of the 9 bundled claims, 7 are hits and 2 are partial. The 4 comparison claims C1 to C4 are hits.

**Second reading (added after the sign-off, *exploratory*).** Source: [`prediction_rules.md`](results/prediction_rules.md) (`specs/completed/nsw-benchmark.md` requirement 12). It scores the 49 prediction rows of scenarios (a) to (g) again, under two rules side by side (*exploratory*). The memo, the predictions and the totals above stay as recorded. The simulation has scenarios, not regions, so each figure in this block names its scenarios instead of a region.

- The rules (*assumption*s). s is a row's Monte Carlo SE and T its mean true ATT, both in \$1,000s. The first rule is the first draft's single bound, B = max(3s, 0.05 T) (commit `51f1539`). The two-tier rule, which the memo uses, is B_U = max(3s, 0.10 T) for "approximately unbiased" and B_B = 3s for "biased".
- The two-tier rule was chosen after the simulation results were seen. So its total is *exploratory*: 40 hits, 4 misses and 5 not scored, over scenarios (a) to (g).
- The first rule gives 37 hits, 7 misses and 5 not scored over scenarios (a) to (g) (*exploratory*).
- Rows 20, 25 and 26 change score between the rules: A2 in scenario (c), and A3 and A4 in scenario (d) (*exploratory*). Each is a hit under the two-tier rule and a miss under the first rule.
- The bundle verdicts do not change: under each rule, 7 of the 9 bundles over scenarios (a) to (g) hit and 2 are partial (*exploratory*).

### The whole pipeline under simulation (added after the sign-off, *exploratory*)

Source: [`TABLE.md`](sim/stage6/TABLE.md), built from the phase 2 files in `reports/nsw/sim/stage6/` (`specs/completed/nsw-benchmark.md` requirement 24, plan 8). The simulation runs BART trimming, the stratified bootstrap, the three intervals, CI_Λ and the verdict rules for arms A2 and A6. It uses 1,000 replications per scenario and B = 999. Scenarios are `a`, `a_low` and `e_low`. `a_low` is `a` with the selection index scaled by k = 1.5 (*assumption*), which gives a median Kish ESS of A2's odds weights of 167 at q = 0.5 (*estimate*; the real value is 156.2). `e_low` adds the hidden confounder U. It uses the same k = 1.5 as `a_low`, so its median ESS is 326 (`TABLE.md`, "Realized overlap", *estimate*). That is about twice the real 156.2 and outside the 140–175 band. So the `e_low` detection rates below hold at about twice the real effective sample size, not at real overlap. The realized median ESS of `a` is 521 (*estimate*). The spec's "about 1,300" for `a` is a closed-form figure over all 16,437 rows, a different quantity. BART uses the freeze setting, and 85 of the 1,000 `a_low` replications doubled it once. No replication failed in any scenario. All figures below are *estimate*s from the simulation and are *exploratory*. Margins are the frozen \$3,400 and the net \$1,350 (*assumption*s).

- **A2 is nearly unbiased where it should be.** Monte Carlo bias is \$18 in `a` (MC SE \$14) and \$48 in `a_low` at q = 0.5 (MC SE \$17). Under rule D4, `a` counts as zero bias and `a_low` does not.
- **A6 is biased in every scenario, as a known biased arm.** The bias is \$322 in `a`, \$365 in `a_low` at q = 0.5, and \$2,549 in `e_low`. A2 in `e_low` is biased by \$2,317 (*estimate*). That is the hidden-confounder case.
- **Coverage of the simulated truth, percentile interval, nominal 0.95.** A2 covers 0.953 in `a` and 0.946 in `a_low` at q = 0.5 (MC SE about 0.007). A6 covers 0.884 and 0.899, below nominal, because the arm is biased. In `e_low` both arms cover almost never (0.003 and 0.001). The studentized and BCa intervals tell the same story.
- **Verdicts at the frozen margin (percentile interval).** In `a`, A2 says "agrees within delta" 95.0% of the time, which is correct. The other 5.0% are false alarms ("inconsistent + agrees"). In `a_low` at q = 0.5, A2 says "agrees within delta" 94.5% of the time. The other 5.5% ("inconsistent + agrees", MC SE 0.7 points) is its false-alarm rate, because A2 is the sound design there (Lowell's ruling, 2026-12-31). `TABLE.md` marks that outcome "[correct]" in this cell. The mark follows rule D4, which counts A2's \$48 bias as nonzero. It is not the headline reading. A6 gives the correct "inconsistent + agrees" 12.2% of the time in `a_low` and 11.0% in `a`. In `e_low`, the correct outcome is "inconsistent + agrees" at the frozen margin. A2 gives it 68.8% of the time and A6 52.1%. For `e_low` A2 and A6, the other outcomes are "inconsistent" alone (30.9% and 47.8%) and a few missed detections, "agrees within delta" alone (0.3% and 0.1%). The biases (\$2,317 and \$2,549) are inside \$3,400. It is the 90% interval that is not contained in the margin. The detection rate, as the spec defines it, is the rate of "inconsistent" alone or with "agrees": 99.7% for A2 and 99.9% for A6 in `e_low` (frozen margin, percentile interval).
- **Verdicts at the other margins (percentile interval, *estimate*).** At the net \$1,350 margin, A2 in `a_low` at q = 0.5 says "agrees within delta" 61.0% of the time, "inconsistent" 5.5% and "inconclusive" 33.5%. In `e_low` at the net margin, A2 says "inconsistent" 99.7% of the time and A6 99.9%. At the sign-preserving margin, A2 in `a_low` at q = 0.5 says "agrees within delta" 86.7%, "inconsistent" 2.6%, "inconsistent + agrees" 2.9% and "inconclusive" 7.8%. In `e_low` at that margin, A2 says "inconsistent" 85.5% and A6 90.4%, and "inconsistent + agrees" 14.2% and 9.5%. The RCT-DUPLICATE readings are in `TABLE.md`.
- **CI_Λ passes its coverage test at Λ = 1, the only Λ with a pass rule.** At Λ = 1, CI_Λ is the percentile interval of A2, so the test repeats that interval's coverage. It does not show that CI_Λ reaches 95% coverage when there is confounding of a size Λ above 1, so CI_Λ could be too narrow there. `a_low` has no confounding, so its full coverage from Λ = 1.25 does not answer this. Lowell ruled on 2026-12-31 that this evidence discharges the open item of requirement 24. In `a_low` at q = 0.5, the coverage at Λ = 1 is 0.946 (MC SE 0.007), above the threshold 0.95 minus twice its MC SE, 0.936. At Λ = 1.25 and above, CI_Λ covers in every replication of `a`, `a_low` and in `e_low` from Λ = 2. In `e_low`, CI_Λ covers 0.249 at Λ = 1.25 and 0.836 at Λ = 1.5. U is Normal there, so no finite Λ satisfies the model, and those rows are descriptive.
- **The q grid.** In `a_low`, the A2 percentile coverage is 0.949, 0.946 and 0.945 at q = 0.25, 0.5 and 0.75. The A2 bias is \$77, \$48 and \$25. The region keeps more men as q rises (median 168, 176 and 182 treated), and the bias falls as q rises.

**Two points noted at sign-off.** First, the "Realized overlap" block in `TABLE.md` gives each statistic's distribution over replications. Every replication's values are in the phase 2 files, so no separate table is printed. Second, the choices k = 1.5, the freeze BART setting, B = 999 and 1,000 replications were answered by Claude on Lowell's delegation (plan D6). Lowell confirmed them on 2026-12-31. He also ruled that `e_low` keeps k = 1.5, with the limit on its overlap stated above.

**What this cannot show** (R24, critique C33). The rates hold for these three processes and this overlap only. The region is not redrawn inside each bootstrap replicate, so the intervals treat the trimmed region as fixed. The placebo verdict, the A6 pre-trend gate and the A0, A1, A3, A4 and A5 verdicts are not simulated.

## Prediction scores on the real data

Source: [`results/prediction_scores.md`](results/prediction_scores.md). The readings are the plan's default G11, which are Claude's proposals. All figures are *estimate*s.

| Item | Lowell's prediction (memo section 5) | Figures | Score | Status |
|---|---|---|---|---|
| 1 | The unadjusted bias b̂ of A0 on R is negative | A0 b̂ −\$4,016, 95% interval [−\$4,814, −\$3,143] | hit | Lowell ruled hit at L8 (2026-12-07). |
| 2 | The A2 placebo contrast on R_P is negative | −\$1,379, 95% interval [−\$2,334, −\$563] | hit | Lowell ruled hit at L7 (2026-12-07). |
| 3 | A0 is the least-trusted arm overall, and A6 among the adjusted arms | Largest \|b̂\|: A0 \$4,016. Among A1 to A6: A5 \$1,488, then A1 \$737. A6 \$193 is second smallest. | miss (first part hit, second part miss) | Lowell ruled miss at L8 (2026-12-07). |

- Item 3 needs both parts under G11. Lowell scored it as a whole.
- Item 3's prediction is about trust in an assumption. The reading scores the size of one realized bias.

## PSID-1

Source: [`results/psid.md`](results/psid.md), written by `notebooks/nsw_08_psid.py`. Lowell decided on 2026-12-07 that this step runs.

**What changed.** PSID-1 went through the frozen pipeline. Only the threshold c changed: c = 0.8 for PSID-1, against 0.9 for CPS-SSA-1 (spec §8.4, freeze §1). The BART seeds and settings, q, the stability rule, phi, the arms, the bootstrap seed, the A5 priors and seeds and the verdict rules are the frozen ones (*assumption*s).

**Not blinded.** This run came after the CPS-SSA-1 benchmark was opened (spec §8.3 step 6). The outcomes of the experimental controls had already been read. So no PSID-1 result is a blinded result. One outcome load was made, `treated, control, psid` with purpose `G5 PSID-1 run` ([`ACCESS_LOG.md`](ACCESS_LOG.md)).

**Regions.** PSID-1 has its own regions. R_psid holds the estimates, the benchmark and the bias. R_P,psid holds the placebo and the pre-trend check. They are not the CPS-SSA-1 regions R and R_P. The two surveys trim different NSW men, so their benchmarks describe different populations. The tables below set the two surveys side by side. Each number belongs to its own region. A difference between a PSID-1 number and a CPS-SSA-1 number is not a measured quantity, and this report computes none.

| Region | Sample | Kept | Dropped |
|---|---|---|---|
| R_psid | treated | 64 | 121 |
| R_psid | control | 69 | 191 |
| R_psid | PSID-1 | 857 | 1,633 |
| R_P,psid | treated | 71 | 114 |
| R_P,psid | control | 79 | 181 |
| R_P,psid | PSID-1 | 1,051 | 1,439 |

All counts are *estimate*s. A second BART seed changed the status of 1 NSW man in R_psid and of 0 in R_P,psid. The rule allows 5, so no fit was doubled (freeze §5.5). R_psid keeps 133 of 445 NSW men. R keeps 358. The dropped NSW men again had mostly no earnings in 1974 and 1975 (`psid.md`, profile tables). The region digests are in `psid.md` (*closed form*).

**Diagnostics** (*estimate*s, `psid.md`).

- The A2 weights on R_psid have a Kish effective sample size of 51.3 of 857 PSID men. The largest weight share is 0.0967.
- A3 dropped no term, on the full groups or in any replicate.
- A2 failed in 3 of 2,000 replicates on R_psid, and so did A4 and A6. The limit is 20 (plan G10), so the verdicts below stand. The failure count is beside each interval in `psid.md`.
- A2 failed in 44 of 2,000 placebo replicates on R_P,psid. That is more than 20. So the placebo verdict is withheld (see below).

**Placebo and pre-trend check on R_P,psid** (*estimate*s, dollars of RE75).

| Contrast | Region | Point | 90% interval | Failed replicates | Verdict |
|---|---|---|---|---|---|
| A2 placebo contrast, PSID-1 | R_P,psid | −\$2,762 | [−\$3,918, −\$1,585] | 44 of 2,000 | withheld (G10) |
| A2 placebo contrast, CPS-SSA-1 | R_P | −\$1,379 | [−\$2,166, −\$687] | 0 of 2,000 | inconclusive |
| Pre-trend contrast, PSID-1 (RE75 − RE74) | R_P,psid | −\$2,008 | [−\$3,228, −\$819] | 44 of 2,000 | none (spec §8.2) |
| Pre-trend contrast, CPS-SSA-1 (RE75 − RE74) | R_P | −\$465 | [−\$1,074, \$159] | 0 of 2,000 | none (spec §8.2) |

The PSID-1 placebo interval lies wholly below −δ_P = −\$1,000. The freeze §4 rule would read that as a material discrepancy. The verdict is withheld only because the failed replicates exceed the G10 limit. Ruling (Lowell, 2026-12-07): the verdict stays withheld.

**Benchmark, bias and verdicts** (*estimate*s, dollars of RE78). The verdict rules are spec §8.2 with δ = \$3,400 (*assumption*). No multiplicity correction is applied.

| Quantity | Region | Point | 90% interval | 95% interval | Verdict |
|---|---|---|---|---|---|
| Benchmark, PSID-1 | R_psid | \$128 | [−\$1,616, \$2,011] | [−\$2,014, \$2,353] | none (reference) |
| Benchmark, CPS-SSA-1 | R | \$2,037 | [\$816, \$3,433] | [\$593, \$3,624] | none (reference) |
| A2 ATT, PSID-1 | R_psid | −\$848 | [−\$2,868, \$1,014] | [−\$3,248, \$1,391] | none |
| A2 ATT, CPS-SSA-1 | R | \$1,925 | [\$655, \$3,340] | [\$371, \$3,553] | none |
| A2 b̂, PSID-1 | R_psid | −\$976 | [−\$3,137, \$1,034] | [−\$3,560, \$1,382] | agrees within δ |
| A2 b̂, CPS-SSA-1 | R | −\$112 | [−\$1,071, \$899] | [−\$1,259, \$1,050] | agrees within δ |
| A6 b̂, PSID-1 | R_psid | \$266 | [−\$1,468, \$1,990] | [−\$1,794, \$2,324] | agrees within δ |
| A6 b̂, CPS-SSA-1 | R | \$193 | [−\$722, \$1,154] | [−\$900, \$1,305] | agrees within δ |

- The PSID-1 benchmark on R_psid is small, and its interval contains zero. The 133 retained NSW men are a different population from the 358 in R.
- Both PSID-1 verdicts are "agrees within δ". Neither 95% interval excludes zero.
- The other PSID-1 b̂ values on R_psid are: A0 −\$7,978, A1 −\$1,852, A3 −\$1,868 and A4 −\$1,497 (no verdict, `psid.md`).
- The regression-adjusted benchmark on R_psid is \$12. Its gap to the benchmark is smaller than the benchmark's bootstrap SD of \$1,095, so the G9 flag does not apply.

**A5 on R_psid** (no verdict, spec §8.2). The switch rule did not fire on PSID-1. Among the 72 near-treated PSID men (N25), the share of zeros was 0.333. The Normal model's 90% interval was [0.181, 0.361]. So the Normal baseline was kept. On CPS-SSA-1 the rule switched to the two-part model. The sampler had a largest R-hat of 1.00228 and no divergences.

| Quantity | Region | Posterior mean | 90% interval | Label |
|---|---|---|---|---|
| A5 control mean, PSID-1 | R_psid | \$7,577 | [\$6,233, \$8,899] | *estimate* |
| A5 ATT, PSID-1 | R_psid | −\$1,588 | [−\$3,340, \$173] | *exploratory* |
| A5 b̂ line, PSID-1 | R_psid | −\$1,711 | [−\$3,033, −\$367] | *estimate*, no verdict |

The b̂ line is the retained control mean on R_psid minus each control-mean draw.

**Sensitivity of the A2 ATT on R_psid** (*estimate*s). The A2 refit failed in 3 of 2,000 replicates. Those replicates are left out of CI_Λ.

- Λ\* = 1. CI_1, [−\$3,248, \$1,391], already contains 0. On CPS-SSA-1, Λ\* = 1.0752.
- Λ_b = 1.1738. On CPS-SSA-1, Λ_b = 1.0225.

**Reading.** On PSID-1, A2 and A6 both agree with the benchmark within δ. The benchmark on R_psid is close to zero and imprecise. No adjusted arm on R_psid has a 95% interval that excludes zero (`psid.md`). The PSID-1 diagnostics are poorer: a placebo far below −δ_P, a negative pre-trend contrast, a small effective sample size and many failed placebo replicates (spec §8.4 asks for them even when poor).

**Second reading (added after the sign-off, *exploratory*).** Sources: [`second_readings.md`](results/second_readings.md) and [`lower_bound.md`](results/lower_bound.md) (`specs/completed/nsw-benchmark.md` requirements 6 and 8 to 11). The frozen verdicts above stay as recorded. Each number in this block names its region: R_psid for the arms and the benchmark, and R_P,psid for the pre-trend contrast.

**Three readings beside δ (R6).** The margins and measures are those of "The benchmark and the verdicts". The sign-preserving margin on R_psid is \$128, the size of the benchmark point there (*estimate*, *exploratory*).

| Region | Arm | Frozen verdict (\$3,400) | At \$1,350 | At the sign margin | Effect in the benchmark's 95% interval | Standardized difference (finite replicates) | Below 1.96 | Label |
|---|---|---|---|---|---|---|---|---|
| R_psid | A2 | agrees within δ | inconclusive | inconclusive | yes | −0.77 (1,997) | yes | *exploratory* |
| R_psid | A6 | agrees within δ | inconclusive | inconclusive | yes | 0.25 (1,997) | yes | *exploratory* |

- On R_psid, both verdicts turn "inconclusive" at the two narrower margins (*exploratory*). Their 90% intervals of b̂ do not lie inside either margin, and their 95% intervals contain zero.
- Smallest margin for equivalence on R_psid: \$3,137 for A2 and \$1,990 for A6 (arithmetic, *exploratory*).
- The standardized difference on R_psid uses the 1,997 replicates in which A2 and A6 did not fail (*exploratory*).
- Correspondence labels (R5): on R_psid, A2 and A6 both map to equivalence (*exploratory*).

**Lower bound on confounding strength (R8).** The method is the one in "Sensitivity analysis". It uses the 1,997 replicates on R_psid in which the A2 refit did not fail (*exploratory*).

| Region | Lower bound | \|b̂\| / sd at Λ = 1 | Λ\* on record | Λ_b on record | Label |
|---|---|---|---|---|---|
| R_psid | 1.0000 | 0.7694 | 1.0000 | 1.1738 | bound and ratio *estimate*s, *exploratory*. Λ\* and Λ_b as recorded above, *estimate*s. |

- **At this sample size the trial cannot detect confounding on R_psid** (*exploratory*). The test accepts Λ = 1, which is no confounding. At Λ = 1 it rejects only for a bias larger than about \$2,486 on R_psid (*estimate*, *exploratory*).
- A bound of 1 does not show that A2 is unconfounded on R_psid. The bound lies below Λ_b on R_psid (*exploratory*). Λ_b uses point bounds, and the lower bound adds the sampling error of b̂. The bound does not exceed Λ\*, so the paper's flag for a confounded study is off on R_psid (*exploratory*).
- Overlap does not hold in the sample. On R_psid, 3 of 64 treated men lie outside the comparison men's support (*estimate*, *exploratory*). Two are in a pattern of the binary covariates with no comparison man. One is younger than every comparison man. The authors call the bound "optimistic" for such men.

**Λ\* wording (R9).** Λ\* = 1 on R_psid, as recorded above. Λ also absorbs misspecification of the logistic odds model. So a Λ\* near 1 means that the A2 interval is fragile to any departure, not to confounding alone. On R_psid the interval contains zero before any departure.

**Bracketing (R10).** The result of Ding and Li (2019) is in "A2 beside A6".

- On R_psid, the benchmark, \$128, lies between the A2 effect, −\$848, and the A6 effect, \$395 (*estimate*s, *exploratory*).
- On R_psid, the reading is suggestive because Ding and Li's two testable conditions (Condition 1, stationarity, and Condition 2, stochastic monotonicity; pages 609-610) were not checked here, and the intervals overlap widely.

**Pre-trend gate on A6 (R11).**

- On R_P,psid, the pre-trend 90% interval, [−\$3,228, −\$819], excludes zero (*estimate*, as recorded above). So the A6 verdict on R_psid is marked "not supported by the pre-trend" (*exploratory*).
- The pre-trend run on R_P,psid failed in 44 of 2,000 replicates, above the G10 limit of 20 (*exploratory*). The gate is applied with this count beside it (plan 4, D5).
- The frozen A6 verdict on R_psid, "agrees within δ", stays as recorded.

**Placebo (R7 not applied).** The PSID-1 placebo on R_P,psid gets no second reading. Its verdict stays withheld under G10, by Lowell's ruling (plan 4, D4).

**New estimate (added after the sign-off, *exploratory*).** Sources: [`new_estimates.md`](results/new_estimates.md), sections "R13" to "R15", and [`a5_both.md`](results/a5_both.md) (`specs/completed/nsw-benchmark.md` requirements 13 to 15 and 17). Every estimate in this block is on R_psid and is *exploratory*. The one exception is the pre-trend contrast, which is on R_P,psid. The frozen verdicts above stay as recorded. The methods are those of "The benchmark and the verdicts" (R13, R14), "A2 beside A6" (R15) and "Arm A5 under the Bayesian reporting rule" (R17).

**R13 to R15 on R_psid.** The failed counts print beside each row, as `new_estimates.md` gives them.

| Requirement | Region | Quantity | Point | 90% interval | 95% interval | Failed replicates | Label |
|---|---|---|---|---|---|---|---|
| R13, R14 | R_psid | b̂ of A2 (frozen arm) | −\$976.08 | [−\$3,136.72, \$1,033.64] | [−\$3,560.29, \$1,381.84] | 3 | frozen *estimate*, reprinted by the *exploratory* run |
| R13 | R_psid | pseudo-treated b̂ | −\$930.12 | [−\$3,136.63, \$1,098.71] | [−\$3,569.54, \$1,483.23] | 0 | *estimate*, *exploratory* |
| R13 | R_psid | gap: cm_pt − cm_A2 | −\$45.96 | [−\$2,178.47, \$2,134.70] | [−\$2,621.86, \$2,635.91] | 3 | *estimate*, *exploratory* |
| R14 | R_psid | benchmark: treated mean minus control mean | \$128.37 | [−\$1,616.25, \$2,010.52] | [−\$2,014.28, \$2,352.77] | 0 | frozen *estimate*, reprinted by the *exploratory* run |
| R14 | R_psid | adjusted benchmark `bench_or` | −\$93.65 | [−\$2,271.74, \$2,791.40] | [−\$2,934.95, \$3,580.05] | 0 | *estimate*, *exploratory* |
| R14 | R_psid | A2 ATT minus `bench_or` | −\$754.06 | [−\$3,834.80, \$1,656.05] | [−\$4,480.38, \$2,183.70] | 3 | *estimate*, *exploratory* |
| R14 | R_psid | A6 ATT minus `bench_or` | \$488.51 | [−\$2,298.43, \$2,733.53] | [−\$3,074.12, \$3,195.34] | 3 | *estimate*, *exploratory* |
| R14, R15 | R_psid | b̂ of A6 (frozen arm) | \$266.49 | [−\$1,467.90, \$1,990.03] | [−\$1,793.76, \$2,324.49] | 3 | frozen *estimate*, reprinted by the *exploratory* run |
| R15 | R_psid | ATT of A6 (frozen arm) | \$394.86 | [−\$1,261.75, \$2,127.14] | [−\$1,491.77, \$2,387.75] | 3 | frozen *estimate*, reprinted by the *exploratory* run |
| R15 | R_psid | ATT of the doubly robust A6 | \$133.98 | [−\$1,476.40, \$1,840.99] | [−\$1,784.06, \$2,080.51] | 3 | *estimate*, *exploratory* |
| R15 | R_psid | b̂ of the doubly robust A6 | \$5.61 | [−\$1,735.12, \$1,680.53] | [−\$2,043.85, \$1,995.36] | 3 | *estimate*, *exploratory* |

- On R_psid, b̂ of A2, −\$976.08, equals the pseudo-treated b̂, −\$930.12, plus the gap, −\$45.96, on the printed cents (*estimate*s, *exploratory*, `new_estimates.md`, identity table).
- On R_psid, `bench_or` is −\$93.65 and the pooled `bench_adj` is \$11.93 (*estimate*s, *exploratory*). The run checked that the two differ (`new_estimates.md`, assert 4).
- These rows on R_psid get intervals and no verdict, except the readings of the doubly robust A6 below (*exploratory*, plan 5, D2).

| Region | Arm | Failed replicates | Verdict at \$3,400 | R5 label | At \$1,350 | Sign margin | At the sign margin | Effect in the benchmark's 95% interval | Standardized difference (finite replicates) | Below 1.96 | Pre-trend gate (R11) | Label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R_psid | doubly robust A6 | 3 | agrees within δ | equivalence | inconclusive | \$128.37 | inconclusive | yes | 0.01 (1,997) | yes | not supported by the pre-trend (44 of 2,000 pre-trend replicates failed on R_P,psid, G10 limit 20) | *exploratory* |

- On R_psid, the doubly robust A6 failed in 3 of 2,000 replicates, below the G10 limit of 20. So it gets its readings (*exploratory*).
- On R_psid, it agrees within δ. It turns "inconclusive" at \$1,350 and at the sign margin, \$128.37 (*exploratory*).
- Smallest margin for equivalence on R_psid: \$1,735.12 for the doubly robust A6 (arithmetic, *exploratory*).
- **Pre-trend gate (R11).** On R_psid, the gate reads the pre-trend contrast on R_P,psid (`psid.md:176`). Its 90% interval excludes zero (see "Pre-trend gate on A6 (R11)" above). So the doubly robust A6 on R_psid reads "not supported by the pre-trend" (*exploratory*).
- The pre-trend run on R_P,psid failed in 44 of 2,000 replicates, above the G10 limit of 20 (*exploratory*). The gate is applied with this count beside it (plan 4, D5).

**A5 under both models on R_psid (R17).** On R_psid, both models are fitted with the frozen priors and seeds, and neither is selected. The frozen switch rule kept the Normal baseline on R_psid. The retransformation check runs on R only (plan 5, D1). Before it wrote, the run reproduced the frozen Normal control-mean row on R_psid (`psid.md:251`).

- b̂ is the retained control mean on R_psid, \$5,866.21, held fixed, minus each control-mean draw (*estimate* on record, `psid.md:185`, used by the *exploratory* run).

| Region | Quantity | Model | Posterior mean | 90% interval | 95% interval | Label |
|---|---|---|---|---|---|---|
| R_psid | control mean | Normal baseline | \$7,577.13 | [\$6,233.15, \$8,898.77] | [\$6,015.58, \$9,153.05] | frozen *estimate* (`psid.md:251`), reproduced by the *exploratory* run |
| R_psid | control mean | two-part model | \$7,299.38 | [\$6,051.63, \$8,651.88] | [\$5,811.2, \$8,940.21] | *estimate*, *exploratory* |
| R_psid | b̂ | Normal baseline | −\$1,710.92 | [−\$3,032.56, −\$366.939] | [−\$3,286.84, −\$149.366] | *estimate*, *exploratory*, no verdict |
| R_psid | b̂ | two-part model | −\$1,433.17 | [−\$2,785.67, −\$185.416] | [−\$3,074, \$55.0111] | *estimate*, *exploratory*, no verdict |

The values are copied as `a5_both.md` prints them, to six significant digits. Each model has 4,000 posterior draws on R_psid.

**Sampler diagnostics on R_psid** (*estimate*s, *exploratory*). The largest R-hat is 1.00228 for the Normal fit and 1.00248 for the two-part fit on R_psid. The smallest bulk ESS is 2556.91 and 2401.69. No fit had a divergence.

### Resampling and sensitivity (added after the sign-off, *exploratory*)

Sources: [`frw.md`](results/frw.md) (`specs/completed/nsw-benchmark.md` requirement 18), [`sharp_bounds.md`](results/sharp_bounds.md) (requirement 19) and [`block_calibration.md`](results/block_calibration.md) (requirement 20). Every number in this block names its region, R_psid or R_P,psid, and is *exploratory*. The values and verdicts above stay as recorded, and the PSID-1 placebo verdict stays withheld. No new number gets a verdict. The methods are defined in "The placebo" (the FRW scheme), "The estimates" (the R18 table) and "Sensitivity analysis" (R19 and R20).

**FRW bootstrap on R_psid (R18).** All values in the table are *estimate*s, in dollars of RE78 (`frw.md:120–133`). The point is the frozen statistic on the full groups, as recorded.

| Region | Quantity | Point | Frozen 90% | FRW 90% | Frozen 95% | FRW 95% | Failed replicates, frozen / FRW | Label |
|---|---|---|---|---|---|---|---|---|
| R_psid | benchmark: treated mean minus control mean (`bench`) | \$128.37 | [−\$1,616.25, \$2,010.52] | [−\$1,642.65, \$1,888.87] | [−\$2,014.28, \$2,352.77] | [−\$1,930.23, \$2,225.20] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | regression-adjusted benchmark (`bench_adj`, plan 2, G9 check) | \$11.93 | [−\$1,989.09, \$1,753.25] | [−\$1,809.82, \$1,565.42] | [−\$2,383.10, \$2,233.58] | [−\$2,158.42, \$1,841.06] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | ATT of A0 | −\$7,849.23 | [−\$9,352.61, −\$6,274.37] | [−\$9,267.72, −\$6,253.95] | [−\$9,672.35, −\$5,942.90] | [−\$9,545.08, −\$5,927.35] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | b̂ of A0 | −\$7,977.60 | [−\$9,296.48, −\$6,656.77] | [−\$9,289.19, −\$6,462.56] | [−\$9,577.46, −\$6,324.10] | [−\$9,501.53, −\$6,199.23] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | ATT of A1 | −\$1,723.60 | [−\$3,489.13, \$272.81] | [−\$3,402.14, \$142.35] | [−\$3,825.39, \$611.39] | [−\$3,772.69, \$451.61] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | b̂ of A1 | −\$1,851.96 | [−\$3,523.92, \$53.78] | [−\$3,494.41, \$205.04] | [−\$3,922.55, \$424.61] | [−\$3,844.53, \$523.38] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | ATT of A2 | −\$847.71 | [−\$2,868.32, \$1,013.90] | [−\$3,337.02, \$982.78] | [−\$3,248.31, \$1,390.55] | [−\$4,274.55, \$1,359.24] | 3 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | b̂ of A2 | −\$976.08 | [−\$3,136.72, \$1,033.64] | [−\$3,400.24, \$1,078.48] | [−\$3,560.29, \$1,381.84] | [−\$4,231.59, \$1,398.36] | 3 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | ATT of A3 | −\$1,739.68 | [−\$3,513.37, \$119.59] | [−\$3,625.11, \$74.07] | [−\$3,944.74, \$411.01] | [−\$3,945.69, \$367.11] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | b̂ of A3 | −\$1,868.05 | [−\$3,761.11, \$75.11] | [−\$3,634.24, \$181.77] | [−\$4,197.28, \$445.16] | [−\$3,971.26, \$514.55] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | ATT of A4 | −\$1,368.62 | [−\$3,413.96, \$501.85] | [−\$3,802.08, \$410.35] | [−\$3,789.44, \$859.78] | [−\$4,379.41, \$813.96] | 3 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | b̂ of A4 | −\$1,496.98 | [−\$3,636.75, \$405.48] | [−\$3,728.34, \$452.81] | [−\$4,055.80, \$775.63] | [−\$4,485.96, \$847.27] | 3 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | ATT of A6 | \$394.86 | [−\$1,261.75, \$2,127.14] | [−\$1,148.74, \$2,078.59] | [−\$1,491.77, \$2,387.75] | [−\$1,447.20, \$2,388.17] | 3 / 0 | frozen as recorded, FRW *exploratory* |
| R_psid | b̂ of A6 | \$266.49 | [−\$1,467.90, \$1,990.03] | [−\$1,286.99, \$2,119.67] | [−\$1,793.76, \$2,324.49] | [−\$1,661.11, \$2,433.31] | 3 / 0 | frozen as recorded, FRW *exploratory* |

- On R_psid, the frozen scheme failed in 3 of 2,000 replicates for A2, A4 and A6. The FRW scheme failed in none, and no FRW fit raised `LinAlgError` (`frw.md:120–133`, *exploratory*).
- On R_psid, A3 dropped no term in any replicate of either scheme (`frw.md:135`, *exploratory*).
- The agreement rule runs on R, R_P and R_L only, so R_psid gets no agreement check (`frw.md:175`).
- On R_psid, the FRW 95% lower ends of the A2 and A4 rows lie below the frozen ones, by \$430.16 to \$1,026.24 (arithmetic, *exploratory*). The table below gives each pair (`frw.md:126`, `:127`, `:130`, `:131`). `frw.md` states no cause, and this report adds none.

| Region | Quantity | Frozen 95% lower end | FRW 95% lower end | FRW minus frozen (arithmetic) | Label |
|---|---|---|---|---|---|
| R_psid | ATT of A2 | −\$3,248.31 | −\$4,274.55 | −\$1,026.24 | *estimate*s, *exploratory* |
| R_psid | b̂ of A2 | −\$3,560.29 | −\$4,231.59 | −\$671.30 | *estimate*s, *exploratory* |
| R_psid | ATT of A4 | −\$3,789.44 | −\$4,379.41 | −\$589.97 | *estimate*s, *exploratory* |
| R_psid | b̂ of A4 | −\$4,055.80 | −\$4,485.96 | −\$430.16 | *estimate*s, *exploratory* |

**FRW bootstrap on R_P,psid (R18).** R_P,psid is the PSID-1 placebo region. It gets intervals and failed counts only. All values in the table are *estimate*s, in dollars of RE75 for the two placebo rows and of RE75 − RE74 for the pre-trend row (`frw.md:165–167`). The point and the frozen columns are as recorded in `psid.md`.

| Region | Quantity | Point | Frozen 90% | FRW 90% | Frozen 95% | FRW 95% | Failed replicates, frozen / FRW | Verdict | Label |
|---|---|---|---|---|---|---|---|---|---|
| R_P,psid | A2 placebo contrast (`delta_p`) | −\$2,761.59 | [−\$3,917.60, −\$1,585.22] | [−\$3,821.87, −\$1,660.06] | [−\$4,216.35, −\$1,431.20] | [−\$4,061.73, −\$1,425.82] | 44 / 0 | withheld (R4) | frozen as recorded, FRW *exploratory* |
| R_P,psid | experimental contrast (`exp_p`) | −\$388.04 | [−\$1,522.15, \$832.60] | [−\$1,533.55, \$813.91] | [−\$1,773.31, \$1,139.60] | [−\$1,757.06, \$1,103.39] | 0 / 0 | n/a | frozen as recorded, FRW *exploratory* |
| R_P,psid | pre-trend contrast, RE75 − RE74 (`pretrend`) | −\$2,008.14 | [−\$3,227.95, −\$818.62] | [−\$3,205.70, −\$870.96] | [−\$3,458.38, −\$604.30] | [−\$3,429.39, −\$649.06] | 44 / 0 | withheld (R4) | frozen as recorded, FRW *exploratory* |

- On R_P,psid, the frozen scheme failed in 44 of 2,000 replicates for the placebo and for the pre-trend. The FRW scheme failed in none (`frw.md:165–169`, *exploratory*).
- On R_P,psid, the frozen intervals come from a rerun of the frozen stratified bootstrap on covariates. It reproduces `psid.md:155`, `:156` and `:176` at the printed digits (`frw.md`, check 3, *exploratory*).
- The verdict column copies `frw.md`, which marks the placebo and the pre-trend rows "withheld (R4)". The pre-trend contrast has no verdict in the frozen design (spec §8.2).
- **The PSID-1 placebo on R_P,psid: verdict withheld (R4).** No R_P,psid row gets a verdict label, though the placebo now has an FRW interval (`frw.md:171`). Lowell's ruling of 2026-12-07 stands, and the FRW interval does not change it.

**Sharp bounds on R_psid (R19).** On R_psid the run kept 1,997 replicates, and 3 failed, as in the step file (`sharp_bounds.md:24`, *exploratory*).

| Region | Λ\* frozen | Λ\* sharp | Λ_b frozen | Λ_b sharp | R8 bound frozen | R8 bound sharp | Label |
|---|---|---|---|---|---|---|---|
| R_psid | 1.0000 | 1.0000 | 1.1738 | 1.2812 | 1.0000 | 1.0000 | *estimate*s. Λ\* and Λ_b frozen as recorded. R8 bounds and sharp values *exploratory* |

Source: `sharp_bounds.md:67`.

- **At this sample size the trial cannot detect confounding on R_psid, under the frozen and under the sharp bounds** (*exploratory*). The R8 bound is 1 under both (`sharp_bounds.md:71`). A bound of 1 is no evidence that A2 is unconfounded.
- On R_psid, the sharp Λ\* is 1, as the frozen Λ\* is. At Λ = 1 the sharp CI_Λ equals the frozen one, and it holds 0 (`sharp_bounds.md:71`, `:74`, plan 6, D6, *exploratory*).
- On R_psid, the sharp Λ_b is 1.2812 and the frozen Λ_b is 1.1738 (`sharp_bounds.md:74`, *exploratory*).
- **Λ\* wording (R9).** On R_psid, Λ\* is 1 under both bounds (`sharp_bounds.md:67`, *exploratory*). Λ also absorbs misspecification of the logistic odds model. So a Λ\* near 1 means that the A2 interval is fragile to any departure, not to confounding alone. On R_psid the interval contains zero before any departure.

All values in the table are *estimate*s, in dollars of RE78 (`sharp_bounds.md:100–104`). The frozen CI_Λ columns are as recorded in `psid.md:288–292`. `psid.md` prints the frozen bounds on the ATT, not on the control mean, so the *exploratory* run computed the frozen ν⁻ and ν⁺.

| Region | Λ | ν⁻ frozen | ν⁻ sharp | ν⁺ frozen | ν⁺ sharp | CI_Λ frozen | CI_Λ sharp | 0 in CI_Λ, frozen / sharp | Label |
|---|---|---|---|---|---|---|---|---|---|
| R_psid | 1 | \$6,842.29 | \$6,842.29 | \$6,842.29 | \$6,842.29 | [−\$3,248.31, \$1,390.55] | [−\$3,248.31, \$1,390.55] | yes / yes | frozen CI_Λ as recorded, other values *exploratory* |
| R_psid | 1.25 | \$5,503.95 | \$5,956.87 | \$8,346.49 | \$7,844.79 | [−\$4,972.42, \$2,467.50] | [−\$4,415.25, \$2,062.27] | yes / yes | frozen CI_Λ as recorded, other values *exploratory* |
| R_psid | 1.5 | \$4,553.90 | \$5,289.28 | \$9,688.39 | \$8,746.47 | [−\$6,520.62, \$3,293.32] | [−\$5,501.58, \$2,610.74] | yes / yes | frozen CI_Λ as recorded, other values *exploratory* |
| R_psid | 2 | \$3,309.14 | \$4,259.72 | \$11,960.87 | \$10,272.99 | [−\$8,962.62, \$4,438.94] | [−\$7,271.50, \$3,479.53] | yes / yes | frozen CI_Λ as recorded, other values *exploratory* |
| R_psid | 3 | \$1,980.62 | \$2,934.31 | \$15,276.83 | \$12,817.47 | [−\$13,137.62, \$5,721.01] | [−\$9,812.62, \$4,698.04] | yes / yes | frozen CI_Λ as recorded, other values *exploratory* |

- On R_psid, at Λ = 1 the sharp point bounds and CI_Λ equal the frozen ones exactly. At each larger grid Λ they lie inside the frozen ones (`sharp_bounds.md:114`, *exploratory*).
- The caveats of "Sensitivity analysis" hold on R_psid too. Only the Λ = 1 equality and the nesting are guaranteed, because RE78's point mass at zero breaks Dorn and Guo's Condition 2. Their correction, read on 2026-12-31, changes only the description of two simulation designs. The run did not record whether any LP needed the HiGHS presolve retry.

**Block calibration on R_psid (R20).** All values in the table are *estimate*s, *exploratory*, over the 857 retained comparison men on R_psid, and they have no unit (`block_calibration.md:78–85`, count at `:40`). On R_psid, the frozen Λ\* is 1.0000, as recorded (`psid.md:300`). The sharp Λ\* is 1.0000, *exploratory* (`sharp_bounds.md:67`).

| Region | Block | Terms left out | `spread_centered` | Frozen Λ\* against it | Sharp Λ\* against it | Share of r_j in [1/Λ\*, Λ\*], frozen Λ\* | Same share, sharp Λ\* | Label |
|---|---|---|---|---|---|---|---|---|
| R_psid | `age` | `age`, `age2` | 1.23232 | below | below | 0 | 0 | *exploratory* |
| R_psid | `educ` | `educ`, `educ2` | 1.24902 | below | below | 0 | 0 | *exploratory* |
| R_psid | `black` | `black` | 1.6135 | below | below | 0 | 0 | *exploratory* |
| R_psid | `hisp` | `hisp` | 1.09208 | below | below | 0 | 0 | *exploratory* |
| R_psid | `married` | `married` | 1.51523 | below | below | 0 | 0 | *exploratory* |
| R_psid | `nodegree` | `nodegree` | 1.18627 | below | below | 0 | 0 | *exploratory* |
| R_psid | `re74` | `re74`, `re74_2`, `u74` | 1.22707 | below | below | 0 | 0 | *exploratory* |
| R_psid | `re75` | `re75`, `re75_2`, `u75` | 1.87651 | below | below | 0 | 0 | *exploratory* |

- **Reading** (`block_calibration.md:101–108`). On R_psid, the frozen and the sharp Λ\*, both 1.0000, lie below `spread_centered` for each of the eight blocks (*exploratory*). The reading makes no other comparison and sets no threshold.
- On R_psid, Λ\* is 1, so [1/Λ\*, Λ\*] is the single point 1. The share at Λ\* is then the share of comparison men whose r_j equals 1 exactly, as in `share_1`. It is 0 for each block, at the frozen and at the sharp Λ\* (`block_calibration.md:74`, *exploratory*).
- On R_psid, the `re75` row reproduces the frozen calibration at the printed digits (`block_calibration.md`, check 2, *exploratory*).
- **Λ\* wording (R9).** Λ also absorbs misspecification of the logistic odds model. So a Λ\* near 1 means that the A2 interval is fragile to any departure, not to confounding alone.

### Second region (added after the sign-off, *exploratory*)

Source: [`odds_region.md`](results/odds_region.md) (`specs/completed/nsw-benchmark.md` requirement 21). R21's second regions for PSID-1 are R_O,psid and R_O,P,psid. R_O,psid holds the estimates, the benchmark and the bias. R_O,P,psid holds the placebo and the pre-trend contrast. The cut is the same density ratio as for CPS-SSA-1, 85.083. For PSID-1 it gives c = 0.93829, against the frozen c = 0.8 (*closed form*). R_O,psid holds 104 treated men, 121 controls and 857 PSID-1 men. R_O,P,psid holds 106 treated men, 127 controls and 1,051 PSID-1 men (*estimate*). Neither is its frozen region (`odds_region.md`, "The regions and the frozen match"). Only the frozen arms A2 and A6, the benchmark and readings R5, R6 and R8 to R10 ran on R_O,psid. The placebo, R7 and the R11 pre-trend contrast ran on R_O,P,psid (plan 7, D1).

Every number in this block names its region, R_O,psid or R_O,P,psid, and is *exploratory*. Each bias contrast uses the estimate, the benchmark and the bias of R_O,psid, in the same replicate. The values and verdicts on R_psid and R_P,psid above stay as recorded, and the PSID-1 placebo verdict on R_P,psid stays withheld. The frozen values appear below only as the frozen counterpart. No number on a new region is compared with a number on a frozen region. The methods are those of "The benchmark and the verdicts", "The placebo" and "Sensitivity analysis".

**Estimates and bias on R_O,psid.**

| Region | Quantity | Point | 90% interval | 95% interval | Failed replicates | Frozen counterpart on R_psid, point | Label |
|---|---|---|---|---|---|---|---|
| R_O,psid | benchmark: treated mean minus control mean | \$1,347 | [−\$92, \$2,841] | [−\$326, \$3,075] | 0 | \$128 | *estimate*, *exploratory* |
| R_O,psid | ATT of A2 | \$1,990 | [−\$81, \$3,816] | [−\$478, \$4,083] | 4 | −\$848 | *estimate*, *exploratory* |
| R_O,psid | b̂ of A2 | \$642 | [−\$1,282, \$2,391] | [−\$1,760, \$2,627] | 4 | −\$976 | *estimate*, *exploratory* |
| R_O,psid | ATT of A6 | \$2,778 | [\$1,222, \$4,425] | [\$982, \$4,708] | 4 | \$395 | *estimate*, *exploratory* |
| R_O,psid | b̂ of A6 | \$1,431 | [−\$33, \$3,003] | [−\$273, \$3,348] | 4 | \$266 | *estimate*, *exploratory* |

- On R_O,psid, A2 and A6 each failed in 4 of 2,000 replicates, below the G10 limit of 20. So their verdicts and readings stand (*exploratory*).

**Verdicts and readings on R_O,psid (R5, R6).** The sign-preserving margin on R_O,psid is \$1,347, the size of the benchmark point there (*estimate*, *exploratory*).

| Region | Arm | Failed replicates | Verdict at \$3,400 (frozen rule) | R5 label | At \$1,350 | At the sign margin | Effect in the benchmark's 95% interval | Standardized difference | Below 1.96 | Label |
|---|---|---|---|---|---|---|---|---|---|---|
| R_O,psid | A2 | 4 | agrees within δ | equivalence | inconclusive | inconclusive | yes | 0.57 | yes | *exploratory* |
| R_O,psid | A6 | 4 | agrees within δ | equivalence | inconclusive | inconclusive | yes | 1.55 | yes | *exploratory* |

- On R_O,psid, A2 and A6 agree within δ under the frozen rule, and both map to equivalence (*exploratory*).
- On R_O,psid, both turn "inconclusive" at \$1,350 and at the sign margin, \$1,347 (*exploratory*).
- Smallest margin for equivalence on R_O,psid: \$2,391 for A2 and \$3,003 for A6 (arithmetic, *exploratory*).
- Frozen counterpart: on R_psid, both verdicts agree within δ and turn "inconclusive" at the two narrower margins (see the second reading above).

**Bracketing on R_O,psid (R10).**

- On R_O,psid, the benchmark, \$1,347, does not lie between the A2 effect, \$1,990, and the A6 effect, \$2,778 (*estimate*s, *exploratory*). It lies below both (arithmetic).
- Frozen counterpart: on R_psid, the benchmark lies between the two effects (see the second reading above).
- On R_O,psid, the reading is suggestive because Ding and Li's two testable conditions (Condition 1, stationarity, and Condition 2, stochastic monotonicity; pages 609-610) were not checked here, and the intervals overlap widely.

**Pre-trend gate on A6 on R_O,psid (R11).**

- The pre-trend contrast for R_O,psid is computed on its placebo region R_O,P,psid, as the frozen check ran on R_P,psid (freeze §4, `DESIGN_FREEZE.md:154`).
- On R_O,P,psid, the pre-trend contrast is −\$1,055, with 90% interval [−\$2,008, −\$156] (*estimate*, *exploratory*). It failed in 3 of 2,000 replicates, below the G10 limit of 20. The interval excludes zero. So the A6 verdict on R_O,psid is marked "not supported by the pre-trend" (*exploratory*).
- Frozen counterpart: the A6 verdict on R_psid is also marked, with 44 of 2,000 pre-trend replicates failed on R_P,psid (see the second reading above).

**Placebo on R_O,P,psid (R7).**

| Region | Contrast | Point | 90% interval | Failed replicates | Frozen rule (δ_P = \$1,000) | R7 second reading | Label |
|---|---|---|---|---|---|---|---|
| R_O,P,psid | A2 placebo contrast, outcome RE75 | −\$1,570 | [−\$3,054, −\$289] | 3 of 2,000 | inconclusive | detected difference | *estimate*, *exploratory* |
| R_P,psid (frozen counterpart) | A2 placebo contrast, outcome RE75 | −\$2,762 | [−\$3,918, −\$1,585] | 44 of 2,000 | withheld (G10) | not applied | as recorded above |

- G10 applies on R_O,P,psid as on every new region (plan 7, D2). On R_O,P,psid the placebo failed in 3 of 2,000 replicates, below the limit of 20. So the frozen rule gives its label there, "inconclusive", and R7 reads it as "detected difference" (*exploratory*).
- These labels belong to R_O,P,psid only. On R_P,psid the placebo failed in 44 of 2,000 replicates, and its verdict stays withheld under G10, by Lowell's ruling (plan 4, D4). The new labels do not change that ruling. R7 is still not applied on R_P,psid.

**Sensitivity on R_O,psid (R8, R9).** No number here is a verdict.

| Region | Kept A2 refits | Failed A2 refits | Λ\* | Λ_b | R8 lower bound | Label |
|---|---|---|---|---|---|---|
| R_O,psid | 1,996 | 4 | 1.0000 | 1.1396 | 1.0000 | *estimate*s, *exploratory* |
| R_psid (frozen counterpart) | 1,997 | 3 | 1.0000 | 1.1738 | 1.0000 | as recorded above |

- **At this sample size the trial cannot detect confounding on R_O,psid** (*exploratory*). The R8 lower bound on R_O,psid is 1. The test does not reject the hypothesis of no confounding at Λ = 1. The fine-grid check has nothing to test. A bound of 1 is no evidence that A2 is unconfounded.
- **The overlap check fails on R_O,psid** (*estimate*, *exploratory*). It is the check of "Sensitivity analysis" (`lower_bound.support_inclusion`), which `odds_region.md` names the support inclusion of Proposition 3.2. On R_O,psid it finds four patterns of the binary covariates with treated men and no comparison man. The patterns are (0, 0, 0, 1, 1, 0) with 2 treated men, (0, 1, 0, 1, 1, 0) with 1, (1, 0, 0, 0, 1, 0) with 1, and (1, 0, 1, 1, 1, 0) with 4. It also fails on `age`: the treated range [17, 48] is not inside the comparison range [18, 55]. The bound is still reported, because the check is a diagnostic beside the bound, not a stop (plan 4, D6). Frozen counterpart: the same check fails on R_psid, where 3 of 64 treated men lie outside the comparison men's support (see the second reading above).
- On R_O,psid, Λ\* is 1.0000 and Λ_b is 1.1396 (*estimate*s, *exploratory*). Λ_b uses point bounds with no sampling error.
- **Λ\* wording (R9).** Λ also absorbs misspecification of the logistic odds model. So a Λ\* near 1 means that the A2 interval is fragile to any departure, not to confounding alone. On R_O,psid the interval contains zero before any departure.
- On R_O,psid, the A2 refits equal the stored step draws (`odds_region.md`, "Reproduction checks").

## LaLonde's full male sample (added after the sign-off)

Source: [`results/lalonde.md`](results/lalonde.md), written by `notebooks/nsw_10_lalonde.py`. Lowell approved the design on 2026-12-07, after he signed off G5. Claude ran it the same day. Lowell reviewed the results and approved this section on 2026-12-07. Every number in this section is *exploratory* (`DEVIATIONS.md`, "After G5").

**Why.** Spec §5.1 chose the Dehejia–Wahba subsample because the design needs two years of earnings history. LaLonde's male sample has a cleaner selection rule but only 1975 earnings. Results are known to move with the sample definition, so this run checks how far this design's answer moves (spec §10, stretch).

**Design.** The changes from the freeze:

- **Data.** `nsw_treated.txt` (297 men) and `nsw_control.txt` (425 men) from Dehejia's NBER page, in `data/raw/nsw_lalonde/` with their own digests. Row counts match Imbens and Xu's copy. CPS-SSA-1 is the comparison sample.
- **No re74 terms.** They are dropped from phi, phi_D and the BART covariates. A6 then conditions on the demographic terms only.
- **Arms.** Only A2 and A6 run. There is no placebo, because no earlier year of earnings exists.

Everything else follows the freeze: c = 0.9, q = 0.5, the BART seeds and settings, the stability rule, 2,000 stratified replicates with seed 20261209, and δ = \$3,400.

**Check.** The raw difference in mean RE78 on all 722 men is \$886.30, SE \$488.20 with unequal variances (*estimate*s). Dehejia (2005) gives \$886, SE 472 (*confirm*). The point estimate matches.

**Region R_L.** R_L is a fourth population, not R, R_P or R_psid. Six NSW men changed status between the two seeds at 2,000/2,000, so the draws were doubled once. Five changed after the doubling, which the rule allows. All 77 dropped NSW men (30 treated, 47 controls) are Black and unmarried, and 87% of the dropped treated men and 89% of the dropped controls had no 1975 earnings (*estimate*s, from covariates only). The A2 weights balance all eight covariates to standardized differences of 0.07 or less (*estimate*s).

| Group | In the files | Retained in R_L |
|---|---|---|
| Treated | 297 | 267 |
| Controls | 425 | 378 |
| CPS-SSA-1 | 15,992 | 7,951 |

**Results on R_L** (dollars, *estimate*s, *exploratory*).

| Quantity | Point | 90% interval | 95% interval | Verdict (spec §8.2) |
|---|---|---|---|---|
| Benchmark | 1,004 | [178, 1,872] | [5, 2,070] | reference |
| A2 effect | −421 | [−1,351, 507] | [−1,531, 702] | |
| A2 bias b̂ | −1,425 | [−2,192, −637] | [−2,320, −459] | inconsistent; agrees within δ |
| A6 effect | 566 | [−403, 1,505] | [−548, 1,698] | |
| A6 bias b̂ | −438 | [−1,225, 424] | [−1,396, 535] | agrees within δ |

No replicate failed for either arm.

**Reading.**

- On R_L, A2 misses its benchmark. The 95% interval of b̂ excludes zero, so the verdict is "inconsistent". The 90% interval also lies inside ±\$3,400, so "agrees within δ" holds too. Because δ is wide, an estimate can agree within δ and still be detectably biased.
- A6, which compares changes in earnings from 1975, comes within \$438 of the benchmark, and its interval contains zero.
- The weights balance the recorded covariates, so the miss is not a balance failure. With one year of earnings history, levels weighting does not recover the benchmark here. This is consistent with spec §5.1's reason for needing two years of history. The run does not isolate the cause (*assumption*).
- The record supports "agreement on the Dehejia–Wahba subsample is fragile". It does not support "the change design is more reliable". A6's agreement here comes with a 95% interval about \$1,900 wide (arithmetic) and a wide δ.
- Side by side, not subtracted: on R, A2 agreed within δ and its b̂ interval contained zero. On R_L it does not contain zero. The verdict depends on the sample definition, as spec §5.1 warned.

**Second reading (added after the sign-off, *exploratory*).** Source: [`second_readings.md`](results/second_readings.md) (`specs/completed/nsw-benchmark.md` requirements 6, 10 and 11). Every number in this block is on R_L and is *exploratory*. The verdicts in the table above stay as recorded.

**Three readings beside δ (R6).** The margins and measures are those of "The benchmark and the verdicts". The sign-preserving margin on R_L is \$1,004, the size of the benchmark point there (*estimate*, *exploratory*).

| Region | Arm | Verdict at \$3,400 (as recorded) | At \$1,350 | At the sign margin | Effect in the benchmark's 95% interval | Standardized difference (finite replicates) | Below 1.96 | Label |
|---|---|---|---|---|---|---|---|---|
| R_L | A2 | inconsistent, agrees within δ | inconsistent | inconsistent | no | −3.02 (2,000) | no | *exploratory* |
| R_L | A6 | agrees within δ | agrees within δ | inconclusive | yes | −0.88 (2,000) | yes | *exploratory* |

- On R_L, no reading of A2 shows agreement (*exploratory*). At both narrower margins, the verdict is "inconsistent" alone.
- On R_L, A6 agrees within \$1,350 and is "inconclusive" at the sign margin (*exploratory*).
- Smallest margin for equivalence on R_L: \$1,225 for A6 (arithmetic, *exploratory*).
- Correspondence labels (R5): on R_L, A2 maps to trivial difference and A6 to equivalence (*exploratory*). Steiner and Wong read a trivial difference as a failure to replicate the experiment (see "Correspondence labels (R5)" in the section "The benchmark and the verdicts").

**Bracketing (R10).**

- On R_L, the benchmark, \$1,004, does not lie between the A2 effect, −\$421, and the A6 effect, \$566 (*estimate*s, *exploratory*). It lies above both.
- On R_L, the reading is suggestive (Ding and Li 2019, see "A2 beside A6") because Ding and Li's two testable conditions (Condition 1, stationarity, and Condition 2, stochastic monotonicity; pages 609-610) were not checked here, and the intervals overlap widely.

**Pre-trend gate (R11).** R_L has no 1974 earnings, so it has no pre-trend contrast. The gate does not apply on R_L.

**New estimate (added after the sign-off, *exploratory*).** Source: [`new_estimates.md`](results/new_estimates.md), sections "R13" to "R15" (`specs/completed/nsw-benchmark.md` requirements 13 to 15). Every estimate in this block is on R_L and is *exploratory*. The verdicts in the table above stay as recorded. The bases are those of the R_L run, without the 1974 terms. The methods are those of "The benchmark and the verdicts" (R13, R14) and "A2 beside A6" (R15). No replicate failed on R_L.

| Requirement | Region | Quantity | Point | 90% interval | 95% interval | Failed replicates | Label |
|---|---|---|---|---|---|---|---|
| R13, R14 | R_L | b̂ of A2 (frozen arm) | −\$1,424.52 | [−\$2,192.23, −\$636.78] | [−\$2,320.27, −\$459.15] | 0 | *estimate* as recorded, reprinted by the *exploratory* run |
| R13 | R_L | pseudo-treated b̂ | −\$1,267.45 | [−\$2,029.84, −\$527.51] | [−\$2,173.05, −\$371.17] | 0 | *estimate*, *exploratory* |
| R13 | R_L | gap: cm_pt − cm_A2 | −\$157.07 | [−\$728.61, \$371.54] | [−\$814.23, \$479.55] | 0 | *estimate*, *exploratory* |
| R14 | R_L | benchmark: treated mean minus control mean | \$1,003.61 | [\$177.70, \$1,871.54] | [\$4.76, \$2,069.87] | 0 | *estimate* as recorded, reprinted by the *exploratory* run |
| R14 | R_L | adjusted benchmark `bench_or` | \$1,004.06 | [\$146.37, \$1,897.62] | [\$5.14, \$2,093.25] | 0 | *estimate*, *exploratory* |
| R14 | R_L | A2 ATT minus `bench_or` | −\$1,424.98 | [−\$2,181.62, −\$682.25] | [−\$2,335.35, −\$553.39] | 0 | *estimate*, *exploratory* |
| R14 | R_L | A6 ATT minus `bench_or` | −\$438.42 | [−\$1,178.72, \$357.51] | [−\$1,341.80, \$484.19] | 0 | *estimate*, *exploratory* |
| R14, R15 | R_L | b̂ of A6 (frozen arm) | −\$437.96 | [−\$1,224.89, \$423.63] | [−\$1,396.29, \$534.99] | 0 | *estimate* as recorded, reprinted by the *exploratory* run |
| R15 | R_L | ATT of A6 (frozen arm) | \$565.65 | [−\$402.83, \$1,505.37] | [−\$547.97, \$1,698.48] | 0 | *estimate* as recorded, reprinted by the *exploratory* run |
| R15 | R_L | ATT of the doubly robust A6 | \$503.99 | [−\$465.95, \$1,438.07] | [−\$603.63, \$1,655.08] | 0 | *estimate*, *exploratory* |
| R15 | R_L | b̂ of the doubly robust A6 | −\$499.62 | [−\$1,283.56, \$337.66] | [−\$1,455.02, \$487.70] | 0 | *estimate*, *exploratory* |

- On R_L, b̂ of A2, −\$1,424.52, equals the pseudo-treated b̂, −\$1,267.45, plus the gap, −\$157.07, on the printed cents (*estimate*s, *exploratory*, `new_estimates.md`, identity table).
- These rows on R_L get intervals and no verdict, except the readings of the doubly robust A6 below (*exploratory*, plan 5, D2).

| Region | Arm | Failed replicates | Verdict at \$3,400 | R5 label | At \$1,350 | Sign margin | At the sign margin | Effect in the benchmark's 95% interval | Standardized difference (finite replicates) | Below 1.96 | Pre-trend gate (R11) | Label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R_L | doubly robust A6 | 0 | agrees within δ | equivalence | agrees within δ | \$1,003.61 | inconclusive | yes | −1.01 (2,000) | yes | no pre-trend contrast | *exploratory* |

- On R_L, the doubly robust A6 agrees within δ and within \$1,350. It is "inconclusive" at the sign margin, \$1,003.61 (*exploratory*).
- Smallest margin for equivalence on R_L: \$1,283.56 for the doubly robust A6 (arithmetic, *exploratory*).
- R_L has no pre-trend contrast, so the gate (R11) does not apply on R_L.

### Resampling and sensitivity (added after the sign-off, *exploratory*)

Source: [`frw.md`](results/frw.md), sections "R_L: LaLonde's full male sample with CPS-SSA-1, A2, A6 and the benchmark" and "Agreement of the FRW and frozen intervals on CPS-SSA-1" (`specs/completed/nsw-benchmark.md` requirement 18). Every number in this block is on R_L and is *exploratory*. The FRW scheme and the agreement rule are defined in "The placebo". The verdicts in the tables above stay as recorded. The FRW intervals get no verdict.

All values in the table are *estimate*s, in dollars of RE78 (`frw.md:143–147`). On R_L, "frozen" names the stratified scheme with seed 20261209 that the R_L run used, and its values are as recorded above. The point is the statistic on the full groups.

| Region | Quantity | Point | Frozen 90% | FRW 90% | Frozen 95% | FRW 95% | Failed replicates, frozen / FRW | Label |
|---|---|---|---|---|---|---|---|---|
| R_L | benchmark: treated mean minus control mean (`bench`) | \$1,003.61 | [\$177.70, \$1,871.54] | [\$148.94, \$1,857.24] | [\$4.76, \$2,069.87] | [\$14.72, \$2,033.20] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_L | ATT of A2 | −\$420.91 | [−\$1,351.16, \$506.92] | [−\$1,331.53, \$515.96] | [−\$1,531.26, \$702.00] | [−\$1,529.76, \$731.67] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_L | b̂ of A2 | −\$1,424.52 | [−\$2,192.23, −\$636.78] | [−\$2,226.23, −\$675.95] | [−\$2,320.27, −\$459.15] | [−\$2,380.27, −\$510.35] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_L | ATT of A6 | \$565.65 | [−\$402.83, \$1,505.37] | [−\$379.66, \$1,560.66] | [−\$547.97, \$1,698.48] | [−\$592.42, \$1,744.93] | 0 / 0 | frozen as recorded, FRW *exploratory* |
| R_L | b̂ of A6 | −\$437.96 | [−\$1,224.89, \$423.63] | [−\$1,266.94, \$355.39] | [−\$1,396.29, \$534.99] | [−\$1,423.52, \$464.35] | 0 / 0 | frozen as recorded, FRW *exploratory* |

- On R_L, no replicate failed under either scheme, and no FRW fit raised `LinAlgError` (`frw.md:143–147`, *exploratory*).
- On R_L, each of the ten agreement rows (five quantities at two levels) holds at both ends (`frw.md:215–224`, *exploratory*).

## The 2×2 sample decomposition (added after the sign-off)

Source: [`results/dw_no74.md`](results/dw_no74.md), [`results/lalonde.md`](results/lalonde.md) and [`results/early_assignment.md`](results/early_assignment.md), and the frozen A2 and A6 rows of [`results/benchmark.md`](results/benchmark.md) (lines 59–60). The new run is logged in `DEVIATIONS.md` ("After G5", the 2026-12-07 row on the Dehejia–Wahba subsample). It is requirement 22 of `specs/completed/nsw-benchmark.md`. Every number in this section is *exploratory*, except cell 1, which is the frozen run. Dollars are *estimate*s, and counts are *closed form*.

**The three cells.** Cell 2 is new: the Dehejia–Wahba subsample (185 treated men, 260 controls) with CPS-SSA-1, with the 1974 terms dropped from phi, phi_D and the BART covariates. Its region R_N is built as R_L was built. Only A2 and A6 run, with no placebo. All other settings follow the freeze.

| Cell | Sample | 1974 terms | Region | Retained treated / controls / comparison | Benchmark | A2 b̂ [95% interval] | A6 b̂ [95% interval] | Verdicts (A2; A6) |
|---|---|---|---|---|---|---|---|---|
| 1 (frozen) | Dehejia–Wahba, 185 + 260 | yes | R | 154 / 204 / 3,979 | 2,037 | −112 [−1,259, 1,050] | 193 [−900, 1,305] | agrees within δ; agrees within δ |
| 2 | Dehejia–Wahba, 185 + 260 | no | R_N | 161 / 217 / 5,230 | 2,073 | −507 [−1,624, 636] | 785 [−240, 1,813] | agrees within δ; agrees within δ |
| 3 | LaLonde, 297 + 425 | no | R_L | 267 / 378 / 7,951 | 1,004 | −1,425 [−2,320, −459] | −438 [−1,396, 535] | inconsistent, agrees within δ; agrees within δ |

Each benchmark and each b̂ uses its own region (same-population rule). A positive b̂ means the arm overstates the effect.

**Reading.** The two contrasts differ in what they change. Each region is a different population, so the cells are set side by side and nothing is subtracted.

- **Contrast 1, cell 1 against cell 2 (R against R_N).** The 1974 terms leave phi, phi_D and the BART covariates. This changes where the 1974 terms enter, the arms and the trim together. The run cannot separate the three. On R_N both b̂ intervals contain zero and both verdicts are "agrees within δ", as on R.
- **Contrast 2, cell 2 against cell 3 (R_N against R_L).** Only the sample changes. Both cells drop the 1974 terms. On R_L the A2 interval of b̂ excludes zero, so its verdict is "inconsistent" and also "agrees within δ". The A6 interval still contains zero.

**Note on failed replicates.** The R_N and R_L runs count a replicate as failed for an arm when the arm raises `LinAlgError`, `CalibrationError` or `LogisticConvergenceError`. The frozen R run counted only the last two. The failed counts are 0 for A2 and 0 for A6 on R (`benchmark.md`, line 59–60) and 0 for A2 and 0 for A6 on R_N (`dw_no74.md`, verdict table). The R_L counts are also 0 and 0 (`lalonde.md`). A `LinAlgError` would have stopped the frozen run (`specs/deferred_items.md:17`), and that run finished all 2,000 replicates, so no replicate on R raised one. The zeros on R therefore mean the same as the zeros on R_N and R_L.

**Requirement 23 (the early-assignment subsample).** The early-assignment subsample cannot be run: the raw files do not identify the early assignees ([`results/early_assignment.md`](results/early_assignment.md)). The files have no date or site column. The documentation does not supply one (`DATA_AUDIT.md:156`, `:163`). Requirement 23 is dropped.

**Second reading (added after the sign-off, *exploratory*).** Source: [`second_readings.md`](results/second_readings.md) (`specs/completed/nsw-benchmark.md` requirements 6 and 10, plan 4, D1). It adds R_N, cell 2, as a fourth region of the readings. Cell 1 is read on R in "The benchmark and the verdicts" and "A2 beside A6". Cell 3 is read on R_L in "LaLonde's full male sample". Every number in this block is on R_N and is *exploratory*. The verdicts in the table above stay as recorded.

**Three readings beside δ (R6).** The margins and measures are those of "The benchmark and the verdicts". The sign-preserving margin on R_N is \$2,073, the size of the benchmark point there (*estimate*, *exploratory*).

| Region | Arm | Verdict at \$3,400 (as recorded) | At \$1,350 | At the sign margin | Effect in the benchmark's 95% interval | Standardized difference (finite replicates) | Below 1.96 | Label |
|---|---|---|---|---|---|---|---|---|
| R_N | A2 | agrees within δ | inconclusive | agrees within δ | yes | −0.87 (2,000) | yes | *exploratory* |
| R_N | A6 | agrees within δ | inconclusive | agrees within δ | yes | 1.51 (2,000) | yes | *exploratory* |

- On R_N, both verdicts turn "inconclusive" at \$1,350 and stay "agrees within δ" at the sign margin (*exploratory*).
- Smallest margin for equivalence on R_N: \$1,456 for A2 and \$1,638 for A6 (arithmetic, *exploratory*).
- Correspondence labels (R5): on R_N, A2 and A6 both map to equivalence (*exploratory*).

**Bracketing (R10).**

- On R_N, the benchmark, \$2,073, lies between the A2 effect, \$1,566, and the A6 effect, \$2,858 (*estimate*s, *exploratory*).
- On R_N, the reading is suggestive (Ding and Li 2019, see "A2 beside A6") because Ding and Li's two testable conditions (Condition 1, stationarity, and Condition 2, stochastic monotonicity; pages 609-610) were not checked here, and the intervals overlap widely.

R_N has no pre-trend run, so the pre-trend gate (R11) does not apply on R_N.

**New estimate (added after the sign-off, *exploratory*).** Source: [`new_estimates.md`](results/new_estimates.md), sections "R13" to "R15" (`specs/completed/nsw-benchmark.md` requirements 13 to 15). It adds the new estimates on R_N, cell 2. Cell 1 is in "The benchmark and the verdicts" and "A2 beside A6", on R. Cell 3 is in "LaLonde's full male sample", on R_L. Every estimate in this block is on R_N and is *exploratory*. The verdicts in the table above stay as recorded. The bases are those of the R_N run, without the 1974 terms. No replicate failed on R_N.

| Requirement | Region | Quantity | Point | 90% interval | 95% interval | Failed replicates | Label |
|---|---|---|---|---|---|---|---|
| R13, R14 | R_N | b̂ of A2 (frozen arm) | −\$507.09 | [−\$1,455.92, \$455.81] | [−\$1,624.34, \$635.69] | 0 | *estimate* as recorded, reprinted by the *exploratory* run |
| R13 | R_N | pseudo-treated b̂ | −\$484.82 | [−\$1,469.49, \$471.62] | [−\$1,643.29, \$647.08] | 0 | *estimate*, *exploratory* |
| R13 | R_N | gap: cm_pt − cm_A2 | −\$22.27 | [−\$588.08, \$556.58] | [−\$679.88, \$676.06] | 0 | *estimate*, *exploratory* |
| R14 | R_N | benchmark: treated mean minus control mean | \$2,073.17 | [\$916.01, \$3,316.37] | [\$646.06, \$3,543.62] | 0 | *estimate* as recorded, reprinted by the *exploratory* run |
| R14 | R_N | adjusted benchmark `bench_or` | \$2,136.57 | [\$891.01, \$3,477.95] | [\$644.08, \$3,784.45] | 0 | *estimate*, *exploratory* |
| R14 | R_N | A2 ATT minus `bench_or` | −\$570.49 | [−\$1,604.14, \$414.78] | [−\$1,786.18, \$620.59] | 0 | *estimate*, *exploratory* |
| R14 | R_N | A6 ATT minus `bench_or` | \$721.17 | [−\$233.18, \$1,615.45] | [−\$403.79, \$1,787.78] | 0 | *estimate*, *exploratory* |
| R14, R15 | R_N | b̂ of A6 (frozen arm) | \$784.57 | [−\$80.83, \$1,637.51] | [−\$240.38, \$1,813.42] | 0 | *estimate* as recorded, reprinted by the *exploratory* run |
| R15 | R_N | ATT of A6 (frozen arm) | \$2,857.74 | [\$1,767.20, \$4,095.47] | [\$1,542.88, \$4,345.20] | 0 | *estimate* as recorded, reprinted by the *exploratory* run |
| R15 | R_N | ATT of the doubly robust A6 | \$2,803.35 | [\$1,716.00, \$4,036.13] | [\$1,504.71, \$4,281.30] | 0 | *estimate*, *exploratory* |
| R15 | R_N | b̂ of the doubly robust A6 | \$730.18 | [−\$131.45, \$1,588.81] | [−\$291.13, \$1,747.86] | 0 | *estimate*, *exploratory* |

- On R_N, b̂ of A2, −\$507.09, equals the pseudo-treated b̂, −\$484.82, plus the gap, −\$22.27, on the printed cents (*estimate*s, *exploratory*, `new_estimates.md`, identity table).
- These rows on R_N get intervals and no verdict, except the readings of the doubly robust A6 below (*exploratory*, plan 5, D2).

| Region | Arm | Failed replicates | Verdict at \$3,400 | R5 label | At \$1,350 | Sign margin | At the sign margin | Effect in the benchmark's 95% interval | Standardized difference (finite replicates) | Below 1.96 | Pre-trend gate (R11) | Label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R_N | doubly robust A6 | 0 | agrees within δ | equivalence | inconclusive | \$2,073.17 | agrees within δ | yes | 1.41 (2,000) | yes | no pre-trend contrast | *exploratory* |

- On R_N, the doubly robust A6 agrees within δ and at the sign margin, \$2,073.17. It turns "inconclusive" at \$1,350 (*exploratory*).
- Smallest margin for equivalence on R_N: \$1,588.81 for the doubly robust A6 (arithmetic, *exploratory*).
- R_N has no pre-trend run, so the gate (R11) does not apply on R_N.

## Comparison with Imbens and Xu (spec line 362)

Spec line 362 asks for this comparison after G5: "Read only after G5: Imbens and Xu's LDW results and tutorial chapter 2. Then explain any differences from your numbers." Lowell signed off G5 on 2026-12-07. Claude drafted this section on 2026-12-07, at Lowell's request. Lowell reviewed it and signed it off the same day.

**Sources** (read 2026-12-07).

- Tutorial chapter 2, <https://yiqingxu.org/tutorials/lalonde/02-LDW.html>: Table B1 (outcome RE78) and Table B2 (outcome RE75). Each cell is an estimate with its robust SE in parentheses. Every number below from these tables was checked against a downloaded copy of the page.
- The tutorial's code and data in <https://github.com/xuyiqing/lalonde>, `tutorial/02-LDW.Rmd` and `tutorial/data/`. The sample counts below are row counts of `trimmed.RData` and `lalonde.RData`. Table B1 loads `trimmed.RData` before it estimates (`02-LDW.Rmd`, line 153). Only row counts were read from these files.
- The paper, arXiv 2406.00827v3, read as PDF text. Each quotation below was checked against that text. Its figures give no readable intervals, so none are used. The published version (doi 10.1257/jep.20251440) was not read.

Their numbers are *estimate*s from their own runs. They are labeled "Imbens and Xu" below. A difference inside one column is marked "arithmetic". This section sets no number from one population against a number from another (same-population rule, spec §6.3).

### The same data, with four printed discrepancies

Imbens and Xu's LDW samples are the Dehejia–Wahba files that this project uses. Their `lalonde.RData` holds 445 men in the experimental sample, 185 of them treated, and 16,177 men in LDW-CPS1, which is 185 plus 15,992 (arithmetic). Their benchmark on the full experimental sample is \$1,794.34 (SE 670.82). This project's G0 check reproduces the same \$1,794 ([`DATA_AUDIT.md`](DATA_AUDIT.md)).

Four printed figures disagree with the data:

- The paper's text and the tutorial print 280 experimental controls. The paper's own Table 1 and Figure 1 print 260, and their data file holds 260 (445 − 185, arithmetic). So 280 is a misprint.
- The paper prints 15,922 CPS-SSA-1 controls, in the text and in Table 1. The tutorial, their data file and `cps_controls.txt` have 15,992.
- The paper prints 164 treated men in trimmed LDW-CPS (section 3.3 and Figure 1). The stored trimmed file has 163 (*confirm*: the paper may come from another run).
- The paper's footnote 9 lists a placebo difference in means of −\$14,056 for one panel. Table B2 gives −\$1,456.55 for trimmed LDW-CPS1. One of the two is misprinted (*confirm*).

### How their trimmed samples differ from R and R_psid

Both projects trim on a model of membership in the NSW sample, with the same ten covariates and the same thresholds. The rest differs.

| Step or count | This project (spec §7.2, freeze §5.2) | Imbens and Xu (paper §3.1, `02-LDW.Rmd`) |
|---|---|---|
| Membership model | Probit BART, fit on the 445 NSW men and the comparison sample | Generalized random forest (GRF), fit on the treated men, the experimental controls and the comparison sample |
| Threshold c | 0.9 for CPS-SSA-1, 0.8 for PSID-1 | the same |
| Rule for dropping NSW men | the posterior probability that the score is at least c reaches 0.5 | the estimated score is at least c |
| Rule for comparison men | drop men below the lowest retained NSW score | re-estimate the score without the experimental controls, then match 1:1 |
| Intervals | 2,000 stratified bootstrap replicates, all models refit, b̂ with its own interval | robust SEs, no interval for the gap to the benchmark |
| CPS-SSA-1: treated, experimental controls, comparison men | 154, 204, 3,979 | 163, 223, 163 |
| PSID-1: treated, experimental controls, comparison men | 64, 69, 857 | 80, 88, 80 |
| CPS-SSA-1 placebo: treated, experimental controls, comparison men | 154, 207, 6,547 | 168, 233, 168 |
| PSID-1 placebo: treated, experimental controls, comparison men | 71, 79, 1,051 | 76, 87, 76 |

Their counts are row counts of `trimmed.RData`. So "trimmed LDW-CPS1" and R hold different NSW men, and so do "trimmed LDW-PSID1" and R_psid. Each benchmark below belongs to its own population.

### CPS-SSA-1, each on its own population

The rows pair each arm with its nearest counterpart in Table B1. The pairs share a method family. They are not the same estimator.

| Quantity, outcome RE78 | This project, R (154 treated) | b̂ | Imbens and Xu, trimmed LDW-CPS1 (163 treated) | Estimate minus their benchmark (arithmetic) |
|---|---|---|---|---|
| Experimental benchmark | \$2,037, 95% [\$593, \$3,624] | (reference) | \$1,911.04 (737.71) | (reference) |
| Unadjusted difference | A0 −\$1,978 | −\$4,016 | difference in means \$1,483.82 (824.44) | −\$427.22 |
| Linear regression | A1 \$1,300 | −\$737 | regression \$1,751.16 (824.20) | −\$159.88 |
| Propensity weighting | A2 \$1,925 (primary) | −\$112 | IPW-GRF \$1,343.01 (826.44) | −\$568.03 |
| Entropy balancing | A3 \$1,654 | −\$383 | \$1,472.12 (812.92) | −\$438.92 |
| Augmented weighting | A4 \$1,665 | −\$372 | AIPW-GRF \$1,426.58 (815.99) | −\$484.46 |

Sources: [`benchmark.md`](results/benchmark.md), [`estimates.md`](results/estimates.md) and Table B1. Table B1's other trimmed CPS estimates have no counterpart here. Two of them lie above their benchmark: nearest-neighbor matching, \$2,137.90 (946.11), and DML-ElasticNet, \$1,912.25 (818.40). The A6 design (conditional difference in differences) has no counterpart in their tables.

**Placebo, outcome RE75.**

| Quantity | This project, R_P | Imbens and Xu, trimmed LDW-CPS1 (placebo trimming) |
|---|---|---|
| Experimental contrast | \$228, 95% [−\$482, \$915] | \$273.86 (334.27) |
| Propensity weighting | A2 −\$1,379, 95% [−\$2,334, −\$563], verdict inconclusive | IPW-GRF −\$1,674.99 (500.00) |
| Entropy balancing | not run | −\$1,231.01 (468.56) |

Both projects trim the placebo region without RE75 and U75. Sources: [`placebo.md`](results/placebo.md) and Table B2.

### PSID-1, each on its own population

| Quantity, outcome RE78 | This project, R_psid (64 treated) | b̂ | Imbens and Xu, trimmed LDW-PSID1 (80 treated) | Estimate minus their benchmark (arithmetic) |
|---|---|---|---|---|
| Experimental benchmark | \$128, 95% [−\$2,014, \$2,353] | (reference) | \$306.29 (985.98) | (reference) |
| Linear regression | A1 −\$1,724 | −\$1,852 | regression −\$1,939.59 (1154.45) | −\$2,245.88 |
| Propensity weighting | A2 −\$848 (primary) | −\$976 | IPW-GRF −\$2,117.63 (1270.02) | −\$2,423.92 |
| Entropy balancing | A3 −\$1,740 | −\$1,868 | −\$1,776.73 (1551.89) | −\$2,083.02 |
| Augmented weighting | A4 −\$1,369 | −\$1,497 | AIPW-GRF −\$1,830.25 (1169.91) | −\$2,136.54 |
| Placebo: experimental contrast (RE75) | −\$388 on R_P,psid | | −\$210.15 (693.12) | |
| Placebo: propensity weighting (RE75) | A2 −\$2,762 on R_P,psid, verdict withheld | | IPW-GRF −\$4,199.29 (1022.62) | |

Sources: [`psid.md`](results/psid.md), Tables B1 and B2. The b̂ column is this project's estimate minus its benchmark on R_psid.

### What agrees

Each statement below holds inside each project's own population.

- **CPS-SSA-1, outcome RE78.** The four paired adjusted estimates fall below their benchmark in both projects: by \$160 to \$568 in Imbens and Xu's sample (arithmetic), and with b̂ from −\$737 to −\$112 on R. This is consistent with spec §5.1's expectation of downward bias in the levels arms. Two of Imbens and Xu's unpaired estimates, nearest-neighbor matching and DML-ElasticNet, lie above their benchmark. No interval here excludes zero, so neither project establishes the sign. Imbens and Xu add a warning about this sample. The Dehejia–Wahba subsample with CPS "appears to be an outlier in its ability to recover experimental benchmarks" (paper, just before "Validation Through Placebo Analyses"). This project's agreement on R carries the same warning.
- **CPS-SSA-1 placebo.** In both projects the experimental contrast is near zero, and its interval contains zero. The weighted contrasts are negative, and their intervals exclude zero.
- **PSID-1.** In both projects the benchmark's interval contains zero, and every levels estimate is negative. All ten of Imbens and Xu's trimmed PSID estimates lie below their benchmark, and so do this project's A1 to A4. The weighted placebo contrast is negative, and its interval excludes zero.

### What differs, and why

1. **Who was kept.** This project keeps 154 treated men on CPS-SSA-1, and Imbens and Xu keep 163. On PSID-1 the counts are 64 and 80. Two things differ at once: the model (BART against GRF) and the rule (a posterior probability against a point score). This report does not isolate which one drives the counts. Different men give different benchmarks: \$2,037 on R and \$1,911.04 on their sample. Each benchmark is for its own population, and this report does not test one against the other.
2. **The comparison group.** Imbens and Xu match 1:1 after trimming, so their trimmed CPS-SSA-1 sample holds 163 CPS men, one for each treated man. R keeps 3,979 CPS men and leaves the adjustment to the arms. The A0 row shows the result. On R, the unweighted CPS mean is above the treated mean, so A0 is −\$1,978. In their matched sample, the difference in means is already \$1,483.82. Their adjusted estimates then start from a group that matching has made similar to the treated men.
3. **The verdict rule.** Imbens and Xu test the placebo against zero. Their trimmed placebo estimates "remain statistically different from zero", and they read the placebo tests as failing to support unconfoundedness. This project's freeze §4 rule asks instead whether the 90% interval lies inside or wholly outside [−\$1,000, \$1,000]. The A2 placebo interval crosses −\$1,000, so the verdict is "inconclusive". The A2 95% interval, [−\$2,334, −\$563], also excludes zero. So under their test the result would fail. The two projects differ in the rule, not in the estimate.
4. **The PSID-1 conclusion.** Imbens and Xu write that, with LDW-PSID, modern estimators "fail to recover the ATT". On their trimmed sample the estimates are negative, while the benchmark is positive and not significant. This project's A2 and A6 "agree within δ" on R_psid. The b̂ 90% intervals lie inside [−\$3,400, \$3,400] because δ is wide, not because the estimates are close: A2's b̂ is −\$976, and its 90% interval reaches −\$3,137. The two readings come from the same pattern, negative estimates beside a benchmark near zero.
5. **Inference.** Imbens and Xu report a robust SE for each estimate and for the benchmark separately. This project bootstraps the benchmark and every arm in the same replicates. So b̂ gets its own interval, which includes the sampling variance of the experimental controls. Their tables give no interval for the gap to the benchmark, so no verdict of the spec §8.2 kind can be read from them.
6. **What the agreement means.** Imbens and Xu write that agreement on LDW-CPS "may have given researchers a false sense of confidence". This report reaches a matching conclusion by another route. A2 agrees within δ, but the placebo is not a pass, and Λ\* = 1.0752 shows that a small departure from the assumption puts zero in the 95% interval (see "Sensitivity analysis" and "Limitations").

### Beside the blinded statement

Imbens and Xu read the same data after their own benchmark was known. Their reading gives a second point of reference for the statement's sentences on trust. Their numbers describe their trimmed LDW-CPS1 sample, 163 treated men matched 1:1 to CPS men, not R. This table reports facts only. It does not score the statement.

| Item | In the statement | Imbens and Xu, trimmed LDW-CPS1 | Source |
|---|---|---|---|
| Sign of the effect | NSW raised 1978 earnings | Their benchmark is \$1,911.04 (SE 737.71). Every adjusted estimate in Table B1 is positive. | tutorial Table B1 |
| Confidence | "limited confidence in that causal conclusion" | Agreement on LDW-CPS "may have given researchers a false sense of confidence" | paper, "Estimating the ATT" |
| Placebo | −\$1,379, inconclusive. It "raises concern about comparability". | Their trimmed placebo estimates "remain statistically different from zero". They read the placebo tests as failing to support unconfoundedness. | paper, "Validation Through Placebo Analyses"; tutorial Table B2 |

All numbers are *estimate*s. Both readings treat agreement with the benchmark as weak evidence for the identifying assumption. The statement says the placebo "does not directly measure bias in the 1978 estimate". Imbens and Xu treat a failed placebo as evidence against unconfoundedness. "What differs, and why", item 3, explains why the same pattern of placebo estimates gets an inconclusive verdict here and a failure there.

### Omitted-variable bias beside Figure B3 (added after the sign-off)

Spec §9 (optional) asks for the analysis of Cinelli and Hazlett (2020) "for comparison with Imbens and Xu's appendix". Claude added this part on 2026-12-07, at Lowell's request and after he signed off the rest of this section. Lowell read and approved it the same day. After his approval, Claude narrowed one sentence in "What it adds" to the model and benchmark it holds for, and added the pointer to the scripts in "The rerun". This project's numbers in it are *exploratory* (`DEVIATIONS.md`, "After G5"). Sources: [`ovb_re75.md`](results/ovb_re75.md), [`ovb.md`](results/ovb.md), and tutorial chapter 2, Figure B3, with the code behind it (`02-LDW.Rmd`, lines 439 to 455, and `sens_ana` in `functions.R`).

**Their analysis.**

- **Sample.** It is not Table B1's matched sample. `sens_ana` receives the untrimmed LDW-CPS1 (185 treated men, 15,992 CPS men) or LDW-PSID1. It fits its own GRF probability forest (seed 1234, 4,000 trees, no experimental controls appended) and keeps the men whose score is strictly between 0.1 and 0.9. This is a third population, neither R nor their 163/163 sample.
- **Model.** Least squares of RE78 on the treatment and the ten covariates, all linear. The benchmark is `re75` alone, with k_D = k_Y = k, at k = 1, 2, 3 for CPS and k = 1 for PSID.
- **Figure.** The figure shows contours of the estimate and labels each benchmark point with its adjusted estimate. Read from the image: on CPS, 1,900 unadjusted (rounded in the label), 1,809.47 at 1×, 1,752.39 at 2× and 1,695.29 at 3×. On PSID, 2,600 unadjusted and −231.84 at 1×. The labels overlap in the image, so these readings are *confirm*.

**The rerun.** Claude reran their steps with grf 2.6.1 and sensemakr 0.1.6 in R 4.6.1. Their package versions are not recorded. Two runs gave identical output. Their sample kept 453 men, 149 of them treated, on CPS, and 314 men, 146 treated, on PSID. The rerun is close to the figure but not equal to it. A different grf version that keeps slightly different men would explain that (*assumption*). Their reading holds in the rerun: on CPS the estimate stays positive at 3×, and on PSID it turns negative at 1×. This project's `ovb.py` gives sensemakr's numbers on the rerun samples to every printed digit. The rerun is `scripts/nsw_ix_figb3_rerun.R`, and the check of `ovb.py` is `scripts/nsw_ix_ovb_check.py`. Both read Imbens and Xu's `lalonde.RData`, not this project's raw files. The script header records the repository head and the file's digest.

**Side by side, CPS-SSA-1, each on its own population.** The adjusted coefficient for a confounder k times as strong as the benchmark, in dollars (*estimate*s).

| Source | Population | Basis and benchmark | Unadjusted | k = 1 | k = 2 | k = 3 |
|---|---|---|---|---|---|---|
| Their Figure B3 (*confirm*) | their score-trimmed LDW-CPS1 | linear, `re75` | 1,900 | 1,809.47 | 1,752.39 | 1,695.29 |
| Rerun of their steps | 453 men, 149 treated | linear, `re75` | 1,906.57 | 1,870.99 | 1,835.40 | 1,799.81 |
| This project | R: 154 treated, 3,979 CPS men | linear, `re75` | 1,004 | −61 | −1,140 | −2,232 |
| This project | R | phi, `re75` alone | 1,114 | 898 | 682 | 466 |
| This project | R | phi, group `re75, re75_2, u75` (`ovb.md`) | 1,114 | −386 | −1,913 | −3,469 |

On PSID-1 the rerun gives 2,538.95 unadjusted and −271.13 at 1×. This project ran no omitted-variable-bias analysis on R_psid.

**Why the readings differ.**

1. **Population.** With the same model and benchmark, their sample stays positive at 3× and R turns negative at 1×. The difference is in how strongly `re75` predicts treatment. Its partial R² with the treatment, given the other covariates, is 0.00017 in the rerun sample and 0.0116 on R (*estimate*s). After their score trim, a third of the men are treated, and `re75` adds almost nothing to the other covariates as a predictor of treatment. R keeps 3,979 CPS men, among whom `re75` still separates the treated men. A benchmark that hardly predicts treatment implies a small bias, so their bound is small.
2. **Benchmark and basis on R.** On phi, `re75` alone is weak: `re75_2` and `u75` carry most of what 1975 earnings say about treatment, and its partial R² with the treatment is 0.0031. The group of all three terms gives −\$386 at 1×. On the linear basis `re75` carries that information alone and gives −\$61. Spec §9 names "1975 earnings as the benchmark covariate", so the group is the closer reading here (*assumption*).
3. **Target.** Both analyses describe a regression coefficient, not an arm. On R the coefficient is \$1,114, not A2's \$1,925. Their coefficient (about \$1,900) is not their Table B1 estimate either. `ovb.md` states when such a coefficient is the ATT.

**What it adds.** Imbens and Xu find the CPS estimate "less sensitive to potential confounders" than the PSID estimate. On R, their model and benchmark (linear, `re75` alone) give a coefficient that a confounder as strong as `re75` brings to zero. So does the grouped benchmark on phi. Only `re75` alone on phi stays positive at 3×, and item 2 explains why that benchmark is weak. That agrees with this project's own sensitivity result, Λ\* = 1.0752. So the robustness in Figure B3 belongs to their trimmed sample. It does not carry over to R under their own model and benchmark.

### Limits it shows

- **The regions depend on the trimming design.** Both projects use the same ten covariates and the same thresholds, c = 0.9 and 0.8. Still, R keeps 154 treated men where their trimmed sample keeps 163, and R_psid keeps 64 where theirs keeps 80. This project ran one trimming design, so it cannot say how much its benchmark and its b̂ would move under another.
- **δ is wide for PSID-1.** On R_psid the benchmark is \$128, and every levels arm is negative. Imbens and Xu read the same pattern on their sample as a failure. Here A2 and A6 "agree within δ", because δ = \$3,400 is wider than the gap. So "agrees within δ" does not separate a close estimate from an imprecise one.
- **The placebo rule cannot flag a gap that a test against zero flags.** The freeze §4 rule called the A2 placebo "inconclusive". Its 95% interval, [−\$2,334, −\$563], excludes zero, and Imbens and Xu would read that as a failure. An analyst who saw only the verdict would miss that signal.
- **The comparison rests on their published tables.** Their numbers were not rerun with this project's code. The one exception is Figure B3, which was rerun after the sign-off (see above). Their SEs are robust SEs, not bootstrap intervals, so no b̂ verdict can be read from them. Four printed figures in their materials disagree with their data.

**Second reading (added after the sign-off, *exploratory*).** Two places in this section read Λ\* = 1.0752 on R: "What differs, and why", item 6, and "What it adds". Λ also absorbs misspecification of the logistic odds model. So a Λ\* near 1 means that the A2 interval is fragile to any departure, not to confounding alone.

## Deviations

Source: [`DEVIATIONS.md`](DEVIATIONS.md). Three rows are logged up to G5. Two are post-freeze code changes, both in `src/nsw_causal/a5.py`. The third records a withheld verdict. Each row gives its timing relative to the unblinding steps of spec §8.3.

1. `predictive_check` requires its seed (after step 1, before step 2). Every G4 call passed the frozen seed, so no result depends on it.
2. `a5_att` was added (during step 3, before the A5 fit). The A5 ATT and its intervals depend on it and are *exploratory*.
3. The PSID-1 placebo verdict on R_P,psid is withheld under plan 2's rule G10 (after step 6, in the PSID-1 run). Freeze §4 alone would give a verdict. No estimate or interval changed.

No frozen value changed after the tag. The freeze, the memo and the two region files are unchanged since `nsw-design-freeze-v1`.

After the G5 sign-off, three *exploratory* analyses were logged in a separate part of `DEVIATIONS.md`, "After G5": the omitted-variable-bias analysis with `re75` alone, LaLonde's full male sample, and the Dehejia–Wahba subsample without the 1974 terms. None changes a frozen value, a region file or a verdict above.

Stage 2 added three more rows to "After G5" on 2026-12-07, so that part now has six rows (*exploratory*): the second readings R5–R7, R10 and R11 of the stored replicates for arms A2 and A6 on R, R_psid, R_L and R_N (no outcome load), the lower bound on confounding strength of De Bartolomeis et al. (2024), requirement R8, for arm A2 on R and R_psid (two outcome loads, `treated, cps` and `treated, psid`), and the 49 simulation prediction rows scored again under two rules, requirement R12 (no outcome load).

A further row of 2026-12-07 rewords the R10 caveat of the second readings after Lowell's ruling (no outcome load). Stage 3 added five rows on 2026-12-08, all *exploratory*:

- the bias with the controls as pseudo-treated (requirement 13), on R, R_psid, R_L and R_N.
- the adjusted benchmark `bench_or` (requirement 14), on the same regions.
- the doubly robust A6 (requirement 15), on the same regions.
- A6 and the doubly robust A6 on R_P (requirement 16).
- A5 under both outcome models on R and R_psid, with the retransformation check on R (requirement 17).

The first four rows share three outcome loads by `scripts/nsw_new_estimates.py`. The fifth row has two, `treated, cps` and `treated, psid`, by `scripts/nsw_a5_both.py`. Each row was committed before its loads. "After G5" now has twelve rows. None changes a frozen value, a region file or a verdict above.

Stage 4 added three rows, all *exploratory*:

- the frozen bootstrap statistics rerun with fractional random weights (requirement 18), on R, R_psid, R_L, R_P and R_P,psid. The row is dated 2026-12-08. Its run made three outcome loads by `scripts/nsw_frw.py`.
- the sensitivity interval, Λ\*, Λ_b and the R8 bound under the sharp bounds of Dorn and Guo (requirement 19), on R and R_psid. The row is dated 2026-12-09. Its run made two outcome loads by `scripts/nsw_sharp_bounds.py`.
- block calibration of Λ (requirement 20), on R and R_psid. The row is dated 2026-12-09. Its run read covariates only and made no outcome load.

Each row was committed before its run. "After G5" now has fifteen rows. None changes a frozen value, a region file or a verdict above.

Stage 5 added one row, *exploratory*: the R21 cut and the second region on the offset-corrected odds scale (requirement 21), on CPS-SSA-1 and PSID-1. The row is dated 2026-12-09. It records Lowell's pick of the density ratio 85.083. It was committed in `a70c441`, before the two outcome loads of 2026-12-13 by `scripts/nsw_odds_region_run.py`. "After G5" now has sixteen rows. None changes a frozen value, a region file or a verdict above.

Stage 6 added one row, *exploratory*: the simulation of the whole pipeline (requirement 24). The row is dated 2026-12-15. It was committed before the pilots and made no outcome load. Stage 7 added one row: the wording corrections of requirement 25 and Lowell's rulings of 2026-12-31 on how two Stage 6 results are read. It made no outcome load. A further row of 2026-12-31 records the smallest margins for equivalence. It made no outcome load. "After G5" then had nineteen rows. None changes a frozen value, a region file or a verdict above.

The *exploratory* analysis of the A5 shift on R brought "After G5" to twenty rows (*closed form*, `DEVIATIONS.md:19–38`) with an entry committed on 2026-12-31 before the single CPS load.

## Limitations

**What the checks cannot establish (done-means 5).**

- Balance on phi, the fit of the A5 model, the placebo and the agreement among A0 to A5 cannot establish the no-unmeasured-confounding assumption. All of A0 to A5 rest on that one assumption (spec §2, §7.4).
- A passed placebo would not have proved the design valid. This placebo was inconclusive.
- Agreement within δ between A2 and the benchmark is a property of this sample and region. It does not show that the assumption holds elsewhere.

**What an analyst without the experiment could have concluded.** After steps 1 to 4, the analyst had these facts (*estimate*s):

- a positive A2 estimate, \$1,925, with a 95% interval [\$371, \$3,553] that excludes 0.
- adjusted arms ranging from \$1,300 to \$2,230.
- an inconclusive placebo with a negative point value.
- Λ\* = 1.0752: a small departure from the assumption puts 0 in the 95% interval.

These facts support a positive effect if the assumption holds. They cannot show whether it holds. Lowell's [blinded statement](BLINDED_STATEMENT.md) records what this analyst concluded.

**What the comparison with Imbens and Xu shows.** It shows four limits of this project's design and verdict rules. They are listed in the section "Comparison with Imbens and Xu", part "Limits it shows".

**Other limitations.**

- The outcome lock is an honor system (spec §6.4, §8.3). The raw files stay readable. [`ACCESS_LOG.md`](ACCESS_LOG.md) records each loader call that returned outcomes, but it cannot record a read outside the loader.
- The intervals treat comparison men as independent draws, because the files carry no survey-design information. They also ignore the uncertainty in R, which is held fixed in every replicate (spec §7.4).
- The placebo is a pre-registered diagnostic, not a blinded test. RE75 values were visible during design (spec §8.3 step 2).
- The CI_Λ coverage rests on *assumption*s that the paper does not prove: stratified resampling and a fixed R. Λ also absorbs misspecification of the logistic model (see "Sensitivity analysis").
- A3 is outside the sensitivity paper's theorem. The grouped outcome-side bound in the omitted-variable-bias analysis is an adaptation (*assumption*). Its β is the ATT only under conditions that these data do not test.
- The CPS RE78 ceiling: 291 retained CPS men sit at \$25,564.7, with an A2 weight share of 0.0102. Their earnings above the cap are unknown, so the size of the upward push on the A2 ATT is unknown (memo row 6).
- Results depend on the sample definition. The Dehejia–Wahba subsample has an irregular selection rule, and results are known to move with the sample definition (spec §5.1). LaLonde's full male sample was run after the sign-off, as an *exploratory* analysis (section "LaLonde's full male sample"). There, A2's 95% b̂ interval excludes zero.
- τ_R describes the retained NSW men only, for one earnings year. It says nothing about the dropped men or about later years.
- The A5 ATT is *exploratory*, and no prior sensitivity run was made for A5.

**Second reading (added after the sign-off, *exploratory*).** The facts above read Λ\* = 1.0752 on R. Λ also absorbs misspecification of the logistic odds model. So a Λ\* near 1 means that the A2 interval is fragile to any departure, not to confounding alone. The lower bound on confounding strength is 1.0000 on R and 1.0000 on R_psid (*exploratory*, see "Sensitivity analysis" and "PSID-1"). So at these sample sizes the trial cannot detect confounding. A bound of 1 does not show that A2 is unconfounded.

**Later additions (*exploratory*).** The list "Later additions" on page one names the sections that hold the new estimates, the resampling and sharp-bound results, the second region and the simulation. The limits of each are stated in its own block. On R, the sharp Λ\* is 1.0964 and the frozen Λ\* is 1.0752 (*estimate*s), so both are near 1.

## Reproducibility (done-means 7)

**Environment.** Python 3.13.16 with uv (freeze §8). Package versions from [`uv.lock`](../../uv.lock), as the freeze and the run files record them:

| Package | Version |
|---|---|
| jax | 0.12.1 |
| numpyro | 0.22.0 |
| polars | 2.1.0 |
| arviz | 1.3.0 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| matplotlib | 3.11.2 |
| bartz | 0.15.0 |

`jax_enable_x64` stays off in every module. BART runs before anything turns it on (spec §4).

**Data digests** (*closed form*, SHA-256, from `data/raw/nsw/SHA256SUMS`, freeze §5.4 and §7, `results/psid.md` for the PSID-1 files, and `shasum -a 256` on `near_treated_cps.parquet` as committed in `01bae90`):

```
e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3  data/raw/nsw/nswre74_treated.txt
a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5  data/raw/nsw/nswre74_control.txt
dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8  data/raw/nsw/cps_controls.txt
73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc  data/raw/nsw/psid_controls.txt
ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8  data/processed/nsw/region_cps.parquet
481b4b574d786c77e30b35e164ee7a34abc208db02e7df64af1ddeb96044f2d1  data/processed/nsw/region_placebo_cps.parquet
6ca7ea4c22fcddd3c0ed93a3fa50eed499c2d316c9350fab2f82d666d6cdac12  data/processed/nsw/near_treated_cps.parquet
cfb70c1b6f93af014ce5698d50413c26ffc8c69beda360761eeef00f58f086be  data/processed/nsw/region_psid.parquet
dc2b6cc92aa8f7991317b02c4d8f9ca53ae33bfe60449d8a2fe1802de80270d2  data/processed/nsw/region_placebo_psid.parquet
9f6b685702b45204a6cde75b09262d22d1ed3dfc15f5a12f5faf5a588b73b42b  data/processed/nsw/near_treated_psid.parquet
c4b3fd613b0938277427201945b86ee0d4ea64071554cb2a0a7be09c21f6a4b8  data/processed/nsw/region_odds_cps.parquet
6f1c4e8de07c26bf75929841e8740a25ec0a41b4f8f8e837dde4392a71ddb39f  data/processed/nsw/region_odds_placebo_cps.parquet
59331f4bd14ebd8575c243392e19f8b894143c25faec52071239af1fc8d2c4bc  data/processed/nsw/region_odds_psid.parquet
ae96c60084945b581a0db599dc0788ebc50bf02feca7d469122ce61337a4d3bd  data/processed/nsw/region_odds_placebo_psid.parquet
ab65cd58de17a78b692e66e4d714219259ac180428f24c42ddbb928cfb1820fe  data/raw/nsw_lalonde/nsw_treated.txt
8fd745ed2c3426bb77e34b395fb84d456d346ba545af58a65b4963160b0699fd  data/raw/nsw_lalonde/nsw_control.txt
1db7de9ecd52c8963a84cfd1e00b87a83c2e4b77f30ed60348f1a8f53f095911  data/processed/nsw/region_lalonde_cps.parquet
f1b9b9b23101a4cf098ec48ca6d115e6f54d9d8f2ce7e014f9a48cf6bec38e58  data/processed/nsw/region_dw_no74_cps.parquet
```

The last four lines are for the *exploratory* runs after G5. The first three belong to the LaLonde run (`data/raw/nsw_lalonde/SHA256SUMS`, `results/lalonde.md`). The last one belongs to the subsample run without the 1974 terms (`results/dw_no74.md`). The four `region_odds_*` lines before them are also for an *exploratory* run after G5: the R21 regions R_O, R_O,P, R_O,psid and R_O,P,psid (`shasum -a 256` on the files as committed in `a10fc16`, and `results/odds_region.md`).

Check the raw files with `(cd data/raw/nsw && shasum -a 256 -c SHA256SUMS)`. Each G4 and G5 run file records that check.

**Tag.** The design freeze is the annotated tag `nsw-design-freeze-v1`, on commit `4d753a9`.

**Commands and runs.** Each command runs from the repository root. "Head" is the commit the run started from, as its output file records. A dash means that the output file is the record.

| Step | Command | Head | Output |
|---|---|---|---|
| G0 check of published figures | `uv run python scripts/nsw_g0_reproduce.py` | `f265f0d` | pass or fail lines only |
| G0 audit | `uv run python notebooks/nsw_01_audit.py` | – | [`DATA_AUDIT.md`](DATA_AUDIT.md) |
| G2 simulation | `uv run python scripts/nsw_sim.py ...` (7 runs), then `uv run python scripts/nsw_sim_table.py` | – | [`sim/TABLE.md`](sim/TABLE.md) |
| G3 design | `uv run python notebooks/nsw_02_design.py` | – | [`figures/design_tables.md`](figures/design_tables.md) |
| Step 2 placebo | `uv run python notebooks/nsw_03_placebo.py` | `fdb343d` | [`results/placebo.md`](results/placebo.md) |
| Step 3 estimates | `uv run python notebooks/nsw_04_estimates.py` | `2615169` | [`results/estimates.md`](results/estimates.md), [`results/re78_audit.md`](results/re78_audit.md), [`results/pretrend.md`](results/pretrend.md) |
| Step 3 A5 | `uv run python notebooks/nsw_05_a5.py` | `94f4754` | [`results/a5.md`](results/a5.md) |
| Step 4 sensitivity | `uv run python notebooks/nsw_06_sensitivity.py` | `3d9bbf3` | [`results/sensitivity.md`](results/sensitivity.md), [`results/ovb.md`](results/ovb.md) |
| Step 6 benchmark | `uv run python notebooks/nsw_07_benchmark.py` | `fce01f9` | [`results/benchmark.md`](results/benchmark.md) |
| PSID-1 run | `uv run python notebooks/nsw_08_psid.py` | `ed7f800` | [`results/psid.md`](results/psid.md) |
| After G5, *exploratory*: OVB with `re75` alone | `uv run python notebooks/nsw_09_ovb_re75.py` | `43151d8` | [`results/ovb_re75.md`](results/ovb_re75.md) |
| After G5, *exploratory*: LaLonde's male sample | `uv run python notebooks/nsw_10_lalonde.py` | `6f3f85a` | [`results/lalonde.md`](results/lalonde.md) |
| After G5, *exploratory*: DW subsample without the 1974 terms | `uv run python notebooks/nsw_11_dw_no74.py` | `89248eb` | [`results/dw_no74.md`](results/dw_no74.md) |
| After G5, *exploratory*: early-assignment check (requirement 23) | `uv run python scripts/nsw_early_assignment_check.py` | – | [`results/early_assignment.md`](results/early_assignment.md) |
| After G5, *exploratory*: Figure B3 rerun | `Rscript --vanilla scripts/nsw_ix_figb3_rerun.R <lalonde.RData> <dir>`, then `uv run python scripts/nsw_ix_ovb_check.py <dir>` | – | printed only; reported in "Omitted-variable bias beside Figure B3" |
| After G5, *exploratory*: second readings R5–R7, R10 and R11 on R, R_P, R_psid, R_L and R_N, from the stored replicates `boot_r_cps_step6.parquet`, `boot_r_psid.parquet`, `boot_r_lalonde.parquet`, `boot_r_dw_no74.parquet` and `placebo_boot.parquet` (no outcome load) | `uv run python scripts/nsw_second_readings.py` | `6bec572` | [`results/second_readings.md`](results/second_readings.md) |
| After G5, *exploratory*: R8 lower bound on R and R_psid, from `region_cps.parquet`, `region_psid.parquet` and the step files `boot_r_cps_step6.parquet` and `boot_r_psid.parquet` (outcome loads `treated, cps` and `treated, psid`) | `uv run python scripts/nsw_lower_bound.py` | `673481e` | [`results/lower_bound.md`](results/lower_bound.md) |
| After G5, *exploratory*: R12 prediction scoring under two rules, scenarios (a) to (g), from the run files `core`, `a5_core`, `a5_two_part_b`, `a6_g`, `g_levels` and `d_f` in `sim/` (no outcome load) | `uv run python scripts/nsw_prediction_rules.py` | `16da6ba` | [`results/prediction_rules.md`](results/prediction_rules.md) |
| After G5, *exploratory*: R13–R16 on R, R_psid, R_L, R_N and R_P, from `boot_r_cps_step6.parquet`, `boot_r_psid.parquet`, `boot_r_lalonde.parquet`, `boot_r_dw_no74.parquet` and `placebo_boot.parquet` as the stored replicates to reproduce (outcome loads `treated, control, cps`, `treated, control, psid` and `lalonde treated, lalonde control`) | `uv run python scripts/nsw_new_estimates.py` | `05da363` | [`results/new_estimates.md`](results/new_estimates.md), `results/boot_new_<region>.parquet` |
| After G5, *exploratory*: R17, A5 under both outcome models on R and R_psid, and the retransformation check on R, with fit seed 20261215 and control-mean seed 20261216 (outcome loads `treated, cps` and `treated, psid`) | `uv run python scripts/nsw_a5_both.py` | `8f9a916` | [`results/a5_both.md`](results/a5_both.md) |
| After G5, *exploratory* A5 shift on R (plan 10, one `cps` load) | `uv run python scripts/nsw_a5_shift.py` | `44cdbed` | [`results/a5_shift.md`](results/a5_shift.md) |
| After G5, *exploratory*: R17, the prior predictive gate of the unequal-variance prior (plan 5, D3) against the frozen two-part prior, on the covariates of R, seeds 20261206, 1, 2, 3 and 4 (no outcome load) | `uv run python scripts/nsw_a5_het_prior.py` | `1b7eefd` | [`results/a5_het_prior.md`](results/a5_het_prior.md) |
| After G5, *exploratory*: R18, the frozen bootstrap statistics with fractional random weights on R, R_psid, R_L, R_P and R_P,psid, beside the stored replicates `boot_r_cps_step6.parquet`, `boot_r_psid.parquet`, `boot_r_lalonde.parquet` and `placebo_boot.parquet`, with FRW seed 20261217 and seed 20261218 for the Monte Carlo SE of the agreement rule (outcome loads `treated, control, cps`, `treated, control, psid` and `lalonde treated, lalonde control`) | `uv run python scripts/nsw_frw.py` | `56a6abb` | [`results/frw.md`](results/frw.md), `results/boot_frw_<region>.parquet`, `results/boot_frozen_R_P.parquet`, `results/boot_frozen_R_P_psid.parquet` |
| After G5, *exploratory*: R19, the sharp bounds on R and R_psid, on the frozen stratified replicates with seed 20261209, with 14 worker processes for the sharp intervals (outcome loads `treated, cps` and `treated, psid`) | `uv run python scripts/nsw_sharp_bounds.py` | `20ca59d` | [`results/sharp_bounds.md`](results/sharp_bounds.md) |
| After G5, *exploratory*: R20, block calibration of Λ on R and R_psid, from covariates only (no outcome load) | `uv run python scripts/nsw_block_calibration.py` | `e0a14b7` | [`results/block_calibration.md`](results/block_calibration.md) |
| After G5, *exploratory*: R21 candidate cuts on the offset-corrected odds scale, from covariates only, with BART seeds 20261207 and 20261208 (no outcome load) | `uv run python scripts/nsw_odds_region.py candidates` | `689be8c` | [`results/odds_region_candidates.md`](results/odds_region_candidates.md) |
| After G5, *exploratory*: R21, the regions R_O, R_O,psid, R_O,P and R_O,P,psid built at the picked density ratio 85.083, with BART seeds 20261207 and 20261208, from covariates only (no outcome load) | `uv run python scripts/nsw_odds_region.py build` | `a70c441` | [`results/odds_region_build.md`](results/odds_region_build.md), `data/processed/nsw/region_odds_*.parquet` |
| After G5, *exploratory*: R21, the frozen arms A2 and A6, the benchmark, the placebo and readings R5 to R11 on R_O, R_O,psid, R_O,P and R_O,P,psid, with 2,000 stratified replicates and seed 20261209 (outcome loads `treated, control, cps` and `treated, control, psid`) | `uv run python scripts/nsw_odds_region_run.py` | `225b06b` | [`results/odds_region.md`](results/odds_region.md), `results/boot_odds_*.parquet` |
| After G5, *exploratory*: R24, pilot for the overlap factor k at the freeze BART setting (no outcome load) | `uv run python scripts/nsw_sim_pipeline.py pilot-k --settings 2000/2000/4 --workers 8 --out reports/nsw/sim/stage6/pilot_k_freeze` | `f2990ce` | [`sim/stage6/pilot_k_freeze.md`](sim/stage6/pilot_k_freeze.md) |
| After G5, *exploratory*: R24 phase 1, trimming in each replication (no outcome load) | `uv run python scripts/nsw_sim_pipeline.py phase1 --scenarios a,a_low,e_low --workers 8 --out reports/nsw/sim/stage6/phase1` | `855761c` | [`sim/stage6/phase1.md`](sim/stage6/phase1.md), [`phase1_manifest.txt`](sim/stage6/phase1_manifest.txt) (the part files are not in git) |
| After G5, *exploratory*: R24 phase 2, arms, intervals and verdicts (no outcome load) | `uv run python scripts/nsw_sim_pipeline.py phase2 --scenarios a,a_low,e_low --workers 8 --phase1 reports/nsw/sim/stage6/phase1 --out reports/nsw/sim/stage6` | `5b690cf` | [`sim/stage6/phase2.md`](sim/stage6/phase2.md), `sim/stage6/phase2_*.parquet` |
| After G5, *exploratory*: R24 table (no outcome load) | `uv run python scripts/nsw_sim_pipeline_table.py` | in the table header | [`sim/stage6/TABLE.md`](sim/stage6/TABLE.md) |

TABLE.md gives the full command, seed and head of each simulation run.

**Seeds** (*assumption*s, freeze §5.1 and §6.2):

- BART trimming: 20261207, with 20261208 for the stability check.
- Every stratified bootstrap on R and R_P: 20261209, 2,000 replicates, group keys `treated`, `control` and `comparison`.
- A5 Normal fit 20261210, its control mean 20261211, the predictive check and switch 20261212.
- A5 two-part fit 20261213, its control mean and ATT 20261214.
- Simulation: root seed 20261206.
- After G5, *exploratory*: 20261215 (A5 unequal-variance two-part fit) and 20261216 (its control mean), 20261217 (fractional random weights), 20261218 (Monte Carlo SE of the agreement rule) and 20261219 (root seed of the whole-pipeline simulation and its k pilot).

**Tests.** `uv run pytest`, `uv run ruff format --check .` and `uv run ruff check .`.

**Access log.** [`ACCESS_LOG.md`](ACCESS_LOG.md) has 15 `granted` rows: one G0 row, seven G4 rows, three G5 rows and four rows after G5 (*closed form*, a count of rows). The four after G5 are the omitted-variable-bias run (`treated, cps`), the LaLonde run (`cps`, then `lalonde treated, lalonde control`) and the run on the Dehejia–Wahba subsample without the 1974 terms (`treated, control, cps`). Of these 15 rows, only the G0 row, the two step-6 rows, the PSID-1 row and the 15th row (the subsample run) name the Dehejia–Wahba `control` sample. The LaLonde row names LaLonde's own controls.

Stage 2 added two rows for the R8 lower bound on R and R_psid, both at head `673481e`: `treated, cps` (purpose `After G5 R8 lower bound cps`) and `treated, psid` (purpose `After G5 R8 lower bound psid`), so the log now has 17 `granted` rows (*exploratory*, a count of rows).

Stage 3 added five rows on 2026-12-08. Three, at head `05da363`, serve requirements 13 to 16, with purpose `post-G5 exploratory new estimators (R13-R16)`: `treated, control, cps`, `treated, control, psid` and `lalonde treated, lalonde control`. Two, at head `8f9a916`, serve requirement 17, with purpose `post-G5 exploratory A5 both models (R17)`: `treated, cps` and `treated, psid`. The rows `treated, control, cps` and `treated, control, psid` also name the Dehejia–Wahba `control` sample. So the log now has 22 `granted` rows (*closed form*, a count of rows, for *exploratory* runs).

Stage 4 added five rows. Three, on 2026-12-08 at head `56a6abb`, serve requirement 18, with purpose `post-G5 exploratory fractional-random-weight bootstrap (R18)`: `treated, control, cps`, `treated, control, psid` and `lalonde treated, lalonde control`. Two, on 2026-12-09 at head `20ca59d`, serve requirement 19, with purpose `post-G5 exploratory sharp bounds (R19)`: `treated, cps` and `treated, psid`. Requirement 20 loaded no outcome and added no row. The rows `treated, control, cps` and `treated, control, psid` also name the Dehejia–Wahba `control` sample. So the log now has 27 `granted` rows (*closed form*, a count of rows, for *exploratory* runs).

Stage 5 added two rows on 2026-12-13 at head `225b06b`. Both serve requirement 21: `treated, control, cps` (purpose `After G5 R21 second region R_O`) and `treated, control, psid` (purpose `After G5 R21 second region R_O,psid`). Both rows also name the Dehejia–Wahba `control` sample. So the log then had 29 `granted` rows (*closed form*, a count of rows, for *exploratory* runs). Stages 6 and 7 loaded no outcome and added no row.

Plan 10 added one `cps` row on 2026-12-31 at head `44cdbed` for `post-G5 exploratory A5 shift on R` (`a5_shift.md:11–14`). Counting all grants (*closed form*, `ACCESS_LOG.md:3–32`), the log now has 30 `granted` rows.

G5 signed off (Lowell, 2026-12-07)

Comparison with Imbens and Xu signed off (Lowell, 2026-12-07)
