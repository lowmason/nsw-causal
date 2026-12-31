# NSW benchmark: exploratory additions after the external critique

> **Status: COMPLETE (2026-12-31)** — implemented by plans 3 to 9 (`specs/plans/completed/`).
> The completion audit of R1 to R26 is at the end of `specs/completed/nsw-benchmark-roadmap.md`.

This spec adds a set of *exploratory* analyses and wording corrections to the finished NSW benchmark. An external critique found that three headline readings are weaker than their labels suggest: the agreement margin, the placebo label and the comparison of the two sensitivity values. The additions give a second reading of each, add estimators and checks that the literature now expects, and extend the simulation so that it measures the error rates of the verdict rules. The version 1 record does not change: its frozen values, labels, region files and verdicts stay as they are.

**Design provenance.** The two sources are `specs/completed/nsw-benchmark-methodology.md` (the description, commit `c9e39a2`) and `specs/completed/nsw-benchmark-critique.md` (the critique). The critique is a first pass: no point was pushed back on in the review session, so the adjudication was done in triage, and Lowell ruled on the three open questions on 2026-12-07. Locators: `(critique C17)` is a numbered critique point, `(critique Q8)` is the critique's answer to the description's question 8, and `(critique rank 4)` is a row of the critique's ranked table. `(methodology comp. 7)` is a component of the description, `(methodology assumption 4)` is a cross-component assumption, and `(methodology results)` is the "Results on record" table. A verdict other than a plain accept is named beside the locator. The version 1 design is `specs/nsw-benchmark-spec.md`, which stays unchanged.

## Motivation

The results on record are weaker evidence than their verdicts suggest, for four reasons.

1. **The margin.** The margin δ = \$3,400 (*assumption*) is 1.7 times the CPS-SSA-1 benchmark of \$2,037 and 26 times the PSID-1 benchmark of \$128 (*estimate*s). An arm with a zero effect estimate, or one with the wrong sign, can "agree". On the full male sample, arm A2 gives −\$421 against a benchmark of \$1,004, and the verdict reads "inconsistent, and agrees within δ" (critique C17, C18; methodology results).
2. **The placebo label.** The CPS-SSA-1 placebo's 90% interval is [−\$2,166, −\$687] (*estimate*). It excludes zero, and the frozen rule calls it "inconclusive" because the rule has no branch for a detected difference (critique C19; methodology comp. 7).
3. **The confounding bound.** The record compares Λ_b = 1.023 with Λ* = 1.075 as point values. A published bound with sampling error gives 1 on both CPS-SSA-1 and PSID-1, so the comparison carries no information beyond the point estimates (critique C29).
4. **The simulation.** The simulation never trims, uses a cheaper interval and never runs the verdict rules, so the verdicts' error rates are unknown. Its prediction-scoring rule was set after the results were seen (critique C33, C35, C44; methodology comp. 10).

The critique also confirms the parts that hold: the identification formula, the exact cancellation, the weight algebra of arms A1 and A3, and the adaptation of the marginal sensitivity model (critique C5 to C8, C12). These need no change.

## Core principle

**The version 1 record stands, and everything here is read beside it.** All outcomes are open, and the verdict rules were frozen before any outcome was read. A margin, label, estimator or region chosen now is post hoc and can be tuned to a result. So no requirement replaces a frozen value or label. Each one adds a reading or an estimate, labels it *exploratory*, and states its timing.

## Requirements

### Record discipline

1. **Log, label, leave unchanged.** Each analysis below gets a row in `reports/nsw/DEVIATIONS.md` ("After G5") before its outcome load. Each outcome load appends a line to `reports/nsw/ACCESS_LOG.md`. Each result carries the label *exploratory*. The freeze, the memo, the tagged code and the existing region files are not edited. New results go in new files under `reports/nsw/results/`. (chosen) Report sections are added to `reports/nsw/REPORT.md` in place, beside the section they qualify. (rejected) Relabeling a frozen verdict in place, which the critique's ranks 1 and 2 ask for: the frozen label is the record of what the pre-stated rule gave. (critique rank 1, rank 2 — accepted in substance, rejected in form)
2. **The same-population rule holds for every new contrast.** The estimate, the benchmark and the bias use the same region. An analysis on the placebo region R_P recomputes the benchmark on R_P.
3. **Read before citing.** The critique marks most of its sources as read at abstract or excerpt level, and it names unread leads. Before a new citation enters the report or `specs/nsw-refrences.md`, the work is read in full, and each fact taken from the critique alone is marked *confirm* until then. The unread leads (Deville and Särndal, Hill and Su, Kline, Duan, Manning and Mullahy, Reifeis and Hudgens, Hall, DiCiccio and Efron) are not cited as support. (critique "Evidence convention", References)
4. **Lowell's files and rulings.** The predictions, the blinded statement and the ruling that withholds the PSID-1 placebo verdict are not edited. Lowell signs off each stage before the next starts.

### Second readings of existing replicates (no new fit)

5. **Correspondence-test vocabulary.** The report maps the four verdict labels to the four outcomes of Steiner and Wong's correspondence test and cites that framework: "agrees within δ" is equivalence, "inconsistent" is difference, "inconsistent, and agrees" is trivial difference, and "inconclusive" is indeterminacy. (critique C16, Q14)
6. **Three readings beside δ.** For arms A2 and A6 on each of the three samples, the report gives the verdict under each reading below, beside the frozen verdict at δ = \$3,400. (chosen, Lowell 2026-12-07)
   - The net-of-transfer margin: \$1,350, half of LaLonde's \$2,700 cost with wages treated as a transfer (LaLonde 1986, note 6, page 605, 1982 dollars, read on 2026-12-31).
   - The sign-preserving margin: the size of the benchmark point estimate on the same region.
   - The two RCT-DUPLICATE measures: the effect estimate lies inside the benchmark's 95% interval, and the standardized difference is below 1.96 in size. The standardized difference is the bias estimate divided by the standard deviation of its joint replicates. This is an adaptation, because the two estimates share the treated men, and the report says so.

   (rejected) One replacement margin: a margin picked after the benchmark is open has no pre-stated status. (rejected) A margin in standard-deviation units of 0.1 to 0.5: the critique gives a range with no rule to choose in it. Steiner and Wong (2018), read in full on 2026-12-31 after the margins were chosen, do give a rule: 0.1 SD or less (page 241), with 0.3 SD accepted for some policy questions (note 9). (critique C17, C18, Q14 — the finding is accepted, the margin choice was Lowell's)
7. **A "difference" branch for the placebo.** The report reads each placebo interval a second time with one added branch: a 90% interval that excludes zero and is not inside ±δ_P is a detected difference, which is a failed design check. The CPS-SSA-1 placebo falls in this branch. The frozen label "inconclusive" stays in the record with a note that points to this reading. δ_P stays at \$1,000. (rejected, Lowell 2026-12-07) Tying δ_P to δ through earnings persistence: the added branch already answers the placebo. (critique C19, C40, Q15, rank 2)
8. **A lower bound on confounding with sampling error.** The report adds the test-inversion bound of De Bartolomeis et al.: the smallest Λ at which the sensitivity interval, with its sampling error, contains the benchmark. It is reported beside Λ_b and Λ*, from the existing replicates. The report states the result plainly when the bound is 1: the trial cannot detect confounding at this sample size. (chosen) Report it beside Λ_b. (rejected) Replace Λ_b, which is a frozen quantity. The conditions of their Proposition 3.2, support inclusion above all, are checked against the retained region before the bound is reported. (critique C29, Q18, rank 3)
9. **Wording for Λ*.** Where the report reads Λ*, it says that Λ also absorbs misspecification of the logistic odds model, so a Λ* near 1 means fragile to any departure, not to confounding alone. (critique C30)
10. **Bracketing.** The report states, for each sample, whether the benchmark lies between the A2 and A6 effect estimates, and cites Ding and Li's bracketing result. The text says that the reading is suggestive because Ding and Li's two testable conditions (Condition 1, stationarity, and Condition 2, stochastic monotonicity; pages 609-610) were not checked here, and the intervals overlap widely. (critique C26, Q10, rank 7)
11. **A pre-trend gate on A6.** The report adds a second reading of each A6 verdict: when the pre-trend contrast's 90% interval excludes zero, the A6 verdict is marked "not supported by the pre-trend". PSID-1 falls in this case (*estimate*: [−\$3,228, −\$819]). (critique C24)
12. **Both scoring rules for the predictions.** A new results file scores Lowell's predictions under the first single-bound rule and under the two-tier rule, side by side. The two-tier count of 40 of 49 is labeled *exploratory* there. The memo and the predictions are not edited. (critique C35, Q21, rank 8)

### New estimates on the existing regions

13. **The bias with controls as pseudo-treated.** On each region, the comparison men are reweighted to the experimental controls' covariates, and the bias is the controls' mean outcome minus that reweighted mean. It is reported beside the frozen bias estimate, and their gap is reported as the measure of chance imbalance between the two experimental arms. Arm A2's method and the joint replicates are reused. (critique C9, rank 5)
14. **An adjusted benchmark that keeps the cancellation.** The benchmark is also computed as the treated mean minus a control-arm outcome model averaged over the treated men's covariates. The report gives it beside the unadjusted benchmark. (rejected) The pooled regression on arm and covariates as the benchmark in a bias contrast: it breaks the cancellation. The form is used on its algebra, with no citation until its source is read. (critique Q11, rank 5)
15. **A doubly robust change design.** Arm A6 gains a doubly robust version: the odds weighting plus a regression of the outcome change among comparison men, after Sant'Anna and Zhao. It runs on the three samples with the frozen replicates' seeds. (critique C22, Q9, rank 6)
16. **The change design on a region built without 1975 earnings.** A6 and its doubly robust version also run on the placebo region R_P, which exists and was built without 1975 earnings. (rejected) A change design that skips 1975: the critique names its own timing problem with 1974 earnings, and a third change design adds forking paths. (critique C23, rank 6)
17. **Arm A5 without the switch.** The report gives A5 under both outcome models, with no switch rule. It adds one check: a version of the two-part model whose retransformation allows unequal log-scale variance. The check answers whether the retransformation explains the −\$1,488 (*estimate*). (critique C27, Q8, rank 15)
18. **Continuous resampling weights.** All arms and the placebo are rerun with a fractional-random-weight bootstrap: each man keeps a strictly positive random weight inside his group. The report gives the failed-replicate counts and the intervals beside the frozen ones. The PSID-1 placebo gets an interval from this scheme. It is an *exploratory* reading, and the withheld verdict stays withheld. (critique C37, C38, Q13, rank 9)
19. **Sharp bounds.** The sensitivity interval is recomputed with the sharp bounds of Dorn and Guo at the same grid of Λ, and Λ*, Λ_b and the bound of requirement 8 are reported under both. (critique C30, Q18, rank 11)
20. **Block calibration of Λ.** The single calibration ratio is joined by a leave-one-block-out version: the odds model is refitted with each covariate block left out, and the spread of the odds ratio between the two fits is reported for each block. Λ* is read against these spreads. (critique C31, Q19, rank 11)

### A second region and the sample-definition checks

21. **A region on the offset-corrected odds scale.** A second region is built for CPS-SSA-1 and for PSID-1 from the same membership model, posterior rule and seeds. The cut is on the membership odds after the sample-size offset is removed, so one cut value means the same density ratio in both samples. The frozen cut means a density ratio of 323 for CPS-SSA-1 and 22.4 for PSID-1 (*closed form*). The region goes in new files, and the frozen region files are not read for writing. Arms A2 and A6, the benchmark, the placebo and the readings above are run on it. (chosen, Lowell 2026-12-07) One transferable cut on the odds scale. (rejected) A variance-minimizing cut or an effective-sample-size floor: each adds a second tuning choice. The cut value is a design decision: Claude proposes candidates from covariate-only quantities, Lowell picks one, and the pick is logged before any outcome is loaded on the new region. (critique C21, C42, rank 10)
22. **A 2×2 sample decomposition.** The frozen pipeline runs on the Dehejia–Wahba subsample without the 1974-earnings terms. With the two runs on record, this gives three cells: subsample with the terms, subsample without them, full sample without them. The first contrast isolates the covariate and the second isolates the sample. (critique C45, rank 13)
23. **The early-assignment subsample.** The same pipeline runs on the men assigned early enough to have 1974 earnings measured before assignment. (open — resolved by verification, not argument) Whether the raw files identify these men is a fact about the files. If they do not, the requirement is dropped and the report says so. (critique C45, rank 13)

### Simulation

24. **Run the whole pipeline inside the simulation.** The simulation is extended so that each replication trims, computes the resampling intervals and applies the verdict rules. It adds a scenario with overlap as poor as the real samples, measured by the Kish effective sample size. It reports: (critique C44, C36, C28, C13, C43, Q12, Q17, rank 4)
    - the rate of each verdict label by scenario, at δ and at the three readings of requirement 6;
    - coverage of the percentile interval, a studentized interval and a bias-corrected interval, with enough replications to tell 95% from 92%;
    - coverage of the sensitivity interval under stratified resampling at low overlap (open — resolved by verification, not argument): no published proof covers this case;
    - coverage for the retained-region effect across a small grid of the posterior share q.

    The seven frozen scenarios and their results are not rerun or edited. The report says what this simulation cannot do: it shows how each arm and rule behave under chosen processes, and it cannot show that an arm is right on the real data. (critique C33)

### Wording corrections

25. **Corrections in the report and the description.** Each sentence below is corrected where it stands, in `reports/nsw/REPORT.md` and in `specs/completed/nsw-benchmark-methodology.md`.
    - Arm A3 is called an exponential tilt or generalized raking, and the reduced basis is named wherever a squared term was dropped. (critique C8)
    - Chance imbalance adds no bias over the lottery. Given the realized assignment it is a fixed offset that can be estimated, and the claim depends on the outcome-observation rule being the same in both arms. (critique C10, C14; methodology assumption 4)
    - Arm A4's bias is a product of the two model errors when both models are wrong. Its sampling error is first order. (critique C11)
    - The pattern of A2 and A6 is "consistent with" the stated direction of bias, not "the pattern expected". (critique C20)
    - The record supports "agreement on the Dehejia–Wahba subsample is fragile". It does not support "the change design is more reliable". (critique C45)
    - "Validated before use" is narrowed to "each arm behaved as derived under seven chosen processes". (critique C33)
    - The CPS-SSA-1 agreement carries Imbens and Xu's warning that this sample is an outlier in how well it recovers the benchmark. (critique C2)

### Future runs

26. **Numeric predictions for a future run.** `specs/deferred_items.md` gains one item: on any future run with unopened outcomes, the analyst states 50% and 90% intervals for the bias and the effect before unblinding, and they are scored with the interval score. Nothing of this kind is written for the present data. (critique C41, Q1, rank 14 — accepted for future runs only)

## Verification

- `reports/nsw/DEVIATIONS.md` has one row for each analysis of requirements 6 to 24 that loads outcomes, dated before the matching line in `ACCESS_LOG.md`.
- `git diff nsw-design-freeze-v1 -- reports/nsw/DESIGN_FREEZE.md reports/nsw/DESIGN_MEMO.md` is empty, and the digests of the existing region files are unchanged.
- Every number added to the report carries *exploratory* and names its region.
- The readings of requirements 5 to 11 reproduce from the stored replicates with no new model fit, and a test checks each rule on hand-made intervals: one inside the margin, one that excludes zero, one that does both, one that does neither.
- At Λ = 1 the sharp bounds equal the frozen bounds, and at each larger Λ the sharp interval lies inside the frozen one.
- The fractional-random-weight intervals on CPS-SSA-1, where no replicate failed, agree with the frozen intervals within Monte Carlo error.
- The doubly robust A6 equals the frozen A6 when the outcome-change regression is set to zero.
- The pseudo-treated bias, the frozen bias and the imbalance gap satisfy their identity to rounding.
- **Discharges the (open) of requirement 23:** a written check of the raw files' columns and documentation states whether early assignees can be identified. The check prints no outcome.
- **Discharges the (open) of requirement 24:** the simulation table reports coverage of the sensitivity interval under stratified resampling at low overlap, with its Monte Carlo standard error.
- `specs/nsw-refrences.md` lists each newly cited work, and none of them still carries *confirm*.
- `uv run pytest`, `uv run ruff format --check .` and `uv run ruff check .` pass.

## Out of scope

- A version 2 design or a second freeze. A freeze cannot be blind on these data (Lowell 2026-12-07).
- Any change to a frozen value, label, seed or region file, and any edit to the predictions or the blinded statement. The critique's remark that the placebo should have moved the blinded statement is not acted on (critique Q16 — rejected as an ask).
- Making A4 the primary arm. The primary arm was frozen before outcomes (critique C25, Q6 — rejected).
- Dropping the omitted-variable-bias analysis. It is reported and approved (critique C32 — rejected).
- Simulation designs fitted with generative models. The cost is high, and the critique concedes that they do not remove the limit named in requirement 24 (critique C34 — rejected).
- The region redrawn inside each replicate. It needs a membership-model fit for each replicate (critique C43, Q5, rank 12 — set aside, Lowell 2026-12-07). The simulation's grid over q covers the related question.
- Effect comparisons by subgroup. The critique names them and gives no method (critique C4, Q23 — rejected, a matter for brainstorming).
- Flexible cross-fitted nuisance models. The critique judges that they would not change what the comparison shows (critique Q7).

## Rollout note

The (open) item of requirement 23 is a quick check and comes first, because it decides whether that requirement exists. The second readings (requirements 5 to 12) need no new fit and change how every later number is read, so they come before the new estimates. The second region (requirement 21) waits on Lowell's choice of the cut value. The simulation (requirement 24) is the largest piece and does not depend on the others, apart from the three readings of requirement 6. Every stage is post-G5: log first, label *exploratory*, and get Lowell's sign-off before the next stage.
