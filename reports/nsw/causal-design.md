# NSW benchmark: causal design review

Written 2026-12-05 with the `recommend-causal-design` procedure, as a review of `specs/nsw-benchmark-spec.md` (version 1). The spec stays the source of truth. This memo records the identification argument and seeds the G1 diagram and threat table. Where an item is already decided, the memo cites the spec section instead of restating it. **No data were inspected**: the blinding rules forbid profiling before G0's loader exists (spec §6.4).

## 1. Decision and requested estimands

**Decision.** Keep the spec's design: selection on observables with weighting, on a BART-trimmed region R, scored against the randomized benchmark. Add three nodes to the diagram and two rows to the threat table (§3). One open choice: whether to add a difference-in-differences design as a second identification strategy (§5).

**Requested causal question.** Does assignment to NSW (a supported-work job offer, 1976–77) change 1978 earnings, in 1982 dollars, for the Dehejia–Wahba NSW men in R? And can comparison men from national surveys stand in for the NSW controls? The decision it informs: whether a non-experimental evaluation of a job-training program can be trusted, and how far.

The project has three estimands. Each has its own status.

| Estimand | Definition | Status | Reason |
|---|---|---|---|
| τ_R, by the experiment | E[Y(1) − Y(0) \| S = 1, X ∈ R], the effect of assignment | **Plausibly identified** | A is randomized within S = 1. Gates: balance under DW's sample rule (audit Q4) and attrition by arm (audit Q5). |
| E[Y(0) \| S = 1, X ∈ R], from comparison men | The NSW men's untreated mean, reconstructed from CPS-SSA-1 or PSID-1 | **Conditional** | Needs exchangeability across S given X, which cannot be tested. The pre-program covariates are measured on different clocks (audit Q2). The comparison samples are selected on variables that may track Y(0) (§3). |
| b, the bias | Limit of the non-experimental estimator minus τ_R | **Identified by design** | With the experimental controls, b is the experimental control mean minus the estimated control mean, and treated outcomes cancel (D3). This holds even when the second row fails. That is the project's strongest claim. |

**Supported alternative estimand.** None is needed. Trimming changes the population to R, and R is used for every contrast (spec §6.3). The placebo uses its own region R_P.

**Recommendation-changing conditions.**
- *Audit Q2 finds RE75 partly after assignment.* RE75 leaves the basis, and the placebo moves to RE74 (spec §6.4 checkpoint). If RE74 is also affected, there is no earnings-history placebo.
- *Audit Q4 finds the arms imbalanced beyond chance.* The DW subsample is then doubtful as an experiment. τ_R becomes conditional, and the benchmark needs regression adjustment, with the doubt stated.
- *BART trimming leaves almost no CPS men near the NSW men.* Support fails structurally. Report non-identification on that sample, not a forced estimate.

## 2. Design and data inventory

| Fact | Status | Evidence | Implication |
|---|---|---|---|
| A randomized within NSW sample, by lottery among eligible applicants | Known | LaLonde (1986); DW (1999) | The experimental contrast identifies τ for NSW men |
| Intervention is the offer (assignment), not receipt | Known | Spec §6.1 | τ_R is an ITT effect. Receipt is not targeted |
| DW subsample: men with non-zero "1974" earnings kept only if randomized January–April 1976 | Assumed (*confirm*) | Calonico and Smith (2015), summarizing Smith and Todd (2005) | The selection uses only pre-assignment facts, so randomization survives within the subsample. Check by audit Q4 |
| NSW pre-program earnings measured relative to assignment month; RE74 = months 13–24 before | Assumed (*confirm*) | Same source | The covariates mean different things in the NSW and survey samples (consistency of measurement) |
| RE75 alignment with assignment | Unknown | Not established | Audit Q2 decides the basis and the placebo |
| CPS-SSA-1: March 1976 CPS, in the labor force, individual income < $20,000, household income < $30,000, men under 55; earnings from Social Security records with a ceiling | Known | LaLonde (1986), fact-checked 2026-12-05 | The comparison sample is selected on labor-force status measured around NSW entry (§3) |
| PSID-1: male household heads, in the panel 1975–78, under 55, not retired in 1975 | Known | LaLonde (1986) | Panel continuity to 1978 is a selection on a post-1976 fact |
| NSW 1978 earnings from interviews; men without complete earnings excluded | Known | LaLonde (1986) note 10 | Outcome observation can differ by arm (audit Q5) |
| Site, target group, assignment month | Unknown (not in files) | Data pages | Cannot be adjusted for. Enters the sensitivity analysis |
| Interference | Assumed negligible | Ten sites against national samples | Displacement in local labor markets would bias τ_R itself, not only b. Note it |
| Counts | Known | Spec §6.2 | 185 / 260 / 15,992 / 2,490 |

Data access: Dehejia's data pages, raw files under `data/raw/nsw/` with digests (spec §6.2). Keys: none. Rows are men, with no identifiers. Field roles: S (file of origin), A (column 1), X (columns 2–9), Y (column 10, withheld until G3).

## 3. Causal structure and adjustment

```mermaid
flowchart LR
  U["U: unmeasured eligibility traits\n(target group, motivation, health)"]
  L["L: local labor market"]
  D["D: demographics (baseline)"]
  H["H: earnings history\n(true pre-program earnings)"]
  Hm["H*: measured RE74, RE75\n(clock depends on source)"]
  S["S: in NSW sample"]
  C["C: in comparison sample\n(CPS LF status Mar 1976, income caps;\nPSID panel continuity)"]
  K["K: DW subsample rule\n(assignment month × RE74 = 0)"]
  A["A: assigned to NSW"]
  Y0["Y: true 1978 earnings"]
  Ym["Y*: measured 1978 earnings\n(source, SS ceiling)"]
  O["O: 1978 earnings observed"]
  D --> S; H --> S; U --> S; L --> S
  D --> Y0; H --> Y0; U --> Y0; L --> Y0
  U --> H; L --> H; D --> H
  H --> Hm; S --> Hm
  D --> C; H --> C; U -.-> C; L -.-> C
  S --> K; H --> K
  S --> A; A --> Y0
  Y0 --> Ym; S --> Ym
  A -.-> O; Y0 -.-> O
```

Solid edges are claimed; dashed edges are disputed or unknown. Time runs left to right: D and H before 1976, S and C at application or survey, A at assignment (1976–77), Y in 1978.

**Target pathway.** A → Y within S = 1. The observational contrast replaces the A = 0 arm with C-selected men from S = 0.

**Adjustment set for the observational contrast.** D and H\* (the spec's basis, §7.2). D and H block S ← D → Y and S ← H → Y. They do **not** block S ← U → Y or S ← L → Y. Whether conditioning on H also absorbs most of U's path, because U → H, is the substantive bet the benchmark tests.

**Problems the graph shows.**
- **Measurement (H\*).** S → H\* means the measured covariate depends on the source as well as on true earnings. Matching on H\* does not match on H. This breaks D1's first assumption unless the two clocks happen to coincide. Spec D1 already asks this question.
- **Comparison-sample selection (C).** CPS-SSA-1 keeps men in the labor force in March 1976 with capped incomes. If labor-force status in 1976 depends on U or L, and those drive Y, then conditioning on C changes the comparison men's Y(0) given X. This is the analogue of conditioning on a collider for the comparison sample. **Add to the threat table.**
- **Outcome observation (O).** NSW men without complete 1978 earnings were excluded. If O depends on A and Y, the benchmark itself is biased, and b is measured against the wrong value. Spec audit Q5 covers the question. **Add the node to the G1 diagram.**
- **DW's rule (K).** K depends on pre-assignment facts only, so it does not break randomization. It does make the DW population a selected one. τ_R is the effect for this population, not for all NSW men.

**Mediators and post-treatment variables.** None in the basis. RE75 would become one if audit Q2 finds post-assignment months (spec §6.4 checkpoint).

**Restriction the graph does not encode.** Positivity on R: every NSW man in R must have comparison men with similar X. BART trimming (spec §7.2) enforces it, and the calibration diagnostic checks it.

## 4. Identification assumptions and evidence

| Assumption | Why needed | Supporting evidence | Planned challenge | Untestable remainder |
|---|---|---|---|---|
| Consistency: one version of "NSW offer" and of "no offer" | Defines Y(1), Y(0) | Single program, defined protocol | None for the offer. "No offer" differs by sample: controls were turned away, while comparison men never applied (threat table) | What comparison men received instead |
| Randomization within S = 1, preserved by DW's rule | τ_R by the experiment | Lottery design | Audit Q4 permutation test of joint balance | Balance on unmeasured traits |
| Exchangeability across S given X | Observational control mean | None directly. This is what the benchmark tests | Placebo (spec §8.3 step 2), MSM sensitivity (§9), benchmark gap b | All of it. A passed placebo does not establish it (D6) |
| Measurement comparability of H\* and Y\* across sources | D1's equality needs the same variable on both sides | Partial: 1982 dollars throughout | Audit Q2 and Q3, SS ceiling check | Interview against administrative error structures |
| Positivity on R | Weighting and standardization | BART posterior overlap rule | Calibration, effective sample size, largest weight share | Chance against structural gaps near the boundary of R |
| No interference | Unit-level potential outcomes | Small sites, national comparison | None | Local displacement |
| Outcome observation ignorable by arm | Benchmark validity | Unknown | Audit Q5 | Attrition mechanism |

Identification and precision are separate. The experimental standard error is above $600 (DW 1999), so b may be identified and still imprecise. "Inconclusive at this sample size" is a correct verdict (spec §8.2).

## 5. Candidate comparison and primary choice

| Candidate | Identified estimand | Match to target | Critical assumptions | Required data | Main threat | Feasibility / failure action |
|---|---|---|---|---|---|---|
| **1. Selection on observables, weighting on R (primary, in spec)** | ATT on R, and b | Exact | Exchangeability across S given D, H\*; positivity on R | Files as listed | U and L; clock mismatch in H\* | Feasible. If support fails, report non-identification on that sample |
| **2. Conditional difference-in-differences on R (not in spec)** | ATT on R, under a different assumption | Exact | Conditional parallel trends: E[ΔY(0) \| X, S = 1] = E[ΔY(0) \| X, S = 0], with ΔY = RE78 − RE75 and X excluding RE75 | Same files | NSW screened on recent unemployment. A transitory dip in RE75 would then recover in 1978 without the program, which biases DiD **upward**. The RE75 clock mismatch hits DiD harder than levels | Cheap: A2's weights applied to ΔY, same R, same bootstrap. Audit Q2 can kill it |
| **3. Sensitivity bounds (in spec)** | Bounds on the ATT over Λ | Partial (an interval) | Marginal sensitivity model | Same | Bounds are conservative | Already planned (spec §9) |

**Primary.** Candidate 1. It answers the question as posed, and the spec is built around it.

**Weakest assumption.** Exchangeability across S given X, with U as the leading threat.

**Why candidate 2 matters.** The spec warns that agreement among arms A0–A5 is not evidence, because they share one assumption. Candidate 2 is the only option here with a **different** identifying assumption. It removes time-invariant differences between the samples: level differences in how earnings are measured, and stable local-market gaps. It is vulnerable to the dip. If both designs agree with the benchmark, that is stronger than agreement among weighting arms. If they disagree in the predicted directions (levels biased down, DiD biased up), that is informative too. Smith and Todd (2005) report that difference-in-differences matching performs best on these data (abstract, verified 2026-12-05).

**Cost.** A few hours, which is real against the deadline. It adds a second verdict, so the spec's rule of one verdict for the primary arm would need a second line.

**Fallback.** If audit Q4 undermines the experiment, the benchmark itself becomes conditional. Report b against the regression-adjusted benchmark, with that doubt stated.

## 6. Diagnostic, falsification and sensitivity plan

All items are **planned**. None has been performed.

| Check | Data | Challenges | Limitation | If it fails |
|---|---|---|---|---|
| Permutation test of joint balance within the 445 (audit Q4) | X, A | Randomization under DW's rule | Observed X only | τ_R becomes conditional, and the benchmark is regression-adjusted |
| Attrition by arm (audit Q5) | LaLonde's text | Outcome observation | No microdata on dropouts | State a bound on its effect on the benchmark |
| BART overlap: calibration, posterior intervals, second-seed stability, logistic comparison | X, S | Positivity on R | Fit quality is not identification | Revise c and q before G3 and log it |
| Balance outside the basis | X | Functional form | Says nothing about U | Revise the basis before G3 |
| Placebo on RE75, region R_P | RE75 | Exchangeability, partly | Not blinded. Passes under some failures of D1 (D6) | Report it. Do not reopen the design |
| Clock check on H\* (audit Q2) | Documentation | Measurement comparability | Documentary only | Checkpoint rule in spec §6.4 |
| Sensitivity, Λ ∈ {1, 1.25, 1.5, 2, 3} | Weights, Y | Size of U needed to overturn the result | Conservative bounds | Report Λ\* and Λ_b |
| Benchmark gap b with its interval | Experimental controls | The whole observational assumption | One sample, one era | That is the result |
| (If candidate 2) DiD pre-trend: RE75 − RE74 as outcome | RE74, RE75 | Parallel trends, partly | One pre-period, and the dip | Report it with the dip prediction |

Passed diagnostics cannot establish exchangeability. Only the benchmark tests it, and only for this sample and era.

## 7. Implementation handoff

The spec carries the full handoff. This memo adds nothing to it unless Lowell accepts candidate 2.

- Estimands, population, R and R_P: spec §6.3, §7.2.
- Data and blinding: spec §6.2, §6.4, §8.3.
- Estimators A0–A5 and inference: spec §7.4.
- Simulation, verdicts, unblinding order: spec §8.
- Sensitivity: spec §9.
- **If candidate 2 is accepted:** an arm "A2-DiD", which applies A2's weights, fit on X without the RE75 terms, to ΔY = RE78 − RE75 on R. It needs a simulation scenario with a transitory dip, a pre-trend check on RE75 − RE74, its own b-hat with a verdict, and a prediction in the memo (expected: biased upward if the dip is real).
- Bayesian arm A5: NumPyro and JAX, per spec §7.4. The prior does not touch identification.

The handoff stays `writing-plans` against the spec. This memo seeds the G1 diagram and threat table, conditional on audit Q2.

## 8. Sources

Sources already verified in the spec (§12): LaLonde (1986); Dehejia and Wahba (1999, 2002); Smith and Todd (2005), abstract only; Calonico and Smith (2015), a secondary source; Imbens and Xu (2025); Zhao, Small and Bhattacharya (2019); Rosenbaum and Rubin (1983); Hill and Su (2013), cited from memory.

Added from this skill's verified list:
- Hernán, M. A., and Robins, J. M. (2020). *Causal Inference: What If*. https://miguelhernan.org/whatifbook. Consistency, exchangeability, positivity, selection.
- Perković, E., Textor, J., Kalisch, M., and Maathuis, M. H. (2018). Complete graphical characterization and construction of adjustment sets in Markov equivalence classes of ancestral graphs. *JMLR* 18. https://jmlr.org/papers/v18/16-319.html. Graphical adjustment criteria.

Not verified, so not cited as authority: the original "Ashenfelter dip" paper, and Heckman, Ichimura, Smith and Todd (1998) on DiD matching. Verify them before the report cites either.

## 9. Open questions and next action

| Question | Who can answer | Effect |
|---|---|---|
| Add candidate 2 (conditional DiD) as a second design with its own verdict? | **Decided: yes** (Lowell, 2026-12-05). Spec arm A6, scenario (g) | — |
| RE75's timing relative to assignment | Audit Q2 (G0) | May remove RE75 from the basis, change the placebo, and rule out candidate 2 |
| Balance within the DW subsample | Audit Q4 (G0) | May downgrade τ_R to conditional |
| Attrition by arm | Audit Q5 (G0) | May bias the benchmark |

**Next action.** Candidate 2 is accepted as spec arm A6. Approve the spec, and plan from it in a fresh `writing-plans` session.
