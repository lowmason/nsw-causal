> **Status: COMPLETE (2026-12-31)** — synthesized into `specs/completed/nsw-benchmark.md`, which
> plans 3 to 9 implemented. Do not synthesize it again, and do not
> implement fixes from it directly. It is kept unedited below this
> note as the record of the external review.

# NSW benchmark methodology — critique (first pass)

**Review status.** This is a first pass. No point has been pushed back on, adjudicated or rejected. Every numbered point carries the status line "Status: first pass — not pushed back on".

**Label convention.** Critique points are C1, C2, ... The description's components are always written as "component C*n* (role)"; its questions are Q1–Q23.

**Evidence convention.** In each point, "Source" is what the cited work establishes, "Inference" is what I derive for this design, and "Judgment" is my opinion. The reference list marks full text read (F) or abstract, excerpt or code read (A). Works I could not open are named as unverified leads, not cited as support.

## Summary

The results on record are weaker evidence than the verdicts suggest, for four reasons. First, the margin δ = $3,400 is wider than the CPS benchmark ($2,037) and 26 times the PSID benchmark ($128). An arm with a zero or wrong-signed effect can therefore "agree" (C17, C18); the full-sample A2 estimate of −$421 against a $1,004 benchmark did. Second, the placebo's 90% interval [−$2,166, −$687] lies wholly below zero. Under the equivalence framing (Hartman and Hidalgo 2018) that is a failed design check, not "inconclusive" (C19). It matches Imbens and Xu's finding that placebos on these data reject (C2).\[1\] Third, Λ_b has a published counterpart with sampling error (De Bartolomeis et al. 2024).\[1\] Under that bound both blinded samples give 1, so the trial cannot detect confounding at this sample size (C29). Fourth, the simulation cannot validate estimator choice on these covariates (Advani et al. 2019; C33), and its scoring rule was fixed after the results were seen (C35).\[2\] The sound parts are the exact cancellation, the shared replicates, the arm-blind region and the staged access (C5–C8). They make the design more auditable than most published reanalyses.

---

## Part 1 — Position relative to the state of the art

**C1. The design is a within-study comparison of the HIST/Smith–Todd type with a modern estimator stack. It duplicates the core of that literature rather than extending it.**
Source: Heckman, Ichimura, Smith and Todd (1998) estimate selection bias from experimental controls and a nonexperimental comparison group, "so that differences in measured outcomes between the two groups can be attributed solely to selection bias".\[3\] Smith and Todd (2005) estimate bias as the 1978-earnings difference between NSW controls and the CPS comparison group after matching.\[4\] Inference: b̂ = Ȳ_C − ν̂ is the same contrast; the designs differ in which covariate mix the adjustment targets (C9). Judgment: the novelty lies in protocol and inference, not in the estimand.
Status: first pass — not pushed back on

**C2. Imbens and Xu (2024/2025) is the closest recent reanalysis. Its main conclusions bear directly on how this design's verdicts should be read.**
Source: Imbens and Xu add the experimental controls to each comparison sample and estimate each unit's probability of being in the experimental data with generalized random forests. They trim at preset thresholds, then re-estimate propensity scores and 1:1 match.\[1\] Their tutorial code uses an upper cut of 0.9 for LDW-CPS1 and 0.8 for LDW-PSID1.\[5\] On trimmed LDW-CPS (164 treated) the estimates "center around the experimental benchmark of $1,911". On trimmed LDW-PSID the benchmark is $306 and the estimates are "all negative". The 1975-earnings placebo gives "large, negative estimates" that "remain statistically different from zero" after trimming. LDW-CPS "appears to be an outlier in its ability to recover experimental benchmarks", and agreement there "may have given researchers a false sense of confidence".\[1\] Inference: this is the "published analysis that used random-forest scores". Its thresholds and pooled-membership construction match this design; the BART posterior rule and the comparison-man cut do not. Judgment: this design reproduces Imbens and Xu's pattern (CPS agreement, placebo failure, fragile PSID). Its CPS agreement should carry the same warning.
Status: first pass — not pushed back on

**C3. Staged access, a blinded written statement, predictions scored before unblinding, and shared-replicate inference on b̂ are not standard in the NSW reanalyses I checked.**
Source: none of Imbens and Xu (2024), Smith and Todd (2005), Sant'Anna and Zhao (2020), Advani et al. (2019) or Masten et al. (2024) describes outcome-blind staging or a scored analyst statement. Judgment: this is ahead of practice. My search was not exhaustive, so "first" is not claimed.
Status: first pass — not pushed back on

**C4. Published work the design ignores, in order of relevance:**
- the Smith–Todd bias estimator with controls as pseudo-treated (C9);
- the correspondence test (Steiner and Wong 2018), which the verdict rule duplicates (C16);\[6\]
- doubly robust DiD, applied to these data by Sant'Anna and Zhao (2020) (C22);\[7\]
- DiD/lagged-outcome bracketing (Ding and Li 2019) (C26);\[8\]
- evidence that conditioning DiD on pre-period outcomes can add bias (Chabé-Ferret 2017) (C23);
- a trial-based lower bound on confounding strength (De Bartolomeis et al. 2024) (C29);\[1\]\[9\]
- sharp sensitivity bounds (Dorn and Guo 2023) (C30);\[10\]
- covariate-calibrated sensitivity analysis on NSW data (Masten et al. 2024) (C31);\[1\]
- empirical-Monte-Carlo evidence on these data (Advani et al. 2019) (C33);\[2\]
- generative simulation designs (Athey et al. 2024) (C34);\[11\]
- design-based uncertainty (Abadie et al. 2020) (C14);
- CATT comparisons, a core lesson in Imbens and Xu.\[1\]
Status: first pass — not pushed back on

---

## Part 2 — What is wrong, stale or unsupported

### 2a. Checks of the description's own claims that pass, and sound choices

**C5. The odds-weighting identification formula for ν_R is correct. So is the claim that only the Y(0) half of exchangeability and one side of positivity are needed.**
Inference (derivation): with π(x) = P(A=1 | X=x) in pooled T ∪ K and o = π/(1−π), Bayes gives o(x) ∝ f_T(x)/f_K(x). So E[o(X)Y | S=0, R]/E[o(X) | S=0, R] = E{μ_0(X) | A=1, R}; the sampling-ratio constant cancels. Randomization within S=1 gives E[Y(0) | X, S=1, A=1] = E[Y(0) | X, S=1]. Only Y(0) appears, and only f_K > 0 where f_T > 0 is needed. Two qualifications: consistency needs comparison men's recorded Y to be Y(0) on the same measurement scale (cross-component assumption 1), and R is fitted (assumption 3).
Status: first pass — not pushed back on

**C6. The exact cancellation b̂ = Ȳ_C − ν̂ is algebraically correct. Treated outcomes cancel; treated covariates do not, because ν̂ targets T's covariate mix.**
Inference: (Ȳ_T − ν̂) − (Ȳ_T − Ȳ_C) = Ȳ_C − ν̂ exactly. The consequences for chance imbalance are in C9–C10.
Status: first pass — not pushed back on

**C7. The claims about arm A1's weights are correct: they sum to one, balance φ exactly, can be negative, and equal chi-square (GREG) calibration weights.**
Inference (derivation): Σ_j w_j = φ̄_Tᵀ(MᵀM)⁻¹Mᵀ1 = φ̄_Tᵀe_1 = 1, because φ has an intercept, and Σ_j w_jφ_jᵀ = φ̄_Tᵀ. Chi-square calibration from d_j = 1/|K| gives w_j = d_j(1 + φ_jᵀλ) with λ = |K|(MᵀM)⁻¹(φ̄_T − φ̄_K). This reduces to φ_jᵀ(MᵀM)⁻¹φ̄_T because φ_jᵀ(MᵀM)⁻¹φ̄_K = 1/|K|. The identity needs the intercept and uniform initial weights. I did not open Deville and Särndal (1992); the algebra stands alone.
Status: first pass — not pushed back on

**C8. Arm A3 is correctly an exponential tilt (entropy balancing), and its "one of two models" robustness is supported. "Raking" is loose, and the robustness claim lapses for any dropped squared term.**
Source: Imbens and Xu, citing Zhao and Percival (2017), describe entropy balancing as IPW with a logistic link and linear log-odds (secondary; Zhao and Percival not opened).\[1\] Inference: KL minimization under Σ w_jφ_j = φ̄_T gives w ∝ exp(λᵀφ). Classical raking calibrates categorical margins; with continuous moments this is generalized raking. When a squared term is dropped, balance and robustness hold only for the reduced basis, and the report should name it.
Status: first pass — not pushed back on

**C9. Angle (a) is confirmed. Heckman et al. (1998) and Smith and Todd (2005) estimate bias with controls as pseudo-treated, targeting the controls' covariates; this design targets the treated men's. Under chance imbalance the Smith–Todd version is cleaner; this design's version is what τ̂^(a) − τ̂^exp means.**
Source: as in C1. Inference: let ν̂_C be the comparison mean reweighted to C's covariates. Ȳ_C − ν̂_C has no T–C imbalance term, does not use T, and needs no cancellation. This design's b̂ = (Ȳ_C − ν̂_C) + (ν̂_C − ν̂_T); the second term is driven by the realized T–C covariate gap (permutation p = 0.033, no-degree). Imbens and Xu's Table 1 shows dropout shares of 0.71 (treated) and 0.83 (controls).\[1\] Judgment: report both. Their gap is a direct imbalance diagnostic.
Status: first pass — not pushed back on

**C10. "Chance covariate imbalance ... adds variance to b̂ but no bias over the lottery" (component C5, limitation 2) is true unconditionally, incomplete conditionally, and dependent on cross-component assumption 4.**
Inference: over assignments E[ν̂_C − ν̂_T] = 0. Given the realized assignment, C9's imbalance term is a fixed, estimable offset; the adjusted-versus-unadjusted gap ($46 against $802) suggests it is small here. If the outcome-observation rule differed by arm, the imbalance is systematic and the claim fails.
Status: first pass — not pushed back on

**C11. Arm A4's "error is a product of the outcome-model error and the odds-model error" is imprecise: the asymptotic bias is a product; the sampling error is first order.**
Inference: A4 is normalized AIPW for the ATT. It is consistent if either model is right; if both are wrong its limit bias is a product of errors, while estimation error stays O(n^{-1/2}). Augmenting with A3's weights would reproduce A3 exactly, since A3 balances φ and A1's residuals are linear in φ. That explains why A4 (−$372) sits beside A3 (−$383).
Status: first pass — not pushed back on

**C12. The marginal-sensitivity-model mapping to the ATT is correct as described: h = f_1/f_0, the threshold solution, the interval from the 2.5% quantile of lower bounds to the 97.5% quantile of upper bounds, nesting in Λ, non-sharpness, and the dropped constraint E_0[h | X] = 1.**
Source: Zhao, Small and Bhattacharya (2019) define the model by the odds ratio of e(x,y) to e(x). Their Section 6.1 treats the ATT's Y(0) mean as a non-respondent mean, and Proposition 4.5 gives a threshold optimum (Λ above, Λ⁻¹ below). Eq. (4.10) defines L = Q_{α/2}(inf) and U = Q_{1−α/2}(sup). Appendix B gives P(Y | A=0, X) = OR·P(Y | A=1, X), so h is a density ratio. Definition 7.2 is the integrate-to-one compatibility constraint, and Remark 4.2 says the parametric version absorbs logistic misspecification.\[1\] Dorn and Guo (2023) show that the ZSB interval contains the sharp interval.\[12\] Inference: nesting follows because each replicate's bounds are monotone in Λ. Being an odds ratio, Λ is invariant to the choice-based sampling constant, so it transfers across CPS and PSID where e does not (C21).
Status: first pass — not pushed back on

**C13. Stratified resampling does not obviously break the ZSB coverage argument. The larger threat is overlap: ZSB's own simulation under-covers when selection probabilities approach 0 or 1.**
Source: ZSB prove percentile-bootstrap validity under i.i.d. sampling with a logistic model (Theorem 4.2). Their Table 1 shows non-coverage of 13.5%–33.7% against a nominal 10% when β_A = 1.5 at n = 200.\[1\] Inference: fixed-size within-group resampling mimics the choice-based design, and normalization removes the intercept shift. I see no reason the Z-estimator argument fails, but it is unproven. A Kish effective sample size of 156 of 3,979 is the regime where ZSB under-covers, so CI_Λ, and hence Λ*, may be anti-conservative.
Status: first pass — not pushed back on

**C14. On angle (j): a design-based reading changes mainly the interpretation of b̂'s interval, not its width.**
Source: Abadie, Athey, Imbens and Wooldridge (2020) separate sampling-based from design-based uncertainty and derive standard errors for each.\[13\] Inference: for τ̂^exp, independent resampling of T and C reproduces s_T²/n_T + s_C²/n_C, the Neyman-type variance. A design-based view of b̂ conditions on the realized covariates, turning C9's imbalance term into a conditional bias. The comparison sample has no assignment design, so its part stays sampling-based. Judgment: keep the sampling-based interval and state the conditional caveat.
Status: first pass — not pushed back on

**C15. "Two one-sided tests at 5%" as "90% interval inside ±δ" is the standard equivalence duality. It is approximate here because the interval is a bootstrap percentile interval.**
Source: Hartman and Hidalgo (2018) use the 90% interval form for placebo equivalence tests (their SI-5).\[14\] Inference: the duality is exact for a pivotal normal statistic, so percentile-interval coverage error (C13, C36) passes into the test's size.
Status: first pass — not pushed back on

**C16. On angle (f): the verdict rule duplicates the published correspondence test for within-study comparisons.**
Source: Steiner and Wong (2018) combine difference and equivalence tests into a "correspondence test" with four outcomes: equivalence, difference, trivial difference and indeterminacy.\[6\] Applications set the tolerance in effect-size units, e.g. 0.10 SD; their working paper discusses 0.3 and 0.5 SD.\[15\]\[16\] RCT-DUPLICATE (Wang et al. 2023) pre-specifies significance agreement, estimate agreement (database estimate inside the trial's 95% interval) and standardized-difference agreement (|z| < 1.96).\[17\]\[18\] Inference: "agrees within δ", "inconsistent", "inconsistent and agrees" and "inconclusive" are exactly Steiner and Wong's four outcomes. Cite that framework and use its vocabulary.
Status: first pass — not pushed back on

### 2b. Errors

**C17. δ = $3,400 lets an arm with a zero or wrong-signed effect estimate "agree", so the verdict cannot answer its question (component C7, verdict rules).**
Inference from the record: δ is 1.7 times the CPS benchmark, 26 times the PSID benchmark and 3.4 times the full-sample benchmark. On the full sample, A2's −$421 has the opposite sign to the $1,004 benchmark, yet the verdict reads "inconsistent, and agrees within δ". An arm reporting zero on R (b = −$2,037) would "agree" whenever its 90% interval stayed within ±$3,400, which is plausible at b̂'s spread of about ±$1,150. Judgment: limitation 1 understates this; it is a design error, not a matter of reading. Tie δ to the decision, e.g. the largest |b| that preserves the sign and the cost-benefit conclusion, or a pre-fixed fraction of the benchmark.
Status: first pass — not pushed back on

**C18. The quoted cost is right, but δ uses a cost that counts subsidized wages as a cost. LaLonde's net-of-transfer figure would halve δ again.**
Source: LaLonde (1986): the program cost "$9,100 per AFDC participant and approximately $6,800 for the other target groups' trainees", in 1982 dollars. With wages and fringe benefits "viewed as a transfer", the costs are "$3,100 for the AFDC trainees and $2,700 for the other trainees".\[19\] Masten, Poirier and Zhang (2024) use $7,865–$8,850.\[1\] Inference: the $6,800 figure and its 1982 dollar year pass the check. Half the social cost gives δ = $1,350. The CPS A2 verdict survives (90% interval about ±$1,000 around −$112); the PSID verdict does not. Judgment: the unjustified choice of cost concept decides the PSID verdict.
Status: first pass — not pushed back on

**C19. "Inconclusive" for a placebo interval of [−$2,166, −$687] is a mislabel. Under the equivalence logic the design adopts, an interval that excludes zero and fails equivalence is a failed check.**
Source: Hartman and Hidalgo (2018) argue that placebo tests should take equivalence as the alternative, so the design is supported only if equivalence is shown.\[14\]\[20\] Steiner and Wong label such an interval a "difference".\[6\] Imbens and Xu report the same direction of failure.\[1\] Inference: component C7's placebo table lacks a difference branch, so its labels contradict the outcome rule's logic. Limitation 2 concedes the hidden signal, not the wrong label. The withheld PSID placebo ([−$3,918, −$1,585]) lies wholly beyond −δ_P (C38).
Status: first pass — not pushed back on

**C20. Component C4's (change design) direction-of-bias reasoning is right for a pure dip. It is incomplete for the observed pattern: stable disadvantage alone predicts a negative levels bias and about zero DiD bias, not a positive one.**
Inference: under a pure dip, DiD credits the recovery to the program (up), and levels adjustment matches treated men to comparison men whose low E_75 is more permanent (up), so both rulings hold. Under stable unmeasured disadvantage, levels adjustment leaves U imbalanced (down) and DiD removes it (about zero). The observed A2 −$112 and A6 +$193 therefore need stable disadvantage plus an upward force on A6: a dip, the subsample rule (already signed upward for A6), or a measurement level gap. Source: Chabé-Ferret (2015) finds that matching on pre-period outcomes "generally provides a lower bound on the true treatment effect".\[21\] Judgment: both intervals contain zero widely, so say "consistent with", not "the pattern expected".
Status: first pass — not pushed back on

### 2c. Stale choices

**C21. A fixed threshold on pooled membership probability is incoherent across comparison samples of different sizes (angle b). The odds or density-ratio scale is coherent, and each alternative can be arm-blind.**
Inference (derivation): e/(1−e) = (n_1/n_0)·f_1/f_0 with n_1 = 445, so a cut at e = c is a cut at f_1/f_0 = (n_0/n_1)·c/(1−c). That is 323 for CPS (35.9 × 9) and 22.4 for PSID (5.6 × 4): the CPS rule tolerates a density ratio about 14 times larger. Source: the thresholds come from Imbens and Xu (C2), who present Crump et al.'s [0.1, 0.9] as an ATE-variance rule of thumb (secondary).\[22\]\[23\] Arm-blind, outcome-free alternatives using all 445 NSW men: (i) cut the log-odds after removing the log(n_1/n_0) offset; (ii) choose the cut minimizing the asymptotic variance of the odds-weighted ATT from membership odds; (iii) choose the largest region whose Kish ESS meets a pre-stated floor. A Hill–Su posterior-uncertainty rule needs outcomes, so before the freeze it could use only E_75 as a proxy (Hill and Su 2013 not opened).
Status: first pass — not pushed back on

**C22. Arm A6 is a first-generation conditional DiD (odds weighting only). Doubly robust DiD is now standard and has been applied to these samples.**
Source: Sant'Anna and Zhao (2020) propose locally efficient doubly robust DiD for the ATT under conditional parallel trends. They apply it to the LaLonde, DW and early-RA samples with CPS comparisons and report evaluation bias.\[7\] Inference: A6 needs the logistic odds on φ_D to be right. An added outcome-change regression gives the change design the robustness A4 gives the levels design, at little cost.
Status: first pass — not pushed back on

**C23. Conditioning the change design on E_74 (through φ_D) and on E_75 (through the region) is the combination the recent literature warns against (angle c).**
Source: Chabé-Ferret (2017): the argument that DiD and conditioning on pre-treatment outcomes "combine their strengths ... is incorrect"; conditioning "might increase the bias of DID"; DiD-versus-RCT re-examinations agree. He recommends "DID conditioning on covariates that are fixed over time".\[24\] Inference: if parallel trends hold without outcome conditioning, weighting on E_74 induces regression to the mean in ΔY. Building R with E_75 selects treated men on the differenced quantity, and limitation 3 concedes this without signing it. An arm-blind fix is to run A6 on R_P, which already exists. A change design skipping the dip year (Y_78 − E_74) is another option, subject to E_74's months-13–24 timing for NSW men.
Status: first pass — not pushed back on

**C24. Pre-trend evidence is used only informally. The PSID pre-trend [−$3,228, −$819] excludes zero, yet A6 "agrees" on PSID.**
Inference from the record: a pre-trend of −$2,008 is a large dip signal predicting upward A6 bias. A6's PSID b̂ is +$266 with a ±$2,000 interval, so the agreement verdict is uninformative and the pre-trend argues against the assumption on that sample. Judgment: with one pre-period on a different region, formal parallel-trends sensitivity analysis is only heuristic. The pre-trend should at least gate A6's verdict.
Status: first pass — not pushed back on

### 2d. Unsupported claims or choices

**C25. A2 (maximum-likelihood odds weighting) is defensible as the sensitivity anchor. The literature does not support it as the best point estimator at an effective sample size of 156.**
Source: Imbens and Xu: "neither outcome modeling nor matching or weighting methods on their own are currently most favored".\[1\] Ma and Wang (2020) show non-Gaussian IPW limits under limited overlap.\[25\]\[26\] Inference: ZSB extend their framework to stabilized AIPW (Section 6.2), so A4 could be primary with the same sensitivity analysis.\[1\] Judgment: making A4 primary loses nothing.
Status: first pass — not pushed back on

**C26. Side-by-side reading ignores a formal result: under stated conditions, DiD and lagged-outcome adjustment bracket the truth (angle c; Q10).**
Source: Ding and Li (2019) show nonparametrically that "if ignorability is correct, then mistakenly assuming parallel trends will overestimate the effect; in contrast, if the parallel trends assumption is correct, then mistakenly assuming ignorability will underestimate the effect", with an IPW extension.\[8\] Inference from the record:
- CPS: the benchmark ($2,037) lies between A2 ($1,925) and A6 ($2,230).
- PSID: it lies between A2 (−$848) and A6 ($394).
- Full sample: both lie below it (A2 −$421, A6 $566), so the bracket fails, consistent with neither assumption holding.
Judgment: conditions differ here (A2 also conditions on E_74), so this is suggestive, not a theorem application, and the intervals overlap widely.
Status: first pass — not pushed back on

**C27. A5's b̂ = −$1,488 is plausibly a retransformation artifact of the two-part log-normal model. The design gives no basis for reading it as evidence about identification (angle e).**
Inference (derivation): under a log-normal positive part, E[Y | X] = P(Y>0 | X)·exp(xᵀβ + σ²/2), and only with homoskedastic log errors. A σ estimated mostly from high-earning comparison men, applied to low-earning treated covariates, can overstate ν̂ and push b̂ negative. So can delta-method prior centers. The outcome-dependent switch and the fixed Ȳ_C compound this. Duan (1983) and Manning and Mullahy (2001) are leads I did not open. Judgment: check whether a heteroskedastic smearing version moves ν̂ by about $1,500.
Status: first pass — not pushed back on

**C28. On angle (d): an influence-function variance treating the odds model as known is not guaranteed to be conservative for the ATT, unlike the ATE.**
Inference (derivation): for the ATE, MLE estimation of the propensity projects out part of the influence function, so ignoring it overstates the variance. For normalized ATT odds weights, the fitted odds also define the target covariate distribution, and the correction has indefinite sign. Component C10's "cheaper interval" coverage therefore does not bound the resampling interval's coverage either way. Reifeis and Hudgens (2022) is an unopened lead.
Status: first pass — not pushed back on

**C29. Λ_b has a published counterpart with sampling error (angle g). Using it shows that on both blinded samples the trial cannot reject Λ = 1.**
Source: De Bartolomeis, Abad, Donhauser and Yang (2024) use Tan's marginal sensitivity model. They test H0(Γ) by asking whether the trial effect lies inside the observational bounds, and invert: Γ̂_LB is "the smallest Γ such that the test accepts the null", with P(Γ̂_LB ≤ Γ*) ≥ 1 − α − o(1) (Proposition 3.2). They flag a study when Γ̂_LB exceeds Γ̂_CT, "the minimum strength for which sensitivity analysis includes both positive and negative values"; that is this design's Λ*.\[9\]\[27\] The bound needs support inclusion and is "optimistic" outside common support.\[1\]\[28\] Inference: Λ_b is the point-estimate analogue of Γ_LB. Inversion accepts Λ = 1 whenever b̂'s interval contains zero, as on CPS ([−$1,259, $1,050]) and PSID ([−$3,560, $1,382]). So "Λ_b = 1.023 < Λ* = 1.075" carries no information beyond the point estimates; only the exploratory full sample would give a bound above 1.
Status: first pass — not pushed back on

**C30. Λ* = 1.075 is fragile, consistent with a published balancing-weights analysis on LaLonde–CPS, and sharp bounds can only raise it.**
Source: Soriano, Ben-Michael, Bickel, Feller and Pimentel (arXiv 2102.13218, Section 5.2) report Λ* = 1.01 for the DW treated (185) with CPS1 controls (15,992), noting that "even a slight difference between the estimated and oracle weights can negate the causal effect estimate". Dorn and Guo (2023) show the ZSB interval contains the sharp one.\[12\] Inference: sharp bounds are narrower at each Λ, so the sharp Λ* ≥ 1.075 and the sharp Λ_b ≥ 1.023, probably still near 1. Because Λ absorbs logistic misspecification (ZSB Remark 4.2), Λ* near 1 means "fragile to anything", not "fragile to confounding".\[1\]
Status: first pass — not pushed back on

**C31. The calibration ratio r_j has no published basis. Current NSW-specific practice is leave-one-covariate-out calibration.**
Source: Masten, Poirier and Zhang (2024) apply conditional c-dependence to the DW treated with a PSID-1 subsample (148 treated, 242 comparison men). They calibrate against Δ_k = |p(W) − p(W_{−k})|, dropping each covariate in turn, and report ATT breakdown points of 0.123 (experimental) and 0.049 (observational), calling the latter "not robust".\[1\] Inference: r_j is the leave-out-1975 version of this idea on the odds scale. Its mean of 1.19 shows the two logistic fits disagree beyond any confounding reading. Block-by-block calibration would show whether Λ* = 1.075 falls below typical leave-one-out shifts; with about half of r_j outside [0.8, 1.25], it likely does.
Status: first pass — not pushed back on

**C32. The omitted-variable-bias option targets a regression coefficient (conceded). Judgment: beside C29–C31 it adds little and could be dropped.**
Status: first pass — not pushed back on

**C33. Simulations on the real covariate rows cannot validate estimator choice for these data (angle h).**
Source: Advani, Kitagawa and Słoczyński (2019) test placebo and structured empirical Monte Carlo designs on NSW–CPS, where the true effect ($1,794) is known.\[29\] Both "are worse than random at selecting estimators that minimize absolute bias", though better on MSE.\[2\]\[30\] Inference: component C10 (simulation validation) is a structured design with chosen coefficients. It checks that each arm behaves as derived under seven chosen processes; it cannot show A2 is right on real data. Narrow "validated before use" accordingly.
Status: first pass — not pushed back on

**C34. Fitted generative designs would make the simulation less arbitrary, without escaping C33's limit.**
Source: Athey, Imbens, Metzger and Munro (2024) fit Wasserstein GANs to real data sets, including LaLonde's, to generate designs "without the researcher having many degrees of freedom".\[11\]\[31\]\[32\] Inference: this answers component C10's limitation 1. It cannot reveal unconfoundedness failures in the real samples.
Status: first pass — not pushed back on

**C35. The two-tier scoring rule was chosen after the analyst saw a single bound turn three "biased" rows into misses. As a pre-registered record, the 40-of-49 hit count is invalid.**
Inference: the record states this sequence, so the scoring depends on the results. The "biased" tier counts any bias beyond 3 Monte Carlo SEs; with 1,000 replications directional hits are cheap. Fix: report both rules, label the two-tier score exploratory, and score numeric predictions with a proper rule in future (C41).
Status: first pass — not pushed back on

**C36. Percentile intervals for normalized odds weights at an effective sample size of 156 are unsupported, and the single coverage check cannot detect moderate under-coverage.**
Source: Ma and Wang (2020) show that IPW "can have different (Gaussian or non-Gaussian) asymptotic distributions, depending on how 'close to zero' the probability weights are".\[26\] ZSB under-cover in that regime (C13).\[1\] Inference: 200 replications give a Monte Carlo SE of about 1.5 points at 95% coverage, enough to detect 90% but not 92–93%. The check ran in scenario (a), with no trimming and correct models. Compare studentized and bias-corrected intervals (Hall 1992 and DiCiccio and Efron 1996 are unopened leads).
Status: first pass — not pushed back on

**C37. On angle (i): continuous-weight bootstraps (Bayesian or fractional random weights) remove most failed replicates and would unify A5's inference with the other arms.**
Source: Xu, Gotwalt, Hong, King and Meeker (2020) review the fractional-random-weight bootstrap for cases where resamples make parameters inestimable, including rare-event logistic regression.\[33\] Inference: with strictly positive weights on every man, a weighted logistic fit is separable only if the original data are, and calibration stays feasible if it is feasible in full. A5 already uses Dirichlet weights over T, so one scheme for all arms removes the inconsistency in component C5, limitation 4.
Status: first pass — not pushed back on

**C38. The "withhold if more than 20 of 2,000 replicates fail" rule is arbitrary, and on PSID (44 failures) it hid a clear placebo signal.**
Inference: failures are not random with respect to the estimate (conceded), and the 1% cut-off has no basis. C37 removes the problem instead of thresholding it.
Status: first pass — not pushed back on

**C39. The quoted facts check out, with two notes.**
Sources:
- 185/260 and 297/425: Imbens and Xu, Table 1; Masten et al. confirm 445 = 185 + 260.\[1\]
- 2,490 and $1,794: Imbens and Xu; Advani et al. also give $1,794.\[1\]\[30\]\[34\]
- $6,800 in 1982 dollars for the non-AFDC groups: LaLonde (1986) (C18).\[19\]
- E_74 = months 13–24 before random assignment: Smith and Todd (2005), as quoted by Calónico and Smith (2017).\[35\]
- 1978 taxable maximum: $17,700 nominal (SSA Office of the Chief Actuary, "Contribution and Benefit Base"; SSA Actuarial Note 103: "The contribution and benefit base for 1978 was specified in the Act by the 1977 Amendments to be $17,700").
Note 1: Imbens and Xu's text gives the CPS count as 15,922, but their Figure 1 shows Nco = 15,992; the description's 15,992 matches the figure and the standard DW file.\[1\] Note 2: with BLS CPI-U annual averages of 65.2 (1978) and 96.5 (1982) (BLS Historical CPI-U, Table 24), $17,700 is about $26,200 in 1982 dollars, matching scenario (f)'s cap of 26.2.
Status: first pass — not pushed back on

**C40. Component C8 (pre-period diagnostics) states accurately what the placebo tests and does not test, which is ahead of common practice.**
Source: Imbens and Xu frame the same placebo with the same ambiguity: either 1975 earnings are key confounders or unmeasured factors exist.\[1\] Inference: conditions (i)–(ii), and the statement that the placebo can pass when component C3's assumption fails and fail when it holds, are correct. The weakness is the label (C19), not the framing.
Status: first pass — not pushed back on

**C41. The blinded 300-word statement cannot be scored by a proper rule. A pre-stated predictive interval for b and τ_R can be.**
Source: Gneiting and Raftery (2007) develop strictly proper scoring rules, including the interval score, which "addresses width as well as coverage".\[36\]\[37\] Inference: a 90% interval for b stated at step 7 would be rewarded for being narrow and well placed and penalized in proportion to misses; prose "limited confidence" cannot be. Judgment: keep the prose and add elicited quantiles. DellaVigna, Pope and Vivalt (2019) is an unopened lead.
Status: first pass — not pushed back on

---

## Part 3 — Improvements ranked by expected value

| Rank | Improvement | Rests on | Tag | Why it ranks here |
|---|---|---|---|---|
| 1 | Replace δ with a decision-tied margin no larger than the sign-preserving bound; justify the cost concept; adopt correspondence-test vocabulary | C16, C17, C18 | fix an error | Changes the PSID and full-sample verdicts and the reading of CPS agreement; only relabels existing intervals. |
| 2 | Add a "difference" branch to the placebo rule; relabel the CPS placebo as failed | C19, C38, C40 | fix an error | Moves the headline diagnostic from "inconclusive" to "fails", in line with Imbens and Xu; no computation. |
| 3 | Replace Λ_b with the De Bartolomeis test-inversion lower bound, compared with Λ* | C29, C30 | adopt a better method | Shows the trial cannot detect confounding on either blinded sample; reuses the replicates. |
| 4 | Run the verdict rules and resampling intervals inside the simulation, with trimming and realistic overlap | C33, C36, C28 | extend scope | The only way to learn the verdicts' error rates; moderate compute; may show agreement is near-certain at this δ. |
| 5 | Report the Smith–Todd bias estimate beside b̂, plus a Kline/Oaxaca-adjusted benchmark that keeps the cancellation | C9, C10, C14 | adopt a better method | Separates estimator failure from T–C imbalance; cheap. |
| 6 | Make A6 doubly robust (Sant'Anna–Zhao) and run it on a region built without E_75 | C22, C23, C24 | adopt a better method | Could change A6's b̂ and verdict; moderate cost. |
| 7 | Read the two designs through bracketing | C20, C26 | adopt a better method | Turns side-by-side reading into a stated conditional inference; no new computation. |
| 8 | Re-score simulation predictions under the pre-result rule; label the two-tier score exploratory | C35 | fix an error | Corrects the record of analyst foresight; trivial cost. |
| 9 | Use a fractional-random-weight bootstrap for all arms | C37, C38 | adopt a better method | Removes failed replicates and the A5 inconsistency; low cost. |
| 10 | Trim on the offset-corrected odds scale with one transferable cut, or on a variance or ESS criterion | C21, C42 | adopt a better method | Makes PSID transfer interpretable; changes R and so every number; moderate cost. |
| 11 | Sharp bounds and covariate-block calibration of Λ | C30, C31 | adopt a better method | Raises Λ* slightly and gives it a reference scale; moderate cost. |
| 12 | Re-run region construction in each replicate, recomputing the benchmark on each region | C43 | extend scope | Answers "what would this design have given"; high compute (BART per replicate). |
| 13 | 2×2 sample-definition decomposition plus the early-RA sample | C45 | extend scope | Separates the second year of history from the subsample rule; low cost. |
| 14 | Elicit numeric predictive intervals for b and τ_R and score them with the interval score | C41 | adopt a better method | Sharpens the confidence record for future runs; no effect on current results. |
| 15 | Check A5's retransformation (heteroskedastic smearing) | C27 | fix an error | Likely explains A5's outlier; low cost; A5 carries no verdict. |

---

## Part 4 — Direct answers to the open questions

**Q1.** Partly defensible, but not as a score (C41). A prose statement can be compared claim by claim but not scored. The sharper instrument is a pre-stated 50% and 90% interval for b and τ_R, scored with the interval score.

**Q2.** A freeze on data this well known buys auditability, not ignorance of the answer. It duplicates the correspondence test and WSC design framework of Steiner and Wong (2018) and Wong and Steiner (2018) (C16).\[38\] On protocol it goes beyond the NSW literature I checked (C3).

**C42. Q3 answer: no.** A fixed cut on pooled e is unsound across samples of arbitrary size (C21). An offset-corrected log-odds (density-ratio) cut is better founded. A variance-minimizing or ESS rule from membership odds stays arm-blind and outcome-blind. A Hill–Su rule needs outcomes, so before the freeze it could use only E_75 as a proxy.
Status: first pass — not pushed back on

**C43. Q4 answer: the literature I checked offers no principled q.** The coherent whole-posterior alternative is to draw R from the BART posterior inside each replicate, which removes q. Otherwise choose q by a stated loss trading lost NSW men against extrapolation risk. Hill and Su (2013) is an unverified lead. A simulation of q against coverage for τ_R, with trimming included, would settle it (Part 3, row 4).
Status: first pass — not pushed back on

**Q5.** See C43 and Part 3, row 12. For an untrimmed target, current practice treats trimming as a bias–variance device with bias-corrected resampling inference (Ma and Wang 2020).\[39\]\[40\] Here the target is the sample-defined τ_R, so the fitting choice is to re-run trimming in each replicate. The size of the effect is unknown: seed stability (one man changed) bounds MCMC noise, not sampling noise in R.

**Q6.** Defensible as the sensitivity anchor, not as the primary estimator (C25). Make A4, or cross-fitted AIPW, primary; ZSB's stabilized-AIPW extension keeps the sensitivity analysis.

**Q7.** Coherent: trimming defines the population and the basis defines the estimator. Flexible cross-fitted nuisances would mainly narrow model-form spread among A1–A4, already small on R (−$737 to −$372). Imbens and Xu find that "once overlap is ensured, various modern methods yield similar estimates".\[1\] The benchmark comparison is limited by unconfoundedness, not model form, so this would not change what it shows.

**Q8.** Not sound as inference: the switch uses outcomes and the interval ignores it. The likelier source of A5's result is retransformation (C27). Report both models, with no switch.

**Q9.** A fair first-generation implementation, weakened by conditioning on E_74 and E_75 (C23). Doubly robust DiD adds robustness to the odds model at little cost (C22).

**Q10.** Yes: bracketing (C26), conditional on Ding and Li's assumptions. On CPS and PSID the benchmark lies between the designs; on the full sample it does not.

**Q11.** The unadjusted difference is a valid benchmark and is what keeps the cancellation exact against the pooled-regression adjustment. An adjusted benchmark keeps the cancellation if built as Ȳ_T minus the control-arm outcome model averaged over T's covariates (Kline/Oaxaca form), giving b̂ = ν̂_C^adj − ν̂^(a). A pooled regression on A and φ does not (C9, C10).

**Q12.** Not demonstrably adequate (C13, C36). Compare studentized and bias-corrected bootstrap intervals, and check coverage in a simulation with realistic overlap and trimming.

**Q13.** Not well founded (C38). Use a fractional-random-weight bootstrap (C37).\[41\]

**Q14.** An equivalence test on b̂ is the right form and is the published correspondence test (C16). The cost-based δ is the wrong margin (C17, C18). Within-study comparisons set tolerances in effect-size units (about 0.1–0.5 SD) or use RCT-DUPLICATE's estimate and standardized-difference agreement.\[15\]\[16\]\[18\] On CPS, A2 meets both: its estimate is inside the benchmark interval and |z| is about 0.2.

**Q15.** Yes to a detection branch (C19). Yes to tying δ_P to δ: set δ_P to the 1975-dollar gap that would move the 1978 conclusion through estimated 1975-to-1978 earnings persistence, so the two rules are commensurate.

**Q16.** It should lower confidence that the adjustment set suffices. It cannot by itself show bias, because a weaker set is tested (C40). In this run it should have pushed the blinded statement further toward "do not trust". Better negative controls are a placebo conditioning on E_74 only (Imbens and Xu: multiple pre-periods make placebos "more powerful and ... more credible") and the experimental placebo as a calibration reference.\[1\]

**Q17.** The adaptation is correct (C12). Stratified resampling probably does not break the argument, though no published proof covers it. Overlap is the larger threat (C13).

**Q18.** Sharp bounds can only raise Λ* and Λ_b, probably modestly (C30). Λ* = 1.075 is not a fair summary of robustness to confounding alone, because Λ absorbs misspecification. With sampling error, the Λ_b comparison is uninformative (C29).

**Q19.** Reasonable in idea but uncalibrated. Current practice is leave-one-covariate-block-out calibration (Masten et al. 2024), plus a trial-based lower bound where a trial exists (C29, C31).\[1\]

**C44. Q20 answer: never running the verdict rules weakens "validated before use" most.** Verdicts are the headline outputs, and their error rates at the real δ and spread are unknown. Next comes the untested resampling interval (C28, C36), then the absence of trimming. All three sit inside the deeper limit of C33.
Status: first pass — not pushed back on

**Q21.** Not meaningful as it stands (C35). A proper pre-registered rule states numeric predictions (signed bias quantiles) before the run and scores them with a proper rule fixed in advance; categorical hit thresholds are likewise fixed beforehand.

**C45. Q22 answer: the pattern supports "agreement on the DW subsample is fragile", matching Smith and Todd's sample sensitivity and Imbens and Xu's "outlier" remark. It does not support "the change design is more reliable".** A6's full-sample agreement comes with a ±$970 interval and a wide δ. To separate the second year of history from the subsample rule, run the frozen pipeline as a 2×2: DW subsample with E_74 terms, DW subsample without them, full sample without them, plus the early-RA subsample. The first contrast isolates the covariate; the second, the sample.
Status: first pass — not pushed back on

**Q23.** See C4: the correspondence-test framing, doubly robust DiD, bracketing, trial-based confounding bounds, sharp and calibrated sensitivity analysis, CATT comparisons, empirical-Monte-Carlo cautions and generative simulation designs.

---

## References

(F) = full text read; (A) = abstract, excerpt or code read.

- Abadie, A., Athey, S., Imbens, G. W., Wooldridge, J. M. (2020). Sampling-based versus design-based uncertainty in regression analysis. *Econometrica* 88(1), 265–296. https://doi.org/10.3982/ECTA12675 (A)
- Advani, A., Kitagawa, T., Słoczyński, T. (2019). Mostly harmless simulations? Using Monte Carlo studies for estimator selection. *J. Applied Econometrics* 34(6), 893–910. https://doi.org/10.1002/jae.2724 (A)
- Athey, S., Imbens, G. W., Metzger, J., Munro, E. (2024). Using Wasserstein GANs for the design of Monte Carlo simulations. *J. Econometrics* 240(2), 105076. https://doi.org/10.1016/j.jeconom.2020.09.013 (A)
- Calónico, S., Smith, J. (2017). The women of the National Supported Work demonstration. *J. Labor Economics* 35(S1), S65–S97. https://economics.nd.edu/assets/208986/calonico_and_smith_nsw_women_complete_with_appendix_081415.pdf (A)
- Chabé-Ferret, S. (2015). Analysis of the bias of matching and difference-in-difference under alternative earnings and selection processes. *J. Econometrics* 185(1), 110–123. https://www.tse-fr.eu/publications/working-paper/matching-vs-differencing-when-estimating-treatment-effects-panel-data-0 (A)
- Chabé-Ferret, S. (2017). Should we combine difference in differences with conditioning on pre-treatment outcomes? TSE WP 17-824. https://www.tse-fr.eu/sites/default/files/TSE/documents/doc/wp/2017/wp_tse_824.pdf (A)
- De Bartolomeis, P., Abad, J., Donhauser, K., Yang, F. (2024). Hidden yet quantifiable: a lower bound for confounding strength using randomized trials. *AISTATS*, PMLR 238. https://arxiv.org/abs/2312.03871 (F, delegated reading)\[1\]
- Ding, P., Li, F. (2019). A bracketing relationship between difference-in-differences and lagged-dependent-variable adjustment. *Political Analysis* 27(4), 605–615. https://arxiv.org/abs/1903.06286 (A)
- Dorn, J., Guo, K. (2023). Sharp sensitivity analysis for inverse propensity weighting via quantile balancing. *JASA* 118, 2645–2657. https://doi.org/10.1080/01621459.2022.2069572 (A)
- Gneiting, T., Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA* 102(477), 359–378. https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf (A)
- Hartman, E., Hidalgo, F. D. (2018). An equivalence approach to balance and placebo tests. *AJPS* 62(4), 1000–1013. https://doi.org/10.1111/ajps.12387 (A)
- Heckman, J., Ichimura, H., Smith, J., Todd, P. (1998). Characterizing selection bias using experimental data. *Econometrica* 66(5), 1017–1098. https://www.ssrn.com/abstract=122609 (A)
- Imbens, G. W., Xu, Y. (2024/2025). Comparing experimental and nonexperimental methods: what lessons have we learned four decades after LaLonde (1986)? *J. Economic Perspectives* 39(4), 173–202. https://arxiv.org/abs/2406.00827 ; tutorial https://yiqingxu.org/papers/english/2024_lalonde/tutorial.html (F)
- LaLonde, R. J. (1986). Evaluating the econometric evaluations of training programs with experimental data. *AER* 76(4), 604–620. https://web.pdx.edu/~nwallace/PATF/Lalonde.pdf (A)
- Ma, X., Wang, J. (2020). Robust inference using inverse probability weighting. *JASA* 115(532), 1851–1860. https://arxiv.org/abs/1810.11397 (A)
- Masten, M. A., Poirier, A., Zhang, L. (2024). Assessing sensitivity to unconfoundedness: estimation and inference. *JBES* 42(1), 1–13. https://arxiv.org/abs/2012.15716 (F of arXiv v1, delegated reading)\[42\]\[43\]
- Sant'Anna, P. H. C., Zhao, J. (2020). Doubly robust difference-in-differences estimators. *J. Econometrics* 219(1), 101–122. https://arxiv.org/abs/1812.01723 (A)
- Smith, J. A., Todd, P. E. (2005). Does matching overcome LaLonde's critique of nonexperimental estimators? *J. Econometrics* 125(1–2), 305–353. https://doi.org/10.1016/j.jeconom.2004.04.011 (A, excerpts)
- Social Security Administration. Contribution and benefit base. https://www.ssa.gov/oact/cola/cbb.html (A, search extract)\[44\]
- Soriano, D., Ben-Michael, E., Bickel, P., Feller, A., Pimentel, S. (2021). Interpretable sensitivity analysis for balancing weights. arXiv 2102.13218. https://arxiv.org/abs/2102.13218 (A)
- Steiner, P. M., Wong, V. C. (2018). Assessing correspondence between experimental and nonexperimental estimates in within-study comparisons. *Evaluation Review* 42(2), 214–247. https://doi.org/10.1177/0193841X18773807 (A)
- Wang, S. V., Schneeweiss, S., RCT-DUPLICATE (2023). Emulation of randomized clinical trials with nonrandomized database analyses. *JAMA* 329(16), 1376–1385. https://doi.org/10.1001/jama.2023.4221 (A)
- Wong, V. C., Steiner, P. M. (2018). Designs of empirical evaluations of nonexperimental methods in field settings. *Evaluation Review* 42(2), 176–213. https://doi.org/10.1177/0193841X18778918 (A)
- Xu, L., Gotwalt, C., Hong, Y., King, C. B., Meeker, W. Q. (2020). Applications of the fractional-random-weight bootstrap. *American Statistician* 74(4), 345–358. https://doi.org/10.1080/00031305.2020.1731599 (A)
- Zhao, Q., Small, D. S., Bhattacharya, B. B. (2019). Sensitivity analysis for inverse probability weighting estimators via the percentile bootstrap. *JRSS-B* 81(4), 735–761. https://arxiv.org/abs/1711.11286 (F)

Unverified leads, not used as support: Crump et al. (2009), Kline (2011) and Zhao and Percival (2017), cited only through Imbens and Xu; Deville and Särndal (1992); Hill and Su (2013); Duan (1983); Manning and Mullahy (2001); Reifeis and Hudgens (2022); Hall (1992); DiCiccio and Efron (1996); DellaVigna, Pope and Vivalt (2019).

## Sources

1. alphaXiv
2. [Mostly harmless simulations? On the internal validity of empirical Monte Carlo studies](https://ifs.org.uk/journals/mostly-harmless-simulations-internal-validity-empirical-monte-carlo-studies)
3. [Characterizing Selection Bias Using Experimental Data](https://www.academia.edu/24342148/Characterizing_Selection_Bias_Using_Experimental_Data)
4. [www.elsevier.com/locate/econbase Journal of Econometrics 125 (2005) 305–353](http://www.stat.ucla.edu/~handcock/216/examples/lalonde/SmithTodd.pdf)
5. [Tutorial and Code for “LaLonde (1986) after Nearly Four Decades: Lessons Learned”](https://yiqingxu.org/papers/english/2024_lalonde/tutorial.html)
6. [Assessing the Correspondence of Results in Replication Studies](https://www.psycharchives.org/en/item/73ee11f7-8edd-4801-bd63-b43d01fb41e3)
7. [Doubly Robust Difference-in-Differences Estimators](https://arxiv.org/pdf/1812.01723)
8. [Publications \[#346714\] of Fan Li](https://fds.duke.edu/db/aas/stat/faculty/fl35/publications/346714)
9. [Hidden yet quantifiable: A lower bound for confounding strength using randomized trials](https://proceedings.mlr.press/v238/de-bartolomeis24a.html)
10. [\[PDF\] Sharp Sensitivity Analysis for Inverse Propensity Weighting via Quantile Balancing](https://www.semanticscholar.org/paper/Sharp-Sensitivity-Analysis-for-Inverse-Propensity-Dorn-Guo/eb6fecfd3e1b4839868a18111434e2616269b834)
11. [Evan Munro](https://www.evanmunro.ca/)
12. [Sharp Sensitivity Analysis for Inverse Propensity Weighting via](https://arxiv.org/pdf/2102.04543v1)
13. [Sampling‐Based versus Design‐Based Uncertainty in Regression Analysis - Abadie - 2020 - Econometrica - Wiley Online Library](https://onlinelibrary.wiley.com/doi/abs/10.3982/ECTA12675)
14. [An Equivalence Approach to Balance and Placebo Tests - Hartman - 2018 - American Journal of Political Science - Wiley Online Library](https://onlinelibrary.wiley.com/doi/abs/10.1111/ajps.12387)
15. [Optional ERIC Coversheet — Only for Use with U.S. Department of Education](https://files.eric.ed.gov/fulltext/ED643736.pdf)
16. [Working Paper: Assessing Correspondence between Experimental and](https://education.virginia.edu/documents/epw46-analysis-within-study-comparisons2016-04pdf)
17. [(PDF) Emulation of Randomized Clinical Trials With Nonrandomized Database Analyses: Results of 32 Clinical Trials](https://www.researchgate.net/publication/370253131_Emulation_of_Randomized_Clinical_Trials_With_Nonrandomized_Database_Analyses_Results_of_32_Clinical_Trials)
18. [Emulation of the RECORD3 Trial Using Healthcare Claims Data](https://cdn.clinicaltrials.gov/large-docs/84/NCT07599384/Prot_000.pdf)
19. [Evaluating the Econometric Evaluations of Training ...](https://web.pdx.edu/~nwallace/PATF/Lalonde.pdf)
20. [Randomization Tests to Assess Covariate Balance When Designing and Analyzing Matched Datasets](https://arxiv.org/pdf/1804.08760)
21. [Matching vs Differencing when Estimating Treatment Effects with Panel Data: the Example of the Effect of Job Training Programs on Earnings](https://www.tse-fr.eu/publications/working-paper/matching-vs-differencing-when-estimating-treatment-effects-panel-data-0)
22. [LaLonde (1986) after Nearly Four Decades: Lessons Learned∗](https://yiqingxu.org/papers/2024_lalonde/imbens_xu24.pdf)
23. [Reevaluating Causal Estimation Methods with Data from a Product Release](https://arxiv.org/pdf/2601.11845)
24. [Should We Combine Difference In Differences with Conditioning on Pre-Treatment Outcomes?](https://ideas.repec.org/p/tse/wpaper/31798.html)
25. [A Sensitivity Approach to Causal Inference Under Limited Overlap](https://arxiv.org/html/2511.22003)
26. [\[1810.11397\] Robust Inference Using Inverse Probability Weighting](https://arxiv.org/abs/1810.11397)
27. [Hidden yet quantifiable: A lower bound for confounding strength using randomized trials](https://arxiv.org/pdf/2312.03871)
28. [Detecting critical treatment effect bias in small subgroups — Lacuna](https://lacuna.tiptreesystems.com/work/detecting-critical-treatment-effect-bias-in-small-subgroups/wrk_67177eb575fca4c6e482cb79408600f3)
29. [Optimal Policy Learning: From Theory to Practice](https://arxiv.org/pdf/2011.04993)
30. [Mostly harmless simulations? Using Monte Carlo studies for estimator selection - Advani - 2019 - Journal of Applied Econometrics - Wiley Online Library](https://onlinelibrary.wiley.com/doi/full/10.1002/jae.2724)
31. [Using Wasserstein Generative Adversarial Networks for the design of Monte Carlo simulations](https://colab.ws/articles/10.1016/j.jeconom.2020.09.013)
32. [Using Wasserstein Generative Adversarial Networks for the Design of Monte Carlo Simulations](https://ideas.repec.org/p/nbr/nberwo/26566.html)
33. [Applications of the Fractional-Random-Weight Bootstrap](https://dr.lib.iastate.edu/entities/publication/99af37bf-8e8f-4d95-8b0f-1f95cd8d284a)
34. [(PDF) LaLonde (1986) after Nearly Four Decades: Lessons Learned](https://www.researchgate.net/publication/381122972_LaLonde_1986_after_Nearly_Four_Decades_Lessons_Learned)
35. [1 The Women of the National Supported Work Demonstration Sebastian Calónico](https://economics.nd.edu/assets/208986/calonico_and_smith_nsw_women_complete_with_appendix_081415.pdf)
36. [\[PDF\] Strictly Proper Scoring Rules, Prediction, and Estimation](https://www.semanticscholar.org/paper/Strictly-Proper-Scoring-Rules,-Prediction,-and-Gneiting-Raftery/6bbd8fc39487249bd1b6886e4dc763550877b758)
37. [Strictly Proper Scoring Rules, Prediction, and Estimation Tilmann GNEITING and](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)
38. [Empirical Evaluations of Non-Experimental Methods: Theory, Application and Synthesis](https://education.virginia.edu/research-initiatives/research-centers-labs/edpolicyworks/edpolicyworks-research-projects/methodology-measurement/empirical-evaluations-non-experimental-methods-theory-application-and-synthesis)
39. [Estimating the average treatment effect under limited overlap via Polynomial Approximation and Extrapolation](https://arxiv.org/html/2608.09329)
40. [Overlap, matching, or entropy weights: what are we weighting for?](https://arxiv.org/html/2210.12968v3)
41. [Applications of the Fractional-Random-Weight Bootstrap](https://par.nsf.gov/biblio/10155761-applications-fractional-random-weight-bootstrap)
42. [Assessing Sensitivity to Unconfoundedness: Estimation and Inference](https://ideas.repec.org/a/taf/jnlbes/v42y2024i1p1-13.html)
43. [Assessing Sensitivity to Unconfoundedness: Estimation and Inference](https://arxiv.org/abs/2012.15716)
44. [Contribution and Benefit Base](https://www.ssa.gov/oact/cola/cbb.html)
