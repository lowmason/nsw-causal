# Paper check of the sensitivity model (plan G6, spec §9)

Written by Claude for Task 6, Step 1, on 2026-12-07, before any bound was computed. It answers the four points that close the memo section "Sensitivity model for odds weights" (`reports/nsw/DESIGN_MEMO.md`, lines 533 to 538), one at a time.

**Source.** Zhao, Small and Bhattacharya, "Sensitivity analysis for inverse probability weighting estimators via the percentile bootstrap", arXiv:1711.11286v2 (8 October 2018), fetched by its arXiv ID. The title on the abstract page and on page 1 matches. The published version is J. R. Stat. Soc. B, DOI `10.1111/rssb.12327`. Every section, equation and theorem number below is from arXiv v2. The journal numbering may differ.

**Notation of the paper.** The paper's `A = 1` marks a unit whose outcome is observed (a respondent). `e(x, y) = P(A = 1 | X = x, Y = y)`, `g = logit e`, and `h(x, y) = g(x) − g(x, y)` (Remark 3.2). The marginal sensitivity model bounds the odds ratio `OR(e(x, y), e(x))` to `[1/Λ, Λ]` (Definition 3.1, (3.2)), which is `|h| ≤ log Λ` ((3.3)).

**The mapping to this project.** For the control mean of the ATT, the comparison men are the paper's respondents (`A = 1`, Y(0) observed) and the treated men are its non-respondents (`A = 0`). The memo's label is the reverse: its `A = 1` is a treated man. Flipping the label inverts every odds ratio, and the box `[1/Λ, Λ]` is symmetric on the log scale, so the model is the same (*closed form*).

## Verdicts

| Point | Verdict |
|---|---|
| 1. The MSM carries over with Y(0) alone and the label "treated against comparison" | holds with a stated adaptation |
| 2. The multiplicative box `[ô_j/Λ, Λô_j]` for ATT odds weights | holds |
| 3. The percentile-bootstrap theorem's conditions, for A2 and for A3 | holds with stated adaptations for A2. A3 is outside the theorem as stated and is not relied on |
| 4. The threshold solution matches the paper's linear-fractional algorithm | holds |

No point fails. The bounds may go ahead (Step 6).

## Point 1: Y(0) alone, and the label "treated against comparison"

**Verdict: holds with a stated adaptation.**

- The paper conditions on one potential outcome at a time. Remark 3.1 follows Robins (2002): it is enough to let the unmeasured confounder be one of the potential outcomes. For the ATT, §6.1 ("Mean of the non-respondents and average treatment effect on the treated") writes Δ₁ = E[Y(1) | A = 1] − E[Y(0) | A = 1]. The first term is identified. The second is the mean of the non-respondents "by treating Y(0) as the response", under the parametric model `E_β0(Λ)`. So the model for the ATT uses Y(0) alone, as the memo does.
- The paper's units are one i.i.d. sample from one population (§2, §5). Here the two groups are separate samples: the NSW treated men and the CPS-SSA-1 men, pooled on R. **The adaptation:** the memo's sensitivity parameter is `h(x, y) = o(x, y)/o(x)`. By Bayes' rule it equals `f₁(y | x)/f₀(y | x)`, the ratio of the Y(0) laws given X in the two groups (memo, "The model"). A density ratio does not depend on how many men each group contributes. The pooled odds `o(x)` change by one constant factor with the group sizes, and the stabilized estimator divides that constant out (memo, the identity with Y ≡ 1). So the model, and the bounds it gives, are the same whether the pooled sample is i.i.d. or two separate samples (*closed form*). What the two-sample design changes is the resampling. That belongs to point 3.

## Point 2: the multiplicative box for ATT odds weights

**Verdict: holds.**

- The memo calls it open whether the paper treats the ATT. It does: §6.1 treats both the mean of the non-respondents μ₀ and the ATT Δ₁.
- §6.1 gives the stabilized (SIPW) estimate of μ₀ as `Σ e^{h(X_i, Y_i) − ĝ(X_i)} A_i Y_i / Σ e^{h(X_i, Y_i) − ĝ(X_i)} A_i`. Here `e^{−ĝ(x)} = (1 − ê(x))/ê(x)` is the fitted odds of non-response, and in the mapping above that is the fitted odds of being a treated man, `ô_j`. The free factor `z_j = e^{h}` lies in `[1/Λ, Λ]` (as in (4.12)). So each comparison man's weight lies in `[ô_j/Λ, Λô_j]`. That is the memo's box, and the memo's `h_j` is the paper's `z_j` (*closed form*).
- The ATE weights of the memo's contrast also match: (4.12) writes the respondent weight as `1 + z_i e^{−ĝ(X_i)}`, which is `1 + (1/ê_j − 1)[1/Λ, Λ]` (*closed form*).
- The ATT interval takes the bootstrap quantiles of the difference, as for the ATE (Corollary 5.1, (5.2)). The treated mean has no sensitivity parameter, so the problem separates as in (5.3). This is the memo's `τ̂⁻_b = Ȳ_T,b − ν̂⁺_b` and `τ̂⁺_b = Ȳ_T,b − ν̂⁻_b`, each with its own replicate's treated mean.

## Point 3: the percentile-bootstrap theorem's conditions (A2, A3)

**Verdict: holds with stated adaptations for A2. A3 is outside the theorem as stated and is not relied on.**

What the paper proves:

- Theorem 4.2 (validity of the percentile bootstrap for one fixed h) holds "in the logistic model (4.2) and under regularity assumptions" (Assumption C.1). Lemma 4.3 lets the infimum and supremum move inside the quantile. Theorem 4.4 gives the interval (4.10)/(4.11) at least 1 − α coverage, asymptotically, under `E_β0(Λ)`. §6.1 extends this to μ₀ and to the ATT, and (6.1) is the interval for μ₀.
- Appendix C writes the stabilized estimate and the logistic MLE as one Z-estimator ((C.1), (C.2)). It resamples the pooled sample i.i.d. from its empirical measure ((C.3)). Assumption C.1: the parameter space is compact, with the true value inside it, and (1) E[Y⁴] < ∞, (2) `E[e^{β₀'X}/(1 + e^{β₀'X})² XX']` is positive definite, (3) `E sup_{β∈S} e^{β'X} < ∞` for compact S. The paper notes that bounded X and Y with `E[XX']` positive definite are enough.

The stated adaptations for A2:

1. **Stratified resampling.** The bootstrap here draws each group with replacement at its own fixed size (`bootstrap.stratified_bootstrap`, freeze §6.2). The paper resamples the pooled sample i.i.d. Fixed group sizes match how the samples were drawn: two separate samples. The paper does not prove the stratified version. The Z-estimation argument of Appendix C applies within each independent group, so the result should carry over (*assumption*: argued here, not proved in the paper).
2. **R held fixed.** The region R comes from the BART trimming before any outcome was loaded, and the bootstrap keeps it fixed (freeze §6.2). The paper has no trimming step. The inference is conditional on R, and the target is τ_R (spec §6.3) (*assumption*).
3. **The parametric model.** A2 is a logistic model of treated against comparison men on φ. So the model is the paper's parametric MSM (Definition 4.1, (4.3)): Λ bounds h against the best logistic fit `e_β0(x)`, not against the true `e(x)`. Remark 4.2: Λ then covers two things at once, the logistic model's misspecification and the unmeasured confounding. A reader should take Λ\* and the calibration with that in mind. A Λ\* near 1 can come from a misspecified φ alone (*closed form* reading of Remark 4.2).
4. **Assumption C.1, item by item.** (1) On R every covariate is bounded: earnings are finite in every file, and CPS-SSA earnings are capped (memo, threat row 6). RE78 is finite in the loaded samples (`re78_audit.md`). So E[Y⁴] < ∞ (*estimate* for the sample, *assumption* for the population). (2) φ has an intercept, squares and indicators, and no column is a linear function of the others on R. The A2 fit converged on the full groups and in all 2,000 step-3 replicates (`estimates.md`, failed replicates: A2 0), which a singular information matrix would prevent (*estimate*). (3) It follows from bounded X. Compactness of the parameter space is the paper's own technical assumption (*assumption*).

A3: Theorem 4.2 is stated for the logistic model (4.2), fitted by maximum likelihood. A3's tilt chooses its coefficients by exact balance, not by maximum likelihood (memo note N4). It is also a Z-estimator, so the Appendix C argument would plausibly extend, but the paper does not state it. **A3 is not relied on:** the frozen primary arm is A2 (`DESIGN_FREEZE.md`, line 49). This task bounds A2 only. If A3's bounds are ever reported, this gap needs its own check.

**The interval's quantile.** The paper's `Q_α` is the left inverse of the bootstrap CDF, `inf{t : P̂(≤ t) ≥ α}` (after (4.9)). This project's percentile intervals use NumPy's default linear interpolation (`bootstrap.percentile_ci`). CI_Λ uses the same linear rule, so it matches the project's other intervals. The two rules differ by less than one gap between neighbouring order statistics, and the nesting in Λ holds under either rule (*closed form*).

## Point 4: the threshold solution against the paper's algorithm

**Verdict: holds.**

- (4.13) is the paper's linear-fractional program. The Charnes–Cooper transformation turns it into the linear program (4.14).
- Proposition 4.5: a maximizer has the same order as the outcomes, and some maximizer has a threshold M with `z_i = Λ` where `Y_i ≥ M` and `z_i = 1/Λ` where `Y_i < M`. The minimizer is the same with `−Y` in place of `Y`. (4.15) lists the candidates by the index where z changes. §6.1 states that Proposition 4.5 "still holds" for μ₀, so the O(n) candidate solutions of (4.15) suffice there too.
- The memo's rule is the same: sort y, put `1/Λ` on the k smallest and `Λ` on the rest, for k = 0, …, n, and take the largest value. The minimum swaps Λ and 1/Λ. The memo's n + 1 candidates include k = 0 and k = n. Both give the unweighted-by-z estimate, so they add nothing wrong. Candidates that split a run of tied y values are feasible points too, so they cannot exceed the true maximum (*closed form*).
- Cost: the paper gives O(m) per resample after one sort, and O(nB + n log n) in total (p. 12). `sensitivity.msm_bounds` sorts in each call, which is O(n log n) per call. That is the plan's interface, and it is fast enough here.
