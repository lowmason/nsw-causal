# NSW benchmark methodology

> **Status: COMPLETE (2026-12-31)** — the external critique of this description was synthesized into
> `specs/completed/nsw-benchmark.md`, which plans 3 to 9 implemented. The wording corrections of
> requirement 25 are in this text. Do not synthesize it again.

**What this document is.** A description of the method as it was built and run, in math and prose. It does not describe the implementation. It is written for an external methodological critique.

**The question the system answers.** A randomized experiment measured the effect of a job-training program, the National Supported Work demonstration (NSW), on 1978 earnings. Without that experiment, would adjustment for observed covariates, with a non-experimental comparison sample, have given the right answer? And would the analyst have known whether to trust it? The experiment supplies a benchmark, so the system scores its own non-experimental answer and the analyst's stated confidence in it.

**Labels.** Each number below is one of: *estimate* (computed from data), *closed form* (exact algebra or a fixed rule), *simulated truth*, or *assumption* (a chosen setting, or a claim the data do not test). Results that depend on a change made after the design freeze are *exploratory*. All dollars are 1982 dollars.

**Data, in brief.** The NSW sample is the Dehejia–Wahba subsample of LaLonde's male sample: 185 men assigned to the program and 260 assigned to control, 445 in total. The primary comparison sample is CPS-SSA-1 (15,992 men from the March 1976 Current Population Survey matched to Social Security earnings records). The replication comparison sample is PSID-1 (2,490 male household heads from the Panel Study of Income Dynamics). Each man has age, years of education, three demographic indicators, a no-degree indicator, earnings in two pre-program years and earnings in 1978. The files carry no site, target group, assignment month or survey-design information.

## Component inventory

| Component (by methodological role) | Estimand / output | Consumes |
|---|---|---|
| C1. Staged-access protocol | An ordered record: design frozen before any outcome is seen; analyst's written conclusion fixed before the benchmark is seen | Nothing statistical. It orders every other component |
| C2. Overlap-region construction | Retained region $R$ (and placebo region $R_P$): the NSW men who have comparable comparison men, and the comparison men near them | Covariates and sample membership only. No arm labels, no outcomes |
| C3. Levels design: six control-mean estimators (A0 to A5) | $\hat\nu^{(a)}$, an estimate of $\nu_R$, and $\hat\tau^{(a)} = \bar Y_T - \hat\nu^{(a)}$ | $R$; treated and comparison covariates and outcomes |
| C4. Change design: conditional difference-in-differences (A6) | A second estimate of $\tau_R$ under a different identifying assumption | $R$; treated and comparison covariates, 1975 earnings and outcomes |
| C5. Experimental benchmark and bias estimand | $\hat\tau^{\text{exp}}$ and, for each arm, $\hat b^{(a)}$ with its own interval | $R$; all three groups' outcomes; C3 and C4 |
| C6. Joint resampling inference | Percentile intervals for every estimate, the benchmark and every $\hat b^{(a)}$, from shared replicates | $R$ held fixed; C3, C4, C5 refitted in each replicate |
| C7. Verdict rules | One of three labels for the primary levels arm's $\hat b$, for A6's $\hat b$, and for the placebo contrast | Intervals from C6; margins $\delta$ and $\delta_P$ |
| C8. Pre-period diagnostics: placebo and pre-trend check | A weighted contrast in 1975 earnings on $R_P$; a weighted contrast in the 1974-to-1975 change on $R_P$ | $R_P$; pre-program earnings; C6 |
| C9. Sensitivity analysis | Bounds and intervals for the primary arm's ATT under a marginal sensitivity model; $\Lambda^*$, $\Lambda_b$; an informal calibration. Optional: omitted-variable bias of a regression coefficient | The primary arm's fitted odds; C6 replicates; after unblinding, $\bar Y_C$ |
| C10. Simulation validation with predictions | Bias, spread and interval coverage of every arm under seven known data-generating processes, scored against predictions written in advance | Real covariate rows; simulated membership and outcomes |
| C11. Transfer and sample-definition checks | The frozen pipeline rerun on PSID-1; an *exploratory* rerun on LaLonde's full male sample | All of the above, with one threshold changed (PSID-1) or the 1974 terms removed (full sample) |

## Composition

**One target.** Every real-data contrast targets one parameter on one population:

$$
\tau_R = E[Y(1) - Y(0) \mid S = 1, X \in R] = E[Y(1) \mid S = 1, X \in R] - \nu_R .
$$

**Two readings of the target.** Within the NSW sample, assignment $A$ was randomized, and $R$ is a function of covariates only. So $\tau_R$ is both the experimental average effect on $R$ and the non-experimental effect on the treated on $R$. The experiment estimates it by

$$
\hat\tau^{\text{exp}} = \bar Y_T - \bar Y_C .
$$

Each non-experimental arm $a$ estimates it by

$$
\hat\tau^{(a)} = \bar Y_T - \hat\nu^{(a)},
$$

where $\hat\nu^{(a)}$ is built from comparison men only.

**The bias estimand.** The system scores arm $a$ by

$$
\hat b^{(a)} = \hat\tau^{(a)} - \hat\tau^{\text{exp}} = \bar Y_C - \hat\nu^{(a)} .
$$

Treated outcomes cancel exactly. So $\hat b^{(a)}$ compares two estimates of the same untreated mean $\nu_R$: one from the randomized controls, one from the reweighted or modeled comparison sample. Its limit $b^{(a)}$ is zero when the arm's identifying assumption and its model both hold. "Agrees with the benchmark" is then a statement about $\hat b^{(a)}$ and its own interval, not about two overlapping intervals.

For the change design, $\hat b^{(\text{A6})} = \bar Y_C - \bar E_{75,T} - \sum_{j \in K} w_j^{D}\,\Delta Y_j$. Treated 1978 outcomes still cancel. The treated men's 1975 earnings enter, but as a pre-program quantity.

**Joint inference.** One set of $B = 2{,}000$ replicates is drawn (C6). In replicate $r$, every arm, the benchmark and every $\hat b^{(a)}$ are recomputed from the same resampled men. Intervals for $\hat b^{(a)}$ therefore carry the sampling variation of the experimental controls and of the arm together. The sensitivity analysis (C9) reuses the same replicates for every value of $\Lambda$, which makes its intervals nest in $\Lambda$.

**Same-population rule.** Within any contrast, the estimate, the benchmark and the bias use the same region. The placebo and the pre-trend check use $R_P$. PSID-1 has its own regions. No number from one region is subtracted from a number from another.

**Order of composition** (C1). The steps run in this order, and each is recorded before the next starts:

1. Covariate audit, causal diagram, threat table, derivations, simulation design. The analyst writes predictions for the simulation and for the real data.
2. Simulation (C10) runs and the predictions are scored.
3. Region construction and design diagnostics (C2), on covariates only. The design is then frozen: basis, thresholds, membership model, primary arm, margins, priors, resampling settings, verdict rules.
4. Placebo on $R_P$ (C8).
5. Non-experimental estimates for 1978 earnings, all arms, and the pre-trend check (C3, C4, C8).
6. Sensitivity analysis (C9).
7. The analyst writes a blinded statement of at most 300 words: what they would tell a decision-maker about the effect and how far they would trust it, from steps 3 to 6 alone.
8. The experimental controls' 1978 outcomes are opened: benchmark, $\hat b^{(a)}$, verdicts (C5, C7).

A failed placebo does not reopen the design. Any change after step 3 is logged with its timing and its results are labeled *exploratory*.

## Cross-component assumptions

1. **Common measurement.** Earnings mean the same thing across sources, for the outcome and for the pre-program covariates. NSW earnings come from program interviews. CPS-SSA-1 earnings come from Social Security records, capped at the taxable maximum. PSID-1 earnings come from a household survey. For NSW men, $E_{74}$ covers months 13 to 24 before assignment. For comparison men it is calendar 1974. If this fails, a recorded value stands for different things in the two samples, and balance on the basis cannot detect it, because the mismatch sits inside the balanced variables. A level gap in the outcome enters $b$ one for one.
2. **Arm-blind trimming.** $R$ is a function of covariates and sample membership only, fit to all 445 NSW men. This is what makes $\tau_R$ a single parameter for both readings. If trimming used arm labels, the experimental contrast on $R$ would no longer be a randomized contrast.
3. **$R$ is fixed.** All intervals condition on $R$. They leave out the uncertainty of the membership model and of the thresholds $c$ and $q$. If $R$ is unstable, the intervals are too narrow for the question "what would this design have given".
4. **The benchmark is unbiased for $\tau_R$.** This needs randomization to hold within the 445 after two exclusions: the subsample rule (later assignees are kept only with zero $E_{74}$) and the outcome-observation rule (men without complete 1978 earnings were dropped). The subsample rule uses pre-assignment facts in both arms. The observation rule could differ by arm. If the benchmark is biased, $\hat b$ scores the arm against a wrong reference. A joint balance test within the 445 gave permutation $p = 0.033$, driven by the no-degree indicator (*estimate*).
5. **Independent units.** Comparison men are treated as independent draws. The files hold no survey-design information. Treated men are assumed not to affect controls' earnings (no interference).
6. **One assumption behind six arms.** A0 to A5 share one identifying assumption. Their agreement with each other is not evidence for it. Only A6 rests on a different one.
7. **Shared replicates.** Estimates, benchmark, bias and sensitivity bounds are computed on the same resampled men. If components used separate replicates, the interval for $\hat b$ would be wrong and the sensitivity intervals would not nest.
8. **Blinding is procedural.** Outcome access is withheld by convention and logged, not made impossible. The published full-sample figures were public before the project began. The claim "designed without outcomes" rests on the access log and on the analyst's and builder's conduct.
9. **Placebo visibility.** 1975 earnings are a covariate, so their values were visible during design. The placebo is a pre-registered diagnostic, not a blinded test.

## Notation

| Symbol | Meaning | Domain / units |
|---|---|---|
| $i, j$ | Index of a man; $j$ is used for comparison men | integers |
| $S$ | Sample membership: 1 for the NSW sample, 0 for a comparison sample | $\{0, 1\}$ |
| $A$ | Assignment to the NSW treatment arm. Randomized within $S = 1$; zero within $S = 0$ | $\{0, 1\}$ |
| $X$ | Baseline covariates: age, education, three demographic indicators, no-degree indicator, $E_{74}$, $E_{75}$, $Z_{74}$, $Z_{75}$ | mixed |
| $E_{74}, E_{75}$ | Recorded earnings in the two pre-program years | dollars; \$1,000s inside bases |
| $Z_{74}, Z_{75}$ | Indicators that $E_{74}$, $E_{75}$ equal zero | $\{0, 1\}$ |
| $Y(1), Y(0)$ | Potential 1978 earnings with and without assignment to NSW | dollars |
| $Y$ | Recorded 1978 earnings | dollars |
| $\Delta Y$ | $Y - E_{75}$ | dollars |
| $U$ | Unmeasured causes of membership and earnings | unspecified |
| $\phi(X)$ | Levels basis: intercept, age, age², education, education², the four indicators, $E_{74}$, $E_{75}$, $E_{74}^2$, $E_{75}^2$, $Z_{74}$, $Z_{75}$ | $\mathbb{R}^{15}$ |
| $\phi_D(X)$ | Change-design basis: $\phi$ without $E_{75}$, $E_{75}^2$, $Z_{75}$. The placebo uses the same basis | $\mathbb{R}^{12}$ |
| $\phi_{DP}(X)$ | Pre-trend basis: $\phi_D$ without $E_{74}$, $E_{74}^2$, $Z_{74}$ | $\mathbb{R}^{9}$ |
| $e_i$ | Membership probability $P(S = 1 \mid X_i)$ in the pooled NSW-plus-comparison sample | $[0, 1]$ |
| $c, q$ | Trimming threshold on $e_i$ and the posterior-probability cut | $c = 0.9$ (CPS-SSA-1), $0.8$ (PSID-1); $q = 0.5$ |
| $R, R_P$ | Retained region for the outcome contrasts; retained region for the pre-period diagnostics | sets of covariate values |
| $T, C, K$ | Index sets of retained treated men, retained experimental controls, retained comparison men | sets |
| $K_{\text{near}}$ | Comparison men in $R$ whose posterior-mean $e_j$ is at least the 25th percentile of the retained NSW men's | subset of $K$ |
| $\bar Y_T, \bar Y_C$ | Mean recorded outcome over $T$ and over $C$ | dollars |
| $\nu_R$ | $E[Y(0) \mid S = 1, X \in R]$, the untreated mean of retained NSW men | dollars |
| $\tau_R$ | $E[Y(1) - Y(0) \mid S = 1, X \in R]$ | dollars |
| $\mu_0(x)$ | $E[Y \mid X = x, S = 0]$ | dollars |
| $\pi(x), o(x)$ | $P(A = 1 \mid X = x)$ in the pooled sample of $T$ and $K$, and its odds $\pi/(1 - \pi)$ | $[0,1]$; $[0, \infty)$ |
| $w_j$ | Weight on comparison man $j$, normalized to sum to one. $w_j^{D}$: the same with odds fitted on $\phi_D$ | real |
| $\hat\nu^{(a)}, \hat\tau^{(a)}, \hat b^{(a)}$ | Arm $a$'s control-mean estimate, effect estimate and bias estimate | dollars |
| $\hat\tau^{\text{exp}}$ | Experimental benchmark, $\bar Y_T - \bar Y_C$ | dollars |
| $\delta, \delta_P$ | Equivalence margins for $\hat b$ and for the placebo contrast | \$3,400; \$1,000 |
| $\widehat\Delta_P$ | Placebo contrast: treated mean of $E_{75}$ minus weighted comparison mean of $E_{75}$, on $R_P$ | dollars |
| $B$ | Number of resampling replicates | 2,000 |
| $h(x, y)$ | Ratio of the membership odds given $(X, Y(0))$ to the odds given $X$ | $(0, \infty)$ |
| $\Lambda$ | Bound on $h$: $\Lambda^{-1} \le h \le \Lambda$ | $[1, \infty)$ |
| $\text{CI}_\Lambda$ | Sensitivity interval for the ATT at $\Lambda$ | dollars |
| $\Lambda^*$ | Smallest $\Lambda$ with $0 \in \text{CI}_\Lambda$ | $[1, \infty)$ |
| $\Lambda_b$ | Smallest $\Lambda$ at which the point bounds on $\nu_R$ contain $\bar Y_C$ | $[1, \infty)$ |
| $r_j$ | Ratio of comparison man $j$'s fitted odds on $\phi$ to his fitted odds on $\phi_D$ | $(0, \infty)$ |
| $\tau(X)$ | Simulated unit-level effect | \$1,000s |
| $\phi_j, \bar\phi_T, M$ | Basis vector of comparison man $j$; mean basis vector over $T$; matrix with rows $\phi_j^\top$, $j \in K$ | $\mathbb{R}^{15}$; $\mathbb{R}^{15}$; $|K| \times 15$ |
| $\tilde\phi(X)$ | $\phi$ without its intercept, each term centered and scaled by its standard deviation among comparison men | $\mathbb{R}^{14}$ |
| $\lambda$ | Multipliers of the calibration constraints | $\mathbb{R}^{15}$ |
| $a, \beta, \sigma$ | Intercept, coefficients and residual standard deviation of the Bayesian outcome model | \$1,000s |
| $\Phi(\cdot)$ | Standard normal distribution function | $[0, 1]$ |
| $g_m$ | Tree $m$ of the membership model | real-valued function of $X$ |
| $\hat o_j$ | Fitted odds $\hat o(X_j)$ of comparison man $j$ | $(0, \infty)$ |
| $h_j$ | Free multiplier on $\hat o_j$ in the sensitivity bounds | $[\Lambda^{-1}, \Lambda]$ |
| $f_1(y \mid x), f_0(y \mid x)$ | Densities of $Y(0)$ given $X = x$ among treated men and among comparison men | densities |
| $E_0[\cdot]$ | Expectation over comparison men in $R$ | — |
| $\hat\nu^{+}(\Lambda), \hat\nu^{-}(\Lambda)$ | Upper and lower bounds on the control mean at $\Lambda$ | dollars |
| $[L_P, U_P]$ | 90% interval of the placebo contrast | dollars |
| $k$ | Strength of a hypothetical confounder as a multiple of the benchmark covariates | positive real |
| $\alpha, \eta_i$ | Intercept and covariate index of the simulated membership log-odds | log-odds |
| $\hat\beta_{\text{sim}}, s, \bar\tau$ | Simulated bias of an arm, its Monte Carlo standard error, and the mean true effect | \$1,000s |

## Per-component descriptions

Each section follows the same slots. Component notation is all in the shared table. Questions for the reviewer are collected in the last section and referenced here by number.

### C1. Staged-access protocol

**Problem formulation.** A benchmark study can be tuned, knowingly or not, until the non-experimental answer matches the experimental one. The protocol removes that path. It also turns the analyst's confidence into a record that can be scored. No random variable is estimated.

**Procedure.** The eight steps under "Order of composition". Three access states exist: no outcomes (through step 3), comparison and treated outcomes (steps 4 to 7), all outcomes (step 8). One exception was made before the freeze: a check that the published full-sample figures reproduce, which returned only pass or fail for each figure. Predictions are the analyst's own words, written before the simulation. The blinded statement is the analyst's own words, written before step 8. Neither is drafted by the builder.

**Assumptions and limitations.**

1. Access control is procedural. If someone reads outcomes outside the logged path, the record does not show it.
2. The data are forty years old and widely analyzed. The analyst's prior knowledge of published results is not blinded. If that knowledge shaped the design, the freeze does not remove it.
3. The PSID-1 run and both *exploratory* analyses came after step 8. They are not blinded.

**Evaluation criteria.** Every outcome access is logged with its purpose and step. Every post-freeze change is logged with its timing. The report sets the blinded statement beside the benchmark, claim by claim, in facts only.

**Questions.** Q1, Q2.

### C2. Overlap-region construction

**Problem formulation.** The comparison samples are national surveys. Many NSW men have covariates that almost no comparison man shares. The component picks the NSW men for whom a comparison is supportable. It changes the target from all 445 men to those in $R$. Observed: $(S_i, X_i)$ for the 445 NSW men and the comparison sample. Latent: $e_i = P(S = 1 \mid X_i)$.

**Procedure.**

1. Model $S$ given the ten raw covariates with probit Bayesian additive regression trees: $P(S = 1 \mid X) = \Phi\{\sum_{m=1}^{50} g_m(X)\}$, each $g_m$ a regression tree with the standard regularizing prior. Fit by Markov chain Monte Carlo: 4 chains, each with 2,000 warm-up iterations and 2,000 retained draws at a thinning interval of 10. All 445 NSW men enter with $S = 1$, whatever their arm.
2. Drop NSW man $i$ if the posterior probability that $e_i \ge c$ is at least $q$. With $q = 0.5$ this is a cut on the posterior median of $e_i$ at $c$.
3. Drop comparison man $j$ if his posterior-mean $e_j$ is below the smallest posterior mean among retained NSW men.
4. Refit with an independent random seed. Count the NSW men whose retained status differs. If more than 5 differ, double the chain lengths once and repeat. Comparison men who change status are reported but do not trigger the rule.
5. Hold $R$ fixed from then on.

$R_P$ repeats steps 1 to 5 with $E_{75}$ and $Z_{75}$ removed from the covariates.

The thresholds $c = 0.9$ and $0.8$ were taken as starting points from a published analysis that used random-forest scores. They were confirmed unchanged at the design stage.

**Assumptions and limitations.**

1. $e_i$ depends on the ratio of sample sizes (445 to 15,992 for CPS-SSA-1). A fixed $c$ therefore means a different density ratio for each comparison sample. If the reviewer's standard is a density-ratio cut, $c$ does not transfer.
2. The rule uses the posterior median of $e_i$ only. A man with a wide posterior straddling $c$ is treated like a man with a tight one.
3. $R$ is a set of sampled men, defined by a fitted model. It is not a pre-stated covariate region. If the model changed, the target population would change.
4. Step 3 uses a posterior mean while step 2 uses a posterior probability. The two steps are not symmetric.
5. Trimming makes $\tau_R$ describe NSW men with some earnings history. On CPS-SSA-1 every dropped NSW man had zero earnings in both pre-program years.

**Evaluation criteria.** Computed without outcomes: score distributions by group; posterior intervals for dropped and borderline men; calibration of scores in bins; the region from a logistic model on $\phi$ set beside this one; seed stability; effective sample size (Kish) and largest weight share of each weighting arm inside $R$; share of negative implied weights for linear standardization; standardized differences on terms outside $\phi$.

On record (*estimate*s): $R$ keeps 154 treated, 204 controls and 3,979 of 15,992 comparison men. One NSW man changed status between seeds. A logistic model on $\phi$ would drop 93 NSW men against 87. PSID-1: 64 treated, 69 controls, 857 of 2,490 comparison men.

**Questions.** Q3, Q4, Q5.

### C3. Levels design: six control-mean estimators

**Problem formulation.** Estimate $\nu_R$ from comparison men. Identification: under consistency, mean exchangeability of $Y(0)$ across samples given $X$,

$$
E[Y(0) \mid X, S = 1] = E[Y(0) \mid X, S = 0],
$$

and $P(S = 1 \mid X) < 1$ on the NSW support,

$$
\nu_R = E\{\mu_0(X) \mid A = 1, X \in R\} = \frac{E[\,o(X)\,Y \mid S = 0, X \in R\,]}{E[\,o(X) \mid S = 0, X \in R\,]} .
$$

Only the $Y(0)$ half of exchangeability and one side of positivity are needed. The target covariate distribution is that of the retained treated men.

**Procedure.** Six arms. All use comparison men in $K$ and treated men in $T$. Experimental controls take no part.

- **A0, unweighted.** $\hat\nu = $ mean of $Y$ over $K$. A reference for how much adjustment does.
- **A1, linear standardization.** Least squares of $Y$ on $\phi(X)$ over $K$; average the fitted values over $T$. Equivalent to weights $w_j = \bar\phi_T^\top(M^\top M)^{-1}\phi_j$, which sum to one, balance $\phi$ exactly and can be negative. These are the regression-estimator (chi-square calibration) weights of survey sampling.
- **A2, odds weighting (primary).** Logistic regression by maximum likelihood of treated-versus-comparison on $\phi$, over $T \cup K$. $w_j \propto \hat o(X_j)$, normalized to sum to one. This model is separate from the trimming model on purpose: trimming must be arm-blind, while these weights target the treated men.
- **A3, exponential tilt (generalized raking).** Weights that minimize Kullback–Leibler divergence from uniform subject to $\sum_j w_j \phi_j = \bar\phi_T$. The solution is an exponential tilt, $w_j \propto \exp(\lambda^\top\phi_j)$, which is generalized raking to the treated means of $\phi$. If no solution exists, squared terms are dropped in a fixed order ($E_{75}^2$, $E_{74}^2$, education², age²) and each drop is reported. After a drop, balance and the "one of two models" protection hold for the reduced basis only. On $R$ and on the PSID-1 region no term was dropped, so the basis is the full $\phi$.
- **A4, augmented.** A1's averaged prediction plus the A2-weighted mean of A1's residuals over $K$. When both models are wrong, its bias is a product of the outcome-model error and the odds-model error. Its sampling error is first order.
- **A5, posterior standardization.** A Bayesian outcome model fit to $K$, with predictions averaged over $T$.
  - Baseline: $Y \mid X \sim N(a + \beta^\top\tilde\phi(X), \sigma^2)$, with $\tilde\phi$ the standardized basis. Priors, in \$1,000s: $a \sim N(13.65, 9^2)$, $\beta_k \sim N(0, 2.5^2)$, $\sigma \sim \text{HalfNormal}(10)$, chosen by a prior predictive check.
  - Check: among $K_{\text{near}}$, compare the observed share of zero outcomes with its posterior predictive distribution. If the observed share falls outside the central 90% interval, switch to the one pre-specified alternative.
  - Alternative: a two-part model. $P(Y > 0 \mid X)$ is logistic in $\tilde\phi$; $\log Y \mid Y > 0$ is normal and linear in $\tilde\phi$. Its priors carry the baseline priors to the log scale by the delta method at the prior center.
  - Inference: Hamiltonian Monte Carlo with the no-U-turn sampler, 4 chains of 1,000 draws after 1,000 warm-up. The interval combines posterior draws with a Bayesian bootstrap (Dirichlet weights) over $T$.
  - Reporting rule: causal assumptions, likelihood, prior and estimand are listed separately. Sampler diagnostics and predictive checks are reported as checks of computation and fit, not of identification.

The primary arm is A2. The analyst chose it before the simulation, so that the primary estimate and the sensitivity analysis share one estimator.

**Assumptions and limitations.**

1. No unmeasured confounding of $Y(0)$ and membership given $X$ on $R$. If it fails, every arm A0 to A5 is biased, in a direction the data do not fix. NSW screened on disadvantage and recent unemployment, and neither target group nor site is recorded.
2. Model form. A1 needs $\mu_0$ linear in $\phi$. A2 needs the log-odds linear in $\phi$. A3 and A4 need one of the two. A5 needs its outcome model. If the needed form fails, that arm is biased even when assumption 1 holds.
3. A2's fitted odds are unstable when few comparison men resemble treated men. On $R$ the Kish effective sample size is 156 of 3,979 (*estimate*).
4. A1 extrapolates through negative weights: 37% of comparison men in $R$ (*estimate*).
5. The Social Security cap lowers recorded outcomes for capped comparison men. With positive weights this lowers $\hat\nu$ and raises the estimated effect. In $R$, 291 comparison men sit at the 1978 cap, with 1.0% of A2's weight (*estimate*s). The earnings cut off are unknown.
6. A5's interval leaves out the uncertainty of $R$, of $K_{\text{near}}$, of the switch decision and of the basis. No prior-sensitivity run was made. The interval for A5's effect was specified after the freeze and is *exploratory*.

**Evaluation criteria.** Each arm is judged in simulation (C10) for bias and coverage where its assumptions hold and where they fail. On real data, each arm's $\hat b$ and interval are reported (C5). Only A2 gets a verdict. Balance on $\phi$ is exact for A1 and A3 by construction, so balance is reported on terms outside $\phi$.

**Questions.** Q6, Q7, Q8.

### C4. Change design: conditional difference-in-differences

**Problem formulation.** A second design with a different identifying assumption, so that agreement or disagreement between designs carries evidence. Assumption (conditional parallel trends):

$$
E[\Delta Y(0) \mid X, S = 1] = E[\Delta Y(0) \mid X, S = 0], \qquad X \text{ entering through } \phi_D .
$$

It removes differences between samples that are stable from 1975 to 1978: level differences in how earnings are measured, lasting local-market gaps, stable unmeasured traits. It is exposed to a transitory dip in pre-program earnings. NSW screened on recent unemployment. If treated men's $E_{75}$ sat below their usual level and would have recovered without the program, this design is biased upward.

**Procedure.** Fit the A2 logistic odds model on $\phi_D$ over $T \cup K$. Then

$$
\hat\tau^{(\text{A6})} = \frac{1}{|T|}\sum_{i \in T} \Delta Y_i - \sum_{j \in K} w_j^{D}\,\Delta Y_j .
$$

Same region $R$, same replicates.

**Assumptions and limitations.**

1. Conditional parallel trends. If it fails through a transitory dip, the bias is upward. The threat table also signs the subsample rule as pushing this arm upward: later assignees are kept only with zero $E_{74}$, and their $E_{74}$ window overlaps calendar 1975.
2. The log-odds on $\phi_D$ are linear. No outcome-model or augmented version of this design was built.
3. $R$ was built with $E_{75}$ among its covariates. So the design conditions on 1975 earnings through the region while differencing them out in the estimator.
4. One pre-period only. The pre-trend check (C8) uses a different region and gets no verdict.
5. The two designs are not nested. Under a pure dip, the analyst's ruling was that the levels arms are also biased upward, since they treat a low $E_{75}$ as permanent. So opposite-signed $\hat b$ for the two designs is consistent with stable unmeasured disadvantage plus an upward push on the change design, not with the dip alone. Stable disadvantage alone predicts about zero bias for the change design. Both intervals contain zero, so the data do not establish the pattern.

**Evaluation criteria.** Its own $\hat b$, interval and verdict (C5, C7). Simulation scenario (g) is the scenario built to break it. The report sets its $\hat b$ beside the primary arm's and states which side of zero each fell on against the recorded expectations.

**Questions.** Q9, Q10.

### C5. Experimental benchmark and bias estimand

**Problem formulation.** Estimate $\tau_R$ by randomization and score each arm against it. The quantities are $\hat\tau^{\text{exp}}$ and $\hat b^{(a)}$ from "Composition".

**Procedure.** $\hat\tau^{\text{exp}} = \bar Y_T - \bar Y_C$, unadjusted. A regression-adjusted benchmark (least squares on $A$ and $\phi$ within the retained NSW men) is reported beside it as a check only. Verdicts use the unadjusted benchmark, which keeps $\hat b^{(a)} = \bar Y_C - \hat\nu^{(a)}$ exact. The report flags the case where the two benchmarks differ by more than the unadjusted benchmark's standard error.

**Assumptions and limitations.**

1. Cross-component assumption 4: the retained NSW men are a valid experiment.
2. Chance covariate imbalance between $T$ and $C$ adds variance to $\hat b$ but no bias over the lottery. Given the realized assignment, it is a fixed offset that can be estimated. The claim depends on cross-component assumption 4: the rule that decides whose outcome is observed must be the same in both arms. $\bar Y_C$ and $\hat\nu^{(a)}$ then target slightly different covariate mixes in a given sample.
3. The benchmark is imprecise. Its standard error on $R$ is about \$800 (*estimate*). Tight agreement may be out of reach at this sample size.
4. For A5, $\hat b$ is $\bar Y_C$ minus posterior draws of the control mean, with $\bar Y_C$ held fixed. It is not on the footing of the other arms and gets no verdict.

**Evaluation criteria.** The full-sample experimental estimate must reproduce the published figure before anything else runs (\$1,794; reproduced). The gap between the adjusted and unadjusted benchmarks is reported against the benchmark's spread (\$46 against \$802 on $R$, *estimate*s).

**Questions.** Q11.

### C6. Joint resampling inference

**Problem formulation.** Give every estimate, the benchmark and every $\hat b^{(a)}$ an interval that reflects their joint sampling variation, given $R$.

**Procedure.**

1. In each of $B = 2{,}000$ replicates, resample men with replacement inside each of three groups, $T$, $C$ and $K$, at each group's own size.
2. Refit every nuisance model in the replicate: the odds models, the least-squares fit, the calibration weights. Keep $R$ fixed.
3. Compute every arm, the benchmark and every $\hat b^{(a)}$ in the replicate.
4. Report percentile intervals at 90% and 95%.
5. A replicate in which an arm's fit fails is counted. If an arm fails in more than 20 of 2,000 replicates, its verdict is withheld. This limit was written after the freeze and before any outcome was used in an analysis.

A5 does not use this resampling. Its interval is posterior draws crossed with a Bayesian bootstrap over $T$.

**Assumptions and limitations.**

1. Percentile intervals are first-order valid for smooth estimators. Normalized odds weights with a small effective sample size may be far from that regime. No studentized or bias-corrected interval was computed.
2. $R$ fixed; comparison men independent (cross-component assumptions 3 and 5).
3. Resampling $K$ with replacement produces ties. The logistic fit and the calibration solve can fail under separation. Dropping failed replicates is not random with respect to the estimate.
4. The simulation (C10) used a cheaper interval inside its loop: a normal interval with an influence-function standard error that treats the nuisance models as known. The resampling interval's coverage was checked directly only in scenario (a), for A2 and A3, with 200 replications of 500 replicates.

**Evaluation criteria.** Simulated coverage of the 95% interval per arm and scenario (C10). Failed-replicate counts beside each interval. On record: no failures on CPS-SSA-1; on PSID-1, 3 of 2,000 for the outcome arms and 44 of 2,000 for the placebo, whose verdict was withheld.

**Questions.** Q12, Q13.

### C7. Verdict rules

**Problem formulation.** Turn "does the non-experimental estimate agree with the experiment" into a pre-stated decision on $\hat b$, and separate "no detectable difference" from "demonstrated agreement".

**Procedure.** For $\hat b$ of the primary levels arm and of A6, with intervals from C6:

| Verdict | Rule |
|---|---|
| Inconsistent | The 95% interval excludes zero |
| Agrees within $\delta$ | The 90% interval lies inside $[-\delta, \delta]$ (two one-sided tests at 5%) |
| Inconclusive | Neither |

The first two can hold together, and are then reported as a detectable bias smaller than $\delta$. $\delta = \$3{,}400$ is half of LaLonde's reported cost per trainee of \$6,800 for the non-AFDC groups. It was chosen before outcomes were seen.

For the placebo contrast, with its 90% interval $[L_P, U_P]$ and $\delta_P = \$1{,}000$ (about the size of the NSW men's mean $E_{75}$):

| Verdict | Rule |
|---|---|
| Pass | $L_P > -\delta_P$ and $U_P < \delta_P$ |
| Material discrepancy | $U_P < -\delta_P$ or $L_P > \delta_P$ |
| Inconclusive | Otherwise |

The two $\hat b$ verdicts answer two pre-registered questions, one per identifying assumption. No multiplicity correction is applied. Other arms are reported without verdicts. The sensitivity analysis has no verdict rule.

**Assumptions and limitations.**

1. $\delta$ is a decision margin, not a statistical one. It is wide against the estimates: on PSID-1 an arm with $\hat b = -\$976$ and a 90% interval reaching $-\$3{,}137$ "agrees". The rule does not separate a close estimate from an imprecise one whose interval happens to fit.
2. The placebo rule has no "excludes zero" branch. On CPS-SSA-1 the placebo's 95% interval excludes zero while the verdict reads "inconclusive". A reader who sees only the verdict misses that signal.
3. $\delta$ is in dollars and does not scale with the benchmark or with region size.
4. A verdict of agreement is a property of one sample and one region. It is not evidence that the identifying assumption holds.

**Evaluation criteria.** The verdicts on record and whether they survive the transfer and sample-definition checks (C11). See "Results on record".

**Questions.** Q14, Q15.

### C8. Pre-period diagnostics

**Problem formulation.** Check the levels design on an outcome the program cannot have affected. The placebo contrast $\widehat\Delta_P$ has true value zero if (i) $E_{75}$ is entirely pre-assignment for every NSW man and (ii) $E[E_{75} \mid X_{-}, S = 1] = E[E_{75} \mid X_{-}, S = 0]$, with $X_{-}$ the covariates without the 1975 terms. Condition (ii) is a different assumption from the one in C3: it concerns 1975 earnings given a smaller covariate set, not $Y(0)$ given the full set. The placebo can pass while C3's assumption fails (an unmeasured factor that acts only after 1975) and can fail while C3's assumption holds (1975 earnings are themselves the confounder that the full set adjusts for).

**Procedure.**

- **Placebo.** On $R_P$: treated mean of $E_{75}$ minus the weighted comparison mean of $E_{75}$, with A2 odds fitted on $\phi_D$. The same contrast is computed for the experimental arms. Intervals from the resampling of C6 on $R_P$.
- **Pre-trend check for A6.** On $R_P$: the same form with outcome $E_{75} - E_{74}$ and odds fitted on $\phi_{DP}$. No verdict, because $R_P$'s trimming used $E_{74}$ and there is one pre-period.

**Assumptions and limitations.**

1. The placebo necessarily drops the strongest covariate, so it tests a weaker adjustment set than the one the outcome analysis uses. A failure is expected if 1975 earnings matter, which is why they are in $\phi$.
2. The subsample rule pushes the placebo contrast negative: later assignees are kept only with zero $E_{74}$, whose window overlaps calendar 1975.
3. Not a blinded test (cross-component assumption 9).
4. Only the primary weighting arm is run on the placebo outcome.

**Evaluation criteria.** The placebo verdict under C7; the experimental placebo contrast as a check that randomization balanced $E_{75}$ on $R_P$.

**Questions.** Q16.

### C9. Sensitivity analysis

**Problem formulation.** State how far the primary arm's conclusion survives a departure from no unmeasured confounding. Let $o(x, y)$ be the odds of being a treated man rather than a comparison man given $X = x$ and $Y(0) = y$, and $h(x, y) = o(x, y)/o(x)$. The marginal sensitivity model is

$$
\Lambda^{-1} \le h(x, y) \le \Lambda \quad \text{for all } x, y .
$$

By Bayes' rule, $h(x, y) = f_1(y \mid x)/f_0(y \mid x)$, the ratio of the densities of $Y(0)$ given $X$ among treated and among comparison men. $\Lambda = 1$ is exchangeability in distribution. Under the model,

$$
\nu_R = \frac{E_0[\,o(X)\,h(X, Y)\,Y\,]}{E_0[\,o(X)\,h(X, Y)\,]},
$$

with $E_0$ the expectation over comparison men in $R$.

**Procedure.**

1. **Bounds.** Replace $h$ by free multipliers $h_j \in [\Lambda^{-1}, \Lambda]$ and take $\hat\nu^{\pm}(\Lambda) = \max/\min_h \sum_j \hat o_j h_j y_j / \sum_j \hat o_j h_j$. The objective is linear-fractional. An optimum is a threshold rule in $y$: $\Lambda^{-1}$ on the smallest outcomes and $\Lambda$ on the rest for the maximum, the reverse for the minimum. One sort and cumulative sums give all candidates. The ATT bounds are $\bar Y_T - \hat\nu^{+}$ and $\bar Y_T - \hat\nu^{-}$.
2. **Interval.** In each replicate of C6, recompute both ATT bounds. $\text{CI}_\Lambda$ runs from the 2.5% quantile of the lower bounds to the 97.5% quantile of the upper bounds.
3. **Summaries.** Report bounds and $\text{CI}_\Lambda$ for $\Lambda \in \{1, 1.25, 1.5, 2, 3\}$. Find $\Lambda^*$ by bisection over the shared replicates. After unblinding, find $\Lambda_b$ from the point bounds.
4. **Informal calibration.** Report the distribution of $r_j$ over $K$ and, for each $\Lambda$ in the grid, the share of $r_j$ inside $[\Lambda^{-1}, \Lambda]$. If both odds models were right, $r$ would be the $h$ that 1975 earnings would have had as the unmeasured factor.
5. **Optional: omitted-variable bias.** For the coefficient on $A$ in least squares of $Y$ on $A$ and $\phi$ over $T \cup K$: the robustness value, and the adjusted coefficient for a confounder $k$ times as strong as the 1975 earnings terms taken as a group.

This applies Zhao, Small and Bhattacharya (2019). The mapping: comparison men are the paper's respondents, treated men its non-respondents, and $Y(0)$ the response. The paper's own treatment of the ATT gives the same multiplicative box on odds weights, and its threshold result gives the same solution.

**Assumptions and limitations.**

1. The bounds are valid but not sharp. $h(x, \cdot)$ is a density ratio, so $E_0[h \mid X = x] = 1$ for every $x$. The program drops that constraint. Sharp bounds (Dorn and Guo 2023) were not computed.
2. $\Lambda$ is relative to the best logistic fit on $\phi$, not to the true odds. So $\Lambda$ absorbs misspecification of the logistic model together with unmeasured confounding. A $\Lambda^*$ near 1 can come from a misspecified basis alone.
3. Coverage of $\text{CI}_\Lambda$ rests on the paper's theorem plus two steps the paper does not prove: resampling within groups at fixed sizes, and conditioning on $R$.
4. The calibration is informal. An unmeasured factor need not relate to the other covariates as 1975 earnings do. The mean of $r_j$ is 1.19 where correct models would give 1 (*estimate*).
5. $\Lambda_b$ uses point bounds with no sampling interval.
6. The analysis covers A2 only. The calibration arm is outside the theorem as stated. No sensitivity analysis was built for A6's parallel-trends assumption.
7. The omitted-variable-bias target is a regression coefficient. It equals the ATT only under unconfoundedness given $\phi$, an effect on the treated that does not vary with $\phi$, and linearity of either $E[Y(0) \mid \phi]$ or $E[A \mid \phi]$. The grouped-covariate bound is an adaptation of the paper's single-covariate bound.

**Evaluation criteria.** At $\Lambda = 1$ the bounds equal the primary estimate. Bounds widen and intervals nest in $\Lambda$. After unblinding, $\Lambda_b$ is set beside $\Lambda^*$: was the departure needed to explain the realized bias smaller than the departure needed to overturn the sign?

**Questions.** Q17, Q18, Q19.

### C10. Simulation validation with predictions

**Problem formulation.** Before real outcomes are seen, check that each arm behaves as derived under chosen processes, and record whether the analyst could say in advance which is which.

**Procedure.**

- **Frame.** The 16,437 real covariate rows (445 NSW, 15,992 CPS-SSA-1). In each replication, membership and potential outcomes are drawn anew. Membership has probability $\operatorname{expit}(\alpha + \eta_i)$, with $\alpha$ solved so that the expected number of members is 445. A member's recorded outcome is $Y(1)$; a non-member's is $Y(0)$. The effect is $\tau(X) = 1.0 + 1.0\,\text{(no degree)} + 0.5\,\text{(Black)} - 0.03\,E_{74}$ in \$1,000s, so the effect on members (about 2.0) differs from the average over all rows (about 0.95). Truth is the mean of $Y(1) - Y(0)$ over the replication's members.
- **No trimming** is applied inside the simulation.
- **Scenarios.**

| Scenario | $Y(0)$ | Membership log-odds |
|---|---|---|
| (a) | Linear in $\phi$, normal error with SD 5 | Linear in $\phi$ |
| (b) | Hurdle: probit for $Y(0) > 0$, log-normal amount, both in square roots of pre-program earnings | As (a) |
| (c) | As (a) | (a) plus two interactions outside $\phi$ |
| (d) | Linear in $\log(1 + E)$ terms and an age-by-education product | The same kind of terms; both mildly outside $\phi$ |
| (e) | (a) plus $2.0\,U$, $U \sim N(0, 1)$ | (a) plus $1.0\,U$ |
| (f) | As (a), with non-members' recorded outcome capped at 26.2 | As (a) |
| (g) | As (a) on unshocked covariates | (a) plus 0.5 per \$1,000 of a transitory exponential shock (mean 2.0) that lowers recorded $E_{75}$ and is absent by 1978 |

- **Runs.** 1,000 replications per scenario for A0 to A4 and A6. A5 runs on (a) and (b) only, 200 replications, with shorter chains. Reported: bias, standard deviation, coverage of the 95% interval, and Monte Carlo standard errors.
- **Predictions.** Before the runs, the analyst wrote, for each arm and scenario, "approximately unbiased", "biased up", "biased down" or "biased, direction uncertain", and for the real data: the sign of the unadjusted bias, the sign of the placebo, and the least-trusted arm.
- **Scoring.** With bias $\hat\beta_{\text{sim}}$, its Monte Carlo standard error $s$ and mean truth $\bar\tau$: "approximately unbiased" is a hit when $|\hat\beta_{\text{sim}}| \le \max(3s, 0.10\,\bar\tau)$. "Biased" is a hit when $|\hat\beta_{\text{sim}}| > 3s$, with the stated sign if one was given. The rule was set after the simulation ran. A first draft used one bound for both kinds of claim. The analyst chose the two-tier form after seeing that a single wider bound turned three "biased" rows from hit to miss.

**Assumptions and limitations.**

1. The scenario coefficients are design choices, not fitted values. Results describe these processes only.
2. Without trimming, the simulation does not test C2 or the interaction of trimming with the arms.
3. Coverage in the loop is for the cheaper interval (C6, limitation 4), not the resampling interval used on real data.
4. The scoring thresholds were set after the predictions and after the simulation results were visible. The "biased" tier counts any bias beyond Monte Carlo error, however small.
5. In scenario (a), A6 is biased upward by construction: $Y(0)$ depends on $E_{75}$ with coefficient 0.5, so parallel trends fails there. The analyst ruled this a property of the scenario, not an arm failure. So no scenario shows A6 working where the levels arms fail.
6. The simulation shows only that each arm behaved as derived under seven chosen processes. It cannot show that an arm is right on the real data.
6. The verdict rules of C7 were not run inside the simulation. Their error rates are not measured.

**Evaluation criteria.** An arm that fails scenario (a) is fixed before the freeze. On record: 49 scored rows, 40 hits, 4 misses, 5 not scored. The misses: A2 in (d), and A2, A3, A4 in (f), where the analyst predicted bias and none appeared. The weighting arms had bias under 0.08 (\$1,000s) in (a) to (d) and (f), about 1.8 in (e) and about 0.3 in (g). A6's bias ran from 0.13 to 0.40 outside (e) and (g), 2.07 in (e) and 0.72 in (g).

**Questions.** Q20, Q21.

### C11. Transfer and sample-definition checks

**Problem formulation.** Does a design tuned on one comparison sample transfer to another? Does the answer move with the definition of the NSW sample?

**Procedure.**

- **PSID-1.** The frozen pipeline with only $c$ changed to 0.8. Run after the CPS-SSA-1 benchmark was opened, so not blinded. Its regions hold different NSW men, so its benchmark describes a different population.
- **LaLonde's full male sample** (*exploratory*; 297 treated, 425 controls; no 1974 earnings). The 1974 terms leave every basis and the trimming covariates. Only A2 and A6 run. No placebo is possible.

**Assumptions and limitations.**

1. Neither check is blinded.
2. Results across regions are set side by side and never subtracted. So "transfer" is judged by whether verdicts and diagnostics repeat, not by a formal test.
3. The full-sample run changes two things at once: the sample and the covariate set.
4. The record supports "agreement on the Dehejia–Wahba subsample is fragile". It does not support "the change design is more reliable".

**Evaluation criteria.** Verdicts and diagnostics on each sample. See "Results on record".

**Questions.** Q22.

## Results on record

Context for the reviewer. All values are *estimate*s; $\delta$ and $\delta_P$ are *assumption*s. Each row belongs to its own region.

| Quantity | CPS-SSA-1, $R$ (154 treated) | PSID-1 (64 treated) | Full male sample with CPS-SSA-1 (267 treated), *exploratory* |
|---|---|---|---|
| Benchmark $\hat\tau^{\text{exp}}$, 95% interval | \$2,037 [\$593, \$3,624] | \$128 [−\$2,014, \$2,353] | \$1,004 [\$5, \$2,070] |
| A2 effect estimate, 95% interval | \$1,925 [\$371, \$3,553] | −\$848 [−\$3,248, \$1,391] | −\$421 [−\$1,531, \$702] |
| A2 $\hat b$, 95% interval | −\$112 [−\$1,259, \$1,050] | −\$976 [−\$3,560, \$1,382] | −\$1,425 [−\$2,320, −\$459] |
| A2 verdict | agrees within $\delta$ | agrees within $\delta$ | inconsistent, and agrees within $\delta$ |
| A6 $\hat b$, 95% interval | \$193 [−\$900, \$1,305] | \$266 [−\$1,794, \$2,324] | −\$438 [−\$1,396, \$535] |
| A6 verdict | agrees within $\delta$ | agrees within $\delta$ | agrees within $\delta$ |
| Placebo contrast, 90% interval | −\$1,379 [−\$2,166, −\$687], inconclusive | −\$2,762 [−\$3,918, −\$1,585], verdict withheld | not possible |
| Experimental placebo contrast | \$228 | −\$388 | — |
| Pre-trend contrast, 90% interval | −\$465 [−\$1,074, \$159] | −\$2,008 [−\$3,228, −\$819] | — |
| $\Lambda^*$ | 1.075 | 1 | — |
| $\Lambda_b$ | 1.023 | 1.174 | — |
| A2 Kish effective sample size | 156 of 3,979 | 51 of 857 | — |

Other arms' $\hat b$ on $R$: A0 −\$4,016; A1 −\$737; A3 −\$383; A4 −\$372; A5 −\$1,488 (posterior interval excludes zero; the two-part model was selected by the switch rule). At $\Lambda = 1.25$, $\text{CI}_\Lambda$ on $R$ is [−\$813, \$4,591]. About half of the $r_j$ fall outside $[1/1.25, 1.25]$.

The agreement on CPS-SSA-1 carries a warning from Imbens and Xu (2025): this sample is an outlier in how well it recovers the benchmark.

The blinded statement, written before the benchmark was opened, said that the evidence suggests NSW raised 1978 earnings, and expressed limited confidence in that causal conclusion, citing the placebo and $\Lambda^*$.

## Open questions for the reviewer

**Protocol (C1)**

1. Is a blinded written statement, set beside the benchmark claim by claim, a defensible way to score an analyst's confidence? What would a sharper instrument be: elicited probabilities, a pre-stated interval for $b$, a scoring rule?
2. For data this well known, what does a design freeze buy? Is there a published standard for within-study comparisons (design replication) that this protocol falls short of or duplicates?

**Region (C2)**

3. Is a threshold on $P(S = 1 \mid X)$ in the pooled sample a sound overlap rule when the two samples' sizes are arbitrary? Would a rule on the density ratio, on the posterior uncertainty of the conditional effect (as in Hill and Su 2013), or on effective sample size be better founded?
4. The rule drops an NSW man when the posterior median of $e_i$ reaches $c$. Is there a principled choice of $q$, or of a rule that uses the whole posterior?
5. All intervals condition on $R$. What is the current best practice for carrying trimming uncertainty into the interval, and how much does ignoring it matter with a sample-defined region of this size?

**Levels arms (C3)**

6. A2 has a Kish effective sample size of 156 from 3,979 men. Is maximum-likelihood odds weighting a defensible primary arm here, against calibration, overlap-type weights with a changed estimand, or a targeted or cross-fitted augmented estimator?
7. The basis $\phi$ is fixed and low-dimensional, while trimming uses a flexible model. Is that split coherent? Would flexible nuisance models with cross-fitting change what the benchmark comparison can show?
8. Is the predictive-check switch between two outcome models (A5) sound, given that the check uses the outcome data and the interval ignores the switch?

**Change design (C4)**

9. Is A6, with odds weights on a basis without 1975 earnings and a region built with them, a fair implementation of conditional difference-in-differences? What do current doubly robust difference-in-differences estimators add here?
10. The two designs' $\hat b$ fell on sides consistent with stable unmeasured disadvantage plus an upward push on the change design, with both intervals containing zero. Is there a formal way to combine two designs with different assumptions, such as bracketing, rather than reading them side by side?

**Benchmark and inference (C5, C6)**

11. Is the unadjusted difference in means the right benchmark when the retained experimental arms show a chance imbalance? Would a covariate-adjusted benchmark keep the cancellation of treated outcomes that $\hat b$ relies on?
12. Are percentile intervals from within-group resampling, with nuisance models refit, adequate for normalized odds weights at this effective sample size? Which alternative would the literature recommend?
13. Is withholding a verdict when more than 1% of replicates fail a sound rule, and is there a better treatment of failed replicates?

**Verdicts (C7)**

14. Is an equivalence test on $\hat b$ with a cost-based margin the right way to say "the method recovered the benchmark"? How have within-study comparisons set such margins? The margin here let an estimate \$976 from its benchmark "agree".
15. The placebo rule returned "inconclusive" for a contrast whose 95% interval excludes zero. Should the rule have a detection branch, and should the placebo margin be tied to the outcome margin?

**Diagnostics (C8)**

16. The placebo drops the strongest covariate and so tests a weaker adjustment set than the analysis uses. What should a failed or inconclusive placebo of this kind change in the analyst's conclusion? Are there better negative-control designs for these data?

**Sensitivity (C9)**

17. Is the adaptation of the marginal sensitivity model to ATT odds weights with two separately sampled groups, and its percentile-bootstrap interval, correct as described? Does the stratified resampling break the paper's coverage argument?
18. How much would sharp bounds change $\Lambda^*$ and $\Lambda_b$ here? Is $\Lambda^* = 1.075$ a fair summary, given that $\Lambda$ also absorbs misspecification of the logistic model?
19. Is the ratio $r_j$ a reasonable calibration of $\Lambda$? What calibration would the current literature use?

**Simulation (C10)**

20. The simulation does not trim, uses a cheaper interval than the real analysis, and never runs the verdict rules. Which of these gaps most weakens the claim that each arm behaved as derived under seven chosen processes?
21. Is scoring directional predictions against thresholds set after the predictions a meaningful record? What would a proper pre-registered scoring rule look like?

**Transfer (C11) and the whole**

22. On the full male sample the primary arm missed its benchmark while the change design did not. On the subsample both agreed. What does the within-study-comparison literature say this pattern supports, and what further analysis would separate the roles of the second year of earnings history and of the subsample rule?
23. What does this design ignore that the last decade of work on the NSW data, and on within-study comparisons in general, treats as standard?
