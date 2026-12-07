# NSW benchmark project: design

**Status.** COMPLETE (2026-12-07): gates G0 to G5 are signed off, and the comparison with Imbens and Xu (line 362) is in `reports/nsw/REPORT.md`. Kept at this path and unchanged below this line, because the report and the results files cite it by path and line number. Version 1, 2026-12-05. Approved by Lowell, 2026-12-05. Lowell amends it freely until gate G1. After gate G3, changes go in the deviations log (`reports/nsw/DEVIATIONS.md`).

**Next step after approval.** `writing-plans`, in a fresh session, against this file. Section 11 holds the questions that only Lowell can answer. Settle them before the plan is written.

**What the plan covers.** Two plans, split at the G3 freeze (Lowell, 2026-12-05): the first covers G0 to G3; the second, written after the freeze, covers G4 and G5. Together they cover all the build work: data, loader, estimators, simulator, diagnostics, sensitivity analysis, first drafts of the memo and report, and the README. Claude does it. The plan also holds Lowell's tasks as explicit checkpoints: the decisions at each gate, the predictions, the blinded statement and his sign-off (section 4).

**Self-contained.** This project stands alone. A builder needs no file other than this one.

**Labels.** Every number or fact is one of: *closed form*, *simulated truth*, *estimate*, *assumption*. A fact marked *confirm* came from a secondary copy, a tool summary or memory. Checking it is an audit task (section 6.4).

---

## 1. Intent and why

**The question the project answers.** Without the experiment, would adjustment for observed covariates have given the right answer about a job-training program? And would the analyst have known whether to believe it?

**Why this problem.** A randomized answer exists. The project can therefore score its own non-experimental answer, and score the analyst's confidence in that answer. Few problems offer this check.

**What the project shows, in order of importance.**

1. A design frozen before any outcome is seen.
2. A bias estimand with its own interval. "Agrees with the benchmark" becomes a test, not an impression.
3. A blinded statement, written before the benchmark is opened, of what an analyst without the experiment would conclude.
4. Comparisons only between quantities with the same target population.
5. The link between survey calibration and causal weighting. This is where Lowell's background in survey and labor statistics meets the new causal content.

## 2. Goals, non-goals, anti-goals

**Goals.**

- G-1. Answer the question in section 1 for the CPS-SSA-1 comparison sample, with a verdict on the bias and its interval.
- G-2. Show that each estimator works where its assumptions hold and fails where they do not, by simulation with known truth, before real outcomes are seen.
- G-3. Record predictions before each result and score them afterwards.
- G-4. Run the frozen pipeline on PSID-1 to test whether a design tuned on one comparison sample transfers to another.
- G-5. Produce a reproducible record: commands, seeds, package versions and data digests from actual runs.
- G-6. Score a second design with a **different** identifying assumption (conditional difference-in-differences, arm A6) against the same benchmark, so that agreement or disagreement between designs carries evidence.

**Non-goals.**

- The effect of NSW on the comparison populations. Positivity fails for them by construction, and the question has no policy meaning.
- Beating Imbens and Xu, or reproducing their numbers before gate G5.
- The Smith–Todd early-assignment subsample (108 treated men). It needs each man's assignment month, and the public files do not record it.
- Survey-design-based inference for the CPS and PSID. The files carry no design information.
- Effect heterogeneity, matching, flexible nuisance models and LaLonde's 722-man sample. These are stretch items (section 10).

**Anti-goals.** The project fails, even if every estimator runs, if any of these happens:

- An outcome column is seen before the design freeze, or the benchmark is seen before the blinded statement is committed.
- Two numbers with different target populations are compared, for example an estimate on the trimmed region R against a benchmark on all 445 men.
- Agreement between estimators is presented as evidence for the identifying assumption. All arms rest on the same assumption.
- A passed placebo or good balance is presented as proof that the design is valid.
- The design is changed after G3 without the change being logged and the result labeled exploratory.
- The README or report misstates who did the work. The credit line in section 4 must appear.

A supported verdict of "insufficient evidence" is a success.

## 3. Current state

- Nothing for this project is built. No data are downloaded, and no project code has been written or run.
- The repository is `~/Projects/nsw-causal/`, under git with a GitHub remote. It holds `specs/` and a `uv init` stub: package `src/nsw_causal/`, Python pinned to 3.13, no dependencies and no lock file yet. G0 adds the dependencies in section 4.
- Lowell's stated background is probability, regression, inference, Bayesian and hierarchical modeling, machine learning, and long experience with labor statistics.
## 4. Constraints

**Time.** Full scope, built by Claude and directed by Lowell, by the deadline of Monday 7 December 2026 (moved from Sunday 6 December by Lowell, 2026-12-05). If the work runs behind, cut in this order: simulation scenarios (d) and (f), the second A5 model, the PSID-1 run, the optional sensitivity analysis, then A6 with scenario (g). Never cut D1 to D3, the freeze, the predictions, the blinded statement or the bias estimand.

**Division of labor** (Lowell, 2026-12-05). Claude builds; Lowell directs and owns the judgment calls.

- **Claude:** all code and tests, the simulation runs, the diagnostics, first drafts of `DATA_AUDIT.md`, `DESIGN_MEMO.md` (including D1 to D6), `REPORT.md`, the one-page brief and the README. Claude comments before editing any file Lowell has written, and keeps the original.
- **Lowell:** every design decision (most are already in this spec); review and sign-off at the end of each gate before the next starts; the predictions in the memo, written before the simulation runs; the blinded statement, written before the benchmark is opened. Claude does not draft the predictions or the blinded statement: they record what Lowell expected and believed, and are worthless if anyone else writes them.
- **Blinding binds Claude too.** As the builder, Claude follows section 8.3 and the G0 rules: no `re78` before the freeze, no experimental-control `re78` before the blinded statement is committed. Claude does not look at Imbens and Xu's results or tutorial chapter 2 numbers before G5.
- **Credit.** The README says, near the top: "Designed and directed by Lowell Mason; implemented with Claude Code. Design decisions, predictions and the blinded statement are Lowell's own." The report repeats it.

**Software.** Target versions. G0 locks them in `uv.lock` and runs the tests on macOS: Python 3.13, jax 0.12.1, numpyro 0.22.0, polars 2.1.0, arviz 1.3.0, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2.

- Polars 2.x runs lazy queries on the streaming engine. Row order after `group_by`, joins and `unpivot` is not guaranteed. Sort explicitly.
- NumPyro code uses `jax.random.key`, not legacy `PRNGKey`.
- ArviZ 1.x has a different API from 0.x. Read its documentation before writing A5.
- BART library: `bartz` (Lowell, 2026-12-05), BART in JAX, MIT-licensed, version 0.15.0 of 3 December 2026. Fallback: `stochtree`, if the G0 check fails. Checked on 2026-12-05 from PyPI, GitHub and the source on `main`, not by running it:
  - `mc_gbart(..., type='pbart')` fits probit BART. `prob_train` holds posterior draws of each man's membership probability (`ndpost × n`), and `prob_train_mean` their mean. `mc_cores` sets the number of chains, and `seed` the seed.
  - It requires Python ≥3.11 and `jax>=0.8.1`, with no upper bound, so it should install with the versions above. Not yet tested.
  - `mc_gbart` refuses to run with `jax_enable_x64` on (`@forbid_x64`). Fit BART in a step that leaves x64 off.
  - `prob_train` merges all chains into one draw axis. Per-man R-hat would need the lower-level `Bart` object, which was not checked. The second-seed refit (7.2 step 4) covers stability.
  - The default `ntree` for `pbart` is 50. Pin the version in `uv.lock`: releases are roughly monthly.
- Style: ruff, two-space indentation, single quotes, Polars method-style expressions (`.eq()`, `.sub()`), lazy queries where natural. Notebooks are percent-format `.py` scripts.

**Network.** On 2026-12-05 the analysis tools on Lowell's computer ran in a VM with no network access in cells. Download the data from his own shell or from a workspace that can reach `users.nber.org`. Whether code can reach that host is not yet tested.

**Bayesian reporting rule.** A5 lists its causal assumptions, likelihood, prior and estimand separately. It says which conclusions the data inform and which rest on assumptions or the prior. Sampler diagnostics and predictive checks are checks of computation and fit, not evidence about identification.

## 5. Approaches

### 5.1 Design approaches within NSW (decided by Lowell, 2026-12-05)

Claude proposed these options. Lowell decided all three on 2026-12-05. He may still amend them before G1.

**Sample: Dehejia–Wahba subsample (proposed) or LaLonde's full male sample.**

- DW (185 treated, 260 controls) has two years of pre-program earnings, which the adjustment set needs. Its selection rule is irregular (section 6.2), and results are known to move with the sample definition.
- LaLonde (297, 425) has a cleaner selection rule but only one year of pre-program earnings.
- Decided: DW as primary, because the design needs two years of earnings history. LaLonde's sample is a stretch item, and the sample-definition sensitivity is stated as a limitation.

**Membership model for trimming: probit BART (decided by Lowell, 2026-12-05).** Three options were weighed:

- *Logistic on $\phi$.* Transparent, and matches the basis used by A1 to A3. It finds only the lack of overlap that $\phi$ can express.
- *Random forest* (Imbens and Xu). Catches non-linear lack of overlap. Its scores are vote shares, poorly calibrated near 0 and 1, which is where the trimming cut sits. It is also their route, so it adds less of Lowell's own.
- *Probit BART* (picked). Flexible like a forest, but its scores are posterior probabilities on a true probability scale, so a cut at 0.9 means what it says. Each man's score has a posterior, which supports an overlap rule that accounts for uncertainty (Hill and Su 2013). Trimming uses no outcomes, so flexibility here cannot overfit toward a result.

Costs: an extra library, `bartz` (section 4), one MCMC fit per region, and thresholds that do not transfer from Imbens and Xu's forest scores. A2's weights stay logistic on $\phi$ (7.4). The logistic trimming region is reported beside the BART region as a design-stage comparison.

**Second design: conditional difference-in-differences (decided by Lowell, 2026-12-05).** Arms A0 to A5 share one identifying assumption, so their agreement proves nothing. A6 (7.4) rests on a different one: conditional parallel trends. It removes stable differences between the samples, such as level differences in how earnings are measured and lasting local-market gaps. It is exposed to a transitory dip in pre-program earnings: NSW screened on recent unemployment, so A6 is expected to be biased **upward** if the dip is real, while the levels arms are expected to be biased downward. A6 gets its own verdict. See `reports/nsw/causal-design.md`, §5.

**Primary estimator: a weighting arm (decided by Lowell, 2026-12-05).** Section 7 gives seven arms. The primary arm is A2 or A3, the arm the sensitivity analysis uses. Lowell names which one in the memo, so the primary estimate and its sensitivity bounds share one estimator.

## 6. Question, estimands and data

### 6.1 Question

| Element | Here |
|---|---|
| Unit | A man in the research sample of the National Supported Work (NSW) demonstration |
| Population | The 445 men of the Dehejia–Wahba subsample of LaLonde's male sample (rules in 6.2) |
| Intervention | Assignment to NSW: a guaranteed job in a supervised work crew for 9 to 18 months, with counseling. NSW ran at ten sites under MDRC |
| Comparison | No NSW offer. The experimental controls were eligible applicants turned away by lottery. The comparison samples are men from national surveys who never applied. The design memo says what "no NSW" means for each |
| Outcome | Earnings in calendar 1978, in 1982 dollars (`re78`) |
| Timing | Demographics at baseline. Two years of earnings before entry. Program during 1976 and 1977. Outcome in 1978. Pre-program earnings for NSW men are measured relative to each man's assignment date, not by calendar year (6.2) |

### 6.2 Data

**Source.** Dehejia's NSW data pages (`https://users.nber.org/~rdehejia/nswdata.html` and `.../data/.nswdata3.html`). Files sit under `https://users.nber.org/~rdehejia/data/`. The pages show the file names in upper case. Check that the lower-case URLs resolve.

| File | Rows | Role |
|---|---|---|
| `nswre74_treated.txt` | 185 | NSW treatment arm |
| `nswre74_control.txt` | 260 | NSW control arm. Used for the benchmark only |
| `cps_controls.txt` | 15,992 | CPS-SSA-1 comparison sample: primary |
| `psid_controls.txt` | 2,490 | PSID-1 comparison sample: replication |

The row counts were confirmed on 2026-12-05 by a download and line count. One earlier tool summary gave the control arm as 280. The data page and the count say 260.

**Columns**, left to right, no header row (confirmed): treatment indicator (0 in every comparison file), age, education, Black, Hispanic, married, nodegree, RE74, RE75, RE78. Derived: `u74` and `u75`, equal to 1 when that year's earnings are zero.

**Storage.** Raw files stay unchanged in `data/raw/nsw/`, with SHA-256 digests recorded at download. Derived tables go to `data/processed/nsw/`. The Stata copies in the Imbens–Xu repository (`https://github.com/xuyiqing/lalonde`) are a cross-check only.

**Known facts, with status.**

- *Confirmed.* Earnings are in 1982 dollars (LaLonde Table 3 notes; DW 2002 variable definitions). The data page does not state units.
- *Confirmed.* LaLonde's male sample excludes men who were in Supported Work in January 1978 or who entered before January 1976. It has 297 treated and 425 controls. DW describe it as men assigned between January 1976 and July 1977.
- *Confirm.* DW's selection rule is asymmetric. DW keep a man with non-zero "1974" earnings only if he was randomized in January to April 1976. Men with zero "1974" earnings are handled differently. Source: Calonico and Smith (2015), summarizing Smith and Todd (2005). Smith and Todd was not read directly.
- *Confirm.* "RE74" for NSW men is earnings in months 13 to 24 before random assignment, not calendar 1974. For men assigned in January to April 1976 the two periods nearly coincide. Same source and caveat as above. How RE75 aligns with assignment is **not** established.
- *Confirmed.* CPS-SSA-1 matches the March 1976 CPS to Social Security earnings records. It keeps men under 55 in the labor force in March 1976 with nominal individual income under \$20,000 and household income under \$30,000. Earnings are capped at the Social Security maximum. LaLonde reports that 21% of **all men in the CPS-SSA file** were at the maximum in 1976. The share in CPS-SSA-1 is unknown.
- *Confirmed.* PSID-1 is male household heads in the panel continuously from 1975 to 1978, under 55, and not retired in 1975. LaLonde reports 2,493 men. The DW file has 2,490. The cause of the gap is unknown.
- NSW earnings came from MDRC interviews, converted by LaLonde from months since baseline to calendar years. PSID is a household panel survey. So the three sources measure earnings differently, in the outcome **and** in the covariates.
- The comparison samples are national. NSW ran at ten sites.
- The public files do not record a man's target group (former addict, former offender, school dropout, AFDC), site or assignment month.

### 6.3 Estimands

$S = 1$ marks membership of the NSW sample and $S = 0$ a comparison sample. $A = 1$ marks assignment to the NSW treatment arm. Within $S = 1$, $A$ was randomized. Within $S = 0$, $A = 0$ for everyone.

- **Primary.** $\tau_R = E[Y(1) - Y(0) \mid S = 1, X \in R]$: the average effect of assignment on 1978 earnings for NSW men whose covariates fall in the retained region $R$ (section 7.2). It is the experimental ATE on $R$ and also the ATT of the observational comparison on $R$. D2 shows why these coincide.
- **Bias.** $b$: the limit of a non-experimental estimator minus $\tau_R$. This is what the benchmark comparison measures (D3).
- **Placebo.** The same contrast with 1975 earnings as the outcome. Its true value is zero if RE75 is entirely pre-assignment for every NSW man. That depends on audit question 2. The placebo has its own region $R_P$, built without the RE75 terms (7.2). Decided by Lowell, 2026-12-05.
- **Not targeted.** The effect of NSW on the comparison populations (section 2).

**Same-population rule.** Trimming changes the population. Within each contrast, the estimate, the benchmark and the bias use the same region. The report says who was dropped from each region.

### 6.4 Audit questions (gate G0)

Answers go in `reports/nsw/DATA_AUDIT.md`.

**Blinding at G0** (my call). The published full-sample figures are already public, so reproducing them reveals nothing new. Region-$R$ results stay blinded. G0 therefore works under these rules:

- Covariate checks (counts, columns, covariate means in DW's Table 1, zeros in RE74 and RE75) use the loader, which withholds `re78`.
- The published `re78` figures are reproduced by one script, `scripts/nsw_g0_reproduce.py`. It reads the raw files and prints only pass or fail against each published number, to the nearest dollar. It prints no other statistic of `re78`.
- Zero counts and the ceiling check for RE78 move to G3, after the freeze.
- The lock is an honor system with an audit trail. The loader refuses `re78` until `DESIGN_FREEZE.md` exists, and refuses the experimental controls' `re78` until `BLINDED_STATEMENT.md` exists and is committed in git. Each loader call that returns outcomes appends a line to `reports/nsw/ACCESS_LOG.md`. The raw files stay readable. The report states this.

1. Do the row counts, column order and the covariate means in DW's Table 1 reproduce? Do the published figures reproduce, by the pass/fail script above: experimental \$1,794 (SE 633); unadjusted CPS-1 −\$8,498; unadjusted PSID-1 −\$15,205? Sources disagree on the CPS-1 unadjusted SE: 583 in one reading of DW, 712 in the reference list. Find which table each comes from. Note the PSID-1 count gap (2,493 against 2,490).
2. What exactly are RE74 and RE75 for NSW men, relative to each man's assignment month? Read Smith and Todd (2005) section on the data and Dehejia's reply. The secondary finding above says RE74 is months 13 to 24 before assignment. Confirm it, and settle RE75. State what this means for the placebo's "true value is zero" and for the covariate comparison with calendar-year CPS and PSID earnings.
3. How many zeros do RE74 and RE75 have in each sample? Is the Social Security ceiling visible in the CPS RE74 and RE75 columns? (The same questions for RE78 wait until G3.)
4. Within the 445, are the arms balanced? Run a permutation test of joint covariate balance. What does the result say about treating the DW subsample as a valid experiment, given its asymmetric selection rule?
5. What does LaLonde say about who is missing from his male sample, and could that differ by arm?
6. Check the cost per trainee that LaLonde reports for the non-AFDC groups (recalled as about \$6,800, *confirm*), and its dollar year. It anchors the margin δ (section 8.2).
7. Install `bartz` with the versions in section 4. Check that `mc_gbart(type='pbart')` fits about 16,400 rows within a few minutes on CPU, which input type `y_train` accepts, and the public import path. If any check fails, switch to `stochtree` and say why. Record the result in `DATA_AUDIT.md`.

**Checkpoint between G0 and G1** (my call). If audit question 2 finds that RE75 includes months after assignment for some NSW men, Lowell decides before writing the memo. Default rule: RE75, RE75² and `u75` leave the basis $\phi$. The placebo outcome becomes RE74, with its own region built without the RE74 terms. The odds-ratio calibration in section 9 uses the RE74 terms instead. If RE74 also includes post-assignment months, no earnings-history placebo is possible: say so, and drop the placebo verdict. If RE75 is partly post-assignment, A6 is dropped too: its baseline would contain program months. Every change is logged.

## 7. Design

### 7.1 Design memo (gate G1)

`reports/nsw/DESIGN_MEMO.md` contains:

1. **A causal diagram** with at least: $S$, $A$, covariates grouped as demographics and earnings history, unmeasured eligibility traits (target group, motivation, health), the local labor market, true 1978 earnings, and measured 1978 earnings with its data source. Also: the comparison-sample inclusion rules (CPS-SSA-1: labor force in March 1976 and income caps; PSID-1: panel continuity to 1978), DW's subsample rule on the NSW side, and whether 1978 earnings were observed. `reports/nsw/causal-design.md` has a draft diagram. State the subject-matter claim behind each missing arrow. Justify the adjustment set by structure and timing.
2. **A threat table**: mechanism, direction of bias where it can be signed, and which design element or check speaks to it. At minimum:
   - unmeasured selection into NSW;
   - transitory low earnings before entry (NSW screened on recent unemployment; LaLonde details the rule only for the AFDC group);
   - local labor markets;
   - earnings measured differently by source, in the outcome;
   - **pre-program earnings measured on different clocks**: months before assignment for NSW men, calendar years for CPS and PSID men;
   - the Social Security ceiling in CPS earnings;
   - overlap, separating structural from chance violations;
   - what comparison men received instead;
   - interference;
   - attrition from the experimental sample;
   - DW's asymmetric sample rule;
   - comparison-sample selection: CPS-SSA-1 keeps men in the labor force in March 1976, below income caps, and PSID-1 needs panel continuity to 1978. If those depend on unmeasured traits or local markets, selection changes the comparison men's Y(0) given X;
   - outcome observation: NSW men without complete 1978 earnings were excluded. If that depends on arm and earnings, the benchmark itself is biased.
3. **The derivations** in section 7.3.
4. **Pre-specified choices**: the primary arm, the margin δ (section 8.2), priors for A5 with a prior predictive check, and any change to the defaults in 7.2.
5. **Predictions**, written before any estimator runs. For each simulation scenario: which arms will be biased, and why. For the real data: the sign of the unadjusted bias, whether the placebo will pass, and which arm is least trusted.

### 7.2 Design stage

**Basis** $\phi(X)$, default: intercept, age, age², education, education², Black, Hispanic, married, nodegree, RE74, RE75, RE74², RE75², `u74`, `u75`. Earnings in \$1,000s.

**Retained region $R$.**

1. Fit a probit BART model for $S$ on the raw covariates (age, education, Black, Hispanic, married, nodegree, RE74, RE75, `u74`, `u75`), using all 445 NSW men and the comparison sample. BART needs no squared terms. Using all 445 makes $R$ blind to arm labels (D2). Let $e_i$ be man $i$'s membership probability.
2. Drop NSW man $i$ if $P(e_i \ge c \mid \text{data}) \ge q$. Defaults: $c = 0.9$ (CPS-SSA-1) or $0.8$ (PSID-1), as starting points taken from Imbens and Xu, and $q = 0.5$, so that the rule is a cut on the posterior median. Lowell sets $c$ and $q$ in the memo, with reasons. The retained samples will differ from Imbens and Xu's. Say so in the report.
3. Drop comparison men whose posterior mean $e_i$ is below the smallest posterior mean among retained NSW men. This changes no estimand.
4. Fit once, with recorded seeds and sampler settings. $R$ is then held fixed in every bootstrap replicate (7.4). Refit with a second seed. Report how many men change status between the two fits. If more than a few do, run more MCMC iterations before freezing.

**Placebo region $R_P$** (decided by Lowell, 2026-12-05). Rebuild steps 1 to 4 mechanically with RE75 and `u75` removed from the BART covariates. Imbens and Xu also remove `re75` and `u75` from trimming for their placebo.

**Diagnostics**, all computed without outcomes:

- histograms of posterior-mean membership scores by group, and a profile of who was dropped;
- for each dropped or borderline NSW man, the posterior interval of $e_i$;
- calibration of the BART scores: observed share of NSW men within bins of posterior-mean score. The base rate is low, about 445 in 16,400, so check the upper bins in particular;
- the logistic-on-$\phi$ region beside the BART region: who each model drops, and why they differ;
- Kish effective sample size and largest weight share for each weighting arm;
- for A1, the share and total mass of negative implied weights;
- standardized differences on the basis and on functions outside it (interactions, earnings terciles). Balance on the basis is guaranteed for A1 and A3 and shows nothing.

The basis, $c$, $q$ and the membership model may be revised at this stage, with each revision logged. They freeze at G3.

### 7.3 Identification: what to derive

Half a page each at most. Name the assumption or probability rule behind every equality.

- **D1.** Assume consistency, $E[Y(0) \mid X, S = 1] = E[Y(0) \mid X, S = 0]$, and $P(S = 1 \mid X) < 1$ on the NSW support. Express $E[Y(0) \mid S = 1]$ as (a) a standardization functional and (b) a weighted mean of comparison outcomes. Say which halves of exchangeability and positivity were not needed. Say what the first assumption requires of the earnings measures in the two sources, **for both the outcome and the pre-program covariates**, given that NSW pre-program earnings are on an assignment-relative clock.
- **D2.** Show that the experimental ATE on $R$ and the observational ATT on $R$ are the same parameter. Explain why the trimming rule must be blind to arm labels, and why the membership model for trimming is fit to all 445 NSW men and not only the 185 treated.
- **D3.** Take any estimator of the form: treated mean, minus an estimate of the control mean built from comparison data. Show that estimate minus benchmark does not involve treated outcomes. State what it estimates and under which assumptions its expectation is zero. Draw the consequence for how "agrees with the benchmark" should be tested.
- **D4.** Calibration. Show that weights minimizing Kullback–Leibler divergence from uniform, subject to moment constraints, are an exponential tilt. Show that linear standardization is also a weighting estimator: derive its implied weights on comparison units, and show that they sum to one, balance the basis exactly, and can be negative. Relate both to raking and to the regression (GREG) estimator. State the model under which each is unbiased or consistent.
- **D5.** Show that the augmented estimator's bias is a product of the two nuisance errors, in a setting simple enough to do exactly.
- **D6.** State the assumption under which the placebo contrast is zero, and how it differs from the assumption in D1. Give one data-generating story in which the placebo passes and D1 fails, and one in which the placebo fails and D1 holds.

### 7.4 Estimators

Each arm estimates $E[Y(0) \mid S = 1, X \in R]$ from comparison men, targeting the covariate distribution of retained NSW treated men. The ATT estimate is the retained treated mean minus that.

| Arm | Control-mean estimator |
|---|---|
| A0 | Unweighted comparison mean. Reproduction check on untrimmed data against DW: −\$8,498 (CPS-SSA-1), −\$15,205 (PSID-1) |
| A1 | Linear standardization: least squares of the outcome on $\phi(X)$ among comparison men, predictions averaged over treated men |
| A2 | Odds weighting: comparison men weighted by fitted odds $p/(1-p)$, normalized to sum to one. Logistic model by maximum likelihood, refit on retained treated and comparison men only. This model differs from the trimming model on purpose: trimming must be blind to arm labels, while the ATT weights target the treated men's covariate distribution |
| A3 | Calibration: the D4 weights that match the treated means of $\phi(X)$ exactly |
| A4 | Augmented: A1's averaged prediction plus the A2-weighted mean of comparison residuals |
| A5 | Posterior standardization in NumPyro. Baseline: a normal linear model with A1's mean structure, fit to comparison men. Check predictive fit among comparison men who resemble the treated (share of zeros, upper tail), not across the whole sample. If it fails, one pre-specified alternative: a two-part model for any earnings, and for the amount when positive |

| A6 | Conditional difference-in-differences. Outcome $\Delta Y = $ RE78 − RE75. Comparison men weighted by A2's odds weights, refit on $\phi_D$: the basis without RE75, RE75² and `u75`. Estimate: retained treated mean of $\Delta Y$ minus the weighted comparison mean. Same region $R$, same bootstrap |

One weighting arm (A2 or A3) is named primary in the memo. A0, A1, A4 and A5 are checks on functional form. A0 to A5 rest on the same identifying assumption, so agreement among them is not evidence for it. A6 rests on a different assumption: $E[\Delta Y(0) \mid X, S = 1] = E[\Delta Y(0) \mid X, S = 0]$, with $X$ in $\phi_D$.

**A6 and D3.** A6's estimate minus the benchmark equals the experimental control mean of RE78, minus the treated mean of RE75, minus the weighted comparison mean of $\Delta Y$. Treated 1978 outcomes still cancel. Treated RE75 enters, but it is a pre-program covariate. The memo shows this alongside D3.

**A3 fallback** (my call). If the calibration problem has no solution or the solver does not converge, drop the squared terms one at a time in a pre-stated order (RE75², RE74², education², age²), log each drop, and report it. On PSID-1 this is likely to be needed.

**Inference.**

- Bootstrap: resample inside each of the three groups (retained treated, retained experimental controls, comparison), 2,000 replicates. Refit the nuisance models in each replicate. Hold the retained region fixed. Percentile intervals. Explicit seeds.
- Compute the estimate, the benchmark and $\hat b$ in the same replicate, so that $\hat b$'s interval reflects their joint variation.
- A5: posterior draws combined with a Bayesian bootstrap over treated men. Say which sources of uncertainty the interval includes.
- Intervals treat comparison men as independent draws, because the files carry no survey-design information. Intervals also ignore uncertainty in $R$. Say both in the report.

## 8. Validation and decision rules

### 8.1 Simulation first (gate G2)

Before real outcomes, every arm runs on a simulation shaped like the design frame: real covariate rows, simulated membership, simulated potential outcomes, and effects that vary with $X$ so that the ATT and ATE differ. Truth is computed from the potential outcomes and labeled simulated truth.

| Scenario | Outcome model | Membership model |
|---|---|---|
| (a) | Mean linear in $\phi$ | Log-odds linear in $\phi$ |
| (b) | Mass at zero and curvature in prior earnings | As (a) |
| (c) | As (a) | An interaction outside $\phi$ |
| (d) | Mildly wrong | Mildly wrong |
| (e) | An unmeasured cause of membership and earnings | As (a), plus the unmeasured cause |
| (f), optional | Comparison outcomes recorded with a ceiling | As (a) |
| (g) | A transitory shock lowers RE75 and fully reverts by 1978; earnings otherwise linear in $\phi$ | Membership more likely after a low RE75 shock (NSW's screening on recent unemployment) |

- Report bias, standard deviation, 95% coverage and Monte Carlo error over at least 1,000 replications for A0 to A4 and A6. Every arm runs every scenario. Scenario (g) is where A6 is predicted to fail upward and the levels arms to do comparatively well. A cheaper interval inside the loop is fine if the report says which.
- **A5 in simulation** (my call): MCMC in every replication is too slow. Run A5 on scenarios (a) and (b) only, with 200 replications, fixed sampler settings and reported Monte Carlo error.
- An arm that fails scenario (a) is fixed before G3.
- Score the memo's predictions against the table.

### 8.2 Benchmark and verdicts

**Benchmark** (my call). $\hat\tau_R^{\text{exp}}$ is the retained treated mean minus the unweighted mean of the retained experimental controls. Because assignment was randomized within $R$, chance covariate imbalance adds variance but no bias. That keeps D3 exact: $\hat b$ equals the retained experimental control mean minus the arm's estimated control mean. A regression-adjusted benchmark is reported beside it, as a check only.

**Which estimates get a verdict.** Two designs, two verdict lines: the primary weighting arm (my call), for $\hat b$ and for the placebo, and A6 (Lowell, 2026-12-05), for its own $\hat b$. They answer two different pre-registered questions, one per identifying assumption, so no multiplicity correction is applied. The report says so. A6's diagnostic is a pre-trend check: RE75 − RE74 as the outcome on $R_P$, with weights on $\phi_D$ without the RE74 terms. It gets no verdict: $R_P$'s trimming used RE74, and there is only one pre-period. The other arms are reported with their estimates and intervals, without verdicts, so there is no multiple-testing problem to correct. A5's posterior interval is not on the same footing as the shared bootstrap, so A5 never gets a verdict.

For the primary arm's $\hat b$ and placebo estimate, with intervals from the same bootstrap:

| Verdict | Rule |
|---|---|
| Inconsistent | The 95% interval excludes zero |
| Agrees within δ | The 90% interval lies inside $[-\delta, \delta]$ (two one-sided tests at 5%) |
| Inconclusive | Neither |

Both of the first two can hold: a bias that is detectable and smaller than δ. Report it as that.

Choose δ in the memo from a decision it would matter to, for example relative to LaLonde's cost per trainee (audit question 6). The experimental estimate alone has a standard error above \$600, so tight agreement may be out of reach. "Inconclusive at this sample size" is then the correct verdict.

### 8.3 Order of unblinding

1. **G3: design frozen.** No outcome column has been loaded.
2. **Placebo**, on the placebo region $R_P$. Run it on the experimental arms too. RE75 is a covariate, so its values were visible during design. The placebo is therefore a pre-registered diagnostic, not a blinded test. Say so in the report.
3. **Non-experimental estimates** for 1978 earnings, all arms including A6, and A6's pre-trend check.
4. **Sensitivity analysis** (section 9).
5. **Blinded statement**, `reports/nsw/BLINDED_STATEMENT.md`, 300 words at most, committed before step 6. It says what you would tell a decision-maker about the effect, and how far you would trust it, from steps 1 to 4 alone.
6. **Experimental control outcomes**: benchmark, $\hat b$, verdicts.

A failed placebo does not reopen the design. Any redesign after G3 is reported as exploratory.

**Loader rule.** `nsw_causal.nsw` withholds `re78` until `DESIGN_FREEZE.md` exists, and withholds the experimental controls' `re78` until `BLINDED_STATEMENT.md` is committed. It logs every outcome access (section 6.4, "Blinding at G0").

### 8.4 PSID-1

PSID-1 runs through the frozen pipeline with only its threshold $c$ changed. It tests whether a design tuned on one comparison sample transfers to another. Report its diagnostics even if they are poor.

## 9. Sensitivity

**Required: a marginal sensitivity model** on the primary weighting arm, following Zhao, Small and Bhattacharya (2019), adapted to odds weights for the ATT. Suppose the true odds of NSW membership given $X$ and $Y(0)$ differ from the odds given $X$ alone by at most a factor Λ. For Λ ∈ {1, 1.25, 1.5, 2, 3}, report bounds on the ATT with percentile-bootstrap intervals, and:

- Λ\*: the smallest value at which the interval includes zero;
- after unblinding, Λ_b: the smallest value at which the bounds on the control mean reach the experimental control mean;
- an informal calibration: the distribution across men of the ratio between fitted odds with and without the 1975 earnings terms, so that Λ can be read against "a missing factor as strong as 1975 earnings".

The adaptation to odds weights for the ATT is this project's own. Check it against the paper before relying on it, and show the derivation in the memo. These bounds are valid but can be wider than necessary. Dorn and Guo (2023) give sharp bounds; that is a stretch item, and its published correction must be read first.

**Optional.** The omitted-variable-bias analysis of Cinelli and Hazlett (2020), with 1975 earnings as the benchmark covariate, for comparison with Imbens and Xu's appendix. Its target is a regression coefficient. State the conditions under which that is the ATT.

## 10. Gates and deliverables

| Gate | Deliverable | Hours |
|---|---|---|
| G0 | Data in `data/raw/nsw/` with digests; `DATA_AUDIT.md`; loader that withholds outcomes; tests | 2–3 |
| G1 | `DESIGN_MEMO.md` | 4–6 |
| G2 | Estimators and simulator in `src/nsw_causal/`, tests, simulation table with predictions scored | 7–10 |
| G3 | Design notebook, `DESIGN_FREEZE.md`, tagged commit | 3–4 |
| G4 | Placebo, estimates, sensitivity, `BLINDED_STATEMENT.md` | 3–4 |
| G5 | Benchmark, PSID-1 run, `REPORT.md`, a one-page brief for a non-technical reader, `DEVIATIONS.md`, the public `README.md` with the credit line | 3–5 |

Paths are relative to the repository root. Reports live in `reports/nsw/`, notebooks in `notebooks/nsw_0N_*.py`, the loader in `src/nsw_causal/nsw.py`. Each gate ends with Lowell's review and sign-off. G3's tag and the blinded-statement lock rely on commits merged to `main`.

**Reading before G1:** Ding Ch. 10 to 16 and 20; *What If* Ch. 3, 11 to 13, 15 and 18; *Remix* Ch. 5; Cinelli, Forney and Pearl (2024); LaLonde (1986); Dehejia and Wahba (1999); the framing sections of Imbens and Xu (2025). Before D4: Deville and Särndal (1992), Hainmueller (2012), Zhao and Percival (2017), Chattopadhyay and Zubizarreta (2023). Before 8.3: Rubin (2008).

**Read only after G5**: Imbens and Xu's LDW results and tutorial chapter 2. Then explain any differences from your numbers.

### Done means

1. Page one of the report gives the estimand, the identifying assumptions in plain words, and the benchmark, placebo and sensitivity verdicts with intervals.
2. No comparison mixes populations. The report says who was trimmed from each region.
3. Each arm has a simulation row showing where it works and where it fails, beside the prediction made in advance.
3a. The report sets the primary arm's $\hat b$ beside A6's, says whether they fall on the predicted sides of the benchmark, and what that implies about the dip and about unmeasured stable differences.
4. Agreement with the benchmark is judged on $\hat b$ and its own interval.
5. The report says what balance, model fit, the placebo and agreement among arms cannot establish, and what an analyst without the experiment could have concluded.
6. Deviations are logged with their timing relative to each unblinding step.
7. Commands, seeds, package versions and data digests are recorded from actual runs.

A supported verdict of insufficient evidence meets these criteria.

**Stretch**, in rough order of value: matching; sharp sensitivity bounds; cross-fitted flexible nuisance models; LaLonde's 722-man sample without 1974 earnings; effect heterogeneity.

**For the public version.** These data have been analyzed for forty years, so lead with what is new here: the frozen design, the bias estimand with its own interval, BART trimming with a posterior overlap rule, the calibration reading and the blinded statement scored against the benchmark. The README's first screen gives the question, the verdict with its interval, and the credit line. The one-page brief is written for a non-technical reader with a few minutes.

### Left to the builder

- Package layout inside `src/nsw_causal/` beyond `nsw.py`, and the test layout.
- The solver for A3 and the sampler settings for A5, within the rules above.
- Seeds, as long as they are explicit and recorded.
- The specific functional forms for simulation scenarios (b) to (g), within the descriptions in 8.1. Claude drafts them in the memo; Lowell approves or changes them before writing his predictions (Lowell, 2026-12-05).
- Figure design for diagnostics and the report.

## 11. Open questions for Lowell

**Decided.** Deadline: Monday 7 December 2026 (Lowell, 2026-12-05; moved from Sunday 6 December).

**Decided.** Planning: two plans split at the G3 freeze. Scenario forms (b) to (g): Claude drafts, Lowell approves before predicting (Lowell, 2026-12-05).

**Decided.** Second design: conditional difference-in-differences (A6), with its own verdict and simulation scenario (g) (Lowell, 2026-12-05).

**Decided.** Primary sample: Dehejia–Wahba subsample. Primary arm: a weighting arm, A2 or A3, named in the memo (Lowell, 2026-12-05).

**Decided.** Trimming model: probit BART with a posterior-probability rule; A2 stays logistic (Lowell, 2026-12-05).

**Decided.** Placebo region: the placebo gets its own region $R_P$ and is reported as a pre-registered diagnostic, not a blinded test (Lowell, 2026-12-05).

**Decided.** Scope: full, built by Claude and directed by Lowell, by Monday 7 December 2026, credited in the README (Lowell, 2026-12-05). The cut order in section 4 applies if the work runs behind.

**Decided.** Repository: `~/Projects/nsw-causal/` is the canonical repository, under git from 2026-12-05 (Lowell). Paths in this spec are relative to it.

**Decided.** Package name: `nsw_causal`, the name `uv init` created (Lowell, 2026-12-05). The loader is `nsw_causal.nsw`.

**Decided.** Python 3.13, pinned in `.python-version` and `requires-python = ">=3.13,<3.14"` until the locked set in section 4 is tested on 3.14 and macOS (Lowell, 2026-12-05).

None. Every question raised so far is decided.


## 12. Sources

Status: **verified** means the bibliographic record was checked (Crossref or the publisher, 2026-12-05 unless stated). What a paper shows comes from its abstract, a tool summary or memory unless stated. **Fact-checked** means the 2026-12-05 search found primary text for the specific claim used here.

**Data and the NSW literature**

- LaLonde, R. J. (1986). Evaluating the econometric evaluations of training programs with experimental data. *American Economic Review* 76(4), 604–620. https://www.jstor.org/stable/1806062. No Crossref record; matched in RePEc and OpenAlex. Read through a text extraction of a scanned copy. Fact-checked: sample rule, earnings units, CPS-SSA and PSID definitions, the 21% ceiling figure. Not checked: cost per trainee (note 6).
- Dehejia, R. H., and Wahba, S. (1999). Causal effects in nonexperimental studies: reevaluating the evaluation of training programs. *JASA* 94(448), 1053–1062. https://doi.org/10.1080/01621459.1999.10473858. Working paper: NBER w6586. Fact-checked: 185/260, \$1,794 (SE 633), −\$8,498, −\$15,205.
- Dehejia, R. H., and Wahba, S. (2002). Propensity score-matching methods for nonexperimental causal studies. *Review of Economics and Statistics* 84(1), 151–161. https://doi.org/10.1162/003465302317331982. Working paper: NBER w6829. Fact-checked: CPS n = 15,992, PSID n = 2,490, 1982 dollars, regression-adjusted experimental \$1,672 (SE 638). Their propensity specifications (from a tool summary): CPS uses age, age², age³, education, education², married, nodegree, Black, Hispanic, RE74, RE75, U74, U75, education × RE74; PSID uses age, age², education, education², married, nodegree, Black, Hispanic, RE74, RE74², RE75, RE75², U74, U75, U74 × Hispanic.
- Smith, J. A., and Todd, P. E. (2005). Does matching overcome LaLonde's critique of nonexperimental estimators? *Journal of Econometrics* 125(1–2), 305–353. https://doi.org/10.1016/j.jeconom.2004.04.011. Not read in full. Its RE74 timing and sample-rule findings are known through Calonico and Smith (2015). Dehejia's reply is on pages 355–364 of the same issue.
- Calonico, S., and Smith, J. A. (2015). NBER conference draft (published in *Journal of Labor Economics*, 2017). https://conference.nber.org/conf_papers/f83034/f83034.pdf. Secondary source for the RE74 timing and the DW rule. Smith is a co-author of both papers.
- Dehejia, R. (2005). Practical propensity score matching: a reply to Smith and Todd. https://users.nber.org/~rdehejia/papers/practical_pscore.pdf. Benchmarks on three samples: \$886 (SE 472) LaLonde, \$1,794 (633) DW, \$2,717 (956) Smith–Todd.
- Imbens, G. W., and Xu, Y. (2025). Comparing experimental and nonexperimental methods: what lessons have we learned four decades after LaLonde (1986)? *Journal of Economic Perspectives* 39(4), 173–202. https://doi.org/10.1257/jep.20251440. Preprint https://arxiv.org/abs/2406.00827. Code https://github.com/xuyiqing/lalonde. Tutorial https://yiqingxu.org/tutorials/lalonde/. Procedures from tool summaries of the preprint and tutorial: ten covariates (the eight in the files plus `u74` and `u75`); random-forest membership scores with the experimental controls appended to the NSW side; NSW units dropped at 0.9 or more (CPS) and 0.8 or more (PSID); placebo outcome 1975 earnings, with `re75` and `u75` removed from covariates and trimming. Results deliberately not recorded here.
- Data pages: https://users.nber.org/~rdehejia/nswdata.html and https://users.nber.org/~rdehejia/data/.nswdata3.html. Also list `nsw_treated.txt` (297), `nsw_control.txt` (425) and smaller CPS and PSID subsets. They correct the PSID3 Hispanic mean in DW's Table 1 to 0.12.

**Weighting, calibration and sensitivity** (bibliographic records verified 2026-12-05; content from abstracts)

- Chipman, H. A., George, E. I., and McCulloch, R. E. (2010). BART: Bayesian additive regression trees. *Annals of Applied Statistics* 4(1), 266–298. Cited from memory; verify before relying on it. The trimming model.
- Hill, J., and Su, Y.-S. (2013). Assessing lack of common support in causal inference using Bayesian nonparametrics. *Annals of Applied Statistics* 7(3), 1386–1420. Cited from memory; verify before relying on it. The posterior-probability overlap rule.
- Petrillo, G. (2024). Very fast Bayesian Additive Regression Trees on GPU. arXiv:2410.23244. https://arxiv.org/abs/2410.23244. Software: `bartz`, https://github.com/bartz-org/bartz; cite the version used through Zenodo, https://doi.org/10.5281/zenodo.13931477. The paper was not opened.
- Rosenbaum, P. R., and Rubin, D. B. (1983). The central role of the propensity score in observational studies for causal effects. *Biometrika* 70(1), 41–55. https://doi.org/10.1093/biomet/70.1.41. Arms A2 to A4.
- Deville, J.-C., and Särndal, C.-E. (1992). Calibration estimators in survey sampling. *JASA* 87(418), 376–382. https://doi.org/10.1080/01621459.1992.10475217. D4.
- Hainmueller, J. (2012). Entropy balancing for causal effects. *Political Analysis* 20(1), 25–46. https://doi.org/10.1093/pan/mpr025. A3.
- Zhao, Q., and Percival, D. (2017). Entropy balancing is doubly robust. *Journal of Causal Inference* 5(1), 20160010. https://doi.org/10.1515/jci-2016-0010. Where D4 leads.
- Chattopadhyay, A., and Zubizarreta, J. R. (2023). On the implied weights of linear regression for causal inference. *Biometrika* 110(3), 615–629. https://doi.org/10.1093/biomet/asac058. A1 diagnostics.
- Kang, J. D. Y., and Schafer, J. L. (2007). Demystifying double robustness. *Statistical Science* 22(4), 523–539. https://doi.org/10.1214/07-sts227. A4 and scenario (d).
- Rubin, D. B. (2008). For objective causal inference, design trumps analysis. *Annals of Applied Statistics* 2(3), 808–840. https://doi.org/10.1214/08-aoas187. The freeze.
- Zhao, Q., Small, D. S., and Bhattacharya, B. B. (2019). Sensitivity analysis for inverse probability weighting estimators via the percentile bootstrap. *JRSS-B* 81(4), 735–761. https://doi.org/10.1111/rssb.12327. Section 9.
- Dorn, J., and Guo, K. (2023). Sharp sensitivity analysis for inverse propensity weighting via quantile balancing. *JASA* 118(544), 2645–2657. https://doi.org/10.1080/01621459.2022.2069572. Correction https://doi.org/10.1080/01621459.2024.2402959, not yet read. Stretch.
- Cinelli, C., and Hazlett, C. (2020). Making sense of sensitivity: extending omitted variable bias. *JRSS-B* 82(1), 39–67. https://doi.org/10.1111/rssb.12348. Optional analysis.
- Cinelli, C., Forney, A., and Pearl, J. (2024). A crash course in good and bad controls. *Sociological Methods & Research* 53(3), 1071–1104. https://doi.org/10.1177/00491241221099552. The memo's adjustment set.

**Texts**

- Ding, P. (2024). *A First Course in Causal Inference*. Chapman & Hall/CRC. Preprint https://arxiv.org/abs/2305.18793 (check its chapter numbering against the published contents).
- Hernán, M. A., and Robins, J. M. *Causal Inference: What If*. https://miguelhernan.org/whatifbook (version of 19 August 2026).
- Cunningham, S. (2026). *Causal Inference: The Remix*. Yale University Press. https://mixtape.scunning.com/
