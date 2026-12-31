# NSW benchmark, Stage 6: the whole pipeline inside the simulation

> For agentic workers: REQUIRED NEXT SKILL: writing-plans — plan this spec in a fresh session.

**Status: COMPLETE (2026-12-21)** — implemented by plan 8 (`specs/plans/completed/8-nsw-benchmark-stage6-simulation.md`). Lowell signed off Stage 6 (R4) on 2026-12-31.

This spec designs requirement 24 (R24) of `specs/completed/nsw-benchmark.md`. The simulation is extended so that each replication trims, computes the resampling intervals and applies the verdict rules. The result is a table of verdict-label rates and interval coverage when the truth is known and overlap is as poor as in the real data. Every result is *exploratory*.

Design conversation: Lowell and Claude, 2026-12-14. Approved by Lowell on 2026-12-14. "(Lowell)" marks a choice that Lowell made in that conversation. "(Claude's call)" marks a choice that Claude made and Lowell can overrule at review. Everything else comes from `specs/completed/nsw-benchmark.md` or the frozen record.

## Intent

The verdicts are the headline outputs of the project. Their error rates at the real margin, the real spread and the real overlap are unknown. The frozen simulation never trims, checks only the percentile interval, once, at an effective sample size near 1,300, and never runs the verdict rules (critique C44, C36, C13). This stage measures two things:

1. How often the rules give each label to a sound design (false alarms) and to a biased design (detection).
2. Whether the intervals cover the truth at the real overlap.

What this cannot do, and the report says so: it shows how each arm and rule behave under chosen processes. It cannot show that an arm is right on the real data (R24, critique C33).

## Goals

- For arms A2 and A6, in each scenario below: the rate of each verdict label at δ = \$3,400 and at the three readings of R6.
- Coverage of τ_R by three bootstrap intervals (percentile, studentized and bias-corrected), with enough replications to tell 95% from 92%.
- Coverage of the sensitivity interval CI_Λ under stratified resampling at low overlap, with its Monte Carlo standard error. This discharges the (open) of R24 (`specs/completed/nsw-benchmark.md` Verification).
- Coverage of τ_R across a small grid of the posterior share q.

## Non-goals

- The seven frozen scenarios' result files (`reports/nsw/sim/`) are not rerun or edited (R24).
- Frozen code is not edited (R1). `src/nsw_causal/simrun.py`, `simulate.py`, `trim.py`, `arms.py`, `bootstrap.py`, `verdicts.py` and `sensitivity.py` are imported, never changed.
- No A0, A1, A3, A4 or A5 verdicts. R6 defines the readings for A2 and A6 only.
- No placebo verdict and no A6 pre-trend gate. Both read 1974 or 1975 earnings as an outcome. In the simulation those are fixed covariates that are not drawn, so a rate for either would measure nothing.
- No region redrawn inside each bootstrap replicate. This stays out of scope (`specs/completed/nsw-benchmark.md`, "Out of scope").
- No generative-model simulation designs (critique C34, rejected).

## Anti-goals

- A low-overlap scenario that differs from scenario (a) in more than overlap. Then a change in the rates could not be traced to overlap.
- Any read of the real outcomes. The stage needs covariates only, through `nsw.load_covariates`. No line is added to `ACCESS_LOG.md`.
- A trimming model other than the one the real data used. Validating a substitute would not validate the pipeline.

## Constraints

- The standing rules R1 to R4: log first, label every result *exploratory*, leave the frozen files unchanged, and get Lowell's sign-off before Stage 7.
- bartz refuses `jax_enable_x64`, so BART runs where x64 is off (`CLAUDE.md`, "Conventions").
- Seeds are explicit and recorded. The root seed for this stage is 20261219, the next one not yet used in the repository (Claude's call).
- Compute budget: about one day of wall time per scenario on 8 workers (Lowell accepted this figure when choosing the scenarios).
- Units are \$1,000s, as in the frozen simulation. δ = 3.4.

## Decisions

### Scenarios (Lowell)

All three scenarios use the 16,437 real covariate rows (DW treated, DW controls and CPS-1), as the frozen simulation does.

| Name | Form | Role |
|---|---|---|
| `a` (reference) | frozen scenario (a), unchanged | The frozen overlap, for comparison (median Kish ESS 521 in the run, *estimate*; about 1,300 is the closed form figure over all 16,437 rows, without trimming) |
| `a_low` | (a) with the selection scaled by k | Sound design for A2 at real overlap: false alarms and coverage |
| `e_low` | (e) with the same scaling by k | Hidden confounder U at real overlap: detection |

**What a correct label is (Lowell).** U keeps (e)'s strength. In frozen (e), the biases are A2 \$1,790 and A6 \$2,070 (*estimate*, `reports/nsw/sim/TABLE.md`), below δ. So under the frozen rule "agrees within δ" can be the correct label there. The table therefore marks the correct label for each arm, scenario and margin from that arm's Monte Carlo bias in the scenario. "Detection" means the rate of "inconsistent" and the labels at the finer margins (\$1,350 and sign-preserving). A6 is biased by design in (a) (\$310, coverage 0.834, `TABLE.md`; Lowell's ruling at L4). So in `a_low`, A6 is reported as a biased arm, and its rates are not read as false alarms.

### The low-overlap knob (Lowell)

Every membership log-odds coefficient of (a), the `GAMMA` of `simulate.py`, is multiplied by one factor k. In `e_low`, the U term `U_LOGIT` is multiplied by the same k (Claude's call: k scales the whole selection index, so (e) keeps its confounding share). The intercept is re-solved by `simulate.solve_intercept` to keep the expected member count at 445. The outcome laws are unchanged.

k is fixed before phase 1 by a covariate-only pilot. Target: the median, over pilot replications, of the Kish effective sample size of A2's odds weights over the retained comparison men in the trimmed region is about 156.2. That is the real figure on R (`REPORT.md`, "R: weights of A1, A2 and A3"). The pilot trims with the same lighter BART as the main run. Tolerance: a median from 140 to 175 (Claude's call). The pilot records k, its grid search and the ESS distribution. The main run reports the realized ESS of every replication.

The pilot also reports, for each candidate k, the median retained counts (treated men, experimental controls, comparison men) beside the real R's 154, 204 and 3,979. It reports the share of replications that fail to trim, and for `e_low` the Monte Carlo bias of A2 and A6. It matches only the ESS. The counts are context for Lowell's review of k, not a second target (Claude's call: a second target adds a second tuning choice, the reason R21 rejected an effective-sample-size floor). A candidate k is rejected when more than 5% of its pilot replications fail to trim (Claude's call). If no k reaches the band, the pilot stops and the result goes to Lowell. Retained ESS need not fall steadily with k, because trimming removes the worst-overlapping men.

The new draw functions live in a new module. They reuse the frozen helpers of `simulate.py` and copy none of the frozen coefficients by hand. They read `GAMMA`, `BETA`, `TAU` and the (e) constants from the module.

### Each replication's experiment (Claude's call)

The frozen simulation draws membership and both potential outcomes but no randomized arm, so it has no benchmark. Each replication now splits its simulated members at random into treated men and experimental controls. The split keeps the real ratio of 185 to 260 (each member is treated with probability 185/445). This split is not blind. Trimming stays blind to it, as on the real data (D2): BART reads membership `s` only.

On the retained region of each replication:
- The **benchmark** is the treated men's mean y1 minus the experimental controls' mean y0.
- **A2** and **A6** estimate the effect from the treated men and the comparison men, as `arms.a2_odds` and `arms.a6_cdid` do on the real data.
- The **bias** is the arm estimate minus the benchmark.
- **τ_R** (*simulated truth*) is the mean of y1 − y0 over the retained members, treated and controls. This matches the frozen `truth.att`, restricted to R.

The arm calls and the benchmark follow the real pipeline (`realdata.arm_stat`) so that the simulated pipeline is the one that ran on the data.

### Trimming (Lowell)

Each replication fits bartz probit BART twice, with two seeds spawned from its seed, at lighter settings than the freeze. The posterior rule (`trim.retained_region`, c = 0.9, q = 0.5 for CPS) and the stability rule (`DESIGN_FREEZE.md` line 211: more than 5 NSW men changing status doubles ndpost and nskip once) stay as frozen. The stability rule is applied at q = 0.5 only, as plan 7 did for R21. A timing pilot fixes ndpost, nskip and chains so that the whole run fits the budget. The departure from the frozen settings (ndpost = nskip = 2000, 4 chains) is a row in `reports/nsw/DEVIATIONS.md` ("After G5") before phase 1 runs. The row states that no outcome is loaded.

### Build: two phases joined by stored posterior summaries (Lowell)

**Phase 1, trimming.** For each scenario and replication: draw the data, fit BART with both seeds, and apply the stability rule. For each row and each seed, store:
- the share of posterior draws with e ≥ c,
- the posterior mean of e.

Together these determine `trim.retained_region` exactly for any q, without a refit. `trim._build_region` and `fit_membership_bart` key on the real `sample` column, so the simulated members must be relabeled into NSW samples and the non-members into the comparison sample before the fit. After a doubling, the region comes from the first seed's doubled fit, as in plan 7. Also store the replication's draw (s, the arm split, y0, y1, recorded RE75) or the seed that reproduces it, the BART settings used and whether the draws were doubled. Output: one parquet per scenario under `reports/nsw/sim/stage6/`. Phase 1 runs in a process with x64 off, and it resumes from the last replication written.

**Phase 2, the pipeline.** For each scenario, replication and q: rebuild the region from the stored shares, run the stratified bootstrap (the treated men, the experimental controls and the comparison men resampled within group, refitting A2 and A6 in each replicate), and form the intervals, CI_Λ and the verdicts. Phase 2 runs in parallel worker processes, and it resumes the same way. Output: one row per scenario × replication × q × arm, in parquet.

**Table.** A script builds `reports/nsw/sim/stage6/TABLE.md` from the phase 2 files. It runs no simulation.

### Intervals (R24; method details are Claude's call)

All three come from the same bootstrap replicates:
- **Percentile:** `bootstrap.percentile_ci`, as frozen.
- **Studentized (bootstrap-t):** each replicate's standard error comes from the influence-function SE that the arm already computes (`arms.att`). No nested bootstrap.
- **Bias-corrected:** BCa, with the acceleration from empirical influence values rather than a jackknife. A jackknife over about 4,000 men per replication would cost more than the bootstrap.

Each interval is formed for the arm effect (coverage of τ_R) and for the bias (input to the verdicts). B is 999 replicates per replication (Claude's call). The timing pilot may lower it only if the budget requires that, and any cut is recorded.

### Verdicts (R6)

For A2 and A6, from the bias intervals, with the existing functions:
- the frozen rule at δ = 3.4 (`verdicts.bias_verdict`),
- the net-of-transfer margin of \$1,350 (`readings.DELTA_NET`),
- the sign-preserving margin (`readings.sign_preserving_delta` of the replication's benchmark point),
- the two RCT-DUPLICATE measures (`readings.effect_in_ci`, `readings.standardized_difference` and `readings.std_diff_agrees`).

The table reports each label's rate with its Monte Carlo SE. Beside the rates it reports each arm's Monte Carlo bias in the scenario and marks the correct label at each margin (see "What a correct label is"). The verdicts use the percentile interval, as frozen. The rates under the studentized and BCa intervals are reported beside them (Claude's call: the cost is nil, because the same replicates feed all three).

### Sensitivity interval coverage (Lowell)

CI_Λ is A2's sensitivity interval from the bootstrap replicates (`sensitivity.msm_bounds` in each replicate, `sensitivity.ci_lambda` across them), at each Λ of the frozen grid (1, 1.25, 1.5, 2, 3). Odds below the smallest positive float are set to it, so that an odds value that underflows to 0 does not stop the bounds.
- **`a_low`, a test:** the coverage of τ_R at Λ = 1 and at each grid Λ, with Monte Carlo SE. With no hidden confounder the sensitivity model holds at Λ = 1, so this is the test of the coverage argument under stratified resampling at low overlap. **Pass rule (Lowell):** the test passes when the coverage at Λ = 1 is at least 0.95 minus twice its own Monte Carlo SE (about 0.936 at 1,000 replications), computed over the replications that did not fail. The rule is written in the stage's `DEVIATIONS.md` row before phase 2 runs.
- **`e_low`, descriptive:** the coverage of τ_R at each grid Λ, labeled descriptive. U is Normal, so the true odds ratio is unbounded, and no finite Λ satisfies the model exactly.

### The q grid (Claude's call)

The values are q ∈ {0.25, 0.5, 0.75} in `a_low`. Every other scenario runs at q = 0.5 only. Phase 1 makes another q cheap, but each q needs its own phase 2 bootstrap, so the grid stays small. The stored shares let a value be added later without new BART fits.

### Replications

1,000 per scenario. At a coverage of 0.95, the Monte Carlo SE is about 0.0069, so 92% lies about 4 SE away. Replication r uses child r of `SeedSequence(20261219).spawn(1000)`, split by spawn key into the data draw, the arm split, the two BART seeds and the bootstrap. The data draw slot keeps scenario `a`'s draws equal to the frozen ones when the frozen root seed is used. That equality is a test, not a run (Claude's call).

**Failures (Claude's call).** A replication whose region is empty (`trim.OverlapError`) counts as a failed replication. It is not redrawn. Redrawing would condition the rates on overlap. The new runner keeps its own failure tuple: `simrun.ARM_FAILURES` plus `OverlapError` and `numpy.linalg.LinAlgError` (the deferred item of § 2-nsw-benchmark). A retained region with no treated man or no experimental control is also a failed replication, with its own reason (Lowell, plan 8, 2026-12-14). Any other error stops the run. A failed bootstrap replicate is a NaN, as in `realdata.summarize_boot`. The table reports, for each scenario and q:
- the failed-replication count,
- the distribution of failed replicates per replication,
- every rate and coverage over the replications that did not fail, with the failure count beside it.

A replication that formed an interval but did not cover counts as a miss, never as a failure.

**Pilot order and budget (Claude's call).**
1. A coarse timing pilot at k = 1 picks candidate lighter BART settings.
2. The k pilot runs with those settings.
3. A final timing pilot at the chosen k confirms that the whole run fits the budget.

The budget covers `a_low`'s three phase 2 passes. If it is short, the cuts come in this order:
1. Fewer replications for q = 0.25 and 0.75, and never fewer than 500.
2. B down to 499.
3. Lighter BART settings.

Each cut is recorded. Reference scenario `a` also gets CI_Λ coverage at every grid Λ, because the same replicates feed it at no cost.

## Verification

- With k = 1, the new draw functions reproduce frozen scenarios (a) and (e) draw for draw, for the same seed.
- The region rebuilt from the stored shares equals `trim.retained_region` on the same fit, at q = 0.25, 0.5 and 0.75.
- On hand-made replicates, the verdict and reading code gives the labels that the existing tests of `verdicts.py` and `readings.py` give.
- The studentized and BCa intervals agree with a reference computation on a small known case.
- `TABLE.md` reports every Goal above, each figure with its Monte Carlo SE and labeled *estimate*, *simulated truth* or *assumption*.
- No file under `reports/nsw/sim/` outside `stage6/` changes, and `ACCESS_LOG.md` gains no line.
- `uv run pytest`, `uv run ruff format --check .` and `uv run ruff check .` pass.

## Left to the builder

- Module and script names. The plan should keep `simulate.py`'s pattern of one module for draws and one for the runner, plus a table script.
- The exact grid search for k, and the timing pilot's design, within the targets above.
- The influence-function algebra for the bias's studentized SE and BCa acceleration. The treated men are shared by the estimate and the benchmark.
- Parquet layouts and the resume mechanism.

## Rollout note

> Roadmap: specs/completed/nsw-benchmark-roadmap.md, Stage 6 — on plan completion, tick the
> stage and re-validate later stages against what shipped.

Order: the DEVIATIONS row, the k pilot and the timing pilot, then phase 1, phase 2 and the table. Lowell reviews k and the pilot's settings before phase 1 starts. Phase 1 and phase 2 each run in the background with resume. The REPORT section and its pointers follow the table, labeled *exploratory*. Stage 7 consumes this stage's report section.
