# NSW benchmark: how far can the placebo be trusted?

> For agentic workers: REQUIRED NEXT SKILL: writing-plans — plan this spec in a fresh session.

**Status: DRAFT (2027-01-01).** Awaiting Lowell's approval. No code is written before it.

This spec designs a simulation of the placebo check on 1975 earnings. It measures how often the check warns, how often it stays quiet, and what its size says about bias in 1978. Every result is *exploratory*. "(Lowell)" marks a choice that Lowell made. "(Claude's call)" marks a choice that Lowell can overrule at review.

## Intent

The project asks whether an analyst without the experiment would have known whether to trust the answer. The placebo is the main warning sign that analyst has. On R_P it gave −\$1,379, with a 90% interval of [−\$2,166, −\$687] (*estimate*, `reports/nsw/results/placebo.md`). Nobody knows how often this check warns when the design is sound, or stays quiet when it is biased. Stage 6 left the placebo out (`REPORT.md`, "The whole pipeline under simulation").

Stage 6 had a reason. The simulator keeps each man's real RE75 and never draws it, so its scenarios do not control what the placebo sees.

There is a second difficulty. The placebo tests (EP), and the main analysis needs (E0) (`DESIGN_MEMO.md`, D6). Neither implies the other. So the check has no single error rate. Its error rates depend on why men joined.

## Goals

1. The rate of each placebo label, under each reading rule, in worlds where the bias of A2 is known.
2. A map from the mean placebo gap to the mean bias of A2, over a grid of worlds.
3. A direct comparison of two worlds with the same placebo gap, matched to the real one, and different reasons for it.
4. The joint rates of the placebo label and the A2 verdict.

## Non-goals

- No claim about which world produced the real data. The simulation has no probabilities for the worlds, so it gives no "chance that the design is biased, given a warning".
- No new estimate on the real data, and no change to the frozen label "inconclusive" or to its second reading.
- No placebo for A6, and no pre-trend gate.
- No PSID-1 version.
- No other arms. Only A2 has a placebo verdict.
- No redrawing of RE75 or of the covariate rows. Rates hold for these 16,437 rows.

## Anti-goals

- A result that reads as "the placebo works" or "the placebo fails" without naming the world.
- Settings chosen after the labels are seen. The worlds are fixed from the map, which computes no interval and no label.
- Any read of a 1978 outcome. The work needs `nsw.load_covariates` only, and `ACCESS_LOG.md` gains no line.

## Approaches

| Approach | What it trades off |
|---|---|
| **Tie a hidden trait to the real RE75 (picked by Lowell, 2027-01-01)** | Keeps the real zeros and ceiling, and reuses the Stage 6 pipeline. It needs one model of RE75 given the other covariates. RE75 does not vary between replications |
| Generate new RE75 from the trait | A cleaner causal story, and RE75 varies. It needs an invented earnings model with zeros and a ceiling, and it breaks the link to the frozen scenarios |
| The same trait without BART trimming | Much faster, with a wide grid. It does not test the pipeline that ran on the real data |

## Design

### The hidden trait

U is a hidden trait with a standard Normal law. High U means higher 1978 earnings.

1. Estimate F(r | X_P), the distribution of RE75 given the placebo covariates X_P (`age, educ, black, hisp, married, nodegree, re74, u74`). Fit it once, on all 16,437 rows pooled, from covariates only.
2. In each replication, turn each man's RE75 into a rank within men like him. At a mass point, such as zero or the ceiling, draw the rank uniformly across the jump of F. Map the rank to a Normal score Z.
3. Set U = ρZ + √(1 − ρ²)·ε, with ε standard Normal.

ρ says how visible the trait already is in 1975. At ρ = 0 the trait leaves no trace in RE75. At ρ near 1, RE75 almost reveals it, but only for men with positive earnings below the ceiling.

**Men with zero RE75 stay hard to rank, on purpose (Claude's call).** Their ranks are drawn at random within the zero mass, so RE75 cannot show who among them has a low trait, even at ρ = 1. This matches the real problem: a zero does not say how far a man is from work. About 60% of the treated men have zero RE75 (*estimate*, `DATA_AUDIT.md`, Q3).

**Consequence to report.** A larger ρ raises the placebo gap. It also lets the main analysis, which adjusts for RE75, absorb more of the trait. So a larger gap need not mean a larger bias. The zero mass limits this, so some bias should remain at every ρ. The map tests both.

**Estimating F (Claude's call).** Distribution regression: a logistic model of 1{RE75 ≤ t} on the placebo basis, at a grid of thresholds that includes 0 and the value just below the ceiling, made monotone in t. The basis is `CONFIG.phi_d_terms`, the one the frozen placebo uses. Logistic fits use `trim.fit_logistic`.

### Who joins, and what they earn

The membership log-odds are, up to the intercept:

k · [ γ_P·X_P + d · (γ_75·RE75 + γ_u75·u75) − h · U_LOGIT · U ]

- γ comes from `simulate.GAMMA` and U_LOGIT from `simulate`. None is typed again.
- **d** scales direct selection on RE75. d = 1 is the frozen strength.
- **h** is 0 (no hidden trait) or 1 (present, at the frozen strength).
- The sign of U is negative: men with a low trait join. In frozen scenario (e) it is positive. The change makes the gap and the bias negative, the direction of the real placebo and of the unmeasured-disadvantage story (`DESIGN_MEMO.md`, threat row 1) (Claude's call).
- k = 1.5 in every world, as in Stage 6. `simulate.solve_intercept` keeps the expected member count at 445.

Y(0) is scenario (a)'s law plus h · U_OUTCOME · U. The effect τ(X) is unchanged. The arm split is that of Stage 6, each member treated with probability 185/445.

### The worlds

| World | d | h | ρ | Placebo gap | Bias of A2 | What it shows |
|---|---|---|---|---|---|---|
| `quiet` | 0 | 0 | – | none | none | Warnings by chance |
| `false_alarm` | 1 | 0 | – | yes | none | D6 story 2: joined because of recorded RE75 |
| `missed` | 0 | 1 | 0 | none | yes | D6 story 1: a cause that 1975 does not show |
| `false_alarm_matched` | from the map | 0 | – | about −\$1,379 | none | Real-sized gap, sound design |
| `warning_matched` | 0 | 1 | from the map | about −\$1,379 | yes | Real-sized gap, biased design |

"None" is the design intent. The run measures each mean gap and bias and prints it. Small departures from zero are expected: a Normal trait makes the log-odds not exactly linear, and `a_low` already has a bias of \$48 (*estimate*, Stage 6).

`false_alarm` is Stage 6's `a_low`, draw for draw.

### Step 1: the map

The map runs the point estimates only. It computes no bootstrap, interval or label.

- **Grid:** d ∈ {0, 1, 2} with h = 0 (3 cells), and d ∈ {0, 1, 2} × ρ ∈ {0, 0.3, 0.6, 0.9} with h = 1 (12 cells). That is 15 cells.
- **Replications:** 50 per cell, with the same 50 seeds in every cell. At the real spread the Monte Carlo SE of a mean gap is about \$64 (452/√50, arithmetic).
- **Each replication:** trim R and R_P with BART, then compute the A2 placebo contrast on R_P and the A2 estimate minus τ_R on R.
- **Output:** for each cell, the mean gap, the mean bias, their Monte Carlo SEs, the retained counts, the effective sample size on each region and the failure count.

**Choosing the matched worlds.** Interpolate the d of `false_alarm_matched` along d with h = 0, and the ρ of `warning_matched` along ρ with d = 0 and h = 1. The target is −\$1,379. If the grid does not reach the target, extend d up to 4 or ρ up to 0.97 once. If that fails, take the nearest setting and report the shortfall.

**Confirming them (Claude's call).** The gap may curve between grid points, so each chosen setting gets its own cell of 100 replications, point estimates only, on new seeds. A setting is confirmed when its mean gap is within \$100 of the target. If it is not, interpolate again with the new cell included and confirm once more, on the same seeds. `false_alarm_matched` must also stay sound: its mean bias must be below \$500 in size. If a setting fails after the second try, the full run does not start and the result goes to Lowell.

**Checkpoint.** Lowell reviews the map, the confirmation cells and the two settings before step 2. Any prediction that Lowell wants scored is written before the map runs. Claude does not draft it.

### Step 2: the full run

Five worlds, 500 replications each, B = 999 (Claude's call). A rate near 50% then has a Monte Carlo SE of 2.2 points, and a rate near 5% has 1.0 (arithmetic).

For each replication:

1. **Trim R** as in Stage 6: two BART seeds, c = 0.9, q = 0.5, the stability rule, and the freeze's BART settings.
2. **Trim R_P** the same way, with `CONFIG.placebo_bart_covariates`.
3. **Main analysis on R:** A2's estimate, its bias against the replication's benchmark, the percentile intervals, and `verdicts.bias_verdict` at \$3,400 and \$1,350.
4. **Placebo on R_P:** `realdata.placebo_stat` on the stratified bootstrap, with A2's weights refitted in each replicate, and the 90% and 95% percentile intervals.

`false_alarm` reuses the first 500 `a_low` replications at q = 0.5 in `phase2_a_low.parquet` for step 3. Only its R_P work is new.

### The reading rules

Each rule reads the same intervals.

| Rule | Source | Warns when |
|---|---|---|
| Frozen | `verdicts.placebo_verdict`, δ_P = \$1,000 | label is "material discrepancy" |
| Second reading | `readings.placebo_second_reading` | label is "material discrepancy" or "detected difference" |
| Test against zero | Imbens and Xu's reading | the 95% interval excludes zero |

The table prints the rate of every label, not only of warnings, because "inconclusive" is neither a pass nor a warning. It also prints the frozen and second-reading rates at δ_P of \$500, \$1,500 and \$2,000. These use the stored intervals and cost nothing.

### Seeds

The root seed is Stage 6's 20261219, used again on purpose. Replication r uses child r in every world. The map uses children 2000 to 2049, and the confirmation cells use 3000 to 3099. Stage 6 used neither range. The rank draw, the R_P BART seeds and the R_P bootstrap get new slots, so no Stage 6 stream moves.

Worlds with the same h share their draws. Worlds with different h do not, because the frozen scenario (e) draws U before membership from the same stream. Keeping that order lets the draws match `a_low` and `e_low` exactly. So the two matched worlds are compared as independent runs, with unpaired Monte Carlo SEs.

### Failures

The rules of Stage 6 apply: an empty region, a region without treated men or controls, and a failed fit each count as a failed replication, are reported, and are not redrawn. A replication that fails on one region stays in the other region's rates. The joint table uses the replications that succeed on both.

## How the results will be read

These readings are fixed before the map runs (Claude's call).

- **False-warning rate:** the warning rate in `quiet`, for chance alone, and in the two `false_alarm` worlds, for a sound design. Both are printed. They are not averaged.
- **Missed-bias rate:** the rate of no warning in `missed` and in `warning_matched`. Both are printed. They are not averaged. In `missed` the cause leaves no trace in 1975, so this rate should be near one minus the chance warning rate. `warning_matched` is the world where the check has something to find. The frozen "pass" rate is printed beside each, because a pass is the more harmful error.
- **Matched pair.** The reading uses the mean gaps and mean biases of the full run:

  | Mean gaps differ by | Mean biases differ by | The report says |
  |---|---|---|
  | less than \$200 | more than \$1,350 | A gap of the real size does not tell a sound design from a biased one, in these worlds |
  | less than \$200 | \$1,350 or less | At a gap of the real size, the two causes differ in bias by less than the net margin. The report prints the difference and its 95% Monte Carlo interval, and draws no further conclusion |
  | \$200 or more | any | The pair supports no statement |

  The matched pair's label rates are not set against each other. The two worlds can differ in precision, and that alone moves the rates.
- **The map:** a figure of mean bias against mean gap, one mark per cell, with two summaries:
  - the rank correlation between the sizes of the mean gap and the mean bias over the 15 cells,
  - the change in the size of the mean bias from ρ = 0 to ρ = 0.9, at each d, with the change in the size of the mean gap beside it. A positive change means that the size grows.

  Each gets a 95% interval from resampling the 50 seeds. The report says that larger gaps go with larger bias, or with smaller bias, only when the interval excludes zero. Otherwise it says that the map shows no clear direction. Each summary is reported on its own. If they disagree, the report says so and gives no combined verdict. The rank correlation depends on the chosen grid, and the report says so.
- **Within a world,** the correlation between the gap and the error of A2 is sampling noise shared by the two regions. It is printed with that label and is not evidence that the gap predicts bias.

## Limits that the report must state

- The rates hold for five chosen worlds and these rows.
- The bias in the hidden-trait worlds mixes two things: hidden confounding, and the odds model's failure to follow the trait's visible part. The analyst would face both, so the total is reported and not split.
- Precision is not matched across worlds (Claude's call: tuning k in each world would add a second tuning choice and more runs). k = 1.5 was tuned for scenario `a_low` on R. Other worlds will have other effective sample sizes. In Stage 6, `e_low` had about twice that of `a_low`, and more men give the placebo more power. The table prints each world's placebo interval width and effective sample size beside the real ones (90% width \$1,479, arithmetic, and effective sample size 148, *estimate*).
- RE75 is fixed across replications, and the region is fixed within each bootstrap, as in the real analysis.

## Units of work

- **Trait:** fits F and turns RE75 into Z and U. It depends on covariates and a generator. It knows nothing of arms.
- **Worlds:** maps (d, h, ρ, k) and a seed to a `SimData`. It uses the helpers of `simulate.py` and `simulate_low.py`.
- **Runner:** the map and the full run, in two phases with resume, as in `simpipe_run.py`.
- **Table:** builds the Markdown table and the figure from stored files. It runs no simulation.

Frozen modules are imported and not edited. `simpipe_trim.fit_and_check` fixes the covariate list to the main one. It is not frozen, so it may gain an optional argument whose default keeps today's behavior.

Outputs go to `reports/nsw/sim/placebo/`. Large phase 1 files stay out of git, with a digest manifest, as in Stage 6.

## Cost

Stage 6 timed 38.7 s per trimmed region and 3.6 s per bootstrap, on 8 workers (*estimate*s, `timing_freeze.md`).

| Step | Trimmed regions | Hours |
|---|---|---|
| Map | 15 × 50 × 2 = 1,500 | 16 |
| Confirmation, first try | 2 × 100 × 2 = 400 | 4 |
| Full run, trimming | 9 × 500 = 4,500 | 48 |
| Full run, bootstrap | 4,500 | 4 |

The total is about 3 days of computer time in the background (arithmetic). A second confirmation try and doubled BART fits add to it. If time is short, cut the full run to 300 replications first, then B to 499. Record any cut.

## Verification

- With d = 1 and h = 0, the draws equal `a_low`'s, draw for draw.
- With d = 1, h = 1, ρ = 0 and the sign of the U term in membership reversed, the draws equal `e_low`'s, draw for draw. The U term in Y(0) keeps its sign, and ε is the first draw from the data slot.
- Over the pooled rows, Z has mean 0 and SD 1 within 0.05, and its correlation with each placebo basis term is below 0.05 in size. If this fails, refine the thresholds or the basis of F before the map runs.
- At ρ = 0, U does not depend on RE75. At ρ = 1, U still varies among men with zero RE75 and the same covariates.
- The placebo statistic on a simulated frame equals a direct computation on a small hand-made case.
- The re-derived `a_low` labels for A2 match `phase2_a_low.parquet`.
- No file in `reports/nsw/sim/` outside `placebo/` changes, and `ACCESS_LOG.md` gains no line.
- `uv run pytest`, `uv run ruff format --check .` and `uv run ruff check .` pass.

## Order of work

1. Log the design in `reports/nsw/DEVIATIONS.md` ("After G5"), before any run. The row says that no outcome is loaded.
2. Build and test the trait and the worlds.
3. Run the map and the confirmation cells. Lowell reviews them and the two matched settings.
4. Run the five worlds.
5. Build the table. Add an *exploratory* section to `REPORT.md`, and change its sentence that the placebo verdict is not simulated.
6. Lowell reviews and signs off.

## Left to the builder

- Module, script and file names, parquet layouts and the resume details.
- The number of thresholds for F, and the method that makes it monotone.
- The form of the interpolation in the map.
