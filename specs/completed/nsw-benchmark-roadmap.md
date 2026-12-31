# NSW benchmark: roadmap for the exploratory additions

> **Status: COMPLETE (2026-12-31)** — 7 of 7 stages complete, and the completion audit found no
> unmet requirement. Retired on 2026-12-31. Do not resume it: new work needs a new spec.
> Every path to this roadmap and its three sources now starts with `specs/completed/`.

Source spec: `specs/completed/nsw-benchmark.md`. Partition approved by Lowell on 2026-12-07, with the defaults of the four questions below. R1–R4 bind every stage: a DEVIATIONS row before each outcome load, the label *exploratory*, and Lowell's sign-off before the next stage.

## Gap analysis

| Req | Verdict | Evidence | Note |
|---|---|---|---|
| R1–R4 | implemented-as-specified (standing rules) | `reports/nsw/DEVIATIONS.md:13`, `reports/nsw/ACCESS_LOG.md` | Carried by every stage. Under R3, a paper that cannot be read in full stays *confirm*. |
| R5 | missing | `reports/nsw/REPORT.md`: no correspondence-test text | |
| R6 | missing | `src/nsw_causal/verdicts.py`: frozen δ only | |
| R7 | implemented-differently | `src/nsw_causal/verdicts.py:42` | Spec: a fourth branch. Code: three branches. |
| R8 | missing | `src/nsw_causal/sensitivity.py`: `lambda_b`, `lambda_star` only | |
| R9 | missing | | |
| R10 | missing | | |
| R11 | implemented-differently | `reports/nsw/results/pretrend.md`, `reports/nsw/results/psid.md:170` | Spec: a gate reading. Record: contrasts with no verdict. |
| R12 | implemented-differently | `reports/nsw/DESIGN_MEMO.md:994` | Spec: a side-by-side results file. Record: a prose comparison in the memo. |
| R13 | missing | | |
| R14 | missing | | |
| R15 | missing | | |
| R16 | missing | | |
| R17 | implemented-differently | `reports/nsw/results/a5.md:33` | Spec: both models, no switch. Record: both fit, only the switched model reported. Retransformation check missing. |
| R18 | missing | `src/nsw_causal/bootstrap.py`: stratified only | Deferred item `simrun.ARM_FAILURES` / `LinAlgError` folds in here. |
| R19 | missing | | |
| R20 | implemented-differently | `src/nsw_causal/sensitivity.py:223` | Spec: refit per block. Code: one ratio. |
| R21 | missing | | |
| R22 | implemented-differently | `reports/nsw/results/lalonde.md`, `reports/nsw/DEVIATIONS.md:20` | Two of three cells exist. Missing: the subsample without the 1974 terms. |
| R23 | missing, (open) | raw files only, no documentation in the repo | Check through the loader and published documentation, with no row dumps. |
| R24 | implemented-differently | `src/nsw_causal/simrun.py:3`, `src/nsw_causal/simrun.py:487` | Spec: trims, three intervals, verdict rules. Code: no trim, percentile coverage only. |
| R25 | missing | targets at `specs/completed/nsw-benchmark-methodology.md:219`, `:220`, `:267`, `:282`, `reports/nsw/REPORT.md:520` | Remaining REPORT targets located in the stage. |
| R26 | missing | `specs/deferred_items.md` | |

Questions answered by Lowell on 2026-12-07 (defaults approved): Q1, the R21 cut is a checkpoint inside a writing-plans stage. Q2, R25 runs last. Q3, R18 covers the frozen arms and the placebo on CPS-SSA-1 and PSID-1, plus A2 and A6 on the full sample, and not the Stage 3 estimators. Q4, R22 and R23 use CPS-SSA-1 only.

## Stages

- [x] Stage 1: Sample-definition checks
      Objective: Settle whether the files identify early assignees, then complete the 2×2 sample decomposition.
      Spec: R22, R23, Verification bullet "Discharges the (open) of requirement 23"; Q4
      Gap closed: R22, R23
      Consumes: the frozen pipeline; the full-sample run (`notebooks/nsw_10_lalonde.py`)
      Produces: a written finding on R23; results for the subsample without the 1974 terms, and for the early assignees if identifiable
      Exit: the finding states yes or no with its source and prints no outcome; the third 2×2 cell is on record; the early-assignment run is on record or the report says R23 is dropped
      ROUTING: writing-plans
      > Stage 1: COMPLETE (2026-12-07) — implemented by plan 3 (specs/plans/completed/3-nsw-benchmark.md). Its Handoff section names what Stage 2 consumes.
      > Signed off by Lowell on 2026-12-07 (R4).

- [x] Stage 2: Second readings
      Objective: Add the second readings of existing results, with no new model fit.
      Spec: R5–R12, R26
      Gap closed: R5, R6, R7, R8, R9, R10, R11, R12, R26
      Consumes: the stored replicates; Stage 1's results, as named in plan 3, Handoff (Resolved at resume, 2026-12-07)
      Produces: reading rules in code with tests; the R8 bound; the R6 readings reusable by Stages 3–6
      Exit: each reading is in the report beside its frozen verdict; tests on hand-made intervals pass; the scoring file exists; the deferred item exists
      ROUTING: writing-plans
      > Stage 2: COMPLETE (2026-12-07) — implemented by plan 4 (specs/plans/completed/4-nsw-benchmark.md). Its Handoff section names what Stages 3, 4, 5, 6 and 7 consume.
      > Signed off by Lowell on 2026-12-07 (R4).

- [x] Stage 3: New estimators on the existing regions
      Objective: Add the pseudo-treated bias, the adjusted benchmark, the doubly robust A6, A6 on R_P and A5 without the switch.
      Spec: R13–R17
      Gap closed: R13, R14, R15, R16, R17
      Consumes: Stage 2's readings, as named in plan 4, Handoff (Resolved at resume, 2026-12-08)
      Produces: the new estimates and their readings
      Exit: each estimate is reported beside its frozen counterpart; the identity and reduction checks of the Verification section pass
      ROUTING: writing-plans
      > Stage 3: COMPLETE (2026-12-08) — implemented by plan 5 (specs/plans/completed/5-nsw-benchmark.md). Its Handoff section names what Stages 4, 5, 6 and 7 consume.
      > Signed off by Lowell on 2026-12-08 (R4).

- [x] Stage 4: Resampling and sensitivity
      Objective: Rerun with continuous resampling weights, add sharp bounds and block calibration of Λ.
      Spec: R18 (scope per Q3; deferred `simrun.ARM_FAILURES` item), R19, R20; the `lower_bound` first-acceptance item of the deferred items of `specs/deferred_items.md` § 4-nsw-benchmark — 2026-12-07, if R19 returns a bound above 1 (plan 4, Handoff; Resolved at resume, 2026-12-08)
      Gap closed: R18, R19, R20
      Consumes: Stage 2's R8 bound, as named in plan 4, Handoff (Resolved at resume, 2026-12-08)
      Produces: the new intervals, the sharp-bound sensitivity values and the per-block spreads
      Exit: the new intervals and failure counts are beside the frozen ones; the sharp-bound and CPS-SSA-1 agreement checks pass; Λ* is read against the block spreads
      ROUTING: writing-plans
      > Stage 4: COMPLETE (2026-12-09) — implemented by plan 6 (specs/plans/completed/6-nsw-benchmark.md). Its Handoff section names what Stages 5, 6 and 7 consume.
      > Signed off by Lowell on 2026-12-09 (R4).

- [x] Stage 5: Second region
      Objective: Build the region on the offset-corrected odds scale and run the frozen arms and readings on it.
      Spec: R21; Q1; the `lower_bound` first-acceptance item of the deferred items of `specs/deferred_items.md` § 4-nsw-benchmark — 2026-12-07, if the R8 bound runs on the new region and returns a value above 1 (plan 4, Handoff; Resolved at resume, 2026-12-08)
      Gap closed: R21
      Consumes: Stage 2's readings, as named in plan 4, Handoff (Resolved at resume, 2026-12-08); Stage 3's region code, as named in plan 5, Handoff (Resolved at resume, 2026-12-08); Stage 4's weighted arms, FRW, sharp-bound and block-calibration code, as named in plan 6, Handoff (Resolved at resume, 2026-12-09)
      Produces: new region files and their results
      Exit: Lowell's cut pick is logged before any outcome load; A2, A6, the benchmark, the placebo and the readings are reported on the new region; the frozen region digests are unchanged
      ROUTING: writing-plans
      > Stage 5: COMPLETE (2026-12-13) — implemented by plan 7 (specs/plans/completed/7-nsw-benchmark.md). Its Handoff section names what Stages 6 and 7 consume.
      > Signed off by Lowell on 2026-12-13 (R4).

- [x] Stage 6: Simulation of the whole pipeline
      Objective: Measure the verdict rates and interval coverage of the whole pipeline under simulation.
      Spec: R24, Verification bullet "Discharges the (open) of requirement 24"
      Gap closed: R24
      Consumes: Stage 2's R6 definitions, as named in plan 4, Handoff (Resolved at resume, 2026-12-08)
      Produces: the simulation tables of R24
      Exit: the table reports verdict rates, the three interval coverages, the sensitivity-interval coverage with its Monte Carlo error, and the q grid
      ROUTING: brainstorming
      > Stage 6: COMPLETE (2026-12-21) — implemented by plan 8 (specs/plans/completed/8-nsw-benchmark-stage6-simulation.md). Its Handoff section names what Stage 7 consumes.
      > Next: resume the roadmap.
      > Signed off by Lowell on 2026-12-31 (R4), with his confirmation of plan 8 D6.

- [x] Stage 7: Wording corrections
      Objective: Correct the listed sentences in the report and the description.
      Spec: R25; Q2; the *confirm* works, Verification line 104 and `BRIEF.md`/README pointer items of the deferred items of `specs/deferred_items.md` § 4-nsw-benchmark — 2026-12-07 (plan 4, Handoff; Resolved at resume, 2026-12-08); the first item of `specs/deferred_items.md` § 5-nsw-benchmark — 2026-12-08 (plan 5, Handoff; Resolved at resume, 2026-12-08); the items of `specs/deferred_items.md` § 6-nsw-benchmark — 2026-12-09 (plan 6, Handoff; Resolved at resume, 2026-12-09); the third item of `specs/deferred_items.md` § 7-nsw-benchmark — 2026-12-13 (plan 7, Handoff; Resolved at resume, 2026-12-13)
      Gap closed: R25
      Consumes: the report sections added by Stages 1–6; Stage 2's sections as named in plan 4, Handoff (Resolved at resume, 2026-12-08); Stage 3's six blocks and status lines, as named in plan 5, Handoff (Resolved at resume, 2026-12-08); Stage 4's five blocks and status lines, as named in plan 6, Handoff (Resolved at resume, 2026-12-09); Stage 5's four blocks and status lines, as named in plan 7, Handoff (Resolved at resume, 2026-12-13)
      Produces: the corrected report and description
      Exit: each listed sentence is corrected where it stands; the reference list has no work left at *confirm*
      ROUTING: writing-plans

      > Stage 7: COMPLETE (2026-12-31) — implemented by plan 9 (specs/plans/completed/9-nsw-benchmark.md).
      > Next: resume the roadmap.
      > Signed off by Lowell on 2026-12-31 (R4).

## Stage-spec stamp

Every stage spec's Rollout note, and every stage plan header, carries:

> Roadmap: specs/completed/nsw-benchmark-roadmap.md, Stage N — on plan completion, tick the
> stage and re-validate later stages against what shipped.

## Completion

When every stage is ticked, re-run the gap rubric over R1–R26 of `specs/completed/nsw-benchmark.md`, with a path:line or test name for each verdict and the stage plan that built it. Each unmet requirement becomes a new stage or a written deferral.

### Completion audit (2026-12-31)

Run by Claude after Lowell signed off Stage 7. **No requirement is unmet:** 23 are implemented as specified, and 3 are implemented differently by a plan decision that Lowell approved. So the audit adds no stage and no deferral.

| Req | Verdict | Evidence | Plan | Note |
|---|---|---|---|---|
| R1 | implemented-as-specified | `reports/nsw/DEVIATIONS.md`, "After G5" (19 rows); `reports/nsw/ACCESS_LOG.md` | all | Each row for a run that loads outcomes was committed before its load (commit times against log times). |
| R2 | implemented-as-specified | `tests/test_region_stat.py:62`; `reports/nsw/results/new_estimates.md:173` | 3 to 7 | The benchmark is recomputed on R_P. |
| R3 | implemented-as-specified | `specs/nsw-refrences.md:59` | 4 to 6, 9 | No entry carries *confirm*. The report names none of the unread leads. |
| R4 | implemented-as-specified | `git diff nsw-design-freeze-v1` on `DESIGN_MEMO.md` is empty; `BLINDED_STATEMENT.md` has one commit; the sign-off lines above | all |  |
| R5 | implemented-as-specified | `reports/nsw/REPORT.md:477`; `tests/test_readings.py:40` | 4 |  |
| R6 | implemented-as-specified | `reports/nsw/REPORT.md:486`; `tests/test_readings.py:32`; `tests/test_second_readings.py:68` | 4 | The smallest margin for equivalence was added on 2026-12-31. |
| R7 | implemented-differently | `reports/nsw/REPORT.md:125`, `:845`; `tests/test_readings.py:69`; `tests/test_second_readings.py:50` | 4 | Spec: each placebo interval gets a second reading. Built: the PSID-1 placebo on R_P,psid gets none, because its verdict is withheld (plan 4, D4). |
| R8 | implemented-differently | `src/nsw_causal/lower_bound.py:125`; `tests/test_lower_bound.py:151`; `reports/nsw/results/lower_bound.md:42` | 4 | Spec: from the existing replicates. Built: the A2 refit is repeated with the same seed and checked against them, with two outcome loads (plan 4, D2 and D3). |
| R9 | implemented-as-specified | `reports/nsw/REPORT.md:59`, `:354`, `:832` | 4 |  |
| R10 | implemented-as-specified | `reports/nsw/REPORT.md:613`; `tests/test_readings.py:79` | 4 | The caveat follows Lowell's ruling of 2026-12-07. |
| R11 | implemented-as-specified | `reports/nsw/REPORT.md:618`, `:839`; `tests/test_readings.py:84` | 4 |  |
| R12 | implemented-as-specified | `reports/nsw/results/prediction_rules.md:21`; `tests/test_scoring.py:33`, `:42` | 4 | 40 of 49 under the two-tier rule, 37 of 49 under the first. |
| R13 | implemented-as-specified | `src/nsw_causal/benchmarks.py:39`; `tests/test_benchmarks.py:69`; `reports/nsw/REPORT.md:506` | 5 |  |
| R14 | implemented-as-specified | `src/nsw_causal/benchmarks.py:21`; `tests/test_benchmarks.py:36`; `reports/nsw/REPORT.md:508` | 5 |  |
| R15 | implemented-as-specified | `src/nsw_causal/dr.py:30`; `tests/test_dr.py:22`; `reports/nsw/REPORT.md:625` | 5 |  |
| R16 | implemented-as-specified | `reports/nsw/results/new_estimates.md:173`; `reports/nsw/REPORT.md:632` | 5 |  |
| R17 | implemented-as-specified | `reports/nsw/results/a5_both.md:50`, `:63`, `:74`; `tests/test_a5_het.py:68`, `:222` | 5 | The retransformation does not explain the −\$1,488. The cause of the further −\$1,478 shift is an open deferred item. |
| R18 | implemented-differently | `src/nsw_causal/frw.py:42`; `tests/test_frw_run.py:343`; `reports/nsw/results/frw.md:91`, `:159` | 6 | Spec: all arms. Built: A5 is left out, because its interval is a posterior (plan 6, D1). |
| R19 | implemented-as-specified | `src/nsw_causal/sharp.py:166`; `tests/test_sharp.py:212`, `:217`; `reports/nsw/results/sharp_bounds.md:62` | 6 |  |
| R20 | implemented-as-specified | `src/nsw_causal/block_calibration.py:119`; `tests/test_block_calibration.py:110`; `reports/nsw/results/block_calibration.md:87` | 6 |  |
| R21 | implemented-as-specified | `src/nsw_causal/odds_region.py:147`; `tests/test_odds_region.py:39`; `reports/nsw/results/odds_region.md:72` | 7 | The frozen region files are unchanged. |
| R22 | implemented-as-specified | `reports/nsw/REPORT.md:1160`; `reports/nsw/results/dw_no74.md:63`; `tests/test_sampledef.py:171` | 3 |  |
| R23 | implemented-as-specified | `reports/nsw/results/early_assignment.md:3`; `tests/test_sampledef.py:92`; `reports/nsw/REPORT.md:1181` | 3 | The files do not identify the men, so the requirement is dropped, as it allows. |
| R24 | implemented-as-specified | `reports/nsw/sim/stage6/TABLE.md:55`, `:177`, `:244`, `:278`; `tests/test_simpipe_table.py:376`; `reports/nsw/REPORT.md:705` | 8 | The sensitivity-interval coverage is shown at Λ = 1 only. Lowell ruled on 2026-12-31 that this discharges the open item. `e_low` runs at about twice the real effective sample size. |
| R25 | implemented-as-specified | `reports/nsw/REPORT.md:57`, `:183`, `:506`, `:607`, `:672`, `:1092`, `:1314`; `specs/completed/nsw-benchmark-methodology.md:219`, `:220`, `:267`, `:282`, `:441`, `:462`, `:489` | 9 |  |
| R26 | implemented-as-specified | `specs/deferred_items.md`, § 4-nsw-benchmark, first item | 4 | Open by design: it waits for a run with unopened outcomes. |

The Verification section of `specs/completed/nsw-benchmark.md` has 12 bullets. Three need a note:

- **Fractional-random-weight agreement on CPS-SSA-1: not met in full.** 86 of the 88 endpoint checks hold (`reports/nsw/results/frw.md:177`). The two that fail are the 90% upper ends of the benchmark and of the adjusted benchmark on R. Plan 6, D7 records such a miss as a finding and not as a stop, and the report states it (`reports/nsw/REPORT.md:219`). Lowell signed off Stage 4 with it.
- **Every added number carries *exploratory* and names its region: sampled, not checked in full.** Each stage review read its own report blocks. This audit read the blocks that it cites.
- **Coverage of the sensitivity interval:** see R24 above.

This audit did not rerun any analysis that loads outcomes.
