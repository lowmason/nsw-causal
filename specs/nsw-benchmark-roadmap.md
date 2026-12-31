# NSW benchmark: roadmap for the exploratory additions

> For agentic workers: REQUIRED SKILL: derive-roadmap — resume via its
> reconcile step; route each unticked stage per its ROUTING line; never plan
> this document wholesale.

Source spec: `specs/nsw-benchmark.md`. Partition approved by Lowell on 2026-12-07, with the defaults of the four questions below. R1–R4 bind every stage: a DEVIATIONS row before each outcome load, the label *exploratory*, and Lowell's sign-off before the next stage.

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
| R25 | missing | targets at `specs/nsw-benchmark-methodology.md:219`, `:220`, `:267`, `:282`, `reports/nsw/REPORT.md:520` | Remaining REPORT targets located in the stage. |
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

## Stage-spec stamp

Every stage spec's Rollout note, and every stage plan header, carries:

> Roadmap: specs/nsw-benchmark-roadmap.md, Stage N — on plan completion, tick the
> stage and re-validate later stages against what shipped.

## Completion

When every stage is ticked, re-run the gap rubric over R1–R26 of `specs/nsw-benchmark.md`, with a path:line or test name for each verdict and the stage plan that built it. Each unmet requirement becomes a new stage or a written deferral.
