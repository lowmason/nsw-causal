# Stage 7: Wording Corrections Implementation Plan

**Status: COMPLETE (2026-12-31)** — executed via executing-plans; deferred items in specs/deferred_items.md, or specs/completed/deferred_items.md once archived

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task via executing-plans (inline, recommended at the handoff) — or subagent-driven-development if Lowell chooses it. Steps use checkbox (`- [ ]`) syntax for tracking.

> Roadmap: specs/nsw-benchmark-roadmap.md, Stage 7 — on plan completion, tick the
> stage and re-validate later stages against what shipped.

**Goal:** Correct the sentences listed in requirement 25 (R25), bring the README, brief and `CLAUDE.md` up to date with Stages 1 to 6, and clear the *confirm* marks that rest on sources Lowell supplies.

**Architecture:** The source-independent wording is already written as two copy patches, which Lowell approves with this plan. One small code change updates the explanatory text of the Stage 6 table, which is then rebuilt from committed results. The last task waits for three sources, so it does not hold up the rest.

**Tech Stack:** Python 3.13, uv, Polars 2.x, pytest, ruff, git patches.

**Spec:** `specs/nsw-benchmark.md` (R25; R3; Verification bullet "`specs/nsw-refrences.md` lists each newly cited work, and none of them still carries *confirm*"). Also `specs/deferred_items.md` §§ 3 to 8, the Stage 7 items.

## Outline

1. The Stage 6 table's explanation says that the 5.5% rate is read as a false alarm. Its numbers and marks stay.  (Task 1)
   Check: the rebuilt table differs from the old one only in one paragraph and two provenance lines.
   Needs you: none
2. The report carries the seven corrections, your two reading rulings, current sign-offs, and complete lists of runs and seeds.  (Task 2)
   Check: read the report patch. Every number in it is already in the report or its source files.
   Needs you: approve the report patch
3. The methodology description, README, brief, project instructions, reference list and two small file notes match the report.  (Task 3)
   Check: read the documents patch. The README names every later analysis, and the JAMA correction is no longer marked unread.
   Needs you: approve the documents patch
4. The three remaining unread sources are read, and each claim that rests on them is checked.  (Task 4)
   Check: the reference list has no *confirm* mark left for them, or you have a written finding to rule on.
   Needs you: copies of the three sources

**Scope:** in: wording, pointers, one explanatory paragraph in the table builder, *confirm* marks that rest on the three sources · out: any rerun that loads outcomes, any new number, the freeze, the memo, the predictions, the blinded statement, the region files, and the R1 to R26 completion check, which follows this plan

## Open for plan review

1. Should the table's "[correct]" marks change with your false-alarm ruling? Default: no. The marks follow a rule set before the run, and changing it now would alter a rule after its results were seen. Only the explanation changes. Other choice: mark "agrees within delta" as correct for the sound design. (Task 1)
2. The retired Stage 6 spec says "about 1,300" twice. Default: correct the scenario table only, and give the realized 521 there. The other sentence describes the frozen simulation, which never trims, and is right as written. Other choice: leave both. (Task 3)
3. The report asked whether a per-replication overlap table is wanted. Default: no, because every value is in the committed phase 2 files. Other choice: print one. (Task 2)
4. Four other *confirm* marks in the report do not rest on your three sources: Dehejia's standard error, two misprints in Imbens and Xu, and the values read from their Figure B3. Default: they stay, because they flag doubts about other authors' printed figures. Other choice: a separate task to settle them. (Task 4)
5. Franklin et al. (2020), the original source of the agreement measures, is unread but not cited as support. Default: leave it so. Other choice: supply it with the other three. (Task 4)

## Global Constraints

- R25: "Each sentence below is corrected where it stands, in `reports/nsw/REPORT.md` and in `specs/nsw-benchmark-methodology.md`."
- No outcome load. `reports/nsw/ACCESS_LOG.md` keeps 29 `granted` rows. Never print rows of `data/raw/nsw/*.txt`.
- Unchanged: `reports/nsw/DESIGN_FREEZE.md`, `DESIGN_MEMO.md`, `BLINDED_STATEMENT.md`, and every file in `data/`. R4: the predictions and the blinded statement are never edited.
- No number, verdict or label changes. Every post-G5 result keeps *exploratory*.
- The reference file keeps its spelling, `specs/nsw-refrences.md`.
- `TABLE.md` stamps a branch SHA, so the branch merges with a merge commit, never a squash or a rebase.
- Prose follows plain technical English: short sentences, active voice, no semicolons.
- Style: ruff, two-space indentation, single quotes, line length 100.

## Review Focus

1. **A changed number in the rebuilt table.** A reader expects the same rates. Pinned in Task 1, Step 5.
2. **A table rebuilt without its trimming files.** `reports/nsw/sim/stage6/phase1/` is gitignored and absent from a fresh worktree. Pinned in Task 1, Step 1.
3. **A *confirm* mark removed without a read.** Pinned in Task 4, Steps 2 and 6: marks go source by source.
4. **A source that contradicts the project.** Pinned in Task 4, Step 3: stop and ask Lowell.
5. **A supplied copy committed to a public repository.** Pinned in Task 4, Step 1.

## Decisions

- **D1** (owner, plan review, 2026-12-31): scenario `e_low` keeps k = 1.5. No rerun. The report states the limit beside its rates. Applied in: Task 2.
- **D2** (owner, plan review, 2026-12-31): the headline reading of A2's 5.5% "inconsistent + agrees" rate in `a_low` is a false alarm. Applied in: Tasks 1 and 2.
- **D3** (owner, plan review, 2026-12-31): the Λ = 1 test discharges the open item of R24, with the claim narrowed to Λ = 1. Applied in: Task 2.
- **D4** (owner, plan review, 2026-12-31): Lowell supplies copies of the unread works. The JAMA correction needed none: it is open at PMC and was read in full on 2026-12-31. Applied in: Tasks 3 and 4.

---

### Task 1: The table's explanation of the false-alarm reading

**Files:**
- Modify: `src/nsw_causal/simpipe_table.py:535-537`
- Modify: `reports/nsw/sim/stage6/TABLE.md` (by the script only)
- Test: `tests/test_simpipe_table.py:559-560` (`test_render_a2_roles_and_q_grid`)

**Interfaces:**
- Consumes: `render(rows, phase1_meta, header) -> str`, unchanged signature.
- Produces: the sentence "read as a false alarm" in `TABLE.md`, which Task 2's report text describes. `correct_outcome` and every mark stay as they are.

- [x] **Step 1: Check the inputs**

Run: `find reports/nsw/sim/stage6/phase1 -name 'meta-*.parquet' | wc -l`
Expected: 120. If it is 0, this is a fresh worktree: copy the `phase1` folder of a checkout that has it to the same path here (it stays gitignored). Do not pass `--phase1` instead: it writes an absolute path into the table. If no checkout has the folder, stop. Do not rerun phase 1 (about 35 hours).

- [x] **Step 2: Change the test's two assertions**

```python
  assert 'the headline reading is the role column' in bias
  assert 'is read as a false alarm' in bias
  assert 'Both readings are in the verdict rates.' not in bias
```

These replace the two assertions at lines 559 and 560.

- [x] **Step 3: Run it to see it fail**

Run: `uv run pytest tests/test_simpipe_table.py::test_render_a2_roles_and_q_grid -v`
Expected: FAIL on the first new assertion.

- [x] **Step 4: Replace the last sentences of the paragraph in `render`**

The text from "For a sound design" to "verdict rates." becomes:

```python
    'rates are not read as false alarms. For a sound design whose bias counts as nonzero under '
    'D4, "inconsistent + agrees within delta" is marked correct, but the headline reading is '
    "the role column: that outcome is read as a false alarm (Lowell's ruling, 2026-12-31).",
```

Run: `uv run pytest tests/test_simpipe_table.py -q && uv run ruff format --check . && uv run ruff check .`
Expected: all pass. Then commit, so that the rebuild runs on a clean tree:

```bash
git add src/nsw_causal/simpipe_table.py tests/test_simpipe_table.py
git commit -m "docs(sim6): the table reads A2's 5.5% as a false alarm (plan 9, D2)"
```

- [x] **Step 5: Rebuild the table and check the diff**

Run: `uv run python scripts/nsw_sim_pipeline_table.py --out reports/nsw/sim/stage6/TABLE.md && git diff --numstat reports/nsw/sim/stage6/TABLE.md`
Expected: `2	2	reports/nsw/sim/stage6/TABLE.md` (the Git SHA line and the paragraph). Any changed table row means stop.

- [x] **Step 6: Commit**

```bash
git add reports/nsw/sim/stage6/TABLE.md
git commit -m "docs(sim6): TABLE.md rebuilt with the false-alarm reading"
```

### Task 2: Apply the report patch

**Files:**
- Modify: `reports/nsw/REPORT.md`, `reports/nsw/DEVIATIONS.md` (by `specs/plans/9-copy-report.patch` only)

**Interfaces:**
- Consumes: Task 1's table text.
- Produces: the DEVIATIONS row of 2026-12-31, the last row of "After G5". Task 4 edits `REPORT.md` after this patch.

- [x] **Step 1: Check and apply**

> Deviation: the review after Task 3 found four wording errors in the applied text. `472e543` fixes them. The main one is the limit of the Λ = 1 test: CI_Λ could be too narrow above Λ = 1, not too wide.

Run: `git apply --check specs/plans/9-copy-report.patch && git apply specs/plans/9-copy-report.patch`
Expected: no output. If it fails, stop: re-cut the patch and get Lowell's approval.

- [x] **Step 2: Check the wording and the counts**

Run: `grep -cE 'has not yet reviewed|Differencing does better|fit that pattern|Read as the sound design' reports/nsw/REPORT.md`
Expected: `0`

Run: `awk '/After G5/{p=1} p' reports/nsw/DEVIATIONS.md | grep -cE '^\| 20'`
Expected: `18`, the count that the report states.

Run: `grep -c granted reports/nsw/ACCESS_LOG.md`
Expected: `29`

- [x] **Step 3: Commit**

```bash
git add reports/nsw/REPORT.md reports/nsw/DEVIATIONS.md
git commit -m "docs(report): wording corrections of requirement 25 and Stage 6 rulings (plan 9)"
```

### Task 3: Apply the documents patch

**Files:**
- Modify: `specs/nsw-benchmark-methodology.md`, `specs/nsw-refrences.md`, `specs/completed/nsw-benchmark-stage6-simulation.md`, `README.md`, `CLAUDE.md`, `reports/nsw/BRIEF.md`, `reports/nsw/results/odds_region.md` (by `specs/plans/9-copy-docs.patch` only)

**Interfaces:**
- Consumes: the report section names after Task 2.
- Produces: the reference list with the JAMA correction read. Task 4 edits the same file after this patch.

- [x] **Step 1: Check and apply**

Run: `git apply --check specs/plans/9-copy-docs.patch && git apply specs/plans/9-copy-docs.patch`
Expected: no output. If it fails, stop, as in Task 2.

- [x] **Step 2: Check the corrected phrases**

Run: `grep -cE 'the pattern expected|validated before use|Its error is a product|which is raking to' specs/nsw-benchmark-methodology.md`
Expected: `0`

Run: `for s in "The 2×2 sample decomposition" "The whole pipeline under simulation" "LaLonde's full male sample"; do grep -c "^##* $s" reports/nsw/REPORT.md; done`
Expected: `1` three times, so each section that the README names exists.

- [x] **Step 3: Run the checks and commit**

Run: `uv run pytest -n 8 -q && uv run ruff format --check . && uv run ruff check .`
Expected: all pass.

```bash
git add specs/nsw-benchmark-methodology.md specs/nsw-refrences.md specs/completed/nsw-benchmark-stage6-simulation.md README.md CLAUDE.md reports/nsw/BRIEF.md reports/nsw/results/odds_region.md
git commit -m "docs: methodology, README, brief and references match the corrected report (plan 9)"
```

### Task 4: Read the three supplied sources

Gated: starts when Lowell gives the location of the files. Sources that have not arrived keep their *confirm* marks, and Lowell rules at the completion gate whether to wait or to amend the spec's verification line.

**Files:**
- Modify: `specs/nsw-refrences.md`, `specs/nsw-benchmark.md:38`, `reports/nsw/REPORT.md`, `reports/nsw/results/second_readings.md`, `odds_region.md`, `new_estimates.md`, `sharp_bounds.md` (by hand, no rerun)
- Modify: `scripts/nsw_second_readings.py`, `nsw_odds_region_run.py`, `nsw_new_estimates.py`, `nsw_sharp_bounds.py`, `src/nsw_causal/readings.py:32`, `src/nsw_causal/sharp.py:4` (text only)
- Test: `tests/test_sharp_run.py:270,1093,1366,1445`

**Interfaces:**
- Consumes: the files as Tasks 2 and 3 left them.
- Produces: none for later tasks.

- [x] **Step 1: Keep the copies out of git**

> Deviation: the copies are in `specs/pdfs/` of the main checkout, inside the repository folder. Git ignores that folder, and no PDF was committed.

Read the files where Lowell put them, outside the repository. Run `git status --short` and expect no PDF. Never commit one.

- [x] **Step 2: Read each source against its claim**

| Source | Claim to check |
|---|---|
| Steiner and Wong (2018), read in full | The four outcomes (equivalence, difference, trivial difference, indeterminacy) and their definitions match the mapping in `src/nsw_causal/readings.py:24` |
| LaLonde (1986), note 6 in the AER version | The net-of-transfer cost per trainee is \$2,700, and in which year's dollars |
| Correction to Dorn and Guo (2023) | Whether it changes the estimator, the quantile model or the tie rule, parts (a) to (c) of their entry in `specs/nsw-refrences.md` |

- [x] **Step 3: Stop if a source disagrees**

Stop and ask Lowell when the \$2,700 or its dollar year differs, when an outcome is defined differently, or when the correction touches a formula used in `src/nsw_causal/sharp.py`. Those are analysis changes, not wording. Do not edit around them.

- [x] **Step 4: Update the reference entry of each source read**

Replace its *confirm* text with the date, what was read, and the page or note that supports the claim.

- [x] **Step 5: Clear only the marks that rest on that source**

> Deviation: in `sharp_bounds.md` the hand-edit note shares an existing line, because the report cites that file by line number. The last row of `DEVIATIONS.md` also records the removed marks.

Find them with `grep -rn 'confirm\*' reports/nsw/REPORT.md reports/nsw/results scripts src tests specs/nsw-benchmark.md`.
- LaLonde: each `\$1,350 (*confirm*)`, and the `confirm against LaLonde` notes.
- Steiner and Wong: the "only its abstract was read" notes.
- Dorn and Guo: each "unread (*confirm*)" becomes "read on <date>", with one sentence on what it changes. Update the snippets of `tests/test_sharp_run.py` at lines 1093, 1366 and 1445 first, and see them fail. Line 270 checks the DEVIATIONS row, which is a record and stays.

Add one line to the header of each results file edited by hand: `Edited by hand on <date> (plan 9): *confirm* removed after the source was read. No number changed.`

- [x] **Step 6: Check what is left**

Run: `grep -n 'confirm\*' reports/nsw/REPORT.md`
Expected, when all three sources were read: only Dehejia (2005), the two printed discrepancies of Imbens and Xu, and the Figure B3 readings.

Run: `uv run pytest -n 8 -q && uv run ruff format --check . && uv run ruff check .`
Expected: all pass.

- [x] **Step 7: Commit**

> Deviation: Lowell then asked for a note on two differences from Steiner and Wong (`77abf2e`). The final review corrected its wording.

```bash
git add specs/nsw-refrences.md specs/nsw-benchmark.md reports/nsw src scripts tests
git commit -m "docs(refs): unread sources read and their confirm marks cleared (plan 9)"
```

## Handoff to later stages

None: last stage.
