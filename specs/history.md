# Development history

## 1-nsw-benchmark-spec — 2026-12-06
Plan: specs/plans/completed/1-nsw-benchmark-spec.md · Spec: specs/nsw-benchmark-spec.md (live)

Differences from the design:
- Ruling (Task 2): SHA256SUMS keeps bare file names — check runs as (cd data/raw/nsw && shasum -a 256 -c SHA256SUMS); later tasks cite that form — cost if wrong: plan's root-relative command fails
- Ruling (Task 3): adopt refs/heads/main: for the control lock despite plan text `main:` — plan Review Focus 2 and CLAUDE.md ("must be on main") need only the branch to satisfy the lock; not a scope fence — cost if wrong: none beyond one token
- Ruling (Task 3): (unclear) keep plan test refusing a feature-only commit though spec:178 says "committed in git" — plan reading is stricter and fails closed, and CLAUDE.md says lock commits must be on main — cost if wrong: statement must be on main before controls open. Settled at the completion gate: Lowell kept the main-only lock (2026-12-06).
- Ruling (Task 7): (unclear) the spec's "default rule" (spec:187) applies when Q2 finds RE75 includes post-assignment months, which is Task 8's re75_post case, while Task 8's Q2Case 'default' means the spec as written. Because Smith-Todd could not be read, Q2 stays *confirm*; the audit presents both readings and names one case with its reason, and Lowell decides at L1 — cost if wrong: Lowell sees the name clash and rules
- Ruling (Task 9): threat row 2 leaves levels arms unsigned though spec §5.1 (spec:112) says levels arms expected biased downward — row stays unsigned but must state the departure and cite §5.1, with no prediction — cost if wrong: Lowell's scenario (g) prediction is pre-empted or the departure goes unnoticed
- Ruling (Task 9): D4 (~292 prose words) and D6 (~268, 317 with table) stay slightly over the half-page cap — each keeps all required §7.3 sub-asks and renders near half a page with display math — cost if wrong: Lowell sees a long derivation
- Ruling (Task 13): A3 drops are recorded in info['dropped'] only, no log line — spec §7.4 "log each drop, and report it" is met by the tables that carry info['dropped'] (Tasks 16, 20, 22 must print it) — cost if wrong: a silent drop in a later table
- Ruling (Task 16): plan Step 5's "A0–A4 unbiased in (a)" is read as A1–A4 — the plan's own test says A1–A4 and A0 is the unadjusted mean, biased by design — cost if wrong: Lowell sees A0 reported biased in (a) and may expect otherwise
- Ruling (Task 16): trim.fit_logistic gained Newton finishing and LogisticConvergenceError (Task 11 file, outside Task 16's Files block) — A2 could not run on the real frame without it; reviewer found it narrow and correct — cost if wrong: none beyond scope creep
- Ruling (Task 19): drop the A4 clause of test_scenario_d_both_models_misspecified — memo:542 "The section gives forms only. It says nothing about how any arm will do in them", and spec §8.1 "Score the memo's predictions against the table" make arm performance a scored forecast, not a unit-test assertion; the A1 and A2 bias beyond 3 MC SE assertions stay — cost if wrong: the plan's Kang-Schafer claim is not unit-tested; Task 20 scores it. Flag to Lowell at L4, with memo:790 wording (AE coefficient 0.01 is the outcome's; the membership 0.02 was the one the memo invited him to scale).
- Ruling (Task 21): Task 21 writes its printed tables (counts, stability, ESS, std diffs, A3 drops, D-3 candidates) to reports/nsw/figures/design_tables.md — percent scripts store no output and Lowell reviews at L5; the figures/ dir is in the Files block — cost if wrong: one extra tracked file
- Deviation (Task 2): the digest check runs inside `data/raw/nsw`, because `SHA256SUMS` keeps bare file names. Source: plan, Task 2.
- Deviation (Task 3): the control lock reads `refs/heads/main:`, not `main:`. Source: plan, Task 3.
- Deviation (Task 9): D4 and D6 run slightly over the half-page cap. Source: plan, Task 9.
- Deviation (Task 16): `trim.fit_logistic` gained a Newton finishing step, outside the task's Files block. Source: plan, Task 16.
- Deviation (Task 16): "A0–A4 unbiased in (a)" was read as A1–A4. Source: plan, Task 16.
- Deviation (Task 19): the A4 clause of the scenario (d) test was dropped. Source: plan, Task 19.
- Deviation (Task 20): the score rule has two tiers, and the placebo sign is scored at G4, not G2. Source: plan, Task 20.
- Deviation (Task 21): the stability rule counts NSW men only, and BART runs 2,000 draws and 2,000 warmup. Source: plan, Task 21.
- Deviation (Task 21): tables are also written to `reports/nsw/figures/design_tables.md`. Source: plan, Task 21.
- Deviation (Task 22): the draft also records the placebo rule, the N25 rebuild recipe, explicit G4 seeds and group keys, and CI_Λ at 95%. Source: plan, Task 22.
- Deviation (Task 22): the PR was rebase-merged, so the tag points at `4d753a9`, not at a squash commit. Source: plan, Task 22.
- Deferred: 5 items. Source: specs/deferred_items.md, § 1-nsw-benchmark-spec.
