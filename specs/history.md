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

## 2-nsw-benchmark-spec — 2026-12-07
Plan: specs/plans/completed/2-nsw-benchmark-spec.md · Spec: specs/nsw-benchmark-spec.md (live)

Differences from the design:
- Ruling (Task 2): the synthetic test fixture has about 200 rows, not about 60. Smaller frames made A2, A3 and A6 fail in resamples. Cost if wrong: none, the assertions are unchanged.
- Ruling (Task 2): `outcomes_thousands` also refuses a purpose string that names the controls without `allow_control=True`. Lowell accepted it at L7 (D1(c)).
- Ruling (Task 4 → Task 6): the memo row 6 ceiling check was added to the sensitivity notebook, so it needed no extra outcome load. Lowell accepted it at L7 (D1(b)).
- Ruling (Task 7): the ATT-conditions text in `ovb.md` follows spec line 345, not the plan's either/or wording. The Cinelli-Hazlett citations are §4.3.1 and §4.4, not §4.2 and §6. Lowell accepted both at L7 (D1(a), D1(e)).
- Ruling (Task 7): a commit rewrite orphaned two SHAs that `ACCESS_LOG.md` cites. The branch was reset to the original commits, and the Sonnet trailers stand (D1(f)). Lesson: never rewrite a commit that a results file or the access log cites.
- Ruling (Tasks 8 and 11): G4 and G5 merged with merge commits (fce01f9, 89410fc), not the plan's rebase-merge. A GitHub rebase-merge writes new SHAs and would orphan every head that the access log and the results files cite.
- Ruling (Task 9): the A5 control-mean draws were not saved in G4. Step 6 refit the two-part model with the frozen seeds, and it reproduced `a5.md` exactly.
- Ruling (Task 11): plan rule G10 withheld the PSID-1 placebo verdict, because A2 failed in 44 of 2,000 replicates on R_P,psid. Lowell ruled at L8 that it stays withheld. `DEVIATIONS.md` records it as *exploratory*, because freeze §4 alone would give "material discrepancy".
- L7 rulings (Lowell): item 2 is a hit. The A5 ATT and its intervals are *exploratory*. No cut was made.
- L8 rulings (Lowell): item 1 is a hit and item 3 is a miss. PSID-1 ran. The page-one sensitivity reading stands. The `CLAUDE.md` update was approved. The Codex review was skipped.
- Deviation (Task 10): the Done-means checklist and the `CLAUDE.md` proposal went to the plan workspace, not a PR description draft. Source: plan, Task 10.
- Deferred: 3 items. Source: specs/deferred_items.md, § 2-nsw-benchmark-spec.

Closed earlier deferred items:
- "`a5.predictive_check` in `src/nsw_causal/a5.py` defaults to `seed=0`." Closed by Task 1 (the seed is keyword-only with no default, logged in `DEVIATIONS.md`).
- "The freeze does not say which source governs if the code in `src/nsw_causal/` and the frozen text ever disagree." Closed by plan decision D4 (the frozen text wins).

## nsw-benchmark-spec complete — 2026-12-07

- After plan 2 retired, Lowell asked Claude to draft the comparison with Imbens and Xu (spec line 362). It is in `reports/nsw/REPORT.md`, section "Comparison with Imbens and Xu", with short blocks on page one, beside the blinded statement and in "Limitations", plus `BRIEF.md` and the README (PRs 15 to 21).
- Their trimmed samples are 1:1 matched (163 treated and 163 CPS men, 80 and 80 PSID men), so every comparison sets the two studies side by side, each on its own population.
- Lesson: their tutorial page and their stored data disagreed with a fetch summary on which sample Table B1 uses. The row counts of `trimmed.RData` settled it. Check summaries of outside work against the source.
- The spec is marked COMPLETE in place, not moved to `specs/completed/`: results files cite it by path and line number. The deferred item for the comparison is ticked.


## 3-nsw-benchmark — 2026-12-07
Plan: specs/plans/completed/3-nsw-benchmark.md · Spec: specs/nsw-benchmark.md (live) · Roadmap: specs/nsw-benchmark-roadmap.md, Stage 1

Differences from the design:
- Ruling (Task 1): the plan test test_real_covariates_are_consistent cannot pass: tests/conftest.py _block_real_raw_files (a blinding guard) makes np.loadtxt refuse data/raw/nsw. Guard left unchanged. The test is dropped; the Step 6 script raises RuntimeError if any group is not consistent (the plan's own 'stop, reading is wrong' condition). Flag to Lowell at the Task 1 checkpoint.
- Deviation (Task 1): the controller took the Step 8 checkpoint. The answer was no, so R23 is dropped. Source: plan, Task 1.
- Deviation (Task 2): `test_failed_fit_gives_nan` fakes `a2_odds` only on the A2-width basis, because `a6_cdid` calls `a2_odds` too. Source: plan, Task 2.
- Deviation (Task 3): the final review added a fix round on three more places in `REPORT.md` (access-log count, failed-replicate note, run index and digests). Source: plan, Task 3.
- Deferred: 4 items. Source: specs/deferred_items.md, § 3-nsw-benchmark.

## 4-nsw-benchmark — 2026-12-07
Plan: specs/plans/completed/4-nsw-benchmark.md · Spec: specs/nsw-benchmark.md (live) · Roadmap: specs/nsw-benchmark-roadmap.md, Stage 2

Differences from the design:
- Ruling, contradicts spec (Task 3): finding 2 (R10 caveat) — limit the 'A2 also conditions on 1974 earnings' caveat to R and R_psid; for R_L and R_N say A2 conditions on re75 and demographic terms only, and still say the reading is suggestive — spec line 46's sentence is false where A2 has no re74 (lalonde.md:8, dw_no74.md:9), and the spec's purpose (conditions not exact, intervals overlap) still holds — cost if wrong: report text differs from spec wording; flag to Lowell at sign-off. Superseded: Lowell's reword (the decision below) set one caveat on all four regions.
- Ruling (Task 4): plan test test_far_benchmark_rejects_at_one_and_accepts_later — keep every assertion line as written; change only the fixture constant 'far gap' from 1.5 to 1.3 (prose in the brief, not plan code) — the plan's 1.5 gives T+ = -2.115 at Lambda=3 so the plan's own assertion cannot hold; spec line 44 ('smallest Lambda at which the interval contains the benchmark') fixes no gap size; gap 1.3 gives bound 2.4238 and satisfies both clauses — cost if wrong: the test fixture differs from the brief's prose; no assertion weakened
- Ruling (Task 4): finding 2 (non-monotone bound between grid points) — not added to lower_bound; the plan assigns the monotonicity check to Task 5 Step 5 item 5 (reject along GRID never turns back to True; stop and report) and Review Focus 4, and mandates _smallest_lambda (shared with the frozen bracketing rule G7) — cost if wrong: a non-monotone dip strictly between grid points would go unseen; T is smooth in Lambda so this is unlikely; Task 5 reports the grid table
- Ruling (Task 5): finding 1 (b-hat digit vs record) — add one explanatory sentence by hand to BOTH scripts/nsw_lower_bound.py (result_section text) and reports/nsw/results/lower_bound.md, identical wording, NO rerun (a rerun re-loads outcomes and adds access-log rows, which needs a new DEVIATIONS row) — the change is text only, no number changes — cost if wrong: file is not byte-reproducible from the script with the header SHA line; the sentence is identical so a future rerun reproduces it
- Ruling (Task 7): finding 2 (R_L/R_N 'conditions still do not hold exactly' unsupported) — keep the wording; it matches second_readings.md (committed Task 3 output) and my earlier R10 ruling, and deferred item 3 already hands the spec line 46 wording to Lowell — a rewrite would need a script, test and mutant change — cost if wrong: one unsupported sentence on R_L and R_N until Lowell rules at sign-off; flag it in the final report. Task 7 finding 1 (add *confirm* after $1,350 at REPORT.md:586 and :628) and finding 3 (add-only update of the 15->17 access-log count and three Stage 2 script rows in 'Commands and runs', REPORT.md ~875-907) go to a fix round. Superseded: Lowell's reword (the decision below) removed this wording.
- Ruling (final review): finding 2 (Ding-Li caveat reason) — keep the REPORT, script and results wording on R and R_psid because it is spec line 46's own sentence; correct deferred item 3 so Lowell rules on all four regions with the fact that A6's phi_D keeps the 1974 terms (so conditioning on re74 is not what separates R and R_psid from R_L and R_N) — cost if wrong: the report keeps a spec-mandated reason that the final reviewer doubts on every region until Lowell rules at sign-off. Final review finding 1 (REPORT.md:798 stale count of post-G5 analyses) goes to a fix round, add-only. Superseded: Lowell's reword (the decision below) replaced this wording.
- Decision (spec amendment): at the Stage 2 sign-off, Lowell ruled that the Ding and Li caveat of requirement 10 reads "conditions not checked" on R, R_psid, R_L and R_N, and spec line 46 was amended in place. Source: commit 750e216, logged first in `reports/nsw/DEVIATIONS.md` (37292d7).
- Deviation (Task 1): Steiner and Wong (2018), LaLonde (1986) note 6 and the JAMA correction to Wang et al. (2023) stay *confirm*, and Franklin et al. (2020) is unread. Source: plan, Task 1.
- Deviation (Task 1): a review fix round added commit c45c78c to `specs/nsw-refrences.md`. Source: plan, Task 1.
- Deviation (Task 3): the R10 caveat was split by region in review, then reworded on all four regions after the sign-off. Source: plan, Task 3.
- Deviation (Task 4): the far-gap fixture is 1.3, not 1.5, and the near case is `NEAR = -0.3`. Source: plan, Task 4.
- Deviation (Task 4): more `ValueError` guards, and an `inside` column on the pattern rows of `support_inclusion`. Source: plan, Task 4.
- Deviation (Task 5): the R_psid overlap check ran after the `treated, cps` load, and the script has a `--dry-run` mode. Source: plan, Task 5.
- Deviation (Task 5): the Task 5 commits carry the trailer `Claude Opus 5.5`, not the briefed Sonnet line. They were not amended, because the access log cites 673481e. Source: plan, Task 5.
- Deviation (Task 5): internal validity cites memo D2 and spec §6.3, because the memo has no §6.3. Source: plan, Task 5.
- Deviation (Task 7): three more report blocks (page one, the Imbens and Xu comparison, "Limitations") and fix-round lines in "Commands and runs", the access-log paragraph and "Deviations". Source: plan, Task 7.
- Deviation (Task 7): the Λ\* sites were found with a grep for the escaped star. Source: plan, Task 7.
- Deviation (Task 7): the deferred section holds three items beyond R26. Source: plan, Task 7.
- Deviation (Task 7): after the sign-off, the R10 caveat was reworded in four files, and the completion gate fixed the 2×2 clause of the status paragraph. Source: plan, Task 7.
- Deferred: 7 items. Source: specs/deferred_items.md, § 4-nsw-benchmark.

Closed earlier deferred items:
- "Lowell signs off Stage 1 (plan 3, Task 3 Step 5, roadmap exit R4). He reviews the "The 2×2 sample decomposition" subsection of `reports/nsw/REPORT.md` and the two results files `reports/nsw/results/early_assignment.md` and `reports/nsw/results/dw_no74.md`. Stage 2 waits on this. Size: quick-fix. Revisit if: Lowell has read the subsection. Done when: Lowell's sign-off is recorded, and Stage 2 of `specs/nsw-benchmark-roadmap.md` is planned." (deferred by 3-nsw-benchmark).
- "The Ding and Li caveat of `specs/nsw-benchmark.md` requirement 10 (line 46), the reason the bracketing reading is suggestive. Size: quick-fix. Done when: Lowell rules on the wording of spec line 46 for all four regions." (deferred by 4-nsw-benchmark).

## 5-nsw-benchmark — 2026-12-08
Plan: specs/plans/completed/5-nsw-benchmark.md · Spec: specs/nsw-benchmark.md (live) · Roadmap: specs/nsw-benchmark-roadmap.md, Stage 3

Differences from the design:
- Ruling: Task 2 plan test test_pseudo_treated_mean_balances_the_controls is wrong, so a fix round replaces its assertion with (a) the logit score identity (1 - p_c) @ bc == p_k @ bk, abs=1e-8, p from expit(phi @ info['beta']), and (b) approximate balance of the odds-weighted comparison means to the controls' means at abs=1e-2 — specs/nsw-benchmark.md:52 says "Arm A2's method and the joint replicates are reused." and frozen A2 is logit maximum likelihood, for which odds-weighted balance is only approximate (miss 2.07e-3 on the fixture; the claim is a property of inverse probability tilting, not of A2) — if wrong, the identity check is weaker than exact balance, but exact balance would need a new weighting method outside the spec.
- Ruling: Task 5 review Declined-to-judge (a5_both.md:76 does not say the control-mean rise from $6,360 to $7,838 is unexamined; seed-3 $300 gate miss not in a5_both.md) — carry both caveats into the Task 6 REPORT block (the plan lets Task 6 write the reading text) — if wrong, the reader of a5_both.md alone sees the shift without the caveat.
- Deviation (Task 2): `test_pseudo_treated_mean_balances_the_controls` asserted exact odds-weighted balance, which holds for inverse probability tilting but not for frozen A2 (logit maximum likelihood). Its assertion is now the logit score identity plus approximate balance at abs=1e-2 (ledger ruling, spec line 52). Source: plan, Task 2.
- Deviation (Task 2): `adjusted_benchmark` raises `LinAlgError` on a rank-deficient control regression, so a singular replicate counts as `fail_or = 1`. Source: plan, Task 2.
- Deviation (Task 3): `RegionDigestError` is imported from `realdata`, and the raw-file digests are checked against `SHA256SUMS`. A review fix made the covariate path read the LaLonde files with `usecols` that leave out `re78`. Source: plan, Task 3.
- Deviation (Task 4): the R13 row was narrowed in place after the loads, to name the 13 columns that assert 1 compares (303ae19). The change touches no number and no date. Source: plan, Task 4.
- Deviation (Task 4): `region_stat` also runs on R_P, so `boot_new_R_P.parquet` stores A2, R13 and R14 columns that nothing reports (disclosed in the R16 row of `DEVIATIONS.md`, 1b7eefd). The placebo statistic's `fail_A2` is kept under a new name. Point values sit in each parquet's metadata as JSON. Source: plan, Task 4.
- Deviation (Task 5): the slow test recovers a slope of 0.513 against a true 0.6, inside the plan's 0.3 to 0.9 margin, because the slope prior N(0, 0.05) shrinks it. Source: plan, Task 5.
- Deviation (Task 5): the gate failed twice. Lowell first chose tighter scales, then centering s0 at the median of the frozen HalfNormal (D3, plan commits 9996999, 97fc4b2). The gate now reads "no heavier tail than the frozen two-part prior", and one of four other seeds misses by \$300. Source: plan, Task 5.
- Deviation (Task 5): the final whole-branch review added `scripts/nsw_a5_het_prior.py`, `results/a5_het_prior.md` and their tests, so that the prior-gate figures can be rerun from the repository (no outcome load, no new DEVIATIONS row). Source: plan, Task 5.
- Deferred: 4 items. Source: specs/deferred_items.md, § 5-nsw-benchmark.

## 6-nsw-benchmark — 2026-12-09
Plan: specs/plans/completed/6-nsw-benchmark.md · Spec: specs/nsw-benchmark.md (live) · Roadmap: specs/nsw-benchmark-roadmap.md, Stage 4

Differences from the design:
- Ruling (Task 2): plan test test_logistic_w_scaling_weights_moves_only_the_intercept uses a saturated design (intercept + cell indicators) because the plan leaves x, s, w undefined and the assert (slopes unchanged, intercept shifts by log 2) holds exactly only for a saturated design — accepted, assert lines unchanged — if wrong: the test checks the property on a design where it is exact, so it cannot catch a bug that only shows with a continuous covariate (the count-weight tests cover that case).
- Ruling (Task 7): concern "the plan's line ranges sensitivity.md:47-65 and psid.md:307-311 miss part of the record (R mean at :45; R_psid shares at :312-316)" — accept the script's wider check (11 values on R, 10 on R_psid, said in the DEVIATIONS row and the results file) — it is stricter than the plan's assert and reads the same frozen numbers — if wrong: nothing; fix the two ranges in the plan text in place at plan completion.
- Ruling (Task 8): new `## 6-nsw-benchmark — 2026-12-09` section in specs/deferred_items.md stays — its two items are accurate (nsw-refrences.md:52 correction at confirm; roadmap:107 Stage 7 exit needs no work at confirm) and the plan's deferral rule puts new open items there — if wrong, Lowell deletes a section at the gate.
- Ruling, contradicts spec (Task 8): spec Verification line 99 (FRW agreement) is not met as written because 2 of 88 D7 rows fail on R — D7 says report failed rows as findings and Lowell rules; the REPORT states both plainly (REPORT:194-205) — if wrong, the stage exit waits on Lowell's ruling, which is the plan's intent.
- Ruling (final review): Task 5 built the Dorn–Guo eq. (33) control-side LP (h in [1/Λ, Λ], two balance moments, refit cutoff, HiGHS, clipped into msm_bounds, short-circuit at Λ = 1) instead of the plan's box-h with a tie rule — the Task 1 read found the paper's sample estimator is this LP (nsw-refrences.md:48-49; Lemma 3: a cutoff at the fitted quantile alone gives a one-sided bound), so the plan's description was wrong and the box-h form cannot be implemented faithfully; Λ = 1 equality and nesting hold by construction and the run asserts both — if wrong: the sharp numbers would follow the wrong estimator and need a rerun with the plan's box-h form. Goes to Lowell at the gate.
- Gate (2026-12-09): Lowell accepted the two D7 findings (spec Verification line 99 counts as met under D7), accepted the linear program of eq. (33), deferred the unread Dorn and Guo correction to Stage 7, and signed off Stage 4 (R4). Source: ledger.
- Deviation (Task 5): `sharp.py` solves every LP through a shared `_highs` helper that retries a non-optimal solve once with presolve on, after the Task 6 preflight found HiGHS status 15 on three replicates of R (fix rounds 3 and 4, af38ac2 and 20ca59d). Source: plan, Task 5.
- Deviation (Task 6): `sharp_bounds.md` does not record whether `_highs` retried any LP, and its header says so. Source: plan, Task 6.
- Deferred: 3 items. Source: specs/deferred_items.md, § 6-nsw-benchmark.

Closed earlier deferred items:
- "`simrun.ARM_FAILURES` in `src/nsw_causal/simrun.py` (frozen at `nsw-design-freeze-v1`) does not list `numpy.linalg.LinAlgError`." (deferred by 2-nsw-benchmark-spec).
