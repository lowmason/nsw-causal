# Stage 5: Second Region Implementation Plan

**Status: COMPLETE (2026-12-13)** — executed via subagent-driven-development; deferred items in specs/deferred_items.md

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task via subagent-driven-development (the default) — or executing-plans when your human partner chose inline execution at the handoff. Steps use checkbox (`- [ ]`) syntax for tracking.

> Roadmap: specs/nsw-benchmark-roadmap.md, Stage 5 — on plan completion, tick the
> stage and re-validate later stages against what shipped.

**Goal:** Build a second region for CPS-SSA-1 and PSID-1 with one cut on the offset-corrected membership odds (R21), let Lowell pick the cut from covariate-only candidates, and run A2, A6, the benchmark, the placebo and the second readings on it.

**Architecture:** A cut r\* on the density ratio f₁/f₀ is a cut c_s = r\*·n₁ / (n₀,s + r\*·n₁) on the membership probability in sample s (critique line 124), so the frozen rule `trim.retained_region(fit, c_s, q=0.5)` is reused unchanged on refits with the frozen BART settings and seeds. A first script refits, proves the refits reproduce the four frozen regions, and writes a candidate table with no outcome. Lowell picks r\*, the pick is committed in `DEVIATIONS.md`, and only then a second mode writes four new region files and a run script loads outcomes. Pure logic (the cut algebra, the candidate summary, the pick gate, the verdict and reading rows) lives in `src/nsw_causal/odds_region.py` with tests. The scripts only orchestrate.

**Tech Stack:** Python 3.13, uv, Polars 2.x, NumPy, SciPy, bartz 0.15.0 (`mc_gbart(type='pbart')`, x64 off), pytest, ruff.

**Spec:** `specs/nsw-benchmark.md` (R1–R4, R5–R11 as readings, R21; Verification bullets on DEVIATIONS rows, the freeze diff and region digests, *exploratory* labels, the checks). Roadmap: `specs/nsw-benchmark-roadmap.md`, Stage 5 (Q1: the cut is a checkpoint inside this plan). Inputs: `specs/plans/completed/4-nsw-benchmark.md`, `5-nsw-benchmark.md` and `6-nsw-benchmark.md`, "Handoff to later stages", the Stage 5 bullets; `specs/deferred_items.md` § 4-nsw-benchmark (`lower_bound` first acceptance).

## Global Constraints

- R1: the R21 row in `reports/nsw/DEVIATIONS.md` ("After G5") is committed before any outcome load on the new regions. Each outcome load appends one line to `reports/nsw/ACCESS_LOG.md` (through `realdata.outcomes_thousands`, which calls the logging loader). Every new number carries *exploratory* and names its region: `R_O` (CPS-SSA-1), `R_O,psid` (PSID-1), `R_O,P` and `R_O,P,psid` (their placebo regions).
- R1: the freeze, the memo, the tagged code and the eight existing files in `data/processed/nsw/` are not edited. Their SHA-256 digests stay: `near_treated_cps` 6ca7ea4c…cdac12, `near_treated_psid` 9f6b6857…b73b42b, `region_cps` ced6a3e2…d8541a8, `region_dw_no74_cps` f1b9b9b2…6bec38e58, `region_lalonde_cps` 1db7de9e…53f095911, `region_placebo_cps` 481b4b57…96044f2d1, `region_placebo_psid` dc2b6cc9…270d2, `region_psid` cfb70c1b…f58f086be (full digests: `shasum -a 256 data/processed/nsw/*.parquet` at this plan's commit).
- R2: within any contrast, the estimate, the benchmark and the bias use the same new region. The placebo uses its own new placebo region.
- R4: the predictions, the blinded statement and the ruling that withholds the frozen PSID-1 placebo verdict are not edited.
- R21: "same membership model, posterior rule and seeds": `trim.fit_membership_bart` with `CONFIG.bart_covariates` (main) or `CONFIG.placebo_bart_covariates` (placebo), seeds 20261207 (defines the region) and 20261208 (stability refit), ndpost 2000, nskip 2000, chains 4; `trim.retained_region` with q = 0.5; the stability rule of freeze line 211 (more than 5 NSW men changing status doubles ndpost and nskip once).
- R21: n₁ = 445 (treated 185 + control 260), n₀ = 15,992 (CPS-SSA-1) and 2,490 (PSID-1). The frozen cuts c = 0.9 (CPS) and c = 0.8 (PSID) are the density ratios 323.43 and 22.382 (*closed form*).
- R21: the candidate table shows covariate-only quantities. It shows no outcome, no placebo contrast and no pre-trend contrast: those are results on the region and come after the pick.
- Seeds are the frozen ones: BART 20261207 and 20261208, bootstrap 20261209 with 2,000 stratified replicates. Dry runs use seed 0 and synthetic outcomes, and never call the loader.
- G10 (frozen, plan 2): a verdict on a region is withheld when its arm fails in more than 20 of 2,000 replicates. This applies on both new regions, the PSID-1 placebo included (D2).
- Margins in \$1,000s in code: δ = 3.4, δ_P = 1.0, net-of-transfer 1.35. Code and parquets are in \$1,000s; results files print dollars.
- bartz refuses `jax_enable_x64`, so no script that fits BART turns it on.
- Results headers stamp the branch SHA, so the stage branch merges with a merge commit, never a rebase or a squash (plan 5 and 6 Handoffs).
- Style: ruff, two-space indentation, single quotes, line length 100, Polars method-style expressions; sort explicitly after joins and `group_by`.

## Review Focus

1. **An outcome-dependent column in the candidate table.** A person reading the table before the pick sees no quantity that depends on RE78, the placebo or the pre-trend. Pinned in Task 1 (`test_candidate_summary_columns_are_covariate_only`).
2. **A run before the pick is committed.** Running the outcome script with an uncommitted or missing R21 row writes no `ACCESS_LOG.md` line and stops. Pinned in Task 1 (`test_require_logged_pick_*`) and Task 5 (`test_run_refuses_without_committed_pick`).
3. **A frozen region file overwritten.** The build mode refuses to write to any existing path. The eight digests stay. Pinned in Task 4 (`test_write_region_refuses_existing_path`, `test_frozen_processed_digests_unchanged`).
4. **No overlap, or a failed A2 fit, at an extreme candidate.** A candidate whose cut empties a group shows "no overlap" in its row, one whose A2 fit fails shows "A2 fit failed", and the table is still written. Pinned in Task 1 (`test_candidate_summary_no_overlap`, `test_candidate_summary_a2_fit_failed`).
5. **A pick equal to a frozen ratio.** At r\* = 323.43 the CPS region equals frozen R, and the results file says so, and its A2 bias equals the frozen one. Pinned in Task 1 (`test_same_as_frozen`) and Task 7 Step 3 (the frozen-match line).

## Decisions

- **D1** (owner, plan review, 2026-12-09): Stage 5 runs the Exit list only: frozen A2 and A6, the benchmark, the placebo, and readings R5, R6, R7, R8 (frozen bounds, with Λ\* and Λ_b), R9, R10 and R11. No Stage 3 estimators (R13–R16) and no Stage 4 resampling or sharp bounds (R18–R20) on the new regions. Applied in: Tasks 5–7.
- **D2** (owner, plan review, 2026-12-09): on the new PSID-1 placebo region the frozen G10 rule applies as written: a verdict and the R7 second reading unless A2 fails in more than 20 of 2,000 replicates. Applied in: Global Constraints, Task 5.

---

### Task 1: Cut algebra, candidate summary and the pick gate

**Files:**
- Create: `src/nsw_causal/odds_region.py`
- Test: `tests/test_odds_region.py`

**Interfaces:**
- Consumes: `trim.Region`, `trim.retained_region`, `trim.OverlapError`, `trim.MembershipFit`, `realdata.retained_frame`, `arms.a2_odds`, `arms.kish_ess`, `basis.phi`, `design.CONFIG`.
- Produces:
  - `N_NSW = 445`, `N_COMPARISON = {'cps': 15992, 'psid': 2490}`, `Q = 0.5`
  - `ratio_for_cut(c: float, n_nsw: int, n_comparison: int) -> float` = (n_comparison / n_nsw)·c / (1 − c)
  - `cut_for_ratio(ratio: float, n_nsw: int, n_comparison: int) -> float` = ratio·n_nsw / (n_comparison + ratio·n_nsw)
  - `FROZEN_CUT = {'cps': 0.9, 'psid': 0.8}`, `FROZEN_RATIO = {s: ratio_for_cut(FROZEN_CUT[s], N_NSW, N_COMPARISON[s])}`
  - `CANDIDATE_RATIOS: tuple[float, ...]`: 5 points, geometric between `FROZEN_RATIO['psid']` and `FROZEN_RATIO['cps']`, both ends included (22.38, 43.64, 85.08, 165.89, 323.43)
  - `CANDIDATE_COLUMNS: tuple[str, ...]` = `('ratio', 'sample', 'kind', 'c', 'treated', 'control', 'comparison', 'nsw_dropped', 'changed_nsw', 'kish_ess', 'max_weight_share', 'overlap')`
  - `candidate_summary(fit: MembershipFit, refit: MembershipFit, covariates: pl.DataFrame, sample: str, kind: str, ratio: float, terms: Sequence[str]) -> dict`: one row with exactly `CANDIDATE_COLUMNS`. `kind` is `'main'` or `'placebo'`. `kish_ess` and `max_weight_share` are of the A2 weights fitted on `phi(terms)` among the retained treated and comparison men (outcome argument zeros). `overlap` is `'yes'`, `'no overlap'` (on `OverlapError`: count and weight columns null) or `'A2 fit failed'` (on one of `simrun.ARM_FAILURES` from the A2 fit: counts filled, weight columns null).
  - `PICK_MARKER = 'R21 cut: density ratio {ratio:.5g}'`
  - `require_logged_pick(deviations_text: str, ratio: float) -> None`: raises `PickNotLoggedError(ValueError)` unless a table row under the `## After G5` heading contains `PICK_MARKER.format(ratio=ratio)`.
  - `same_as_frozen(new_keep: pl.DataFrame, frozen_keep: pl.DataFrame) -> bool`: equal `sample, row, kept, reason` after sorting by `sample, row`.

- [x] **Step 1: Write the failing tests**

```python
def test_frozen_ratios_closed_form():
  assert ratio_for_cut(0.9, 445, 15992) == pytest.approx(323.4337, rel=1e-6)
  assert ratio_for_cut(0.8, 445, 2490) == pytest.approx(22.38202, rel=1e-6)

def test_cut_ratio_round_trip():
  for s in ('cps', 'psid'):
    for r in CANDIDATE_RATIOS:
      c = cut_for_ratio(r, N_NSW, N_COMPARISON[s])
      assert ratio_for_cut(c, N_NSW, N_COMPARISON[s]) == pytest.approx(r, rel=1e-12)
  assert cut_for_ratio(FROZEN_RATIO['cps'], N_NSW, N_COMPARISON['cps']) == pytest.approx(0.9, abs=1e-12)

def test_candidate_grid():
  assert len(CANDIDATE_RATIOS) == 5
  assert CANDIDATE_RATIOS[0] == FROZEN_RATIO['psid'] and CANDIDATE_RATIOS[-1] == FROZEN_RATIO['cps']
  assert np.allclose(np.diff(np.log(CANDIDATE_RATIOS)), np.log(CANDIDATE_RATIOS[1] / CANDIDATE_RATIOS[0]))

def test_candidate_summary_columns_are_covariate_only(): ...
  # hand-made MembershipFit (draws chosen so 1 NSW man is dropped) on a small covariate frame;
  # tuple(row) == CANDIDATE_COLUMNS; no key contains 're78', 'placebo', 'pretrend' or 'y'
  # (other than the 'kind' value); 'nsw_dropped' == 1; 'overlap' == 'yes'

def test_candidate_summary_rejects_outcome_column():
  # covariates with a 're78' column -> ValueError

def test_candidate_summary_no_overlap():
  # draws all 1.0 for NSW men -> every NSW man dropped -> row['overlap'] == 'no overlap',
  # row['kish_ess'] is None, no exception

def test_candidate_summary_a2_fit_failed(monkeypatch):
  # arms.a2_odds monkeypatched to raise LogisticConvergenceError -> row['overlap'] == 'A2 fit failed',
  # counts filled, row['kish_ess'] is None

def test_require_logged_pick_accepts_row_under_after_g5(): ...
def test_require_logged_pick_rejects_missing_row(): ...       # PickNotLoggedError
def test_require_logged_pick_rejects_row_above_after_g5(): ... # marker only in the frozen part
def test_require_logged_pick_rejects_other_ratio(): ...        # marker for 85.08, asked 43.64

def test_same_as_frozen(): ...  # identical -> True; one `kept` flipped -> False; row order ignored
```

- [x] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_odds_region.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'nsw_causal.odds_region'`

- [x] **Step 3: Implement `src/nsw_causal/odds_region.py`**

`candidate_summary` builds the region with `retained_region(fit, cut_for_ratio(...), Q)` and the refit's region the same way. `changed_nsw` counts NSW men (treated and control) whose status differs between the two (as `notebooks/nsw_02_design.py` counts them). It raises `ValueError` when `covariates` has a `re78` column, before any fit is read.

- [x] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_odds_region.py -v`
Expected: PASS

- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/odds_region.py tests/test_odds_region.py
git commit -m "feat(odds_region): cut algebra, candidate summary and pick gate for R21"
```

### Task 2: The candidate table (covariate-only, no region file)

**Files:**
- Create: `scripts/nsw_odds_region.py` (mode `candidates`)
- Create (by the run): `reports/nsw/results/odds_region_candidates.md`
- Test: `tests/test_odds_region_script.py`

**Interfaces:**
- Consumes: Task 1; `trim.fit_membership_bart`, `trim.retained_region`, `trim.region_stability`; `realdata.load_region`, `realdata.REGION_DIGESTS`; `region_frames.REGIONS` (frozen digests of `region_psid` and, below, `region_placebo_psid` dc2b6cc92aa8f7991317b02c4d8f9ca53ae33bfe60449d8a2fe1802de80270d2); `nsw.load_covariates`.
- Produces: `main(argv: list[str], fit: Callable[..., dict] = fit_all, root: Path = nsw.REPO_ROOT) -> int` with modes `candidates [--extra-ratio R ...]` and `build` (Task 4); `fit_all(cuts: dict[str, float], samples=('cps','psid'), kinds=('main','placebo')) -> dict[tuple[str, str], tuple[MembershipFit, MembershipFit, bool]]` (seed 20261207 fit, seed 20261208 refit, and whether the stability rule doubled, with the rule applied at `cuts[sample]`); `stability_doubles(fit, refit, c) -> bool` (more than 5 NSW men change status at cut c); `reproduction_checks(fits) -> list[dict]`; `candidate_table(fits, ratios) -> pl.DataFrame` with `CANDIDATE_COLUMNS`, one row per ratio × sample × kind (20 rows on `CANDIDATE_RATIOS`), sorted by `ratio, sample, kind`.

- [x] **Step 1: Write the failing test**

`test_stability_doubles` on hand-made fits: 5 NSW men changing status → `False`; 6 → `True`; comparison men changing status never count. `test_fit_all_refits_once_when_doubled` (stub fitter): a doubled call uses ndpost 4000 and nskip 4000, and there is no second doubling.

`test_candidates_mode_writes_no_region_and_no_log` runs `main(['candidates'], fit=<stub returning hand-made fits>)` on a temp copy of the repo layout: `reports/nsw/ACCESS_LOG.md` bytes unchanged, no new file under `data/processed/nsw/`, and the results file's table header equals `CANDIDATE_COLUMNS`.

- [x] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_odds_region_script.py -v`
Expected: FAIL (`scripts/nsw_odds_region.py` missing)

- [x] **Step 3: Implement the `candidates` mode**

For each sample and kind, `fit_all(FROZEN_CUT)` fits with both seeds and applies the stability rule at the frozen cut (as `notebooks/nsw_08_psid.py` `build_region`; freeze line 211 found no doubling in all four). The candidate rows report `changed_nsw` at each candidate cut on these fits; the rule itself is applied again at the picked cut in Task 4. Then:

1. **Reproduction check.** For each of the four (sample, kind), `retained_region(fit, FROZEN_CUT[sample], Q)` must satisfy `same_as_frozen` against the frozen file (`region_cps`, `region_placebo_cps`, `region_psid`, `region_placebo_psid`, loaded through `load_region` with their pinned digests). If any fails, print `region_stability` against the frozen file, write nothing, and exit non-zero: the "same model and seeds" premise has failed, and Lowell decides.
2. **Candidate table.** `candidate_summary` for every ratio in `CANDIDATE_RATIOS`, with `terms = CONFIG.phi_terms` (main) or `CONFIG.phi_d_terms` (placebo).

The results file has: a header (branch SHA, command, bartz version, seeds, settings, input digests), the reproduction table, the candidate table, a note that the two end rows reproduce one frozen region each (r\* = 22.38: PSID-1 frozen; r\* = 323.43: CPS-SSA-1 frozen), and the labels (*closed form* for c and the ratios, *estimate* for counts and Kish ESS, all *exploratory*). It does not rank the candidates.

> Deviation: the results header of `odds_region_candidates.md` stamps 689be8c, the commit the run started from, one commit before the script's own commit (ledger ruling).

- [x] **Step 4: Run the test, then the real candidates run**

Run: `uv run pytest tests/test_odds_region_script.py -v` → PASS.
Run: `uv run python scripts/nsw_odds_region.py candidates` (about 10 minutes; 8 BART fits). Expected: four reproduction rows `True`, a 20-row candidate table, `git diff --stat reports/nsw/ACCESS_LOG.md data/processed/nsw` empty.

- [x] **Step 5: Commit**

```bash
git add scripts/nsw_odds_region.py tests/test_odds_region_script.py reports/nsw/results/odds_region_candidates.md
git commit -m "feat(scripts): R21 candidate cuts on the offset-corrected odds scale (no outcome)"
```

### Task 3: CHECKPOINT — Lowell picks the cut (hard stop)

**The executor stops here and does not start Task 4 until Lowell has picked r\* in this conversation.** A subagent never runs this task: the controller does.

- [x] **Step 1:** Show Lowell `reports/nsw/results/odds_region_candidates.md` (the reproduction table and the candidate table). Ask for one ratio. Lowell may pick a ratio outside the grid; if so, rerun the `candidates` mode with that ratio appended (`--extra-ratio <r>`) before going on.
- [x] **Step 2:** Append one row to `reports/nsw/DEVIATIONS.md` under "After G5", dated the day of the pick. The Change cell starts with `PICK_MARKER.format(ratio=r)` and names: the cut in each sample (c_cps, c_psid), the four new region files, the analyses of Tasks 5–7 and the outcome loads they make (treated, control and comparison RE78 on `R_O` and `R_O,psid`), and D1 and D2. Timing: after G5, before any outcome load on the new regions. Label: *exploratory*.
- [x] **Step 3:** Set `PICKED_RATIO` in `scripts/nsw_odds_region.py` as the grid expression, never a retyped number: `CANDIDATE_RATIOS[i]`, or the exact extra ratio Lowell gave. The draws are float32, so a cut moved by 1e-6 can flip a man near q = 0.5. Add `picked_cuts() -> dict[str, float]`: `FROZEN_CUT[s]` when `PICKED_RATIO == FROZEN_RATIO[s]`, else `cut_for_ratio(PICKED_RATIO, N_NSW, N_COMPARISON[s])`. Commit both files.

```bash
git add reports/nsw/DEVIATIONS.md scripts/nsw_odds_region.py
git commit -m "docs(deviations): log Lowell's R21 cut before any outcome load"
```

### Task 4: Build the four new region files

**Files:**
- Modify: `scripts/nsw_odds_region.py` (mode `build`)
- Modify: `src/nsw_causal/region_frames.py` (four `RegionSpec` entries)
- Create (by the run): `data/processed/nsw/region_odds_cps.parquet`, `region_odds_psid.parquet`, `region_odds_placebo_cps.parquet`, `region_odds_placebo_psid.parquet`; `reports/nsw/results/odds_region_build.md`
- Test: `tests/test_odds_region_script.py`, `tests/test_region_frames.py`, `tests/test_freeze_pins.py`

**Interfaces:**
- Consumes: Task 1 (`require_logged_pick`, `cut_for_ratio`); Task 2 (`fit_all`).
- Produces: `write_region(region: Region, path: Path) -> str` (returns the SHA-256; raises `FileExistsError` when `path` exists); `REGIONS['R_O']`, `REGIONS['R_O_psid']`, `REGIONS['R_O_P']`, `REGIONS['R_O_P_psid']` with `region_file`, `region_sha256`, `nsw_source='dw'`, `comparison`, `phi_terms=CONFIG.phi_terms`, `phi_d_terms=CONFIG.phi_d_terms`, `stored_boot` (the Task 5 parquet names below) and `sizes` from the build.

- [x] **Step 1: Write the failing tests**

```python
def test_write_region_refuses_existing_path(tmp_path): ...  # FileExistsError, file bytes unchanged
def test_build_refuses_without_committed_pick(...): ...      # PickNotLoggedError, no file written
def test_frozen_processed_digests_unchanged():
  # the eight full digests of Global Constraints, read from data/processed/nsw/
def test_odds_region_frames_match_sizes():
  # for each of the four new REGIONS: covariate_frame(spec) group counts == spec.sizes, no 're78'
```

- [x] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_odds_region_script.py tests/test_freeze_pins.py tests/test_region_frames.py -v`
Expected: the new tests FAIL (`write_region` and the `REGIONS` keys missing); `test_frozen_processed_digests_unchanged` passes already.

- [x] **Step 3: Implement the `build` mode**

It reads `git show HEAD:reports/nsw/DEVIATIONS.md` (the committed file, not the working copy) and calls `require_logged_pick(text, PICKED_RATIO)` before any fit. It computes `picked_cuts()` and refits with `fit_all(picked_cuts())`, so the stability rule is applied at the picked cut. If it doubles, the doubled seed-20261207 fit defines the region. It applies `retained_region(fit, picked_cuts()[s], Q)` to that fit, and writes each region with `write_region` (`keep.sort('sample', 'row')`). `odds_region_build.md` records, per region: c, the counts by sample and reason, `changed_nsw` and whether the stability rule doubled, the digest, and `same_as_frozen` against the frozen region of that sample and kind.

> Deviation: the results header of `odds_region_build.md` stamps a70c441, the commit the build started from (ledger ruling). The stored-bootstrap check in `tests/test_region_frames.py` skipped the four R21 regions until their files existed. The final review removed the skip (6d72292).

- [x] **Step 4: Run the build, add the specs, run the tests**

Run: `uv run python scripts/nsw_odds_region.py build`. Expected: four files written, eight frozen digests unchanged.
Then add the four `RegionSpec` entries with the printed digests and sizes.
Run: `uv run pytest tests/test_odds_region_script.py tests/test_freeze_pins.py tests/test_region_frames.py -v` → PASS.

- [x] **Step 5: Commit**

```bash
git add scripts/nsw_odds_region.py src/nsw_causal/region_frames.py tests/ data/processed/nsw/region_odds_*.parquet reports/nsw/results/odds_region_build.md
git commit -m "feat(regions): build the four R21 regions at Lowell's cut"
```

### Task 5: Verdict and reading rows, and the run script (dry run only)

**Files:**
- Modify: `src/nsw_causal/odds_region.py`
- Create: `scripts/nsw_odds_region_run.py`
- Test: `tests/test_odds_region.py`, `tests/test_odds_region_run.py`

**Interfaces:**
- Consumes: `realdata.arm_stat`, `placebo_stat`, `pretrend_stat`, `summarize_boot`, `bootstrap_groups`, `outcomes_thousands`, `outcome_vector`; `bootstrap.stratified_bootstrap`; `verdicts.bias_verdict`, `placebo_verdict`, `DELTA`, `DELTA_P`; `readings.correspondence`, `sign_preserving_delta`, `effect_in_ci`, `standardized_difference`, `std_diff_agrees`, `placebo_second_reading`, `brackets`, `pretrend_gate`; `region_frames.REGIONS`, `covariate_frame`.
- Produces:
  - `MAX_FAILED = 20` (the net-of-transfer margin is `readings.DELTA_NET`)
  - `bias_rows(point: dict[str, float], draws: pl.DataFrame, pretrend_ci90: tuple[float, float] | None, arms=('A2', 'A6')) -> pl.DataFrame`: one row per arm with `arm, att, b, lo90, hi90, lo95, hi95, n_failed, withheld, verdict_delta, correspondence, verdict_net, verdict_sign, effect_in_ci, std_diff, std_diff_agrees, pretrend_gate`. Verdict tuples are joined with `', '`, as `scripts/nsw_second_readings.py` `_join` does. Intervals come from `summarize_boot` on `b_<arm>` (bias) and `bench` (R6's 95% interval). When `n_failed > MAX_FAILED` every verdict and reading column reads `'withheld (G10)'`. `pretrend_gate` is filled for A6 only.
  - `bracket_row(point: dict[str, float]) -> bool` = `brackets(bench, att_A2, att_A6)`
  - `placebo_row(point: dict[str, float], draws: pl.DataFrame) -> dict` with `delta_p, lo90, hi90, n_failed, verdict, second_reading` (both `'withheld (G10)'` above `MAX_FAILED`).
  - Parquets: `reports/nsw/results/boot_odds_R_O.parquet`, `boot_odds_R_O_psid.parquet` (main, with benchmark), `boot_odds_R_O_P.parquet`, `boot_odds_R_O_P_psid.parquet` (placebo), `boot_odds_pretrend_R_O.parquet`, `boot_odds_pretrend_R_O_psid.parquet`.

- [x] **Step 1: Write the failing tests**

```python
def test_bias_rows_frozen_and_second_readings():
  # hand-made draws for b_A2 with 90% inside ±1.0 and 95% excluding 0:
  # verdict_delta == 'inconsistent, agrees within delta', correspondence == 'trivial difference',
  # verdict_net agrees (margin DELTA_NET), verdict_sign uses abs(point['bench'])
def test_bias_rows_withheld_above_max_failed():  # 21 NaN draws of b_A2 -> every verdict cell 'withheld (G10)'
def test_bias_rows_at_max_failed_not_withheld():  # exactly 20 NaN draws -> verdict computed
def test_bias_rows_pretrend_gate_only_on_a6(): ...
def test_placebo_row_difference_branch():
  # 90% interval [-2.0, -0.5]: verdict == 'inconclusive', second_reading == 'detected difference'
def test_placebo_row_withheld(): ...
```

`tests/test_odds_region_run.py`:

```python
def test_dry_run_writes_no_log_row(...):
  # main(['--dry-run', '--n-boot', '50']) -> ACCESS_LOG.md bytes unchanged, nsw.load_outcomes never
  # called (monkeypatched to raise), output goes to reports/nsw/results/odds_region.dry.md
def test_run_refuses_without_committed_pick(...):
  # HEAD DEVIATIONS without the marker -> PickNotLoggedError before any loader call
```

- [x] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_odds_region.py tests/test_odds_region_run.py -v`
Expected: the new tests FAIL (`bias_rows` and the script missing).

- [x] **Step 3: Implement the rows and the script**

The script starts as `scripts/nsw_new_estimates.py` does (imports and JAX settings). For each of `R_O` and `R_O_psid`: the pick gate (committed DEVIATIONS), `covariate_frame`; the pre-trend bootstrap on the main frame and the placebo bootstrap on the placebo frame (no outcome); then one `outcomes_thousands(('treated', 'control', <comparison>), purpose, allow_control=True)` call; `arm_stat(frame, y, arms=('A2', 'A6'), with_benchmark=True)`; point = the statistic on `bootstrap_groups(frame)` itself; 2,000 stratified replicates, seed 20261209. The purpose string is `'After G5 R21 second region <region>'`. With `--dry-run`, `y` is seeded synthetic earnings (seed 0) and the loader is never called.

> Deviation: the A6 pre-trend bootstrap runs on the placebo regions R_O,P and R_O,P,psid, not on the main frame, because `DESIGN_FREEZE.md:154` puts the pre-trend on R_P (ledger ruling, confirmed by the final review). The parquet names stay `boot_odds_pretrend_R_O*.parquet`.

- [x] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_odds_region.py tests/test_odds_region_run.py -v` → PASS.
Run: `uv run python scripts/nsw_odds_region_run.py --dry-run --n-boot 50` → writes `odds_region.dry.md`, ACCESS_LOG unchanged. Acceptance check on the dry file, since the real run in Task 7 must not need a rerun: it has the header (branch SHA, command, seeds, region digests, the R21 row's date); per region, the bias table of `bias_rows` with the frozen δ verdict, the correspondence labels (R5), the three readings (R6, with the note that the standardized difference is an adaptation because the bias and the benchmark share the treated men), the bracketing line (R10, saying Ding and Li's Conditions 1 and 2 were not checked), the pre-trend gate (R11); the placebo row (R7, D2); a line per region saying whether it equals a frozen region (`same_as_frozen`), and when it does, whether its A2 bias equals the frozen stored one within 1e-10; every number with *exploratory* and its region name. Delete the dry file; it is not committed.

- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/odds_region.py scripts/nsw_odds_region_run.py tests/test_odds_region.py tests/test_odds_region_run.py
git commit -m "feat(odds_region): verdict and reading rows and the R21 run script"
```

### Task 6: Sensitivity on the new regions (R8, R9)

**Files:**
- Modify: `scripts/nsw_odds_region_run.py`
- Modify: `src/nsw_causal/odds_region.py`
- Test: `tests/test_odds_region.py`

**Interfaces:**
- Consumes: `sensitivity.collect_replicates`, `lambda_star`, `lambda_b`, `msm_bounds`, `_a2_odds_on`; `lower_bound.lower_bound`, `bound_test`, `support_inclusion`, `kept_reps`; Task 5's main draws (`ybar_c`, `fail_A2`, `ybar_t`, `cm_A2`).
- Produces: `fine_grid_check(odds, y_c, ybar_c, reps, ybar_c_reps, bound: float, points: int = 500) -> tuple[bool, float | None]`: every Λ in `np.linspace(1, bound, points + 1)[:-1]` is rejected by `bound_test`; returns `(holds, first Λ not rejected or None)`. A fixed point count bounds the cost, whatever the bound.

- [x] **Step 1: Write the failing test**

`test_fine_grid_check_*` on a stub `bound_test` (monkeypatched): monotone rejection → `(True, None)`; a non-rejected dip at Λ = 1.3 below a bound of 1.5 → `(False, 1.3)`.

- [x] **Step 2: Run it to verify it fails**

Run: `uv run pytest tests/test_odds_region.py -k fine_grid -v` → FAIL.

- [x] **Step 3: Implement**

In the script, per main region and after the outcome load (no second load): `support_inclusion(frame)` (R8's Proposition 3.2 check, covariates only); `collect_replicates(frame, y, 20261209, 2000)`; two reproduction asserts as `scripts/nsw_lower_bound.py` checks 1 and 2 (the kept replicates are those with `fail_A2 == 0` in the Task 5 draws; `ybar_t` and the Λ = 1 control mean match within 1e-10); Λ\* by `lambda_star`; Λ_b by `lambda_b(_a2_odds_on(frame, CONFIG.phi_terms), y_c, ybar_c)`; the R8 bound by `lower_bound(..., ybar_c_reps=<kept ybar_c draws>)`. When the R8 bound is above 1, run `fine_grid_check` and report it (the deferred `lower_bound` item); when it is 1, the results say plainly that the trial cannot detect confounding at this sample size (R8).

> Deviation: in a dry run, `collect_replicates` uses seed 20261209, as the Task 5 draws do, so that reproduction asserts 1 and 2 hold. Only the synthetic outcomes use seed 0. The script calls `fine_grid_check` up to the bound less 1e-3, the bisection tolerance of `lower_bound` (ledger rulings).

- [x] **Step 4: Run the tests and a dry run**

Run: `uv run pytest tests/test_odds_region.py -v` → PASS.
Run: `uv run python scripts/nsw_odds_region_run.py --dry-run --n-boot 50` → the dry file passes Task 5's acceptance check and also has the sensitivity table: Λ\*, Λ_b, the R8 bound, the support-inclusion result, the fine-grid line (or the plain statement when the bound is 1) and R9's wording that Λ also absorbs misspecification of the logistic odds model. Keep a copy of the dry file's section headings for Task 7, then delete the dry file.

- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/odds_region.py scripts/nsw_odds_region_run.py tests/test_odds_region.py
git commit -m "feat(odds_region): sensitivity, R8 bound and fine-grid check on the new regions"
```

### Task 7: The real run and the results file

**Files:**
- Create (by the run): `reports/nsw/results/odds_region.md`, the six `boot_odds_*.parquet` files
- Modify (by the run): `reports/nsw/ACCESS_LOG.md` (two lines)

- [x] **Step 1: Confirm the gate.** `git log -1 --format=%H -- reports/nsw/DEVIATIONS.md` names the Task 3 commit, and that commit is an ancestor of HEAD.
- [x] **Step 2: Run.** `uv run python scripts/nsw_odds_region_run.py`. Expected: exactly two new `ACCESS_LOG.md` lines (one per main region), the reproduction asserts pass, the eight frozen digests unchanged.
- [x] **Step 3: Check the results file.** Its section headings equal those of the Task 6 dry file. If a section is missing, stop and report: do not rerun, because a rerun adds `ACCESS_LOG.md` lines.
- [x] **Step 4: Commit**

```bash
git add reports/nsw/results/odds_region.md reports/nsw/results/boot_odds_*.parquet reports/nsw/ACCESS_LOG.md
git commit -m "results: R21 second region on CPS-SSA-1 and PSID-1 (exploratory)"
```

### Task 8: The report and the final checks

**Files:**
- Modify: `reports/nsw/REPORT.md`

- [x] **Step 1: Add the blocks.** One block headed "Second region (added after the sign-off, *exploratory*)" at the end of each of "The benchmark and the verdicts", "The placebo", "Sensitivity analysis" and "PSID-1", each pointing to `results/odds_region.md` and its frozen counterpart. Add Stage 5 lines to the status paragraph, "Deviations", "Commands and runs" and the access-log count. Do not edit any existing sentence (Stage 7 owns the wording).
- [x] **Step 2: Run the final checks.**
  - `uv run pytest` → all pass
  - `uv run ruff format --check .` and `uv run ruff check .` → clean
  - `git diff nsw-design-freeze-v1 -- reports/nsw/DESIGN_FREEZE.md reports/nsw/DESIGN_MEMO.md` → empty
  - `shasum -a 256 data/processed/nsw/*.parquet` → the eight frozen digests unchanged
  - The R21 DEVIATIONS row's date is not later than the two new ACCESS_LOG lines' dates, and its commit precedes the results commit (`git merge-base --is-ancestor <task-3-sha> <task-7-sha>`).

> Deviation: the final checks found `test_dry_run_writes_no_log_row` (Task 5) failing once Task 7 had committed the real outputs. It now checks that a dry run leaves their bytes unchanged (c1ed8b0). The "Data digests" block also lists the four `region_odds_*` digests (c189e32). The final review relabeled the R21 region counts in `REPORT.md` *estimate* (4424d27). `results/odds_region.md:29` keeps the run's *closed form* label (deferred to Stage 7). → item: 7-nsw-benchmark — 2026-12-13

- [x] **Step 3: Commit**

```bash
git add reports/nsw/REPORT.md
git commit -m "docs(report): add the R21 second-region blocks (exploratory)"
```

## Handoff to later stages

Every later stage: the results headers stamp branch SHAs (`odds_region_candidates.md` at 689be8c, `odds_region_build.md` at a70c441, `odds_region.md` at 225b06b), so the stage branch merges with a merge commit, never a rebase or a squash. Code and parquets are in \$1,000s, and the results files print dollars.

As built, Stage 5 differs from the roadmap's `Produces` in one way: the A6 pre-trend check (R11) on the new regions runs on the placebo regions R_O,P and R_O,P,psid, not on R_O and R_O,psid, following `DESIGN_FREEZE.md:154`. The parquets keep the names `boot_odds_pretrend_R_O.parquet` and `boot_odds_pretrend_R_O_psid.parquet`. Per D1, no Stage 3 estimator and no Stage 4 resampling or sharp bound ran on the new regions.

- **Stage 6 (simulation)** consumes nothing from this stage as written. If its design reuses the cut algebra, `cut_for_ratio` in `src/nsw_causal/odds_region.py` maps one density ratio to the cut of each sample, and `picked_cuts` in `scripts/nsw_odds_region.py` applies it to the pick. A trap: the frozen BART settings take about 106 s per fit on LaLonde's CPS-SSA-1 sample and about 25 s on PSID-1 (`results/lalonde.md`, `results/psid.md`, *estimate*), so a refit in every replication is costly.
- **Stage 7 (wording corrections)** consumes "the report sections added by Stages 1–6". As built: four blocks in `reports/nsw/REPORT.md`, each headed "Second region (added after the sign-off, *exploratory*)", at the end of "The placebo", "Sensitivity analysis", "The benchmark and the verdicts" and "PSID-1"; Stage 5 lines in the status paragraph, "Deviations", "Commands and runs", the access-log count and "Data digests". `README.md` and `BRIEF.md` do not point to the Stage 5 results. Items deferred into Stage 7: the *closed form* label on the region sizes at `reports/nsw/results/odds_region.md:29` (`specs/deferred_items.md` § 7-nsw-benchmark — 2026-12-13, third item).
