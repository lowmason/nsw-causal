# NSW benchmark, gates G4 and G5: implementation plan

**Status: COMPLETE (2026-12-07)** — executed via subagent-driven-development; deferred items in specs/deferred_items.md, or specs/completed/deferred_items.md once archived

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task via subagent-driven-development (the default) — or executing-plans when your human partner chose inline execution at the handoff. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the frozen design through spec §8.3 steps 2 to 6 on CPS-SSA-1 (placebo, estimates, sensitivity, Lowell's blinded statement, benchmark and verdicts), then the full frozen pipeline on PSID-1. Write `REPORT.md`, the one-page brief, `DEVIATIONS.md` and the public `README.md`.

**Architecture:** Two new library modules feed percent-format notebooks, one notebook for each unblinding step:
- `realdata.py` holds region loading, the three-key bootstrap groups and the per-replicate statistics.
- `sensitivity.py` holds the marginal sensitivity model.

All bootstraps on a region share one seed and one `groups` builder, so steps 3, 4 and 6 see the same replicates. Outcomes come only through one helper that refuses `control` before step 6. Lowell's gates are checkpoint blocks, never agent tasks.

**Tech Stack:** Python 3.13, uv, Polars 2.1.0, NumPy 2.5.5, SciPy 1.18.1, JAX 0.12.1, NumPyro 0.22.0, ArviZ 1.3.0, matplotlib 3.11.2, bartz 0.15.0, pytest, ruff (versions as locked in `uv.lock`, `DESIGN_FREEZE.md` §8).

**Plan review:** Approved by Lowell as written, defaults G1–G13 included, 2026-12-06.

**Spec:** `specs/nsw-benchmark-spec.md` (version 1), read at `f82359d`. The frozen design is `reports/nsw/DESIGN_FREEZE.md` (cited "freeze §n"), `reports/nsw/DESIGN_MEMO.md` and `src/nsw_causal/`, all at tag `nsw-design-freeze-v1` (`4d753a9`). Where the freeze and the memo differ, the freeze wins (freeze line 5). Where the code and the freeze differ, the freeze wins (D4).

## Global Constraints

Plan 1's Global Constraints (`specs/plans/completed/1-nsw-benchmark-spec.md` lines 17–39) carry over, with these changes and additions:

- Blinding after the freeze (spec §8.3, `CLAUDE.md` "Blinding rules"):
  - `re78` of treated, CPS and PSID men may be loaded from spec §8.3 step 3 on. The placebo (step 2) loads no outcome: RE75 is a covariate.
  - No call before Checkpoint L7's merge and D1's fast-forward may list `control` in a `load_outcomes` request. Every outcome load goes through `realdata.outcomes_thousands`, which raises before it calls the loader when `control` is requested without `allow_control=True`.
  - The rule "never `cat`, `head` or profile `data/raw/nsw/*.txt`" still holds. The control rows hold outcomes that stay locked until step 6.
  - Do not open, fetch or quote Imbens and Xu's results, repository or tutorial in any task of this plan (spec line 362, "Read only after G5"). Comparison with them is Lowell's step after G5 sign-off.
- Do not edit `DESIGN_FREEZE.md`, `DESIGN_MEMO.md` or the region files in `data/processed/nsw/` that the freeze pins. Results and prediction scores go to `reports/nsw/results/`.
- Every change to frozen code or frozen design goes to `reports/nsw/DEVIATIONS.md`. Each entry gives the change, its timing relative to spec §8.3 steps 1 to 6, and the label *exploratory*.
- Units: outcomes enter every estimator in \$1,000s, as the basis does (spec §7.2). `verdicts.DELTA = 3.4` and `verdicts.DELTA_P = 1.0` are in \$1,000s. Reports print dollars.
- Bootstrap: `n_boot = 2000` and `seed = 20261209` for every stratified bootstrap. Groups come only from `realdata.bootstrap_groups`, with exactly the keys `'treated'`, `'control'` and `'comparison'` (freeze §6.2). A5 is never inside the stratified bootstrap (freeze §3.2).
- Tasks that load outcomes (4, 5, 6, 7, 9 and 11) run one at a time on one branch. Each one stages `reports/nsw/ACCESS_LOG.md`.
- `CLAUDE.md` is edited only on Lowell's go-ahead (plan 1 line 34). Task 10 proposes the new text.
- A5 predictions on any basis other than the one it was fit to (N25, treated men, PSID men) use the fit-time scaling or the raw-basis `coef` draws (`a5.py:1-14`). The two-part model follows the same rule, part by part.
- Fetch Zhao, Small and Bhattacharya (2019) and Cinelli and Hazlett (2020) by DOI or arXiv ID only. Run no topic searches: they surface Imbens and Xu's pages, whose appendix applies Cinelli and Hazlett to these data.
- Plan 1's SDD ledger is not in git. Its backup is at `~/.cache/agent-skills/handoffs/nsw-causal/sdd-ledger-backup-2026-12-06-g3/`.
- Merging: the repo has no CI and merges with a rebase merge. Each gate's PR opens only after Lowell's sign-off is committed.
- Leave alone: the worktrees `hungry-noyce-43c2a0`, `agent-a53580501c7551cca` and `unruffled-tereshkova-1da484`, the untracked `specs/pdfs/` in the main checkout, the `binary` attribute in `.gitattributes`, and the tag `nsw-design-freeze-v1`.
- Plan 1's F8 carries over: once Lowell approves this plan, it goes to `main` through a PR before the execution session starts.

## Review Focus

1. **A control outcome read before step 6.** A bootstrap statistic or an outcome load in G4 touches the controls' `re78`. Expected: the step-3 and step-4 statistics give identical output when every control outcome is NaN, and `outcomes_thousands(['control'], ...)` raises with no log row. Pinned by `test_arm_stat_ignores_control_outcomes` and `test_outcomes_helper_refuses_control` (Task 2).
2. **Replicates that drift between steps 3, 4 and 6.** A different key, key order, row order or group set changes every draw. Expected: the step-6 run reproduces each step-3 replicate's index fingerprint exactly, and its arm columns within 1e-10. Pinned by `test_bootstrap_groups_keys_and_order` (Task 2) and the reproduction assert in Task 9, Step 2.
3. **A region file changed after the freeze.** Expected: `load_region` refuses a file whose SHA-256 is not the freeze §5.4 digest. Pinned by `test_load_region_rejects_digest_mismatch` (Task 2).
4. **An interval exactly on a verdict boundary.** Expected: spec §8.2's "lies inside [−δ, δ]" includes the endpoints. "Excludes zero" means L > 0 or U < 0. The placebo rule uses the freeze §4 strict inequalities. Pinned by `test_bias_verdict_boundaries` and `test_placebo_verdict_boundaries` (Task 2).
5. **An arm that fails in some replicates** (A3 infeasible, logistic not converged; likely on PSID-1). Expected: that arm is NaN in that replicate only. The count of failures is reported beside its interval, and the other arms keep the replicate. Pinned by `test_failed_arm_counted_not_dropped` (Task 2).

## Decisions

- **D1** (Lowell, brief, 2026-12-06): keep the main-only control lock. The controls' `re78` opens only when `reports/nsw/BLINDED_STATEMENT.md` is in `refs/heads/main` (`src/nsw_causal/nsw.py:121-125`). After the G4 PR that carries the statement merges, fast-forward `main` in the main checkout (`/Users/lowell/Projects/nsw-causal`), the only checkout with `main` checked out, before spec §8.3 step 6. Before any request that lists `control`, check with `git cat-file -e refs/heads/main:reports/nsw/BLINDED_STATEMENT.md`. A refused call still writes a log row (`nsw.py:151-156`, `:171`). Applied in: Global Constraints; Task 8, Steps 4–5; Task 9, Step 1.
- **D2** (Lowell, brief, 2026-12-06): plan 1's F7, the RE78 zero counts and ceiling check, runs at the start of spec §8.3 step 3, after the placebo. It covers treated, CPS-SSA-1 and PSID-1. The controls' counts wait for step 6. Applied in: Task 4, Step 1; Task 9, Step 1.
- **D3** (Lowell, brief, 2026-12-06): PSID-1 runs the whole frozen pipeline in G5, after the CPS-SSA-1 benchmark. That means regions R and R_P with c = 0.8 and the BART seeds, settings and stability rule of freeze §5, the placebo, and every arm, A5 included. A5's N25 is the PSID men in R whose score is at least the 25th percentile of retained NSW scores, built with the freeze §3.5 recipe. Applied in: Task 11.
- **D4** (Lowell, brief, 2026-12-06): when the code in `src/nsw_causal/` and `DESIGN_FREEZE.md` disagree, the frozen text governs. The code is corrected, and the correction is logged in `reports/nsw/DEVIATIONS.md`. Known case: `a5.predictive_check` defaults to `seed=0` (`a5.py:391-392`), but the freeze pins 20261212 (freeze §6.2). Deferred item 4 is ticked by this plan's commit. Applied in: Global Constraints; Task 1.
- **D5** (Lowell, brief, 2026-12-06): the deadline stays Monday 7 December 2026. The tasks put the uncuttable work first. Spec §4's cuts then fall last-first: the PSID-1 run (Task 11), then the optional sensitivity analysis (Task 7), then A6. Applied in: task order; Task 4, Step 3; Task 8, Step 1.

## Defaults flagged for Lowell's review

Each default holds unless Lowell changes it at plan review.

- **G1. `CLAUDE.md` is stale** (brief). Lines 70–74 ("Where the work stands"), and lines 43, 50 and 63 (no dependencies, tests or ruff config; download untested; no tooling enforces style). *Default:* Task 10, Step 5 proposes new text, and it is committed only on Lowell's go-ahead at L8.
- **G2. `DEVIATIONS.md`** (brief). *Default:* Task 1 creates it with its first entry, D4's seed fix.
- **G3. Imbens and Xu** (brief). *Default:* no task opens them. The comparison is Lowell's step after G5 sign-off. The optional analysis in Task 7 produces numbers only.
- **G4. Codex second opinion** (brief; deferred item 5). *Default:* skipped, and item 5 stays open. If Lowell approves it at plan review, the review covers this plan's diff from `nsw-design-freeze-v1` to the G5 head. It excludes `data/raw/` and screens the output for `re78` values.
- **G5. Deferred items 1 and 2** (brief; test gaps). *Default:* out of scope and left open.
- **G6. Paper check of the sensitivity model.** Spec §9 says to check the adaptation "against the paper before relying on it". The memo lists four points, still open (memo lines 533–538). *Default:* Task 6, Step 1 reads Zhao, Small and Bhattacharya (2019) and records each point. If any point fails, the task stops for Lowell's ruling before the bounds go into the L7 packet. A correction is logged in `DEVIATIONS.md`, and corrected bounds are labeled *exploratory*.
- **G7. Λ\* and Λ_b edge cases.** *Default:*
  - Λ\* = 1 when 0 ∈ CI_1.
  - When 0 ∉ CI_3, the upper bracket doubles from 3 up to 96. If 0 is still outside CI_96, Λ\* is reported as "> 96".
  - Bisection runs to a tolerance of 0.001.
  - Λ_b uses the same rules on the point bounds.
- **G8. Verdict boundaries.** *Default:* see Review Focus 4. §8.2 "inside [−δ, δ]" is closed. The placebo rule's strict inequalities are copied from freeze §4.
- **G9. Regression-adjusted benchmark** (check only, freeze §2). *Default:* the coefficient on A in least squares of `re78` on [1, A, φ] among retained NSW men on R. It is computed in the same replicates (column `bench_adj`). The report says so if |`bench_adj` − `bench`| exceeds the bootstrap SD of `bench`.
- **G10. Failed replicates.** *Default:* see Review Focus 5. If A2 or A6 fails in more than 20 of the 2,000 replicates (1%), the task stops and reports to Lowell before any verdict.
- **G11. Readings for the real-data scores** (memo §5, "Real data"). All are Claude's proposals. Lowell rules on item 2 at L7 and on items 1 and 3 at L8:
  - Item 1 is a hit when the point estimate of A0's $\hat b$ on R is below zero. Whether its 95% interval excludes zero is an observation.
  - Item 2 is a hit when the A2 placebo point estimate $\widehat\Delta_P$ is below zero. Its verdict under freeze §4 is an observation.
  - Item 3 is a hit when |$\hat b$| of A0 is the largest of all arms, and |$\hat b$| of A6 is the largest among A1–A6. A5 enters by its posterior mean. Each ordering is shown with its intervals.
- **G12. Predicted sides for done-means 3a.** Spec §5.1 expects A6 biased upward and the levels arms biased downward. Lowell's threat-row-2 ruling says that the dip alone gives $b > 0$ for the levels arms (freeze §2). *Default:* the report states both expectations and where each $\hat b$ fell. It does not pick one expectation.
- **G13. PSID-1 acceptance checks** (D3). The CPS N25 check (digest and 142 men) does not carry over. *Default:*
  - PSID's N25 comes from the same seed-20261207 fit as `region_psid.parquet` (the doubled fit, if the stability rule doubled it). Its count and the file digests are recorded in `psid.md`.
  - If more than 5 NSW men still differ after one doubling (freeze §5.5), the run continues on the doubled fit, and the report flags it (spec §8.4: "Report its diagnostics even if they are poor").
  - PSID-1 runs after the benchmark is open, so its results are not blinded. The report says so.

---

## File map

| Path | Responsibility | Task |
|---|---|---|
| `tests/test_freeze_pins.py` | Freeze values pinned against the code | 1 |
| `src/nsw_causal/a5.py` | `predictive_check` seed fix; `a5_att` | 1, 5 |
| `reports/nsw/DEVIATIONS.md` | Post-freeze change log | 1 on |
| `src/nsw_causal/realdata.py`, `tests/test_realdata.py` | Regions, groups, outcomes helper, bootstrap statistics, summaries | 2 |
| `src/nsw_causal/verdicts.py`, `tests/test_verdicts.py` | Verdict rules and δ constants | 2 |
| `notebooks/nsw_03_placebo.py` | Step 2 | 3 |
| `notebooks/nsw_04_estimates.py` | F7, then step 3 (A0–A4, A6, pre-trend) | 4 |
| `notebooks/nsw_05_a5.py` | Step 3, arm A5 with N25 | 5 |
| `src/nsw_causal/sensitivity.py`, `tests/test_sensitivity.py`, `notebooks/nsw_06_sensitivity.py` | Step 4, required | 6 |
| `src/nsw_causal/ovb.py`, `tests/test_ovb.py` | Step 4, optional | 7 |
| `reports/nsw/results/G4_SUMMARY.md`, `reports/nsw/BLINDED_STATEMENT.md` | L7 packet; Lowell's statement | 8 |
| `notebooks/nsw_07_benchmark.py` | Step 6 | 9 |
| `reports/nsw/REPORT.md`, `reports/nsw/BRIEF.md`, `README.md` | G5 write-up | 10 |
| `notebooks/nsw_08_psid.py`, `data/processed/nsw/region_psid.parquet`, `region_placebo_psid.parquet` | PSID-1 | 11 |
| `reports/nsw/results/` | Tables (`.md`) and replicate draws (`.parquet`) | 3–11 |
| `reports/nsw/results/prediction_scores.md` | Proposed scores of memo §5 "Real data" | 3, 9 |

Notebooks follow `notebooks/nsw_02_design.py`: printed tables are also written to the task's `.md` file in `reports/nsw/results/`, with the command, the seeds, the git SHA and the labels. Every number is labeled *estimate*, *closed form* or *assumption*.

---

## Gate G4: placebo, estimates, sensitivity, blinded statement

### Task 1: Freeze pins, the D4 seed fix and `DEVIATIONS.md`

Runs before any outcome is loaded, at spec §8.3 step 1 ("design frozen").

**Files:**
- Create: `tests/test_freeze_pins.py`, `reports/nsw/DEVIATIONS.md`
- Modify: `src/nsw_causal/a5.py:391-392`, `tests/test_a5.py:258,272,435`

**Interfaces:**
- Produces: `predictive_check(fit, phi_c_near, y_c_near, *, seed: int) -> dict`, with no default seed.

- [x] **Step 1: Write the pin tests.** Hardcode each freeze value with its section in a comment. Do not import it from a freeze-derived constant:
  - `test_config_matches_freeze`: every `DesignConfig` field of freeze §1's table;
  - `test_a5_priors_match_freeze`: `A5Priors(2.5, 13.65, 9.0, 10.0)` (§3.1);
  - `test_two_part_priors_match_freeze`: the §3.4 values, to 1e-12;
  - `test_switch_rule_matches_freeze`: `SwitchRule(0.9, 'share of zeros among near-treated comparison men')` (§3.3);
  - `test_fallback_order_matches_freeze`: `('re75_2', 're74_2', 'educ2', 'age2')` (§6.1);
  - `test_bart_constants_match_freeze`: `NTREE == 50`, `KEEPEVERY == 10` (§5.1);
  - `test_fit_a5_defaults_match_freeze`: 1000, 1000, 4 (§3.2);
  - `test_predictive_check_requires_seed`: calling it without `seed` raises `TypeError`.
- [x] **Step 2: Run** `uv run pytest tests/test_freeze_pins.py -v`. Expected: only `test_predictive_check_requires_seed` fails. Any other failure is a code–freeze disagreement: apply D4 to it in this task, with its own `DEVIATIONS.md` entry.
- [x] **Step 3: Make `seed` keyword-only with no default** in `predictive_check`. Update the three test calls that omit it to pass `seed=0`.
- [x] **Step 4: Create `reports/nsw/DEVIATIONS.md`.** A title, one paragraph on the rule (spec §8.3, `CLAUDE.md`), and a table with columns: date, change, files, timing (spec §8.3 step), reason, label. First row: the seed fix, "after step 1, before step 2; no outcome loaded", reason D4, label *exploratory*. The row notes that every G4 call passes 20261212 explicitly, so no result depends on the change.
- [x] **Step 5: Run** `uv run pytest -q`, `uv run ruff format --check .` and `uv run ruff check .`. Expected: all pass, no findings.
- [x] **Step 6: Commit** — `git add tests/test_freeze_pins.py tests/test_a5.py src/nsw_causal/a5.py reports/nsw/DEVIATIONS.md && git commit -m "fix(a5): require predictive_check seed (D4); pin freeze values in tests"`

### Task 2: `realdata` and `verdicts` modules

Synthetic data only. No real file is read.

**Files:**
- Create: `src/nsw_causal/realdata.py`, `src/nsw_causal/verdicts.py`, `tests/test_realdata.py`, `tests/test_verdicts.py`

**Interfaces:**
- Consumes: `nsw.load_covariates`, `nsw.load_outcomes`, `basis.phi`, `design.CONFIG`, the arms in `arms.py`, `bootstrap.stratified_bootstrap`, `bootstrap.percentile_ci`, `trim.MembershipFit`, `trim.Region`.
- Produces, in `realdata.py`:
  - `REGION_DIGESTS: dict[str, str]`: the two freeze §5.4 digests, keyed by file name.
  - `class RegionDigestError(ValueError)`.
  - `load_region(path: Path, expected_sha256: str) -> pl.DataFrame`: the columns `sample, row, kept, reason`. Raises `RegionDigestError` naming both digests on a mismatch.
  - `retained_frame(covariates: pl.DataFrame, region: pl.DataFrame) -> pl.DataFrame`: the kept men only, sorted by `sample, row`, plus `group: Enum['treated', 'control', 'comparison']` (`cps` and `psid` map to `comparison`).
  - `bootstrap_groups(frame: pl.DataFrame) -> dict[str, np.ndarray]`: exactly the three keys, each holding the positions in `frame` of that group, ascending.
  - `outcomes_thousands(samples: Sequence[str], purpose: str, *, allow_control: bool = False, root: Path = REPO_ROOT) -> pl.DataFrame`: the columns `sample, row, y`, with `y = re78 / 1000`. With `control` in `samples` and `allow_control` False, it raises `ValueError` before calling `load_outcomes`.
  - `outcome_vector(frame: pl.DataFrame, outcomes: pl.DataFrame) -> np.ndarray`: `y` aligned to `frame`'s rows, NaN where `outcomes` has no row.
  - `ARMS_BOOT = ('A0', 'A1', 'A2', 'A3', 'A4', 'A6')`.
  - `arm_stat(frame: pl.DataFrame, y: np.ndarray, arms: Sequence[str] = ARMS_BOOT, *, with_benchmark: bool = False) -> Callable[[dict[str, np.ndarray]], dict[str, float]]`. Per replicate it returns:
    - `ybar_t` and `ybar_t_dy` (the treated mean of ΔY = y − re75/1000);
    - for each arm, `cm_<arm>` and `att_<arm>`, and `fail_<arm>` (1.0 or 0.0). A6 uses ΔY and `phi(·, CONFIG.phi_d_terms)` through `a6_cdid`. The other arms use `phi(·, CONFIG.phi_terms)`, and A3 uses `a3_calibration` with `CONFIG.phi_terms`;
    - `a3_dropped`: the number of terms dropped;
    - `fingerprint`: `zlib.crc32` of the concatenated drawn index arrays (in key order, as `int64` bytes), cast to float. It proves replicate identity across steps;
    - with `with_benchmark`, also `ybar_c`, `bench = ybar_t − ybar_c`, `bench_adj` (G9), and `b_<arm> = att_<arm> − bench`.

    It reads `y` at control positions only when `with_benchmark` is True. An arm failure in `simrun.ARM_FAILURES` gives NaN for that arm only.
  - `placebo_stat(frame: pl.DataFrame) -> Callable`. Outcome `re75/1000`, basis `CONFIG.phi_d_terms` (freeze §1, §4). It returns `delta_p` (A2: treated mean minus A2-weighted comparison mean), `exp_p` (treated mean minus control mean) and `fail_A2`.
  - `PRETREND_TERMS = ('age', 'age2', 'educ', 'educ2', 'black', 'hisp', 'married', 'nodegree')`.
  - `pretrend_stat(frame: pl.DataFrame) -> Callable`. Outcome `(re75 − re74)/1000`, A2 odds weights on `PRETREND_TERMS`. It returns `pretrend` and `fail_pretrend`.
  - `summarize_boot(point: dict[str, float], draws: pl.DataFrame, columns: Sequence[str]) -> pl.DataFrame`: one row per column, with `point`, `lo90`, `hi90`, `lo95`, `hi95` over non-NaN draws, `n_failed` and `boot_sd`, in input order.
  - `near_treated(fit: MembershipFit, region: Region, comparison: str, quantile: float = 0.25) -> pl.DataFrame`: the `sample, row` of the freeze §3.5 set, with the cut by `Series.quantile(quantile, interpolation='linear')`.
- Produces, in `verdicts.py`:
  - `DELTA = 3.4` and `DELTA_P = 1.0`, in \$1,000s.
  - `bias_verdict(ci95: tuple[float, float], ci90: tuple[float, float], delta: float = DELTA) -> tuple[str, ...]`: a subset of `('inconsistent', 'agrees within delta')`, or `('inconclusive',)`.
  - `placebo_verdict(ci90: tuple[float, float], delta_p: float = DELTA_P) -> str`: one of `'pass'`, `'material discrepancy'`, `'inconclusive'`.

- [x] **Step 1: Write the failing tests.** In `tests/test_realdata.py`, on a synthetic frame of about 60 rows in the shared schema:
  - `test_load_region_rejects_digest_mismatch`;
  - `test_bootstrap_groups_keys_and_order`: keys `{'treated', 'control', 'comparison'}`, positions ascending and disjoint, and covering the frame;
  - `test_outcomes_helper_refuses_control`: raises, and the fake root's `ACCESS_LOG.md` gains no row. Use `conftest.fake_root`;
  - `test_outcome_vector_nan_for_missing`;
  - `test_arm_stat_ignores_control_outcomes`: the output is equal with control `y` set to NaN and set to 1e9;
  - `test_arm_stat_benchmark_identity`: with `with_benchmark`, `b_A2 == ybar_c − cm_A2` to 1e-12;
  - `test_failed_arm_counted_not_dropped`: monkeypatch `a3_calibration` to raise `CalibrationError` in every second call. `att_A3` is NaN there, `att_A2` is never NaN, and `summarize_boot` reports `n_failed` = half;
  - `test_near_treated_uses_linear_quantile`: a case where `'nearest'` and `'linear'` give different cuts;
  - `test_outcomes_in_thousands`.
> Deviation: the synthetic fixture has about 200 rows, not about 60. Smaller frames made A2, A3 and A6 fail in resamples. Inputs only. The assertions are unchanged (ledger ruling, Task 2).

  In `tests/test_verdicts.py`: `test_bias_verdict_boundaries` (ci90 equal to (−δ, δ) agrees; ci95 with lo == 0 is not inconsistent; both can hold) and `test_placebo_verdict_boundaries` (L_P == −δ_P is not a pass; U_P == −δ_P is not a material discrepancy).
- [x] **Step 2: Run** `uv run pytest tests/test_realdata.py tests/test_verdicts.py -v`. Expected: FAIL on import.
- [x] **Step 3: Implement** both modules to the interfaces above.
- [x] **Step 4: Run** the same command. Expected: all pass. Then the full suite and ruff: no failures, no findings.
- [x] **Step 5: Commit** — `git add src/nsw_causal/realdata.py src/nsw_causal/verdicts.py tests/test_realdata.py tests/test_verdicts.py && git commit -m "feat(realdata): add region loading, bootstrap groups, step statistics and verdict rules"`

### Task 3: Placebo on R_P (spec §8.3 step 2)

No outcome is loaded. Until this task runs, nothing computes a weighted RE75 contrast or RE75 balance on R_P (freeze §4).

**Files:**
- Create: `notebooks/nsw_03_placebo.py`, `reports/nsw/results/placebo.md`, `reports/nsw/results/placebo_boot.parquet`, `reports/nsw/results/prediction_scores.md`

- [x] **Step 1: Write the notebook.** Load `region_placebo_cps.parquet` with `load_region` and its freeze digest. Build `retained_frame` from `load_covariates(('treated', 'control', 'cps'))`. Compute the point estimates with `placebo_stat` on the full groups. Run `stratified_bootstrap(bootstrap_groups(frame), placebo_stat(frame), 2000, seed=20261209)`. Write:
  - the A2 placebo contrast $\widehat\Delta_P$, its 90% interval and `placebo_verdict`;
  - the experimental contrast `exp_p` with its 90% and 95% intervals;
  - `n_failed`, and the A2 weight diagnostics (`kish_ess`, `max_weight_share`).

  The report text states that the placebo is a pre-registered diagnostic, not a blinded test (spec §8.3 step 2).
- [x] **Step 2: Run** `uv run python notebooks/nsw_03_placebo.py`. Expected: the files exist, `ACCESS_LOG.md` is unchanged (`git diff --quiet reports/nsw/ACCESS_LOG.md`), and A2 has `n_failed` ≤ 20 (G10).
- [x] **Step 3: Propose the score of real-data item 2** in `prediction_scores.md`, under the G11 reading: quote memo §5 item 2 verbatim, give the figures, and mark it "Claude's proposal; Lowell rules at L7".
- [x] **Step 4: Commit** — `git add notebooks/nsw_03_placebo.py reports/nsw/results/ && git commit -m "feat(g4): run the placebo on R_P (spec §8.3 step 2)"`

### Task 4: RE78 audit, then estimates A0–A4 and A6 (spec §8.3 step 3)

**Files:**
- Create: `notebooks/nsw_04_estimates.py`, `reports/nsw/results/re78_audit.md`, `reports/nsw/results/estimates.md`, `reports/nsw/results/boot_r_cps_step3.parquet`, `reports/nsw/results/pretrend.md`
- Modify: `reports/nsw/ACCESS_LOG.md` (written by the loader)

- [x] **Step 1: RE78 audit (D2, plan 1 F7).** Run `outcomes_thousands(('treated', 'cps', 'psid'), 'G4 step 3 RE78 audit')`. On the full samples, convert back to dollars, then apply `audit.zero_counts(frame, ('re78',))` and `audit.ceiling_mass(frame, 're78')`. Write `re78_audit.md`, noting that the controls' counts wait for step 6 (D2).
- [x] **Step 2: Estimates.** Load `region_cps.parquet` with its freeze digest and build the frame. Get `y` from `outcomes_thousands(('treated', 'cps'), 'G4 step 3 estimates')`. Compute the point values with `arm_stat(frame, y)` on the full groups. Run the bootstrap with seed 20261209 and the three groups. Save every replicate to `boot_r_cps_step3.parquet`. Write `estimates.md`:
  - `summarize_boot` for each `att_` and `cm_` column;
  - the weight diagnostics for A1–A3 and A6 (Kish ESS, largest weight share, A1's negative share and mass);
  - A3 drops (point and replicate count).

  No verdicts here.
- [x] **Step 3: A6 cut point (D5).** A6 runs in this step unless Lowell has cut it. A cut is decided before L7, and the report lists it as "cut (spec §4 order)".
- [x] **Step 4: Pre-trend check.** On R_P (digest-checked), run `pretrend_stat` with seed 20261209 and the three groups. Write `pretrend.md` with its point value and 90% and 95% intervals, labeled "no verdict" (spec §8.2).
- [x] **Step 5: Run** `uv run python notebooks/nsw_04_estimates.py`. Expected:
  - `grep -c granted reports/nsw/ACCESS_LOG.md` rose by 2;
  - no row lists `control`;
  - A2 and A6 each have `n_failed` ≤ 20 (G10).
- [x] **Step 6: Commit** — `git add notebooks/nsw_04_estimates.py reports/nsw/results/ reports/nsw/ACCESS_LOG.md && git commit -m "feat(g4): RE78 audit and non-experimental estimates on R (spec §8.3 step 3)"`

### Task 5: Arm A5 on R (spec §8.3 step 3)

**Files:**
- Modify: `src/nsw_causal/a5.py`, `tests/test_a5.py`
- Create: `notebooks/nsw_05_a5.py`, `reports/nsw/results/a5.md`, `data/processed/nsw/near_treated_cps.parquet`

**Interfaces:**
- Produces: `a5_att(fit: A5Fit, y_t: np.ndarray, seed: int) -> np.ndarray`, the ATT draws $\sum_i w_{di}(y_i - \mu_{t,di})$. Its Dirichlet weights are drawn exactly as `a5_control_mean` draws them for the same seed.

- [x] **Step 1: Write the failing test** `test_a5_att_shares_weights_with_control_mean`: for a small fit, `a5_att(fit, y_t, s) == (W @ y_t) − a5_control_mean(fit, n_t, s)` per draw, where `W` comes from `default_rng(s).dirichlet(ones(n_t), size=n_draws)`.
- [x] **Step 2: Run it**, expect FAIL. **Step 3: Implement.** **Step 4: Run it**, expect PASS. Log in `DEVIATIONS.md`: "added `a5_att` to apply freeze §3.2's interval to the ATT; no frozen value changed; during step 3".
- [x] **Step 5: Rebuild N25** by freeze §3.5, steps 1–5. Write the region with the notebook-02 call (`region.keep.sort('sample', 'row').write_parquet(path)`) to a temporary path. Build N25 with `near_treated(fit, region, 'cps')`. Accept only if `shasum -a 256` matches `REGION_DIGESTS['region_cps.parquet']` and N25 has 142 men. Otherwise stop and report. Save N25 (`sample, row`) to `near_treated_cps.parquet`.
- [x] **Step 6: Fit and check**, with the seeds of freeze §6.2:
  1. `fit_a5(phi_t, phi_c, y_c, A5_PRIORS, seed=20261210)`;
  2. `predictive_check(..., seed=20261212)` and `switch_to_two_part(..., seed=20261212)` on N25;
  3. if the switch fires, `fit_a5(..., model='two_part', seed=20261213)` and `a5_control_mean(..., seed=20261214)`. Otherwise, `a5_control_mean(..., seed=20261211)`;
  4. `a5_att` with the same seed as the control mean.
> Deviation: Lowell ruled at L7 (2026-12-07) that the A5 ATT and its intervals carry *exploratory*, because they depend on `a5_att`, a post-freeze change. Applied as a text change in commit 8d8d100, with no rerun.

  Write `a5.md` with the following:
  - the diagnostics (max R-hat, min bulk ESS, divergences);
  - the check and switch results;
  - the control mean and the ATT with 90% and 95% intervals;
  - spec §4's Bayesian reporting rule: assumptions, likelihood, prior and estimand listed separately, and which interval sources are included;
  - "no verdict" (spec §8.2).
- [x] **Step 7: Run** the tests and ruff, then `uv run python notebooks/nsw_05_a5.py` in the background. Expected: no `control` in any log row.
- [x] **Step 8: Commit** — `git add src/nsw_causal/a5.py tests/test_a5.py notebooks/nsw_05_a5.py reports/nsw/results/a5.md data/processed/nsw/near_treated_cps.parquet reports/nsw/DEVIATIONS.md reports/nsw/ACCESS_LOG.md && git commit -m "feat(g4): fit A5 on R with the N25 switch check (spec §8.3 step 3)"`

### Task 6: Marginal sensitivity model (spec §8.3 step 4, §9 required)

**Files:**
- Create: `src/nsw_causal/sensitivity.py`, `tests/test_sensitivity.py`, `notebooks/nsw_06_sensitivity.py`, `reports/nsw/results/sensitivity.md`, `reports/nsw/results/paper_check.md`

**Interfaces:**
- Produces:
  - `GRID = (1.0, 1.25, 1.5, 2.0, 3.0)`.
  - `msm_bounds(odds: np.ndarray, y: np.ndarray, lam: float) -> tuple[float, float]`: (ν⁻, ν⁺) by the threshold rule of memo lines 496–508, in O(n log n).
  - `@dataclass(frozen=True) class MsmReplicates`: `odds: list[np.ndarray]`, `y: list[np.ndarray]`, `ybar_t: np.ndarray`.
  - `collect_replicates(frame: pl.DataFrame, y: np.ndarray, seed: int, n_boot: int = 2000) -> MsmReplicates`: A2 odds refit on each replicate from `bootstrap_groups(frame)`. The control group is drawn but never read.
  - `ci_lambda(reps: MsmReplicates, lam: float, alpha: float = 0.05) -> tuple[float, float]`: the CI_Λ of memo lines 518–522.
  - `lambda_star(reps, alpha=0.05, tol=1e-3, cap=96.0) -> float | None` and `lambda_b(odds, y_c, ybar_c, tol=1e-3, cap=96.0) -> float | None`, with the G7 rules. None means "> cap".
  - `calibration_ratios(frame: pl.DataFrame, full_terms: Sequence[str] = CONFIG.phi_terms, reduced_terms: Sequence[str] = <CONFIG.phi_terms without CONFIG.sensitivity_calibration_terms>) -> np.ndarray`: r_j for the retained comparison men, the A2 odds on `full_terms` over those on `reduced_terms` (memo line 531).

- [x] **Step 1: Paper check (G6).** Read Zhao, Small and Bhattacharya (2019), `https://doi.org/10.1111/rssb.12327` (the arXiv preprint is acceptable). In `paper_check.md`, answer memo points 1–4 (lines 535–538) one by one, citing the paper's sections or equations. If any point fails, stop. Report to Lowell before Step 6.
- [x] **Step 2: Write the failing tests:**
  - `test_msm_bounds_match_vertex_enumeration`: n = 8, all 2⁸ vertices of the box, three Λ values, to 1e-12;
  - `test_msm_bounds_lambda_one_equals_a2`;
  - `test_msm_bounds_nested_in_lambda`;
  - `test_msm_bounds_scale_invariant_in_odds`;
  - `test_ci_lambda_nested_over_grid`;
  - `test_lambda_star_edge_cases`: 0 ∈ CI_1 gives 1.0, and an unreachable case gives None;
  - `test_lambda_star_bisection_tolerance`;
  - `test_collect_replicates_ignores_control_outcomes`;
  - `test_calibration_ratios_mean_one_under_correct_models`: covariates Gaussian with equal covariance in both groups and different means, on linear terms only (for example `age`, `educ`, `re74`, `re75`), passed as `full_terms` and `reduced_terms`. Both logistic models are then exactly correct. With n = 20,000, the mean of r is within 0.05 of 1.
- [x] **Step 3: Run**, expect FAIL. **Step 4: Implement.** **Step 5: Run**, expect PASS. Then the full suite and ruff.
- [x] **Step 6: Run the notebook** on R, with `y` from `outcomes_thousands(('treated', 'cps'), 'G4 step 4 sensitivity')` and seed 20261209. Assert that `reps.ybar_t` equals `ybar_t` in `boot_r_cps_step3.parquet`, and that the A2 control means at Λ = 1 equal `cm_A2`, both within an absolute 1e-10. Write `sensitivity.md` with:
  - the bounds on the ATT and CI_Λ (95%, freeze §6.2) for each Λ in `GRID`;
  - Λ\*;
  - the quantiles (0.05, 0.25, 0.5, 0.75, 0.95) of r_j, and for each Λ the share of r_j in [1/Λ, Λ];
  - "Λ_b: after unblinding (Task 9)".
> Deviation: the memo row 6 ceiling check (capped CPS men in R and their A2 weight share) was added to this step, under "Memo row 6 check" in `sensitivity.md` (ledger ruling, Task 4; accepted by Lowell at L7).
- [x] **Step 7: Commit** — `git add src/nsw_causal/sensitivity.py tests/test_sensitivity.py notebooks/nsw_06_sensitivity.py reports/nsw/results/sensitivity.md reports/nsw/results/paper_check.md reports/nsw/ACCESS_LOG.md && git commit -m "feat(g4): marginal sensitivity bounds for A2 (spec §8.3 step 4, §9)"`

### Task 7: Optional omitted-variable-bias analysis (spec §9, optional)

Second to cut (D5). Cut it before L7 or not at all, because step 4 feeds the blinded statement.

**Files:**
- Create: `src/nsw_causal/ovb.py`, `tests/test_ovb.py`, `reports/nsw/results/ovb.md`
- Modify: `notebooks/nsw_06_sensitivity.py`

**Interfaces:**
- Produces:
  - `partial_r2(t: float, dof: int) -> float` = t² / (t² + dof).
  - `robustness_value(t: float, dof: int, q: float = 1.0, alpha: float | None = None) -> float`: Cinelli and Hazlett (2020), with f_q = q·|t|/√dof and RV = ½(√(f_q⁴ + 4f_q²) − f_q²). With `alpha`, it uses their adjusted form (their §4.2; cite the equation in the docstring).
  - `benchmark_bounds(...)`: the bounds on R²_{D~Z|X} and R²_{Y~Z|D,X}, and the adjusted estimate, for k_D = k_Y = 1 with the grouped benchmark `CONFIG.sensitivity_calibration_terms`. Take the formulas from their §6 and cite each equation in the docstring.

- [x] **Step 1: Write the failing tests:** `test_partial_r2_closed_form`; `test_rv_closed_form` (t = 4, dof = 100, against a hand computation in the test); `test_rv_zero_when_t_zero`; `test_benchmark_k_zero_leaves_estimate`.
- [x] **Step 2: Fail.** **Step 3: Implement.** **Step 4: Pass.**
- [x] **Step 5: Run.** Fit least squares of y on [1, A, φ] over retained treated and CPS men on R. Write to `ovb.md`: the coefficient of A, its t and dof, `partial_r2`, RV for q = 1 and with α = 0.05, and the 1× RE75 benchmark bounds. State the conditions under which the coefficient is the ATT (spec §9): a constant effect, or a correct linear model with no effect heterogeneity in φ. No comparison with Imbens and Xu (G3).
> Deviation: the ATT-conditions text follows spec line 345, not this plan's either/or wording, which stated a false condition. The Cinelli-Hazlett sections are §4.3.1 eq 19-20 and §4.4 eq 21-22, not §4.2 and §6. Both accepted by Lowell at L7 (D1(a), D1(e)).
- [x] **Step 6: Commit** — `git add src/nsw_causal/ovb.py tests/test_ovb.py notebooks/nsw_06_sensitivity.py reports/nsw/results/ovb.md reports/nsw/ACCESS_LOG.md && git commit -m "feat(g4): optional omitted-variable-bias analysis (spec §9)"`

### Task 8: The L7 packet, Lowell's statement, merge and fast-forward

**Files:**
- Create: `reports/nsw/results/G4_SUMMARY.md`

- [x] **Step 1: Write `G4_SUMMARY.md`** from the files of Tasks 3–7 only (spec §8.3 steps 1–4):
  - one table each for the placebo, the estimates (A0–A6), A5, the pre-trend check, sensitivity and the optional analysis;
  - the cuts, if any (D5);
  - the `DEVIATIONS.md` rows to date;
  - the proposed score of item 2;
  - the 300-word limit and the step-5 wording of spec §8.3, quoted.

  It contains no draft, outline or suggested wording of the statement (spec §4).
- [x] **Step 2: Verify** that no control outcome was read: `grep control reports/nsw/ACCESS_LOG.md` prints only the G0 row. Run the full suite and ruff. Commit — `git add reports/nsw/results/G4_SUMMARY.md && git commit -m "docs(g4): summarize steps 1-4 for Lowell's blinded statement"`

> **Checkpoint L7 (Lowell): blinded statement and G4 sign-off.**
> Lowell rules on the item-2 score in `prediction_scores.md` and on any cut. He writes `reports/nsw/BLINDED_STATEMENT.md` himself, 300 words at most (spec §8.3 step 5). In the same commit he adds `G4 signed off (Lowell, <date>)` at the end of `G4_SUMMARY.md`.
> Gate: that commit exists on the branch.

- [x] **Step 3: Check the length, then open the G4 PR and merge it.** `wc -w reports/nsw/BLINDED_STATEMENT.md` must print 300 or fewer. If not, report it to Lowell, and do not edit his text. Then open the PR and rebase-merge it (pr-lifecycle rules). The PR carries the statement.
> Deviation: G4 merged with a merge commit (fce01f9), not a rebase-merge. A GitHub rebase-merge writes new SHAs and would orphan the heads that `ACCESS_LOG.md` and the results files cite (ledger ruling, Task 8).
- [x] **Step 4: Fast-forward `main` in the main checkout (D1).** `git fetch origin main:main` refuses there, because `main` is checked out in that worktree. Instead:
  1. `git -C /Users/lowell/Projects/nsw-causal status --porcelain` must print only `?? specs/pdfs/`;
  2. `git -C /Users/lowell/Projects/nsw-causal rev-parse --abbrev-ref HEAD` must print `main`;
  3. `git -C /Users/lowell/Projects/nsw-causal fetch origin`;
  4. `git -C /Users/lowell/Projects/nsw-causal merge --ff-only origin/main`.

  If any check fails, stop and report.
- [x] **Step 5: Check the lock.** `git cat-file -e refs/heads/main:reports/nsw/BLINDED_STATEMENT.md && echo statement-on-main`. Expected: `statement-on-main`. G5 starts on a fresh branch from the updated `main`.

---

## Gate G5: benchmark, report, PSID-1

### Task 9: Benchmark, bias and verdicts (spec §8.3 step 6)

**Files:**
- Create: `notebooks/nsw_07_benchmark.py`, `reports/nsw/results/benchmark.md`, `reports/nsw/results/boot_r_cps_step6.parquet`
- Modify: `reports/nsw/results/re78_audit.md`, `reports/nsw/results/sensitivity.md`, `reports/nsw/results/prediction_scores.md`, `reports/nsw/ACCESS_LOG.md`

- [x] **Step 1: Gate, then the controls' RE78 audit (D1, D2).** The notebook's first cell runs the `cat-file` check of Task 8, Step 5, and stops unless it passes. Then `outcomes_thousands(('control',), 'G5 step 6 RE78 audit', allow_control=True)`. Append the controls' zero counts and ceiling check to `re78_audit.md`.
- [x] **Step 2: Benchmark and $\hat b$.** Load the outcomes `('treated', 'control', 'cps')` with `allow_control=True`. Run `arm_stat(frame, y, with_benchmark=True)` with seed 20261209 and the three groups. Assert against `boot_r_cps_step3.parquet`: `fingerprint` equal exactly in every replicate, and every `cm_` and `att_` column with the same NaN pattern and equal within an absolute 1e-10. If the fingerprints differ, stop: the replicates drifted (Review Focus 2). If only the values differ, stop and report both maxima. Save to `boot_r_cps_step6.parquet`.
- [x] **Step 3: Verdicts and checks.** Write to `benchmark.md`:
  - the benchmark with its 95% interval, and `bench_adj` with the G9 flag;
  - for each arm, $\hat b$ with its 90% and 95% intervals and `n_failed`;
  - `bias_verdict` for A2 and A6 only (freeze §2), stating that no multiplicity correction is applied (spec §8.2);
  - A5 against the benchmark: `ybar_c` minus its control-mean draws, the same sign as every other arm's $\hat b$ (D3), as an interval with "no verdict".
> Deviation: the A5 control-mean draws were not saved in G4, so the notebook refits the two-part model with seeds 20261213 and 20261214 and asserts that it reproduces `a5.md`. It did, exactly (ledger ruling, Task 9).
- [x] **Step 4: Λ_b.** `lambda_b` on the point A2 odds and `ybar_c`. Append it to `sensitivity.md`.
- [x] **Step 5: Propose the scores of items 1 and 3** (G11) in `prediction_scores.md`, each marked "Claude's proposal; Lowell rules at L8".
- [x] **Step 6: Run** the notebook. Expected: the gate passes, the reproduction assert holds, and two control grants appear in the log. Commit — `git add notebooks/nsw_07_benchmark.py reports/nsw/results/ reports/nsw/ACCESS_LOG.md && git commit -m "feat(g5): benchmark, bias estimand and verdicts (spec §8.3 step 6)"`

### Task 10: `REPORT.md`, `BRIEF.md`, `README.md` and the final `DEVIATIONS.md`

**Files:**
- Create: `reports/nsw/REPORT.md`, `reports/nsw/BRIEF.md`, `README.md` (replace the stub, if any)
- Modify: `reports/nsw/DEVIATIONS.md`

- [x] **Step 1: Write `REPORT.md`.** The credit line of spec §4 comes near the top, verbatim. Page one gives the estimand, the identifying assumptions in plain words, and the benchmark, placebo and sensitivity verdicts with intervals (done-means 1). Sections:
  - regions and who was trimmed, citing `design_tables.md`;
  - the placebo;
  - the estimates;
  - A5, under spec §4's Bayesian reporting rule;
  - sensitivity, with Λ\*, Λ_b and the calibration;
  - the benchmark and verdicts;
  - A2's $\hat b$ beside A6's, against both expectations of G12 (done-means 3a);
  - the simulation rows beside the predictions (done-means 3, citing `reports/nsw/sim/TABLE.md` and memo "Prediction scoring");
  - the prediction scores;
  - "PSID-1", left as a placeholder for Task 11;
  - limitations;
  - reproducibility: commands, seeds, `uv.lock` versions, data digests, and the tag (done-means 7).

  Limitations must say:
  - the lock is an honor system;
  - intervals treat comparison men as independent draws and ignore uncertainty in R;
  - the placebo is a pre-registered diagnostic;
  - agreement among arms, balance, model fit and a passed placebo cannot establish the identifying assumption (done-means 5);
  - the sample-definition sensitivity of the DW subsample (spec §5.1);
  - retained samples differ from Imbens and Xu's (spec §7.2), without their numbers.
- [x] **Step 2: Write `BRIEF.md`**: one page for a non-technical reader, holding the question, the answer with its interval, how far to trust it, and the credit line.
- [x] **Step 3: Write `README.md`.** The first screen holds the question, the verdict with its interval, and the credit line (spec §10, "For the public version"). Then: how to reproduce (`uv sync`, the notebooks in order, the digest check), the repository layout, and links to the report and the brief. Leave out the project's origin, alternatives and intended audience (`CLAUDE.md`).
- [x] **Step 4: Finish `DEVIATIONS.md`.** Every post-freeze change has a row with its timing. Add a closing line stating whether any design change occurred after G3.
- [x] **Step 5: Checklist and `CLAUDE.md` proposal.** Under a "Done means" heading in the PR description draft, map each spec item (1–7, 3a) and each anti-goal (spec §2) to a section of `REPORT.md`. Fix any gap. Draft new text for `CLAUDE.md` lines 43, 50, 63 and 70–74 (G1) as a block for Lowell. Do not edit `CLAUDE.md`.
> Deviation: the checklist and the `CLAUDE.md` proposal went to the git-ignored plan workspace, not a PR description draft. Lowell gave the go-ahead at L8, and the corrected `CLAUDE.md` text landed in commit 5635b2c.
- [x] **Step 6: Commit** — `git add reports/nsw/REPORT.md reports/nsw/BRIEF.md README.md reports/nsw/DEVIATIONS.md && git commit -m "docs(g5): report, brief, README and deviations log"`

### Task 11: PSID-1 through the frozen pipeline (spec §8.4, D3)

First to cut (D5). If cut, the report's PSID-1 section reads "cut (spec §4 order)".

**Files:**
- Create: `notebooks/nsw_08_psid.py`, `data/processed/nsw/region_psid.parquet`, `data/processed/nsw/region_placebo_psid.parquet`, `data/processed/nsw/near_treated_psid.parquet`, `reports/nsw/results/psid.md`, `reports/nsw/results/boot_r_psid.parquet`
- Modify: `reports/nsw/REPORT.md`, `reports/nsw/ACCESS_LOG.md`

- [x] **Step 1: Regions.** On `load_covariates(('treated', 'control', 'psid'))`, run `fit_membership_bart` with seeds 20261207 and 20261208, ndpost = nskip = 2000 and 4 chains, for `CONFIG.bart_covariates` (R) and `CONFIG.placebo_bart_covariates` (R_P). Apply `retained_region(fit, 0.8, 0.5)`. Apply the freeze §5.5 stability rule, doubling once if needed (G13). Save the regions with the notebook-02 writer and record their digests in `psid.md`. Build N25 with `near_treated(fit, region, 'psid')` from the seed-20261207 fit, and record its count.
- [x] **Step 2: Diagnostics** (spec §7.2, §8.4): counts kept and dropped by sample and reason, the stability counts, the weight diagnostics for A1–A3 and A6, A3 drops, and standardized differences on φ. Reuse the notebook-02 cells with `'psid'` for `'cps'`.
- [x] **Step 3: Placebo, estimates, A5, sensitivity and benchmark,** with Tasks 3–6 and 9's functions and seeds on PSID's own regions:
  - `placebo_stat` on its R_P;
  - `arm_stat(..., with_benchmark=True)` on its R, saved to `boot_r_psid.parquet`;
  - `pretrend_stat`;
  - A5 with N25 and the freeze §6.2 seeds;
  - `msm_bounds`, CI_Λ, Λ\*, Λ_b and the calibration ratios;
  - verdicts for A2 and A6.
> Deviation: on R_P,psid, A2 failed in 44 of 2,000 placebo replicates, over the G10 limit, so the PSID-1 placebo verdict is withheld. Lowell ruled on 2026-12-07 that it stays withheld. `DEVIATIONS.md` records it (*exploratory*).

  The benchmark and $\hat b$ use PSID's R (same-population rule).
- [x] **Step 4: Run** the notebook in the background. Expected: the files exist. A2 or A6 `n_failed` above 20 is reported, not hidden (G10, G13).
- [x] **Step 5: Fill the report's PSID-1 section.** Say that the run came after unblinding and that only c changed (spec §8.4). Set its numbers beside CPS-SSA-1's, each with its own region.
- [x] **Step 6: Commit** — `git add notebooks/nsw_08_psid.py data/processed/nsw/region_psid.parquet data/processed/nsw/region_placebo_psid.parquet data/processed/nsw/near_treated_psid.parquet reports/nsw/results/psid.md reports/nsw/results/boot_r_psid.parquet reports/nsw/REPORT.md reports/nsw/ACCESS_LOG.md && git commit -m "feat(g5): run PSID-1 through the frozen pipeline (spec §8.4)"`

> **Checkpoint L8 (Lowell): G5 sign-off.**
> Lowell reviews `REPORT.md`, `BRIEF.md`, `README.md` and `DEVIATIONS.md`, and rules on the scores of items 1 and 3. He gives or withholds the go-ahead for the `CLAUDE.md` text (G1). After that, the comparison with Imbens and Xu is his step (spec line 362).
> Gate: `G5 signed off (Lowell, <date>)` committed at the end of `REPORT.md`. Then open the G5 PR, rebase-merge it, and run the Plan Completion Protocol.
>
> Deviation: G5 merged with a merge commit (89410fc), not a rebase-merge, so that `ed7f800`, which `ACCESS_LOG.md`, `psid.md` and `REPORT.md` cite, stays reachable from `main` (ledger ruling, final review).
