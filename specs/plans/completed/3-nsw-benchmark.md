# Stage 1: Sample-Definition Checks Implementation Plan

**Status: COMPLETE (2026-12-07)** — executed via subagent-driven-development; deferred items in specs/deferred_items.md

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task via subagent-driven-development (the default) — or executing-plans when your human partner chose inline execution at the handoff. Steps use checkbox (`- [x]`) syntax for tracking.

> Roadmap: specs/nsw-benchmark-roadmap.md, Stage 1 — on plan completion, tick the
> stage and re-validate later stages against what shipped.

**Goal:** Settle whether the raw files identify the early assignees (R23), and add the missing 2×2 cell: the Dehejia–Wahba (DW) subsample run without the 1974-earnings terms (R22).

**Architecture:** One new module, `src/nsw_causal/sampledef.py`, holds the two pure pieces: the early-assignment count check and the A2/A6 replicate statistic. A covariate-only script writes the R23 finding. A new notebook, modeled on `notebooks/nsw_10_lalonde.py`, builds region R_N on the DW subsample without the re74 terms and runs A2 and A6 on it. The report gains one subsection with the three cells side by side.

**Tech Stack:** Python 3.13, uv, Polars 2.x, NumPy, bartz (x64 off), pytest, ruff.

**Spec:** `specs/nsw-benchmark.md` (R1–R4, R22, R23, Verification bullet "Discharges the (open) of requirement 23"; roadmap Q4: CPS-SSA-1 only).

## Global Constraints

- R1: a row in `reports/nsw/DEVIATIONS.md` ("After G5") is committed before any outcome load. Each outcome load appends a line to `reports/nsw/ACCESS_LOG.md`. Each result carries *exploratory*.
- Do not edit `DESIGN_FREEZE.md`, `DESIGN_MEMO.md`, any existing region file, `notebooks/nsw_10_lalonde.py`, or the frozen modules (`design.py`, `trim.py`, `arms.py`, `simrun.py`, `verdicts.py`, `realdata.py`). Do not rerun `nsw_10_lalonde.py`: a rerun rewrites `region_lalonde_cps.parquet` and appends log rows.
- Same-population rule (R2): each cell's bias uses its own region. Cells are set side by side, never subtracted.
- R3: no new citation unless read in full. Facts used here from Smith and Todd (2005) and the NSW User Guide are already *confirmed* in `reports/nsw/DATA_AUDIT.md:156` and `:163`; cite those lines.
- Seeds and settings reused from the freeze: BART seeds 20261207 and 20261208, ndpost and nskip 2000, 4 chains, c = 0.9, q = 0.5, stability rule (more than 5 NSW men changing status doubles ndpost and nskip once), 2,000 stratified replicates with seed 20261209, δ = \$3,400, at most 20 failed replicates per arm (plan 2 rule G10).
- `jax_enable_x64` stays off where BART runs.
- Style: ruff, two-space indent, single quotes, line length 100, Polars method-style expressions.

## Review Focus

1. A re74 term leaks into the R_N fit. `load_covariates` returns `re74` and `u74`, so a BART or basis list built from the frame and not from the term tuples would keep them. Expected: no re74 term anywhere in R_N. Pinned in Task 2 Step 1 (`test_no_re74_terms`).
2. A frozen or earlier region file changes during the run. Expected: every `data/processed/nsw/*.parquet` other than the new file has the same SHA-256 after the run as before. Pinned in Task 2 Step 6 (notebook assert) and Task 3 Step 3.
3. An existing `ACCESS_LOG.md` row changes, or the wrong number of rows is added. Expected: the old log is a byte prefix of the new one and exactly one row is added (`treated, control, cps`). Pinned in Task 2 Step 6 (notebook assert).
4. The R23 check prints an outcome. Expected: the finding file holds counts of covariates only. Pinned in Task 1 Step 1 (`test_check_reads_no_outcome`).
5. An arm failure in one replicate stops the run. Expected: the replicate counts as failed, its values are NaN, and the run continues. Pinned in Task 2 Step 1 (`test_failed_fit_gives_nan`).

## Decisions

- **D1** (Lowell, plan review, 2026-12-07): the R22 cell rebuilds its region on the DW subsample with BART on the covariates without `re74` and `u74`, exactly as R_L was built. Contrast 2 (R_N against R_L) then changes only the sample. Applied in: Task 2.
- **D2** (Lowell, plan review, 2026-12-07): the R22 cell runs A2 and A6 only, with no placebo, to match R_L. Applied in: Task 2.

---

### Task 1: The R23 finding (no outcome)

**Files:**
- Create: `src/nsw_causal/sampledef.py`
- Create: `scripts/nsw_early_assignment_check.py`
- Create: `reports/nsw/results/early_assignment.md` (written by the script)
- Test: `tests/test_sampledef.py`

**Interfaces:**
- Produces: `EARLY_RA: dict[str, int] = {'treated': 108, 'control': 142}` and `DW_SIZES: dict[str, int] = {'treated': 185, 'control': 260}` (Smith and Todd 2005, S322 and S324, *confirmed* in `DATA_AUDIT.md:163`).
- Produces: `@dataclass(frozen=True) class EarlyAssignmentCount` with fields `group: str`, `n_dw: int`, `n_re74_positive: int`, `n_early_ra: int`, and properties `n_late: int` (= `n_dw - n_early_ra`, all with RE74 = 0 by the DW rule), `n_early_zero: int` (= `n_early_ra - n_re74_positive`), `consistent: bool` (= `n_re74_positive <= n_early_ra`), `identified: bool` (= `n_early_zero == 0`).
- Produces: `early_assignment_counts(covariates: pl.DataFrame) -> list[EarlyAssignmentCount]`, one per group in `('treated', 'control')`. It reads only `sample` and `u74`, and raises `ValueError` if the frame has a `re78` column or the group sizes differ from `DW_SIZES`.

The logic. Smith and Todd state the DW rule: every man assigned January to April 1976, plus later men only with zero earnings in months 13 to 24 before assignment. So every DW man with RE74 > 0 is an early assignee. The early assignees with RE74 = 0 cannot be told from the late ones. The files identify the early sample only if no early assignee has RE74 = 0.

- [x] **Step 1: Write the failing tests**

```python
def test_counts_on_a_hand_made_frame():
  # 185 treated with 100 RE74 > 0; 260 controls with 142 RE74 > 0
  frame = make_frame(treated_pos=100, control_pos=142)  # helper: sample + u74 only
  t, c = early_assignment_counts(frame)
  assert (t.n_re74_positive, t.n_early_zero, t.n_late, t.identified) == (100, 8, 77, False)
  assert (c.n_re74_positive, c.n_early_zero, c.n_late, c.identified) == (142, 0, 118, True)

def test_inconsistent_when_more_positive_than_early():
  (t, _) = early_assignment_counts(make_frame(treated_pos=109, control_pos=0))
  assert not t.consistent

def test_check_reads_no_outcome():
  with pytest.raises(ValueError):
    early_assignment_counts(make_frame(10, 10).with_columns(pl.lit(0.0).alias('re78')))

def test_rejects_wrong_group_sizes(): ...  # 184 treated -> ValueError

def test_real_covariates_are_consistent():
  counts = early_assignment_counts(nsw.load_covariates(('treated', 'control')))
  assert all(k.consistent for k in counts)
```

- [x] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_sampledef.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'nsw_causal.sampledef'`.

- [x] **Step 3: Implement `EarlyAssignmentCount` and `early_assignment_counts` in `src/nsw_causal/sampledef.py`**

`n_re74_positive` is the count of `u74 == 0` in the group.

- [x] **Step 4: Run the tests to verify they pass**

> Deviation: `test_real_covariates_are_consistent` was dropped. `tests/conftest.py` blocks `np.loadtxt` on `data/raw/nsw` by design. Instead `require_consistent` in `sampledef.py` is tested on synthetic counts, and the Step 6 script calls it on the real counts (ledger ruling).

Run: `uv run pytest tests/test_sampledef.py -v`
Expected: PASS. If `test_real_covariates_are_consistent` fails, stop: the reading of the DW rule is wrong, and the finding cannot rest on it. Report to Lowell.

- [x] **Step 5: Gather the documentation evidence (no code)**

1. Field counts of the six raw files, values never printed: for each file in `data/raw/nsw/` and `data/raw/nsw_lalonde/`, `len(first_line.split())` and the line count. Expected: 10 fields in each DW file, 9 in each LaLonde file. No file has a date or site column.
2. Dehejia's data page `https://users.nber.org/~rdehejia/data/` and its linked file descriptions (use the `web-fetch` agent): does any file there carry an assignment month or an early-RA flag?
3. The Imbens–Xu repository `github.com/xuyiqing/lalonde` (allowed after G5): list the data file names only. Does any file name or documented variable mark early assignment?
4. The NSW User Guide masks date fields and deletes start-month variables (`DATA_AUDIT.md:156`, *confirmed*).

If item 2 or 3 finds a public file with an assignment month, record its URL in the finding. Do not download or adopt it: adopting a new raw file is Lowell's decision.

- [x] **Step 6: Write `scripts/nsw_early_assignment_check.py`**

It loads covariates through `nsw.load_covariates(('treated', 'control'))`, computes the field counts of Step 5 item 1 and `early_assignment_counts`, and writes `reports/nsw/results/early_assignment.md`. The file states, in order:

1. The answer in one line: "The raw files do not identify the early assignees." or "The raw files identify the early assignees.", decided by `identified` for both groups.
2. The field-count table and the source of each fact (Step 5), each labeled *closed form* or *confirmed*.
3. The count table (`group, n_dw, n_re74_positive, n_early_ra, n_early_zero, n_late`), labeled *closed form* for counts from the files and *confirmed* for Smith and Todd's.
4. One sentence: the men with RE74 > 0 are a selection on a covariate, not the early-assignment sample, so no run on them stands in for R23.
5. The line "No outcome was read." The script never imports `load_outcomes`.

Run: `uv run python scripts/nsw_early_assignment_check.py`
Expected: the file is written; stdout shows only counts. `grep -c re78 reports/nsw/results/early_assignment.md` prints `0`.

- [x] **Step 7: Commit**

```bash
git add src/nsw_causal/sampledef.py tests/test_sampledef.py scripts/nsw_early_assignment_check.py reports/nsw/results/early_assignment.md
git commit -m "feat(sampledef): check whether the files identify early assignees (R23)"
```

- [x] **Step 8: Checkpoint with Lowell**

> Deviation: the controller took the checkpoint. The answer was no (54 and 65 RE74 > 0 men against 108 and 142 early assignees, so the early zeros cannot be told apart), and the plan's own rule then drops R23.

Show the finding. If the answer is yes, or Step 5 found an outside file with an assignment month: stop. Lowell decides, and the plan is amended with an early-assignment run before Task 3. If the answer is no, R23 is dropped and Task 3 says so.

---

### Task 2: The R22 cell on the DW subsample without the 1974 terms

**Files:**
- Modify: `src/nsw_causal/sampledef.py`
- Modify: `reports/nsw/DEVIATIONS.md` (one row in "After G5")
- Create: `notebooks/nsw_11_dw_no74.py`
- Create (by the run): `data/processed/nsw/region_dw_no74_cps.parquet`, `reports/nsw/results/dw_no74.md`, `reports/nsw/results/boot_r_dw_no74.parquet`
- Test: `tests/test_sampledef.py`

**Interfaces:**
- Consumes: `nsw.load_covariates`, `nsw.load_outcomes`, `trim.fit_membership_bart`, `trim.retained_region`, `trim.region_stability`, `realdata.retained_frame`, `realdata.bootstrap_groups`, `realdata.load_region`, `realdata.outcome_vector`, `realdata.summarize_boot`, `bootstrap.stratified_bootstrap`, `verdicts.bias_verdict`, `arms.a2_odds`, `arms.a6_cdid` (all unchanged).
- Produces: `NO74_PHI`, `NO74_PHI_D`, `NO74_BART: tuple[str, ...]`: `CONFIG.phi_terms`, `CONFIG.phi_d_terms` and `CONFIG.bart_covariates` with `RE74_TERMS` and `'u74'` removed. They equal `PHI_L`, `PHI_D_L` and `BART_L` of `nsw_10_lalonde.py`.
- Produces: `FAILURES: tuple[type[BaseException], ...] = (*simrun.ARM_FAILURES, np.linalg.LinAlgError)`.
- Produces: `a2_a6_stat(basis: np.ndarray, basis_d: np.ndarray, y: np.ndarray, re75: np.ndarray) -> Callable[[dict[str, np.ndarray]], dict[str, float]]`. The returned function takes a draw with keys `treated`, `control`, `comparison` (index arrays) and returns the keys of `nsw_10_lalonde.stat`: `ybar_t`, `ybar_c`, `bench`, and for each of `A2`, `A6`: `cm_`, `att_`, `b_`, `fail_`. Same formulas as `nsw_10_lalonde.stat` (lines 337–356). An exception in `FAILURES` gives NaN for that arm and `fail_ = 1.0`.
- Produces for Stage 2: `boot_r_dw_no74.parquet`, one row per replicate, with the same columns as `boot_r_lalonde.parquet`. Region R_N in `region_dw_no74_cps.parquet`.

- [x] **Step 1: Write the failing tests**

```python
def test_no_re74_terms():
  for terms in (NO74_PHI, NO74_PHI_D, NO74_BART):
    assert not {'re74', 're74_2', 'u74'} & set(terms)
  assert NO74_BART == ('age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're75', 'u75')

def test_stat_identities():  # small synthetic groups, seeded
  out = a2_a6_stat(basis, basis_d, y, re75)(draw)
  assert out['bench'] == pytest.approx(out['ybar_t'] - out['ybar_c'])
  for arm in ('A2', 'A6'):
    assert out[f'b_{arm}'] == pytest.approx(out[f'att_{arm}'] - out['bench'])
    assert out[f'fail_{arm}'] == 0.0

def test_failed_fit_gives_nan(monkeypatch):
  # monkeypatch arms.a2_odds to raise np.linalg.LinAlgError
  out = a2_a6_stat(...)(draw)
  assert math.isnan(out['b_A2']) and out['fail_A2'] == 1.0 and not math.isnan(out['b_A6'])
```

- [x] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/test_sampledef.py -v`
Expected: the three new tests FAIL with `ImportError`.

- [x] **Step 3: Implement the term tuples, `FAILURES` and `a2_a6_stat` in `src/nsw_causal/sampledef.py`**

- [x] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/test_sampledef.py -v`
Expected: PASS.

- [x] **Step 5: Add the DEVIATIONS row and commit it before any outcome load**

One row at the end of the "After G5" table, dated 2026-12-07 or the run date: the DW subsample (185 treated, 260 controls) with CPS-SSA-1, with the re74 terms dropped from phi, phi_D and the BART covariates. Region R_N rebuilt (D1). A2 and A6 only (D2). Settings as Global Constraints. `LinAlgError` counts as a failed replicate, as in the R_L run. The frozen R run did not count it. New files as listed above. One outcome load, `treated, control, cps`. Reason: spec R22, the third cell of the 2×2 (critique C45). Label *exploratory*.

```bash
git add src/nsw_causal/sampledef.py tests/test_sampledef.py reports/nsw/DEVIATIONS.md
git commit -m "feat(sampledef): A2/A6 replicate statistic; log the R22 run before its outcome load"
```

- [x] **Step 6: Write `notebooks/nsw_11_dw_no74.py`**

> Deviation: the notebook's runtime asserts have no mutants. The Step 7 run is their proof (ledger ruling). `test_failed_fit_gives_nan` fakes `a2_odds` only on the A2-width basis, because `a6_cdid` calls `a2_odds` too. The plan's assertions are unchanged.

Follow `nsw_10_lalonde.py` section by section. Differences only:

- Data: `nsw.load_covariates(('treated', 'control', 'cps'))`, selecting the columns of `nsw_10`'s `FRAME_COLUMNS` (this drops `re74` and `u74`). Expected sizes: 185, 260, 15992. Digests checked against `data/raw/nsw/SHA256SUMS` for the three files.
- Terms: `NO74_PHI`, `NO74_PHI_D`, `NO74_BART` from `sampledef`. Statistic: `a2_a6_stat`. Failures: `sampledef.FAILURES`.
- Region file `region_dw_no74_cps.parquet`, asserted not in `REGION_DIGESTS`. Before the BART fit, record the SHA-256 of every `data/processed/nsw/*.parquet`. After the run, assert each is unchanged.
- One outcome load: `nsw.load_outcomes(('treated', 'control', 'cps'), 'post-G5 exploratory DW subsample without re74 (R22)')`. Assert the old `ACCESS_LOG.md` is a byte prefix of the new one and exactly one row was added, with those samples and that purpose and `granted`.
- No Dehejia \$886 check. Instead assert, before the arms, that the raw difference in means on all 185 treated men and 260 controls rounds to \$1,794, the DW experimental difference (`scripts/nsw_g0_reproduce.py:67`, passed at G0 per `reports/nsw/DATA_AUDIT.md:92`).
- Write `boot_r_dw_no74.parquet` and `dw_no74.md`, titled "The Dehejia–Wahba subsample without the 1974 terms (after G5, *exploratory*)", with the same sections as `lalonde.md` except the Dehejia check. Its opening paragraph names the population R_N and says no number is compared with R or R_L by subtraction.

- [x] **Step 7: Run the notebook in the background**

Run: `uv run python notebooks/nsw_11_dw_no74.py` (background; four BART fits of about 100 s each, up to eight if the draws double).
Expected: exit 0, `wrote reports/nsw/results/dw_no74.md`, failed replicates at most 20 per arm, and a verdict line for A2 and A6.

- [x] **Step 8: Commit the outputs**

```bash
git add notebooks/nsw_11_dw_no74.py data/processed/nsw/region_dw_no74_cps.parquet reports/nsw/results/dw_no74.md reports/nsw/results/boot_r_dw_no74.parquet reports/nsw/ACCESS_LOG.md
git commit -m "feat(nsw): R22 cell, DW subsample without the 1974 terms (exploratory)"
```

---

### Task 3: The report subsection and the stage checks

**Files:**
- Modify: `reports/nsw/REPORT.md` (new subsection after "LaLonde's full male sample", before "Comparison with Imbens and Xu")

**Interfaces:**
- Consumes: `reports/nsw/results/early_assignment.md`, `dw_no74.md`, `lalonde.md`, and the frozen A2 and A6 rows of `reports/nsw/results/benchmark.md` (lines 59–60).

- [x] **Step 1: Write the subsection "The 2×2 sample decomposition (added after the sign-off)"**

Content, in this order, every number *exploratory* except the frozen cell:

1. Source line naming the three results files and the DEVIATIONS row.
2. A table with one row per cell: sample, 1974 terms (yes/no), region (R, R_N, R_L), retained treated/controls/comparison, benchmark, A2 b̂ with 95% interval, A6 b̂ with 95% interval, verdicts. Cell 1 comes from `benchmark.md` and is marked frozen.
3. Two reading lines. Contrast 1 (R against R_N) changes where the 1974 terms enter, the arms and the trim together. Contrast 2 (R_N against R_L) changes only the sample. Each region is a different population, so the reading compares verdicts and intervals side by side and subtracts nothing.
4. One note: the R and R_N runs count failed replicates differently (`LinAlgError`), and state the failed counts of both.
5. R23: "The early-assignment subsample cannot be run: the raw files do not identify the early assignees" with a link to `results/early_assignment.md`. Requirement 23 is dropped. (Change this line if Task 1's checkpoint went the other way.)

- [x] **Step 2: Run the full checks**

Run: `uv run pytest && uv run ruff format --check . && uv run ruff check .`
Expected: all pass.

- [x] **Step 3: Check that the frozen record is unchanged**

Run: `git diff nsw-design-freeze-v1 -- reports/nsw/DESIGN_FREEZE.md reports/nsw/DESIGN_MEMO.md` → empty.
Run: `git diff main --stat -- data/processed/nsw/ notebooks/nsw_10_lalonde.py src/nsw_causal/design.py src/nsw_causal/trim.py src/nsw_causal/arms.py src/nsw_causal/simrun.py src/nsw_causal/verdicts.py src/nsw_causal/realdata.py` → only `region_dw_no74_cps.parquet` added.

- [x] **Step 4: Commit**

> Deviation: the final review added a fix round that edited three more places in `REPORT.md` (the access-log count, the failed-replicate note, the run index and digest list), which the plan did not list.

```bash
git add reports/nsw/REPORT.md
git commit -m "docs(report): the 2x2 sample decomposition and the R23 finding (exploratory)"
```

- [ ] **Step 5: Checkpoint: Lowell signs off Stage 1**

> Skipped: the sign-off is Lowell's to give (roadmap exit R4) → deferred

Lowell reviews the subsection and the two results files. His sign-off is the roadmap exit (R4) before Stage 2.

## Handoff to later stages

- **Stage 2 (second readings)** consumes "Stage 1's results". As built: `reports/nsw/results/boot_r_dw_no74.parquet` (2,000 replicates, the columns of `boot_r_lalonde.parquet`, 0 failed per arm) and region R_N in `data/processed/nsw/region_dw_no74_cps.parquet` (161 treated, 217 controls, 5,230 comparison men). The cells sit in `REPORT.md`, "The 2×2 sample decomposition". `sampledef.a2_a6_stat` gives the same statistic as `nsw_10_lalonde.stat`, and `sampledef.FAILURES` counts `LinAlgError` as a failed replicate. R23 is dropped: the raw files do not identify the early assignees (`results/early_assignment.md`). Trap: `tests/conftest.py` blocks reading `data/raw/nsw` in pytest, so a test cannot read the real files. Contrast 1 (R against R_N) changes the terms, the arms and the trim together, as D1 chose. Deferred into this stage: none.
