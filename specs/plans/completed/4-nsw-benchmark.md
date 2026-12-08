# Stage 2: Second Readings Implementation Plan

**Status: COMPLETE (2026-12-07)** — executed via subagent-driven-development; deferred items in specs/deferred_items.md

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task via subagent-driven-development (the default) — or executing-plans when your human partner chose inline execution at the handoff. Steps use checkbox (`- [ ]`) syntax for tracking.

> Roadmap: specs/nsw-benchmark-roadmap.md, Stage 2 — on plan completion, tick the
> stage and re-validate later stages against what shipped.

**Goal:** Add the second readings of the existing results beside each frozen verdict: correspondence-test labels (R5), three alternative margins (R6), a "difference" branch for the placebo (R7), the De Bartolomeis lower bound on confounding (R8), the Λ* wording (R9), bracketing (R10), a pre-trend gate on A6 (R11), both prediction-scoring rules (R12) and the deferred item for future runs (R26).

**Architecture:** Pure reading rules go in a new module, `src/nsw_causal/readings.py`, which works on intervals, points and replicate arrays only, so Stage 6 can call it inside each simulation replication. A script applies the rules to the stored replicates and writes `results/second_readings.md`, with no outcome load. The R8 bound has its own module, `src/nsw_causal/lower_bound.py`, and a script that repeats the frozen A2 refits per replicate (one outcome load per sample). The R12 scoring is pure functions in `src/nsw_causal/scoring.py` and a script over the committed simulation parquets. The report gains short reading blocks beside the sections they qualify.

**Tech Stack:** Python 3.13, uv, Polars 2.x, NumPy, SciPy (`scipy.stats.norm`), pytest, ruff.

**Spec:** `specs/nsw-benchmark.md` (R1–R4, R5–R12, R26; Verification bullets on DEVIATIONS rows, the freeze diff, *exploratory* labels, the hand-made-interval tests, the reference list and the checks). Roadmap: `specs/nsw-benchmark-roadmap.md`, Stage 2. Stage 1 inputs: `specs/plans/completed/3-nsw-benchmark.md`, "Handoff to later stages".

## Global Constraints

- R1: a row in `reports/nsw/DEVIATIONS.md` ("After G5") is committed before each analysis runs, and before any outcome load. Each outcome load appends one line to `reports/nsw/ACCESS_LOG.md`. Every new number carries *exploratory* and names its region (R, R_P, R_psid, R_P,psid, R_L, R_N).
- Do not edit `DESIGN_FREEZE.md`, `DESIGN_MEMO.md`, `BLINDED_STATEMENT.md`, the predictions, any region file, any existing results file, any notebook, or any existing module in `src/nsw_causal/` (tagged or not: `verdicts.py`, `realdata.py`, `sensitivity.py` and `sampledef.py` are read-only here). New code goes in new files. Frozen labels in `REPORT.md` stay as written; readings are added beside them.
- R2, same population: each reading uses the bias, benchmark and estimate of one region. Regions are set side by side, never combined.
- R3: a work enters the report or `specs/nsw-refrences.md` as support only after a full read. A fact from the critique or a partial read is marked *confirm*. Unread leads (Deville and Särndal, Hill and Su, Kline, Duan, Manning and Mullahy, Reifeis and Hudgens, Hall, DiCiccio and Efron) are not cited.
- R4: Lowell's PSID-1 placebo withholding ruling (`DEVIATIONS.md:9`) stands. No reading gives that placebo a verdict (D4).
- Units: the replicate parquets and all estimator code are in \$1,000s. Results files print dollars. Rules take \$1,000s. δ = 3.4, δ_P = 1.0 (`verdicts.DELTA`, `verdicts.DELTA_P`), net-of-transfer margin 1.35 (\$1,350, *confirm* against LaLonde 1986).
- Bootstrap settings reused unchanged: 2,000 stratified replicates, seed 20261209, groups `treated`, `control`, `comparison`; percentile intervals with NumPy's linear rule; `boot_sd` with ddof 1 over the non-NaN draws (`realdata.summarize_boot`).
- Style: ruff, two-space indent, single quotes, line length 100, Polars method-style expressions.

## Review Focus

1. Mixed units: a margin in dollars applied to an interval in \$1,000s, or the reverse. Expected: every reading in `second_readings.md` matches the frozen verdict at δ = 3.4 when given δ = 3.4, and R_L's sign-preserving margin is \$1,003.61. Pinned in Task 3 Step 1 (`test_frozen_verdicts_reproduce`, `test_sign_preserving_margin_rl`).
2. NaN replicates: PSID-1 has 3 failed A2 and A6 replicates. Expected: the standardized difference uses the 1,997 finite draws and says so, and no reading is NaN. Pinned in Task 2 Step 1 (`test_standardized_difference_skips_nan`) and Task 3 Step 1 (`test_psid_readings_finite`).
3. The withheld PSID-1 placebo gets a reading by accident. Expected: its row reads `withheld (G10); second reading not applied`. Pinned in Task 3 Step 1 (`test_psid_placebo_not_read`).
4. The R8 test is not monotone in Λ, so bisection returns a wrong bound. Expected: the script checks acceptance on the grid (1, 1.25, 1.5, 2, 3), stops if it is not monotone, and the bound is the first acceptance. Pinned in Task 4 Step 1 (`test_lower_bound_first_acceptance`) and Task 5 Step 3 (script assert).
5. The 49 transcribed claims misalign with the simulation rows (wrong arm, wrong kind). Expected: the two-tier rule reproduces the memo's score on every row, and the totals 40 / 4 / 5. Pinned in Task 6 Step 1 (`test_two_tier_reproduces_memo`).

## Decisions

Plan approved by Lowell at plan review on 2026-12-07, for Subagent-Driven execution.

- **D1** (Lowell, plan review, 2026-12-07): the R6 and R10 readings also cover R_N, the Stage 1 cell, as a fourth row beside R, R_psid and R_L. Applied in: Task 3, Task 7.
- **D2** (Lowell, plan review, 2026-12-07): R8 uses the joint-replicate adaptation of De Bartolomeis et al.'s test: T± from the bias bounds over the bootstrap SD of the same per-replicate difference, α/2 in each tail. The paper's independent-sample variance is not used. Applied in: Task 4, Task 5.
- **D3** (Lowell, plan review, 2026-12-07): R8 may load outcomes (`treated, cps`, then `treated, psid`) to repeat the frozen A2 refit in each replicate, with the same seed, asserted equal to the stored step-3 values. Applied in: Task 5.
- **D4** (Lowell, plan review, 2026-12-07): the R7 reading is not applied to the withheld PSID-1 placebo. Applied in: Task 3, Task 7.
- **D5** (Lowell, plan review, 2026-12-07): the R11 gate is applied to R_psid's pre-trend interval, with its 44 failed replicates and the G10 limit of 20 printed beside the gate. Applied in: Task 3, Task 7.
- **D6** (Lowell, handoff review, 2026-12-07): the R8 overlap check runs before any outcome load and is reported as a diagnostic beside the bound (treated men outside comparison support, and which patterns and ranges). It does not stop the run. Applied in: Task 5.

---

### Task 1: Read and record the new sources (R3)

**Files:**
- Modify: `specs/nsw-refrences.md` (append entries in the file's existing style)

**Interfaces:**
- Produces: one entry per work, each saying what was read, how (full text, excerpt, summary) and on what date. Tasks 3, 5 and 7 cite only facts these entries record.

The works and the facts each must supply:

| Work | Facts needed |
|---|---|
| Steiner, P. M., and Wong, V. C. (2018). Assessing correspondence between experimental and nonexperimental estimates in within-study comparisons. *Evaluation Review* 42(2), 214–247. | The four outcomes of the correspondence test and their definitions (equivalence, difference, trivial difference, indeterminacy). |
| Ding, P., and Li, F. (2019). A bracketing relationship between difference-in-differences and lagged-dependent-variable adjustment. *Political Analysis* 27(4), 605–615 (arXiv 1903.06286). | The bracketing result and its conditions. |
| The RCT-DUPLICATE paper that defines estimate agreement and standardized-difference agreement (expected: Franklin et al. 2021, *Circulation* 143(10), 1002–1013; confirm which paper defines them). | The two agreement measures and their thresholds. |
| De Bartolomeis, P., Abad, J., Donhauser, K., and Yang, F. Hidden yet quantifiable: a lower bound for confounding strength using randomized trials (arXiv 2312.03871; AISTATS 2024). | Algorithm 1, the bound Γ̂_LB (equation 2), Assumptions 2.1–2.3, Propositions 3.1 and 3.2. |
| LaLonde (1986), note 6 (existing entry, line 27). | Whether the \$2,700 net-of-transfer cost can be checked against the original. If not, it stays *confirm*. |

- [x] **Step 1: Resolve each citation.** Check each DOI or arXiv id with OpenAlex or Crossref, and confirm title, authors, year, volume and pages.
- [x] **Step 2: Read each work in full** (arXiv full text, publisher PDF, or a legal open copy). Record the facts in the table above with page or section locators.
- [x] **Step 3: Write the entries.** A work read in full gets an entry with no *confirm*. A work that cannot be read in full gets an entry marked *confirm* that says what was read. Tasks 3 and 7 then name it only beside *confirm*, never as support. List each such work in the task report: it becomes a deferred item for Stage 7.

> Deviation: three works stay *confirm*: Steiner and Wong (2018), read at abstract level only, LaLonde (1986) note 6 with its \$2,700, and the JAMA correction to Wang et al. (2023). Franklin et al. (2020), the first source of the agreement measures, is unread, so the report cites Wang et al. (2023) for the formula and 1.96. → item: 4-nsw-benchmark — 2026-12-07

- [x] **Step 4: Commit**

```bash
git add specs/nsw-refrences.md
git commit -m "docs(refs): add the sources of the second readings"
```

> Deviation: a review fix round added a second commit, c45c78c. It adds the read date, the sign of z_{α/2} (about −1.96) in the De Bartolomeis entry, and the JAMA correction to the Wang entry.

### Task 2: Reading rules (R5, R6, R7, R10, R11)

**Files:**
- Create: `src/nsw_causal/readings.py`
- Test: `tests/test_readings.py`

**Interfaces:**
- Consumes: `verdicts.bias_verdict`, `verdicts.AGREES`, `INCONSISTENT`, `INCONCLUSIVE`, `PASS`, `MATERIAL`, `DELTA_P`.
- Produces (all values in \$1,000s; intervals are `tuple[float, float]` checked as in `verdicts._check`):
  - `CORRESPONDENCE: dict[tuple[str, ...], str]`: `(AGREES,)` → `'equivalence'`, `(INCONSISTENT,)` → `'difference'`, `(INCONSISTENT, AGREES)` → `'trivial difference'`, `(INCONCLUSIVE,)` → `'indeterminacy'`.
  - `correspondence(verdict: tuple[str, ...]) -> str`: raises `KeyError` for any other tuple.
  - `DELTA_NET: float = 1.35`.
  - `Z_975: float = float(scipy.stats.norm.ppf(0.975))`.
  - `sign_preserving_delta(bench_point: float) -> float`: `abs(bench_point)`; raises `ValueError` if not finite.
  - `effect_in_ci(effect: float, bench_ci95: tuple[float, float]) -> bool`: inclusive at both ends.
  - `standardized_difference(b_point: float, b_draws: np.ndarray) -> tuple[float, int]`: `(b_point / sd, n_used)` with sd over the finite draws, ddof 1. Raises `ValueError` with fewer than 2 finite draws or sd = 0.
  - `std_diff_agrees(z: float) -> bool`: `abs(z) < Z_975`, strict.
  - `DIFFERENCE: str = 'detected difference'`.
  - `placebo_second_reading(ci90: tuple[float, float], delta_p: float = DELTA_P) -> str`: in this order, `PASS` if `-delta_p < lo and hi < delta_p`; `MATERIAL` if `hi < -delta_p or lo > delta_p`; `DIFFERENCE` if `lo > 0 or hi < 0`; else `INCONCLUSIVE`.
  - `brackets(bench: float, est_a: float, est_b: float) -> bool`: `min <= bench <= max`.
  - `NOT_SUPPORTED: str = 'not supported by the pre-trend'`, `SUPPORTED: str = 'pre-trend interval contains zero'`, `NO_PRETREND: str = 'no pre-trend contrast'`.
  - `pretrend_gate(pretrend_ci90: tuple[float, float] | None) -> str`: `NO_PRETREND` for None, `NOT_SUPPORTED` when the interval excludes zero, else `SUPPORTED`.

- [x] **Step 1: Write the failing tests.** Each rule gets the four hand-made cases of the Verification section: inside the margin, excludes zero, both, neither.

```python
def test_margin_readings_four_cases():
  # bias_verdict at DELTA_NET: inside only, excludes zero only, both, neither
  assert bias_verdict((-1.0, 1.0), (-0.9, 0.9), DELTA_NET) == (AGREES,)
  assert bias_verdict((1.5, 3.0), (1.6, 2.9), DELTA_NET) == (INCONSISTENT,)
  assert bias_verdict((0.1, 1.2), (0.2, 1.1), DELTA_NET) == (INCONSISTENT, AGREES)
  assert bias_verdict((-2.0, 1.0), (-1.9, 0.9), DELTA_NET) == (INCONCLUSIVE,)

def test_correspondence_maps_four_labels():
  assert correspondence((INCONSISTENT, AGREES)) == 'trivial difference'
  assert correspondence((INCONCLUSIVE,)) == 'indeterminacy'
  with pytest.raises(KeyError):
    correspondence((AGREES, INCONSISTENT))

def test_sign_preserving_margin():
  assert sign_preserving_delta(-0.128368) == pytest.approx(0.128368)

def test_effect_in_ci_inclusive():
  assert effect_in_ci(0.593491, (0.593491, 3.62354))
  assert not effect_in_ci(0.5934, (0.593491, 3.62354))

def test_standardized_difference_and_boundary():
  draws = np.array([-1.0, 0.0, 1.0])  # sd = 1
  assert standardized_difference(0.5, draws) == (0.5, 3)
  assert not std_diff_agrees(Z_975)
  assert std_diff_agrees(np.nextafter(Z_975, 0))

def test_standardized_difference_skips_nan():
  assert standardized_difference(1.0, np.array([-1.0, np.nan, 0.0, 1.0])) == (1.0, 3)
  with pytest.raises(ValueError):
    standardized_difference(1.0, np.array([np.nan, 2.0]))

def test_placebo_second_reading_four_cases_and_edges():
  assert placebo_second_reading((-0.5, 0.5)) == PASS            # inside only
  assert placebo_second_reading((-2.16622, -0.686959)) == DIFFERENCE  # excludes zero only
  assert placebo_second_reading((0.1, 0.9)) == PASS             # both
  assert placebo_second_reading((-1.5, 0.5)) == INCONCLUSIVE    # neither
  assert placebo_second_reading((-3.0, -1.5)) == MATERIAL
  assert placebo_second_reading((-1.0, -0.2)) == DIFFERENCE     # -delta_P < lo is strict
  assert placebo_second_reading((-2.0, -1.0)) == DIFFERENCE     # hi < -delta_P is strict

def test_brackets_inclusive():
  assert brackets(1.0, 1.0, 2.0) and brackets(1.0, 2.0, 0.5)
  assert not brackets(1.003610, -0.420914, 0.565647)

def test_pretrend_gate():
  assert pretrend_gate((-3.22795, -0.818625)) == NOT_SUPPORTED
  assert pretrend_gate((-1.07417, 0.159327)) == SUPPORTED
  assert pretrend_gate(None) == NO_PRETREND
```

- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_readings.py -v`. Expected: FAIL with `ModuleNotFoundError: nsw_causal.readings`.
- [x] **Step 3: Implement the interfaces above** in `src/nsw_causal/readings.py`. The module docstring states that every rule is a second reading beside a frozen label, and that the standardized difference is an adaptation (the bias and the benchmark share the treated men).
- [x] **Step 4: Run the tests to see them pass.** Run: `uv run pytest tests/test_readings.py -v && uv run ruff check src tests && uv run ruff format --check .`. Expected: all PASS, no ruff findings.
- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/readings.py tests/test_readings.py
git commit -m "feat(readings): add the second-reading rules"
```

### Task 3: Second readings on the stored replicates (R5–R7, R10, R11)

**Files:**
- Modify: `reports/nsw/DEVIATIONS.md` ("After G5" table, one row)
- Create: `scripts/nsw_second_readings.py`
- Create: `reports/nsw/results/second_readings.md` (written by the script)
- Test: `tests/test_second_readings.py` (loads the script by `importlib`, as `tests/test_sim_table.py` does)

**Interfaces:**
- Consumes: Task 2's rules, `verdicts.bias_verdict`, `realdata.summarize_boot`.
- Produces: `@dataclass(frozen=True) class Points` with `bench`, `att_a2`, `att_a6`, `b_a2`, `b_a6` (\$1,000s), and `POINTS: dict[str, Points]`, transcribed from the results files (dollars / 1000). Each value carries its source as a comment:

| region | bench | att_A2 | att_A6 | b_A2 | b_A6 | source |
|---|---|---|---|---|---|---|
| R | 2037.3 | 1925.43 | 2230.17 | -111.874 | 192.875 | `benchmark.md:27,48,51,124,127` |
| R_psid | 128.368 | -847.711 | 394.861 | -976.08 | 266.493 | `psid.md:186,197,200,210,213` |
| R_L | 1003.61 | -420.914 | 565.647 | -1424.52 | -437.961 | `lalonde.md:75-79` |
| R_N | 2073.17 | 1566.08 | 2857.74 | -507.088 | 784.572 | `dw_no74.md:69-73` |

- Produces: `BOOT_FILES: dict[str, str]` = R → `boot_r_cps_step6.parquet`, R_psid → `boot_r_psid.parquet`, R_L → `boot_r_lalonde.parquet`, R_N → `boot_r_dw_no74.parquet`; and `FROZEN: dict[tuple[str, str], str]`, the frozen verdict of each (region, arm) as the results files print it (`', '.join` of the verdict tuple, for example `'inconsistent, agrees within delta'`), from `benchmark.md:59-60`, `psid.md:221-222`, `lalonde.md:85-86` and `dw_no74.md:79-80`.
- Produces: `PRETREND: dict[str, tuple[tuple[float, float], int] | None]`, the 90% interval and its failed-replicate count: R (from R_P) → `((-1.07417, 0.159327), 0)` (`pretrend.md:20`), R_psid (from R_P,psid) → `((-3.22795, -0.818625), 44)` (`psid.md:176`), R_L → None (no 1974 earnings), R_N → None (no pre-trend run, plan 3 D2).
- Produces: `load_draws(region: str) -> pl.DataFrame` (reads `BOOT_FILES[region]`), `load_placebo_draws() -> pl.DataFrame` (reads `placebo_boot.parquet`) and `placebo_ci90(draws: pl.DataFrame) -> tuple[float, float]` (90% percentile interval of the non-NaN `delta_p`, \$1,000s).
- Produces: `region_readings(region: str, points: Points, draws: pl.DataFrame) -> pl.DataFrame`, with columns `arm`, `frozen`, `correspondence`, `verdict_net`, `delta_sign`, `verdict_sign`, `effect_in_ci`, `std_diff`, `n_used`, `std_diff_agrees`, `pretrend`. Verdict columns hold the joined string, never a tuple. One row per arm (A2, A6): the frozen verdict at δ, its correspondence label, the verdicts at `DELTA_NET` and at `sign_preserving_delta(bench)`, `effect_in_ci(att, bench 95% interval)`, the standardized difference with `n_used`, `std_diff_agrees`, and for A6 the `pretrend_gate` with `pretrend_failed` beside it. A count above 20 prints `44 of 2,000 failed; G10 limit 20` beside the gate. Intervals come from `summarize_boot` on the `b_<arm>` and `bench` columns.
- Produces: `bracketing_rows() -> pl.DataFrame` (one row per region: bench, att_A2, att_A6, `brackets`) and `placebo_rows(cps_draws: pl.DataFrame) -> pl.DataFrame` (columns `region`, `frozen`, `second`): R_P gets the frozen label `inconclusive` and `placebo_second_reading` of the 90% interval of `placebo_boot.parquet` column `delta_p`. R_P,psid gets `withheld (G10); second reading not applied`, with no rule called.

- [x] **Step 1: Write the failing tests.**

```python
def test_frozen_verdicts_reproduce():
  for (region, arm), frozen in script.FROZEN.items():
    rows = script.region_readings(region, script.POINTS[region], script.load_draws(region))
    assert rows.filter(pl.col('arm').eq(arm)).item(0, 'frozen') == frozen

def test_sign_preserving_margin_rl():
  rows = script.region_readings('R_L', script.POINTS['R_L'], script.load_draws('R_L'))
  assert rows.item(0, 'delta_sign') == pytest.approx(1.00361)
  assert rows.filter(pl.col('arm').eq('A2')).item(0, 'verdict_sign') == 'inconsistent'

def test_points_identity():
  for p in script.POINTS.values():
    assert p.att_a2 - p.bench == pytest.approx(p.b_a2, abs=1e-5)
    assert p.att_a6 - p.bench == pytest.approx(p.b_a6, abs=1e-5)

def test_psid_readings_finite():
  rows = script.region_readings('R_psid', script.POINTS['R_psid'], script.load_draws('R_psid'))
  assert rows.get_column('n_used').to_list() == [1997, 1997]
  assert rows.get_column('std_diff').is_finite().all()

def test_psid_placebo_not_read():
  rows = script.placebo_rows(script.load_placebo_draws())
  assert rows.filter(pl.col('region').eq('R_P,psid')).item(0, 'second') == (
    'withheld (G10); second reading not applied'
  )
  assert rows.filter(pl.col('region').eq('R_P')).item(0, 'second') == DIFFERENCE

def test_placebo_interval_matches_record():
  lo, hi = script.placebo_ci90(script.load_placebo_draws())
  assert (lo, hi) == pytest.approx((-2.16622, -0.686959), abs=5e-6)
```

- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_second_readings.py -v`. Expected: FAIL (the script does not exist).
- [x] **Step 3: Add the DEVIATIONS row and commit it before any reading runs.** Date 2026-12-07 (or the day of the run). Change: second readings R5–R7, R10 and R11 of the stored replicates for A2 and A6 on R, R_psid, R_L and R_N (D1), with the readings of `specs/nsw-benchmark.md` and no outcome load. The R7 reading is not applied to the withheld PSID-1 placebo (D4). Files: the script and `results/second_readings.md`. Timing: after G5, all outcomes open. Reason: requirements 5–7, 10 and 11. Label: *exploratory*. Commit: `docs(deviations): log the second readings before they run`.
- [x] **Step 4: Implement the interfaces above** in `scripts/nsw_second_readings.py`. `main()` writes `second_readings.md`: a header (command, git SHA, packages, the parquet SHA-256 digests, *exploratory*), then one table per reading: correspondence (R5); the three margins and the two RCT-DUPLICATE measures, beside the frozen verdict (R6); the placebo (R7); bracketing (R10); the pre-trend gate (R11). Dollars in the printed tables. The header says that the standardized difference is an adaptation, that \$1,350 is *confirm* (Task 1 outcome), and that the readings need no model fit. It cites only the works that Task 1 recorded as read.

> Deviation: the R10 caveat changed twice. Review fix rounds first split it by region (ledger ruling, Task 3). After the sign-off, Lowell's reword set "conditions not checked" on all four regions. Its DEVIATIONS row came first (37292d7), then the script and test (3b70445) and the regenerated file (5401094).
- [x] **Step 5: Run the tests and the script.** Run: `uv run pytest tests/test_second_readings.py -v && uv run python scripts/nsw_second_readings.py`. Expected: PASS. The file is written, and `git status` shows no other changed file under `reports/` or `data/`.
- [x] **Step 6: Check the expected readings by eye.** These are expectations, not asserts. R_L A2 at the sign-preserving margin: `inconsistent`. The R_P placebo: `detected difference`. R_psid A6: `not supported by the pre-trend`. Any other outcome is reported, not tuned.

> Deviation: none in the readings. All three matched: R_L A2 `inconsistent`, the R_P placebo `detected difference`, and R_psid A6 `not supported by the pre-trend` (44 of 2,000 failed, G10 limit 20).
- [x] **Step 7: Commit**

```bash
git add scripts/nsw_second_readings.py tests/test_second_readings.py reports/nsw/results/second_readings.md
git commit -m "feat(readings): write the second readings of the stored replicates"
```

### Task 4: The De Bartolomeis lower bound (R8, pure part)

**Files:**
- Create: `src/nsw_causal/lower_bound.py`
- Test: `tests/test_lower_bound.py`

**Interfaces:**
- Consumes: `sensitivity.MsmReplicates`, `sensitivity.msm_bounds`, `sensitivity._smallest_lambda` (read-only import of a private helper, so the bracketing rule of plan G7 stays one rule).
- Produces: `@dataclass(frozen=True) class BoundTest` with `lam`, `b_minus`, `b_plus`, `sd_minus`, `sd_plus`, `t_minus`, `t_plus` (floats) and `reject: bool`.
- Produces: `bound_test(odds: np.ndarray, y_c: np.ndarray, ybar_c: float, reps: MsmReplicates, ybar_c_reps: np.ndarray, lam: float, alpha: float = 0.05) -> BoundTest`.
- Produces: `lower_bound(odds, y_c, ybar_c, reps, ybar_c_reps, alpha: float = 0.05, tol: float = 1e-3, cap: float = 96.0) -> float | None`: `_smallest_lambda(lambda lam: not bound_test(...).reject, tol, cap)`.
- Produces: `kept_reps(reps: MsmReplicates) -> np.ndarray`: the rep indices of the kept replicates, in draw order (all of `range(reps.n_boot)` minus `reps.failed`).
- Produces: `support_inclusion(frame: pl.DataFrame) -> pl.DataFrame`: covariate-only overlap check on a retained frame (do comparison men cover the treated men's covariates). One row per binary pattern of (`black`, `hisp`, `married`, `nodegree`, `u74`, `u75`) among treated men, with the treated and comparison counts. Then one row per continuous covariate (`age`, `educ`, `re74`, `re75`), with the treated and comparison min and max and `inside: bool`. It raises `ValueError` if the frame has a `re78` column.

The test (D2). The bias is b = ATT − benchmark. The treated mean cancels, so the bias bounds at Λ are b⁻ = ȳ_c − ν⁺ and b⁺ = ȳ_c − ν⁻. Here ν± = `msm_bounds(odds, y_c, lam)` on the full groups, and ȳ_c is the retained control mean. In each kept replicate, b±_b = ȳ_c,b − ν∓_b, with ȳ_c,b from `ybar_c_reps`. sd± = the SD (ddof 1) of b±_b. T⁺ = b⁺ / sd⁺ and T⁻ = −b⁻ / sd⁻. Reject when min(T⁺, T⁻) < `norm.ppf(alpha / 2)` (Algorithm 1, step 5). The bound is the smallest Λ that is not rejected (equation 2). At Λ = 1, T⁺ = −T⁻ = b̂ / sd, so the bound is 1 exactly when |b̂| / sd ≤ 1.96: the R6 standardized-difference check.

- [x] **Step 1: Write the failing tests.** Fixture: `rng = np.random.default_rng(0)`; 200 comparison men with `odds = rng.uniform(0.5, 2.0, 200)` and `y_c = rng.normal(5.0, 1.0, 200)`; `reps` built by resampling those men 50 times (`MsmReplicates(odds=[...], y=[...], ybar_t=np.zeros(50))`); `ybar_c_reps = rng.normal(ybar_c, 0.3, 50)`. The "far" case sets `ybar_c` to the Λ = 1 control mean minus 1.5.

```python
def test_lambda_one_is_the_standardized_difference():
  t = bound_test(odds, y_c, ybar_c, reps, ybar_c_reps, 1.0)
  assert t.b_minus == pytest.approx(t.b_plus)
  assert t.t_plus == pytest.approx(-t.t_minus)
  assert t.reject == (abs(t.b_plus) / t.sd_plus > Z_975)

def test_far_benchmark_rejects_at_one_and_accepts_later(): # ybar_c far below the A2 control mean
  assert bound_test(..., 1.0).reject and not bound_test(..., 3.0).reject

def test_lower_bound_first_acceptance():
  lb = lower_bound(...)
  assert not bound_test(..., lb).reject and bound_test(..., lb - 2e-3).reject

def test_kept_reps():
  reps = MsmReplicates(odds=[o] * 3, y=[y] * 3, ybar_t=np.zeros(3), failed=(1, 3))
  assert kept_reps(reps).tolist() == [0, 2, 4]

def test_bound_test_rejects_misaligned_replicates():
  with pytest.raises(ValueError):
    bound_test(odds, y_c, ybar_c, reps, ybar_c_reps[:-1], 1.0)

def test_support_inclusion_flags_missing_pattern_and_refuses_outcome():
  out = support_inclusion(frame)  # one treated man is Hispanic and married; no comparison man is
  row = out.filter(pl.col('hisp').eq(1) & pl.col('married').eq(1))
  assert row.item(0, 'n_comparison') == 0
  assert out.filter(pl.col('covariate').eq('age')).item(0, 'inside')
  with pytest.raises(ValueError):
    support_inclusion(frame.with_columns(pl.lit(0.0).alias('re78')))
```

> Deviation: the far gap is 1.3, not 1.5. With 1.5, T⁺ = −2.115 at Λ = 3, so the plan's own assertion cannot hold (ledger ruling). Every assertion line is unchanged, and the gap 1.3 gives a bound of 2.4238. A review fix round moved the near case to `NEAR = -0.3`, so the Λ = 1 test sees the sign of T⁻.

- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_lower_bound.py -v`. Expected: FAIL with `ModuleNotFoundError`.
- [x] **Step 3: Implement the interfaces above.** The docstring names the adaptations: the ATT on the region, where the paper has an ATE over the trial population; parametric MSM bounds from A2 odds, where the paper uses B-Learner, DVDS or QB; and the joint-replicate SD, where the paper uses the independent-sample formula. `bound_test` raises `ValueError` when `len(ybar_c_reps) != len(reps.odds)` or an SD is 0.

> Deviation: more `ValueError` guards. `bound_test` also refuses fewer than `sensitivity.MIN_REPLICATES` kept replicates and a non-finite control mean, and `support_inclusion` refuses an empty treated or comparison group. The pattern rows of `support_inclusion` also carry `inside` (`n_comparison > 0`). A ruling left a test that is not monotone between grid points to the Task 5 grid assert. → item: 4-nsw-benchmark — 2026-12-07
- [x] **Step 4: Run the tests to see them pass.** Run: `uv run pytest tests/test_lower_bound.py -v && uv run ruff check src tests`. Expected: PASS.
- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/lower_bound.py tests/test_lower_bound.py
git commit -m "feat(lower_bound): add the joint-replicate confounding lower bound"
```

### Task 5: Run the lower bound on CPS-SSA-1 and PSID-1 (R8)

**Files:**
- Modify: `reports/nsw/DEVIATIONS.md` (one row)
- Create: `scripts/nsw_lower_bound.py`
- Create: `reports/nsw/results/lower_bound.md` (written by the script)

**Interfaces:**
- Consumes: Task 4; `nsw.load_covariates`, `nsw.load_outcomes`, `realdata.load_region`, `realdata.retained_frame`, `realdata.outcome_vector`, `realdata.outcomes_thousands`, `sensitivity.collect_replicates`, `sensitivity._a2_odds_on`, `sensitivity.GRID`, `readings.standardized_difference`.
- Produces: per sample, a table over `sensitivity.GRID` (Λ, b⁻, b⁺, sd⁻, sd⁺, T⁻, T⁺, reject), the bound, and the Assumption 2.3 check, beside Λ* and Λ_b from the record.

| sample | region file (SHA-256) | step file | point ȳ_c | point A2 control mean | Λ* / Λ_b on record |
|---|---|---|---|---|---|
| CPS-SSA-1 | `region_cps.parquet` (`ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8`) | `boot_r_cps_step6.parquet` | \$4,871.65 (`benchmark.md:26`) | \$4,983.53 (`sensitivity.md:90`) | 1.0752 / 1.0225 |
| PSID-1 | `region_psid.parquet` (`cfb70c1b6f93af014ce5698d50413c26ffc8c69beda360761eeef00f58f086be`) | `boot_r_psid.parquet` | \$5,866.21 (`psid.md:185`) | \$6,842.29 (`psid.md:306`) | 1.0000 / 1.1738 |

- [x] **Step 1: Add the DEVIATIONS row and commit it before the run.** Change: the De Bartolomeis lower bound (D2) on R and R_psid. Two outcome loads, `treated, cps` and `treated, psid`, which repeat the frozen A2 refit per replicate with seed 20261209 (D3). The control mean per replicate comes from the stored step files, so no control outcome is loaded. Files, timing (after G5), reason (requirement 8), label *exploratory*. Commit: `docs(deviations): log the R8 lower bound before its outcome loads`.
- [x] **Step 2: Implement `scripts/nsw_lower_bound.py`.** For each sample: check the raw-file digests against `SHA256SUMS`, load the region by its digest, record the `ACCESS_LOG.md` bytes, call `load_outcomes(('treated', sample), 'After G5 R8 lower bound <sample>')`, and run `collect_replicates(frame, y, 20261209, 2000)`. Before `load_outcomes`, it runs `support_inclusion(frame)` (covariates only) and keeps the result as a diagnostic (D6): the number of treated men in a pattern with no comparison man or outside a comparison range, with the failing patterns and ranges. It does not stop on a failure. A preview showed that both samples fail: treated `re74` above the comparison maximum on R; 2 empty treated patterns and a treated `age` of 17 against 18 on R_psid. After the refits it asserts, before anything is written:
  1. `kept_reps(reps)` equals the step file's reps with `fail_A2 == 0`.
  2. On those reps, `ybar_t` and the Λ = 1 control mean (`msm_bounds(o, y, 1)[0]`) equal the step file's `ybar_t` and `cm_A2` within 1e-10.
  3. The full-group A2 control mean and ȳ_c match the table above at printed precision. The point b at Λ = 1 matches `b_A2` (−\$111.874, −\$976.08).
  4. T⁺ at Λ = 1 equals `standardized_difference(b_A2 point, step b_A2 draws)` within 1e-9.
  5. `reject` along `GRID` never turns from False back to True (Review Focus 4). If it does, stop and report.
  6. The old access log is a byte prefix of the new one, with exactly one `granted` row added per load.
  7. Every `data/processed/nsw/*.parquet` has the same SHA-256 after the run as before.

> Deviation: the script runs sample by sample, so the R_psid overlap check ran after the `treated, cps` load and before the `treated, psid` load, not before any load (D6). The check reads covariates only. Both overlap tables were also computed before any load, in the preview and in the dry runs. The script has a `--dry-run` mode with made-up outcomes and no loader call.
- [x] **Step 3: Run it.** Run: `uv run python scripts/nsw_lower_bound.py`. Expected: all asserts pass, and `lower_bound.md` is written. The spec's motivation expects a bound of 1 on both samples: |b̂| / sd is about 0.19 on R and 0.77 on R_psid. If the bound is not 1, check the inputs before writing anything; do not tune.

> Deviation: none in the result. The bound is 1.0000 on R and on R_psid, all 7 asserts passed, and `reject` is False at every grid Λ. The two access-log rows carry the UTC date 2026-12-08, and the DEVIATIONS row carries the local date 2026-12-07. The Task 5 commits carry the trailer `Claude Opus 5.5`, not the briefed Sonnet line. They were not amended, because the access log and `lower_bound.md` cite 673481e, and a rewrite would orphan that SHA.
- [x] **Step 4: Write the paper check into `lower_bound.md`**, one line per condition of Propositions 3.1 and 3.2. Transportability (Assumption 2.1) and support inclusion (2.3): in this ATT adaptation the treated men belong to both the trial and the observational sample, so both may hold by construction. State the argument from the paper's definitions, or say why it fails; do not label them without checking. Internal validity (2.2): randomization within R, *closed form* (memo §6.3). The `support_inclusion` table is labeled as the overlap of the treated men by comparison men, which finite MSM bounds need, *estimate*. The ratio of trial men to comparison men in (i) (n_rct / n_os → 0): the observed ratio, with the note that it is finite here. The adaptations of Task 4 Step 3. When the bound is 1, the file says plainly that the trial cannot detect confounding at this sample size (R8).

> Deviation: the memo has no §6.3, so internal validity cites memo D2 and spec §6.3. b̂ uses the printed ȳ_c, so it differs from the recorded b_A2 in the last digit. A review fix added one sentence that explains this, by hand, to the script and to `lower_bound.md`, with no rerun (74fd670, ledger ruling).
- [x] **Step 5: Commit**

```bash
git add scripts/nsw_lower_bound.py reports/nsw/results/lower_bound.md reports/nsw/ACCESS_LOG.md
git commit -m "feat(lower_bound): run the R8 bound on CPS-SSA-1 and PSID-1"
```

### Task 6: Both scoring rules for the simulation predictions (R12)

**Files:**
- Create: `src/nsw_causal/scoring.py`
- Create: `scripts/nsw_prediction_rules.py`
- Create: `reports/nsw/results/prediction_rules.md` (written by the script)
- Test: `tests/test_scoring.py`

**Interfaces:**
- Produces: `Kind = Literal['unbiased', 'positive', 'negative', 'biased']`, `Rule = Literal['single_005', 'two_tier']`.
- Produces: `score(kind: Kind, b: float, s: float, t: float, rule: Rule) -> str` (`'hit'` or `'miss'`). Under `'single_005'`, B = max(3s, 0.05 T) for every claim (the first draft, commit `51f1539`). Under `'two_tier'`, B_U = max(3s, 0.10 T) and B_B = 3s. An unbiased claim hits when |b| ≤ B. A signed claim hits when |b| > B and b has that sign. An unsigned `'biased'` claim hits when |b| > B. This is memo "Prediction scoring", items 1–3.
- Produces: `CLAIMS: tuple[tuple[int, str, str, Kind | None], ...]`, the memo's 49 rows (row, scenario, arm, kind) from `DESIGN_MEMO.md`, "Prediction scoring", "Scores". The kind is None for the 5 A5 rows that did not run.
- Produces: `BUNDLES: tuple[tuple[str, tuple[int, ...]], ...]`, the memo's bundle table, scored by memo item 4 under each rule. Comparison claims C1–C4 do not depend on the bound, so they are reported once as recorded.
- The script reads every run parquet named in `scripts/nsw_sim_table.py` `RUNS` (committed in `reports/nsw/sim/`) through `simrun.summarize`, and uses the unrounded `bias`, `mc_se_bias` and `mean_truth_att` of each (scenario, arm). Arm `A5` is the Normal model; `A5B` is not claimed.

- [x] **Step 1: Write the failing tests.**

```python
def test_rules_on_hand_made_rows():
  assert score('unbiased', 0.15, 0.01, 2.0, 'two_tier') == 'hit'    # 0.15 <= 0.20
  assert score('unbiased', 0.15, 0.01, 2.0, 'single_005') == 'miss' # 0.15 > 0.10
  assert score('positive', 0.0386, 0.0105, 2.0, 'two_tier') == 'hit'
  assert score('biased', 0.0386, 0.0105, 2.0, 'single_005') == 'miss'
  assert score('negative', 0.2, 0.01, 2.0, 'two_tier') == 'miss'    # wrong sign

def test_two_tier_reproduces_memo():
  table = rules.score_table()  # reads reports/nsw/sim/*.parquet, no outcome
  counts = dict(table.group_by('two_tier').len().sort('two_tier').iter_rows())
  assert counts == {'hit': 40, 'miss': 4, 'not scored': 5}
  single = dict(table.group_by('single_005').len().sort('single_005').iter_rows())
  assert single == {'hit': 37, 'miss': 7, 'not scored': 5}
  assert table.filter(pl.col('two_tier').eq('miss')).get_column('row').to_list() == [24, 36, 37, 38]

def test_first_rule_flips_rows_20_25_26():
  table = rules.score_table()
  changed = table.filter(pl.col('two_tier').ne(pl.col('single_005')))
  assert changed.get_column('row').to_list() == [20, 25, 26]
```

- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_scoring.py -v`. Expected: FAIL.
- [x] **Step 3: Add the DEVIATIONS row and commit it before the script runs.** Change: the 49 simulation prediction rows scored under the first draft's single bound max(3s, 0.05 T) and under the two-tier rule, side by side. No outcome load. Files, timing (after G5), reason (requirement 12), label *exploratory*. Commit: `docs(deviations): log the R12 rescoring before it runs`.
- [x] **Step 4: Implement `scoring.py` and the script.** `score_table()` lives in the script, and the test loads it by `importlib`. `prediction_rules.md` holds the 49 rows side by side (bias, MC SE, T, bound and score under each rule), the totals (two-tier 40 / 4 / 5, *exploratory*; first rule 37 / 7 / 5) and the bundles under each rule. The header says that the memo and the predictions are unchanged, and that the two-tier rule was chosen after the results were seen (critique C35).
- [x] **Step 5: Run tests and the script.** Run: `uv run pytest tests/test_scoring.py -v && uv run python scripts/nsw_prediction_rules.py`. Expected: PASS. The file is written.
- [x] **Step 6: Commit**

```bash
git add src/nsw_causal/scoring.py scripts/nsw_prediction_rules.py tests/test_scoring.py reports/nsw/results/prediction_rules.md
git commit -m "feat(scoring): score the predictions under both rules"
```

### Task 7: Report text, deferred item and verification (R5–R12, R26)

**Files:**
- Modify: `reports/nsw/REPORT.md`
- Modify: `specs/deferred_items.md`

**Interfaces:**
- Consumes: `results/second_readings.md`, `results/lower_bound.md`, `results/prediction_rules.md`, and the Task 1 entries.

- [x] **Step 1: Add the reading blocks.** Each block is headed "Second reading (added after the sign-off, *exploratory*)", sits at the end of the section it qualifies, links its results file, and names the region of every number. Frozen text and labels stay unchanged.

| REPORT section | Readings |
|---|---|
| "The placebo" | R7 on R_P; the frozen label stays, with a note that points to the reading |
| "Sensitivity analysis" | R8 bound on R beside Λ* and Λ_b; R9 sentence |
| "The benchmark and the verdicts" | R5 mapping, citing Steiner and Wong; R6 on R |
| "A2 beside A6 (done-means 3a)" | R10 on R, citing Ding and Li, with the "suggestive" sentence of R10; R11 on R |
| "Simulation rows beside the predictions" | R12 pointer and both totals |
| "PSID-1" | R6, R8, R9, R10, R11 on R_psid; R7 not applied (D4) |
| "LaLonde's full male sample" | R6, R10 on R_L; R11: no pre-trend contrast |
| "The 2×2 sample decomposition" | R6, R10 on R_N (D1) |

> Deviation: three blocks were added beyond the table: page one (R9, with pointers to the R8 bound on R and the R7 reading), "Comparison with Imbens and Xu" (R9) and "Limitations" (R9 and R8). The PSID-1, LaLonde and 2×2 blocks also give the R5 label in one line. Review fix rounds added *confirm* after each \$1,350, the three Stage 2 rows in "Commands and runs", the access-log count of 17 and a paragraph in "Deviations" (9859c46, 4382b67).

- [x] **Step 2: Apply R9 at every reading of Λ*.** Run `grep -n 'Λ\*' reports/nsw/REPORT.md`. At each place where the report reads Λ* (not a table cell), add once per section that Λ also absorbs misspecification of the logistic odds model, so a Λ* near 1 means fragile to any departure, not to confounding alone.

> Deviation: the report escapes the star as `Λ\*`, so the plan's grep finds only a false hit (`CI_Λ`). The sites were found with `grep -n 'Λ\\\*'`.
- [x] **Step 3: Update the status paragraph** (`REPORT.md:5`): Stage 2's readings were added on the run date and await Lowell's review.
- [x] **Step 4: Add the R26 item** to `specs/deferred_items.md` under a new `## 4-nsw-benchmark — <run date>` section, following the schema in the writing-plans skill's `references/deferred-backlog.md`. Item: on any future run with unopened outcomes, the analyst states 50% and 90% intervals for the bias and the effect before unblinding, and they are scored with the interval score. Nothing of this kind is written for the present data (spec R26).

> Deviation: the section holds three more items: the works left *confirm* (Task 1), the wording of spec line 46, and spec Verification line 104. Lowell's reword ticked the spec line 46 item. → item: 4-nsw-benchmark — 2026-12-07
- [x] **Step 5: Run the verification.**

```bash
git diff nsw-design-freeze-v1 -- reports/nsw/DESIGN_FREEZE.md reports/nsw/DESIGN_MEMO.md
(cd data/raw/nsw && shasum -a 256 -c SHA256SUMS)
git diff main --stat -- data/ notebooks/ src/nsw_causal/verdicts.py src/nsw_causal/realdata.py src/nsw_causal/sensitivity.py src/nsw_causal/sampledef.py
uv run pytest
uv run ruff format --check .
uv run ruff check .
```

Expected: the first and third print nothing, the digests print OK, pytest passes, and ruff reports nothing. Check by `grep` that each number added to the report carries *exploratory* and a region name, and that each DEVIATIONS row date is not later than its ACCESS_LOG lines.
- [x] **Step 6: Commit**

```bash
git add reports/nsw/REPORT.md specs/deferred_items.md
git commit -m "docs(report): add the Stage 2 second readings beside the frozen verdicts"
```

- [x] **Step 7: Stop for Lowell's sign-off (R4).** Lowell reviews the new blocks and the three results files. The roadmap stage is not ticked before his sign-off.

> Deviation: Lowell signed off Stage 2 on 2026-12-07 and ruled that the Ding and Li caveat reads "conditions not checked" on all four regions. The reword changed spec line 46, the script, `second_readings.md` and the four R10 bullets of `REPORT.md` (37292d7, 3b70445, 5401094, 750e216). At the completion gate, his answer replaced the stale 2×2 clause in the `REPORT.md` status paragraph.

## Handoff to later stages

Every later stage: the results-file headers stamp branch SHAs (`second_readings.md` at 3b70445, `lower_bound.md` at 673481e, `prediction_rules.md` at 16da6ba), so a stage branch merges with a merge commit, never a rebase or a squash. Every value below is in \$1,000s unless it shows a dollar sign.

- **Stage 3 (new estimators on the existing regions)** consumes "Stage 2's readings". As built: the pure rules are in `src/nsw_causal/readings.py`: `correspondence`, `sign_preserving_delta`, `effect_in_ci`, `standardized_difference`, `std_diff_agrees`, `placebo_second_reading`, `brackets`, `pretrend_gate`, and the constants `CORRESPONDENCE`, `DELTA_NET`, `Z_975`, `DIFFERENCE`, `NOT_SUPPORTED`, `SUPPORTED` and `NO_PRETREND`. `DELTA_NET` = 1.35 is *confirm* (R6). The verdict at each margin is `verdicts.bias_verdict(ci95, ci90, margin)`. Trap: the per-region assembly is not in `src/`. `region_readings`, `Points`, `POINTS`, `FROZEN`, `BOOT_FILES` and `PRETREND` live in `scripts/nsw_second_readings.py`, and the tests load it by `importlib`. They cover arms A2 and A6 on R, R_psid, R_L and R_N only, with point values copied by hand from the results files. So each new estimate of R13 to R17 needs its own points and its own replicate columns (`b_<arm>`, `bench`). The R10 caveat follows spec line 46 as Lowell reworded it. R7 is not applied to the withheld R_P,psid placebo (D4, R4). Deferred into this stage: none.
- **Stage 4 (resampling and sensitivity)** consumes "Stage 2's R8 bound". As built: `src/nsw_causal/lower_bound.py` (`BoundTest`, `bound_test`, `lower_bound`, `kept_reps`, `support_inclusion`) and `scripts/nsw_lower_bound.py`, which wrote `reports/nsw/results/lower_bound.md`. The bound is 1.0000 on R and on R_psid (*exploratory*), beside Λ\* 1.0752 and Λ_b 1.0225 on R, and Λ\* 1.0000 and Λ_b 1.1738 on R_psid. The SD is the joint-replicate SD (D2). The control mean of each replicate comes from the stored step files `boot_r_cps_step6.parquet` and `boot_r_psid.parquet`. Traps: `bound_test` calls `sensitivity.msm_bounds` directly, so R19's bound under the sharp bounds needs a new variant, not a new argument. `lower_bound` imports the private `sensitivity._smallest_lambda`, which returns 1 at once when Λ = 1 is accepted, and otherwise assumes a monotone test. The overlap check fails on both samples (D6, *estimate*): 2 of 154 treated men on R (`re74` above the comparison maximum), and 3 of 64 on R_psid (2 binary patterns with no PSID man, and 1 man aged 17 against a minimum of 18). The run made two outcome loads (`treated, cps` and `treated, psid`), so `ACCESS_LOG.md` has 17 `granted` rows. A rerun under R18 loads outcomes again and needs its own DEVIATIONS row first (R1). Deferred into this stage: the check that `lower_bound` returns the first acceptance when its bound is above 1. → item: 4-nsw-benchmark — 2026-12-07
- **Stage 5 (second region)** consumes "Stage 2's readings". As built: the rules and the script named for Stage 3. Traps: `POINTS`, `FROZEN` and `PRETREND` are copied by hand for each region. `FROZEN` holds verdicts frozen before the outcomes were read, and the new region has none, so every verdict on it is *exploratory* (R1). `PRETREND` is None on R_L (no 1974 earnings) and on R_N (no pre-trend run, plan 3 D2). If the R8 bound runs on the new region and returns a value above 1, the item on the first acceptance applies. → item: 4-nsw-benchmark — 2026-12-07
- **Stage 6 (simulation of the whole pipeline)** consumes "Stage 2's R6 definitions". As built: `readings.DELTA_NET` (*confirm*), `readings.sign_preserving_delta` (the size of the benchmark point on the same region), `readings.effect_in_ci` (inclusive at both ends, against the benchmark's 95% interval), and `readings.standardized_difference` with `readings.std_diff_agrees` (strict |z| < `Z_975`). The standardized difference is an adaptation, because the bias and the benchmark share the treated men (R6). Traps: `sign_preserving_delta` raises `ValueError` for a benchmark that is not finite, and `standardized_difference` raises it with fewer than 2 finite draws or an SD of 0. So each replication must catch these cases or count them. `src/nsw_causal/scoring.py` holds only the memo's 49 claims, so R24's new scenario has no claim in `CLAIMS`. Deferred into this stage: none.
- **Stage 7 (wording corrections)** consumes "the report sections added by Stages 1–6". As built: 11 blocks in `reports/nsw/REPORT.md`, each headed "Second reading (added after the sign-off, *exploratory*)", and Stage 2 lines in the status paragraph, "Deviations", "Commands and runs" and the access-log paragraph. The R9 sentence stands once in each section that reads Λ\*. The report names Steiner and Wong (2018) and the \$1,350 margin only beside *confirm*, and it cites Wang et al. (2023) for the standardized difference and 1.96. Spec Verification line 104 fails until the works left *confirm* are read. Deferred into this stage, in `specs/deferred_items.md`, § 4-nsw-benchmark — 2026-12-07: the works left *confirm*, the Verification line 104 item, and the pointers in `BRIEF.md` and the README to the R7 and R9 readings. → item: 4-nsw-benchmark — 2026-12-07
