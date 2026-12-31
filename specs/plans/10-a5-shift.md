# A5 Shift on R Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task via executing-plans (recommended, the tasks are tightly coupled) or subagent-driven-development, as chosen at the handoff. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Find why arm A5's control mean on R rises from \$6,359.69 to \$7,837.81 when the log-scale variance may vary across men, and say whether the comparison men's own earnings support the rise.

**Architecture:** One new module holds pure functions: an exact split of the rise into the model's three parts, and a comparison of each model's predictions with the comparison men's earnings under the A2 odds weights. One new script refits the two models with their recorded seeds, checks that they reproduce the record, and writes one results file. The report then replaces the caveat that says the cause was not examined.

**Tech Stack:** Python 3.13, uv, NumPy, SciPy, Polars 2.x, NumPyro, pytest, ruff.

**Spec:** none. The requirement is the item of `specs/deferred_items.md`, § 5-nsw-benchmark, that starts "The cause of the rise in the control mean under the unequal-variance two-part model on R".

## Outline

1. The cause of the rise is measured, by two readings whose rules are fixed before the run  (Tasks 1-3)
   Check: a results file states how many dollars of the rise come from each of three parts (who works, typical earnings, spread of earnings), and the three add to the total. It also states, for each model, how far its predicted mean earnings lie from what similar CPS men earned.
   Needs you: have the code reviewed before the outcome load (D11)
2. The report gives the cause in place of "the cause was not examined"  (Task 4)
   Check: the A5 section states the finding, labeled *exploratory*, and the table of verdicts on page one is unchanged.
   Needs you: read the new A5 text and sign it off.

**Scope:** in: region R, the two two-part models already fitted, one logged load of the CPS men's 1978 earnings · out: R_psid, the Normal baseline, any new prior or third model, any verdict, any change to a frozen value or an earlier results file

## Open for plan review

None. Lowell took the default on every item on 2026-12-31 (D1 to D8).

## Global Constraints

- A row in `reports/nsw/DEVIATIONS.md` ("After G5") is committed before the outcome load. The load appends one line to `reports/nsw/ACCESS_LOG.md`.
- Every new number carries *exploratory*, one of *estimate*, *closed form*, *assumption*, and the region name R. A5 gets no verdict (`specs/nsw-benchmark-spec.md` §8.2).
- Do not edit `DESIGN_FREEZE.md`, `DESIGN_MEMO.md`, `BLINDED_STATEMENT.md`, any region file, any existing results file, any notebook, any existing script, or any existing module in `src/nsw_causal/`.
- Send repository content to no outside service except the Codex session that executes this plan (D9). Leave the deferred items on Codex reviews unticked.
- The script runs once. No review finding and no failed check is a reason to rerun it. Stop and ask Lowell.
- No individual's earnings are printed or stored. Outputs are averages, shares and totals. No parquet is written.
- `jax_enable_x64` stays off. Estimators work in \$1,000s. The results file prints dollars.
- The results file stamps the branch SHA, so the branch merges with a merge commit, never a squash or a rebase.
- Style: ruff, two-space indent, single quotes, line length 100, Polars method-style expressions.
- Tests load no outcome. They use synthetic arrays and committed results files. Test code below shows assertions, and `ruff format` sets its indentation.
- Prose for people follows plain technical English (short sentences, active voice, no semicolons).

## Review Focus

1. The mixed models break the link between parts of one posterior draw, so the endpoints drift from the real fits. Expected: the all-frozen and all-unequal cells equal each fit's own per-man means to 1e-10. Pinned in Task 1 (`test_endpoint_cells_equal_each_fit`, and `test_endpoint_cells_equal_real_fits` on real fit objects, before any load).
2. The three parts do not add to the rise. Expected: they add for each man, not only in total. Pinned in Task 1 (`test_split_adds_up_for_each_man`).
3. The rise is negative or near zero in a synthetic or changed run, so "share of the rise" misleads. Expected: a zero rise names no cause and divides by nothing. Pinned in Task 1 (`test_reading_names_a_cause_only_above_half`).
4. Zero earners enter a log. Expected: the log rows use workers only, with finite output and no warning. Pinned in Task 1 (`test_calibration_handles_zero_earners`).
5. The refit does not reproduce the record on this machine. Expected: the run stops, writes no results file and names each differing number. Pinned in Task 2 (`test_main_writes_nothing_when_the_record_differs`).

## Decisions

- **D1** (owner, plan review, 2026-12-31): the rise is split by the average over every order of swapping the three parts (Shapley). Applied in: Task 1.
- **D2** (owner, plan review, 2026-12-31): a part is named the cause only when it carries more than half of the rise. Applied in: Task 1.
- **D3** (owner, plan review, 2026-12-31): predictions are compared with the retained CPS men under the A2 odds weights, and the file states how much of the rise they cannot check. Applied in: Tasks 1 and 2.
- **D4** (owner, plan review, 2026-12-31): the predicted and observed shares at or above the earnings ceiling are compared. This checks a possible reason and is not a finding. Applied in: Task 1.
- **D5** (owner, plan review, 2026-12-31): both fits use the recorded seeds, with no new seed, and the run stops unless both control means reproduce at six digits. Applied in: Task 2.
- **D6** (owner, plan review, 2026-12-31): one logged outcome load, the CPS men only. Applied in: Task 2.
- **D7** (owner, plan review, 2026-12-31): the work stops for Lowell when the participation part exceeds \$50 in size. Applied in: Task 3.
- **D8** (owner, plan review, 2026-12-31): the copy patch for `CLAUDE.md` is approved. Applied in: Task 4.
- **D9** (owner, handoff, 2026-12-31): a fresh Codex Astra session executes this plan. Repository content may go to OpenAI for this plan only. The deferred Codex reviews of earlier work stay on hold. Applied in: Global Constraints.
- **D10** (owner, handoff, 2026-12-31): the credit names Codex. The one-page brief and the report keep their credit line and add after it: "The A5 shift analysis (plan 10) was implemented with OpenAI Codex." The deviation row and the report's status paragraph say so too. The README gets no credit text: Lowell removed that line on 2026-12-13 (`79843fa`). Applied in: Tasks 2 and 4.
- **D11** (owner, handoff, 2026-12-31): Lowell's Claude session reviews Tasks 1 and 2 before the outcome load. Applied in: Task 2.

---

### Task 1: The split and the calibration

**Files:**
- Create: `src/nsw_causal/a5_shift.py`
- Test: `tests/test_a5_shift.py`

**Interfaces:**
- Consumes: `a5.A5Fit`, `a5_het.het_mean(logit_coef, amount_coef, log_sigma_coef, phi_t) -> (draws, n_t)`.
- Produces:
  - `PARTS = ('participation', 'amount', 'variance')`
  - `CEILING = 25.564` (\$1,000s: just under the maximum \$25,564.7 of `re78_audit.md:30`, so men at the maximum count)
  - `@dataclass(frozen=True) class PartDraws: logit: np.ndarray; amount: np.ndarray; log_sigma: np.ndarray` — each (draws, p), raw basis, intercept first
  - `part_draws(fit: A5Fit) -> PartDraws`
  - `swap_cells(frozen: PartDraws, het: PartDraws, phi_t: np.ndarray) -> dict[tuple[bool, bool, bool], np.ndarray]` — key in `PARTS` order, True = taken from `het`; value (draws, n_t)
  - `split(cells) -> dict[str, np.ndarray]` — per part, (draws, n_t) Shapley contributions
  - `largest_men_share(per_man: np.ndarray, k: int) -> float`
  - `cause_reading(parts: Mapping[str, float]) -> str | None`
  - `@dataclass(frozen=True) class CalibrationRow: name: str; observed: float; predicted: float; lo90: float; hi90: float`
  - `calibration(draws: PartDraws, phi_c: np.ndarray, y_c: np.ndarray, w: np.ndarray, ceiling: float = CEILING) -> list[CalibrationRow]`

- [ ] **Step 1: Write the failing tests**

Fixture `_draws(seed)`: a `PartDraws` of 40 draws and p = 4, `phi_t` 25 x 4 with an intercept column, as `_retransformation_inputs` in `tests/test_a5_het.py`. `log_sigma` has zero slopes for the frozen side and nonzero slopes for the other side.

```python
def test_part_draws_of_the_frozen_fit_have_zero_variance_slopes():
    # A5Fit(model='two_part', sigma_draws=s, ...) built by hand
    parts = part_draws(fit)
    np.testing.assert_allclose(parts.log_sigma[:, 0], np.log(s), rtol=1e-12)
    assert np.all(parts.log_sigma[:, 1:] == 0.0)

def test_part_draws_refuses_the_normal_model():
    with pytest.raises(ValueError, match='two-part'):
        part_draws(linear_fit)

def test_endpoint_cells_equal_each_fit():
    cells = swap_cells(frozen, het, phi_t)
    assert len(cells) == 8
    np.testing.assert_allclose(cells[(False,) * 3], het_mean(*astuple(frozen), phi_t), rtol=1e-10)
    np.testing.assert_allclose(cells[(True,) * 3], het_mean(*astuple(het), phi_t), rtol=1e-10)

def test_endpoint_cells_equal_real_fits():
    # synthetic y_c from `_het_data(300, 40)` of tests/test_a5_het.py, copied here;
    # fit_a5(model='two_part') and fit_a5_het, 150 warmup, 100 samples, 2 chains, seed 11
    cells = swap_cells(part_draws(frozen_fit), part_draws(het_fit), phi_t)
    np.testing.assert_allclose(cells[(False,) * 3], frozen_fit.mu_t_draws, rtol=1e-10)
    np.testing.assert_allclose(cells[(True,) * 3], het_fit.mu_t_draws, rtol=1e-10)

def test_split_adds_up_for_each_man():
    parts = split(cells)
    total = cells[(True,) * 3] - cells[(False,) * 3]
    np.testing.assert_allclose(sum(parts.values()), total, atol=1e-10)

@pytest.mark.parametrize('changed', PARTS)
def test_split_gives_everything_to_the_only_changed_part(changed):
    # het equals frozen except in `changed`
    parts = split(swap_cells(frozen, one_changed, phi_t))
    for name in PARTS:
        if name != changed:
            np.testing.assert_allclose(parts[name], 0.0, atol=1e-10)
    assert np.abs(parts[changed]).max() > 0.01

def test_split_matches_a_hand_computed_product():
    # one draw, one man, intercept-only basis: participation 0.5 -> 0.5,
    # exp(amount) 10 -> 12, exp(sigma^2 / 2) 1.1 -> 1.3
    # amount: 0.5 * (12 - 10) * (1.1 + 1.3) / 2 = 1.2
    # variance: 0.5 * (1.3 - 1.1) * (10 + 12) / 2 = 1.1
    assert float(parts['participation'][0, 0]) == pytest.approx(0.0, abs=1e-12)
    assert float(parts['amount'][0, 0]) == pytest.approx(1.2)
    assert float(parts['variance'][0, 0]) == pytest.approx(1.1)

def test_reading_names_a_cause_only_above_half():
    assert cause_reading({'participation': 0.0, 'amount': 0.4, 'variance': 0.6}) == 'variance'
    assert cause_reading({'participation': 0.0, 'amount': 0.5, 'variance': 0.5}) is None
    assert cause_reading({'participation': 0.0, 'amount': 0.0, 'variance': 0.0}) is None
    assert cause_reading({'participation': 0.0, 'amount': -0.2, 'variance': 1.2}) == 'variance'

def test_largest_men_share():
    assert largest_men_share(np.array([4.0, 3.0, 2.0, 1.0]), 1) == pytest.approx(0.4)

def test_calibration_matches_the_truth_it_was_drawn_from():
    # 200,000 men, uniform weights, y drawn from one parameter draw repeated 5 times,
    # logit 0.3 + 0.5x, amount 1.5 + 0.4x, log sigma -0.5 + 0.2x, x ~ N(0, 1), seed 20261231
    rows = {r.name: r for r in calibration(draws, phi_c, y_c, w)}
    assert list(rows) == [
        'share with earnings', 'mean log earnings, workers', 'variance of log earnings, workers',
        'mean earnings, workers', 'share at or above the ceiling, workers', 'mean earnings, all',
    ]
    for r in rows.values():
        assert r.predicted == pytest.approx(r.observed, rel=0.03, abs=0.005)

def test_calibration_handles_zero_earners():
    # 40% of y_c are exact zeros, weights unequal and summing to 1
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        rows = calibration(draws, phi_c, y_c, w)
    assert all(np.isfinite([r.observed, r.predicted, r.lo90, r.hi90]).all() for r in rows)
    assert rows[-1].observed == pytest.approx(w @ y_c)
```

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_a5_shift.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'nsw_causal.a5_shift'`

- [ ] **Step 3: Implement `src/nsw_causal/a5_shift.py`**

- `part_draws`: for `model == 'two_part'`, log_sigma is (log `sigma_draws`, 0, …, 0). For `'two_part_het'`, it is `log_sigma_coef` of `fit.idata['posterior']`, flattened chain first (as `_flat` in `tests/test_a5_het.py`), float64. Any other model raises `ValueError`.
- `swap_cells`: draw d of one fit pairs with draw d of the other. The mean is `expit(eta) * exp(mu) * exp(sigma^2 / 2)`, so compute the three factors once per fit and multiply. The two sides must have the same number of draws, else `ValueError`.
- `split`: for each part, the average over the 3! orders of the change when that part switches. The weights on the four pairs of cells are 1/3, 1/6, 1/6, 1/3.
- `largest_men_share`: sum of the k largest values of `per_man` over the sum of all.
- `cause_reading`: the part whose value over the total exceeds 0.5. `None` when no part does, or when the total is 0.
- `calibration`, one row in this order, each `predicted` the mean over draws and `lo90`/`hi90` its 5% and 95% quantiles. `w` sums to 1. "Workers" rows use w over the men with y > 0, rescaled to sum to 1.

| row | observed | predicted, per draw |
|---|---|---|
| share with earnings | w · (y > 0) | w · expit(eta) |
| mean log earnings, workers | w₊ · log y | w₊ · mu |
| variance of log earnings, workers | w₊ · (log y − mu)², averaged over draws, with this model's mu | w₊ · sigma² |
| mean earnings, workers | w₊ · y | w₊ · exp(mu + sigma²/2) |
| share at or above the ceiling, workers | w₊ · (y ≥ ceiling) | w₊ · Φ((mu − log ceiling) / sigma) |
| mean earnings, all | w · y | w · expit(eta) exp(mu + sigma²/2) |

Work through the draws in blocks of 200, so that 4,000 draws by 3,979 men stay out of memory at once.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_a5_shift.py -q && uv run ruff check . && uv run ruff format --check .`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/nsw_causal/a5_shift.py tests/test_a5_shift.py
git commit -m "feat(a5): split the control-mean shift into its three parts, and calibrate"
```

### Task 2: The run script and the deviation row

**Files:**
- Create: `scripts/nsw_a5_shift.py`
- Modify: `reports/nsw/DEVIATIONS.md` (append one row to the "After G5" table)
- Test: `tests/test_a5_shift.py`

**Interfaces:**
- Consumes: Task 1. From `scripts/nsw_a5_both.py`, by `import nsw_a5_both as both` (the script folder is on `sys.path` when a script runs, and the tests add it with `monkeypatch.syspath_prepend`): `region_data`, `Settings`, `_fit`, `SEEDS`, `summarize`, `six`, `money`, `check_access_log`, `parquet_digests`, `changed_digests`, `_raw_digests`, `_table`, `_git`. Also `a5.a5_control_mean`, `arms.a2_odds`.
- Produces: `results/a5_shift.md`, through `main(settings=both.Settings())`. Constants `PURPOSE = 'post-G5 exploratory A5 shift on R'`, `LOADS = (('cps',),)`, `RECORD = {'two_part': '6359.69', 'two_part_het': '7837.81'}`, `A2_MEAN_RECORD = '4983.53'`, `TOP_MEN = 15`.

- [ ] **Step 1: Write the failing tests**

```python
def test_records_are_the_printed_values(script):
    text = (RESULTS / 'a5_both.md').read_text()
    assert '| control mean | two-part model | 6359.69 |' in text
    assert '| control mean | two-part model, unequal log-scale variance | 7837.81 |' in text
    assert '4,983.53' in (RESULTS / 'sharp_bounds.md').read_text()
    assert script.PURPOSE == 'post-G5 exploratory A5 shift on R'
    assert script.LOADS == (('cps',),)

def test_comparison_outcomes_need_only_the_cps_men(script):
    # frame of 2 treated, 1 control, 3 comparison men, outcomes for the comparison men only
    assert script.comparison_outcomes(data, outcomes).shape == (3,)
    # a treated or a control outcome present, a missing or a negative comparison outcome: each stops
    for bad in (with_treated, with_control, missing_one, negative_one):
        with pytest.raises(AssertionError):
            script.comparison_outcomes(data, bad)

def test_main_writes_after_every_check(script, main_setup):
    # fits, region, load, log and digests replaced by synthetic ones that match the record
    script.main()
    text = script.OUTPUT.read_text()
    for heading in ('## The split of the rise on R', '## Each model beside the CPS men\'s earnings',
                    '## Reading', '## Checks before the file was written'):
        assert heading in text
    assert '*exploratory*' in text and '**no verdict**' in text

def test_main_writes_nothing_when_the_record_differs(script, main_setup_with_wrong_mean):
    with pytest.raises(AssertionError, match='6359.69'):
        script.main()
    assert not script.OUTPUT.exists()

def test_reading_text(script):
    # the variance part 900 of 1,478 dollars; the gap grows by 600, so 878 is not checked
    text = script.reading({'participation': 1.0, 'amount': 577.0, 'variance': 900.0},
                          frozen_gap=1400.0, het_gap=2000.0)
    assert 'the spread of earnings' in text and '61%' in text
    assert 'further from' in text
    assert '\\$600' in text and '\\$878' in text
    text = script.reading({'participation': 0.0, 'amount': 739.0, 'variance': 739.0},
                          frozen_gap=-1400.0, het_gap=100.0)
    assert 'No single part' in text and 'closer to' in text
```

Fixtures follow `_main_setup` in `tests/test_a5_het.py`. As there, `nsw.load_outcomes` and `nsw.log_access` raise in every test.

- [ ] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_a5_shift.py -q`
Expected: the new tests FAIL, because `scripts/nsw_a5_shift.py` does not exist. Task 1's tests pass.

- [ ] **Step 3: Implement the script**

Order in `main`: x64 is off, raw digests, region R, log bytes and parquet digests, the one load, `check_access_log(before, after, LOADS, PURPOSE)`, the two fits by `both._fit` with `both.SEEDS`, the checks, render, write.

Checks before the write, each an `AssertionError` that names the numbers:
1. The mean of `a5_control_mean(fit, 154, seed)` equals `RECORD` at six digits, for both fits.
2. The A2 weighted mean of the CPS men's earnings equals `A2_MEAN_RECORD` to the cent. The weights are `arms.a2_odds(phi_t, phi_c, y_c).weights`.
3. The endpoint cells equal each fit's `mu_t_draws` within 1e-10 (relative).
4. The three parts add to the total, and the two bracketed terms add to each row's total, within \$0.01.
5. The access log gained exactly one row, and no processed parquet changed.

The results file has a header in the form of `a5_both.md` (command, HEAD, packages, load row, raw and region digests, seeds, labels, "**no verdict**"), then:
- **The split of the rise on R.** One row for each part and one for the total: dollars, share of the total, and the lowest and highest value over the four chains (draws 1–1,000, 1,001–2,000, …), as a gauge of Monte Carlo error. Treated men get equal weights, so the total can differ from \$1,478.12 by a few dollars. State both, and say why.
- One row with the share of the rise from the `TOP_MEN` = 15 men with the largest rise (about 10% of 154), and the split for two groups of treated men: no earnings in 1974 and 1975, and some. Print each group's size.
- The averages over the 154 treated men of P(works), mu and sigma² under each model.
- **Each model beside the CPS men's earnings.** The six calibration rows for both models: observed, predicted, 90% interval. Dollars for earnings rows, three decimals for the others.
- Below the calibration, for each model, in dollars: control mean − observed CPS mean = [average prediction over the treated men − weighted prediction over the CPS men] + [weighted prediction over the CPS men − observed CPS mean]. Add a third row, the unequal-variance row minus the frozen row, whose total is the rise. Print the bootstrap SD on record of the observed mean (\$466.369, `estimates.md:49`), so that no gap reads as exact.
- **Reading**, from `reading(parts, frozen_gap, het_gap) -> str`, where a gap is predicted minus observed "mean earnings, all" in dollars. It names the part by `cause_reading`, in words: "who works", "typical earnings" or "the spread of earnings". It then says whether the unequal-variance prediction is closer to or further from the observed mean than the frozen one, by absolute gap. Last, it states how much of the rise the CPS men's earnings can check: `het_gap - frozen_gap` is the rise seen on the weighted CPS men, and the total of `parts` minus that is the remainder, which comes from the treated men's covariates and which no CPS earnings check.
- What the file does not show, in these points: the split describes the two fitted models and is not a causal effect of anything. The participation part should be near zero, because the two models share the same participation likelihood and prior (*closed form*). Its size gauges Monte Carlo error. The calibration tests the outcome model on CPS men. It says nothing about unmeasured confounding. A gap at the ceiling row shows a misfit there, and does not prove that the ceiling caused the rise.
- **Checks before the file was written**, one row for each check.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/test_a5_shift.py tests/test_a5_het.py -n 4 -q && uv run ruff check . && uv run ruff format --check .`
Expected: all pass.

- [ ] **Step 5: Append the deviation row**

Columns as in the table. It states: the date of the run; the question; the two models with their recorded seeds (20261213, 20261214 and 20261215, 20261216) and no new seed; the split and the rule "more than half"; the calibration with A2 weights and its six rows; the ceiling \$25,564; one load `cps` with the purpose above; the timing "After G5, all outcomes open, before the load, after the \$1,478 shift was seen"; the reason (deferred item, § 5-nsw-benchmark, asked by Lowell on 2026-12-31); that Codex implemented it (D10); the label *exploratory*.

- [ ] **Step 6: Commit**

```bash
git add scripts/nsw_a5_shift.py tests/test_a5_shift.py reports/nsw/DEVIATIONS.md
git commit -m "feat(a5): script for the A5 shift on R, logged before its outcome load"
```

- [ ] **Step 7: Stop for the review before the load (D11)**

Tell Lowell that Tasks 1 and 2 are ready, with the commit range. Lowell has it reviewed in a Claude session. Do not start Task 3 until Lowell says to go on. Fix what the review finds, test first, and commit.

### Task 3: The run

**Files:**
- Create: `reports/nsw/results/a5_shift.md` (by the script)
- Modify: `reports/nsw/ACCESS_LOG.md` (by the loader)

**Interfaces:**
- Consumes: Task 2's script, committed, on a clean tree.
- Produces: the numbers that Task 4 cites.

- [ ] **Step 1: Confirm the order**

Run: `git status --short && git log -1 --format=%h -- reports/nsw/DEVIATIONS.md`
Expected: no changed file, and the commit of Task 2.

- [ ] **Step 2: Run the script once**

Run: `uv run python scripts/nsw_a5_shift.py`
Expected: every check passes and the file is written. The two fits took 36 s and 51 s in plan 5. If a check fails, stop and report. Do not change a seed, a rule or a tolerance after the load.

- [ ] **Step 3: Check the output**

Run: `git status --short`
Expected: only `reports/nsw/ACCESS_LOG.md` and `reports/nsw/results/a5_shift.md`.
Read the file. The parts add to the total. The participation part is under \$50 in size (D7). If it is not, stop and report it to Lowell before Task 4.

- [ ] **Step 4: Commit**

```bash
git add reports/nsw/ACCESS_LOG.md reports/nsw/results/a5_shift.md
git commit -m "results(a5): the cause of the control-mean shift on R (exploratory)"
```

### Task 4: The report, the README and the project instructions

**Files:**
- Modify: `reports/nsw/REPORT.md` (lines 3, 5, 301, 1414, 1520 and 1554 at the time of planning)
- Modify: `README.md` (the "New estimates" bullet only)
- Modify: `reports/nsw/BRIEF.md` (the credit line only)
- Modify: `CLAUDE.md` (by `specs/plans/10-copy.patch` only)
- Test: `tests/test_a5_shift.py`

**Interfaces:**
- Consumes: `results/a5_shift.md`.

- [ ] **Step 1: Write the failing test**

```python
def test_report_cites_the_split():
    report = (ROOT / 'reports/nsw/REPORT.md').read_text()
    assert 'the cause was not examined' not in report
    assert '[`a5_shift.md`](results/a5_shift.md)' in report
    for name in ('reports/nsw/BRIEF.md', 'reports/nsw/REPORT.md'):
        text = (ROOT / name).read_text()
        assert 'implemented with Claude Code' in text
        assert 'The A5 shift analysis (plan 10) was implemented with OpenAI Codex.' in text
    log = (ROOT / 'reports/nsw/ACCESS_LOG.md').read_text()
    assert '| cps | post-G5 exploratory A5 shift on R | granted |' in log
```

Run: `uv run pytest tests/test_a5_shift.py -q -k report`
Expected: FAIL on the first assert.

- [ ] **Step 2: Edit `REPORT.md`**

- In "Three caveats on the check", replace the caveat "The control mean rose, and the cause was not examined." with one named "Where the rise comes from." It gives the dollars of each part, the named part or "no single part", the two gaps from the observed CPS mean, the dollars of the rise that CPS earnings cannot check, and the ceiling row, each cited to a line of `a5_shift.md`, labeled *estimate* and *exploratory*, on R.
- Keep the sentence at the "Reading of the check" that the constant-variance retransformation accounts for none of the −\$1,488. If the new numbers contradict it, stop and ask Lowell.
- "Status" (line 5): one sentence with the date and the file, that Codex implemented the analysis, and "It changes no frozen value, verdict or label." Do not write that Lowell signed it off.
- "Deviations": one sentence for the new row, at the end of the section, where the text counts the rows of "After G5" (nineteen at planning). Give the new count, taken from the table.
- "Commands and runs": one row with the command, the run's SHA and the file.
- "Access log": one paragraph for the added `cps` row, ending with the count of `granted` rows, taken from the log itself (29 at planning, so 30 expected).

- [ ] **Step 3: Edit the credit and `README.md`**

In `reports/nsw/BRIEF.md` and `REPORT.md`, keep the credit line and add after it, word for word: "The A5 shift analysis (plan 10) was implemented with OpenAI Codex."

Add to the "New estimates" bullet that the report also gives the cause of the A5 shift. The README already sends readers to the report for script commands, so it needs no command line.

- [ ] **Step 4: Apply the copy patch**

Run: `git apply --check specs/plans/10-copy.patch && git apply specs/plans/10-copy.patch`
Expected: no output. If the check fails, stop, re-cut the patch and ask Lowell.

- [ ] **Step 5: Run every check**

Run: `uv run pytest -n 8 -q && uv run ruff check . && uv run ruff format --check .`
Expected: all pass (1,609 tests before this plan, plus the new ones).
Run: `git diff --stat nsw-design-freeze-v1 -- reports/nsw/DESIGN_FREEZE.md reports/nsw/DESIGN_MEMO.md data/processed/nsw/region_cps.parquet`
Expected: no output.

- [ ] **Step 6: Commit. After the final review and its fixes, ask Lowell to sign off the new text**

```bash
git add reports/nsw/REPORT.md reports/nsw/BRIEF.md README.md CLAUDE.md tests/test_a5_shift.py
git commit -m "docs(report): the cause of the A5 shift on R (exploratory)"
```
