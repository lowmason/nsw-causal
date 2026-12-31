# A5 Shift on R Implementation Plan

**Status: COMPLETE (2026-12-31)** — executed via executing-plans; nothing deferred

Lowell signed off on the new A5 text in `reports/nsw/REPORT.md` at `d3dbba2` on 2026-12-31. The [approved copy patch](10-copy.patch) is archived alongside this plan.

The single authorized CPS load ran at `44cdbed`. D7 passed. Commit `4fc0331` records the results and access log. Do not rerun the script.

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task via executing-plans (recommended, the tasks are tightly coupled) or subagent-driven-development, as chosen at the handoff. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Explain the rise in the retained-draw averages of predicted control earnings on R. Compare each model with the weighted CPS earnings and measure the change in predictions on those same CPS men.

One module splits the change into three model components and compares the fitted predictions with weighted CPS earnings. One script refits the two models with their recorded seeds, checks that they reproduce the record and writes one results file. The report will explain what those comparisons establish.

**Tech Stack:** Python 3.13, uv, NumPy, SciPy, Polars 2.x, NumPyro, pytest, ruff.

**Spec:** none. The requirement is the item of `specs/deferred_items.md`, § 5-nsw-benchmark, that starts "The cause of the rise in the control mean under the unequal-variance two-part model on R".

## Outline

1. Measure the change in the two fitted models using the retained draws and describe their calibration (Tasks 1–3, D12–D18).
   Check: a results file states how many dollars of the rise come from each of three parts (who works, typical earnings, spread of earnings), and the three add to the total. It also states, for each model, how far its predicted mean earnings lie from what similar CPS men earned.
   Needs you: have the code reviewed before the outcome load (D11)
2. The report explains the finite-draw comparison and its limits (Task 4).
   Check: the A5 section states the finding, labeled *exploratory*, and the table of verdicts on page one is unchanged.
   Needs you: read the new A5 text and sign it off.

**Scope:** in: region R, the two two-part models already fitted, one logged load of the CPS men's 1978 earnings · out: R_psid, the Normal baseline, any new prior or third model, any verdict, any change to a frozen value or an earlier results file

## Open for plan review

None. Lowell took the default on every item on 2026-12-31 (D1 to D8). Lowell adopted Option A before the load. D12–D18 apply to the review fixes and take precedence over the original examples below. Lowell cleared D11 after independent Claude review and the pre-load fixes, then authorized Task 3.

## Global Constraints

- A row in `reports/nsw/DEVIATIONS.md` ("After G5") is committed before the outcome load. The load appends one line to `reports/nsw/ACCESS_LOG.md`.
- Every new number carries *exploratory*, one of *estimate*, *closed form*, *assumption*, and the region name R. A5 gets no verdict (`specs/nsw-benchmark-spec.md` §8.2).
- Do not edit `DESIGN_FREEZE.md`, `DESIGN_MEMO.md`, `BLINDED_STATEMENT.md`, any region file, any existing results file, any notebook, or any script or module predating Plan 10.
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
3. Check signed shares against the equal-weight endpoint change. Test offsets, a tie above half, exact half, decreases and cancellation on both sides of zero (D14–D15).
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
- **D12** (Option A, Lowell, before the load). Decompose the arithmetic averages of the 4,000 retained draws per model, conditional on the recorded seeds and draw pairing. The two-part predictions are finite at finite parameter values. Under Unequal the posterior expectation of the dollar prediction is infinite (*closed form*). This applies to the treated mean and both earnings rows of CPS calibration. The recorded \$7,837.81 and the corresponding bias are finite-run summaries. The same qualification applies to dollar contrasts, component shares and empirical dispersion. Keep the earlier results intact.
- **D13** (Option A, Lowell, before the load). Give the difference of the two recorded posterior medians beside the change in recorded averages. In `a5_both.md:57–58` the medians rise from \$6,344.65 to \$7,826.61, a change of \$1,481.96. The averages rise from \$6,359.69 to \$7,837.81, a change of \$1,478.12. Both use the Bayesian bootstrap over treated men (*exploratory estimates* on R). The median comparison describes the center of each distribution. Do not split the medians or call their difference a median of paired changes. Keep D5's reproduction checks unchanged.
- **D14** (D2 clarified before the load). Name the unique largest signed share if it strictly exceeds half. If two exceed half, use the larger as recorded in `DEVIATIONS.md`. Leave an exact tie unnamed. Offsets can produce negative shares and shares above 100%. Apply the same rule to a decrease.
- **D15** (accounting). Use the unrounded change from the fitted endpoints, averaged equally over the 154 treated men and all retained draws, throughout the split, shares, reading and bracket checks. Show the difference from the printed bootstrap change separately. Allow for rounding of the printed record. If the endpoint change rounds to zero cents, suppress attribution and every share, including the top 15. Still display dollar amounts. Retain the per-man, per-draw checks.
- **D16** (interpretation). Compare absolute gaps to describe closeness. Subtract signed gaps to get the change in weighted CPS predictions. The same observed mean cancels. That difference supplies no independent confirmation of the shift. The remainder measures how the change varies between the two covariate distributions. This single weighted aggregate cannot assess it. It need not signal lack of overlap. Calibration uses the fitting sample. Prediction quantiles omit observed sampling variation. A ceiling gap can reflect sampling variation and cannot establish misfit or its cause on its own. Shared participation priors and likelihood motivate a finite-run diagnostic only. Keep the D7 stop.
- **D17** (D6 safeguard). Before the outcome call, refuse an existing grant for the Plan 10 purpose even if no result was written. Retain the immediate and final checks on the one appended row. Never retry a failed run.
- **D18** (D11 review, before the load). Under Frozen, predicted dollar earnings have a finite posterior mean and an infinite posterior variance (*closed form*). This holds for the treated mean and both CPS earnings rows. The Frozen SD in `a5_both.md` describes the retained draws. It does not estimate a finite posterior SD.

### Why the mean qualification matters (*closed form*)

Fix all parameters except the log standard deviation intercept `t`. Let m be the frozen prior median of σ (`FROZEN_SIGMA_MEDIAN`, approximately 0.4941). For `n₊` workers the conditional posterior kernel is proportional to exp(−2(t − log m)² − n₊t − B exp(−2t)), where B ≥ 0 is fixed. The joint posterior is proper because dropping the nonpositive residual exponent bounds the likelihood by a constant times the exponential of a linear function of Gaussian coefficients. At any fixed covariates the expected earnings for one draw are K exp(c exp(2t)), with K and c strictly positive. In the log of the product, c exp(2t) dominates both the quadratic prior penalty and the linear likelihood penalty. The product therefore grows without bound as t tends to infinity, so its integral diverges. Integrating this nonnegative quantity over the other parameters and over positive weights preserves divergence. Quantiles remain meaningful. Finite-chain agreement cannot certify a finite mean. See `src/nsw_causal/a5_het.py` and `a5.py`.

Under Frozen, σ has a half-normal prior with scale s = 10 / 13.65 (`design.py` and `a5.py`). For fixed coefficients, the likelihood for n₊ workers contributes `σ^(−n₊) exp(−B/σ²)`, where B is half the sum of squared log residuals. Each dollar prediction contains the same factor exp(σ²/2). This factor also carries through the treated average and both weighted CPS earnings rows.

For large σ, the first moment has a tail proportional to `σ^(−n₊) exp((1 − 1/s²) σ²/2)`. The second has a tail proportional to `σ^(−n₊) exp((2 − 1/s²) σ²/2)`. Integrating over the coefficients preserves these rates. The residual factor tends to one and the Gaussian priors give finite exponential moments. For bounded σ, the conditional Gaussian posterior of the amount coefficients has bounded mean and covariance, so neither moment diverges there. Since 1 < 1/s² = 1.863225 < 2, the first tail decays and the second grows. The posterior mean is finite and the variance is infinite.

### Pre-load regression checks (Task 2, Step 7)

Write failing tests before each fix. Use synthetic inputs, temporary logs and the committed aggregate tables. Block the real loader and log writer. Run `uv run pytest tests/test_a5_shift.py -q` and both Ruff checks. Check these cases in the default test tier.

- Use opposite signs, reversed insertion order and offsetting contributions to test D14. Include an exact tie and a cent-scale boundary where summing the parts and using the endpoints give different answers.
- Exercise the full synthetic report with unequal predictions across treated men. Pin both seeded bootstrap averages independently of the equal-weight split and check the weighting difference, median comparison and limits in D12, D16 and D18.
- Supply a previous grant with no output and prove zero calls to the loader. Check that unrelated grants leave the one planned call available. Keep failed post-load checks from writing a result.
- Return the entire amended range to Lowell for independent Claude review at D11. No production run is part of this checkpoint.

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
  - `largest_men_share(per_man: np.ndarray, k: int, *, rise: float) -> float | None`
  - `cause_reading(parts: Mapping[str, float], *, rise: float) -> str | None`
  - `@dataclass(frozen=True) class CalibrationRow: name: str; observed: float; predicted: float; lo90: float; hi90: float`
  - `calibration(draws: PartDraws, phi_c: np.ndarray, y_c: np.ndarray, w: np.ndarray, ceiling: float = CEILING) -> list[CalibrationRow]`

- [x] **Step 1: Write the failing tests**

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
    assert cause_reading({'participation': 0.0, 'amount': 0.4, 'variance': 0.6}, rise=1.0) == 'variance'
    assert cause_reading({'participation': 0.0, 'amount': 0.5, 'variance': 0.5}, rise=1.0) is None
    assert cause_reading({'participation': 0.0, 'amount': 0.0, 'variance': 0.0}, rise=0.0) is None
    assert cause_reading({'participation': 0.0, 'amount': -0.2, 'variance': 1.2}, rise=1.0) == 'variance'

def test_largest_men_share():
    assert largest_men_share(np.array([4.0, 3.0, 2.0, 1.0]), 1, rise=2.5) == pytest.approx(0.4)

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

- [x] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_a5_shift.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'nsw_causal.a5_shift'`

- [x] **Step 3: Implement `src/nsw_causal/a5_shift.py`**

- `part_draws`: for `model == 'two_part'`, log_sigma is (log `sigma_draws`, 0, …, 0). For `'two_part_het'`, it is `log_sigma_coef` of `fit.idata['posterior']`, flattened chain first (as `_flat` in `tests/test_a5_het.py`), float64. Any other model raises `ValueError`.
- `swap_cells`: draw d of one fit pairs with draw d of the other. The mean is `expit(eta) * exp(mu) * exp(sigma^2 / 2)`, so compute the three factors once per fit and multiply. The two sides must have the same number of draws, else `ValueError`.
- `split`: for each part, the average over the 3! orders of the change when that part switches. The weights on the four pairs of cells are 1/3, 1/6, 1/6, 1/3.
- `largest_men_share` divides the sum of the k largest individual changes by the number of treated men times the equal-weight endpoint change in dollars. Suppress all shares when that change rounds to zero cents.
- `cause_reading` uses the same endpoint change in dollars. Apply D14–D15 before rounding the shares for display. Show at least one decimal place and distinguish values just above half from exactly half.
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

- [x] **Step 4: Run the tests**

Run: `uv run pytest tests/test_a5_shift.py -q && uv run ruff check . && uv run ruff format --check .`
Expected: all pass.

- [x] **Step 5: Commit**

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
- Produces: `results/a5_shift.md`, through `main(settings=both.Settings())`. Constants `PURPOSE = 'post-G5 exploratory A5 shift on R'`, `LOADS = (('cps',),)`, `RECORD = {'two_part': '6359.69', 'two_part_het': '7837.81'}`, `MEDIAN_RECORD = {'two_part': '6344.65', 'two_part_het': '7826.61'}`, `A2_SD_RECORD = '466.369'`, `A2_MEAN_RECORD = '4983.53'`, `TOP_MEN = 15`.

- [x] **Step 1: Write the failing tests**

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
    # The signed gap grows by 600. The change differs by 878 between the two populations.
    text = script.reading({'participation': 1.0, 'amount': 577.0, 'variance': 900.0},
                          frozen_gap=1400.0, het_gap=2000.0, rise=1478.0)
    assert 'the spread of earnings' in text and '60.9%' in text
    assert 'further from' in text
    assert '\\$600' in text and '\\$878' in text
    text = script.reading({'participation': 0.0, 'amount': 739.0, 'variance': 739.0},
                          frozen_gap=-1400.0, het_gap=100.0, rise=1478.0)
    assert 'No single part' in text and 'closer to' in text
```

Fixtures follow `_main_setup` in `tests/test_a5_het.py`. As there, `nsw.load_outcomes` and `nsw.log_access` raise in every test.

- [x] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_a5_shift.py -q`
Expected: the new tests FAIL, because `scripts/nsw_a5_shift.py` does not exist. Task 1's tests pass.

- [x] **Step 3: Implement the script**

> Deviation: `main` uses the frozen `DEFAULT_SETTINGS` object to satisfy Ruff B008. The settings and seeds are unchanged.

In `main`, check x64 is off and read the access log. Stop before loading if the purpose already has a grant (D17). Verify raw digests, prepare region R and snapshot the parquet digests. After the single load, immediately call `check_access_log(before, after, LOADS, PURPOSE)`. Fit both models with `both._fit` and `both.SEEDS`. Run the checks, render, recheck the files and log, then write once.

Checks before the write, each an `AssertionError` that names the numbers:
1. The mean of `a5_control_mean(fit, 154, seed)` equals `RECORD` at six digits, for both fits.
2. The A2 weighted mean of the CPS men's earnings equals `A2_MEAN_RECORD` to the cent. The weights are `arms.a2_odds(phi_t, phi_c, y_c).weights`.
3. The endpoint cells equal each fit's `mu_t_draws` within 1e-10 (relative).
4. The three parts add to the total, and the two bracketed terms add to each row's total, within \$0.01.
5. The access log gained exactly one row, and no processed parquet changed.

The results file has a header in the form of `a5_both.md` (command, HEAD, packages, load row, raw and region digests, seeds, labels, "**no verdict**"), then:
- **The split of the rise on R.** First qualify the finite-draw averages and compare them with the recorded medians (D12–D13). Show the equal-weight change, the printed bootstrap change and their signed difference (bootstrap minus equal weights). Only the equal-weight change is split. Give dollars, signed share and the lowest and highest chain averages for each part and the total. Treat chain ranges as descriptive. Apply D14–D15 throughout.
- One row with the share of the rise from the `TOP_MEN` = 15 men with the largest rise (about 10% of 154), and the split for two groups of treated men: no earnings in 1974 and 1975, and some. Print each group's size.
- The averages over the 154 treated men of P(works), mu and sigma² under each model.
- **Each model beside the CPS men's earnings.** The six calibration rows for both models: observed, predicted, 90% interval. Dollars for earnings rows, three decimals for the others.
- Below the calibration, for each model, in dollars: control mean − observed CPS mean = [average prediction over the treated men − weighted prediction over the CPS men] + [weighted prediction over the CPS men − observed CPS mean]. Add a third row, the unequal-variance row minus the frozen row, whose total is the rise. Print the bootstrap SD on record of the observed mean (\$466.369, `estimates.md:49`), so that no gap reads as exact.
- **Reading** uses `reading(parts, frozen_gap, het_gap, *, rise)` in dollars. Name the part under D14–D15 in plain words. Compare absolute gaps alongside the bootstrap SD. Explain why `het_gap - frozen_gap` is the change in weighted CPS predictions and why `rise - (het_gap - frozen_gap)` measures the difference across covariate distributions.
- State the limits in D12, D16 and D18, including in-sample calibration, the uncertainty omitted by the intervals and the ceiling comparison. The split describes fitted predictions. It has no causal interpretation and cannot assess unmeasured confounding.
- **Checks before the file was written**, one row for each check.

- [x] **Step 4: Run the tests**

Run: `uv run pytest tests/test_a5_shift.py tests/test_a5_het.py -n 4 -q && uv run ruff check . && uv run ruff format --check .`
Expected: all pass.

- [x] **Step 5: Append the deviation row**

Columns as in the table. It states: the date of the run; the question; the two models with their recorded seeds (20261213, 20261214 and 20261215, 20261216) and no new seed; the split and the rule "more than half"; the calibration with A2 weights and its six rows; the ceiling \$25,564; one load `cps` with the purpose above; the timing "After G5, all outcomes open, before the load, after the \$1,478 shift was seen"; the reason (deferred item, § 5-nsw-benchmark, asked by Lowell on 2026-12-31); that Codex implemented it (D10); the label *exploratory*.

Amend that same row before D11 to record Option A, its timing and the clarified attribution and calibration rules. Keep the original seeds, purpose, exploratory status and single load.

- [x] **Step 6: Commit**

```bash
git add scripts/nsw_a5_shift.py tests/test_a5_shift.py reports/nsw/DEVIATIONS.md
git commit -m "feat(a5): script for the A5 shift on R, logged before its outcome load"
```

- [x] **Step 7: Stop for the review before the load (D11)**

Tell Lowell that Tasks 1 and 2 are ready, with the commit range. Lowell has it reviewed in a Claude session. Do not start Task 3 until Lowell says to go on. Fix what the review finds, test first, and commit.

### Task 3: The run

**Files:**
- Create: `reports/nsw/results/a5_shift.md` (by the script)
- Modify: `reports/nsw/ACCESS_LOG.md` (by the loader)

**Interfaces:**
- Consumes: Task 2's script, committed, on a clean tree.
- Produces: the numbers that Task 4 cites.

- [x] **Step 1: Confirm the order**

Run: `git status --short && git log -1 --format=%h -- reports/nsw/DEVIATIONS.md`
Expected: no changed file, and the commit of Task 2.

- [x] **Step 2: Run the script once**

Run: `uv run python scripts/nsw_a5_shift.py`
Expected: every check passes and the file is written. The two fits took 36 s and 51 s in plan 5. If a check fails, stop and report. Do not change a seed, a rule or a tolerance after the load.

- [x] **Step 3: Check the output**

Run: `git status --short`
Expected: only `reports/nsw/ACCESS_LOG.md` and `reports/nsw/results/a5_shift.md`.
Read the file. The parts add to the total. The participation part is under \$50 in size (D7). If it is not, stop and report it to Lowell before Task 4.

- [x] **Step 4: Commit**

```bash
git add reports/nsw/ACCESS_LOG.md reports/nsw/results/a5_shift.md
git commit -m "results(a5): split the change in retained-draw averages on R (exploratory)"
```

### Task 4: The report, the README and the project instructions

**Files:**
- Modify: `reports/nsw/REPORT.md` (lines 3, 5, 281–288, 296, 301, 1414, 1520 and 1554 at the time of planning)
- Modify: `README.md` (the "New estimates" bullet only)
- Modify: `reports/nsw/BRIEF.md` (the credit line only)
- Modify: `CLAUDE.md` (by `specs/plans/10-copy.patch` only)
- Test: `tests/test_a5_shift.py`

**Interfaces:**
- Consumes: `results/a5_shift.md`.

- [x] **Step 1: Write the failing test**

```python
def test_report_cites_the_split():
    report = (ROOT / 'reports/nsw/REPORT.md').read_text()
    assert 'the cause was not examined' not in report
    assert '[`a5_shift.md`](results/a5_shift.md)' in report
    a5 = report.split('## Arm A5 under the Bayesian reporting rule', 1)[1].split('\n## ', 1)[0]
    assert '| Region | Quantity | Model | Average of retained draws |' in a5
    assert 'The change is the difference of the two posterior means.' not in a5
    assert 'The change is the difference between the two averages of retained draws.' in a5
    for name in ('reports/nsw/BRIEF.md', 'reports/nsw/REPORT.md'):
        text = (ROOT / name).read_text()
        assert 'implemented with Claude Code' in text
        assert 'The A5 shift analysis (plan 10) was implemented with OpenAI Codex.' in text
    log = (ROOT / 'reports/nsw/ACCESS_LOG.md').read_text()
    assert '| cps | post-G5 exploratory A5 shift on R | granted |' in log
```

Run: `uv run pytest tests/test_a5_shift.py -q -k report`
Expected: FAIL on the first assert.

- [x] **Step 2: Edit `REPORT.md`**

- In the A5 comparison table (lines 281–288), change the column heading "Posterior mean" to "Average of retained draws" (D12). Keep every number in the table.
- In "Reading of the check" (line 296), replace the first sentence of the last bullet with "The change is the difference between the two averages of retained draws." Keep every number in the reading.
- In the A5 caveat, explain D18 (*closed form*). Under Frozen, predicted dollar earnings have a finite posterior mean and an infinite posterior variance for the treated mean and both CPS earnings rows. The Frozen SD in `a5_both.md` describes the retained draws. It does not estimate a finite posterior SD.
- In "Three caveats on the check", replace the caveat "The control mean rose, and the cause was not examined." Explain the infinite expectation, qualify the recorded average and bias, and show the separate change in medians. Give the equal-weight split, the attribution under D14–D15, both calibration gaps, the change on weighted CPS men, the remainder and the ceiling comparison under D16. Cite each to a line of `a5_shift.md` with its label on R.
- Keep the sentence at the "Reading of the check" that the constant-variance retransformation accounts for none of the −\$1,488. If the new numbers contradict it, stop and ask Lowell.
- "Status" (line 5): one sentence with the date and the file, that Codex implemented the analysis, and "It changes no frozen value, verdict or label." Do not write that Lowell signed it off.
- "Deviations": one sentence for the new row, at the end of the section, where the text counts the rows of "After G5" (nineteen at planning). Give the new count, taken from the table.
- "Commands and runs": one row with the command, the run's SHA and the file.
- "Access log": one paragraph for the added `cps` row, ending with the count of `granted` rows, taken from the log itself (29 at planning, so 30 expected).

- [x] **Step 3: Edit the credit and `README.md`**

In `reports/nsw/BRIEF.md` and `REPORT.md`, keep the credit line and add after it, word for word: "The A5 shift analysis (plan 10) was implemented with OpenAI Codex."

Add to the "New estimates" bullet that the report also explains the A5 shift in the retained draws. The README already sends readers to the report for script commands, so it needs no command line.

- [x] **Step 4: Apply the copy patch**

Run: `git apply --check specs/plans/10-copy.patch && git apply specs/plans/10-copy.patch`
Expected: no output. If the check fails, stop, re-cut the patch and ask Lowell.

- [x] **Step 5: Run every check**

Run: `uv run pytest -n 8 -q && uv run ruff check . && uv run ruff format --check .`
Expected: all pass (1,609 tests before this plan, plus the new ones).
Run: `git diff --stat nsw-design-freeze-v1 -- reports/nsw/DESIGN_FREEZE.md reports/nsw/DESIGN_MEMO.md data/processed/nsw/region_cps.parquet`
Expected: no output.

- [x] **Step 6: Commit. After the final review and its fixes, ask Lowell to sign off the new text**

> Deviation: Final review found that rotating the cell keys in Task 1 mutant 5 leaves both endpoints unchanged. Mutant 15 replaced `exp(variance / 2)` with `exp(variance)` in `_factors`. Both endpoint tests caught it. The synthetic suite at `7b582ec` caught all 15 mutants, and each of its 16 cases caught at least one. At `d3dbba2`, `test_endpoint_cells_equal_each_fit` passed, failed on all 1,000 synthetic all-frozen predictions with mutant 15, then passed again after its removal.

```bash
git add reports/nsw/REPORT.md reports/nsw/BRIEF.md README.md CLAUDE.md tests/test_a5_shift.py
git commit -m "docs(report): explain the A5 shift in the retained draws on R (exploratory)"
```
