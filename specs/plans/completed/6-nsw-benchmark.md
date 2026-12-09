# Stage 4: Resampling and Sensitivity Implementation Plan

**Status: COMPLETE (2026-12-09)** — executed via subagent-driven-development; deferred items in specs/deferred_items.md, or specs/completed/deferred_items.md once archived

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task via subagent-driven-development (the default) — or executing-plans when your human partner chose inline execution at the handoff. Steps use checkbox (`- [ ]`) syntax for tracking.

> Roadmap: specs/nsw-benchmark-roadmap.md, Stage 4 — on plan completion, tick the
> stage and re-validate later stages against what shipped.

**Goal:** Rerun the frozen bootstrap statistics with fractional random weights (R18), recompute the sensitivity interval, Λ\*, Λ_b and the R8 bound under the sharp bounds of Dorn and Guo (R19), and calibrate Λ block by block (R20), each beside its frozen counterpart.

**Architecture:** Weighted versions of every frozen bootstrap arm go in a new module (`weighted_arms.py`), with a resampler and weighted replicate statistics (`frw.py`, `frw_stat.py`) that reduce to the frozen statistics at unit weights and at count weights. The sharp bounds go in `sharp.py` and run on the frozen stratified replicates (seed 20261209), so "inside the frozen interval" compares like with like. Block calibration (`block_calibration.py`) reuses `sensitivity.calibration_ratios` and loads no outcome. Three scripts write three results files, and the report gains blocks beside the sections they qualify.

**Tech Stack:** Python 3.13, uv, Polars 2.x, NumPy, SciPy (`optimize.minimize`, `optimize.linprog` with HiGHS), `concurrent.futures.ProcessPoolExecutor`, pytest, ruff.

**Spec:** `specs/nsw-benchmark.md` (R1–R4, R18–R20; Verification bullets on DEVIATIONS rows, the freeze diff, *exploratory* labels, "At Λ = 1 the sharp bounds equal the frozen bounds, and at each larger Λ the sharp interval lies inside the frozen one", "The fractional-random-weight intervals on CPS-SSA-1, where no replicate failed, agree with the frozen intervals within Monte Carlo error", the reference list and the checks). Roadmap: `specs/nsw-benchmark-roadmap.md`, Stage 4 (scope of R18 per Q3). Inputs: `specs/plans/completed/4-nsw-benchmark.md` and `specs/plans/completed/5-nsw-benchmark.md`, "Handoff to later stages", the Stage 4 bullets; `specs/deferred_items.md` § 2-nsw-benchmark-spec (`simrun.ARM_FAILURES`) and § 4-nsw-benchmark (`lower_bound` first acceptance).

## Global Constraints

- R1: a row in `reports/nsw/DEVIATIONS.md` ("After G5") is committed before each analysis runs and before any outcome load. Each outcome load appends one line to `reports/nsw/ACCESS_LOG.md`. Every new number carries *exploratory* and names its region (R, R_psid, R_L, R_P, R_P,psid). No new number has a frozen verdict.
- Do not edit `DESIGN_FREEZE.md`, `DESIGN_MEMO.md`, `BLINDED_STATEMENT.md`, the predictions, any region file, any existing results file or parquet, any notebook, any existing script, or any existing module in `src/nsw_causal/` (`region_frames.REGIONS` included: the Stage 3 script iterates it). New code goes in new files. Private helpers may be imported read-only (`realdata._fingerprint`, `sensitivity._smallest_lambda`, `sensitivity._a2_odds_on`, `trim.LOGIT_ATOL`, `trim.NEWTON_STEPS`, `calibrate.BALANCE_ATOL`, `calibrate.NEWTON_STEPS`). Scripts may be loaded read-only by `importlib`, as `tests/test_second_readings.py` does.
- R2, same population: within a contrast, the estimate, the benchmark and the bias come from one region and one replicate.
- R3: Dorn and Guo (2023), its correction, Xu et al. (2020) and Masten, Poirier and Zhang (2024) are cited only after a full read (Task 1). A work that cannot be read in full is cited only beside *confirm*.
- R4: the PSID-1 placebo verdict stays withheld. R_P,psid gets intervals and failure counts only, never a verdict label (R18).
- Units: estimator code and parquets in \$1,000s, results files in dollars.
- FRW scheme (D5): replicate r uses child r of `np.random.SeedSequence(20261217).spawn(2000)`. Each man gets an Exp(1) draw, divided by the mean of the draws in his group (`treated`, `control`, `comparison`), so every group's weights have mean 1. Groups are drawn in sorted key order. 2,000 replicates. Failures: any of `sampledef.FAILURES` (it includes `numpy.linalg.LinAlgError`). G10 still applies: more than 20 failed replicates withholds a reading.
- Frozen scheme reused unchanged for R19 and for every frozen comparison: `bootstrap.stratified_bootstrap`, seed 20261209, 2,000 replicates, groups from `realdata.bootstrap_groups`. Intervals and SD by `realdata.summarize_boot`.
- New seeds: 20261217 (FRW draws), 20261218 (the Monte Carlo SE resampling of D4). `grep -rn -E '2026121[78]' src scripts notebooks tests` printed nothing on 2026-12-08.
- Sensitivity constants as frozen: `sensitivity.GRID` (1, 1.25, 1.5, 2, 3), α = 0.05, tolerance 1e-3, cap 96.
- Results headers stamp branch SHAs, so this branch merges with a merge commit, never a squash or a rebase.
- Style: ruff, two-space indent, single quotes, line length 100, Polars method-style expressions.

## Review Focus

1. The R_P,psid placebo is printed with a verdict label because the FRW interval now exists. Expected: its row shows the interval, the failure count and "withheld (R4)", and none of the labels `pass`, `inconclusive`, `material discrepancy` or `detected difference`. Pinned in Task 4 Step 1 (`test_r_p_psid_placebo_has_no_verdict`).
2. Weights normalized over all men instead of within each group, which silently changes the treated share in A2's logistic fit. Expected: every group's weights have mean 1 in every replicate. Pinned in Task 3 Step 1 (`test_frw_weights_have_mean_one_in_each_group`).
3. A singular A1 fit (`LinAlgError`) stops the run instead of counting a failed replicate. Expected: NaN, `fail_A1 = 1`, `linalg_A1 = 1`, other arms untouched. Pinned in Task 3 Step 1 (`test_stat_counts_a_singular_a1_fit`).
4. Men tied at the fitted quantile (RE78 has a point mass at zero) all get weight 1/Λ, so the sharp lower bound does not move. Expected: with 30% zeros and Λ = 2 the sharp lower bound lies strictly below the A2 mean and inside the frozen bounds. Pinned in Task 5 Step 1 (`test_sharp_lower_moves_with_a_mass_at_zero`).
5. The sharp interval is not monotone in Λ, because the quantile model is refit at a new τ for each Λ, so the Λ\* bisection returns a later acceptance. Expected: no Λ on a fine grid below the sharp Λ\* has 0 inside the sharp interval. Pinned in Task 6 Step 4 (assert 5).

## Decisions

Plan approved by Lowell at plan review on 2026-12-08, with the decisions below.

- **D1** (Lowell, plan review, 2026-12-08): R18 also reruns the A6 pre-trend contrast on R_P and R_P,psid (no outcome load; R11 reads it). A5 stays out: its interval is a posterior. Applied in: Task 3, Task 4.
- **D2** (Lowell, plan review, 2026-12-08): the R19 quantile regression is refit in each frozen stratified replicate, as A2 is. Applied in: Task 5, Task 6.
- **D3** (Lowell, plan review, 2026-12-08): R20 uses 8 blocks, one per source covariate: `age` (age, age2), `educ` (educ, educ2), `black`, `hisp`, `married`, `nodegree`, `re74` (re74, re74_2, u74), `re75` (re75, re75_2, u75). Per block, the frozen uncentered summary (quantiles 0.05, 0.25, 0.5, 0.75, 0.95 of r, the mean, the share in [1/Λ, Λ] on the grid), so the `re75` row reproduces the frozen calibration. Added column: the median of max(r/g, g/r), with g the geometric mean of r. Applied in: Task 7.
- **D4** (Lowell, plan review, 2026-12-08): the R18 agreement rule on CPS-SSA-1. For each endpoint, |FRW − frozen| ≤ 3·√(se_FRW² + se_frozen²). Each SE is the SD of that endpoint over 1,000 resamples (with replacement) of the 2,000 finite replicate values, seed 20261218. Applied on R, R_P and R_L. A failure stops the task for a report; nothing is tuned. Applied in: Task 3, Task 4.
- **D5** (Lowell, plan review, 2026-12-08; Claude's default, approved): the FRW scheme of Global Constraints: Exp(1) weights normalized within each group (the scheme of Xu et al. 2020 with the stratified bootstrap's fixed group sizes), seed 20261217. Applied in: Global Constraints, Task 3.
- **D6** (Lowell, plan review, 2026-12-08; Claude's default, approved): three R19 values are fixed by Λ = 1, where h ≡ 1 and the sharp bounds equal the frozen ones. The R8 bound under the sharp bounds is 1 on R and R_psid, and the sharp Λ\* on R_psid is 1, because the frozen ones are. So the deferred `lower_bound` first-acceptance item is not triggered here and passes to Stage 5 unchanged. The sharp Λ\* search on R brackets from the frozen Λ\* (1.0752) to the first grid point whose sharp interval holds 0, which departs from plan G7's start at 3 and is logged in the R19 DEVIATIONS row. Applied in: Task 6.
- **D7** (Lowell, plan review, 2026-12-08): D4 is a family of 88 checks (22 columns: 14 on R, 3 on R_P, 5 on R_L; × 2 levels × 2 endpoints). At k = 3 one or more may fail by chance alone (roughly 10–20%). The rule stays. The DEVIATIONS row states the count, a failed row is printed in `frw.md` as a finding and reported to Lowell, and the test checks only that the printed table follows the rule. This replaces D4's "a failure stops the task". Applied in: Task 4.
- **D8** (Lowell, Task 4 execution, 2026-12-08): the frozen A3 solver (`calibrate.entropy_balance`) stops at a balance error just under `BALANCE_ATOL` (1e-6), which leaves its weights about 7e-9 off the exact solution, so the A3 control mean at count weights can differ from the stored one by 1e-8 to 4e-8 ($1,000s). Step 4 assert 2 therefore compares `att_A3` and `b_A3` within 1e-6 ($1,000s, about $0.001). Every other column, A2, A4 and A6 included, stays at 1e-8. The check also requires A3's `dropped` list to equal the stored one on replicates 0 to 9. The DEVIATIONS row states both rules. Applied in: Task 4.

---

### Task 1: Read and record the four works (R3)

**Files:**
- Modify: `specs/nsw-refrences.md` (the Dorn and Guo entry at line 47 in place; append the others in the file's style)

**Interfaces:**
- Produces: entries that state what was read, how and when, with locators. Dorn, J., and Guo, K. (2023), *JASA* 118(544), 2645–2657, and its correction (https://doi.org/10.1080/01621459.2024.2402959): (a) the estimator of the sharp upper and lower bounds on a missing (control) mean under the marginal sensitivity model, and its normalization; (b) the quantile model (which conditional quantile, at τ = Λ/(1 + Λ), of which outcome given which covariates, among which units); (c) the rule for a unit whose outcome equals the fitted quantile, and the treatment of an outcome with a point mass; (d) what the correction changes. Xu, Gotwalt, Hong, King and Meeker (2020), *The American Statistician* 74(4), 345–358: the FRW weight law and its stated use for rare events and inestimable resamples. Masten, Poirier and Zhang (2024): the leave-one-covariate-out calibration and its PSID-1 application. Tasks 4 to 8 cite only these facts.

- [x] **Step 1: Resolve the citations** with OpenAlex or Crossref: titles, authors, year, volume, pages, DOIs (Masten et al.: confirm the venue and year).
- [x] **Step 2: Read each work in full** from a legal open copy (arXiv 2102.04543 for Dorn and Guo; the critique's links 33 and 41 for Xu et al.). Check the form of the sharp bound on the control mean. It is the linear program of the paper's eq. (33): the normalized weighted mean Σ o h y / Σ o h with each h in [1/Λ, Λ], two balance constraints (Σ o h = Σ o and Σ o h Q̂ = Σ o Q̂, with Q̂ the fitted τ⁺-quantile for the upper bound and the fitted τ⁻-quantile for the lower bound, τ⁺ = Λ/(1 + Λ), τ⁻ = 1/(1 + Λ)), a cutoff refit as γ̂₀ + γ̂₁Q̂, and h free in [1/Λ, Λ] on tied men. If the estimator is not of this form, stop and report: Tasks 5 and 6 depend on it (nesting, and the bracket of D6).
> Deviation: the plan first described a box-h rule at the fitted quantile, with a tie rule. The read found the eq. (33) linear program instead (`specs/nsw-refrences.md`, Dorn and Guo entry (a) to (c); Lemma 3: a cutoff at the fitted quantile alone gives a one-sided bound). The controller chose the linear program at the Task 5 dispatch, and Lowell accepted it at the completion gate (2026-12-09). Tasks 5 and 6 follow it.
- [x] **Step 3: Write the entries.** No *confirm* when read in full. Otherwise mark it *confirm*, cite it only beside *confirm*, and list it in the task report.
- [x] **Step 4: Commit**

```bash
git add specs/nsw-refrences.md
git commit -m "docs(refs): read Dorn and Guo, its correction, Xu et al. and Masten et al."
```

### Task 2: Weighted arms

**Files:**
- Create: `src/nsw_causal/weighted_arms.py`
- Test: `tests/test_weighted_arms.py`

**Interfaces:**
- Consumes: `arms.ArmFit`, `basis.phi`, `calibrate.FALLBACK_ORDER`, `calibrate.CalibrationError`, `calibrate.BALANCE_ATOL`, `calibrate.NEWTON_STEPS`, `trim.LogisticConvergenceError`, `trim.LOGIT_ATOL`, `trim.NEWTON_STEPS`.
- Produces (weights are non-negative arrays aligned with the rows; FRW weights are strictly positive, count weights may be 0):
  - `fit_logistic_w(x: np.ndarray, s: np.ndarray, weight: np.ndarray) -> np.ndarray`: weighted log-likelihood, the convergence rule of `trim.fit_logistic` (BFGS, then Newton steps until no fitted log-odds moves by more than `LOGIT_ATOL`), raising `LogisticConvergenceError`.
  - `entropy_balance_w(phi_c: np.ndarray, target: np.ndarray, base: np.ndarray) -> np.ndarray | None`: weights ∝ base · exp(x'λ), summing to 1, balancing `target` to `BALANCE_ATOL`; rows with base 0 get weight 0. None as in `calibrate.entropy_balance`.
  - `a0_w(y_c, u_c)`, `a1_w(phi_t, phi_c, y_c, u_t, u_c)`, `a2_w(phi_t, phi_c, y_c, u_t, u_c)`, `a3_w(frame_t, frame_c, y_c, terms, u_t, u_c)`, `a4_w(phi_t, phi_c, y_c, u_t, u_c)`, `a6_w(phi_d_t, phi_d_c, dy_c, u_t, u_c)`, each `-> ArmFit` with the frozen arm's name and `info` keys, `se_if = math.nan`. The treated mean of phi is u_t-weighted. A1 is weighted least squares; A2 and A6 use `fit_logistic_w` with weights (u_t, u_c) and comparison weights u_c · odds, normalized; A3 keeps `FALLBACK_ORDER` and `info['dropped']`; A4 is A1's prediction plus the A2-weighted mean of the WLS residuals.
  - `weighted_lstsq(x, y, weight) -> np.ndarray`.

- [x] **Step 1: Write the failing tests.** Fixture as plan 5 Task 2: `rng = np.random.default_rng(0)`, 40 treated and 300 comparison men, `x` standard normal (2 columns), `basis = [1, x, x²]`, `y = 2 + x @ (1, −1) + noise`.

```python
@pytest.mark.parametrize('arm', ['A0', 'A1', 'A2', 'A3', 'A4', 'A6'])
def test_unit_weights_equal_the_frozen_arm(arm):
  assert weighted(arm, ones_t, ones_c).control_mean == pytest.approx(frozen(arm).control_mean, abs=1e-10)

@pytest.mark.parametrize('arm', ['A0', 'A1', 'A2', 'A3', 'A4', 'A6'])
def test_count_weights_equal_duplicated_rows(arm):
  # one stratified draw: bincount of the drawn positions as weights, against the frozen arm on the drawn rows
  assert weighted(arm, counts_t, counts_c).control_mean == pytest.approx(frozen_on_draw(arm), abs=1e-8)

def test_logistic_w_scaling_weights_moves_only_the_intercept():
  b1, b2 = fit_logistic_w(x, s, w), fit_logistic_w(x, s, np.where(s == 1, 2 * w, w))
  assert b2[1:] == pytest.approx(b1[1:], abs=1e-8) and b2[0] == pytest.approx(b1[0] + np.log(2), abs=1e-8)

def test_entropy_balance_w_balances_the_base_weighted_target():
  w = entropy_balance_w(phi_c, target, base)
  assert w @ phi_c == pytest.approx(target, abs=1e-6) and w.sum() == pytest.approx(1.0)
```

> Deviation: `test_logistic_w_scaling_weights_moves_only_the_intercept` uses a saturated design (intercept plus cell indicators), because the plan leaves `x`, `s` and `w` undefined and its assert holds exactly only there. The assert lines are unchanged.
- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_weighted_arms.py -v`. Expected: FAIL with `ModuleNotFoundError`.
- [x] **Step 3: Implement the interfaces above.**
- [x] **Step 4: Run the tests to see them pass.** Run: `uv run pytest tests/test_weighted_arms.py -v && uv run ruff check src tests && uv run ruff format --check .`. Expected: PASS, no ruff findings.
- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/weighted_arms.py tests/test_weighted_arms.py
git commit -m "feat(frw): add weighted versions of the frozen bootstrap arms"
```

### Task 3: FRW resampler, weighted statistics and the agreement rule

**Files:**
- Create: `src/nsw_causal/frw.py`, `src/nsw_causal/frw_stat.py`
- Test: `tests/test_frw.py`, `tests/test_frw_stat.py`

**Interfaces:**
- Consumes: Task 2; `realdata.bootstrap_groups`, `realdata.arm_stat`, `realdata.placebo_stat`, `realdata.pretrend_stat`, `realdata.ARMS_BOOT`, `realdata.PRETREND_TERMS`, `realdata.EARNINGS_SCALE`, `sampledef.a2_a6_stat`, `sampledef.FAILURES`, `bootstrap.percentile_ci`.
- Produces, `frw.py`:
  - `WStat = Callable[[dict[str, np.ndarray]], dict[str, float]]`: takes, per group key, weights aligned with `groups[key]`.
  - `frw_weights(sizes: dict[str, int], rng: np.random.Generator) -> dict[str, np.ndarray]` (D5, sorted keys).
  - `frw_bootstrap(groups: dict[str, np.ndarray], stat: WStat, n_boot: int = 2000, *, seed: int) -> pl.DataFrame`: `rep` plus the stat's keys, sorted by `rep`, replicate r from child r.
  - `count_weights(groups: dict[str, np.ndarray], draw: dict[str, np.ndarray]) -> dict[str, np.ndarray]`: per group, how often each position was drawn.
  - `endpoint_mc_se(values: np.ndarray, level: float, *, n_resample: int = 1000, seed: int) -> tuple[float, float]` (D4).
  - `@dataclass(frozen=True) class Agreement` with `column`, `level`, `frozen_lo`, `frozen_hi`, `frw_lo`, `frw_hi`, `tol_lo`, `tol_hi`, `ok: bool`; `agreement(column: str, frozen: np.ndarray, frw: np.ndarray, level: float, *, k: float = 3.0, seed: int) -> Agreement`. Both draw arrays drop NaN first.
- Produces, `frw_stat.py`, each returning the frozen statistic's keys with the same meanings (no `fingerprint`), plus `linalg_<x>` = 1.0 when the failure was a `LinAlgError`:
  - `frw_arm_stat(frame: pl.DataFrame, y: np.ndarray, arms: Sequence[str] = ARMS_BOOT, *, with_benchmark: bool = False) -> WStat` (keys of `realdata.arm_stat`; `bench_adj` by `weighted_lstsq` on [phi, a] among the NSW men).
  - `frw_placebo_stat(frame) -> WStat` (`delta_p`, `exp_p`, `fail_A2`), `frw_pretrend_stat(frame) -> WStat` (`pretrend`, `fail_pretrend`), `frw_a2_a6_stat(frame, basis, basis_d, y, re75) -> WStat` (keys of `sampledef.a2_a6_stat`).
  - Each fit catches `sampledef.FAILURES` on its own: NaN in its keys, `fail_<x> = 1.0`, the others untouched.

- [x] **Step 1: Write the failing tests.** Fixture: a synthetic `retained_frame`-shaped frame with every column `phi(CONFIG.phi_terms)` and `PRETREND_TERMS` need, 40 treated, 50 control and 300 comparison men, `y` positive.

```python
def test_frw_weights_have_mean_one_in_each_group():
  w = frw_weights({'treated': 7, 'control': 50, 'comparison': 300}, np.random.default_rng(1))
  assert all(v.mean() == pytest.approx(1.0) and (v > 0).all() for v in w.values())

def test_frw_bootstrap_is_reproducible_and_order_free():
  assert_frame_equal(frw_bootstrap(groups, stat, 5, seed=3), frw_bootstrap(groups, stat, 5, seed=3))
  # replicate 2 is the same whether 3 or 5 replicates are drawn
  assert frw_bootstrap(groups, stat, 5, seed=3).row(2) == frw_bootstrap(groups, stat, 3, seed=3).row(2)

def test_unit_weights_reproduce_arm_stat():
  new = frw_arm_stat(frame, y, with_benchmark=True)(ones)
  old = realdata.arm_stat(frame, y, with_benchmark=True)(groups)
  assert all(new[k] == pytest.approx(old[k], abs=1e-10) for k in old if k != 'fingerprint')

def test_count_weights_reproduce_one_stratified_replicate():
  draw = first_draw(groups, seed=20261209)  # the draw stratified_bootstrap makes for rep 0
  new = frw_arm_stat(frame, y, with_benchmark=True)(count_weights(groups, draw))
  assert all(new[k] == pytest.approx(old_on(draw)[k], abs=1e-8) for k in new if not k.startswith('linalg'))

def test_stat_counts_a_singular_a1_fit():
  # a comparison-only constant column makes A1's normal matrix singular
  out = frw_arm_stat(singular_frame, y)(ones)
  assert out['fail_A1'] == 1.0 and out['linalg_A1'] == 1.0 and math.isnan(out['att_A1']) and out['fail_A0'] == 0.0

def test_agreement_accepts_two_draws_of_one_law_and_rejects_a_shift():
  a, b = rng.normal(size=2000), rng.normal(size=2000)
  assert agreement('x', a, b, 0.95, seed=20261218).ok
  assert not agreement('x', a, b + 1.0, 0.95, seed=20261218).ok
```

The same unit-weight and count-weight tests run for `frw_placebo_stat`, `frw_pretrend_stat` and `frw_a2_a6_stat`.
- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_frw.py tests/test_frw_stat.py -v`. Expected: FAIL with `ModuleNotFoundError`.
- [x] **Step 3: Implement the interfaces above.** Build `singular_frame` so that the singularity is real in `np.linalg.solve`, not only near-singular.
- [x] **Step 4: Run the tests to see them pass.** Run: `uv run pytest tests/test_frw.py tests/test_frw_stat.py -v && uv run ruff check src tests && uv run ruff format --check .`. Expected: PASS.
- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/frw.py src/nsw_causal/frw_stat.py tests/test_frw.py tests/test_frw_stat.py
git commit -m "feat(frw): add the fractional-random-weight resampler and weighted statistics"
```

### Task 4: The FRW rerun on five regions (R18)

**Files:**
- Modify: `reports/nsw/DEVIATIONS.md` (one row)
- Create: `scripts/nsw_frw.py`; `reports/nsw/results/frw.md`, `reports/nsw/results/boot_frw_<region>.parquet` for R, R_psid, R_L, R_P and R_P_psid, and `reports/nsw/results/boot_frozen_R_P.parquet`, `boot_frozen_R_P_psid.parquet` (written by the script)
- Test: `tests/test_frw_run.py` (loads this script and `scripts/nsw_lower_bound.py` by `importlib`)

**Interfaces:**
- Consumes: Task 3; `region_frames.REGIONS`, `region_frames.covariate_frame`, `region_frames.read_lalonde_outcomes`, `realdata.outcome_vector`, `realdata.summarize_boot`, `nsw.load_outcomes`, `nsw.log_access`.
- Produces: `R_P_PSID = dataclasses.replace(REGIONS['R_psid'], name='R_P,psid', region_file='region_placebo_psid.parquet', region_sha256='dc2b6cc92aa8f7991317b02c4d8f9ca53ae33bfe60449d8a2fe1802de80270d2', stored_boot='', sizes={'treated': 71, 'control': 79, 'comparison': 1051})` (`psid.md:13`, `:14`).
- Produces: `RUNS`: R and R_psid → `frw_arm_stat(..., with_benchmark=True)` with all of `ARMS_BOOT`; R_L → `frw_a2_a6_stat`; R_P and R_P,psid → `frw_placebo_stat` merged with `frw_pretrend_stat`. `load_frw(region: str) -> pl.DataFrame` (the written parquet). `load_points(region: str) -> tuple[dict[str, float], dict[str, float]]`: the parquet metadata keys `point` (the FRW stat at unit weights) and `frozen_point` (the frozen statistic on the full groups), both computed during the run. The frozen steps' parquets carry no point metadata, so this is where the run records them. `agreements() -> list[Agreement]` (D4, from the committed parquets only).
- Produces: `boot_frozen_R_P.parquet` and `boot_frozen_R_P_psid.parquet`: the frozen stratified replicates of the statistics with no stored replicates (the pre-trend on R_P; the placebo and the pre-trend on R_P,psid), regenerated on covariates by the script, so no test reruns a bootstrap.
- No test calls an outcome loader: each call writes an `ACCESS_LOG.md` row.
- Produces: `frozen_draws(region: str) -> pl.DataFrame`: the stored parquet (`boot_r_cps_step6`, `boot_r_psid`, `boot_r_lalonde`, and `placebo_boot` for R_P's `delta_p`, `exp_p`), joined by `rep` with `boot_frozen_<region>.parquet` where it exists. The script makes those files once by rerunning the frozen stratified bootstrap on covariates (seed 20261209), asserted against `pretrend.md:20`, `psid.md:155`, `psid.md:156` and `psid.md:176` at the printed digits.
- Produces: `main()`. Three outcome loads, in this order: `nsw.load_outcomes(('treated', 'control', 'cps'), PURPOSE)` (R, R_L's CPS rows), `nsw.load_outcomes(('treated', 'control', 'psid'), PURPOSE)` (R_psid), and `read_lalonde_outcomes()` preceded by `nsw.log_access(REPO_ROOT, ('lalonde treated', 'lalonde control'), PURPOSE, 'granted')`, with `PURPOSE = 'post-G5 exploratory fractional-random-weight bootstrap (R18)'`. R_P and R_P,psid load no outcome.

- [x] **Step 1: Write the failing tests** (they read the committed outputs of Step 5).

```python
def test_r_p_psid_placebo_has_no_verdict():
  row = section(read('frw.md'), 'R_P,psid').placebo_row
  assert 'withheld (R4)' in row
  assert not any(label in row for label in ('pass', 'inconclusive', 'material discrepancy', 'detected difference'))

def test_agreement_table_matches_the_rule():
  # the printed table is what D4 gives on the committed draws; pass or fail is a finding (D7)
  assert agreement_rows(read('frw.md')) == [(a.column, a.level, a.ok) for a in script.agreements()]

def test_frw_points_are_the_frozen_points():
  for region in script.RUNS:
    point, frozen = script.load_points(region)
    assert point == pytest.approx(frozen, abs=1e-10)

def test_frozen_points_match_the_record():
  # bench and b_A2 on R and R_psid against `nsw_lower_bound.SAMPLES`, within half a printed unit
  for sample in lower_bound_script.SAMPLES:
    _, frozen = script.load_points(sample.region)
    assert abs(1000 * frozen['bench'] - sample.bench.value) <= sample.bench.half_unit
    assert abs(1000 * frozen['b_A2'] - sample.b_a2.value) <= sample.b_a2.half_unit

def test_r_p_psid_sizes():
  sizes = {k: v.size for k, v in bootstrap_groups(covariate_frame(script.R_P_PSID)).items()}
  assert sizes == script.R_P_PSID.sizes
```

- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_frw_run.py -v`. Expected: FAIL (the script does not exist).
- [x] **Step 3: Add the DEVIATIONS row and commit it before any load.** Dated the run day: change (all frozen bootstrap arms, the benchmark and `bench_adj` on R and R_psid, A2, A6 and the benchmark on R_L, the placebo and the pre-trend contrast on R_P and R_P,psid, rerun with FRW weights, D1 and D5), files, timing (after G5, all outcomes open), the three loads (one load serves several statistics), the agreement rule of D4 stated in full with its 88 checks and D7's handling of a failed row, that the R_P,psid placebo gets an interval and its verdict stays withheld (R4), that a `LinAlgError` counts as a failed replicate while `simrun.ARM_FAILURES` stays unchanged, and the label *exploratory*. Commit: `docs(deviations): log the FRW rerun before its outcome loads`.
- [x] **Step 4: Implement `scripts/nsw_frw.py`.** Record the `ACCESS_LOG.md` bytes and the SHA-256 of every `data/processed/nsw/*.parquet` before any load. Per region: `covariate_frame`, outcomes by `outcome_vector` (R_L rows as `scripts/nsw_new_estimates.py` builds them), then `frw_bootstrap(groups, stat, 2000, seed=20261217)`. Point values from the stat at unit weights. Before anything is written, assert:
  1. At unit weights, every key equals the frozen statistic on the full groups (`realdata.arm_stat`, `placebo_stat`, `pretrend_stat`, `sampledef.a2_a6_stat`), within 1e-10.
  2. On R, replicates 0 to 9 of the frozen scheme are regenerated (`stratified_bootstrap` with seed 20261209 and a stat that records the draw); each draw's `realdata._fingerprint` equals the stored `fingerprint`; the FRW stat at `count_weights` of that draw equals the stored `att_<arm>`, `b_<arm>`, `bench` and `bench_adj` within 1e-8, except `att_A3` and `b_A3`, which are compared within 1e-6 (D8); A3's `dropped` list must also equal the stored one on each of the ten draws. On R_P the same for `delta_p` against `placebo_boot.parquet`. If an arm misses its tolerance, print the largest difference per arm and stop; do not loosen the tolerance without Lowell.
  3. `frozen_draws` reproduces the four hand-checked rows at their printed digits.
  4. The old access log is a byte prefix of the new one, with exactly the three new `granted` rows above.
  5. Every `data/processed/nsw/*.parquet` has the same SHA-256 as before.

  Then compute D4's agreement on R (every `att_`, `b_`, `bench`, `bench_adj`), R_P (`delta_p`, `exp_p`, `pretrend`) and R_L (`att_A2`, `att_A6`, `b_A2`, `b_A6`, `bench`), at 0.90 and 0.95. Write the five parquets (points as JSON in the metadata, as Stage 3 did) and `frw.md`: a header (command, git SHA, packages, raw and region digests, the three loads, D4 and D5 in words, Task 1's citation of Xu et al., *exploratory*); per region a table with the frozen point, the frozen 90% and 95% intervals and failed count beside the FRW intervals, failed count, `linalg_` count and, for A3, the mean of `a3_dropped`; the agreement table; the R_P,psid placebo and pre-trend rows with "withheld (R4)"; a line stating whether any A1 fit raised `LinAlgError` under either scheme. Dollars in the tables.
- [x] **Step 5: Run the script.** Run: `uv run python scripts/nsw_frw.py`. Expected: the five asserts pass and the files are written. If an assert fails, stop and report; do not tune. If an agreement row fails, the file records it as a finding (D7); report it to Lowell with the task report.
- [x] **Step 6: Run the tests.** Run: `uv run pytest tests/test_frw_run.py -v`. Expected: PASS.
- [x] **Step 7: Commit**

```bash
git add scripts/nsw_frw.py tests/test_frw_run.py reports/nsw/results/frw.md reports/nsw/results/boot_frw_*.parquet reports/nsw/results/boot_frozen_*.parquet reports/nsw/ACCESS_LOG.md
git commit -m "feat(frw): rerun the frozen statistics with fractional random weights"
```

### Task 5: Sharp bounds

**Files:**
- Create: `src/nsw_causal/sharp.py`
- Test: `tests/test_sharp.py`

**Interfaces:**
- Consumes: Task 1's Dorn and Guo entry (form, quantile model, tie rule); `sensitivity.msm_bounds`, `sensitivity.MsmReplicates`, `sensitivity.collect_replicates`, `sensitivity._smallest_lambda`, `sensitivity.MIN_REPLICATES`, `bootstrap.stratified_bootstrap`, `realdata.bootstrap_groups`, `basis.phi`, `design.CONFIG`, `lower_bound.BoundTest`.
- Produces:
  - `linear_quantile(x: np.ndarray, y: np.ndarray, tau: float, count: np.ndarray | None = None) -> np.ndarray`: coefficients of linear quantile regression, an exact LP solved by `scipy.optimize.linprog(method='highs')`; `count` weights the check loss, so a replicate fits on its unique rows.
  - `sharp_bounds(odds: np.ndarray, y: np.ndarray, q_minus: np.ndarray, q_plus: np.ndarray, lam: float) -> tuple[float, float]`: the control-side linear program of Dorn and Guo's eq. (33) (Task 1, Step 2), solved with HiGHS and clipped into `msm_bounds(odds, y, lam)` so that the sharp interval nests exactly. At `lam == 1.0` it returns `msm_bounds(odds, y, 1.0)` exactly, and the callers fit no quantile model.
  - `sharp_point_bounds(odds, basis_k, y_k, lam) -> tuple[float, float]`: fits the two quantile models on the comparison men (Task 1's model, default `basis_k = phi(CONFIG.phi_terms)` rows) and calls `sharp_bounds`.
  - `@dataclass(frozen=True) class SharpReplicates`: `reps: MsmReplicates`, `rows: list[np.ndarray]` (the drawn comparison positions of each kept replicate), `basis: np.ndarray`. `collect_sharp_replicates(frame, y, seed, n_boot=2000) -> SharpReplicates`: the draws of `collect_replicates`, asserting equal odds.
  - `sharp_ci_lambda(sreps, lam, alpha=0.05, *, workers: int = 1) -> tuple[float, float]`; `sharp_lambda_star(sreps, low: float, high: float, alpha=0.05, tol=1e-3, *, workers=1) -> float`; `sharp_lambda_b(odds, basis_k, y_c, ybar_c, tol=1e-3, cap=96.0) -> float | None`; `sharp_bound_test(odds, basis_k, y_c, ybar_c, sreps, ybar_c_reps, lam, alpha=0.05) -> BoundTest`; `sharp_lower_bound(...) -> float | None` (`_smallest_lambda` over `sharp_bound_test`).

- [x] **Step 1: Write the failing tests.**

```python
def test_sharp_equals_frozen_at_lambda_one():
  assert sharp_bounds(o, y, qm, qp, 1.0) == msm_bounds(o, y, 1.0)

@pytest.mark.parametrize('lam', [1.25, 1.5, 2.0, 3.0])
def test_sharp_lies_inside_frozen(lam):
  lo, hi = sharp_point_bounds(o, xk, y, lam)
  flo, fhi = msm_bounds(o, y, lam)
  assert flo - 1e-12 <= lo <= hi <= fhi + 1e-12

def test_sharp_equals_frozen_when_y_is_independent_of_x():
  # y ~ Uniform(0, 1), constant odds, intercept-only quantile model, n = 20000: upper bound 2/3 at Lambda = 2
  assert sharp_point_bounds(ones, xk1, y, 2.0)[1] == pytest.approx(2 / 3, abs=0.01)

def test_sharp_is_narrower_when_y_depends_on_x():
  assert width(sharp_point_bounds(o, xk, y_dep, 2.0)) < 0.8 * width(msm_bounds(o, y_dep, 2.0))

def test_sharp_lower_moves_with_a_mass_at_zero():
  lo, _ = sharp_point_bounds(o, xk, y_30pct_zeros, 2.0)
  assert msm_bounds(o, y_30pct_zeros, 2.0)[0] - 1e-12 <= lo < msm_bounds(o, y_30pct_zeros, 1.0)[0] - 1e-3

def test_linear_quantile_weighted_rows_equal_duplicated_rows():
  assert linear_quantile(x, y, 0.7, count) == pytest.approx(linear_quantile(np.repeat(x, count, 0), np.repeat(y, count), 0.7), abs=1e-8)

def test_ci_does_not_depend_on_worker_count():
  assert sharp_ci_lambda(sreps, 1.5, workers=1) == sharp_ci_lambda(sreps, 1.5, workers=2)
```

- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_sharp.py -v`. Expected: FAIL with `ModuleNotFoundError`.
- [x] **Step 3: Implement the interfaces above.** `sharp_ci_lambda` maps replicates over a `ProcessPoolExecutor` in replicate order and needs only the upper quantile model for the lower end and the lower model for the upper end. If `linear_quantile` ties are degenerate (several LP optima), take HiGHS's answer as is and say so in the docstring.
> Deviation: `sharp.py` solves every LP through a shared `_highs` helper. The first solve runs with presolve off, and a solve that is not optimal retries once with presolve on. The Task 6 preflight found HiGHS status 15 on replicates 1593, 338 and 1759 of R at Λ = 1.5 (fix round 3, af38ac2). Fix round 4 added the status 2 and 3 cases (20ca59d). `ruff format` rewraps plan tests 3, 5 and 6 with no assert changed.
- [x] **Step 4: Run the tests to see them pass.** Run: `uv run pytest tests/test_sharp.py -v && uv run ruff check src tests && uv run ruff format --check .`. Expected: PASS.
- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/sharp.py tests/test_sharp.py
git commit -m "feat(sensitivity): add the Dorn and Guo sharp bounds"
```

### Task 6: Sharp bounds on R and R_psid (R19)

**Files:**
- Modify: `reports/nsw/DEVIATIONS.md` (one row)
- Create: `scripts/nsw_sharp_bounds.py`; `reports/nsw/results/sharp_bounds.md` (written by the script)
- Test: `tests/test_sharp_run.py` (loads the script by `importlib`)

**Interfaces:**
- Consumes: Task 5; `scripts/nsw_lower_bound.py` by `importlib`, read-only: `SAMPLES` (regions, digests, sizes, step files and the printed `ybar_c`, `lambda_star`, `lambda_b` with their sources); `lower_bound.bound_test`, `lower_bound.kept_reps`, `sensitivity.ci_lambda`, `sensitivity.lambda_b`.
- Produces: `grid_rows(region: str) -> dict[float, GridRow]` and `result(region: str) -> SharpResult`, parsed from the committed `sharp_bounds.md`. `GridRow` has `frozen` and `sharp`, each with `nu_minus`, `nu_plus`, `ci_lo`, `ci_hi`; `SharpResult` has `lambda_star`, `sharp_lambda_star`, `lambda_b`, `sharp_lambda_b`, `bound`, `sharp_bound`.
- Produces: `main()`. Two outcome loads, `treated, cps` and `treated, psid`, with `PURPOSE = 'post-G5 exploratory sharp bounds (R19)'`. No control outcome: the control mean of each replicate is the `ybar_c` column of the stored step file, and the point is the printed `ybar_c`, as `nsw_lower_bound.py` does.

- [x] **Step 1: Write the failing tests** (they read the committed `sharp_bounds.md`).

```python
def test_sharp_at_one_equals_frozen_and_nests_above():
  for region in ('R', 'R_psid'):
    rows = script.grid_rows(region)
    assert rows[1.0].sharp == rows[1.0].frozen
    assert all(r.frozen.ci_lo <= r.sharp.ci_lo <= r.sharp.ci_hi <= r.frozen.ci_hi for lam, r in rows.items() if lam > 1)

def test_values_fixed_by_lambda_one():
  assert script.result('R_psid').sharp_lambda_star == 1.0
  assert script.result('R').sharp_bound == script.result('R_psid').sharp_bound == 1.0
```

- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_sharp_run.py -v`. Expected: FAIL.
- [x] **Step 3: Add the DEVIATIONS row and commit it before any load.** Change (R19 on R and R_psid, the frozen stratified replicates, the quantile model refit per replicate, D2), the two loads, the Λ\* bracket of D6 as a departure from plan G7, and *exploratory*. Commit: `docs(deviations): log the sharp bounds before their outcome loads`.
- [x] **Step 4: Implement and run `scripts/nsw_sharp_bounds.py`.** Run it in the background: `uv run python scripts/nsw_sharp_bounds.py` (`workers` = the CPU count; expect about an hour on R). Before anything is written, assert:
  1. `collect_sharp_replicates` reproduces the stored `att_A2` of the step file per kept replicate within 1e-10, with the same failed set (3 on R_psid).
  2. The frozen `ci_lambda`, Λ\* and Λ_b recomputed here equal the printed values of `SAMPLES` at their printed digits.
  3. At Λ = 1 the sharp point bounds and interval equal the frozen ones exactly; at each grid Λ above 1 the sharp point bounds and the sharp interval lie inside the frozen ones (the Verification bullet).
  4. The R8 bound under the sharp bounds: `sharp_bound_test` at Λ = 1 equals `bound_test` at Λ = 1, which accepts, so the bound is 1 on both regions (D6).
  5. Sharp Λ\* on R: `low` = the frozen Λ\*, `high` = the first grid Λ whose sharp interval holds 0; if none up to 3 does, `high` doubles from 3 up to 96 as plan G7 does. After bisection, at 10 evenly spaced Λ in [`low`, Λ\* − 0.001] the sharp interval excludes 0. Sharp Λ\* on R_psid is 1. Sharp Λ_b on each region gets the same check on its point bounds at 10 evenly spaced Λ in [1, Λ_b − 0.001]: none brackets ȳ_c.
  6. Two new `granted` rows; processed digests unchanged.

  Write `sharp_bounds.md`: header (command, SHA, packages, digests, loads, Task 1 citation of Dorn and Guo and its correction, D2, D6, *exploratory*); per region the grid table with frozen and sharp ν⁻, ν⁺ and CI_Λ side by side; Λ\*, Λ_b and the R8 bound under both; and the plain statement that the R8 bound and the R_psid Λ\* are 1 under both because the test and the interval accept at Λ = 1. If a sharp bound returns a value above 1 against D6, stop and report: the deferred first-acceptance check then applies.
> Deviation: `sharp_bounds.md` does not record whether `_highs` retried any LP, and its header says so.
- [x] **Step 5: Run the tests.** Run: `uv run pytest tests/test_sharp_run.py -v`. Expected: PASS.
- [x] **Step 6: Commit**

```bash
git add scripts/nsw_sharp_bounds.py tests/test_sharp_run.py reports/nsw/results/sharp_bounds.md reports/nsw/ACCESS_LOG.md
git commit -m "feat(sensitivity): report the sharp bounds beside the frozen ones"
```

### Task 7: Block calibration of Λ (R20)

**Files:**
- Modify: `reports/nsw/DEVIATIONS.md` (one row)
- Create: `src/nsw_causal/block_calibration.py`, `scripts/nsw_block_calibration.py`; `reports/nsw/results/block_calibration.md` (written by the script)
- Test: `tests/test_block_calibration.py`

**Interfaces:**
- Consumes: `sensitivity.calibration_ratios`, `sensitivity.GRID`, `design.CONFIG`, `region_frames.REGIONS`, `region_frames.covariate_frame`; the sharp Λ\* on R from `sharp_bounds.md`, transcribed with its line.
- Produces: `BLOCKS: dict[str, tuple[str, ...]]` (D3, in that order); `block_ratios(frame: pl.DataFrame, block: str) -> np.ndarray` = `calibration_ratios(frame, CONFIG.phi_terms, reduced)` with the block's terms dropped; `block_summary(r: np.ndarray, lambdas: Sequence[float]) -> dict[str, float]` with keys `q05`, `q25`, `q50`, `q75`, `q95`, `mean`, `share_<lam>` and `spread_centered` (D3).

- [x] **Step 1: Write the failing tests.**

```python
def test_re75_block_is_the_frozen_ratio():
  frame = covariate_frame(REGIONS['R'])
  assert block_ratios(frame, 're75') == pytest.approx(calibration_ratios(frame), rel=1e-12)

def test_blocks_cover_phi_once():
  assert sorted(t for terms in BLOCKS.values() for t in terms) == sorted(CONFIG.phi_terms)

def test_spread_is_one_for_a_constant_ratio():
  assert block_summary(np.full(100, 1.3), GRID)['spread_centered'] == pytest.approx(1.0)
```

- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_block_calibration.py -v`. Expected: FAIL with `ModuleNotFoundError`.
- [x] **Step 3: Implement the module.** A reduced fit that raises one of `sampledef.FAILURES` gives a row marked failed, not a crash.
- [x] **Step 4: Add the DEVIATIONS row** (R20 on R and R_psid, covariates only, no outcome load, D3, *exploratory*) and commit it before the run: `docs(deviations): log the block calibration`.
- [x] **Step 5: Implement and run `scripts/nsw_block_calibration.py`.** Run: `uv run python scripts/nsw_block_calibration.py`. Before writing, assert: the `re75` row reproduces `sensitivity.md:45`–`:65` on R and `psid.md:307`–`:316` on R_psid at the printed digits; `ACCESS_LOG.md` is unchanged. Write `block_calibration.md`: per region, one row per block with D3's columns and the share in [1/Λ\*, Λ\*] at the frozen and the sharp Λ\*; then the reading: for each block, whether Λ\* (frozen and sharp) lies below the block's `spread_centered`, stated plainly with no threshold beyond that comparison, and the R9 caveat that Λ also absorbs misspecification of the odds model. Cite Masten et al. only as Task 1 allows.
> Deviation: the script checks the whole recorded record, 11 values on R and 10 on R_psid. The plan first named `sensitivity.md:47`–`:65` and `psid.md:307`–`:311`, which missed the R mean at `:45` and the R_psid shares at `:312`–`:316`.
- [x] **Step 6: Run the tests.** Run: `uv run pytest tests/test_block_calibration.py -v`. Expected: PASS.
- [x] **Step 7: Commit**

```bash
git add src/nsw_causal/block_calibration.py scripts/nsw_block_calibration.py tests/test_block_calibration.py reports/nsw/results/block_calibration.md
git commit -m "feat(sensitivity): calibrate Lambda block by block"
```

### Task 8: Report text and verification (R18–R20)

**Files:**
- Modify: `reports/nsw/REPORT.md`, `specs/deferred_items.md`

**Interfaces:**
- Consumes: `results/frw.md`, `results/sharp_bounds.md`, `results/block_calibration.md`, Task 1's entries.

- [x] **Step 1: Add the blocks.** Each is headed "Resampling and sensitivity (added after the sign-off, *exploratory*)", sits at the end of the section it qualifies, links its results file and names the region of every number. Frozen text stays unchanged.

| REPORT section | Blocks |
|---|---|
| "The placebo" | R18 on R_P (placebo and pre-trend) |
| "The estimates" | R18 on R, with the agreement result |
| "Sensitivity analysis" | R19 and R20 on R |
| "PSID-1" | R18 on R_psid and R_P,psid (interval, failed counts, verdict withheld); R19 and R20 on R_psid |
| "LaLonde's full male sample" | R18 on R_L |

- [x] **Step 2: Update the status paragraph** (`REPORT.md:5`), "Deviations", "Commands and runs" (the three commands, seeds 20261217 and 20261218) and the access-log count: Stage 4 added on the run date, awaiting Lowell's review, five more `granted` rows. Leave the "Seeds" list of "Reproducibility" to Stage 7 (§ 5-nsw-benchmark item).
- [x] **Step 3: Close the deferred item** of § 2-nsw-benchmark-spec on `simrun.ARM_FAILURES`: `→ done <date> (plan 6, Task 4)`, naming what `frw.md` says about `LinAlgError` and that the frozen tuple is unchanged. Leave the § 4-nsw-benchmark `lower_bound` item open (D6).
> Deviation: Task 8 also appended a section `## 6-nsw-benchmark — 2026-12-09` to `specs/deferred_items.md` with two open items (the unread correction, and the wording and pointers that Stage 4 left).
- [x] **Step 4: Run the verification.**

```bash
git diff nsw-design-freeze-v1 -- reports/nsw/DESIGN_FREEZE.md reports/nsw/DESIGN_MEMO.md
(cd data/raw/nsw && shasum -a 256 -c SHA256SUMS)
git diff main --stat -- data/ notebooks/ src/nsw_causal/arms.py src/nsw_causal/sensitivity.py src/nsw_causal/lower_bound.py src/nsw_causal/realdata.py src/nsw_causal/simrun.py src/nsw_causal/region_frames.py scripts/nsw_lower_bound.py scripts/nsw_new_estimates.py
uv run pytest
uv run ruff format --check .
uv run ruff check .
```

Expected: the first and third print nothing, the digests print OK, pytest passes, ruff reports nothing. Check by `grep` that each number added to the report carries *exploratory* and a region name, that each DEVIATIONS row date is not later than its ACCESS_LOG lines, and that no added sentence gives the R_P,psid placebo a verdict label.
- [x] **Step 5: Commit**

```bash
git add reports/nsw/REPORT.md specs/deferred_items.md
git commit -m "docs(report): add the Stage 4 resampling and sensitivity results"
```

- [x] **Step 6: Stop for Lowell's sign-off (R4).** Lowell reviews the new blocks and the three results files. The roadmap stage is not ticked before his sign-off.

## Handoff to later stages

Every later stage: the results headers stamp branch SHAs (`frw.md` at 56a6abb, `sharp_bounds.md` at 20ca59d, `block_calibration.md` at e0a14b7), so a stage branch merges with a merge commit, never a rebase or a squash. Estimator code and parquets are in \$1,000s, and the results files are in dollars. Stage 4 added two seeds: 20261217 (the FRW draws) and 20261218 (the Monte Carlo SE resampling of the agreement rule). The sharp run reuses the frozen stratified replicates, seed 20261209.

As built, Stage 4 differs from the roadmap's `Produces` and `Exit` in three ways. The FRW intervals cover five regions (R, R_psid, R_L, R_P and R_P,psid), and R_P,psid gets intervals and failure counts only, with no verdict (R4). The sharp bounds are the linear program of Dorn and Guo's eq. (33), not a box-h rule (ledger ruling, final review; Lowell accepted it on 2026-12-09). The agreement checks of the exit do not all pass: 86 of the 88 D7 checks hold, and the two that fail (the 90% upper end of `bench` and of `bench_adj` on R) are reported as findings. Lowell accepted them under D7 on 2026-12-09. The exit's Λ\* reading holds: on R and R_psid both Λ\* (frozen and sharp) lie below the `spread_centered` of all 8 blocks.

- **Stage 5 (second region)** consumes Stage 2's readings and Stage 3's region code, and may reuse these Stage 4 pieces. As built: `src/nsw_causal/weighted_arms.py` (the frozen arms at any weights), `frw.py` and `frw_stat.py` (the FRW weights and the replicate statistics, equal to the frozen ones at count weights), `sharp.py` (the sharp bounds, `sharp_ci_lambda`, `sharp_lambda_star`, `sharp_lambda_b`) and `block_calibration.py` (`block_ratios`, `block_summary`), run by `scripts/nsw_frw.py`, `scripts/nsw_sharp_bounds.py` and `scripts/nsw_block_calibration.py`. Traps: every LP in `sharp.py` goes through `_highs`, which retries once with presolve on when HiGHS does not return an optimum (status 15 occurred on replicates 1593, 338 and 1759 of R at Λ = 1.5 in the Task 6 preflight), and the results do not record whether it fired. `sharp_ci_lambda` and `sharp_lambda_star` with `workers` above 1 start a spawn pool, so a calling script needs `if __name__ == '__main__':`. The sharp CI_Λ need not be monotone in Λ, so the sharp Λ\* is a bisection from the frozen Λ\* to the first accepting grid point, with a 10-point check below it. The deferred `lower_bound` first-acceptance item of `specs/deferred_items.md` § 4-nsw-benchmark is not triggered by Stage 4 (D6: the R8 bound is 1 under both bounds on R and R_psid), and it passes to Stage 5 unchanged.
- **Stage 6 (simulation)** consumes nothing from this stage as written.
- **Stage 7 (wording corrections)** consumes "the report sections added by Stages 1–6". As built: five blocks in `reports/nsw/REPORT.md`, each headed "Resampling and sensitivity (added after the sign-off, *exploratory*)" at the end of "The placebo", "The estimates", "Sensitivity analysis", "PSID-1" and "LaLonde's full male sample". Stage 4 lines also sit in the status paragraph, "Deviations", "Commands and runs" and the access-log count. The blocks state plainly that the R_psid FRW 95% lower ends of A2 and A4 lie below the frozen ones, and the two D7 findings. Stage 7 keeps both. Deferred into Stage 7, `specs/deferred_items.md` § 6-nsw-benchmark: the unread correction to Dorn and Guo (it joins the *confirm* works, and Verification line 104 cannot pass until it is read), and the wording and pointers Stage 4 left (the "Seeds" list, page one, "Limitations", the older access-log sentence, `README.md`, `BRIEF.md` and `CLAUDE.md`).
