# Stage 6: Simulation of the Whole Pipeline Implementation Plan

**Status: COMPLETE (2026-12-21)** — executed via subagent-driven-development; Lowell signed off Stage 6 (R4) and confirmed D6 on 2026-12-31; deferred items in specs/deferred_items.md

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task via subagent-driven-development (the default) — or executing-plans when your human partner chose inline execution at the handoff. Steps use checkbox (`- [ ]`) syntax for tracking.

> Roadmap: specs/nsw-benchmark-roadmap.md, Stage 6 — on plan completion, tick the
> stage and re-validate later stages against what shipped.

**Goal:** Extend the simulation so that each replication trims with BART, runs the stratified bootstrap, forms three interval types and CI_Λ, and applies the R6 verdict rules for A2 and A6 in scenarios `a`, `a_low` and `e_low`, then report the verdict-label rates and coverages in `reports/nsw/sim/stage6/TABLE.md` (all *exploratory*).

**Architecture:** Five new modules sit beside the frozen ones and import them, never edit them. `simulate_low` scales the selection index of (a) and (e) by k and splits members into a simulated experiment. `simpipe_trim` (phase 1) fits BART twice per replication and stores, per row, the count of draws with e ≥ c and the posterior mean, which rebuild `trim.retained_region` exactly for any q. `simpipe_stat` (phase 2) mirrors `realdata.arm_stat` for A2 and A6, adds per-replicate SEs and the sensitivity replicates in one pass, and turns each replication into one row per arm. `intervals` holds the studentized and BCa math. `simpipe_run` orchestrates both phases with resumable part files and spawned workers, plus the k and timing pilots; `simpipe_table` and a table script build the report.

**Tech Stack:** Python 3.13, uv, Polars 2.x, NumPy, SciPy, bartz (`mc_gbart(type='pbart')`, x64 off), pytest (+ xdist), ruff.

**Plan approved by Lowell on 2026-12-14** (plan review, D2–D5).

**Spec:** `specs/nsw-benchmark-stage6-simulation.md` (approved by Lowell 2026-12-14), which designs R24 of `specs/nsw-benchmark.md`. Roadmap: `specs/nsw-benchmark-roadmap.md`, Stage 6. Inputs: `specs/plans/completed/4-nsw-benchmark.md`, "Handoff to later stages" (the R6 readings and their `ValueError` cases, folded into Task 4); plans 5 and 6 hand Stage 6 nothing; plan 7's handoff gives the cost of a frozen-settings BART fit (about 106 s on CPS-SSA-1, *estimate*), which the timing pilot measures again, and its stability rule (`scripts/nsw_odds_region.py`, `stability_doubles`). Plan 6's `sampledef.FAILURES` is not reused: the spec fixes this stage's own failure tuple.

## Outline

1. Draw the two low-overlap scenarios and each replication's simulated experiment  (Tasks 1)
   Check: with k = 1 the new draws equal the frozen (a) and (e) draws exactly, for the same seed.
   Needs you: none
2. The interval math: studentized and bias-corrected (BCa) intervals  (Tasks 2)
   Check: the BCa interval equals SciPy's on a one-sample mean; the studentized interval leans the right way on a skewed case.
   Needs you: none
3. Phase 1: trimming each replication with BART, stored so that any q can be rebuilt  (Tasks 3)
   Check: the rebuilt region equals the frozen trimming rule's region at q = 0.25, 0.5 and 0.75.
   Needs you: none
4. Phase 2: the pipeline on each region (bootstrap, intervals, verdicts, CI_Λ)  (Tasks 4)
   Check: the arm, benchmark and bias draws equal the real pipeline's on the same draw; verdicts on hand-made intervals equal the frozen tests' labels.
   Needs you: none
5. The runner, the pilots and the table builder  (Tasks 5-7)
   Check: an interrupted and resumed run gives the same rows as one run; a failed replication never counts as a miss.
   Needs you: none
6. The spec amendment, the DEVIATIONS row, the pilots and your review of k and the settings  (Tasks 8-9)
   Check: the row is committed before any pilot; the pilot shows k, its search, the median ESS near 156.2, and projected hours within one day per scenario.
   Needs you: approve k, the BART settings, B and the replication counts (hard stop)
7. Phase 1 and phase 2 runs, then the table and the report section  (Tasks 10-12)
   Check: the table reports every spec Goal with Monte Carlo SEs and labels; no frozen simulation file and no access-log line changes.
   Needs you: sign-off before Stage 7 (R4)

**Scope:** in: scenarios `a`, `a_low`, `e_low`; arms A2 and A6; percentile, studentized and BCa intervals; R6 verdicts and readings; CI_Λ coverage; the q grid in `a_low`; the `REPORT.md` section. · out: frozen code and the seven frozen result files; A0, A1, A3, A4, A5 verdicts; the placebo and the A6 pre-trend gate; redrawing the region inside the bootstrap; `README.md` and `BRIEF.md` pointers (Stage 7, open item 15); opening a PR (Lowell's instruction, 2026-12-14).

## Open for plan review

1. **Labels BART sees.** Default: every simulated member is labeled treated and every non-member CPS, with one row number per covariate row. The region then depends only on the data draw and the BART seed, never on the split, as D2 requires. Other choice: label members by the split, which makes the fit's row order depend on the split. Task 3.
2. **Seed slots.** Default: replication r is child r of the stage seed 20261219. Its slots are data 0 (the frozen slot), split 1, the two BART fits 2 and 3, and the bootstrap 4. The pilots use children 1000 to 1049, apart from the main run. Task 1.
3. **Stability check when a region is empty.** Default: when either fit leaves no NSW man or no comparison man at q = 0.5, nothing is doubled. The shares are still stored, and phase 2 records a failed replication at every q. Other choice: double first. Task 3.
4. **Phase 1 storage.** Default: per row, the count of draws at or above c and the posterior mean, for both fits. The data draw is rebuilt from its seed. The phase 1 files (several hundred MB per scenario) stay out of git, and a SHA-256 manifest of them is committed. The phase 2 file is committed. Task 5.
5. **A region with no treated man or no experimental control.** Default: a failed replication with its own reason, counted beside the empty-region failures. Other choice: the spec's literal rule, where any other error stops the run. Task 4.
6. **G10 in the simulation.** Default: the frozen rule scaled to B. A verdict is withheld when an arm fails in more than 1% of the replicates (more than 9 of 999), and "withheld" is reported as its own outcome with its own rate. Other choice: never withhold. Task 4.
7. **The correct label.** Default: the Monte Carlo bias is the mean of estimate minus τ_R over the replications that did not fail. It counts as zero when its size is below twice its Monte Carlo SE. Zero bias: "agrees" alone is correct. A nonzero bias inside the margin: "inconsistent" with "agrees" is correct. A bias outside the margin: "inconsistent" alone is correct. At the sign-preserving margin the margin is each replication's own. Task 7.
8. **Rates per verdict outcome.** Default: one rate for each of the four outcomes (agrees, inconsistent, both, inconclusive) plus "withheld", not one rate per label. Task 7.
9. **The bias SE and influence values.** Default: the treated mean cancels in A2's bias, so its SE comes from the controls and the comparison men. A6's bias also carries the treated men's 1975 earnings. The weights count as known, as in the frozen arms. Task 4.
10. **A BCa interval that cannot form.** Default: when every bootstrap draw lies on one side of the point, that interval is "not formed". It is counted apart from both misses and failures. Task 2.
11. **The k pilot.** Default: k is tuned on `a_low` only. The grid is 0.5, 0.75, 1, 1.5, 2, 3 and 4, then up to 6 bisection steps on log k. Each k gets 50 replications and one BART fit, and the winner is the k in the band whose median is nearest 156.2. The pilot shows `e_low`'s ESS and A2 and A6 biases at each k. Task 6.
12. **Candidate BART settings for the timing pilot.** Default: 250, 500 and 1,000 kept draws and burn-in per chain, with 2 chains. The heaviest setting that fits the budget wins. Task 6.
13. **Where the CI_Λ pass rule is read.** Default: `a_low` at q = 0.5. The other q values are shown as descriptive. Task 7.
14. **The bootstrap seed across q.** Default: one bootstrap slot for every q of a replication. Task 4.
15. **Pointers in `README.md` and `BRIEF.md`.** Default: deferred to Stage 7, as Stages 2 to 5 did. Task 12. → item: 8-nsw-benchmark-stage6-simulation — 2026-12-21
16. **Module names.** Default: one module for the draws, one for the interval math, one each for phase 1, phase 2, the runner and the table, plus a run script and a table script, as the frozen simulation splits draws, runner and table. The names are in the task bodies. Tasks 1-7.

## Global Constraints

- R1: `src/nsw_causal/simrun.py`, `simulate.py`, `trim.py`, `arms.py`, `bootstrap.py`, `verdicts.py`, `readings.py`, `sensitivity.py` and `realdata.py` are imported, never edited. No file under `reports/nsw/sim/` outside `stage6/` changes.
- No outcome is read. Covariates come from `nsw.load_covariates(('treated', 'control', 'cps'))` (16,437 rows). `reports/nsw/ACCESS_LOG.md` gains no line.
- The DEVIATIONS row ("After G5") is committed before the pilots run (Task 8). Its settings are filled in place before phase 1 (Task 10). It carries the CI_Λ pass rule before phase 2.
- Root seed 20261219, 1,000 replications per scenario, B = 999 (cuts only as the spec's order allows, each recorded).
- Units are \$1,000s. δ = 3.4 (`verdicts.DELTA`), net margin 1.35 (`readings.DELTA_NET`), c = 0.9 (`odds_region.FROZEN_CUT['cps']`), q = 0.5 for the stability rule. More than 5 NSW men changing status doubles ndpost and nskip once (`DESIGN_FREEZE.md` line 211).
- k target: median Kish ESS of A2's odds weights over the retained comparison men, 156.2, band 140 to 175. Real R counts for context: treated 154, control 204, comparison 3,979. A k is rejected when more than 5% of its pilot replications fail to trim.
- The failure tuple is `simrun.ARM_FAILURES + (trim.OverlapError, numpy.linalg.LinAlgError, simpipe_stat.EmptyGroupError)`. Any other error stops the run. A failed bootstrap replicate is NaN.
- bartz refuses `jax_enable_x64`: nothing turns it on. Workers are spawned processes with the thread variables of `scripts/nsw_sim.py` set before imports.
- CI (`.github/workflows/ci.yml`, required check on main): the default suite must pass on a 4-core Linux runner within 30 minutes. Every test that fits real BART or runs more than a few replications is marked `slow`. Pilots and runs live in scripts, never in tests. `uv.lock` stays in sync.
- Labels: every figure in `TABLE.md` and the report is *estimate*, *simulated truth* or *assumption*, and every result is *exploratory*.
- No PR until Lowell says so (2026-12-14).
- Style: ruff, two-space indentation, single quotes, line length 100, Polars method-style expressions; sort explicitly after joins and `group_by`.

## Review Focus

1. **A rebuilt region that differs from the fit's own region.** The stored count and mean give the same kept men and reasons as `trim.retained_region`, ties at c and at the comparison floor included. Pinned in Task 3 (`test_region_from_shares_equals_retained_region`).
2. **A resumed run that skips or repeats a replication.** Interrupted after one chunk and resumed, phase 1 and phase 2 give the same rows as one run. Pinned in Task 5 (`test_phase1_resume_matches_one_run`, `test_phase2_resume_matches_one_run`).
3. **A failed replication counted as a miss, or the reverse.** Coverage and rates use only the replications that did not fail. An interval that formed and missed is a miss. Pinned in Task 7 (`test_failure_is_not_a_miss`).
4. **An empty arm group inside a non-empty region.** A region with no retained treated man or no control is a failed replication with its own reason, not a crash. Pinned in Task 4 (`test_empty_control_group_is_a_failure`).
5. **x64 turned on in a BART process.** Importing the runner leaves `jax_enable_x64` off. Pinned in Task 5 (`test_runner_import_leaves_x64_off`).

## Decisions

- **D1** (Lowell, chat during planning, 2026-12-14; word given 2026-12-17): no PR until Lowell says so. Lowell asked for the PR that carries this plan on 2026-12-14. On 2026-12-17 he told the session to push and open the PR after the whole-plan review. His Stage 6 sign-off (R4) stays open and the PR text says so. Applied in: Global Constraints, Task 12.
- **D2** (Lowell, plan review, 2026-12-14): a region with no retained treated man or no experimental control is a failed replication with its own reason (open item 5). This adds `EmptyGroupError` to the spec's failure tuple. Applied in: Global Constraints, Task 4, Task 8 (spec amendment).
- **D3** (Lowell, plan review, 2026-12-14): G10 applies scaled to 1% of B (withheld above 9 of 999), with "withheld" as its own outcome (open item 6). Applied in: Task 4, Task 7.
- **D4** (Lowell, plan review, 2026-12-14): a Monte Carlo bias counts as zero when its size is below twice its Monte Carlo SE (open item 7). Applied in: Task 7.
- **D5** (Lowell, plan review, 2026-12-14): phase 1 files stay out of git, with a committed SHA-256 manifest checked before phase 2 (open item 4). Applied in: Task 5, Tasks 10-11.
- **D6** (Lowell delegated the Task 9 Step 5 review on 2026-12-17: "if any questions arise, answer with your recommended answer"; answered by Claude; Lowell confirmed on 2026-12-31): k = 1.5, BART at the freeze setting ndpost = nskip = 2000 and 4 chains, B = 999, and 1,000 replications for every scenario and q. The k pilot at the freeze setting (`pilot_k_freeze.md`) gave a median ESS of 165.8 at k = 1.5, in the band 140 to 175, with no failed trim. The timing at the freeze setting (`timing_freeze.md`) projects 11.7 h for `a` and `e_low` and 13.7 h for `a_low`, all under the 24-hour budget, so no cut applies. Applied in: Task 10.

---

### Task 1: Scaled draws and the simulated experiment

**Files:**
- Create: `src/nsw_causal/simulate_low.py`
- Modify: `tests/conftest.py`, `tests/test_simulate.py` (the `frame3000` fixture moves)
- Test: `tests/test_simulate_low.py`

**Interfaces:**
- Consumes: `simulate._phi`, `_gamma_index`, `_members`, `_linear_y0`, `_sim_data`, `U_LOGIT`, `U_OUTCOME`, `SimData`; `simrun.COVARIATES`, `simrun._sub_seed`, `simrun._int_seed`, `simrun._DATA`.
- Produces:
  - `ROOT_SEED = 20261219`, `N_REP = 1000`, `PILOT_FIRST_CHILD = 1000`
  - `DATA_SLOT = simrun._DATA` (0), `SPLIT_SLOT = 1`, `BART_SLOTS = (2, 3)`, `BOOT_SLOT = 4`
  - `P_TREATED = 185 / 445`
  - `SCENARIO_BASE: dict[str, str] = {'a': 'a', 'a_low': 'a', 'e_low': 'e'}`
  - `K_LOW: float | None = None` (set in Task 10)
  - `scenario_k(name: str, k_low: float) -> float`: 1.0 for `'a'`, else `k_low`
  - `replication_seed(root: int, rep: int) -> np.random.SeedSequence`: `SeedSequence(root, spawn_key=(rep,))`
  - `draw_scaled(frame: pl.DataFrame, rng: np.random.Generator, base: str, k: float) -> SimData`: (a) with log-odds `k * _gamma_index(x)`; (e) with log-odds `k * (_gamma_index(x) + U_LOGIT * u)`. Draw order as frozen: (a) S then noise; (e) U, then S, then noise. Intercept re-solved by `_members`.
  - `draw_replication(covariates: pl.DataFrame, name: str, k_low: float, seed: np.random.SeedSequence) -> SimData`: selects `COVARIATES`, rng from `_sub_seed(seed, DATA_SLOT)`
  - `arm_split(s: np.ndarray, seed: np.random.SeedSequence) -> np.ndarray`: bool over all rows, `rng.random(n) < P_TREATED` on the split slot, AND-ed with `s`

- [x] **Step 1: Write the failing tests**

```python
def test_replication_seed_equals_spawn():
  kids = np.random.SeedSequence(ROOT_SEED).spawn(5)
  for r in range(5):
    assert replication_seed(ROOT_SEED, r).generate_state(4).tolist() == kids[r].generate_state(4).tolist()

@pytest.mark.parametrize(('frozen', 'name'), [('a', 'a'), ('e', 'e_low')])
def test_k1_reproduces_frozen_draws(frame3000, frozen, name):
  seed = np.random.SeedSequence(20261206).spawn(3)[2]
  old, _ = simrun.draw_replicate(frozen, frame3000, seed)
  new = draw_replication(frame3000, name, 1.0, seed)
  for field in ('s', 'y0', 'y1', 'y_obs_c'):
    assert np.array_equal(getattr(old, field), getattr(new, field))
  assert old.truth == new.truth

def test_scaled_draw_keeps_445_expected_members(frame3000): ...
  # for k in (0.5, 2.0): expit(solve_intercept(k * eta) + k * eta).sum() == approx(445)
  # with eta = _gamma_index(_phi(frame)); the drawn s.sum() over 20 seeds averages within 445 +- 15

def test_larger_k_concentrates_membership(frame3000): ...
  # Kish ESS of the expected membership probabilities falls from k = 1 to k = 2

def test_arm_split_only_members_and_ratio():
  s = np.r_[np.ones(4450, bool), np.zeros(1000, bool)]
  t = arm_split(s, replication_seed(ROOT_SEED, 0))
  assert not t[~s].any()
  assert t.sum() / s.sum() == pytest.approx(185 / 445, abs=0.02)

def test_arm_split_is_reproducible_and_independent_of_data_slot():
  # same seed -> same split; the split differs from rng(_sub_seed(seed, DATA_SLOT)).random(n) < P_TREATED
```

Move the `frame3000` fixture unchanged from `tests/test_simulate.py:88` to `tests/conftest.py`, so Tasks 1 to 6 share it. `tests/test_simulate.py` must still pass.

- [x] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_simulate_low.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'nsw_causal.simulate_low'`

- [x] **Step 3: Implement `src/nsw_causal/simulate_low.py`** with the Interfaces above. No coefficient is typed by hand: every value is read from `simulate`.

- [x] **Step 4: Run the tests**

Run: `uv run pytest tests/test_simulate_low.py -q && uv run ruff check src tests && uv run ruff format --check .`
Expected: all pass

- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/simulate_low.py tests/test_simulate_low.py
git commit -m "feat(sim6): scaled (a) and (e) draws and the simulated experiment"
```

### Task 2: Studentized and BCa intervals

**Files:**
- Create: `src/nsw_causal/intervals.py`
- Test: `tests/test_intervals.py`

**Interfaces:**
- Consumes: `bootstrap.percentile_ci`
- Produces:
  - `acceleration(d: np.ndarray) -> float`: `sum(d**3) / (6 * sum(d**2) ** 1.5)`, `d` the per-unit influence contributions (influence value over group size) on the full sample
  - `studentized_ci(point: float, se: float, draws: np.ndarray, se_draws: np.ndarray, level: float) -> tuple[float, float]`: pairs with finite draw and finite positive se only; `t = (draws - point) / se_draws`; `(point - Q(t, 1 - a/2) * se, point - Q(t, a/2) * se)`, `a = 1 - level`, NumPy linear quantiles; `(nan, nan)` with fewer than 2 pairs
  - `bca_ci(point: float, draws: np.ndarray, accel: float, level: float) -> tuple[float, float]`: finite draws only; `p0 = (count(draws < point) + count(draws <= point)) / (2 B)` (SciPy's tie rule); `(nan, nan)` when `p0` is 0 or 1 or fewer than 2 draws; else `z0 = Phi^-1(p0)` and each end at quantile level `Phi(z0 + (z0 + z) / (1 - accel (z0 + z)))` for `z = Phi^-1(a/2)`, `Phi^-1(1 - a/2)`
  - `METHODS = ('pct', 'stud', 'bca')`, `LEVELS = (0.90, 0.95)`

- [x] **Step 1: Write the failing tests**

```python
def test_acceleration_equals_jackknife_for_a_mean():
  x = np.random.default_rng(1).gamma(2.0, size=40)
  loo = (x.sum() - x) / (x.size - 1)
  L = loo.mean() - loo
  jack = np.sum(L**3) / (6 * np.sum(L**2) ** 1.5)
  assert acceleration((x - x.mean()) / x.size) == pytest.approx(jack, rel=1e-12)

def test_bca_matches_scipy_on_a_mean():
  x = np.random.default_rng(2).lognormal(size=60)
  res = scipy.stats.bootstrap((x,), np.mean, method='BCa', n_resamples=1999,
                              confidence_level=0.95, rng=np.random.default_rng(3))
  lo, hi = bca_ci(x.mean(), res.bootstrap_distribution, acceleration((x - x.mean()) / x.size), 0.95)
  assert (lo, hi) == pytest.approx(tuple(res.confidence_interval), abs=1e-9)

def test_bca_reduces_to_percentile():
  draws = np.random.default_rng(4).permutation(np.arange(1000.0))
  assert bca_ci(499.5, draws, 0.0, 0.90) == pytest.approx(percentile_ci(draws, 0.90), abs=1e-12)

def test_bca_not_formed_when_all_draws_on_one_side():
  assert all(math.isnan(v) for v in bca_ci(0.0, np.arange(1.0, 50.0), 0.0, 0.95))

def test_studentized_orientation():
  t = np.r_[np.linspace(-1.0, 0.0, 90), np.linspace(0.0, 8.0, 10)]  # long upper tail of t
  lo, hi = studentized_ci(1.0, 0.5, 1.0 + 0.5 * t, np.full(t.size, 0.5), 0.95)
  assert 1.0 - lo > hi - 1.0
  assert lo == pytest.approx(1.0 - np.quantile(t, 0.975) * 0.5)

def test_studentized_drops_bad_pairs():
  draws = np.array([1.0, np.nan, 2.0, 3.0]); se = np.array([1.0, 1.0, 0.0, 1.0])
  # only pairs 0 and 3 count; fewer than 2 pairs -> (nan, nan)
```

- [x] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_intervals.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [x] **Step 3: Implement `src/nsw_causal/intervals.py`** with the Interfaces above.

- [x] **Step 4: Run the tests**

Run: `uv run pytest tests/test_intervals.py -q`
Expected: all pass. If the SciPy test fails only on the quantile rule, read `scipy.stats._resampling._bca_interval` (installed version) and match its percentile call; record the reading in the commit message.

- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/intervals.py tests/test_intervals.py
git commit -m "feat(sim6): studentized and BCa bootstrap intervals"
```

### Task 3: Phase 1 core — BART frame, stored shares, rebuilt region, stability

**Files:**
- Create: `src/nsw_causal/simpipe_trim.py`
- Test: `tests/test_simpipe_trim.py`

**Interfaces:**
- Consumes: `trim.fit_membership_bart`, `trim.MembershipFit`, `trim.Region`, `trim._build_region`, `trim.retained_region`, `trim.OverlapError`; `nsw.SAMPLE_DTYPE`, `nsw.NSW_SAMPLES`; `odds_region.FROZEN_CUT`; `design.CONFIG.bart_covariates`; `simrun.COVARIATES`
- Produces:
  - `C_CPS = FROZEN_CUT['cps']`, `Q_STABILITY = 0.5`, `MAX_CHANGED = 5`
  - `@dataclass(frozen=True) BartSettings(ndpost: int, nskip: int, chains: int)` with `doubled() -> BartSettings`
  - `bart_frame(covariates: pl.DataFrame, s: np.ndarray) -> pl.DataFrame`: `COVARIATES` + `sample` (`SAMPLE_DTYPE`, `'treated'` where s else `'cps'`) + `row` (UInt32, 0..n-1, the covariate row) + `s` (Int8)
  - `@dataclass(frozen=True) TrimShares(rows: pl.DataFrame, count: np.ndarray, n_draws: int, mean: np.ndarray, seed: int)`; `count` int32 of draws ≥ c per row; `mean` is `fit.mean` unconverted
  - `shares_from_fit(fit: MembershipFit, c: float) -> TrimShares`
  - `region_from_shares(shares: TrimShares, c: float, q: float) -> Region`: `_build_region(rows, count / n_draws >= q, mean, c, q, seed)`
  - `nsw_changed(a: Region, b: Region) -> int`: men in `NSW_SAMPLES` whose `kept` differs (logic of `scripts/nsw_odds_region.py` `stability_doubles`)
  - `@dataclass(frozen=True) TrimResult(first: TrimShares, second: TrimShares, settings: BartSettings, doubled: bool, changed_nsw: int | None)`
  - `fit_and_check(frame: pl.DataFrame, seeds: tuple[int, int], settings: BartSettings, c: float = C_CPS, fitter: Callable[..., MembershipFit] = fit_membership_bart) -> TrimResult`: fit both seeds on `CONFIG.bart_covariates`; at `Q_STABILITY`, if either region raises `OverlapError`, `changed_nsw=None` and no doubling; if `nsw_changed > MAX_CHANGED`, refit both seeds once at `settings.doubled()` and keep those (open item 3)

- [x] **Step 1: Write the failing tests**

```python
def _fit(draws, rows, seed=7):  # hand-made MembershipFit, draws float32 on a 0.05 grid (ties)
  ...

@pytest.mark.parametrize('q', [0.25, 0.5, 0.75])
def test_region_from_shares_equals_retained_region(q):
  fit = _fit(...)  # 6 NSW men, 30 comparison men; some NSW shares exactly q, some comparison
                   # means exactly equal to the lowest retained NSW mean
  rebuilt = region_from_shares(shares_from_fit(fit, 0.9), 0.9, q)
  frozen = trim.retained_region(fit, 0.9, q)
  assert rebuilt.keep.equals(frozen.keep) and (rebuilt.c, rebuilt.q, rebuilt.seed) == (frozen.c, frozen.q, frozen.seed)

def test_shares_keep_mean_dtype():
  fit = _fit(...)
  assert shares_from_fit(fit, 0.9).mean.dtype == fit.mean.dtype

def test_bart_frame_labels_members_treated_only(frame3000):
  s = np.zeros(frame3000.height, bool); s[:445] = True
  f = bart_frame(frame3000, s)
  assert set(f['sample'].cast(pl.String).unique()) == {'treated', 'cps'}
  assert f['row'].to_list() == list(range(frame3000.height)) and f['s'].sum() == 445

def test_nsw_changed_ignores_comparison_men(): ...  # 2 NSW + 9 comparison flips -> 2

def test_fit_and_check_doubles_once_when_unstable():
  # fake fitter: at ndpost 10 the two seeds' fits flip 6 NSW men; at ndpost 20 they agree
  result = fit_and_check(frame, (1, 2), BartSettings(10, 10, 2), fitter=fake)
  assert result.doubled and result.settings == BartSettings(20, 20, 2) and calls == 4

def test_fit_and_check_keeps_settings_at_five_changes(): ...  # exactly 5 -> no doubling, 2 calls

def test_fit_and_check_no_doubling_on_overlap_error():
  # every NSW man's share >= 0.5 in the first fit -> changed_nsw is None, doubled False, 2 calls

@pytest.mark.slow
def test_real_bart_rebuild_matches(frame3000): ...
  # fit_membership_bart on a 300-row bart_frame with ndpost=nskip=20, chains=2;
  # region_from_shares equals retained_region at q = 0.5
```

- [x] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_simpipe_trim.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [x] **Step 3: Implement `src/nsw_causal/simpipe_trim.py`** with the Interfaces above.

> Deviation: After a doubling, `changed_nsw` holds the count that triggered it, as the frozen `fit_all` does; the Task 5 meta says so (ledger ruling).

- [x] **Step 4: Run the tests, the slow one included**

Run: `uv run pytest tests/test_simpipe_trim.py -q -m "slow or not slow"`
Expected: all pass

- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/simpipe_trim.py tests/test_simpipe_trim.py
git commit -m "feat(sim6): phase 1 trimming core with rebuildable regions"
```

### Task 4: Phase 2 — the pipeline statistic and one replication's rows

**Files:**
- Create: `src/nsw_causal/simpipe_stat.py`
- Test: `tests/test_simpipe_stat.py`

**Interfaces:**
- Consumes: Task 1 `SimData` fields and `arm_split` output; Task 2 `acceleration`, `studentized_ci`, `bca_ci`, `METHODS`, `LEVELS`; `trim.Region`; `arms.a2_odds`, `a6_cdid`, `att`, `kish_ess`; `basis.phi`; `design.CONFIG`; `realdata.bootstrap_groups`, `GROUP_DTYPE`, `arm_stat` (tests only); `bootstrap.stratified_bootstrap`, `percentile_ci`; `sensitivity.MsmReplicates`, `ci_lambda`, `GRID`; `verdicts.bias_verdict`, `DELTA`; `readings.DELTA_NET`, `sign_preserving_delta`, `effect_in_ci`, `standardized_difference`, `std_diff_agrees`; `simrun.ARM_FAILURES`
- Produces:
  - `ARMS6 = ('A2', 'A6')`
  - `class EmptyGroupError(ValueError)`
  - `FAILURES = (*simrun.ARM_FAILURES, trim.OverlapError, np.linalg.LinAlgError, EmptyGroupError)`
  - `G10_SHARE = 0.01`, `WITHHELD = 'withheld (G10)'`, `MARGINS = ('frozen', 'net', 'sign')`
  - `sim_retained_frame(covariates: pl.DataFrame, data: SimData, treated: np.ndarray, region: Region) -> tuple[pl.DataFrame, np.ndarray, float]`: the kept rows as a `realdata.retained_frame`-shaped frame (`COVARIATES`, `sample` treated/control/cps, `row`, `a`, `group`), sorted by `sample, row`; `y` (treated y1, control y0, comparison `y_obs_c`); τ_R = mean of y1 − y0 over kept members (*simulated truth*). Raises `EmptyGroupError` when a group is empty.
  - `make_stat(frame: pl.DataFrame, y: np.ndarray) -> tuple[Callable[[dict], dict], Callable[[], MsmReplicates]]`: the stat returns `bench`, and per arm `att_<arm>`, `se_<arm>`, `b_<arm>`, `se_b_<arm>`, `fail_<arm>`; A2 values as `realdata.arm_stat`, A6 with ΔY. `se_<arm>` is `arms.att`'s SE. `se_b_A2 = sqrt(var(y_c)/n_c + se_if²)`; `se_b_A6 = sqrt(var(y_c)/n_c + var(re75_t/1000)/n_t + se_if²)` (ddof 1; open item 9). The second callable returns the `MsmReplicates` of A2 collected in the same pass (failed indices included).
  - `influence_terms(frame: pl.DataFrame, y: np.ndarray, arm: str, target: str) -> np.ndarray`: `target` `'est'` or `'bias'`; contributions on the full groups. A2 est: treated `(y_j − ȳ_t)/n_t`, comparison `−w_j (y_j − cm)`. A2 bias: controls `(y_j − ȳ_c)/n_c`, comparison `−w_j (y_j − cm)`. A6 replaces y by ΔY for treated and comparison, and its bias adds treated `−(re75_j − mean re75_t)/(1000 n_t)`.
  - `verdict_columns(b_point: float, b_ci: dict[str, dict[float, tuple[float, float]]], bench_point: float, bench_ci95: tuple[float, float], est_point: float, b_draws: np.ndarray, n_failed: int, n_boot: int) -> dict`: keys `verdict_<method>_<margin>` (labels joined by `' + '`), `effect_in_ci`, `std_diff`, `std_diff_agrees`; every verdict is `WITHHELD` when `n_failed > G10_SHARE * n_boot`; a method whose interval did not form gives null; a non-finite benchmark point gives null `sign` verdicts, and fewer than 2 finite bias draws or an SD of 0 gives null `std_diff` and `std_diff_agrees` (plan 4 Handoff: these readings raise `ValueError`, so the cases are checked first, never caught broadly)
  - `ROW_COLUMNS: tuple[str, ...]`: `scenario, k, rep, q, arm, error, n_treated, n_control, n_comparison, ess_a2, tau_r, bench, estimate, se, bias, se_bias, n_boot, n_boot_failed`, `<method>_<target>_<level>_<lo|hi>` for method in `METHODS`, target in (`est`, `bias`), level in (90, 95), the `verdict_columns` keys, and `cil_lo_<lam>`, `cil_hi_<lam>` for lam in `GRID` (A2 rows only)
  - `replication_rows(meta: dict, covariates: pl.DataFrame, data: SimData, treated: np.ndarray, region: Region | None, n_boot: int, boot_seed: int) -> list[dict]`: one row per arm in `ARMS6`; `region=None` or a `FAILURES` error gives rows with `error` set and the rest null

- [x] **Step 1: Write the failing tests**

```python
def test_stat_matches_arm_stat(sim_frame):  # fixture: a small sim_retained_frame and y
  frame, y = sim_frame
  stat, _ = make_stat(frame, y)
  ref = realdata.arm_stat(frame, y, ('A2', 'A6'), with_benchmark=True)
  draw = first_draw(frame, seed=5)  # the draw stratified_bootstrap gives replicate 0
  got, want = stat(draw), ref(draw)
  for key in ('bench', 'att_A2', 'att_A6', 'b_A2', 'b_A6'):
    assert got[key] == pytest.approx(want[key], abs=1e-12)

def test_msm_matches_collect_replicates(sim_frame):
  frame, y = sim_frame
  stat, finish = make_stat(frame, y)
  stratified_bootstrap(bootstrap_groups(frame), stat, 20, seed=5)
  got, want = finish(), sensitivity.collect_replicates(frame, y, seed=5, n_boot=20)
  assert got.failed == want.failed and np.array_equal(got.ybar_t, want.ybar_t)
  assert all(np.array_equal(a, b) for a, b in zip(got.odds, want.odds, strict=True))

def test_se_matches_arms_att(sim_frame): ...       # full draw: se_A2 == arms.att(y_t, a2 fit)[1]
def test_bias_se_formula(sim_frame): ...           # se_b_A2 and se_b_A6 equal the formulas above
def test_influence_terms_bias_a2(sim_frame): ...   # controls' terms sum to 0; comparison terms == -w (y - cm)
def test_failed_refit_is_nan_not_a_stop(sim_frame, monkeypatch):
  # a2_odds raises LogisticConvergenceError on its 3rd call -> replicate 2: fail_A2 == 1, att_A2 NaN;
  # finish().failed == (2,)

def test_verdict_columns_match_frozen_cases():
  # b_ci from test_verdicts cases: pct 95 (0.1, 2.0), 90 (0.5, 1.5) -> 'inconsistent + agrees within delta'
  # at frozen; at net (1.35): 'inconsistent'; sign with bench 1.0: 'inconsistent'
  # wide 95 (-5, 5), 90 (-3.4, 3.4) -> frozen 'agrees within delta'

def test_verdict_columns_unformed_readings():
  # bench point NaN -> verdict_*_sign null, no raise; b_draws with 1 finite value or SD 0 -> std_diff null

def test_ci_lambda_at_one_is_percentile(sim_frame):
  # after the bootstrap, ci_lambda(finish(), 1.0) == percentile_ci(finite att_A2 draws, 0.95)

def test_verdict_columns_g10():
  # n_failed 10 of 999 -> every verdict_* == WITHHELD; 9 of 999 -> not withheld

def test_empty_control_group_is_a_failure(frame3000):
  # treated mask with no member left as control in the region -> rows with error 'EmptyGroupError: ...'

def test_overlap_failure_rows(frame3000): ...  # region=None -> two rows, error set, estimate null

def test_replication_rows_columns(sim_inputs): ...  # tuple(row) == ROW_COLUMNS for both arms; A6 cil_* null
```

- [x] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_simpipe_stat.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [x] **Step 3: Implement `src/nsw_causal/simpipe_stat.py`** with the Interfaces above. In `replication_rows`, the point values are the stat on the full groups. The percentile ends come from `percentile_ci` over the finite draws. The studentized ends pair each draw with its own SE. BCa uses `acceleration(influence_terms(...))`. CI_Λ is `ci_lambda(finish(), lam)` at each `GRID` value. Interval ends are formed for the estimate (`est`) and for the bias (`bias`).

> Deviation: A BCa interval whose acceleration is NaN (every influence term 0) counts as not formed, as the ledger ruled at Task 2.

- [x] **Step 4: Run the tests**

Run: `uv run pytest tests/test_simpipe_stat.py -q`
Expected: all pass

- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/simpipe_stat.py tests/test_simpipe_stat.py
git commit -m "feat(sim6): phase 2 pipeline statistic, intervals, verdicts and CI_Lambda"
```

### Task 5: Runner with resumable phase 1 and phase 2

**Files:**
- Create: `src/nsw_causal/simpipe_run.py`
- Modify: `.gitignore` (add `reports/nsw/sim/stage6/phase1/` and `reports/nsw/sim/stage6/*/parts/`)
- Test: `tests/test_simpipe_run.py`

**Interfaces:**
- Consumes: Tasks 1, 3, 4; `simrun._pool`, `simrun.provenance`
- Produces:
  - `phase1_replication(covariates: pl.DataFrame, name: str, k_low: float, rep: int, root: int, settings: BartSettings, fitter=fit_membership_bart) -> tuple[dict, pl.DataFrame]`: a meta dict (`rep, name, k, doubled, changed_nsw, ndpost, nskip, chains, n_draws, seed_first, seed_second`) and a long frame (`rep, fit` in {0, 1}, `row`, `s`, `count`, `mean`); `mean` keeps the fit's dtype on disk
  - `run_phase1(covariates, name, k_low, reps: Sequence[int], root, settings, out_dir: Path, *, chunk: int = 25, workers: int = 1, fitter=..., max_chunks: int | None = None) -> None`: writes `out_dir/<name>/part-<first:04d>.parquet` and `meta-<first:04d>.parquet` per chunk (temp file then rename); skips chunks whose files exist; `max_chunks` stops early (resume tests)
  - `load_shares(out_dir: Path, name: str, rep: int) -> tuple[dict, TrimShares, np.ndarray]`: the meta, the region-defining fit (fit 0, its `rows` rebuilt from the stored `s` as `bart_frame` labels them) and the stored `s`
  - `run_phase2(covariates, name, k_low, qs: Sequence[float], reps, root, n_boot, phase1_dir, out_dir, *, chunk=25, workers=1, max_chunks=None) -> None`: per chunk, rebuild data from the seed; raise `RuntimeError` unless the redrawn `s` equals the stored `s` and the meta's `k` equals `k_low`; then the split, `region_from_shares` per q (an `OverlapError` gives the failure rows), `replication_rows` with boot seed `_int_seed(seed, BOOT_SLOT)`; parts under `out_dir/<name>/parts/`
  - `merge_parts(part_dir: Path) -> pl.DataFrame`: all parts, sorted by `rep` (then `q`, `arm` where present); raises `ValueError` on a repeated key
  - `manifest(paths: Sequence[Path]) -> str`: lines `<sha256>  <relative path>`, sorted

- [x] **Step 1: Write the failing tests** (fake fitter: a `MembershipFit` built from the logistic comparator with a few seeded noisy draws, so no BART runs)

```python
def test_phase1_resume_matches_one_run(tmp_path, frame3000):
  run_phase1(frame3000, 'a_low', 1.5, range(6), 11, S, tmp_path / 'x', chunk=2, fitter=fake)
  run_phase1(frame3000, 'a_low', 1.5, range(6), 11, S, tmp_path / 'y', chunk=2, fitter=fake, max_chunks=1)
  run_phase1(frame3000, 'a_low', 1.5, range(6), 11, S, tmp_path / 'y', chunk=2, fitter=fake)
  assert merge_parts(tmp_path / 'x' / 'a_low').equals(merge_parts(tmp_path / 'y' / 'a_low'))

@pytest.mark.parametrize('q', [0.25, 0.5, 0.75])
def test_region_through_disk_equals_retained_region(tmp_path, frame3000, q):
  # run_phase1 with the fake fitter, load_shares, region_from_shares == trim.retained_region on the
  # same fake fit (keep frames equal); the stored mean dtype equals the fit's

def test_phase2_refuses_mismatched_k_or_s(tmp_path, frame3000): ...  # phase 1 at k 1.5, phase 2 at k 2.0 -> RuntimeError

def test_phase2_resume_matches_one_run(tmp_path, frame3000): ...   # same pattern, n_boot=20, qs (0.25, 0.5)
def test_phase2_workers_match_one_process(tmp_path, frame3000): ... # @pytest.mark.slow, workers=2
def test_merge_parts_rejects_repeats(tmp_path): ...
def test_phase2_overlap_error_is_a_failed_replication(tmp_path, frame3000): ...
  # a fake fitter whose shares drop every NSW man -> rows with error 'OverlapError...', run completes

def test_runner_import_leaves_x64_off():
  code = 'import nsw_causal.simpipe_run, jax; assert not jax.config.jax_enable_x64'
  assert subprocess.run([sys.executable, '-c', code]).returncode == 0

def test_runner_never_reads_outcomes(tmp_path, frame3000, monkeypatch):
  monkeypatch.setattr(nsw, 'load_outcomes', boom)  # any call fails the test
  # run_phase1 and run_phase2 on 2 reps finish
```

- [x] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_simpipe_run.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [x] **Step 3: Implement `src/nsw_causal/simpipe_run.py`** and the `.gitignore` lines.

> Deviation: Meta and rows carry `scenario_k(name, k_low)` (1.0 for `a`), not the brief's literal `k == k_low`, which fails scenario `a` (ledger ruling).

- [x] **Step 4: Run the tests, the slow one included, and time the default suite**

Run: `uv run pytest tests/test_simpipe_run.py -q -m "slow or not slow" && time uv run pytest -n 8 -q`
Expected: all pass; the default suite stays near its earlier time (about 1 minute on 8 workers)

- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/simpipe_run.py tests/test_simpipe_run.py .gitignore
git commit -m "feat(sim6): resumable phase 1 and phase 2 runner"
```

### Task 6: The k pilot, the timing pilot and the command line

**Files:**
- Modify: `src/nsw_causal/simpipe_run.py`
- Create: `scripts/nsw_sim_pipeline.py`
- Test: `tests/test_simpipe_run.py`

**Interfaces:**
- Consumes: Tasks 1, 3, 4, 5; `arms.kish_ess`
- Produces:
  - `ESS_TARGET = 156.2`, `ESS_BAND = (140.0, 175.0)`, `REAL_R_COUNTS = {'treated': 154, 'control': 204, 'comparison': 3979}`, `PILOT_FAIL_MAX = 0.05`, `K_GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)`, `PILOT_REPS = 50`, `MAX_BISECT = 6`
  - `pilot_replication(covariates, base: str, k: float, seed: SeedSequence, settings: BartSettings, fitter=...) -> dict`: one BART fit (first BART slot), region at q = 0.5; `ess` (A2 odds weights of the retained comparison men, fitted against the retained treated men), retained counts, `failed` (bool, `FAILURES`), and point `est - tau_r` for A2 and A6
  - `pilot_k(covariates, k: float, settings, *, reps=PILOT_REPS, root=ROOT_SEED, workers=1, fitter=...) -> dict`: for `a_low` and `e_low`: median and 10th/90th percentile ESS, median counts, fail share, mean A2 and A6 error with MC SE; replications are children `PILOT_FIRST_CHILD ...`
  - `search_k(evaluate: Callable[[float], dict], grid=K_GRID, band=ESS_BAND, target=ESS_TARGET) -> tuple[float | None, pl.DataFrame]`: the grid, then bisection on log k between the bracketing grid points on `a_low`'s median ESS; candidates with fail share above `PILOT_FAIL_MAX` are rejected; returns the in-band k nearest the target, or None, and every evaluation row
  - `time_pipeline(covariates, k_low: float, candidates: Sequence[BartSettings], n_boot: int, workers: int, root=ROOT_SEED) -> pl.DataFrame`: in one warm pool, per candidate, seconds per phase 1 replication and per phase 2 replication-q; projected hours per scenario (`a`: 1 q, `a_low`: 3, `e_low`: 1) against 24 hours
  - script subcommands: `timing`, `pilot-k`, `phase1`, `phase2`, each with `--workers`, `--out`, `--k` where needed, writing Markdown with `simrun.provenance` headers to `reports/nsw/sim/stage6/`

- [x] **Step 1: Write the failing tests**

```python
def test_search_k_finds_band_by_bisection():
  evaluate = lambda k: {'k': k, 'median_ess': 400.0 / k, 'fail_share': 0.0}  # 156.2 at k ~ 2.56
  k, rows = search_k(evaluate)
  assert 140.0 <= 400.0 / k <= 175.0 and rows.height <= len(K_GRID) + MAX_BISECT

def test_search_k_rejects_failing_k(): ...   # in-band grid point with fail_share 0.06 is not chosen
def test_search_k_returns_none_out_of_band(): ...  # ESS always > 175 -> (None, rows)
def test_pilot_replication_fields(frame3000): ...  # fake fitter; keys and ess == kish_ess of A2 weights
def test_pilot_uses_children_from_1000(): ...       # seeds of pilot rep i equal replication_seed(ROOT_SEED, 1000 + i)
def test_script_sets_threads_before_imports(): ...  # parse the script: env assignments precede numpy/jax imports
```

- [x] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_simpipe_run.py -q`
Expected: FAIL with `ImportError` on `search_k`

- [x] **Step 3: Implement the pilots and `scripts/nsw_sim_pipeline.py`.** Copy the thread setup of `scripts/nsw_sim.py` (`THREAD_VARIABLES`, `XLA_SINGLE_THREAD`, `_single_thread_workers`). The script loads covariates with `nsw.load_covariates(('treated', 'control', 'cps'))` only.

> Deviation: The k rejection counts trim failures only (spec line 68). `time_pipeline` times `a_low` and projects the result to all scenarios, an *assumption* that the pilot files label. `MAIN_SETTINGS` stays `None` until Task 10 (ledger ruling).

- [x] **Step 4: Run the tests and a smoke run of each subcommand at toy sizes**

Run: `uv run pytest tests/test_simpipe_run.py -q && uv run python scripts/nsw_sim_pipeline.py timing --k 1.0 --candidates 20/20/2 --n-boot 5 --workers 2 --out /tmp/sim6_timing`
Expected: tests pass; the timing file lists one candidate with projected hours, and `git status` shows no change under `reports/`

- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/simpipe_run.py scripts/nsw_sim_pipeline.py tests/test_simpipe_run.py
git commit -m "feat(sim6): k pilot, timing pilot and command line"
```

### Task 7: The summary and the table builder

**Files:**
- Create: `src/nsw_causal/simpipe_table.py`, `scripts/nsw_sim_pipeline_table.py`
- Test: `tests/test_simpipe_table.py`

**Interfaces:**
- Consumes: Task 4 `ROW_COLUMNS`, `WITHHELD`, `MARGINS`; Task 2 `METHODS`; `verdicts.AGREES`, `INCONSISTENT`, `INCONCLUSIVE`; `sensitivity.GRID`
- Produces:
  - `OUTCOMES = ('agrees within delta', 'inconsistent', 'inconsistent + agrees within delta', 'inconclusive', WITHHELD)`
  - `correct_outcome(bias: float, mc_se: float, delta: float) -> str` (open item 7)
  - `mc_bias(rows: pl.DataFrame) -> pl.DataFrame`: by scenario, q, arm: mean and MC SE of `estimate - tau_r` over rows with null `error`
  - `label_rates(rows) -> pl.DataFrame`: by scenario, q, arm, method, margin, outcome: rate and MC SE `sqrt(p (1 - p) / n)` over non-failed rows; the correct outcome marked per (scenario, q, arm, margin), per replication for `sign`
  - `coverage(rows) -> pl.DataFrame`: by scenario, q, arm, method, level: coverage of τ_R, MC SE, `n_ok`, `n_failed`, `n_not_formed`
  - `lambda_coverage(rows) -> pl.DataFrame`: A2, by scenario, q, Λ: coverage of τ_R by `[cil_lo, cil_hi]` with MC SE
  - `lambda_one_test(rows) -> dict`: `a_low`, q = 0.5, Λ = 1: `coverage`, `mc_se`, `threshold = 0.95 - 2 * mc_se`, `passed`
  - `failure_summary(rows) -> pl.DataFrame`: by scenario, q: failed replications by reason; failed replicates per replication (median, 90th percentile, max)
  - `render(rows, phase1_meta: pl.DataFrame, header: dict[str, str]) -> str`: sections in order: header with labels; "Failures"; "Monte Carlo bias and the correct outcome"; "Verdict outcome rates"; "Coverage of τ_R"; "CI_Λ coverage" (with the Λ = 1 test line); "The q grid (`a_low`)"; "Realized overlap" (ESS and counts per replication); "What this cannot show" (R24, critique C33). `e_low` CI_Λ rows are labeled *descriptive*; A6 in `a_low` is labeled "biased arm (L4)", and its rates are not called false alarms

- [x] **Step 1: Write the failing tests** (synthetic rows built from `ROW_COLUMNS`)

```python
def test_correct_outcome_rule():
  assert correct_outcome(0.01, 0.05, 3.4) == 'agrees within delta'
  assert correct_outcome(1.79, 0.05, 3.4) == 'inconsistent + agrees within delta'
  assert correct_outcome(4.0, 0.05, 3.4) == 'inconsistent'
  assert correct_outcome(1.79, 0.05, 1.35) == 'inconsistent'

def test_failure_is_not_a_miss():
  # 10 rows: 2 with error, 1 formed-but-missed, 7 covered
  row = coverage(rows).row(0, named=True)
  assert (row['n_failed'], row['n_ok'], row['coverage']) == (2, 8, pytest.approx(7 / 8))

def test_not_formed_bca_is_neither_miss_nor_failure(): ...
def test_label_rates_sum_to_one_with_withheld(): ...
def test_lambda_one_pass_rule():
  # coverage 0.94 over 1000 -> mc_se 0.00751, threshold 0.935, passed; 0.93 -> not passed

def test_render_has_every_goal_section_and_labels(): ...
  # every section heading above; the strings '*estimate*', '*simulated truth*', '*assumption*', '*exploratory*'
  # the e_low CI_Lambda rows carry '*descriptive*'; the A6 a_low rows carry 'biased arm (L4)'
```

- [x] **Step 2: Run them to see them fail**

Run: `uv run pytest tests/test_simpipe_table.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [x] **Step 3: Implement `src/nsw_causal/simpipe_table.py` and the script.** The script reads `reports/nsw/sim/stage6/phase2_<scenario>.parquet` and the phase 1 meta. It writes `reports/nsw/sim/stage6/TABLE.md` and runs no simulation.

> Deviation: 'Realized overlap' reports the distribution of the per-replication ESS and counts and points to the phase 2 parquet, which holds `ess_a2` and the counts for every replication. Spec line 66 says the main run reports the realized ESS of every replication (ledger ruling).

- [x] **Step 4: Run the tests**

Run: `uv run pytest tests/test_simpipe_table.py -q`
Expected: all pass

- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/simpipe_table.py scripts/nsw_sim_pipeline_table.py tests/test_simpipe_table.py
git commit -m "feat(sim6): summary and TABLE.md builder"
```

### Task 8: The spec amendment and the DEVIATIONS row (before any pilot)

**Files:**
- Modify: `specs/nsw-benchmark-stage6-simulation.md` (one sentence, D2; the status line untouched)
- Modify: `reports/nsw/DEVIATIONS.md` (one row appended under "## After G5 (exploratory)")

- [x] **Step 0: Amend the spec (D2).** In section "Replications", paragraph "Failures (Claude's call)", replace

> The new runner keeps its own failure tuple: `simrun.ARM_FAILURES` plus `OverlapError` and `numpy.linalg.LinAlgError` (the deferred item of § 2-nsw-benchmark). Any other error stops the run.

with

> The new runner keeps its own failure tuple: `simrun.ARM_FAILURES` plus `OverlapError` and `numpy.linalg.LinAlgError` (the deferred item of § 2-nsw-benchmark). A retained region with no treated man or no experimental control is also a failed replication, with its own reason (Lowell, plan 8, 2026-12-14). Any other error stops the run.

Run: `git diff specs/nsw-benchmark-stage6-simulation.md`
Expected: that one sentence added, nothing else

- [x] **Step 1: Append the row.** Date 2026-12-14 or the day of the commit. Change: the simulation of the whole pipeline (R24, `specs/nsw-benchmark-stage6-simulation.md`). The row must state each of these:
  - the scenarios `a`, `a_low` and `e_low`, with k from the covariate-only pilot;
  - lighter BART than the freeze (ndpost = nskip = 2000, 4 chains), with the settings "fixed by the timing pilot and recorded here before phase 1";
  - the root seed 20261219, 1,000 replications and B = 999;
  - the failure tuple;
  - the Λ = 1 pass rule: coverage at least 0.95 minus twice its Monte Carlo SE, over the replications that did not fail, in `a_low` at q = 0.5;
  - "No outcome is loaded. `ACCESS_LOG.md` gains no line."
  Files: the new modules, scripts and `reports/nsw/sim/stage6/`. Timing: "After G5, no outcome loaded". Reason: `specs/nsw-benchmark.md` requirement 24 (critique C44, C36, C13). Label: *exploratory*.

- [x] **Step 2: Check that the row prints no number from a frozen result that is not in the spec**

Run: `git diff reports/nsw/DEVIATIONS.md`
Expected: one added table row, no other change

- [x] **Step 3: Commit**

```bash
git add specs/nsw-benchmark-stage6-simulation.md reports/nsw/DEVIATIONS.md
git commit -m "docs(deviations): log the Stage 6 simulation before its pilots; amend the failure rule (D2)"
```

### Task 9: Run the pilots — CHECKPOINT (hard stop)

**Files:**
- Create: `reports/nsw/sim/stage6/timing.md`, `reports/nsw/sim/stage6/pilot_k.md`

- [x] **Step 1: Coarse timing at k = 1**

> Deviation: After Step 3, the heavier BART settings were timed too (`timing_heavy.md`: 2000/2000/2 and 2000/2000/4 at k = 1.5), and Step 2 and Step 3 were rerun at the freeze setting 2000/2000/4 (`pilot_k_freeze.md`, `timing_freeze.md`), which D6 adopts.

Run: `uv run python scripts/nsw_sim_pipeline.py timing --k 1.0 --candidates 250/250/2,500/500/2,1000/1000/2 --n-boot 999 --workers 8 --out reports/nsw/sim/stage6/timing_coarse`
Expected: a table with projected hours per scenario for each candidate. Pick the heaviest candidate under 24 hours per scenario.

- [x] **Step 2: The k pilot with that setting** (run in the background)

Run: `uv run python scripts/nsw_sim_pipeline.py pilot-k --settings <picked> --workers 8 --out reports/nsw/sim/stage6/pilot_k`
Expected: every evaluated k with `a_low` median ESS, its 10th and 90th percentiles, median counts beside 154/204/3,979, fail share, `e_low` ESS and A2 and A6 errors with MC SE. The chosen k has a median in [140, 175], or the file says that no k reached the band.

- [x] **Step 3: Final timing at the chosen k**

> Deviation: The first run at k = 1.5 stopped with `ValueError: odds must be positive and finite` in `sensitivity.msm_bounds`: 19 of 49,950 bootstrap replicates (0.04%) in 8 of 50 pilot replications had A2 odds that underflow to 0. Task 9a floors them at the smallest positive normal float (`4828f91`), and the spec's CI_Λ paragraph and the DEVIATIONS row say so (`86543fd`). The timing then reran (`timing.md`).

Run: `uv run python scripts/nsw_sim_pipeline.py timing --k <k> --candidates <picked> --n-boot 999 --workers 8 --out reports/nsw/sim/stage6/timing`
Expected: projected hours per scenario. If over budget, the spec's cut order applies (fewer reps for q = 0.25 and 0.75, never below 500; then B = 499; then lighter BART), and each cut is written in the file.

- [x] **Step 4: Commit the pilot files**

```bash
git add reports/nsw/sim/stage6/timing_coarse.md reports/nsw/sim/stage6/pilot_k.md reports/nsw/sim/stage6/timing.md
git commit -m "docs(sim6): k pilot and timing pilots"
```

- [x] **Step 5: STOP. Lowell reviews** k, the BART settings, B, the replication counts and the projected hours. If no k reached the band, Lowell decides the next step. Record his answers in `## Decisions` of this plan. Do not start Task 10 without them.

> Deviation: Lowell delegated this review to Claude on 2026-12-17 (answer with the recommended answer). D6 records Claude's answers, and Lowell's confirmation is open.

### Task 10: Fix the settings, then run phase 1

**Files:**
- Modify: `src/nsw_causal/simulate_low.py` (`K_LOW`), `src/nsw_causal/simpipe_run.py` (a `MAIN_SETTINGS: BartSettings`, `N_BOOT`, per-q replication counts), `reports/nsw/DEVIATIONS.md` (the Task 8 row, filled in place)
- Create: `reports/nsw/sim/stage6/phase1_manifest.txt`, `reports/nsw/sim/stage6/phase1.md`

- [x] **Step 1: Set the constants to Lowell's approved values, and fill the DEVIATIONS row in place** (k, BART settings, B, counts; the original wording kept, the placeholder replaced). Add a test in `tests/test_simulate_low.py` that `K_LOW` equals the approved value.

> Deviation: The constants are the D6 values that Claude chose under that delegation, not values that Lowell approved himself.

- [x] **Step 2: Run the tests and commit before any phase 1 run**

Run: `uv run pytest -n 8 -q && uv run ruff check . && uv run ruff format --check .`
Expected: all pass

```bash
git add src/nsw_causal/simulate_low.py src/nsw_causal/simpipe_run.py tests/test_simulate_low.py reports/nsw/DEVIATIONS.md
git commit -m "feat(sim6): fix k and the BART settings approved by Lowell"
```

- [x] **Step 3: Run phase 1 for `a`, `a_low` and `e_low` in the background, with resume**

> Deviation: Task 99, which this plan does not list, added a per-chunk `progress.log` and a `STOP` file to both runners before phase 1 started (`fdc9249`, `f2990ce`).

Run: `uv run python scripts/nsw_sim_pipeline.py phase1 --scenarios a,a_low,e_low --workers 8 --out reports/nsw/sim/stage6/phase1`
Expected: 1,000 replications per scenario. `phase1.md` reports wall time, the doubling count, the stability-check overlap failures and the settings. If the run stops, the same command resumes it.

- [x] **Step 4: Verify and commit the manifest**

> Deviation: `phase1-verify` was built as its own task (Task 10b, `c6bb860`) and reports every problem together. It ran on the real files: 3,000 replications, 240 part files.

Run: `uv run python scripts/nsw_sim_pipeline.py phase1-verify --phase1 reports/nsw/sim/stage6/phase1 --out reports/nsw/sim/stage6/phase1_manifest.txt`. This subcommand (add it in this step, with a test in `tests/test_simpipe_run.py` on a tiny fake run) merges each scenario's meta parts with `merge_parts`. It fails unless reps 0 to 999 each appear once, and then it writes `manifest(...)` of every part file.
Expected: "3000 replications, 0 repeats, 0 missing"; `git status` shows no change outside `reports/nsw/sim/stage6/` and the new subcommand

```bash
git add scripts/nsw_sim_pipeline.py tests/test_simpipe_run.py reports/nsw/sim/stage6/phase1.md reports/nsw/sim/stage6/phase1_manifest.txt
git commit -m "docs(sim6): phase 1 trimming run and manifest"
```

### Task 11: Run phase 2

**Files:**
- Create: `reports/nsw/sim/stage6/phase2_a.parquet`, `phase2_a_low.parquet`, `phase2_e_low.parquet`, `reports/nsw/sim/stage6/phase2.md`

- [x] **Step 1: Check the phase 1 manifest, then run phase 2 in the background**

Run: `(cd reports/nsw/sim/stage6 && shasum -a 256 -c phase1_manifest.txt) && uv run python scripts/nsw_sim_pipeline.py phase2 --scenarios a,a_low,e_low --workers 8 --phase1 reports/nsw/sim/stage6/phase1 --out reports/nsw/sim/stage6`
Expected: the manifest checks OK; `a` and `e_low` at q = 0.5 and `a_low` at 0.25, 0.5 and 0.75. The command resumes after a stop.

- [x] **Step 2: Verify the merged files**

Expected: each file holds one row per rep × q × arm, no repeats, with `ROW_COLUMNS` columns. Every row with a null `error` has a finite `estimate` and `tau_r`.

- [x] **Step 3: Commit**

```bash
git add reports/nsw/sim/stage6/phase2_*.parquet reports/nsw/sim/stage6/phase2.md
git commit -m "docs(sim6): phase 2 pipeline run"
```

### Task 12: The table, the report section and the final checks

**Files:**
- Create: `reports/nsw/sim/stage6/TABLE.md`
- Modify: `reports/nsw/REPORT.md` (new section after "## Simulation rows beside the predictions (done-means 3)": "### The whole pipeline under simulation (added after the sign-off, *exploratory*)")

- [x] **Step 1: Build the table**

> Deviation: `TABLE.md` was rebuilt on a clean tree after the fix batch (`847ddb2`, `2a0a16d`, `697e034`), so that its 'Phase 1 meta' line prints a relative path.

Run: `uv run python scripts/nsw_sim_pipeline_table.py --out reports/nsw/sim/stage6/TABLE.md`
Expected: every spec Goal appears. These are the A2 and A6 outcome rates at δ = \$3,400, \$1,350 and the sign-preserving margin, plus the RCT-DUPLICATE measures, all with MC SE and the correct outcome marked. Also the three coverages of τ_R, CI_Λ coverage with the Λ = 1 test line, the q grid and the failures.

- [x] **Step 2: Draft the REPORT section.** Use dollars. Label each figure. Point to `TABLE.md`. Report A6 in `a_low` as a biased arm. Give the Λ = 1 test result. Say what the simulation cannot show (R24, critique C33).

- [x] **Step 3: Final checks**

> Deviation: The whole-branch review ran before the commit, and its findings were fixed in `6e723b7`. The final checks passed (1,609 tests).

Run: `git diff --stat main -- reports/nsw/sim | grep -v stage6; git diff main -- reports/nsw/ACCESS_LOG.md; git diff --stat b5d64b1 -- src/nsw_causal/simrun.py src/nsw_causal/simulate.py src/nsw_causal/trim.py src/nsw_causal/arms.py src/nsw_causal/bootstrap.py src/nsw_causal/verdicts.py src/nsw_causal/readings.py src/nsw_causal/sensitivity.py src/nsw_causal/realdata.py; uv run pytest -n 8 -q; uv run ruff format --check .; uv run ruff check .`
Expected: the first three print nothing (b5d64b1 is this plan's base on main); tests and ruff pass

- [x] **Step 4: Commit, and do not open a PR** (D1)

```bash
git add reports/nsw/sim/stage6/TABLE.md reports/nsw/REPORT.md
git commit -m "docs(sim6): Stage 6 table and report section (exploratory)"
```

Then STOP for Lowell's Stage 6 sign-off (R4) and his word on the PR.

## Handoff to later stages

- **Stage 7 (wording corrections)** consumes "the report sections added by Stages 1–6". As built, Stage 6 added one block to `reports/nsw/REPORT.md`: "### The whole pipeline under simulation (added after the sign-off, *exploratory*)", after the section "Simulation rows beside the predictions (done-means 3)". The tables behind it are `reports/nsw/sim/stage6/TABLE.md`, `phase2_a.parquet`, `phase2_a_low.parquet` and `phase2_e_low.parquet`. This matches the roadmap's `Produces` ("the simulation tables of R24") with these differences. Stage 6 added no line to the status paragraph, "Deviations", "Commands and runs", the access-log count or "Data digests" of `REPORT.md`; the record is the "After G5" row of `reports/nsw/DEVIATIONS.md`, whose odds-floor wording was added after Task 8 (Task 9a, `86543fd`). The 240 phase 1 part files are not in git (D5): only `phase1_manifest.txt` is. Traps: (1) the stage spec's CI_Λ paragraph and `simpipe_stat.ODDS_FLOOR` use the smallest positive normal float, where the spec says "smallest positive float". (2) The section ends with "Two points to confirm at sign-off", which Lowell's sign-off (R4) removes or changes. (3) Its wording of the D4 reading and of the Λ = 1 test depends on the answers to the third and fourth items of § 8-nsw-benchmark-stage6-simulation — 2026-12-21. (4) The `TABLE.md` header stamps branch SHAs (6e723b7 for the build, 5b690cf for the phase 2 run), so the branch merges with a merge commit, never a rebase or a squash. Items deferred into Stage 7: the `README.md` and `BRIEF.md` pointers (the last item of § 8-nsw-benchmark-stage6-simulation — 2026-12-21), and the wording of "about 1,300" in the stage spec (the fifth item, optional).
