# Stage 3: New Estimators on the Existing Regions Implementation Plan

**Status: COMPLETE (2026-12-08)** — executed via subagent-driven-development; deferred items in specs/deferred_items.md

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task via subagent-driven-development (the default) — or executing-plans when your human partner chose inline execution at the handoff. Steps use checkbox (`- [ ]`) syntax for tracking.

> Roadmap: specs/nsw-benchmark-roadmap.md, Stage 3 — on plan completion, tick the
> stage and re-validate later stages against what shipped.

**Goal:** Add five new estimates on the existing regions, each beside its frozen counterpart: the bias with the controls as pseudo-treated (R13), an adjusted benchmark that keeps the cancellation (R14), a doubly robust A6 (R15), A6 and the doubly robust A6 on R_P (R16), and A5 under both outcome models with a retransformation check (R17).

**Architecture:** Pure estimators go in new modules: `src/nsw_causal/dr.py` (R15), `src/nsw_causal/benchmarks.py` (R13, R14) and `src/nsw_causal/a5_het.py` (R17's check). One new replicate statistic, `src/nsw_causal/region_stat.py`, returns the stored A2/A6 columns and the new columns from the same draw. `src/nsw_causal/region_frames.py` rebuilds each region's covariate frame with no outcome. A script reruns the frozen bootstrap (seed 20261209, 2,000 replicates) on R, R_psid, R_L, R_N and R_P, asserts that it reproduces every stored column, and only then writes the new replicates and `results/new_estimates.md`. A second script refits A5 on R and R_psid. The report gains reading blocks beside the sections they qualify.

**Tech Stack:** Python 3.13, uv, Polars 2.x, NumPy, SciPy, NumPyro with `jax.random.key`, ArviZ 1.x, pytest, ruff.

**Spec:** `specs/nsw-benchmark.md` (R1–R4, R13–R17; Verification bullets on DEVIATIONS rows, the freeze diff, *exploratory* labels, "The doubly robust A6 equals the frozen A6 when the outcome-change regression is set to zero", "The pseudo-treated bias, the frozen bias and the imbalance gap satisfy their identity to rounding", the reference list and the checks). Roadmap: `specs/nsw-benchmark-roadmap.md`, Stage 3. Stage 2 inputs: `specs/plans/completed/4-nsw-benchmark.md`, "Handoff to later stages", Stage 3 bullet.

## Global Constraints

- R1: a row in `reports/nsw/DEVIATIONS.md` ("After G5") is committed before each analysis runs, and before any outcome load. Each outcome load appends one line to `reports/nsw/ACCESS_LOG.md`. Every new number carries *exploratory* and names its region (R, R_psid, R_L, R_N, R_P). No new number has a frozen verdict, so every verdict here is *exploratory*.
- Do not edit `DESIGN_FREEZE.md`, `DESIGN_MEMO.md`, `BLINDED_STATEMENT.md`, the predictions, any region file, any existing results file or parquet, any notebook, any existing script, or any existing module in `src/nsw_causal/`. New code goes in new files. Private helpers may be imported read-only (`a5._linear_part`, `a5._diagnostics`), as plan 4 imported `sensitivity._smallest_lambda`.
- R2, same population: within a contrast, the estimate, the benchmark and the bias come from one region and one replicate. R_P results are printed beside R results, with no difference taken between regions.
- R3: Sant'Anna and Zhao (2020) is cited only after a full read (Task 1). R14's form is used on its algebra, with no citation. The unread leads of R3 (Duan, Manning and Mullahy among them) are not cited for the retransformation check.
- R4: the PSID-1 placebo stays withheld. R_P,psid is not used (D1).
- Units: estimator code and parquets in \$1,000s, results files in dollars. δ = 3.4 (`verdicts.DELTA`), `readings.DELTA_NET` = 1.35 (*confirm*).
- Bootstrap reused unchanged: `bootstrap.stratified_bootstrap`, 2,000 replicates, seed 20261209, groups `treated`, `control`, `comparison` from `realdata.bootstrap_groups`. Intervals and SD by `realdata.summarize_boot`. A failure is any of `sampledef.FAILURES` (it includes `LinAlgError`). G10: an estimate with more than 20 failed replicates gets no reading.
- A5 seeds (freeze §6.2, line 254–255): Normal fit 20261210, its control mean 20261211; two-part fit 20261213, its control mean 20261214; NUTS 1000 warmup, 1000 samples, 4 chains, sequential. New seeds for the R17 check only: fit 20261215, control mean 20261216 (no existing use, checked by `grep -rn -E '2026121[56]' src scripts notebooks tests`).
- Results headers stamp branch SHAs, so this branch merges with a merge commit, never a squash or a rebase (plan 4, Handoff).
- Style: ruff, two-space indent, single quotes, line length 100, Polars method-style expressions.

## Review Focus

1. A region frame rebuilt differently from its notebook (column order, LaLonde rows, a dropped term), so the new columns sit on different draws than the stored ones. Expected: the script stops before writing unless every stored column of the region's parquet reproduces with the same NaN pattern within 1e-10. Pinned in Task 3 Step 1 (`test_region_sizes_match_record`) and Task 4 Step 4 (assert 1).
2. A small control group makes the controls' outcome regression singular in a replicate (R_psid has 69 retained controls). Expected: that replicate gets NaN and `fail_or = 1`, the run goes on, and the failure count prints beside the estimate. Pinned in Task 2 Step 1 (`test_stat_counts_a_singular_control_fit`).
3. The identity of R13 holds by construction only if the gap is computed as a difference of the two biases. Expected: the gap is `cm_pt − cm_A2` from the two fits, and `b_A2 = b_pt + gap_pt` is checked per replicate and on the printed dollars. Pinned in Task 2 Step 1 (`test_stat_identities`) and Task 4 Step 4 (assert 3).
4. The outcome loads add an unexpected row, or the LaLonde files are read with no log row. Expected: exactly three new `granted` rows with the pinned samples and purposes, and the old log is a byte prefix of the new one. Pinned in Task 4 Step 4 (assert 5).
5. The retransformation check fails to reduce to the frozen two-part model. Expected: with all variance slopes at 0, the per-man mean equals `expit(η) · exp(μ + σ²/2)`. Pinned in Task 5 Step 1 (`test_het_mean_reduces_to_constant_variance`).

## Decisions

Plan approved by Lowell at plan review on 2026-12-08, with the three defaults below.

- **D1** (Lowell, plan review, 2026-12-08): R13, R14 and R15 run on R, R_psid, R_L and R_N, as plan 4 D1 added R_N. R16 runs on R_P only, not R_P,psid, which holds the withheld placebo and 44 failed pre-trend replicates. R17 runs on R and R_psid, the two regions where A5 ran. The retransformation check runs on R only, because it targets the −\$1,488. Applied in: Global Constraints, Task 3, Task 4, Task 5, Task 6.
- **D2** (Lowell, plan review, 2026-12-08): the doubly robust A6 gets the readings of a verdict arm: the verdict at δ, R5, R6 and R11. The pseudo-treated bias, the adjusted benchmark and the A2 and A6 biases against it are reported with intervals and no verdict. Applied in: Task 4.
- **D3** (Lowell, plan review, 2026-12-08): the R17 variance model is log σᵢ = s₀ + zᵢ · s, on the two-part model's standardized basis z, with s₀ ~ Normal(log 0.494, 0.5), centered at the median of the frozen HalfNormal(0.73), and each slope ~ Normal(0, 0.05) per standard deviation of its basis term. Lowell's original draft had Normal(log 0.58, 0.75) and Normal(0, 0.25), centered at the frozen prior's mean; the prior predictive check of Task 5 Step 3 (2026-12-08) showed that this prior puts a 99th-percentile earnings of \$10.9M in the 95th-percentile draw. Narrowing the scales alone, with the center at log 0.58, still left the median-draw tail 11% heavier than the frozen prior's. Lowell chose to center at the median, which passes the gate at the pinned seed (median draw \$79,900 against \$81,300; 95th percentile \$413,000 against \$564,000) and misses by \$300 at the median on one of the four other seeds. The gate of Task 5 Step 3 reads: no heavier predictive tail than the frozen two-part prior. Applied in: Task 5.

---

### Task 1: Read and record Sant'Anna and Zhao (R3)

**Files:**
- Modify: `specs/nsw-refrences.md` (append in the file's style)

**Interfaces:**
- Produces: one entry for Sant'Anna, P. H. C., and Zhao, J. (2020). Doubly robust difference-in-differences estimators. *Journal of Econometrics* 219(1), 101–122 (arXiv 1812.01723). It states what was read, how and when, and gives locators for: the panel-data DR estimator τ^dr and its weights w₁ = D / E[D] and w₀ = (p(X)(1 − D) / (1 − p(X))) / E[p(X)(1 − D) / (1 − p(X))]; the outcome model μ₀,Δ(X) for the change among the untreated; the double-robustness property; and how the "improved" DR estimator differs. Task 2 cites only these facts.

- [x] **Step 1: Resolve the citation** with OpenAlex or Crossref: title, authors, year, volume, pages.
- [x] **Step 2: Read the work in full** (arXiv full text or a legal open copy). Check that the panel estimator's control mean is mean over treated men of μ̂₀,Δ(X) plus the normalized-odds-weighted mean of ΔY − μ̂₀,Δ(X) over comparison men. If it is not, stop and report: Task 2's formula depends on it.
- [x] **Step 3: Write the entry.** No *confirm* when read in full. If it cannot be read in full, mark it *confirm*, cite it only beside *confirm*, and list it in the task report.
- [x] **Step 4: Commit**

```bash
git add specs/nsw-refrences.md
git commit -m "docs(refs): add Sant'Anna and Zhao (2020)"
```

### Task 2: Pure estimators and the replicate statistic (R13–R16)

**Files:**
- Create: `src/nsw_causal/dr.py`, `src/nsw_causal/benchmarks.py`, `src/nsw_causal/region_stat.py`
- Test: `tests/test_dr.py`, `tests/test_benchmarks.py`, `tests/test_region_stat.py`

**Interfaces:**
- Consumes: `arms.a2_odds`, `arms.a1_linear`, `arms.ArmFit`, `sampledef.FAILURES`.
- Produces, `dr.py`: `a6_dr(phi_d_t: np.ndarray, phi_d_c: np.ndarray, dy_c: np.ndarray, *, beta: np.ndarray | None = None) -> ArmFit`. With `beta=None`, β̂ is least squares of `dy_c` on `phi_d_c`. The control mean is `phi_d_t.mean(0) @ beta + w @ (dy_c - phi_d_c @ beta)`, with `w` the A2 odds weights on phi_D. `arm='A6DR'`, `info={'beta': beta, 'prediction': ..., 'correction': ...}`, `se_if` as `arms.a4_augmented`. Docstring cites Task 1's entry.
- Produces, `benchmarks.py`: `adjusted_benchmark(phi_t: np.ndarray, phi_c: np.ndarray, y_t: np.ndarray, y_c: np.ndarray) -> float`: `y_t.mean() - arms.a1_linear(phi_t, phi_c, y_c).control_mean`, the treated mean minus the controls' least-squares prediction averaged over the treated men. `pseudo_treated_mean(phi_c: np.ndarray, phi_k: np.ndarray, y_k: np.ndarray) -> float`: `arms.a2_odds(phi_c, phi_k, y_k).control_mean`, the comparison men reweighted to the controls' covariates. The module docstring states that the adjusted benchmark is not `bench_adj` (the pooled regression of plan G9, which R14 rejects for bias contrasts) and that no source is cited for it (R14).
- Produces, `region_stat.py`: `region_stat(basis: np.ndarray, basis_d: np.ndarray, y: np.ndarray, re75: np.ndarray) -> Stat` (`Stat` as in `realdata`). Per draw it returns every key of `sampledef.a2_a6_stat` with the same values, plus:

| key | value |
|---|---|
| `cm_pt`, `fail_pt` | `pseudo_treated_mean(basis[c], basis[k], y[k])` |
| `b_pt` | `ybar_c - cm_pt` |
| `gap_pt` | `cm_pt - cm_A2` (from the two fits, not from the biases) |
| `bench_or`, `fail_or` | `adjusted_benchmark(basis[t], basis[c], y[t], y[c])` |
| `b_or_A2`, `b_or_A6` | `att_A2 - bench_or`, `att_A6 - bench_or` |
| `cm_A6DR`, `att_A6DR`, `b_A6DR`, `fail_A6DR` | `a6_dr(basis_d[t], basis_d[k], dy[k])`; `att = ybar_t_dy - cm`; `b = att - bench` |
| `ybar_t_dy` | treated mean of `y - re75` |

Each fit catches `FAILURES` on its own: NaN in its keys and `fail_<key> = 1.0`, the others untouched.

- [x] **Step 1: Write the failing tests.** Fixture: `rng = np.random.default_rng(0)`; 40 treated, 50 control and 300 comparison men; `x` standard normal (2 columns), `basis = [1, x]`, `basis_d = basis`, `re75` uniform(0, 5), `y` = 2 + x @ (1, −1) + noise; groups as `realdata.bootstrap_groups` keys.
> Deviation: `test_pseudo_treated_mean_balances_the_controls` asserted exact odds-weighted balance, which holds for inverse probability tilting but not for frozen A2 (logit maximum likelihood). Its assertion is now the logit score identity plus approximate balance at abs=1e-2 (ledger ruling, spec line 52).

```python
def test_a6_dr_with_zero_beta_is_frozen_a6():
  fit = a6_dr(bt, bk, dyk, beta=np.zeros(bt.shape[1]))
  assert fit.control_mean == pytest.approx(arms.a6_cdid(bt, bk, dyk).control_mean, abs=1e-12)

def test_a6_dr_is_doubly_robust():
  # linear true change model, weights from a deliberately wrong basis (intercept only for the
  # logit): DR recovers the treated-covariate mean of the true model, plain odds weighting does not
  assert abs(dr_wrong_weights - truth) < 0.05 and abs(a6_wrong_weights - truth) > 0.3

def test_adjusted_benchmark_intercept_only_is_the_difference_in_means():
  ones_t, ones_c = np.ones((40, 1)), np.ones((50, 1))
  assert adjusted_benchmark(ones_t, ones_c, yt, yc) == pytest.approx(yt.mean() - yc.mean())

def test_pseudo_treated_mean_balances_the_controls():
  w = arms.a2_odds(bc, bk, yk).weights
  assert w @ bk[:, 1:] == pytest.approx(bc[:, 1:].mean(0), abs=1e-6)  # logit score equations

def test_stat_reproduces_a2_a6_stat():
  new, old = region_stat(...)(groups), sampledef.a2_a6_stat(...)(groups)
  assert all(new[k] == old[k] or (math.isnan(new[k]) and math.isnan(old[k])) for k in old)

def test_stat_identities():
  out = region_stat(...)(groups)
  assert out['b_A2'] == pytest.approx(out['b_pt'] + out['gap_pt'], abs=1e-12)
  assert out['b_or_A2'] - out['b_A2'] == pytest.approx(out['bench'] - out['bench_or'], abs=1e-12)

def test_stat_counts_a_singular_control_fit():
  # every drawn control has the same x: the controls' regression is singular
  out = region_stat(...)({'treated': t, 'control': np.repeat(c[:1], 50), 'comparison': k})
  assert out['fail_or'] == 1.0 and math.isnan(out['bench_or']) and out['fail_A2'] == 0.0
```

- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_dr.py tests/test_benchmarks.py tests/test_region_stat.py -v`. Expected: FAIL with `ModuleNotFoundError`.
- [x] **Step 3: Implement the interfaces above.** Build the wrong-weights case of `test_a6_dr_is_doubly_robust` so that comparison men differ from treated men in `x`; if the 0.05 and 0.3 margins do not hold at the fixture size, raise the sample size, not the margins.
> Deviation: `adjusted_benchmark` raises `LinAlgError` on a rank-deficient control regression, so a singular replicate counts as `fail_or = 1`.
- [x] **Step 4: Run the tests to see them pass.** Run: `uv run pytest tests/test_dr.py tests/test_benchmarks.py tests/test_region_stat.py -v && uv run ruff check src tests && uv run ruff format --check .`. Expected: PASS, no ruff findings.
- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/dr.py src/nsw_causal/benchmarks.py src/nsw_causal/region_stat.py tests/test_dr.py tests/test_benchmarks.py tests/test_region_stat.py
git commit -m "feat(estimators): add the doubly robust A6, the adjusted benchmark and the pseudo-treated mean"
```

### Task 3: Region frames with no outcome

**Files:**
- Create: `src/nsw_causal/region_frames.py`
- Test: `tests/test_region_frames.py`

**Interfaces:**
- Consumes: `nsw.load_covariates`, `realdata.load_region`, `realdata.retained_frame`, `realdata.bootstrap_groups`, `sampledef.NO74_PHI`, `sampledef.NO74_PHI_D`, `design.CONFIG`.
- Produces: `@dataclass(frozen=True) class RegionSpec` with `name`, `region_file`, `region_sha256`, `nsw_source` (`'dw'` or `'lalonde'`), `comparison` (`'cps'` or `'psid'`), `phi_terms`, `phi_d_terms`, `stored_boot` (file name in `reports/nsw/results/`) and `sizes: dict[str, int]`; and `REGIONS: dict[str, RegionSpec]`:

| name | region file, SHA-256 (source) | NSW source | phi, phi_D | stored replicates | treated / control / comparison |
|---|---|---|---|---|---|
| R | `region_cps.parquet`, `realdata.REGION_DIGESTS` | dw | `CONFIG` | `boot_r_cps_step6.parquet` | 154 / 204 / 3,979 |
| R_psid | `region_psid.parquet`, `cfb70c1b…86be` (`psid.md:14`) | dw | `CONFIG` | `boot_r_psid.parquet` | 64 / 69 / 857 |
| R_L | `region_lalonde_cps.parquet`, `1db7de9e…5911` (`lalonde.md:9`) | lalonde | `NO74_PHI`, `NO74_PHI_D` | `boot_r_lalonde.parquet` | 267 / 378 / 7,951 |
| R_N | `region_dw_no74_cps.parquet`, `f1b9b9b2…8e58` (`dw_no74.md:10`) | dw | `NO74_PHI`, `NO74_PHI_D` | `boot_r_dw_no74.parquet` | 161 / 217 / 5,230 |
| R_P | `region_placebo_cps.parquet`, `realdata.REGION_DIGESTS` | dw | `CONFIG` | `placebo_boot.parquet` | 154 / 207 / 6,547 |

  Copy the full digests from the cited lines.
- Produces: `covariate_frame(spec: RegionSpec) -> pl.DataFrame`: the retained frame in `retained_frame` order, built as the notebook that wrote the region built it (`nsw_08_psid.py` for R_psid, `nsw_10_lalonde.py` `lalonde_covariates` and `FRAME_COLUMNS` for R_L, `nsw_11_dw_no74.py` `FRAME_COLUMNS` for R_N). It checks the raw-file digests against their `SHA256SUMS` and raises `ValueError` if the frame has a `re78` column. `read_lalonde_outcomes() -> dict[str, np.ndarray]` returns the LaLonde files' last column in \$1,000s; it is the only function here that reads an outcome, and it writes no log row (the caller does, Task 4).

- [x] **Step 1: Write the failing tests.**

```python
@pytest.mark.parametrize('name', list(REGIONS))
def test_region_sizes_match_record(name):
  frame = covariate_frame(REGIONS[name])
  sizes = {k: v.size for k, v in bootstrap_groups(frame).items()}
  assert sizes == REGIONS[name].sizes
  assert 're78' not in frame.columns

def test_no74_regions_have_no_re74_terms():
  for name in ('R_L', 'R_N'):
    assert not {'re74', 're74_2', 'u74'} & set(REGIONS[name].phi_terms + REGIONS[name].phi_d_terms)

def test_a_wrong_digest_stops():
  with pytest.raises(RegionDigestError):
    covariate_frame(dataclasses.replace(REGIONS['R_N'], region_sha256='0' * 64))
```

- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_region_frames.py -v`. Expected: FAIL with `ModuleNotFoundError`.
- [x] **Step 3: Implement the interfaces above.**
> Deviation: `RegionDigestError` is imported from `realdata`, and the raw-file digests are checked against `SHA256SUMS`. A review fix made the covariate path read the LaLonde files with `usecols` that leave out `re78`.
- [x] **Step 4: Run the tests to see them pass.** Run: `uv run pytest tests/test_region_frames.py -v && uv run ruff check src tests`. Expected: PASS. `git diff --stat reports/nsw/ACCESS_LOG.md` prints nothing.
- [x] **Step 5: Commit**

```bash
git add src/nsw_causal/region_frames.py tests/test_region_frames.py
git commit -m "feat(regions): rebuild the region frames without outcomes"
```

### Task 4: The new estimates on five regions (R13–R16)

**Files:**
- Modify: `reports/nsw/DEVIATIONS.md` (four rows)
- Create: `scripts/nsw_new_estimates.py`
- Create: `reports/nsw/results/new_estimates.md` and `reports/nsw/results/boot_new_<region>.parquet` for each of R, R_psid, R_L, R_N, R_P (written by the script)
- Test: `tests/test_new_estimates.py` (loads the script by `importlib`, as `tests/test_second_readings.py` does)

**Interfaces:**
- Consumes: Tasks 2 and 3; `realdata.placebo_stat`, `realdata.outcome_vector`, `realdata.summarize_boot`, `verdicts.bias_verdict`, `readings` (all rules), `nsw.load_outcomes`, `nsw.log_access`.
- Produces: `PRETREND: dict[str, tuple[tuple[float, float], int] | None]`, transcribed with sources: R and R_P → `((-1.07417, 0.159327), 0)` (`pretrend.md:20`), R_psid → `((-3.22795, -0.818625), 44)` (`psid.md:176`), R_L and R_N → None.
- Produces: `load_new(region: str) -> pl.DataFrame` (reads `boot_new_<region>.parquet`) and `load_stored(region: str) -> pl.DataFrame` (reads `REGIONS[region].stored_boot`).
- Produces: `dr_readings(region: str, summary: pl.DataFrame, draws: pl.DataFrame) -> dict[str, object]`, from the new parquet only (no hand-copied points): the verdict at δ and its R5 label, the verdicts at `DELTA_NET` and at `sign_preserving_delta(bench point)`, `effect_in_ci`, `standardized_difference` with `n_used`, `std_diff_agrees`, and `pretrend_gate`. With more than 20 failed replicates every reading reads `withheld: <n> failed replicates (G10)`.
- Produces: `main()`. Three outcome loads, in this order: `nsw.load_outcomes(('treated', 'control', 'cps'), PURPOSE)` (serves R, R_N, R_P, and the CPS rows of R_L), `nsw.load_outcomes(('treated', 'control', 'psid'), PURPOSE)` (R_psid), and `read_lalonde_outcomes()` preceded by `nsw.log_access(REPO_ROOT, ('lalonde treated', 'lalonde control'), PURPOSE, 'granted')` (R_L), with `PURPOSE = 'post-G5 exploratory new estimators (R13-R16)'`.

- [x] **Step 1: Write the failing tests** (they read the committed parquets; they are written in Step 5).

```python
def test_new_parquets_reproduce_stored_columns():
  for name, spec in REGIONS.items():
    if name == 'R_P':
      continue
    new, old = script.load_new(name), script.load_stored(name)
    for col in ('bench', 'ybar_c', 'cm_A2', 'att_A2', 'b_A2', 'cm_A6', 'att_A6', 'b_A6'):
      assert_frame_equal(new.select(col), old.select(col), abs_tol=1e-10)

def test_r_p_draws_are_the_placebo_draws():
  assert_frame_equal(script.load_new('R_P').select('delta_p'), script.load_stored('R_P').select('delta_p'), abs_tol=1e-10)

def test_identity_on_every_replicate():
  for name in REGIONS:
    d = script.load_new(name).drop_nans(['b_A2', 'b_pt'])
    assert (d['b_A2'] - d['b_pt'] - d['gap_pt']).abs().max() < 1e-10

def test_dr_readings_r_psid_not_supported():
  assert script.dr_readings('R_psid', ...)['pretrend'] == readings.NOT_SUPPORTED
```

- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_new_estimates.py -v`. Expected: FAIL (the script does not exist).
- [x] **Step 3: Add the DEVIATIONS rows and commit them before any load.** Four rows, dated the run day, each with change, files, timing (after G5, all outcomes open), reason and label *exploratory*: R13 (the pseudo-treated bias on R, R_psid, R_L and R_N, A2's method, joint replicates), R14 (the adjusted benchmark on the same regions, not `bench_adj`), R15 (the doubly robust A6 on the same regions, seed 20261209), R16 (A6 and the doubly robust A6 on R_P, with the benchmark recomputed on R_P, which needs the controls' RE78 on R_P). Name the three loads above in the R13 row, and state that one load serves several analyses. Commit: `docs(deviations): log the Stage 3 estimators before their outcome loads`.
> Deviation: the R13 row was narrowed in place after the loads, to name the 13 columns that assert 1 compares (303ae19). The change touches no number and no date.
- [x] **Step 4: Implement `scripts/nsw_new_estimates.py`.** Record the `ACCESS_LOG.md` bytes and the SHA-256 of every `data/processed/nsw/*.parquet` before any load. For each region: `covariate_frame`, outcomes by `outcome_vector` (LaLonde rows built as `nsw_10_lalonde.py` builds them), `basis = phi(frame, spec.phi_terms)`, `basis_d = phi(frame, spec.phi_d_terms)`, then `stratified_bootstrap(groups, stat, 2000, seed=20261209)` with `stat = region_stat(...)`, and on R_P the stat merged with `realdata.placebo_stat(frame)`. Point values from `stat(groups)`. Before anything is written, assert:
> Deviation: `region_stat` also runs on R_P, so `boot_new_R_P.parquet` stores A2, R13 and R14 columns that nothing reports (disclosed in the R16 row of `DEVIATIONS.md`, 1b7eefd). The placebo statistic's `fail_A2` is kept under a new name. Point values sit in each parquet's metadata as JSON.
  1. Every column named in `test_new_parquets_reproduce_stored_columns` equals the stored parquet per replicate, same NaN pattern, within 1e-10. On R_P, `delta_p` equals `placebo_boot.parquet`.
  2. `b_A6DR` with β = 0 equals `b_A6`: recompute on the full groups with `a6_dr(..., beta=0)`, within 1e-12 (the Verification reduction on real data).
  3. `b_A2 = b_pt + gap_pt` per replicate and at the point within 1e-10, and on the printed dollars: the three printed values come from the same unrounded numbers, and the printed `b_A2` minus printed `b_pt` minus printed gap is at most 0.01 in size.
  4. `bench_or` differs from `bench_adj` where `bench_adj` exists (R, R_psid), so the two are not confused. Print both.
  5. The old access log is a byte prefix of the new one, with exactly three new rows: `treated, control, cps`, `treated, control, psid` and `lalonde treated, lalonde control`, each `granted` with `PURPOSE`.
  6. Every `data/processed/nsw/*.parquet` has the same SHA-256 as before.

  Then write the five parquets and `new_estimates.md`: a header (command, git SHA, packages, raw and region digests, the three loads, *exploratory*, the statement that `bench_or` is not `bench_adj`, the Task 1 citation for R15, no citation for R14), and one section per requirement. R13: per region, frozen b̂ of A2, pseudo-treated b̂ and the gap, each with 90% and 95% intervals and failed counts, beside a line that the gap measures chance imbalance between the two experimental arms. R14: `bench` and `bench_or` side by side, and `b_or_A2`, `b_or_A6` beside the frozen `b_A2`, `b_A6`, with no verdict. R15: frozen A6 beside the doubly robust A6 (ATT, b̂, intervals, failed counts) and `dr_readings`. R16: on R_P, the benchmark, A6 and the doubly robust A6 with `dr_readings`, beside the R rows, with no difference between regions. Dollars in the tables.
- [x] **Step 5: Run the script.** Run: `uv run python scripts/nsw_new_estimates.py`. Expected: all asserts pass; the files are written. If an assert fails, stop and report; do not tune.
- [x] **Step 6: Run the tests.** Run: `uv run pytest tests/test_new_estimates.py -v`. Expected: PASS.
- [x] **Step 7: Commit**

```bash
git add scripts/nsw_new_estimates.py tests/test_new_estimates.py reports/nsw/results/new_estimates.md reports/nsw/results/boot_new_*.parquet reports/nsw/ACCESS_LOG.md
git commit -m "feat(estimates): run the Stage 3 estimators on five regions"
```

### Task 5: A5 under both models and the retransformation check (R17)

**Files:**
- Modify: `reports/nsw/DEVIATIONS.md` (one row)
- Create: `src/nsw_causal/a5_het.py`, `scripts/nsw_a5_both.py`
- Create: `reports/nsw/results/a5_both.md` (written by the script)
- Test: `tests/test_a5_het.py`

**Interfaces:**
- Consumes: `a5.basis_scaling`, `a5.two_part_priors`, `a5._linear_part`, `a5._diagnostics`, `a5.fit_a5`, `a5.a5_control_mean`, `a5.A5Fit`, `design.A5_PRIORS`, `region_frames` (Task 3).
- Produces: `a5_two_part_het_model(phi_c, y_c, priors, *, scaling=None) -> None`: `a5_two_part_model` with `amount_sigma` replaced by σᵢ = exp(`_linear_part('log_sigma', z, ...)`), priors of D3. `het_mean(logit_coef: np.ndarray, amount_coef: np.ndarray, log_sigma_coef: np.ndarray, phi_t: np.ndarray) -> np.ndarray`: (draws, n_t) values of `expit(phi_t @ logit) * exp(phi_t @ amount + exp(2 * phi_t @ log_sigma) / 2)`. `fit_a5_het(phi_t, phi_c, y_c, priors, seed, num_warmup=1000, num_samples=1000, num_chains=4) -> A5Fit` with `model='two_part_het'`, `sigma_draws` the comparison-mean σ, and `mu_t_draws = het_mean(...)`.

- [x] **Step 1: Write the failing tests.** Before writing them, read the `bayesian-workflow` skill and the ArviZ 1.x documentation for `rhat` and `ess`.
> Deviation: the slow test recovers a slope of 0.513 against a true 0.6, inside the plan's 0.3 to 0.9 margin, because the slope prior N(0, 0.05) shrinks it.

```python
def test_het_mean_reduces_to_constant_variance():
  # log_sigma_coef = (log s, 0, ..., 0): the frozen two-part retransformation
  out = het_mean(logit, amount, np.column_stack([np.full(d, np.log(s)), np.zeros((d, p - 1))]), phi_t)
  expected = expit(logit @ phi_t.T) * np.exp(amount @ phi_t.T + s[:, None] ** 2 / 2)
  assert out == pytest.approx(expected, rel=1e-12)

@pytest.mark.slow
def test_fit_a5_het_recovers_unequal_variance():
  # synthetic two-part data, log sigma = -0.5 + 0.6 x; 2 chains, 500/500, seed 1
  fit = fit_a5_het(...)
  assert 0.3 < posterior_mean_slope < 0.9 and fit.diagnostics['n_divergences'] == 0
```

- [x] **Step 2: Run them to see them fail.** Run: `uv run pytest tests/test_a5_het.py -v -m "slow or not slow"`. Expected: FAIL with `ModuleNotFoundError`.
- [x] **Step 3: Implement `a5_het.py`.** Draw 1,000 prior predictive samples of Y on R's comparison basis (no outcome needed) and report the share of zeros and the 0.5 and 0.99 quantiles beside the frozen two-part prior's, in the task report. If the prior's predictive tail is heavier than the frozen two-part prior's (the 99th percentile of the per-draw q99, compared at the median and the 95th percentile of draws), stop and ask Lowell before changing it.
> Deviation: the gate failed twice. Lowell first chose tighter scales, then centering s0 at the median of the frozen HalfNormal (D3, plan commits 9996999, 97fc4b2). The gate now reads "no heavier tail than the frozen two-part prior", and one of four other seeds misses by \$300.
- [x] **Step 4: Run the tests to see them pass.** Run: `uv run pytest tests/test_a5_het.py -v -m "slow or not slow" && uv run ruff check src tests`. Expected: PASS.
- [x] **Step 5: Add the DEVIATIONS row and commit it before the loads.** Change: A5 under both outcome models with no switch rule on R and R_psid, plus the two-part model with unequal log-scale variance on R only. Two loads, `treated, cps` and `treated, psid`. No control outcome: b̂ uses the retained control mean on record (\$4,871.65, `benchmark.md:26`; \$5,866.21, `psid.md:185`) held fixed, as the frozen A5 line does. Seeds as Global Constraints. Commit: `docs(deviations): log A5 under both models before its outcome loads`.
> Deviation: the final whole-branch review added `scripts/nsw_a5_het_prior.py`, `results/a5_het_prior.md` and their tests, so that the prior-gate figures can be rerun from the repository (no outcome load, no new DEVIATIONS row).
- [x] **Step 6: Implement and run `scripts/nsw_a5_both.py`.** Run: `uv run python scripts/nsw_a5_both.py`. Before writing, assert: the R two-part control-mean row equals `a5.md:24` at six significant digits; the R Normal diagnostics equal `a5.md:33`; the R_psid Normal control-mean row equals `psid.md:251`; two new `granted` rows; processed digests unchanged. Write `a5_both.md`: per region, the control mean and b̂ under the Normal model, the two-part model and (R only) the unequal-variance model, with posterior intervals, diagnostics and **no verdict**, labeled *exploratory*. State the change in b̂ from the two-part model to the unequal-variance model in dollars, and read it plainly with no threshold: it says how much of the −\$1,488 the constant-variance retransformation explains on R.
- [x] **Step 7: Commit**

```bash
git add src/nsw_causal/a5_het.py tests/test_a5_het.py scripts/nsw_a5_both.py reports/nsw/results/a5_both.md reports/nsw/ACCESS_LOG.md
git commit -m "feat(a5): report A5 under both models and the retransformation check"
```

### Task 6: Report text and verification (R13–R17)

**Files:**
- Modify: `reports/nsw/REPORT.md`

**Interfaces:**
- Consumes: `results/new_estimates.md`, `results/a5_both.md`, Task 1's entry.

- [x] **Step 1: Add the blocks.** Each is headed "New estimate (added after the sign-off, *exploratory*)", sits at the end of the section it qualifies, links its results file and names the region of every number. Frozen text stays unchanged.

| REPORT section | Blocks |
|---|---|
| "The benchmark and the verdicts" | R13 and R14 on R; the sentence that `bench_or` is not the pooled `bench_adj` |
| "A2 beside A6 (done-means 3a)" | R15 on R with its readings; R16 on R_P |
| "Arm A5 under the Bayesian reporting rule" | R17 on R, both models and the check |
| "PSID-1" | R13–R15 on R_psid; R17 on R_psid |
| "LaLonde's full male sample" | R13–R15 on R_L |
| "The 2×2 sample decomposition" | R13–R15 on R_N |

- [x] **Step 2: Update the status paragraph** (`REPORT.md:5`), "Deviations", "Commands and runs" and the access-log count: Stage 3 added on the run date, awaiting Lowell's review, five more `granted` rows.
- [x] **Step 3: Run the verification.**

```bash
git diff nsw-design-freeze-v1 -- reports/nsw/DESIGN_FREEZE.md reports/nsw/DESIGN_MEMO.md
(cd data/raw/nsw && shasum -a 256 -c SHA256SUMS)
git diff main --stat -- data/ notebooks/ src/nsw_causal/arms.py src/nsw_causal/a5.py src/nsw_causal/realdata.py src/nsw_causal/sampledef.py src/nsw_causal/readings.py scripts/nsw_second_readings.py
uv run pytest
uv run ruff format --check .
uv run ruff check .
```

Expected: the first and third print nothing, the digests print OK, pytest passes, ruff reports nothing. Check by `grep` that each number added to the report carries *exploratory* and a region name, and that each DEVIATIONS row date is not later than its ACCESS_LOG lines.
- [x] **Step 4: Commit**

```bash
git add reports/nsw/REPORT.md
git commit -m "docs(report): add the Stage 3 estimates beside their frozen counterparts"
```

- [x] **Step 5: Stop for Lowell's sign-off (R4).** Lowell reviews the new blocks and the two results files. The roadmap stage is not ticked before his sign-off.

## Handoff to later stages

Every later stage: the results headers stamp branch SHAs (`new_estimates.md` at 05da363, `a5_both.md` at 8f9a916, `a5_het_prior.md` at 1b7eefd), so a stage branch merges with a merge commit, never a rebase or a squash. Estimator code and parquets are in \$1,000s, and the results files are in dollars.

- **Stage 7 (wording corrections)** consumes "the report sections added by Stages 1–6". As built: six blocks in `reports/nsw/REPORT.md`, each headed "New estimate (added after the sign-off, *exploratory*)" at the end of "The benchmark and the verdicts", "A2 beside A6 (done-means 3a)", "Arm A5 under the Bayesian reporting rule", "PSID-1", "LaLonde's full male sample" and "The 2×2 sample decomposition". Stage 3 lines also sit in the status paragraph, "Deviations", "Commands and runs" and the access-log paragraph. Traps: the old access-log sentence and the "Seeds" list of "Reproducibility" (20261215 and 20261216 are missing) were left unchanged, and page one and "Limitations" have no pointer to Stage 3. Items deferred into this stage: `specs/deferred_items.md`, § 5-nsw-benchmark — 2026-12-08, the first item.
- **Stage 5 (second region)** reuses what Stage 3 built, though its roadmap `Consumes` names only Stage 2. As built: `src/nsw_causal/region_stat.py` (`region_stat`, the replicate statistic with the frozen A2/A6 columns plus the R13 to R15 columns), `src/nsw_causal/dr.py` (`a6_dr`), `src/nsw_causal/benchmarks.py` (`adjusted_benchmark`, `pseudo_treated_mean`), `src/nsw_causal/region_frames.py` (`REGIONS`, `covariate_frame`, one `RegionSpec` per region) and `scripts/nsw_new_estimates.py` (`PRETREND`, `dr_readings`). Traps: `region_stat` and `realdata.placebo_stat` both return `fail_A2`, so rename one when you merge them. `a6_dr` takes `beta` as an array, never a scalar. A new region needs a `RegionSpec` with its digest and sizes, and the covariate path must never parse an outcome column.
- **Stage 4 and Stage 6** consume nothing from this stage as written. Stage 4's bootstrap rerun may need `region_stat` and `scripts/nsw_new_estimates.py`'s reproduction asserts (a stored column must equal the stored replicates within 1e-10, with the same NaN pattern). Stage 6 may reuse `a6_dr` and `adjusted_benchmark` as pure functions.
