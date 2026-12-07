# NSW benchmark, gates G0 to G3: implementation plan

**Status: COMPLETE (2026-12-06)** — executed via subagent-driven-development; deferred items in specs/deferred_items.md

> **For agentic workers:** REQUIRED SUB-SKILL: implement this plan task-by-task via subagent-driven-development (the default) — or executing-plans when your human partner chose inline execution at the handoff. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build everything from the data download to the design freeze: data with digests, an outcome-withholding loader, the data audit, the design memo, the estimators and simulator with Lowell's predictions scored, the design notebook, `DESIGN_FREEZE.md` and its tag on `main`.

**Architecture:** One package, `src/nsw_causal/`. The loader (`nsw.py`) is the only route to outcomes and enforces the locks of spec §6.4 and §8.3. Estimators take NumPy arrays built by one basis function from a Polars frame, so the simulator and the real data use the same code. Lowell's decisions are checkpoint blocks, each gated on a committed file. They are never agent tasks.

**Tech Stack:** Python 3.13, uv (`uv_build`), Polars 2.1.0, NumPy 2.5.5, SciPy 1.18.1, JAX 0.12.1, NumPyro 0.22.0, ArviZ 1.3.0, matplotlib 3.11.2, bartz 0.15.0 (fallback stochtree), pytest, ruff.

**Plan review:** Approved by Lowell as written, defaults F1–F8 included, 2026-12-05.

**Spec:** `specs/nsw-benchmark-spec.md` (version 1, approved 2026-12-05, read at commit 0bfcba1). The plan cites it by section (§). Where they disagree, the spec wins.

## Global Constraints

- Blinding (spec §6.4, §8.3, `CLAUDE.md` "Blinding rules"). These bind every executor and every reviewer:
  - Never `cat`, `head`, `less`, `git show`, `git diff` or profile `data/raw/nsw/*.txt`. Column 10 is `re78`. SHA-256 digests and line counts are allowed.
  - No output of any kind that contains `re78` values or statistics before `reports/nsw/DESIGN_FREEZE.md` exists. Covariates are read only through `nsw_causal.nsw.load_covariates`.
  - No test reads the real files in `data/raw/nsw/`. Tests use synthetic fixtures written to `tmp_path`. Pytest prints compared values when an assertion fails.
  - The only pre-freeze reader of `re78` is `scripts/nsw_g0_reproduce.py`. It runs outside pytest and prints only `PASS <label>` or `FAIL <label>` lines.
  - Do not open, fetch or quote Imbens and Xu's results, the `xuyiqing/lalonde` repository or the tutorial (spec §10, "Read only after G5"). Web searches for Smith–Todd or Dehejia's reply surface those pages: skip them.
- Software pins (spec §4): `jax==0.12.1`, `numpyro==0.22.0`, `polars==2.1.0`, `arviz==1.3.0`, `numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, `bartz==0.15.0`. Python `>=3.13,<3.14`.
- `jax_enable_x64` stays off in every module and test. `bartz` refuses x64 (spec §4). A3 solves in SciPy float64, outside JAX.
- NumPyro uses `jax.random.key`, never `PRNGKey`. Read the ArviZ 1.x docs before writing A5 (spec §4).
- Polars: method-style expressions (`.eq()`, `.sub()`). Sort explicitly after `group_by`, joins and `unpivot`.
- Style: ruff, 2-space indent, single quotes. Notebooks are percent-format `.py` files in `notebooks/nsw_0N_*.py`.
- Earnings enter the basis in \$1,000s (spec §7.2). Raw files and the loader keep dollars.
- Seeds are explicit arguments, recorded in each output. Children come from `numpy.random.SeedSequence(<root>).spawn(n)`.
- Every number or fact in a report is labeled *closed form*, *simulated truth*, *estimate* or *assumption*. Facts from secondary copies are marked *confirm* (spec preamble).
- Same-population rule (spec §6.3): estimate, benchmark and bias in one contrast use one region.
- Do not state in any tracked file why the project exists, which other projects were considered, or who it is for (`CLAUDE.md`). Do not edit `CLAUDE.md` without Lowell's go-ahead.
- Never draft Lowell's predictions or his blinded statement (spec §4).
- Each gate ends with a Lowell checkpoint, then a PR to `main`. The PR opens only after his sign-off is committed, because auto-merge starts when the PR opens. Each gate's work starts on a fresh branch from the updated `main`.
- Every commit step stages by explicit path: the task's **Files** block, its outputs, and `reports/nsw/ACCESS_LOG.md` whenever the loader or the reproduce script ran on real data. Never `git add -A` or `git add .`.
- The freeze lock opens when `reports/nsw/DESIGN_FREEZE.md` exists. Claude drafts it as `reports/nsw/DESIGN_FREEZE.draft.md`. Only Lowell's sign-off commit at Checkpoint L6 renames it (Task 22).
- Region R for PSID-1 is built in the G4–G5 plan (spec §8.4), with the same pipeline and Lowell's PSID $c$.

## Review Focus

1. **Irregular whitespace and scientific notation in the raw files.** The CPS file may hold values like `1.2e+04` and runs of spaces. Expected: all rows parse, and the counts are 185 / 260 / 15,992 / 2,490. Pinned by `test_loader_parses_irregular_whitespace` (Task 3).
2. **A blinded-statement lock that a branch or an uncommitted file can satisfy.** Squash merges leave no branch commit on `main`. Expected: refusal unless `main:reports/nsw/BLINDED_STATEMENT.md` exists in git. Pinned by `test_control_outcome_lock_requires_file_on_main` (Task 3).
3. **A value leak from the reproduce script.** A crash or an assertion in the script prints numbers. Expected: every stdout or stderr line matches `^(PASS|FAIL) [A-Za-z0-9 ().,-]+$`, even when a computation raises. Pinned by `test_reproduce_output_only_pass_fail_on_error` (Task 4).
4. **A3 infeasible on PSID-like data.** Expected: squared terms dropped in the order RE75², RE74², education², age², each drop logged, never a silent non-converged answer. Pinned by `test_a3_fallback_drops_in_order` (Task 13).
5. **Trimming that leaves no NSW men or no comparison men.** Expected: `OverlapError` with the counts, never an estimate on an empty group (`reports/nsw/causal-design.md` §1). Pinned by `test_trim_raises_on_empty_region` (Task 12).

## Decisions

None.

## Defaults flagged for Lowell's review

These settle the brief's flagged default and the choices the spec leaves to the builder. Each holds unless Lowell changes it at plan review.

- **F1. Deadline order (brief).** G2 builds the uncuttable work first: trimming, A0–A4, A5 baseline, bootstrap, scenarios (a), (b), (c), (e), the table and the scoring. The cuttable tail follows, with the first cut last: A6 with scenario (g) (Task 17), the second A5 model (Task 18), scenarios (d) and (f) (Task 19). If time runs out, spec §4's cut order drops (d) and (f) first, then the second A5 model, then A6 with (g).
- **F2. Raw data committed.** The four raw files are committed with `.gitattributes` `-diff -merge`, so `git show` and review diffs never print rows. Ignored data would not follow branches into subagent worktrees.
- **F3. Pre-prediction work.** Spec §7.1 requires predictions "before any estimator runs". Tasks 11 (trimming) and 15 (bootstrap scaffolding) are not estimators, so they may start before Lowell's predictions are committed. Tasks 12 onward wait for the predictions.
- **F4. Simulation intervals.** Spec §8.1 allows a cheaper in-loop interval. Default: normal intervals from influence-function standard errors, with nuisance models treated as known. One validation run uses the full nuisance-refit bootstrap on scenario (a), 200 replications, for A2 and A3. The report states both.
- **F5. Simulation region.** The simulation does not trim. Real covariate rows are pooled, membership is simulated, and truth is the ATT over simulated members. BART stays out of the loop.
- **F6. Tag name.** `nsw-design-freeze-v1`, an annotated tag on the squash commit on `main`.
- **F7. RE78 zero counts and ceiling check.** Spec §6.4 places them "in G3, after the freeze". They run outside this plan, as the first task of the G4–G5 plan. This plan ends at the tag.
- **F8. Plan on `main` before execution.** Once Lowell approves this plan, it goes to `main` through a PR, before the execution session starts, because a fresh worktree branches from `main`.

---

## File map

| Path | Responsibility | Task |
|---|---|---|
| `pyproject.toml`, `uv.lock`, `ruff.toml` | Pinned dependencies and style | 1 |
| `tests/test_env.py` | bartz and JAX smoke checks | 1 |
| `scripts/nsw_download.sh`, `data/raw/nsw/SHA256SUMS`, `.gitattributes` | Data and digests | 2 |
| `src/nsw_causal/nsw.py` | Loader, locks, access log | 3 |
| `scripts/nsw_g0_reproduce.py` | Published-figure pass/fail | 4 |
| `src/nsw_causal/audit.py` | Covariate audit functions | 5 |
| `src/nsw_causal/trim.py` | BART and logistic membership fits, region rules | 6, 11 |
| `notebooks/nsw_01_audit.py`, `reports/nsw/DATA_AUDIT.md` | Audit run and write-up | 7 |
| `src/nsw_causal/design.py` | Q2 branch config, basis term lists | 8 |
| `src/nsw_causal/basis.py` | $\phi(X)$ builder | 8 |
| `reports/nsw/DESIGN_MEMO.md` | Memo | 9, 10 |
| `src/nsw_causal/a5.py` | NumPyro posterior standardization | 10, 14, 18 |
| `src/nsw_causal/arms.py` | A0–A4, A6 control-mean estimators | 12, 13, 17 |
| `src/nsw_causal/calibrate.py` | A3 solver and fallback | 13 |
| `src/nsw_causal/bootstrap.py` | Stratified bootstrap with fixed region | 15 |
| `src/nsw_causal/simulate.py` | Scenario DGPs (a)–(g) | 16, 17, 19 |
| `src/nsw_causal/simrun.py`, `scripts/nsw_sim.py` | Replication harness and CLI | 16 |
| `reports/nsw/sim/` | Simulation tables | 16–20 |
| `notebooks/nsw_02_design.py`, `reports/nsw/figures/` | Design stage on real covariates | 21 |
| `reports/nsw/DESIGN_FREEZE.md` | Freeze record | 22 |
| `reports/nsw/ACCESS_LOG.md` | Outcome-access trail, written by the loader | 3 |

Shared frame schema (produced by Task 3, used everywhere). Column order is fixed:

`sample: Enum['treated','control','cps','psid']`, `s: Int8` (1 for NSW), `a: Int8` (1 for treated), `age, educ: Float64`, `black, hisp, married, nodegree: Int8`, `re74, re75: Float64` (dollars), `u74, u75: Int8`, `row: UInt32` (0-based line number in its file).

---

## Gate G0: data, audit, loader, tests

### Task 1: Environment, pins and the bartz smoke test

**Files:**
- Modify: `pyproject.toml`
- Create: `ruff.toml`, `uv.lock`, `tests/__init__.py`, `tests/test_env.py`

**Interfaces:**
- Produces: a locked environment; the bartz import path and the accepted `y_train` dtype, recorded in a docstring at the top of `tests/test_env.py` for Task 6.

- [x] **Step 1: Add the dependencies**

Run: `uv add jax==0.12.1 numpyro==0.22.0 polars==2.1.0 arviz==1.3.0 numpy==2.5.5 scipy==1.18.1 matplotlib==3.11.2 bartz==0.15.0` then `uv add --dev pytest ruff`.
Expected: `uv.lock` written, no resolver error. If bartz fails to resolve, stop and record the error for Task 6's fallback decision.

- [x] **Step 2: Write `ruff.toml`**

`indent-width = 2`, `line-length = 100`, `[format] quote-style = 'single'`, `[lint] select = ['E', 'F', 'I', 'B', 'UP']`. Add `[tool.pytest.ini_options]` to `pyproject.toml` with `markers = ['slow: runs longer than 30 s']` and `addopts = '-m "not slow"'`.

- [x] **Step 3: Write the failing smoke tests**

```python
def test_jax_x64_off():
  import jax
  assert not jax.config.jax_enable_x64

def test_jax_random_key():
  import jax
  k = jax.random.key(0)
  assert jax.random.normal(k, (3,)).shape == (3,)

def test_bartz_pbart_smoke():
  # 500 rows, 5 features, y from a known probit; posterior-mean
  # probabilities correlate with the truth.
  ...
  assert fit.prob_train.shape == (ndpost, 500)
  assert np.corrcoef(fit.prob_train_mean, p_true)[0, 1] > 0.7
```

`test_bartz_pbart_smoke` uses `mc_gbart(x_train, y_train, type='pbart', ndpost=200, nskip=200, mc_cores=2, seed=0)`. Check the transposition convention (`x_train` features by rows or rows by features) in the bartz source, and record it.

- [x] **Step 4: Run the tests**

Run: `uv run pytest tests/test_env.py -v`
Expected: 3 passed. If the bartz test fails on import or API, find the public import path and the `y_train` dtype (bool, int or float) in the installed source, fix the test, and record both in the module docstring.

- [x] **Step 5: Run ruff and commit**

Run: `uv run ruff format --check . && uv run ruff check .` — expected: no findings.

```bash
git add pyproject.toml uv.lock ruff.toml tests/
git commit -m "build: pin G0 dependencies and add bartz smoke test"
```

### Task 2: Download the data and record digests

**Files:**
- Create: `scripts/nsw_download.sh`, `.gitattributes`, `data/raw/nsw/SHA256SUMS`, `data/raw/nsw/{nswre74_treated,nswre74_control,cps_controls,psid_controls}.txt`

- [x] **Step 1: Write `.gitattributes` first**

```
data/raw/nsw/*.txt -diff -merge linguist-generated=true
data/processed/nsw/** -diff -merge linguist-generated=true
```

Commit it alone, before any data file exists: `git commit -m "build: mark NSW data files as binary for diffs"`.

- [x] **Step 2: Write `scripts/nsw_download.sh`**

The script uses `set -euo pipefail` and downloads each of the four lower-case names from `https://users.nber.org/~rdehejia/data/` with `curl --fail --silent --show-error -o`. If a lower-case URL fails, it tries the upper-case name and keeps the lower-case local name. It writes `shasum -a 256` output to `data/raw/nsw/SHA256SUMS`, then prints `wc -l` for each file. It prints nothing else from the files.

- [x] **Step 3: Run it**

Run: `bash scripts/nsw_download.sh`
Expected line counts: 185, 260, 15992, 2490. A file without a trailing newline shows one less: then check with `awk 'END{print NR}'`, which prints only a count.
If the host is unreachable, go to **Checkpoint L0**.

> **Checkpoint L0 (Lowell, only if Step 3 cannot reach the host).** Lowell runs `bash scripts/nsw_download.sh` from his own shell (spec §4, Network). Gate: `data/raw/nsw/SHA256SUMS` exists with four lines. Then continue at Step 4.

- [x] **Step 4: Verify the digests and commit**

Run: `shasum -a 256 -c data/raw/nsw/SHA256SUMS` — expected: 4 `OK`. Run `git check-attr diff data/raw/nsw/cps_controls.txt` — expected: `diff: unset`.

```bash
git add scripts/nsw_download.sh data/raw/nsw/
git commit -m "data: add the four Dehejia NSW files with SHA-256 digests"
```

Record in the commit body: the download date, the URLs that resolved (lower- or upper-case), and the host the download ran from.

> Deviation: the digest check runs as `(cd data/raw/nsw && shasum -a 256 -c SHA256SUMS)`, because `SHA256SUMS` keeps bare file names (ledger ruling, Task 2).

### Task 3: Loader with locks and an access log

**Files:**
- Create: `src/nsw_causal/nsw.py`, `tests/test_nsw_loader.py`, `tests/conftest.py`

**Interfaces:**
- Produces:
  - `SAMPLES: tuple[str, ...] = ('treated', 'control', 'cps', 'psid')`
  - `FILES: dict[str, str]` from sample to file name.
  - `class BlindingError(RuntimeError)`
  - `load_covariates(samples: Sequence[str], root: Path = REPO_ROOT) -> pl.DataFrame`. It returns the shared frame schema, rows sorted by (`sample` in `SAMPLES` order, `row`). It never reads column 10.
  - `load_outcomes(samples: Sequence[str], purpose: str, root: Path = REPO_ROOT) -> pl.DataFrame`. Columns `sample, row, re78`. It raises `BlindingError` unless the locks pass, and it logs every call, refusals included.
  - `freeze_lock_open(root: Path) -> bool` and `control_lock_open(root: Path) -> bool`.
  - `log_access(root: Path, samples: Sequence[str], purpose: str, status: Literal['granted', 'refused']) -> None`, also used by Task 4.

- [x] **Step 1: Write the fixture and the failing tests**

`conftest.py` provides `fake_root(tmp_path)`. It writes the four file names into `tmp_path/data/raw/nsw/` with 3 synthetic rows each and `git init`s `tmp_path` on branch `main`. One CPS row is `0 2.5e+01  12  1 0 0 1   0.0 1.2e+04  5000.5` (mixed spaces, a tab, scientific notation). The synthetic `re78` values are distinct sentinels (`11111.0`, `22222.0` and so on), exported from `conftest.py` as `SENTINELS`.

```python
def test_loader_parses_irregular_whitespace(fake_root):
  f = load_covariates(['cps'], root=fake_root)
  assert f.height == 3 and f['re75'][0] == 12000.0

def test_covariates_never_contain_re78(fake_root):
  f = load_covariates(list(SAMPLES), root=fake_root)
  assert 're78' not in f.columns
  numeric = f.select(pl.selectors.numeric()).to_numpy().ravel()
  assert not np.isin(numeric, SENTINELS).any()  # SENTINELS from conftest

def test_derived_unemployment_flags(fake_root): ...  # u74 == (re74 == 0)

def test_outcome_lock_before_freeze(fake_root):
  with pytest.raises(BlindingError):
    load_outcomes(['cps'], purpose='t', root=fake_root)

def test_outcome_after_freeze_excludes_controls(fake_root):
  (fake_root / 'reports/nsw/DESIGN_FREEZE.md').write_text('x')
  assert load_outcomes(['cps'], purpose='t', root=fake_root).height == 3
  with pytest.raises(BlindingError):
    load_outcomes(['control'], purpose='t', root=fake_root)

def test_control_outcome_lock_requires_file_on_main(fake_root):
  # freeze file present; blinded statement written but uncommitted -> refused;
  # committed on branch 'feature' only -> refused; committed on main -> allowed.

def test_access_log_records_refusals_and_grants(fake_root):
  # two calls -> two lines in reports/nsw/ACCESS_LOG.md, each with
  # ISO timestamp, samples, purpose, 'granted' or 'refused', git HEAD short SHA.
```

- [x] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_nsw_loader.py -v` — expected: ImportError on `nsw_causal.nsw`.

- [x] **Step 3: Implement `nsw.py`**

- Parse with `np.loadtxt(path, usecols=range(9), ndmin=2)` for covariates, and `usecols=(9,)` for outcomes. Any whitespace counts as a separator.
- `freeze_lock_open`: `(root / 'reports/nsw/DESIGN_FREEZE.md').is_file()`.
- `control_lock_open`: `freeze_lock_open(root)` and `git -C root cat-file -e main:reports/nsw/BLINDED_STATEMENT.md` exits 0. Use `subprocess.run(..., capture_output=True)` and never raise on non-zero.
- The log appends `| <iso time> | <samples> | <purpose> | granted|refused | <HEAD sha or 'no-git'> |`. Create the file with a header row on first use.
- `REPO_ROOT` is found by walking up from `__file__` to the directory that holds `pyproject.toml`.

> Deviation: the control lock reads `refs/heads/main:reports/nsw/BLINDED_STATEMENT.md`, not `main:…`, so a tag named `main` cannot satisfy it (ledger ruling, Task 3).

- [x] **Step 4: Run the tests**

Run: `uv run pytest tests/test_nsw_loader.py -v` — expected: 7 passed.

- [x] **Step 5: Real-data count check (covariates only)**

Run: `uv run python -c "from nsw_causal.nsw import load_covariates as L; f=L(['treated','control','cps','psid']); print(f.group_by('sample').len().sort('sample'))"`
Expected: 185 / 260 / 15992 / 2490.

- [x] **Step 6: Commit**

`git commit -m "feat(nsw): add outcome-withholding loader with locks and access log"`

### Task 4: Published-figure reproduction script

**Files:**
- Create: `scripts/nsw_g0_reproduce.py`, `tests/test_reproduce.py`

**Interfaces:**
- Produces: `CHECKS: list[Check]`, where `Check(label: str, compute: Callable[[Path], float], target: float, tol: float = 0.5)`, and `main(root: Path) -> int`. `main` prints one `PASS <label>` or `FAIL <label>` line per check and returns 0.
- The checks (targets from spec §6.4 Q1):
  - `experimental difference 1794` (treated mean − control mean of re78);
  - `experimental SE 633 (unequal variances)` and `experimental SE 633 (pooled)`;
  - `CPS-1 unadjusted -8498` and `PSID-1 unadjusted -15205`;
  - `CPS-1 SE 583 (unequal variances)`, `CPS-1 SE 583 (pooled)`, `CPS-1 SE 712 (unequal variances)`, `CPS-1 SE 712 (pooled)`.

  The SE checks answer which formula and which source match. They print no value.

- [x] **Step 1: Write the failing tests** (synthetic `fake_root` only)

```python
LINE = re.compile(r'^(PASS|FAIL) [A-Za-z0-9 ().,-]+$')

def test_reproduce_output_only_pass_fail(fake_root, capsys): ...
  # every captured stdout+stderr line matches LINE

def test_reproduce_output_only_pass_fail_on_error(fake_root, capsys, monkeypatch):
  # monkeypatch one compute to raise ValueError('leak 1234.5');
  # that check prints 'FAIL <label>' and no line contains '1234'

def test_reproduce_logs_access(fake_root): ...  # one ACCESS_LOG line, purpose 'G0 reproduce'
```

- [x] **Step 2: Run them to verify they fail** — `uv run pytest tests/test_reproduce.py -v`.

- [x] **Step 3: Implement the script**

It reads `re78` with its own `np.loadtxt(..., usecols=(9,))`. It does not use `load_outcomes`, because the spec permits this one script before the freeze (§6.4). It appends one access-log line through a helper that `nsw.py` exports (`log_access(root, samples, purpose, status)`). Each check runs inside `try/except BaseException`. On an exception it prints `FAIL <label>` and nothing else. `sys.excepthook` is set to print only `FAIL script`. Rounding is `abs(round(value) - target) <= tol`.

- [x] **Step 4: Run the tests** — expected: 3 passed.

- [x] **Step 5: Run on the real data**

Run: `uv run python scripts/nsw_g0_reproduce.py`
Expected: 9 lines, each `PASS` or `FAIL`. Copy the lines verbatim into the Task 7 notes. Do not rerun with prints added. A `FAIL` is an audit finding, not a bug to chase by looking at values.

- [x] **Step 6: Commit** — `git add scripts/nsw_g0_reproduce.py tests/test_reproduce.py reports/nsw/ACCESS_LOG.md && git commit -m "feat: add G0 pass/fail reproduction of published re78 figures"`. The access log carries the one real grant that Task 22 cites.

### Task 5: Covariate audit functions

**Files:**
- Create: `src/nsw_causal/audit.py`, `tests/test_audit.py`

**Interfaces:**
- Consumes: the shared frame schema (Task 3).
- Produces:
  - `covariate_means(frame: pl.DataFrame) -> pl.DataFrame`: one row per `sample`, the means of age, educ, black, hisp, married, nodegree, re74, re75, u74, u75. Sorted by sample.
  - `zero_counts(frame, cols=('re74','re75')) -> pl.DataFrame`: count and share of zeros, by sample.
  - `ceiling_mass(frame, col: str) -> pl.DataFrame`: by sample, the maximum, the count at the maximum, and the count within \$1 of the maximum.
  - `permutation_balance(frame: pl.DataFrame, cols: Sequence[str], n_perm: int, seed: int) -> BalanceResult`, where `BalanceResult(stat: float, p_value: float, n_perm: int, seed: int)`. The statistic is Hotelling's $T^2$ on the mean differences between `a == 1` and `a == 0`, with the pooled covariance. Labels are permuted within the NSW rows. $p = (1 + \#\{T^2_\pi \ge T^2\}) / (1 + n_{perm})$.

- [x] **Step 1: Write the failing tests**

```python
def test_permutation_balance_null_not_small():  # random labels, 400 rows, n_perm=999
  assert res.p_value > 0.05
def test_permutation_balance_detects_shift():   # shift age by 0.5 SD in treated
  assert res.p_value < 0.01
def test_permutation_balance_reproducible():    # same seed -> same p
def test_ceiling_mass_counts_ties(): ...
def test_zero_counts_and_means_sorted(): ...
```

- [x] **Step 2: Fail** → **Step 3: Implement** (NumPy for $T^2$, using a `rng.permuted` matrix of labels) → **Step 4: Pass**: `uv run pytest tests/test_audit.py -v`, 5 passed.

- [x] **Step 5: Commit** — `git commit -m "feat(audit): add covariate means, zeros, ceiling mass and permutation balance"`

### Task 6: BART membership fit at full size (audit Q7)

**Files:**
- Create: `src/nsw_causal/trim.py` (first part), `tests/test_trim.py`

**Interfaces:**
- Consumes: the import path and `y_train` dtype recorded in Task 1.
- Produces: `BART_COVARIATES: tuple[str, ...] = ('age','educ','black','hisp','married','nodegree','re74','re75','u74','u75')` and `fit_membership_bart(frame: pl.DataFrame, covariates: Sequence[str], seed: int, ndpost: int = 1000, nskip: int = 1000, chains: int = 4) -> MembershipFit`. `MembershipFit(draws: np.ndarray  # ndpost*chains × n, mean: np.ndarray, rows: pl.DataFrame  # sample,row, settings: dict)`. The response is `s`.

- [x] **Step 1: Write the failing test** — `test_fit_membership_bart_recovers_ordering` on 2,000 synthetic rows with a known probit in `age` and `re74`: the Spearman correlation of `mean` with the truth is above 0.8, and `draws.shape[1] == 2000`.

- [x] **Step 2: Fail** → **Step 3: Implement** with x64 off, `type='pbart'` and the seed passed through → **Step 4: Pass**.

- [x] **Step 5: Timed real-covariate run (Q7)**

Run, with `/usr/bin/time -l`, a one-off `uv run python -c` that loads the treated, control and CPS covariates (16,437 rows) and calls `fit_membership_bart(..., seed=20261205)`. Print only the wall time, the peak memory, `draws.shape`, and the share of NSW rows with `mean > 0.5`.
Expected: completes in "a few minutes" on CPU (spec §6.4 Q7). If it fails or takes over 15 minutes, switch to `stochtree` (spec §4), with the same `MembershipFit` interface, and record why.

- [x] **Step 6: Commit** — `git commit -m "feat(trim): add probit BART membership fit"`. Put the timing in the commit body for Task 7.

### Task 7: Audit notebook and `DATA_AUDIT.md`

**Files:**
- Create: `notebooks/nsw_01_audit.py`, `reports/nsw/DATA_AUDIT.md`

- [x] **Step 1: Write `notebooks/nsw_01_audit.py`** (percent format). The cells load covariates through the loader only and print: counts and column order (Q1); `covariate_means` beside DW (1999) Table 1; `zero_counts` for re74 and re75 by sample (Q3); `ceiling_mass` for CPS re74 and re75 (Q3); and `permutation_balance` on the 445 NSW men over the ten BART covariates, `n_perm=9999`, `seed=20261205` (Q4).

Take DW Table 1's values from the paper (JASA 1999 or NBER w6586). Write them into a cell as a literal, with the table and page cited. If the paper cannot be reached, mark the comparison *confirm* and leave the cell with the loader means only.

- [x] **Step 2: Run it** — `uv run python notebooks/nsw_01_audit.py`. Expected: runs clean, with no `re78` anywhere in the output.

- [x] **Step 3: Reading questions Q2, Q5, Q6.** Read Smith and Todd (2005), data section; Dehejia (2005) reply, pp. 355–364; Calonico and Smith (2015); LaLonde (1986). Use the URLs in spec §12. Skip any Imbens–Xu page. For each question, record what the source says, with page, and its status (*confirmed* from primary text, or *confirm*). If Smith–Todd cannot be read, Q2 stays *confirm*, and the §6.4 default rule decides at Checkpoint L1.

- [x] **Step 4: Write `DATA_AUDIT.md`.** It has one section per question, Q1–Q7. Q1 includes the nine verbatim PASS/FAIL lines from Task 4 and the PSID 2,493 / 2,490 gap. Q7 includes Task 6's timing, the import path and the `y_train` dtype. A closing section, "Q2 recommendation for the §6.4 checkpoint", names one of the three cases in Task 8's `Q2Case`, with its reason. Label every number.

- [x] **Step 5: Commit** — `git commit -m "docs(audit): draft DATA_AUDIT.md for G0"`

> **Checkpoint L1 (Lowell): G0 sign-off and the §6.4 Q2 decision.**
> Lowell reviews `DATA_AUDIT.md` and the loader, then records his Q2 decision as a line at the end of `DATA_AUDIT.md`: `Q2 decision (Lowell, <date>): <default | re75_post | re74_post>`. He also records any change to the defaults.
> Gate: that line is committed. Before opening the G0 PR, push the branch and check one data file's diff on GitHub through `gh api repos/<owner>/<repo>/compare/main...<branch> --jq '.files[] | select(.filename | startswith("data/raw")) | {filename, patch: (.patch != null)}'`. Expected: `patch: false` for all four files. If any file has a patch, do not open the PR. Report it to Lowell, because the Files tab would show `re78`. Then open the G0 PR to `main` (pr-lifecycle rules apply).

---

## Gate G1: design memo

### Task 8: Q2 branch config and the basis builder

**Files:**
- Create: `src/nsw_causal/design.py`, `src/nsw_causal/basis.py`, `tests/test_basis.py`

**Interfaces:**
- Produces:
  - `Q2Case = Literal['default', 're75_post', 're74_post']`, and `Q2_DECISION: Q2Case`, copied by hand from Checkpoint L1's line.
  - `@dataclass(frozen=True) class DesignConfig` with fields `phi_terms: tuple[str, ...]`, `phi_d_terms: tuple[str, ...] | None`, `bart_covariates: tuple[str, ...]`, `placebo_outcome: str | None`, `placebo_bart_covariates: tuple[str, ...] | None`, `a6_enabled: bool`, `scenario_g_enabled: bool` and `sensitivity_calibration_terms: tuple[str, ...]`.
  - `config_for(case: Q2Case) -> DesignConfig` and `CONFIG = config_for(Q2_DECISION)`.
  - `phi(frame: pl.DataFrame, terms: Sequence[str]) -> np.ndarray`. It returns an n × (1 + len(terms)) float64 array with the intercept first. Earnings terms are divided by 1,000 before squaring.

  Term names: `age, age2, educ, educ2, black, hisp, married, nodegree, re74, re75, re74_2, re75_2, u74, u75`.

  The three cases (spec §6.4 checkpoint, §7.2, §7.4, §9):

  | Field | `default` | `re75_post` | `re74_post` |
  |---|---|---|---|
  | `phi_terms` | all 14 | without re75, re75_2, u75 | without re75, re75_2, u75 |
  | `phi_d_terms` | without re75, re75_2, u75 | None | None |
  | `bart_covariates` | the 10 | without re75, u75 | without re75, u75 |
  | `placebo_outcome` | `re75` | `re74` | None |
  | `placebo_bart_covariates` | the 10 without re75, u75 | the 10 without re74, re75, u74, u75 | None |
  | `a6_enabled`, `scenario_g_enabled` | True | False | False |
  | `sensitivity_calibration_terms` | re75, re75_2, u75 | re74, re74_2, u74 | re74, re74_2, u74 |

  In `re74_post`, `phi_terms` keeps RE74: the spec drops only the placebo then. `DESIGN_MEMO.md` must state that RE74's post-assignment months make it a bad control, for Lowell to rule on at Checkpoint L2.

- [x] **Step 1: Write the failing tests** — `test_phi_shape_and_intercept`, `test_phi_earnings_in_thousands` (re74 = 2000 gives `re74_2` = 4.0), and `test_config_cases_match_table` (one assertion per table cell), `test_config_default_phi_d_excludes_re75`.
- [x] **Step 2: Fail** → **Step 3: Implement** → **Step 4: Pass** — `uv run pytest tests/test_basis.py -v`.
- [x] **Step 5: Commit** — `git commit -m "feat(design): add Q2 branch config and basis builder"`

### Task 9: Memo draft, items 1–3, plus the A6 and sensitivity derivations

**Files:**
- Create: `reports/nsw/DESIGN_MEMO.md`

This is a documentation task. Verification is a heading checklist.

- [x] **Step 1: Write the causal diagram** (Mermaid), extending `reports/nsw/causal-design.md` §3. It covers every node that spec §7.1 item 1 lists. Below it, a table gives each missing arrow with the subject-matter claim behind it. A paragraph justifies the adjustment set by structure and timing, under `CONFIG.phi_terms`.

- [x] **Step 2: Write the threat table.** Columns: mechanism, bias direction (signed or "unsigned"), the design element or check that speaks to it. It has all 13 rows of spec §7.1 item 2, plus the rows `causal-design.md` §3 adds.

- [x] **Step 3: Write D1–D6** (spec §7.3). Each is half a page at most, with the assumption or rule named at every equality. Below D3, add "A6 and D3" (spec §7.4). Add a section "Sensitivity model for odds weights", deriving spec §9's adaptation of Zhao, Small and Bhattacharya (2019) to ATT odds weights, with the bounds for Λ. Mark that section *to check against the paper*.

> Deviation: D4 (about 292 prose words) and D6 (about 268, or 317 with its table) run slightly over the half-page cap. Each keeps every sub-ask of spec §7.3 (ledger ruling, Task 9).

- [x] **Step 4: Add empty sections for items 4 and 5** — "Pre-specified choices (Lowell)" and "Predictions (Lowell)". Under predictions, list the questions of spec §7.1 item 5 as prompts, with one line per enabled scenario and three lines for the real data. Write no answers.

- [x] **Step 5: Checklist.** Verify that the headings cover spec §7.1 items 1–5 and D1–D6. Grep the memo for the forbidden phrases in Global Constraints (project origin, alternatives, audience): none.

- [x] **Step 6: Commit** — `git commit -m "docs(memo): draft diagram, threats and derivations D1-D6"`

### Task 10: Scenario forms and the A5 prior predictive check

**Files:**
- Modify: `reports/nsw/DESIGN_MEMO.md`
- Create: `src/nsw_causal/a5.py` (model only), `tests/test_a5.py`

**Interfaces:**
- Produces:
  - `a5_linear_model(phi_c: jnp.ndarray, y_c: jnp.ndarray | None, priors: A5Priors)`, a NumPyro model whose likelihood is normal and linear in $\phi$.
  - `A5Priors(beta_scale: float, intercept_loc: float, intercept_scale: float, sigma_scale: float)`, in \$1,000s.
  - `prior_predictive(phi_c: np.ndarray, priors: A5Priors, n_draws: int, seed: int) -> PriorPredSummary`. `PriorPredSummary` has `share_negative`, `q50`, `q99` and `share_above_60k`, each as a 5/50/95 percentile triple over draws.

- [x] **Step 1: Draft the scenario forms (a)–(g)** in a memo section "Simulation scenarios (draft for Lowell's approval)". The spec fixes (a) in outline only, so it gets coefficients too. For each scenario, give $Y(0)$, $Y(1) - Y(0)$ (varying with X) and $\operatorname{logit} P(S = 1 \mid X)$, as equations on the basis of Task 8, within spec §8.1's descriptions. Each gives its coefficients and the intercept rule: the expected number of members is 445 over the pooled treated + control + CPS rows (16,437). The forms:
  - (b) uses a zero-mass hurdle (probit for $Y > 0$, log-normal amount) and $\sqrt{\text{re74}}$, $\sqrt{\text{re75}}$ terms.
  - (c) adds `black × re74` and `age × u75` to the membership index, not to $\phi$.
  - (d) applies the Kang–Schafer-style mild misspecification to both models.
  - (e) adds $U \sim N(0,1)$ to both models, at stated strengths.
  - (f) records comparison outcomes as $\min(Y, \kappa)$, with $\kappa$ stated.
  - (g) applies to RE75 a shock that lowers it, $\varepsilon \sim$ a stated law, absent from 1978, and raises membership with it.

  Mark (f) optional. Mark (g) "only if `CONFIG.scenario_g_enabled`".

- [x] **Step 2: Write the failing tests** — `test_a5_model_runs_prior_only` (prior predictive shapes); `test_prior_predictive_reproducible`; `test_a5_uses_jax_random_key`, which greps `a5.py` source for `PRNGKey` and expects none.
- [x] **Step 3: Fail** → **Step 4: Implement** → **Step 5: Pass**.

- [x] **Step 6: Run the prior predictive check on real comparison covariates** (CPS rows from `load_covariates`, $\phi$ from `CONFIG`; no outcomes). Run two or three candidate prior sets, from weakly informative to wide. Write a memo table of their `PriorPredSummary`, under "A5 prior candidates (for Lowell's choice)". Recommend one, with a reason.

- [x] **Step 7: Commit** — `git commit -m "docs(memo): draft scenario forms; feat(a5): add model and prior predictive check"`

> **Checkpoint L2 (Lowell): choices and scenario approval.**
> In the memo's "Pre-specified choices (Lowell)" section, Lowell records: the primary arm (A2 or A3); $c$ for CPS-SSA-1 and for PSID-1; $q$; δ, with its decision anchor (audit Q6); the A5 priors; any change to the defaults of §7.2; any ruling on `re74_post`; and his approval or edits of scenario forms (b)–(g).
> Gate: that section is committed. Claude then applies any scenario-form edits to the memo, word for word, and commits them.

> **Checkpoint L3 (Lowell): predictions.**
> Lowell writes the "Predictions (Lowell)" section himself. Claude does not draft or suggest content.
> Gate: the section is committed, and the G1 sign-off is recorded below it: `G1 signed off (Lowell, <date>)`. Then open the G1 PR. Tasks 12 onward start only after this gate (F3).

---

## Gate G2: estimators and simulation

### Task 11: Trimming rule, second seed and the logistic comparator

**Files:**
- Modify: `src/nsw_causal/trim.py`, `tests/test_trim.py`

This task may start after Checkpoint L2 (F3).

**Interfaces:**
- Produces:
  - `class OverlapError(ValueError)`.
  - `retained_region(fit: MembershipFit, c: float, q: float) -> Region`. `Region(keep: pl.DataFrame  # sample,row,kept:bool,reason:str, c: float, q: float, seed: int)`. It applies spec §7.2 steps 2 and 3: NSW man $i$ is dropped if the share of draws with $e_i \ge c$ is at least $q$; comparison men are dropped if their posterior mean is below the smallest posterior mean among retained NSW men. It raises `OverlapError` if no NSW man or no comparison man is retained.
  - `region_stability(a: Region, b: Region) -> int`: the number of men whose status differs.
  - `fit_membership_logistic(frame, terms) -> np.ndarray`: fitted probabilities from maximum likelihood on $\phi$ (SciPy `minimize`, BFGS, with an analytic gradient).
  - `logistic_region(p: np.ndarray, frame, c: float) -> Region`: the same rules with point probabilities.

- [x] **Step 1: Write the failing tests** — `test_trim_drops_by_posterior_share` (hand-built draws: a man with 60% of draws ≥ c is dropped at q = 0.5 and kept at q = 0.7); `test_trim_drops_comparison_below_min_retained`; `test_trim_raises_on_empty_region`; `test_trim_blind_to_arm_labels` (permuting `a` among NSW rows leaves `keep` unchanged); `test_region_stability_counts`; `test_logistic_fit_matches_known_coefficients` (10,000 synthetic rows, coefficients within 0.1).
- [x] **Step 2: Fail** → **Step 3: Implement** → **Step 4: Pass**.
- [x] **Step 5: Commit** — `git commit -m "feat(trim): add posterior overlap rule, stability count and logistic comparator"`

### Task 12: Arms A0, A1 and A2

**Files:**
- Create: `src/nsw_causal/arms.py`, `tests/test_arms.py`

**Interfaces:**
- Produces, all estimating $E[Y(0) \mid S = 1]$ from comparison units:
  - `@dataclass(frozen=True) class ArmFit`: `arm: str`, `control_mean: float`, `weights: np.ndarray | None` (on comparison units, summing to 1), `se_if: float` (influence-function SE of `control_mean`, nuisance treated as known) and `info: dict`.
  - `a0_unweighted(y_c) -> ArmFit`.
  - `a1_linear(phi_t, phi_c, y_c) -> ArmFit`. `weights` are the implied weights $w = \Phi_c(\Phi_c^\top\Phi_c)^{-1}\bar\phi_t$ (D4). `info['neg_share']` and `info['neg_mass']` are reported.
  - `a2_odds(phi_t, phi_c, y_c) -> ArmFit`. A logistic fit of treated against comparison by maximum likelihood (reuse Task 11's solver), with weights $\propto p/(1-p)$ normalized.
  - `att(y_t: np.ndarray, fit: ArmFit) -> tuple[float, float]`: (estimate, SE), with $SE = \sqrt{s_t^2/n_t + se_{if}^2}$.
  - `kish_ess(w) -> float` and `max_weight_share(w) -> float`.
  - `se_if` for a weighting arm: $\sqrt{\sum_i w_i^2 (y_i - \hat\mu)^2}$. For A1, use the implied weights and the residuals $y_i - \phi_i^\top\hat\beta$.

- [x] **Step 1: Write the failing tests** (synthetic scenario-(a)-like data, 5,000 comparison and 300 treated, seed fixed)

```python
def test_a1_implied_weights_sum_to_one_and_balance():
  f = a1_linear(phi_t, phi_c, y_c)
  assert np.isclose(f.weights.sum(), 1)
  np.testing.assert_allclose(f.weights @ phi_c, phi_t.mean(0), atol=1e-8)
  assert np.isclose(f.weights @ y_c, f.control_mean)

def test_a2_recovers_truth_under_correct_model(): ...  # |control_mean - truth| < 3*se_if
def test_a0_equals_simple_mean(): ...
def test_kish_ess_uniform_equals_n(): ...
```

- [x] **Step 2: Fail** → **Step 3: Implement** → **Step 4: Pass**.
- [x] **Step 5: Commit** — `git commit -m "feat(arms): add A0, A1 with implied weights, A2 odds weighting"`

### Task 13: A3 calibration with the fallback, and A4

**Files:**
- Create: `src/nsw_causal/calibrate.py`
- Modify: `src/nsw_causal/arms.py`, `tests/test_arms.py`

**Interfaces:**
- Produces:
  - `entropy_balance(phi_c: np.ndarray, target: np.ndarray, tol: float = 1e-8) -> np.ndarray | None`. The inputs exclude the intercept column: the normalization already makes the weights sum to one, and with the intercept the Hessian is singular. Center the columns at `target` before solving. It solves the dual $\min_\lambda \log\sum_i \exp(\phi_i^\top\lambda) - \bar\phi_t^\top\lambda$ by `scipy.optimize.minimize(method='trust-ncg')` with the analytic gradient and Hessian. It returns $w \propto \exp(\Phi_c\lambda)$, or `None` if $\max|w^\top\Phi_c - \bar\phi_t| > 10^{-6}$ after convergence.
  - `FALLBACK_ORDER = ('re75_2', 're74_2', 'educ2', 'age2')` (spec §7.4).
  - `a3_calibration(frame_t: pl.DataFrame, frame_c: pl.DataFrame, y_c: np.ndarray, terms: Sequence[str]) -> ArmFit`. It takes frames, not basis arrays, because the fallback rebuilds $\phi$ with fewer terms. It retries with terms dropped in `FALLBACK_ORDER`, skipping terms not present, and records `info['dropped']: list[str]`. It raises `CalibrationError` if all four drops fail.
  - `a4_augmented(phi_t, phi_c, y_c) -> ArmFit`: A1's averaged prediction plus the A2-weighted mean of the A1 residuals. `se_if` comes from the A2 weights times the residuals.

- [x] **Step 1: Write the failing tests** — `test_a3_balances_exactly` (atol 1e-6 on all basis means); `test_a3_feasible_needs_no_drops` (on scenario-(a)-like data, `info['dropped'] == []`); `test_a3_fallback_drops_in_order` (a target outside the convex hull in `re75_2` only gives `info['dropped'] == ['re75_2']`); `test_a3_raises_when_all_drops_fail`; `test_a4_doubly_robust` (outcome model right with membership model wrong, and the reverse: both within 3 SE of truth).
- [x] **Step 2: Fail** → **Step 3: Implement** → **Step 4: Pass**.
- [x] **Step 5: Commit** — `git commit -m "feat(arms): add A3 entropy-balancing calibration with fallback, and A4"`

### Task 14: A5 baseline fit (posterior standardization)

**Files:**
- Modify: `src/nsw_causal/a5.py`, `tests/test_a5.py`

**Interfaces:**
- Consumes: `a5_linear_model`, `A5Priors` (Task 10) and the priors Lowell set at L2, copied into `design.py` as `A5_PRIORS`.
- Produces:
  - `fit_a5(phi_t, phi_c, y_c, priors, seed: int, num_warmup=1000, num_samples=1000, num_chains=4) -> A5Fit`. `A5Fit(control_mean_draws: np.ndarray, idata, diagnostics: dict)`, where `diagnostics` holds max R-hat, min bulk ESS and the divergence count.
  - `a5_control_mean(fit, n_t: int, seed: int) -> np.ndarray`: posterior draws of $E[Y(0) \mid S = 1]$, combining each draw with Dirichlet(1, …, 1) weights over treated men (spec §7.4, Bayesian bootstrap).
  - `predictive_check(fit, phi_c_near, y_c_near) -> dict`: posterior predictive share of zeros and the 0.9 / 0.99 quantiles against the observed values, among comparison men near the treated (`phi_c_near` is chosen by the caller). On real data this check runs post-freeze (G4 plan). Here it runs on simulated outcomes only.

- [x] **Step 1: Write the failing tests** — `test_fit_a5_recovers_linear_truth` (mark `slow`: 2,000 comparison rows, chains=2; the true control mean lies within the 95% interval; R-hat < 1.01); `test_a5_control_mean_shape`; `test_predictive_check_flags_zero_mass` (on hurdle data the linear model's predicted share of zeros is well below the observed share).
- [x] **Step 2: Fail** → **Step 3: Implement** (read the ArviZ 1.x docs first) → **Step 4: Pass**: `uv run pytest tests/test_a5.py -v -m "slow or not slow"`.
- [x] **Step 5: Commit** — `git commit -m "feat(a5): add posterior standardization with Bayesian bootstrap"`

### Task 15: Stratified bootstrap with a fixed region

**Files:**
- Create: `src/nsw_causal/bootstrap.py`, `tests/test_bootstrap.py`

This task may start after Checkpoint L2 (F3). Its tests use a stand-in estimator (a difference of means), not an arm.

**Interfaces:**
- Produces: `stratified_bootstrap(groups: dict[str, np.ndarray], stat: Callable[[dict[str, np.ndarray]], dict[str, float]], n_boot: int = 2000, seed: int) -> pl.DataFrame`. `groups` maps a group name to its row indices (`'treated'`, `'control'`, `'comparison'`). Each replicate resamples within each group, with replacement, and calls `stat` once. So the estimate, the benchmark and $\hat b$ come from the same replicate (spec §7.4). The output has one row per replicate with `rep` and the keys of `stat`, sorted by `rep`. Also produced: `percentile_ci(draws: np.ndarray, level: float) -> tuple[float, float]`.

- [x] **Step 1: Write the failing tests** — `test_bootstrap_group_sizes_preserved`; `test_bootstrap_reproducible_same_seed`; `test_bootstrap_joint_replicates` (a `stat` returning `x` and `y` with `y = x + 1` gives identical shifted columns); `test_percentile_ci_known_normal`.
- [x] **Step 2: Fail** → **Step 3: Implement** → **Step 4: Pass**.
- [x] **Step 5: Commit** — `git commit -m "feat(bootstrap): add stratified bootstrap with joint replicates"`

### Task 16: Simulator and harness, core scenarios (a), (b), (c), (e)

**Files:**
- Create: `src/nsw_causal/simulate.py`, `src/nsw_causal/simrun.py`, `scripts/nsw_sim.py`, `tests/test_simulate.py`
- Create (output): `reports/nsw/sim/core.parquet`, `reports/nsw/sim/core.md`

**Interfaces:**
- Consumes: the scenario forms approved at L2 (memo), `phi` and `CONFIG` (Task 8), arms (Tasks 12–14).
- Produces:
  - `SCENARIOS: dict[str, Scenario]`, where `Scenario(name: str, draw: Callable[[pl.DataFrame, np.random.Generator], SimData])`. `SimData(s: np.ndarray, y0: np.ndarray, y1: np.ndarray, y_obs_c: np.ndarray, re75_obs: np.ndarray | None, truth: dict)`. `truth` holds `att`, `ate_pooled` and `control_mean` (the mean of y0 among members, *simulated truth*). When `re75_obs` is not None (scenario g), the harness rebuilds $\phi$ and $\phi_D$ from it: RE75 floored at 0, `u75` recomputed. The arms then see the shock.
  - `run_scenario(name: str, covariates: pl.DataFrame, n_rep: int, seed: int, arms: Sequence[str]) -> pl.DataFrame`. One row per (rep, arm): `estimate`, `se`, `truth_att`, `covered` (normal 95% interval, F4). Sorted by (`arm`, `rep`). It uses `SeedSequence(seed).spawn(n_rep)`.
  - `summarize(df) -> pl.DataFrame`. By arm: bias, SD, coverage, and the Monte Carlo SEs of bias and coverage. Sorted by arm.
  - CLI: `uv run python scripts/nsw_sim.py --scenarios a,b,c,e --arms A0,A1,A2,A3,A4 --reps 1000 --seed 20261206 --out reports/nsw/sim/core`. It writes `.parquet` and a `.md` table that records the command, the seed, the package versions and the git SHA.

  `covariates` is the pooled treated + control + CPS covariate frame (F5). The simulation never reads outcomes.

- [x] **Step 1: Write the failing tests** — `test_member_count_near_445` (mean over 50 draws within ±30); `test_att_differs_from_pooled_ate` (scenario a); `test_scenario_a_arms_unbiased` (200 reps on 3,000 synthetic rows: |bias| < 3 MC SE for A1–A4); `test_scenario_e_biases_all_arms` (bias > 3 MC SE for A2); `test_run_scenario_deterministic` (same seed, same frame); `test_summary_sorted_by_arm`.
- [x] **Step 2: Fail** → **Step 3: Implement** (scenarios a, b, c, e only) → **Step 4: Pass**.

> Deviation: `trim.fit_logistic` (a Task 11 file, outside this task's Files block) gained a Newton finishing step and `LogisticConvergenceError`, because A2 could not run on the real frame without them (ledger ruling, Task 16).

- [x] **Step 5a: Time it first.** Time one replicate of each arm on the full 16,437-row frame, one A5 NUTS fit, and one bootstrap replicate that refits A2 and A3. From these, set the replication counts for Steps 5 and 6 so that each job fits about one hour. Keep 1,000 replications for A0–A4 in Step 5 if the timing allows. Record the chosen numbers and the timing in `reports/nsw/sim/core.md`. A count below spec §8.1's floors (1,000, and 200 for A5) is a deviation for Lowell at L4. Run these jobs in the background next to Tasks 17–19.
- [x] **Step 5: Run the core simulation**: the CLI above. Then run A5 alone on (a) and (b): `--arms A5 --reps 200 --scenarios a,b --out reports/nsw/sim/a5_core`, with fixed sampler settings `num_warmup=500, num_samples=500, num_chains=2`, recorded in the table.
Expected: A0–A4 unbiased in (a) within 3 MC SE. An arm that fails (a) is fixed before continuing (spec §8.1).

> Deviation: "A0–A4 unbiased in (a)" was read as A1–A4. A0 is the unadjusted mean, biased by design (ledger ruling, Task 16).

- [x] **Step 6: Interval validation (F4).** Run scenario (a), with the replication and `n_boot` counts set in Step 5a (target 200 and 500), through `stratified_bootstrap`, refitting A2 and A3 in each replicate. Write the coverage beside the in-loop coverage in `reports/nsw/sim/interval_check.md`.
- [x] **Step 7: Commit** — `git add src/nsw_causal/simulate.py src/nsw_causal/simrun.py scripts/nsw_sim.py tests/test_simulate.py reports/nsw/sim/ && git commit -m "feat(sim): add simulator, harness and core scenario results"`

### Task 17: A6 and scenario (g) — skip if `CONFIG.a6_enabled` is False

**Files:**
- Modify: `src/nsw_causal/arms.py`, `src/nsw_causal/simulate.py`, the tests
- Create (output): `reports/nsw/sim/a6_g.parquet`, `.md`

**Interfaces:**
- Produces:
  - `a6_cdid(phi_d_t, phi_d_c, dy_c) -> ArmFit`. The outcome is $\Delta Y$ = RE78 − RE75. Weights come from `a2_odds` on `CONFIG.phi_d_terms`. `control_mean` is the weighted comparison mean of $\Delta Y$.
  - `att_a6(dy_t, fit) -> tuple[float, float]`.
  - Scenario `'g'` in `SCENARIOS`.

  In the harness, an A6 row's `truth_att` is the same ATT.

- [x] **Step 1: Write the failing tests** — `test_a6_unbiased_under_parallel_trends` (a stable level gap between S groups: A6 within 3 MC SE, A2 biased); `test_scenario_g_biases_a6_upward` (mean bias > 0 over 200 reps).
- [x] **Step 2: Fail** → **Step 3: Implement** → **Step 4: Pass**.
- [x] **Step 5: Run** — `--scenarios a,b,c,e,g --arms A6 --reps 1000` and `--scenarios g --arms A0,A1,A2,A3,A4 --reps 1000`. Every arm runs every scenario (spec §8.1).
- [x] **Step 6: Commit** — `git commit -m "feat(arms): add A6 conditional DiD and scenario (g)"`

### Task 18: Second A5 model (two-part)

**Files:**
- Modify: `src/nsw_causal/a5.py`, `tests/test_a5.py`

**Interfaces:**
- Produces: `a5_two_part_model(phi_c, y_c, priors)`, with a Bernoulli-logit model for $Y > 0$ and a log-normal amount when positive. Also `fit_a5(..., model='linear' | 'two_part')` and `A5_SWITCH_RULE`: switch to two-part when the observed share of zeros among near-treated comparison men falls outside the 90% posterior predictive interval. The rule is pre-specified in the memo; Lowell confirmed it at L2.

- [x] **Step 1: Write the failing tests** — `test_two_part_recovers_hurdle_truth` (slow); `test_switch_rule_fires_on_hurdle_data`.
- [x] **Step 2: Fail** → **Step 3: Implement** → **Step 4: Pass**.
- [x] **Step 5: Run** A5 two-part on scenario (b), 200 reps. Add the result to `a5_core.md`.
- [x] **Step 6: Commit** — `git commit -m "feat(a5): add pre-specified two-part alternative and switch rule"`

### Task 19: Scenarios (d) and (f)

First to cut (F1).

**Files:**
- Modify: `src/nsw_causal/simulate.py`, `tests/test_simulate.py`

- [x] **Step 1: Write the failing tests** — `test_scenario_f_ceiling_applied_to_comparison_only`; `test_scenario_d_both_models_misspecified` (the A1 and A2 nuisance models are each biased, A4's bias is not smaller than either alone, as Kang and Schafer show).

> Deviation: the A4 clause of `test_scenario_d_both_models_misspecified` is dropped. The memo makes arm performance a forecast that Task 20 scores, not a unit-test claim. The A1 and A2 bias assertions stay (ledger ruling, Task 19).
- [x] **Step 2: Fail** → **Step 3: Implement** → **Step 4: Pass**.
- [x] **Step 5: Run** — `--scenarios d,f --arms` every enabled arm except A5, `--reps 1000`.
- [x] **Step 6: Commit** — `git commit -m "feat(sim): add scenarios (d) and (f)"`

### Task 20: Simulation table and prediction scoring

**Files:**
- Create: `reports/nsw/sim/TABLE.md`
- Modify: `reports/nsw/DESIGN_MEMO.md`

- [x] **Step 1: Assemble `TABLE.md`** from the parquet files: one row per (scenario, arm), with bias, SD, coverage and MC SEs, every cell labeled *simulated truth* or *estimate*. A header records the commands, seeds, versions, the in-loop interval rule (F4) and the interval check result. List cut scenarios or arms as "cut (spec §4 order)".

- [x] **Step 2: Score the predictions.** In a memo section "Prediction scoring", put a table with one row per prediction: Lowell's prediction quoted verbatim, the simulation result, and hit, miss or partial, each with a one-line reason. Do not edit his predictions.

> Deviation: the score rule has two tiers, as Lowell chose. A claim of "approximately unbiased" gets the bound max(3 MC SE, 0.10 × ATT). A claim of "biased" gets 3 MC SE. Real-data item 2 (the placebo sign) is scored at G4, not G2, and A6's bias in (a) is ruled a property of the scenario (Lowell, 2026-12-06, `DESIGN_MEMO.md`, "Prediction scoring").

- [x] **Step 3: Run the full suite** — `uv run pytest -m "slow or not slow" -q` and ruff. Expected: all pass, no ruff findings.
- [x] **Step 4: Commit** — `git commit -m "docs(sim): add simulation table and score predictions"`

> **Checkpoint L4 (Lowell): G2 sign-off.**
> Lowell reviews `TABLE.md` and the scoring, and approves or disputes each score.
> Gate: `G2 signed off (Lowell, <date>)` committed under "Prediction scoring". Then open the G2 PR.

---

## Gate G3: design stage and freeze

### Task 21: Design notebook on real covariates

**Files:**
- Create: `notebooks/nsw_02_design.py`, `reports/nsw/figures/*.png`, `data/processed/nsw/region_cps.parquet`, `data/processed/nsw/region_placebo_cps.parquet`

No cell loads outcomes. Every quantity comes from covariates and $S$.

- [x] **Step 1: Region R (CPS-SSA-1).** Fit BART on `CONFIG.bart_covariates`, with seed 20261207 and settings recorded. Apply `retained_region` with Lowell's $c$ and $q$. Refit with seed 20261208 and report `region_stability`. If more than 5 men change status, double `ndpost` and `nskip`, refit, and log it in the notebook output (spec §7.2 step 4).

> Deviation: the stability rule counts NSW men only (the limit stays at 5), and the BART settings are 2,000 draws and 2,000 warmup (Lowell, L5, `DESIGN_MEMO.md`, "Design-stage revisions").

- [x] **Step 2: Region R_P** (skip if `CONFIG.placebo_outcome` is None). Same steps on `CONFIG.placebo_bart_covariates`.
- [x] **Step 3: Diagnostics** (spec §7.2), all saved to `reports/nsw/figures/`:
  - histograms of posterior-mean scores by group;
  - a profile of who was dropped;
  - posterior intervals of $e_i$ for dropped and borderline NSW men (share of draws ≥ c between 0.3 and 0.7);
  - calibration by score bin, with the upper bins split finer;
  - the logistic region beside the BART region, with who differs and why;
  - for A1, A2 and A3 weights on R: Kish ESS, largest weight share, A1's negative share and mass, and A3's fallback drops;
  - standardized differences on $\phi$ and off it (interactions; earnings terciles).

> Deviation: the printed tables are also written to `reports/nsw/figures/design_tables.md`, which Lowell reviewed at L5 (ledger ruling, Task 21).

- [x] **Step 4: Save the regions** as parquet (`sample, row, kept, reason`, sorted). Commit with the figures: `git add notebooks/nsw_02_design.py reports/nsw/figures/ data/processed/nsw/ && git commit -m "feat(design): add design notebook, regions and outcome-free diagnostics"`

> **Checkpoint L5 (Lowell): design-stage review.**
> Lowell reviews the diagnostics. He either confirms the basis, $c$, $q$ and the membership model, or revises them (spec §7.2, last paragraph). Each revision is logged in the memo's "Design-stage revisions" section, and Task 21 is rerun.
> Gate: `Design stage approved (Lowell, <date>)` committed in the memo.

### Task 22: `DESIGN_FREEZE.md`, merge and tag

**Files:**
- Create: `reports/nsw/DESIGN_FREEZE.draft.md` (renamed to `DESIGN_FREEZE.md` at Checkpoint L6)

- [x] **Step 1: Write `DESIGN_FREEZE.draft.md`.** Do not create `DESIGN_FREEZE.md`: its existence opens the `re78` lock. The draft records:
  - the Q2 case and the full `DesignConfig`;
  - the primary arm, $c$ (CPS and PSID), $q$, δ and the A5 priors with the switch rule;
  - the BART settings and seeds, and the region counts (kept and dropped, by sample) for R and R_P;
  - the A3 fallback drops;
  - the bootstrap settings (2,000 replicates, root seed for G4);
  - the raw-data digests (from `SHA256SUMS`);
  - `uv.lock`'s package versions, from `uv pip list` in the actual environment;
  - the tag name `nsw-design-freeze-v1`. It must not cite its own commit SHA (F6).

  It ends with the unblinding order of spec §8.3, verbatim by step number, and the statement that no outcome column was loaded. Cite the `ACCESS_LOG.md` lines: only Task 4's grant and the refusals. Any other grant is reported, not hidden.

  > Deviation: the draft also records the placebo rule with δ_P = $1,000, the N25 rebuild recipe, explicit G4 seeds and bootstrap group keys, and CI_Λ at 95% (Lowell, L6, `DESIGN_FREEZE.md`).

- [x] **Step 2: Verify that no outcome was loaded.** Run `grep granted reports/nsw/ACCESS_LOG.md`. Every line must have the purpose `G0 reproduce` (Task 4). If any other grant appears, stop and report it to Lowell.

> **Checkpoint L6 (Lowell): G3 sign-off.**
> Lowell reads `DESIGN_FREEZE.draft.md`, adds `G3 signed off (Lowell, <date>)`, and in the same commit runs `git mv reports/nsw/DESIGN_FREEZE.draft.md reports/nsw/DESIGN_FREEZE.md`. If he asks for changes, they are made in the draft first, and the lock stays closed.
> Gate: that commit exists. The rename opens the `re78` lock, so nothing loads outcomes in this plan after this point.

- [x] **Step 3: Open the G3 PR and merge it** (pr-lifecycle rules). Then `git fetch origin && git switch main && git pull --ff-only`.

- [x] **Step 4: Tag the squash commit on `main`**

```bash
git tag -a nsw-design-freeze-v1 -m "NSW design freeze (G3)" origin/main
git merge-base --is-ancestor nsw-design-freeze-v1 origin/main && echo on-main
git cat-file -e nsw-design-freeze-v1:reports/nsw/DESIGN_FREEZE.md && echo frozen-file-present
git push origin nsw-design-freeze-v1
```

Expected: `on-main` and `frozen-file-present`.

> Deviation: the repo rebase-merges, so PR #9 landed as `4d753a9` and the tag points at that commit, not at a squash commit. Both checks printed their expected lines.

- [x] **Step 5: Hand off.** Write the G4–G5 planning handoff (prepare-handoff skill). Its first task is F7, the RE78 zero counts and ceiling check.
