# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

Lowell's causal-inference project: the NSW benchmark. The question: without the experiment, would covariate adjustment on non-experimental comparison samples (CPS-SSA-1 primary, PSID-1 replication) have recovered the National Supported Work program's effect on 1978 earnings, and would the analyst have known whether to trust it? The randomized arm supplies a benchmark, so the project scores its own non-experimental answer.

`specs/nsw-benchmark-spec.md` (version 1, approved by Lowell 2026-12-05) is the source of truth for the design, estimands, estimator arms (A0–A6), simulation scenarios (a)–(g), verdict rules and gates. Cite its sections (§) instead of restating them. Where this file and the spec disagree, the spec wins. Other files:

- `specs/nsw-refrences.md`: the project's reference list. Keep the spelling.
- `reports/nsw/causal-design.md`: the causal design review (identification status, draft DAG, candidate designs). It seeds the G1 diagram and threat table.

## Roles (spec §4, "Division of labor")

- **Claude builds:** all code and tests, the simulation runs, the diagnostics, and first drafts of `DATA_AUDIT.md`, `DESIGN_MEMO.md` (including D1–D6), `REPORT.md`, the one-page brief and the README.
- **Lowell directs:** every design decision, review and sign-off at the end of each gate before the next starts, the predictions in the memo (written before the simulation runs), and the blinded statement (written before the benchmark is opened).
- Never draft the predictions or the blinded statement. They record what Lowell expected and believed, and are worthless if anyone else writes them.
- Comment before editing any file Lowell has written, and keep the original.
- The README carries the credit line from spec §4 near the top, and the report repeats it.
- Do not add the project's origin, alternative projects or intended audience to any tracked file.
- Do not volunteer, fetch or quote Imbens and Xu's LDW results or their tutorial chapter 2 numbers before gate G5.

## Blinding rules (hard constraints)

The outcome lock is an honor system (spec §6.4, §8.3). The raw files stay readable, so these rules bind Claude as the builder, not only the code:

- Never `cat`, `head`, profile or summarize `data/raw/nsw/*.txt`. The files have no header and column 10 is `re78`, the outcome, so any row dump exposes it. Inspect covariates only through the loader. SHA-256 digests and line counts are fine; they print no values.
- No output of any kind that contains `re78` before `reports/nsw/DESIGN_FREEZE.md` exists (gate G3). This covers tables in `data/processed/nsw/` and any dataframe printed by a script or notebook, not only the raw files.
- The Imbens–Xu repository (`github.com/xuyiqing/lalonde`) and tutorial hold the same outcomes and their results. Before G5, use the repository only to compare digests or row counts, and only when Lowell asks.
- No `re78` for the experimental controls (`nswre74_control.txt`) before `reports/nsw/BLINDED_STATEMENT.md` exists and is committed.
- `scripts/nsw_g0_reproduce.py` checks the published `re78` figures and prints only pass or fail for each. RE78 zero counts and ceiling checks wait until G3.
- Every loader call that returns outcomes appends a line to `reports/nsw/ACCESS_LOG.md`.
- After G3, every design change is logged in `reports/nsw/DEVIATIONS.md` with its timing relative to the unblinding steps, and its results are labeled exploratory.

## Commands

The project uses uv with the `uv_build` backend. Package `nsw_causal`, Python pinned to 3.13 (`.python-version`, `requires-python = ">=3.13,<3.14"`).

- `uv sync`: create or update the environment.
- `uv run nsw-causal`: run the stub entry point.

The dependencies of spec §4 are declared in `pyproject.toml` and locked in `uv.lock`. pytest, pytest-xdist and ruff are dev dependencies. `pytest` skips tests marked `slow` by default (`addopts = '-m "not slow"'`).

- `uv run pytest`. One test: `uv run pytest tests/test_file.py::test_name`
- `uv run pytest -n 8 -q`: the same suite on 8 worker processes (pytest-xdist), about 2.5 times faster.
- `uv run ruff format --check .` and `uv run ruff check .`

## Planned layout (spec §6.2, §10)

- `data/raw/nsw/`: the four Dehejia files, unchanged and tracked in git, with SHA-256 digests in `data/raw/nsw/SHA256SUMS`. Check them with `(cd data/raw/nsw && shasum -a 256 -c SHA256SUMS)`. `scripts/nsw_download.sh` fetches them from `https://users.nber.org/~rdehejia/data/`, trying lower-case names first and upper-case names second.
- `data/processed/nsw/`: derived tables.
- `src/nsw_causal/nsw.py`: the withholding loader. Estimators and simulator also live in `src/nsw_causal/`.
- `scripts/nsw_g0_reproduce.py`: the pass/fail check above.
- `notebooks/nsw_0N_*.py`: notebooks as percent-format `.py` scripts.
- `reports/nsw/`: `DATA_AUDIT.md`, `DESIGN_MEMO.md`, `DESIGN_FREEZE.md`, `ACCESS_LOG.md`, `BLINDED_STATEMENT.md`, `REPORT.md`, `DEVIATIONS.md`.

Gates: G0 data, audit, loader, tests → G1 design memo → G2 estimators and simulation, predictions scored → G3 design freeze and tagged commit → G4 placebo, estimates, sensitivity, blinded statement → G5 benchmark, PSID-1 run, report, brief, README. The unblinding order inside G3–G5 is spec §8.3. Commits that the loader's locks rely on must be on `main`.

## Conventions

- Label every number or fact *closed form*, *simulated truth*, *estimate* or *assumption*. Mark a fact taken from a secondary copy, a tool summary or memory as *confirm*; checking it is an audit task.
- Same-population rule: within any contrast, the estimate, the benchmark and the bias use the same trimmed region (R, or R_P for the placebo). Never compare numbers with different target populations.
- Style: ruff, two-space indentation, single quotes, Polars method-style expressions (`.eq()`, `.sub()`), lazy queries where natural. `ruff.toml` enforces the indentation, the quote style, line length 100 and the rule sets E, F, I, B and UP. It excludes Markdown.
- Polars 2.x runs lazy queries on the streaming engine. Row order after `group_by`, joins and `unpivot` is not guaranteed, so sort explicitly.
- NumPyro code uses `jax.random.key`, not the legacy `PRNGKey`.
- ArviZ 1.x has a different API from 0.x. Read its documentation before writing arm A5.
- BART trimming uses `bartz` (`mc_gbart(type='pbart')`), with `stochtree` as the fallback. `bartz` refuses to run with `jax_enable_x64` on, so fit BART in a step that leaves x64 off (spec §4).
- Seeds are explicit and recorded. Commands, package versions and data digests are recorded from actual runs.

## Where the work stands

Gates G0 to G5 are signed off; Lowell signed off G5 on 2026-12-07. The design freeze is the tag `nsw-design-freeze-v1`. G5 produced the benchmark (`reports/nsw/results/benchmark.md`), the PSID-1 replication (`reports/nsw/results/psid.md`), `reports/nsw/REPORT.md`, `BRIEF.md`, the README and the final `DEVIATIONS.md`. Plan 2 is retired to `specs/plans/completed/`.

The comparison with Imbens and Xu (spec line 362) is in `REPORT.md`, section "Comparison with Imbens and Xu". Their materials may now be read and cited. Lowell signed off the comparison on 2026-12-07.

After G5, *exploratory* analyses were added, logged in `DEVIATIONS.md` ("After G5"). Lowell approved the first two on 2026-12-07:

- The omitted-variable-bias analysis beside Imbens and Xu's Figure B3 (spec §9, optional): `notebooks/nsw_09_ovb_re75.py`, `results/ovb_re75.md`, and the rerun of their steps in `scripts/nsw_ix_figb3_rerun.R` and `scripts/nsw_ix_ovb_check.py`. REPORT subsection "Omitted-variable bias beside Figure B3".
- LaLonde's full male sample with CPS-SSA-1 (spec §10, stretch): raw files in `data/raw/nsw_lalonde/`, `notebooks/nsw_10_lalonde.py`, `results/lalonde.md`, region `data/processed/nsw/region_lalonde_cps.parquet`. REPORT section "LaLonde's full male sample".

The later ones follow `specs/completed/nsw-benchmark.md` (requirements R1 to R26) in the stages of `specs/completed/nsw-benchmark-roadmap.md`. Both are retired and complete. Lowell signed off Stages 1 to 7, the last on 2026-12-31:

- Stage 1: the Dehejia–Wahba subsample without the 1974 terms (`notebooks/nsw_11_dw_no74.py`), and the finding that the raw files do not identify the early assignees (`scripts/nsw_early_assignment_check.py`).
- Stage 2: second readings, the lower bound on confounding strength and the two prediction rules.
- Stage 3: new estimators on the existing regions, and A5 under both outcome models.
- Stage 4: fractional random weights, sharp bounds and block calibration.
- Stage 5: the second region on the odds scale (`region_odds_*.parquet`).
- Stage 6: the simulation of the whole pipeline (`reports/nsw/sim/stage6/`). Its phase 1 part files are not in git.
- Stage 7: wording corrections (plan 9). The roadmap holds the completion audit of R1 to R26.

After the roadmap, plan 10 examined the cause of the A5 shift on R: `scripts/nsw_a5_shift.py`, `results/a5_shift.md`.

Any further analysis is post-G5: log it in `DEVIATIONS.md` before its outcome load, label its results *exploratory*, and leave the frozen files and region files unchanged. Open items are in `specs/deferred_items.md`.
