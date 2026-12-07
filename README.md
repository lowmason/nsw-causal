# NSW benchmark

Designed and directed by Lowell Mason; implemented with Claude Code. Design decisions, predictions and the blinded statement are Lowell's own.

**Question.** Without the experiment, would covariate adjustment on a non-experimental comparison sample (CPS-SSA-1) have recovered the National Supported Work program's effect on 1978 earnings? And would the analyst have known whether to trust it?

**Verdict** (spec §8.2). Region R holds 154 treated men, 204 experimental controls and 3,979 CPS-SSA-1 men. All values are *estimate*s in 1982 dollars.

| | Point | 90% interval | 95% interval | Verdict |
|---|---|---|---|---|
| Experimental benchmark on R | \$2,037 | [\$816, \$3,433] | [\$593, \$3,624] | reference |
| A2, the primary arm: bias b̂ | −\$112 | [−\$1,071, \$899] | [−\$1,259, \$1,050] | agrees within δ |
| A6, conditional DiD: bias b̂ | \$193 | [−\$722, \$1,154] | [−\$900, \$1,305] | agrees within δ |

- δ = \$3,400, fixed before the benchmark was opened. "Agrees within δ" means that the 90% interval of b̂ lies inside [−\$3,400, \$3,400].
- The A2 estimate of the effect is \$1,925, with 95% interval [\$371, \$3,553].
- Agreement within δ is not proof of the identifying assumption. Balance, model fit, the placebo and agreement among arms cannot prove it either.
- The placebo on 1975 earnings was inconclusive. The 95% sensitivity interval for A2 contains 0 from Λ\* = 1.0752.

**Beside Imbens and Xu (2025).** Their LDW analysis uses the same data with a similar trimming design. Their trimmed samples hold different men: 163 treated men matched 1:1 to CPS-SSA-1 men, against 154 treated men and 3,979 CPS-SSA-1 men in R. So the two studies are set side by side, each on its own population. Their figures are *estimate*s from their tutorial, chapter 2.

- On CPS-SSA-1, most of their adjusted estimates also fall below their own benchmark of \$1,911, by a few hundred dollars.
- Their placebo on 1975 earnings fails a test against zero. This project's A2 placebo interval also excludes zero. The freeze's margin rule calls it inconclusive. The rule differs, not the estimate.
- On PSID-1, both studies find negative estimates beside a benchmark near zero. Imbens and Xu say the methods fail there. Here A2 and A6 agree within δ only because δ is wide.

Full report: [`reports/nsw/REPORT.md`](reports/nsw/REPORT.md). One-page brief: [`reports/nsw/BRIEF.md`](reports/nsw/BRIEF.md).

## What is in the project

- A design frozen before any outcome was seen: [`DESIGN_FREEZE.md`](reports/nsw/DESIGN_FREEZE.md), tag `nsw-design-freeze-v1`.
- A bias estimand b̂ with its own bootstrap interval, so that agreement with the benchmark is a test.
- Trimming by probit BART with a posterior overlap rule.
- A sensitivity analysis for the odds weights, with a calibration against 1975 earnings.
- Lowell's [blinded statement](reports/nsw/BLINDED_STATEMENT.md), written before the benchmark was opened, set beside the benchmark in the report.
- Lowell's predictions, written before each result and scored after it.
- A comparison with Imbens and Xu's results, each study on its own population (report section "Comparison with Imbens and Xu").
- Two *exploratory* analyses added after the G5 sign-off (Lowell approved the first, the second is not yet reviewed): an omitted-variable-bias analysis set beside Imbens and Xu's Figure B3, and LaLonde's full male sample (297 treated men, no 1974 earnings). On LaLonde's sample, A2's bias interval excludes zero, while A6 agrees within δ (report sections "Omitted-variable bias beside Figure B3" and "LaLonde's full male sample").

## How to reproduce

1. Install [uv](https://docs.astral.sh/uv/). Then run `uv sync`. Python is pinned to 3.13 and every package version is locked in `uv.lock`.
2. Check the data. The four raw files are in `data/raw/nsw/`. Run `(cd data/raw/nsw && shasum -a 256 -c SHA256SUMS)`. It must print `OK` four times. `scripts/nsw_download.sh` downloads the files again if needed.
3. Run the tests: `uv run pytest`, `uv run ruff format --check .` and `uv run ruff check .`.
4. Run the notebooks in order, from the repository root:
   1. `uv run python notebooks/nsw_01_audit.py`
   2. `uv run python notebooks/nsw_02_design.py`
   3. `uv run python notebooks/nsw_03_placebo.py`
   4. `uv run python notebooks/nsw_04_estimates.py`
   5. `uv run python notebooks/nsw_05_a5.py`
   6. `uv run python notebooks/nsw_06_sensitivity.py`
   7. `uv run python notebooks/nsw_07_benchmark.py`
   8. `uv run python notebooks/nsw_08_psid.py`
   9. `uv run python notebooks/nsw_09_ovb_re75.py` (exploratory, after G5)
   10. `uv run python notebooks/nsw_10_lalonde.py` (exploratory, after G5)
5. The simulation commands are in [`reports/nsw/sim/TABLE.md`](reports/nsw/sim/TABLE.md).

The notebooks rewrite the result files in `reports/nsw/results/` and append rows to `reports/nsw/ACCESS_LOG.md`. Notebooks 07 and 08 load the experimental controls' 1978 earnings, and notebook 10 loads those of LaLonde's controls. Notebook 02 rewrites the frozen region files `data/processed/nsw/region_cps.parquet` and `region_placebo_cps.parquet`. Its fixed seeds reproduce them byte for byte, and the later notebooks refuse a region file whose digest differs from the freeze. If a later notebook stops with `RegionDigestError`, restore the files with `git checkout -- data/processed/nsw/`. Seeds, commands and digests are in the report's section "Reproducibility".

## Repository layout

- `data/raw/nsw/`: the four Dehejia–Wahba files, unchanged, with `SHA256SUMS`.
- `data/raw/nsw_lalonde/`: LaLonde's male sample files from the same page, with their own `SHA256SUMS`. Used only by the exploratory notebook 10.
- `data/processed/nsw/`: the frozen CPS-SSA-1 region files. Later steps wrote the near-treated sets, the PSID-1 region files and the LaLonde region file (`region_lalonde_cps.parquet`), and these are not frozen.
- `src/nsw_causal/`: the loader that withholds outcomes, the estimators, the simulator, the sensitivity model and the verdict rules.
- `notebooks/`: the analysis steps, as percent-format `.py` scripts.
- `scripts/`: the download, the check of published figures and the simulation runner.
- `tests/`: the test suite.
- `reports/nsw/`: the audit, the memo, the freeze, the access log, the blinded statement, the deviations log, the report and the brief.
- `reports/nsw/results/`, `reports/nsw/sim/` and `reports/nsw/figures/`: the result files of each step.
- `specs/`: the project spec and its plans.
