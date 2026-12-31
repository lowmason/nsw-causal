# NSW benchmark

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
- The placebo on 1975 earnings was inconclusive. The 95% sensitivity interval for A2 contains 0 from Λ\* = 1.0752. Λ also absorbs misspecification of the odds model, so this is fragility to any departure, not to confounding alone. An *exploratory* second reading of the placebo is "detected difference" ([`second_readings.md`](reports/nsw/results/second_readings.md)).

**Beside Imbens and Xu (2025).** Their LDW analysis uses the same data with a similar trimming design. Their trimmed samples hold different men: 163 treated men matched 1:1 to CPS-SSA-1 men, against 154 treated men and 3,979 CPS-SSA-1 men in R. So the two studies are set side by side, each on its own population. Their figures are *estimate*s from their tutorial, chapter 2.

- On CPS-SSA-1, most of their adjusted estimates also fall below their own benchmark of \$1,911, by a few hundred dollars. They warn that this sample is an outlier in how well it recovers the benchmark. The agreement here carries the same warning.
- Their placebo on 1975 earnings fails a test against zero. This project's A2 placebo interval also excludes zero. The freeze's margin rule calls it inconclusive. The rule differs, not the estimate. The *exploratory* second reading, "detected difference", agrees with their test.
- On PSID-1, both studies find negative estimates beside a benchmark near zero. Imbens and Xu say the methods fail there. Here A2 and A6 agree within δ only because δ is wide.

Full report: [`reports/nsw/REPORT.md`](reports/nsw/REPORT.md). One-page brief: [`reports/nsw/BRIEF.md`](reports/nsw/BRIEF.md).

## What is in the project

- A design frozen before any outcome was seen: [`DESIGN_FREEZE.md`](reports/nsw/DESIGN_FREEZE.md), tag `nsw-design-freeze-v1`.
- A bias estimand b̂ with its own bootstrap interval, so that agreement with the benchmark is a test.
- Trimming by probit BART with a posterior overlap rule.
- A sensitivity analysis for the odds weights, with a calibration against 1975 earnings.
- [blinded statement](reports/nsw/BLINDED_STATEMENT.md), written before the benchmark was opened, set beside the benchmark in the report.
- Predictions, written before each result and scored after it.
- A comparison with Imbens and Xu's results, each study on its own population (report section "Comparison with Imbens and Xu").
- *Exploratory* analyses added after the G5 sign-off (2026-12-07). None changes a frozen value or verdict. Each is in the report section named here:
  - An omitted-variable-bias analysis set beside Imbens and Xu's Figure B3 ("Omitted-variable bias beside Figure B3").
  - LaLonde's full male sample, with 297 treated men and no 1974 earnings ("LaLonde's full male sample"). A2's bias interval excludes zero there, and A6 agrees within δ. So agreement on the Dehejia–Wahba subsample is fragile. It does not show that A6 is more reliable.
  - The Dehejia–Wahba subsample without the 1974 terms ("The 2×2 sample decomposition"). A check of the raw files found that they do not identify the early assignees, so that subsample cannot be run.
  - Second readings of the verdicts and the placebo, and a lower bound on confounding strength (blocks headed "Second reading").
  - New estimates: controls as pseudo-treated, an adjusted benchmark, a doubly robust A6, and A5 under both outcome models (blocks headed "New estimate"). The report also explains the A5 shift in the retained draws on R.
  - Fractional random weights, sharp bounds and a block calibration of Λ (blocks headed "Resampling and sensitivity").
  - A second region, cut on the odds scale (blocks headed "Second region").
  - A simulation of the whole pipeline, with verdict rates and interval coverage ("The whole pipeline under simulation", [`TABLE.md`](reports/nsw/sim/stage6/TABLE.md)).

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
   11. `uv run python notebooks/nsw_11_dw_no74.py` (exploratory, after G5)
5. The simulation commands are in [`reports/nsw/sim/TABLE.md`](reports/nsw/sim/TABLE.md).
6. The other *exploratory* steps are scripts in `scripts/`. The report's table "Commands and runs" gives each command, the commit it ran from and its output.

The notebooks rewrite the result files in `reports/nsw/results/` and append rows to `reports/nsw/ACCESS_LOG.md`. Notebooks 07, 08 and 11 load the experimental controls' 1978 earnings, and notebook 10 loads those of LaLonde's controls. Four scripts also load the experimental controls' 1978 earnings: `nsw_g0_reproduce.py` (it prints pass or fail only), `nsw_new_estimates.py`, `nsw_frw.py` and `nsw_odds_region_run.py`. Of these, `nsw_new_estimates.py` and `nsw_frw.py` also load those of LaLonde's controls. Notebook 02 rewrites the frozen region files `data/processed/nsw/region_cps.parquet` and `region_placebo_cps.parquet`. Its fixed seeds reproduce them byte for byte, and the later notebooks refuse a region file whose digest differs from the freeze. If a later notebook stops with `RegionDigestError`, restore the files with `git checkout -- data/processed/nsw/`. Seeds, commands and digests are in the report's section "Reproducibility".

## Repository layout

- `data/raw/nsw/`: the four Dehejia–Wahba files, unchanged, with `SHA256SUMS`.
- `data/raw/nsw_lalonde/`: LaLonde's male sample files from the same page, with their own `SHA256SUMS`. Used only by *exploratory* steps after G5: notebook 10 and several scripts.
- `data/processed/nsw/`: the frozen CPS-SSA-1 region files. Later steps wrote the near-treated sets, the PSID-1 region files, the LaLonde region file (`region_lalonde_cps.parquet`), the subsample region without the 1974 terms (`region_dw_no74_cps.parquet`) and the four second-region files (`region_odds_*.parquet`). These are not frozen.
- `src/nsw_causal/`: the loader that withholds outcomes, the estimators, the simulator, the sensitivity model and the verdict rules.
- `notebooks/`: the analysis steps, as percent-format `.py` scripts.
- `scripts/`: the download, the check of published figures, the simulation runners and the *exploratory* runs after G5.
- `tests/`: the test suite.
- `reports/nsw/`: the audit, the memo, the freeze, the access log, the blinded statement, the deviations log, the report and the brief.
- `reports/nsw/results/`, `reports/nsw/sim/` and `reports/nsw/figures/`: the result files of each step.
- `specs/`: the project spec and its plans.
