# Benchmark, bias and verdicts on R (spec §8.3 step 6)

Written by `notebooks/nsw_07_benchmark.py` on 2026-12-07. This is the unblinding step: the first read of the experimental controls' 1978 earnings. `reports/nsw/BLINDED_STATEMENT.md` was on `refs/heads/main` before the first load (plan D1).

- Command: `uv run python notebooks/nsw_07_benchmark.py`, run from the head `fce01f9` (the notebook and these results are committed on top of it).
- Outcome loads, both with `allow_control=True`: `control`, purpose `G5 step 6 RE78 audit`; `treated, control, cps`, purpose `G5 step 6 benchmark`. Each added one `granted` row to `reports/nsw/ACCESS_LOG.md`. The notebook checked both rows before it wrote any file.
- Region: `region_cps.parquet`, SHA-256 `ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8` (freeze §5.4). Retained men: 154 treated, 204 control, 3,979 comparison (freeze §5.3).
- Bootstrap: 2000 stratified replicates, seed 20261209, group keys `treated`, `control` and `comparison` (freeze §6.2), every nuisance model refitted in each replicate. Seed and count are *assumption*s.
- Benchmark (spec §8.2): the retained treated mean minus the unweighted mean of the retained experimental controls. Randomization within R makes it unbiased for the ATT on R.
- Bias: b̂ = the arm's ATT minus the benchmark. For A0 to A4 that is the retained control mean minus the arm's estimated control mean (spec §8.2). A positive b̂ means the arm overstates the effect. Benchmark and every b̂ come from the same replicates, so each b̂ interval includes the sampling variance of the controls.
- δ = \$3,400 (freeze §2), half of LaLonde's \$6,800 cost per non-AFDC trainee.
- Packages: numpyro 0.22.0, jax 0.12.1, arviz 1.3.0, numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): `nswre74_treated.txt` `e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3`; `nswre74_control.txt` `a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5`; `cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`; `psid_controls.txt` `73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc`.
- Run time: 53 s for the bootstrap, 21 s for the A5 refit.
- Replicates: `reports/nsw/results/boot_r_cps_step6.parquet` holds one row per replicate. It has the columns of `boot_r_cps_step3.parquet` plus `ybar_c`, `bench`, `bench_adj` and `b_<arm>`, all in \$1,000s.

Labels: the benchmark, the bias estimates, their intervals and the Λ_b value are *estimate*s. The verdict rules, δ, the seed and the replicate count are *assumption*s (spec §8.2, freeze §2 and §6.2). The digests are *closed form*. All dollars are 1982 dollars of RE78.

## Benchmark (dollars of RE78)

*estimate*. `point` is the statistic on the full groups. `lo90`/`hi90` and `lo95`/`hi95` are percentile intervals over the replicates, `boot_sd` the bootstrap SD (ddof 1), and `n_failed` the count of replicates with no value. The regression-adjusted benchmark is the coefficient on A in least squares of RE78 on [1, A, phi] among the retained NSW men (plan G9). It is a check only: verdicts use the unadjusted benchmark (freeze §2).

| quantity | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|
| retained treated mean | 6908.95 | 5817.49 | 8074.8 | 5677.15 | 8325.4 | 693.977 | 0 |
| retained control mean | 4871.65 | 4234.37 | 5522.45 | 4137.54 | 5676.36 | 388.579 | 0 |
| benchmark, treated mean minus control mean | 2037.3 | 816.063 | 3433.38 | 593.491 | 3623.54 | 802.012 | 0 |
| regression-adjusted benchmark (check only) | 1991.3 | 710.89 | 3373.8 | 492.57 | 3690.96 | 821.392 | 0 |

## Check of the regression-adjusted benchmark (plan G9)

*estimate*. Freeze §2: the report says so if the two benchmarks differ by more than the unadjusted benchmark's standard error, taken here as its bootstrap SD. They do not.

| quantity | value |
|---|---|
| |bench_adj - bench|, dollars | 46 |
| bootstrap SD of bench, dollars | 802 |
| flag: the gap exceeds the SD | no |

## Bias b̂ by arm (dollars of RE78)

*estimate*. b̂ = the arm's ATT minus the benchmark, in the same replicate. For A6 the ATT is in RE78 − RE75, and b̂ = the retained control mean of RE78 minus (the A6 weighted comparison mean of RE78 − RE75 plus the treated mean of RE75). Intervals as above. A0, A1, A3 and A4 get no verdict (spec §8.2): they are reported with their estimates and intervals only.

| arm | what | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|---|
| A0 | unweighted comparison mean | -4015.74 | -4693.25 | -3347.2 | -4814.43 | -3143.1 | 411.309 | 0 |
| A1 | linear outcome model on phi | -737.107 | -1538.66 | 83.2082 | -1687.18 | 263.053 | 506.638 | 0 |
| A2 | odds weights on phi (primary arm) | -111.874 | -1071.43 | 898.616 | -1259.45 | 1050.1 | 595.212 | 0 |
| A3 | entropy-balancing calibration weights on phi | -383.282 | -1280.4 | 537.614 | -1467.39 | 730.791 | 557.057 | 0 |
| A4 | augmented: A1 plus A2-weighted A1 residuals | -372.123 | -1353.53 | 617.03 | -1587.3 | 807.151 | 601.06 | 0 |
| A6 | conditional DiD: A2 odds weights on phi_D, outcome RE78 - RE75 | 192.875 | -722.13 | 1154.4 | -899.964 | 1305.14 | 566.811 | 0 |

## Verdicts: A2 and A6 only (spec §8.2; freeze §2)

*estimate* for b̂ and its intervals; the rules are *assumption*s. Spec §8.2 with δ = \$3,400: "inconsistent" when the 95% interval excludes zero, "agrees within δ" when the 90% interval lies inside [−δ, δ] (endpoints included, plan G8), and "inconclusive" when neither holds. Both of the first two can hold: a bias that is detectable and smaller than δ. Dollars are rounded to the nearest dollar here; the verdicts use the unrounded values. **No multiplicity correction is applied** (spec §8.2): the two verdicts answer two different pre-registered questions, one for each identifying assumption (no unmeasured confounding for A2, conditional parallel trends for A6). The other arms get no verdict, so there is no family of tests to correct.

| arm | b_hat | 95% interval | 90% interval | n_failed | 95% excludes 0 | 90% inside [-δ, δ] | verdict |
|---|---|---|---|---|---|---|---|
| A2 | -112 | [-1,259, 1,050] | [-1,071, 899] | 0 | no | yes | agrees within delta |
| A6 | 193 | [-900, 1,305] | [-722, 1,154] | 0 | no | yes | agrees within delta |

## A5 against the benchmark: no verdict

*estimate*, **no verdict** (spec §8.2). From the two-part model that G4 selected (`a5.md`), refitted here: seed 20261213, control-mean seed 20261214, 4,000 posterior draws. Each draw is the retained control mean (\$4,871.65, held fixed) minus one posterior draw of the control mean E[Y(0) | S = 1] (`a5_control_mean`). It has the sign of every arm's b̂. `mean` is the point estimate. The interval omits the controls' sampling variance, because the controls' mean is held fixed, and it is a posterior interval, not a stratified bootstrap interval. It is not on the footing of the other rows, which is why A5 gets no verdict. The A5 ATT (`a5_att`, *exploratory* since L7) is not used.

| quantity | mean | median | sd | lo90 | hi90 | lo95 | hi95 |
|---|---|---|---|---|---|---|---|
| b̂ of A5: ybar_c minus the control-mean draw | -1488.04 | -1473 | 439.704 | -2233.38 | -795.142 | -2401.05 | -670.157 |

### A5 reproduction check

*estimate*. The refit's control-mean summary against `a5.md`'s row "control mean, E[Y(0) given S = 1]", both at six significant digits, in dollars. Every statistic matches.

| statistic | a5.md (G4) | refit (G5) | equal |
|---|---|---|---|
| mean | 6359.69 | 6359.69 | True |
| median | 6344.65 | 6344.65 | True |
| sd | 439.704 | 439.704 | True |
| lo90 | 5666.79 | 5666.79 | True |
| hi90 | 7105.03 | 7105.03 | True |
| lo95 | 5541.81 | 5541.81 | True |
| hi95 | 7272.71 | 7272.71 | True |

## Reproduction of step 3 (plan Review Focus 2)

*estimate*. Every replicate of this run has the `fingerprint` (crc32 of the drawn indices) of the same replicate in `boot_r_cps_step3.parquet`: True. Each `cm_` and `att_` column has the same NaN pattern and agrees within 1e-10. Largest difference over the `cm_` columns: 0; over the `att_` columns: 0.

| column | same NaN pattern | max abs diff ($1,000s) |
|---|---|---|
| cm_A0 | True | 0 |
| att_A0 | True | 0 |
| cm_A1 | True | 0 |
| att_A1 | True | 0 |
| cm_A2 | True | 0 |
| att_A2 | True | 0 |
| cm_A3 | True | 0 |
| att_A3 | True | 0 |
| cm_A4 | True | 0 |
| att_A4 | True | 0 |
| cm_A6 | True | 0 |
| att_A6 | True | 0 |

## Failed replicates (plan G10)

*estimate*. More than the limit for A2 or A6 would have stopped the run before this file.

| arm | n_boot | n_failed | limit |
|---|---|---|---|
| A0 | 2000 | 0 |  |
| A1 | 2000 | 0 |  |
| A2 | 2000 | 0 | 20 |
| A3 | 2000 | 0 |  |
| A4 | 2000 | 0 |  |
| A6 | 2000 | 0 | 20 |

## ATT by arm in this run (dollars of RE78)

*estimate*. The same values as `estimates.md` (the notebook asserts the point values to its printed precision), shown so that b̂ = ATT − benchmark can be read off.

| quantity | point | lo90 | hi90 | lo95 | hi95 | boot_sd | n_failed |
|---|---|---|---|---|---|---|---|
| A0: unweighted comparison mean | -1978.44 | -3086.54 | -763.83 | -3279.45 | -543.575 | 706.89 | 0 |
| A1: linear outcome model on phi | 1300.19 | 83.9467 | 2533.58 | -108.995 | 2806.56 | 750.651 | 0 |
| A2: odds weights on phi (primary arm) | 1925.43 | 654.978 | 3340.31 | 370.923 | 3552.7 | 818.714 | 0 |
| A3: entropy-balancing calibration weights on phi | 1654.02 | 434.081 | 2947.02 | 173.126 | 3215.23 | 781.565 | 0 |
| A4: augmented: A1 plus A2-weighted A1 residuals | 1665.18 | 400.49 | 3026.08 | 136.605 | 3231.21 | 807.243 | 0 |
| A6: conditional DiD: A2 odds weights on phi_D, outcome RE78 - RE75 | 2230.17 | 983.976 | 3575.38 | 705.352 | 3823.81 | 795.522 | 0 |
