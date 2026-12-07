# Omitted-variable bias with `re75` alone as the benchmark, on R (after G5, *exploratory*)

Written by `notebooks/nsw_09_ovb_re75.py` on 2026-12-07. This analysis ran after Lowell signed off G5. It is logged in `DEVIATIONS.md` ("After G5") and every number in it is *exploratory*. Its target is the coefficient of A in least squares, as in `ovb.md`, not an arm. `ovb.md` states when that coefficient is the ATT. This file gives no verdict.

- Command: `uv run python notebooks/nsw_09_ovb_re75.py`, run from the head `43151d8`.
- Outcome load: `treated, cps`, purpose `post-G5 exploratory OVB re75`. The controls are not loaded.
- Region: `region_cps.parquet`, SHA-256 `ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8`. The regression has 4133 men: 154 retained treated men and 3979 retained CPS-SSA-1 men.
- Bases. `phi`: the 14 terms of the freeze (an intercept is added). `linear`: the ten covariates of Imbens and Xu, `age, educ, black, hisp, married, nodegree, re74, re75, u74, u75`, with an intercept. Earnings enter in $1,000s. That changes no t-statistic or partial R².
- Benchmarks. The group `re75, re75_2, u75` of `ovb.md`, and `re75` alone, which is what Imbens and Xu use. On the linear basis the group and `re75` alone differ only by `u75`, so only `re75` alone is run there.
- k: k_D = k_Y = k for k = 1, 2, 3 (*assumption*), as in sensemakr's default.
- Check: the grouped benchmark on phi at k = 1 reproduces `ovb.md` (adjusted coefficient -386.378 dollars against -386.378).
- Formulas: `src/nsw_causal/ovb.py`. On 2026-12-07 its `fit_ovb`, `robustness_value` and `benchmark_bounds` were checked against sensemakr 0.1.6 (R 4.6.1, grf 2.6.1) on Imbens and Xu's Figure B3 samples. They agreed to every digit that sensemakr prints: coefficient 1906.573, RV 0.1169817 and adjusted coefficients 1870.991, 1835.404 and 1799.810 on their CPS sample, and −271.1291 at k = 1 on their PSID sample. That check is not part of this run.
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.

Labels: coefficients, standard errors, t, RV, partial R² values and adjusted results are *estimate*s, and *exploratory*. Degrees of freedom are *closed form*. k is an *assumption*.

## The regressions

| basis | benchmark | coefficient, dollars | se, dollars | t | dof | RV, q = 1 | RV, q = 1, α = 0.05 | benchmark R²(A ~ X_j | rest) | benchmark R²(y ~ X_j | A, rest) |
|---|---|---|---|---|---|---|---|---|---|
| phi | group re75, re75_2, u75 | 1113.69 | 593.264 | 1.87722 | 4117 | 0.0288319 | 0 | 0.0166377 | 0.08023 |
| phi | re75 alone | 1113.69 | 593.264 | 1.87722 | 4117 | 0.0288319 | 0 | 0.00313042 | 0.00998768 |
| linear | re75 alone | 1004.34 | 582.753 | 1.72345 | 4121 | 0.0264891 | 0 | 0.0116401 | 0.0623336 |

## Adjusted coefficients for a confounder k times as strong as the benchmark

The adjustment moves the coefficient toward zero by the largest bias that such a confounder can cause (Cinelli and Hazlett, equation (13)).

| basis | benchmark | k | adjusted coefficient, dollars | adjusted se, dollars | adjusted t | R²(A ~ Z | X) | bound R²(y ~ Z | A, X) |
|---|---|---|---|---|---|---|---|
| phi | group re75, re75_2, u75 | 1 | -386.378 | 570.784 | -0.676925 | 0.0169192 | 0.0902308 |
| phi | group re75, re75_2, u75 | 2 | -1913.48 | 546.428 | -3.5018 | 0.0338383 | 0.180567 |
| phi | group re75, re75_2, u75 | 3 | -3468.73 | 519.963 | -6.6711 | 0.0507575 | 0.271012 |
| phi | re75 alone | 1 | 898.422 | 591.246 | 1.51954 | 0.00314025 | 0.010152 |
| phi | re75 alone | 2 | 682.47 | 589.135 | 1.15843 | 0.0062805 | 0.0203044 |
| phi | re75 alone | 3 | 465.829 | 587.002 | 0.793572 | 0.00942075 | 0.0304572 |
| linear | re75 alone | 1 | -61.1011 | 565.983 | -0.107956 | 0.0117772 | 0.0680619 |
| linear | re75 alone | 2 | -1139.66 | 548.188 | -2.07896 | 0.0235544 | 0.136162 |
| linear | re75 alone | 3 | -2231.7 | 529.325 | -4.21612 | 0.0353316 | 0.204301 |
