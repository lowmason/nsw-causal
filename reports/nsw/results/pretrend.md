# Pre-trend check for A6 on R_P (spec §8.2): no verdict

Written by `notebooks/nsw_04_estimates.py` on 2026-12-07. This is a diagnostic. It gets **no verdict** (spec §8.2): the trimming of R_P used RE74, and there is one pre-period. RE74 and RE75 are covariates, so no outcome was loaded for this check.

- Command: `uv run python notebooks/nsw_04_estimates.py`, run from the head `2615169` (the notebook and these results are committed on top of it).
- Statistic: the treated mean of (RE75 - RE74) minus the A2-weighted comparison mean of (RE75 - RE74), on R_P. The weights are A2 odds weights on phi of `age, age2, educ, educ2, black, hisp, married, nodegree` and an intercept. This is phi_D without the RE74 terms (freeze §4).
- Region: `region_placebo_cps.parquet`, SHA-256 `481b4b574d786c77e30b35e164ee7a34abc208db02e7df64af1ddeb96044f2d1` (freeze §5.4). Retained men: 154 treated, 207 control, 6,547 comparison (freeze §5.3).
- Bootstrap: 2000 stratified replicates, seed 20261209, group keys `treated`, `control` and `comparison` (freeze §6.2). Both seed and count are *assumption*s.
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Run time: 28 s for the bootstrap.

Labels: the contrast, intervals, means and weight diagnostics are *estimate*s. The seed and the replicate count are *assumption*s.

## Pre-trend contrast (dollars of RE75 - RE74), no verdict

*estimate*, 1982 dollars. `point` is the statistic on the full groups. `lo90` and `hi90` are the 90% percentile interval, `lo95` and `hi95` the 95% interval, `boot_sd` the bootstrap SD (ddof 1), and `n_failed` the count of replicates with no value (NaN). No verdict (spec §8.2).

| contrast | point | lo90 | hi90 | lo95 | hi95 | n_failed | boot_sd |
|---|---|---|---|---|---|---|---|
| A2-weighted contrast of RE75 - RE74 | -464.583 | -1074.17 | 159.327 | -1184.03 | 260.779 | 0 | 375.912 |

## Means of RE75 - RE74 on R_P (dollars)

*estimate*, on the full groups. The contrast is the first row minus the last. The unweighted comparison mean is shown for context only.

| quantity | dollars |
|---|---|
| treated mean of RE75 - RE74 | -743.305 |
| comparison mean, unweighted | 359.501 |
| comparison mean, A2-weighted | -278.722 |

## A2 weight diagnostics for the pre-trend check

*estimate*, from one fit on the full groups (the fit that gives `point`). Kish ESS = (sum w)^2 / sum w^2. `max_weight_share` is the largest weight over the sum of the weights.

| arm | n_treated | n_comparison | kish_ess | max_weight_share |
|---|---|---|---|---|
| A2 on phi of the pre-trend terms | 154 | 6547 | 648.971 | 0.00496333 |
