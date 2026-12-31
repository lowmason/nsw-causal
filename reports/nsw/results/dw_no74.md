# The Dehejia–Wahba subsample without the 1974 terms (after G5, *exploratory*)

Written by `notebooks/nsw_11_dw_no74.py` on 2026-12-07. This run came after Lowell signed off G5, on a design he approved at the plan review on 2026-12-07 (plan 3, D1 and D2). It is logged in `DEVIATIONS.md` ("After G5"). It is the third cell of the 2×2 sample decomposition of `specs/completed/nsw-benchmark.md` requirement 22. Every number here is *exploratory*. Its population is R_N: the men of the DW subsample (185 treated men, 260 controls) and of CPS-SSA-1 that the trim without the 1974 terms retains. R_N is not R and not R_L, so no number here is compared with a number from R or R_L by subtraction.

- Command: `uv run python notebooks/nsw_11_dw_no74.py`, run from the head `89248eb`.
- Raw files: `data/raw/nsw/`, SHA-256 `nswre74_treated.txt` `e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3`, `nswre74_control.txt` `a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5`, `cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`, each equal to `SHA256SUMS`.
- Outcome load: one call of `nsw.load_outcomes` for `treated, control, cps`, with one `granted` row in `ACCESS_LOG.md`, purpose `post-G5 exploratory DW subsample without re74 (R22)`.
- Check before the arms: the raw difference in mean RE78 between all 185 treated men and all 260 controls is $1,794.34 (SE $671.00, unequal variances). It rounds to the DW experimental difference, $1,794 (`scripts/nsw_g0_reproduce.py:67`, passed at G0 per `reports/nsw/DATA_AUDIT.md:92`): pass.
- Basis: phi without the re74 terms: `age, age2, educ, educ2, black, hisp, married, nodegree, re75, re75_2, u75`. phi_D for A6: `age, age2, educ, educ2, black, hisp, married, nodegree`. BART covariates: `age, educ, black, hisp, married, nodegree, re75, u75`.
- Region R_N: c = 0.9, q = 0.5, first seed 20261207. File `region_dw_no74_cps.parquet`, SHA-256 `f1b9b9b23101a4cf098ec48ca6d115e6f54d9d8f2ce7e014f9a48cf6bec38e58`. The frozen and earlier region files were not used or rewritten: the 7 other files in `data/processed/nsw/` have the same SHA-256 after the run as before the BART fit.
- Bootstrap: 2000 stratified replicates, seed 20261209. A replicate in which an arm raises `CalibrationError`, `LogisticConvergenceError`, `LinAlgError` counts as failed for that arm, as in the R_L run. The frozen R run did not count `LinAlgError`.
- Packages: bartz 0.15.0, jax 0.12.1, numpy 2.5.5, polars 2.1.0, scipy 1.18.1.

Labels: counts are *closed form*. Means, estimates, intervals, weights and balance are *estimate*s, and *exploratory*. c, q, δ and the seeds are *assumption*s (fixed by the freeze for CPS-SSA-1 and reused here).

## Covariate means in the files

| sample | age | educ | black | hisp | married | nodegree | re75 | u75 |
|---|---|---|---|---|---|---|---|---|
| treated | 25.8162 | 10.3459 | 0.843243 | 0.0594595 | 0.189189 | 0.708108 | 1532.06 | 0.6 |
| control | 25.0538 | 10.0885 | 0.826923 | 0.107692 | 0.153846 | 0.834615 | 1266.91 | 0.684615 |
| cps | 33.2252 | 12.0275 | 0.0735368 | 0.072036 | 0.711731 | 0.295835 | 13650.8 | 0.109305 |

## Region R_N

| group | in the files | retained |
|---|---|---|
| treated | 185 | 161 |
| control | 260 | 217 |
| comparison | 15992 | 5230 |

Seed stability (freeze §5.5: more than 5 NSW men changing status doubles ndpost and nskip once). Flagged: False.

| ndpost | nskip | changed_treated | changed_control | changed_cps |
|---|---|---|---|---|
| 2000 | 2000 | 0 | 0 | 158 |

| seed | ndpost | nskip | chains | seconds |
|---|---|---|---|---|
| 20261207 | 2000 | 2000 | 4 | 99.6 |
| 20261208 | 2000 | 2000 | 4 | 104.4 |

## Weights and balance on R_N (no outcome)

| arm | Kish ESS | largest weight share |
|---|---|---|
| A2 | 211.03 | 0.0240098 |
| A6 | 608.985 | 0.005335 |

Standardized differences, treated minus comparison, over the pooled SD.

| covariate | unweighted | A2 weighted |
|---|---|---|
| age | -0.156356 | -0.0522661 |
| educ | -0.299235 | 0.0106571 |
| black | 1.54037 | -0.0383548 |
| hisp | -0.262587 | 0.0252572 |
| married | -0.468045 | 0.04388 |
| nodegree | 0.39761 | -0.0268394 |
| re75 | -0.743736 | 0.0246328 |
| u75 | 0.599819 | -0.0368124 |

## Benchmark, estimates and bias on R_N (dollars)

`bench` is the retained treated mean minus the retained control mean. `att_A6` is the treated mean of RE78 − RE75 minus the A6 weighted comparison mean of the same. `b_<arm>` = `att_<arm>` − `bench`, in each replicate.

| column | point | lo90 | hi90 | lo95 | hi95 | n_failed | boot_sd |
|---|---|---|---|---|---|---|---|
| bench | 2073.17 | 916.014 | 3316.37 | 646.059 | 3543.62 | 0 | 740.666 |
| att_A2 | 1566.08 | 358.591 | 2837.98 | 92.842 | 3157.17 | 0 | 762.345 |
| b_A2 | -507.088 | -1455.92 | 455.809 | -1624.34 | 635.691 | 0 | 583.883 |
| att_A6 | 2857.74 | 1767.2 | 4095.47 | 1542.88 | 4345.2 | 0 | 727.787 |
| b_A6 | 784.572 | -80.8328 | 1637.51 | -240.383 | 1813.42 | 0 | 517.933 |

## Verdicts (spec §8.2, δ = $3,400)

| arm | failed replicates | verdict |
|---|---|---|
| A2 | 0 | agrees within delta |
| A6 | 0 | agrees within delta |
