# LaLonde's full male sample with CPS-SSA-1 (after G5, *exploratory*)

Written by `notebooks/nsw_10_lalonde.py` on 2026-12-07. This run came after Lowell signed off G5, on a design he approved on 2026-12-07. It is logged in `DEVIATIONS.md` ("After G5"). Every number here is *exploratory*. Its population, R_L, is not R or R_psid, so no number here is compared with a number from those regions.

- Command: `uv run python notebooks/nsw_10_lalonde.py`, run from the head `6f3f85a`.
- Raw files: `data/raw/nsw_lalonde/` from <https://users.nber.org/~rdehejia/data/>, SHA-256 `nsw_treated.txt` `ab65cd58de17a78b692e66e4d714219259ac180428f24c42ddbb928cfb1820fe`, `nsw_control.txt` `8fd745ed2c3426bb77e34b395fb84d456d346ba545af58a65b4963160b0699fd`. CPS-SSA-1: `cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`.
- Outcome loads: CPS-SSA-1 through `nsw.load_outcomes`, and the two LaLonde files, each with one `granted` row in `ACCESS_LOG.md`, purpose `post-G5 exploratory LaLonde sample`.
- Basis: phi without the re74 terms: `age, age2, educ, educ2, black, hisp, married, nodegree, re75, re75_2, u75`. phi_D for A6: `age, age2, educ, educ2, black, hisp, married, nodegree`. BART covariates: `age, educ, black, hisp, married, nodegree, re75, u75`.
- Region R_L: c = 0.9, q = 0.5, first seed 20261207. File `region_lalonde_cps.parquet`, SHA-256 `1db7de9ecd52c8963a84cfd1e00b87a83c2e4b77f30ed60348f1a8f53f095911`. The frozen region files were not read or written.
- Bootstrap: 2000 stratified replicates, seed 20261209. A replicate in which an arm raises `CalibrationError`, `LogisticConvergenceError` or `LinAlgError` counts as failed for that arm.
- Packages: bartz 0.15.0, jax 0.12.1, numpy 2.5.5, polars 2.1.0, scipy 1.18.1.

Labels: counts are *closed form*. Means, estimates, intervals, weights and balance are *estimate*s, and *exploratory*. c, q, δ and the seeds are *assumption*s (fixed by the freeze for CPS-SSA-1 and reused here).

## Check against Dehejia (2005)

The raw difference in mean RE78 between all 297 treated men and all 425 controls is $886.30 (SE $488.20, unequal variances). Dehejia (2005) gives $886 (SE 472) for this sample (*confirm*). The point estimate rounds to $886: pass.

## Covariate means in the files

| sample | age | educ | black | hisp | married | nodegree | re75 | u75 |
|---|---|---|---|---|---|---|---|---|
| treated | 24.6263 | 10.3805 | 0.801347 | 0.0942761 | 0.16835 | 0.73064 | 3066.1 | 0.373737 |
| control | 24.4471 | 10.1882 | 0.8 | 0.112941 | 0.157647 | 0.814118 | 3026.68 | 0.418824 |
| cps | 33.2252 | 12.0275 | 0.0735368 | 0.072036 | 0.711731 | 0.295835 | 13650.8 | 0.109305 |

## Region R_L

| group | in the files | retained |
|---|---|---|
| treated | 297 | 267 |
| control | 425 | 378 |
| comparison | 15992 | 7951 |

Seed stability (freeze §5.5: more than 5 NSW men changing status doubles ndpost and nskip once). Flagged: False.

| ndpost | nskip | changed_treated | changed_control | changed_cps |
|---|---|---|---|---|
| 2000 | 2000 | 3 | 3 | 416 |
| 4000 | 4000 | 3 | 2 | 204 |

| seed | ndpost | nskip | chains | seconds |
|---|---|---|---|---|
| 20261207 | 2000 | 2000 | 4 | 105.7 |
| 20261208 | 2000 | 2000 | 4 | 103.5 |
| 20261207 | 4000 | 4000 | 4 | 206.7 |
| 20261208 | 4000 | 4000 | 4 | 206.5 |

## Weights and balance on R_L (no outcome)

| arm | Kish ESS | largest weight share |
|---|---|---|
| A2 | 349.687 | 0.0134521 |
| A6 | 569.933 | 0.00561515 |

Standardized differences, treated minus comparison, over the pooled SD.

| covariate | unweighted | A2 weighted |
|---|---|---|
| age | -0.41058 | -0.0384013 |
| educ | -0.371875 | 0.0349548 |
| black | 1.64297 | -0.0246271 |
| hisp | -0.0466616 | 0.018842 |
| married | -0.649999 | 0.0322094 |
| nodegree | 0.599518 | -0.0240339 |
| re75 | -0.735664 | 0.0203843 |
| u75 | 0.312885 | -0.068769 |

## Benchmark, estimates and bias on R_L (dollars)

`bench` is the retained treated mean minus the retained control mean. `att_A6` is the treated mean of RE78 − RE75 minus the A6 weighted comparison mean of the same. `b_<arm>` = `att_<arm>` − `bench`, in each replicate.

| column | point | lo90 | hi90 | lo95 | hi95 | n_failed | boot_sd |
|---|---|---|---|---|---|---|---|
| bench | 1003.61 | 177.698 | 1871.54 | 4.75676 | 2069.87 | 0 | 524.46 |
| att_A2 | -420.914 | -1351.16 | 506.921 | -1531.26 | 702 | 0 | 552.047 |
| b_A2 | -1424.52 | -2192.23 | -636.776 | -2320.27 | -459.151 | 0 | 472.008 |
| att_A6 | 565.647 | -402.826 | 1505.37 | -547.974 | 1698.48 | 0 | 575.901 |
| b_A6 | -437.961 | -1224.89 | 423.627 | -1396.29 | 534.991 | 0 | 494.965 |

## Verdicts (spec §8.2, δ = $3,400)

| arm | failed replicates | verdict |
|---|---|---|
| A2 | 0 | inconsistent, agrees within delta |
| A6 | 0 | agrees within delta |
