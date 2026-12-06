# Simulation timing (Step 5a)

- **Command:** `uv run python scripts/nsw_sim.py --timing --seed 20261206 --workers 8 --out reports/nsw/sim/timing`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** c4ba950e0787b768d2a8ff4df33af98de5c29760
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **Covariate rows:** 16437
- **Wall time:** 99 s
- **Labels:** Units are $1,000s (1982 dollars). Truth columns are *simulated truth*: the ATT over each replication's simulated members. Bias, SD, coverage and their MC SEs are Monte Carlo *estimate*s. Scenario forms and coefficients are *assumption*s (DESIGN_MEMO.md, "Simulation scenarios"). The simulation does not trim (plan F5).

## One scenario-(a) replication, one step at a time (seconds)

| step | seconds |
|---|---|
| draw scenario (a) | 0.0207 |
| A0 | 0.0006 |
| A1 | 0.0053 |
| A2 | 0.1249 |
| A3 | 0.0459 |
| A4 | 0.0981 |
| A5: NUTS 500/500/2 chains, then Bayesian bootstrap | 19.1703 |
| one bootstrap replicate refitting A2 and A3 | 0.0714 |

## Pilot batches with worker processes, projected to the planned jobs

| job | pilot_units | pilot_wall_seconds | seconds_per_unit | planned_units | projected_hours | workers | startup_s |
|---|---|---|---|---|---|---|---|
| core: A0-A4, 4 scenarios | 200 | 4.1755 | 0.0209 | 4000 | 0.0266 | 8 | 12.2511 |
| A5: scenarios a and b | 8 | 55.3469 | 6.9184 | 400 | 0.7721 | 8 | 12.2511 |
| interval check: 200 reps x 500 draws, A2 and A3 | 400 | 6.3793 | 0.0159 | 100000 | 0.4464 | 8 | 12.2511 |

## Simulator checks against the memo (covariates only, no outcomes)

| figure | simulator | memo |
|---|---|---|
| alpha of the (a) law | -0.7679 | -0.7680 |
| expected ATT under the (a) law | 2.0614 | 2.0600 |
| mean tau over all rows | 0.9452 | 0.9500 |
| smallest tau | 0.2241 | 0.2200 |
| largest tau | 2.5000 | 2.5000 |
| (b) zero share of Y(0), CPS-1 rows | 0.0952 | 0.0950 |
| (b) zero share of Y(0), real NSW rows | 0.4743 | 0.4700 |
| (b) zero share of Y(0), expected (a) members | 0.4712 | 0.4700 |
| expected (a) members from real NSW rows | 169.5120 | 170.0000 |
| largest (a) membership probability | 0.8072 | 0.8100 |
| Kish ESS of the (a) probabilities | 1303.6039 | 1300.0000 |
