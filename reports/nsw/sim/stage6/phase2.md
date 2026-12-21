# Stage 6 phase 2: the pipeline

- **Command:** `uv run python scripts/nsw_sim_pipeline.py phase2 --scenarios a,a_low,e_low --workers 8 --phase1 reports/nsw/sim/stage6/phase1 --out reports/nsw/sim/stage6`
- **Seed:** 20261219 (`SeedSequence(20261219).spawn(reps)`: replication r uses child r)
- **Git SHA:** 5b690cf735444d9dc7c52c5ebb9d79f7b53caab2
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **k_low:** 1.5 (scenario a runs at k = 1)
- **Replications:** 1000 per scenario (children 0 to 999)
- **Bootstrap:** B = 999 per replication-q
- **Phase 1:** `reports/nsw/sim/stage6/phase1`
- **Wall time:** 16309 s
- **Labels:** Units are $1,000s. ESS, retained counts, errors, fail shares and timings are Monte Carlo *estimate*s; tau_R is *simulated truth*; k, the BART settings and the projections are *assumption*s. Every result is *exploratory* (after G5; no outcome is loaded, `ACCESS_LOG.md` gains no line).

## Rows per scenario, q and arm

| scenario | q | arm | rows | failed |
|---|---|---|---|---|
| a | 0.5000 | A2 | 1000 | 0 |
| a | 0.5000 | A6 | 1000 | 0 |
| a_low | 0.2500 | A2 | 1000 | 0 |
| a_low | 0.2500 | A6 | 1000 | 0 |
| a_low | 0.5000 | A2 | 1000 | 0 |
| a_low | 0.5000 | A6 | 1000 | 0 |
| a_low | 0.7500 | A2 | 1000 | 0 |
| a_low | 0.7500 | A6 | 1000 | 0 |
| e_low | 0.5000 | A2 | 1000 | 0 |
| e_low | 0.5000 | A6 | 1000 | 0 |

