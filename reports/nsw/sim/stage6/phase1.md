# Stage 6 phase 1: trimming

- **Command:** `uv run python scripts/nsw_sim_pipeline.py phase1 --scenarios a,a_low,e_low --workers 8 --out reports/nsw/sim/stage6/phase1`
- **Seed:** 20261219 (`SeedSequence(20261219).spawn(reps)`: replication r uses child r)
- **Git SHA:** 855761c5693d5b79bc62a8cc46c417d40f6cc8b3
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **k_low:** 1.5 (scenario a runs at k = 1)
- **Replications:** 1000 per scenario (children 0 to 999)
- **BART:** ndpost=2000, nskip=2000, chains=4
- **Wall time:** 126046 s
- **Labels:** Units are $1,000s. ESS, retained counts, errors, fail shares and timings are Monte Carlo *estimate*s; tau_R is *simulated truth*; k, the BART settings and the projections are *assumption*s. Every result is *exploratory* (after G5; no outcome is loaded, `ACCESS_LOG.md` gains no line).

## Replications per scenario

| scenario | reps | doubled | stability_overlap_failures | median_changed_nsw |
|---|---|---|---|---|
| a | 1000 | 0 | 0 | 0.0000 |
| a_low | 1000 | 85 | 0 | 0.0000 |
| e_low | 1000 | 0 | 0 | 0.0000 |

`doubled`: replications whose two seeds disagreed on more than 5 NSW men at q = 0.5, so ndpost and nskip were doubled once. `stability_overlap_failures`: replications whose stability check found an empty region.
