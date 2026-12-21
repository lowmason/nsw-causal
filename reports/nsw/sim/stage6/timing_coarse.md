# Stage 6 timing pilot

- **Command:** `uv run python scripts/nsw_sim_pipeline.py timing --k 1.0 --candidates 250/250/2,500/500/2,1000/1000/2 --n-boot 999 --workers 8 --out reports/nsw/sim/stage6/timing_coarse`
- **Seed:** 20261219: pilot replication i uses child 1000 + i (children 1000 and up, apart from the main run's 0 to 999)
- **Git SHA:** c68d6287a91eaf6687727e07e81c28a0214f9d95
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **Scenario timed:** a_low at k = 1.0; phase 2 at q = 0.5, B = 999
- **Wall time:** 1114 s
- **Labels:** Units are $1,000s. ESS, retained counts, errors, fail shares and timings are Monte Carlo *estimate*s; tau_R is *simulated truth*; k, the BART settings and the projections are *assumption*s. Every result is *exploratory* (after G5; no outcome is loaded, `ACCESS_LOG.md` gains no line).

## Seconds per replication and projected hours per scenario

| ndpost | nskip | chains | n_boot | workers | timed_reps | doubled | sec_phase1 | sec_phase2 | hours_a | hours_a_low | hours_e_low | fits_budget |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 250 | 250 | 2 | 999 | 8 | 8 | 0 | 3.5330 | 14.1369 | 4.9083 | 12.7621 | 4.9083 | True |
| 500 | 500 | 2 | 999 | 8 | 8 | 0 | 7.3952 | 13.6128 | 5.8356 | 13.3982 | 5.8356 | True |
| 1000 | 1000 | 2 | 999 | 8 | 8 | 0 | 14.0994 | 13.7689 | 7.7412 | 15.3906 | 7.7412 | True |

Projected hours = 1000 x (sec_phase1 + n_q x sec_phase2) / 3600, with n_q 1 for a and e_low and 3 for a_low; budget 24 hours per scenario. Seconds are wall time per replication (phase 2: per replication-q) with the workers running together, after one untimed warm-up batch per candidate (*assumption*: a_low stands for every scenario).
