# Simulation: scenarios a, b, c, e; arms A0, A1, A2, A3, A4

- **Command:** `uv run python scripts/nsw_sim.py --scenarios a,b,c,e --arms A0,A1,A2,A3,A4 --reps 1000 --seed 20261206 --workers 8 --out reports/nsw/sim/core --notes reports/nsw/sim/timing.md`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** c4ba950e0787b768d2a8ff4df33af98de5c29760
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **Replications:** 1000 per scenario
- **Scenarios finished:** a, b, c, e of a, b, c, e
- **Wall time:** 208 s
- **In-loop interval:** normal 95%, estimate -/+ 1.96 se. A0-A4: se = sqrt(s_t^2 / n_t + se_if^2) from `arms.att`, the nuisance models treated as known (plan F4). A5: se is the SD over posterior draws d of the ATT draw sum_i w_di (y_i - mu_d(X_i)) over members, with w_d the Dirichlet(1, ..., 1) weights of `a5_control_mean` (Bayesian bootstrap over members). It includes the posterior uncertainty of the outcome model and the bootstrap spread of the members' outcomes about their model means (outcome noise and effect variation). The members' covariate variation cancels within each draw, as it does in the error against the ATT.
- **Labels:** Units are $1,000s (1982 dollars). Truth columns are *simulated truth*: the ATT over each replication's simulated members. Bias, SD, coverage and their MC SEs are Monte Carlo *estimate*s. Scenario forms and coefficients are *assumption*s (DESIGN_MEMO.md, "Simulation scenarios"). The simulation does not trim (plan F5).

## Summary by scenario and arm

| scenario | arm | n_reps | n_failed | bias | mc_se_bias | sd | mean_se | coverage | mc_se_coverage | n_dropped | mean_truth_att |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a | A0 | 1000 | 0 | -12.3040 | 0.0083 | 0.2610 | 0.2684 | 0.0000 | 0.0000 | 0 | 2.0609 |
| a | A1 | 1000 | 0 | -0.0030 | 0.0083 | 0.2649 | 0.2865 | 0.9600 | 0.0062 | 0 | 2.0609 |
| a | A2 | 1000 | 0 | -0.0055 | 0.0105 | 0.3331 | 0.3472 | 0.9590 | 0.0063 | 0 | 2.0609 |
| a | A3 | 1000 | 0 | -0.0036 | 0.0104 | 0.3301 | 0.3473 | 0.9630 | 0.0060 | 0 | 2.0609 |
| a | A4 | 1000 | 0 | -0.0036 | 0.0104 | 0.3306 | 0.3394 | 0.9560 | 0.0065 | 0 | 2.0609 |
| b | A0 | 1000 | 0 | -13.1821 | 0.0093 | 0.2934 | 0.2892 | 0.0000 | 0.0000 | 0 | 2.0609 |
| b | A1 | 1000 | 0 | 1.9248 | 0.0114 | 0.3624 | 0.3504 | 0.0020 | 0.0014 | 0 | 2.0609 |
| b | A2 | 1000 | 0 | 0.0041 | 0.0084 | 0.2667 | 0.2840 | 0.9730 | 0.0051 | 0 | 2.0609 |
| b | A3 | 1000 | 0 | 0.0066 | 0.0084 | 0.2668 | 0.2841 | 0.9720 | 0.0052 | 0 | 2.0609 |
| b | A4 | 1000 | 0 | 0.0063 | 0.0086 | 0.2730 | 0.3141 | 0.9850 | 0.0038 | 0 | 2.0609 |
| c | A0 | 1000 | 0 | -11.9051 | 0.0087 | 0.2700 | 0.2843 | 0.0000 | 0.0000 | 0 | 2.0533 |
| c | A1 | 1000 | 0 | -0.0056 | 0.0082 | 0.2612 | 0.3017 | 0.9730 | 0.0051 | 0 | 2.0533 |
| c | A2 | 1000 | 0 | 0.0386 | 0.0105 | 0.3330 | 0.3749 | 0.9680 | 0.0056 | 0 | 2.0533 |
| c | A3 | 1000 | 0 | -0.0063 | 0.0103 | 0.3256 | 0.3729 | 0.9730 | 0.0051 | 0 | 2.0533 |
| c | A4 | 1000 | 0 | -0.0063 | 0.0103 | 0.3280 | 0.3616 | 0.9650 | 0.0058 | 0 | 2.0533 |
| e | A0 | 1000 | 0 | -10.7821 | 0.0091 | 0.2831 | 0.2918 | 0.0000 | 0.0000 | 0 | 2.0163 |
| e | A1 | 1000 | 0 | 1.5289 | 0.0091 | 0.2892 | 0.3085 | 0.0000 | 0.0000 | 0 | 2.0163 |
| e | A2 | 1000 | 0 | 1.7901 | 0.0105 | 0.3338 | 0.3572 | 0.0010 | 0.0010 | 0 | 2.0163 |
| e | A3 | 1000 | 0 | 1.7595 | 0.0104 | 0.3282 | 0.3555 | 0.0010 | 0.0010 | 0 | 2.0163 |
| e | A4 | 1000 | 0 | 1.7634 | 0.0104 | 0.3295 | 0.3476 | 0.0010 | 0.0010 | 0 | 2.0163 |

## A3 fallback drops

None: A3 kept every term of phi in every replication.

## Notes

### Simulation timing (Step 5a)

- **Command:** `uv run python scripts/nsw_sim.py --timing --seed 20261206 --workers 8 --out reports/nsw/sim/timing`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** c4ba950e0787b768d2a8ff4df33af98de5c29760
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **Covariate rows:** 16437
- **Wall time:** 99 s
- **Labels:** Units are $1,000s (1982 dollars). Truth columns are *simulated truth*: the ATT over each replication's simulated members. Bias, SD, coverage and their MC SEs are Monte Carlo *estimate*s. Scenario forms and coefficients are *assumption*s (DESIGN_MEMO.md, "Simulation scenarios"). The simulation does not trim (plan F5).

#### One scenario-(a) replication, one step at a time (seconds)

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

#### Pilot batches with worker processes, projected to the planned jobs

| job | pilot_units | pilot_wall_seconds | seconds_per_unit | planned_units | projected_hours | workers | startup_s |
|---|---|---|---|---|---|---|---|
| core: A0-A4, 4 scenarios | 200 | 4.1755 | 0.0209 | 4000 | 0.0266 | 8 | 12.2511 |
| A5: scenarios a and b | 8 | 55.3469 | 6.9184 | 400 | 0.7721 | 8 | 12.2511 |
| interval check: 200 reps x 500 draws, A2 and A3 | 400 | 6.3793 | 0.0159 | 100000 | 0.4464 | 8 | 12.2511 |

#### Simulator checks against the memo (covariates only, no outcomes)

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

### Replication counts and run times (Step 5a)

Counts are the plan's targets and none is below the spec §8.1 floors (at least 1,000 for A0 to A4; A5 on scenarios (a) and (b) with 200).

| run | arms | scenarios | replications | wall time |
|---|---|---|---|---|
| core (`core.md`) | A0 to A4 | a, b, c, e | 1,000 each | 221 s |
| A5 (`a5_core.md`) | A5 | a, b | 200 each | 2,228 s |
| interval check (`interval_check.md`) | A2, A3 | a | 200 × 500 bootstrap draws | 1,825 s |

A5 note: in 58 to 59 of 200 replications per scenario the worst split R-hat exceeds 1.01 (worst 1.023). The lowest bulk ESS is 303. There were no divergences.
