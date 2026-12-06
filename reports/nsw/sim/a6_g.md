# Simulation: scenarios a, b, c, e, g; arms A6

- **Command:** `uv run python scripts/nsw_sim.py --scenarios a,b,c,e,g --arms A6 --reps 1000 --seed 20261206 --workers 8 --out reports/nsw/sim/a6_g`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** 0205f45dc647d1fd228a71e43719dba06c87e823
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **Replications:** 1000 per scenario
- **Scenarios finished:** a, b, c, e, g of a, b, c, e, g
- **Wall time:** 148 s
- **In-loop interval:** normal 95%, estimate -/+ 1.96 se. A0-A4: se = sqrt(s_t^2 / n_t + se_if^2) from `arms.att`, the nuisance models treated as known (plan F4). A5: se is the SD over posterior draws d of the ATT draw sum_i w_di (y_i - mu_d(X_i)) over members, with w_d the Dirichlet(1, ..., 1) weights of `a5_control_mean` (Bayesian bootstrap over members). It includes the posterior uncertainty of the outcome model and the bootstrap spread of the members' outcomes about their model means (outcome noise and effect variation). The members' covariate variation cancels within each draw, as it does in the error against the ATT.
- **Labels:** Units are $1,000s (1982 dollars). Truth columns are *simulated truth*: the ATT over each replication's simulated members. Bias, SD, coverage and their MC SEs are Monte Carlo *estimate*s. Scenario forms and coefficients are *assumption*s (DESIGN_MEMO.md, "Simulation scenarios"). The simulation does not trim (plan F5).

## Summary by scenario and arm

| scenario | arm | n_reps | n_failed | bias | mc_se_bias | sd | mean_se | coverage | mc_se_coverage | n_dropped | mean_truth_att |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a | A6 | 1000 | 0 | 0.3088 | 0.0104 | 0.3309 | 0.3255 | 0.8340 | 0.0118 | 0 | 2.0609 |
| b | A6 | 1000 | 0 | 0.2641 | 0.0088 | 0.2785 | 0.2707 | 0.8570 | 0.0111 | 0 | 2.0609 |
| c | A6 | 1000 | 0 | 0.3963 | 0.0105 | 0.3318 | 0.3356 | 0.7910 | 0.0129 | 0 | 2.0533 |
| e | A6 | 1000 | 0 | 2.0734 | 0.0105 | 0.3307 | 0.3293 | 0.0000 | 0.0000 | 0 | 2.0163 |
| g | A6 | 1000 | 0 | 0.7199 | 0.0097 | 0.3039 | 0.3092 | 0.3670 | 0.0152 | 0 | 1.9881 |

## A3 fallback drops

A3 did not run.
