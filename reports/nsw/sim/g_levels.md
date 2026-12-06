# Simulation: scenarios g; arms A0, A1, A2, A3, A4

- **Command:** `uv run python scripts/nsw_sim.py --scenarios g --arms A0,A1,A2,A3,A4 --reps 1000 --seed 20261206 --workers 8 --out reports/nsw/sim/g_levels`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** 0205f45dc647d1fd228a71e43719dba06c87e823
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **Replications:** 1000 per scenario
- **Scenarios finished:** g of g
- **Wall time:** 55 s
- **In-loop interval:** normal 95%, estimate -/+ 1.96 se. A0-A4: se = sqrt(s_t^2 / n_t + se_if^2) from `arms.att`, the nuisance models treated as known (plan F4). A5: se is the SD over posterior draws d of the ATT draw sum_i w_di (y_i - mu_d(X_i)) over members, with w_d the Dirichlet(1, ..., 1) weights of `a5_control_mean` (Bayesian bootstrap over members). It includes the posterior uncertainty of the outcome model and the bootstrap spread of the members' outcomes about their model means (outcome noise and effect variation). The members' covariate variation cancels within each draw, as it does in the error against the ATT.
- **Labels:** Units are $1,000s (1982 dollars). Truth columns are *simulated truth*: the ATT over each replication's simulated members. Bias, SD, coverage and their MC SEs are Monte Carlo *estimate*s. Scenario forms and coefficients are *assumption*s (DESIGN_MEMO.md, "Simulation scenarios"). The simulation does not trim (plan F5).

## Summary by scenario and arm

| scenario | arm | n_reps | n_failed | bias | mc_se_bias | sd | mean_se | coverage | mc_se_coverage | n_dropped | mean_truth_att |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g | A0 | 1000 | 0 | -11.1757 | 0.0092 | 0.2827 | 0.2961 | 0.0000 | 0.0000 | 0 | 1.9881 |
| g | A1 | 1000 | 0 | 0.3534 | 0.0082 | 0.2587 | 0.3077 | 0.8160 | 0.0123 | 0 | 1.9881 |
| g | A2 | 1000 | 0 | 0.2907 | 0.0093 | 0.2930 | 0.3423 | 0.8930 | 0.0098 | 0 | 1.9881 |
| g | A3 | 1000 | 0 | 0.3274 | 0.0093 | 0.2945 | 0.3432 | 0.8750 | 0.0105 | 0 | 1.9881 |
| g | A4 | 1000 | 0 | 0.3280 | 0.0093 | 0.2936 | 0.3330 | 0.8580 | 0.0110 | 0 | 1.9881 |

## A3 fallback drops

None: A3 kept every term of phi in every replication.
