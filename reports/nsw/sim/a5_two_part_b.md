# Simulation: scenarios b; arms A5B

- **Command:** `uv run python scripts/nsw_sim.py --scenarios b --arms A5B --reps 200 --seed 20261206 --workers 8 --out reports/nsw/sim/a5_two_part_b`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** 00ad03bec6160fa53cf1afd13b2d0490d3790833
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **A5 sampler:** num_warmup=500, num_samples=500, num_chains=2 (chains run one after another)
- **Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **Replications:** 200 per scenario
- **Scenarios finished:** b of b
- **Wall time:** 3727 s
- **In-loop interval:** normal 95%, estimate -/+ 1.96 se. A0-A4: se = sqrt(s_t^2 / n_t + se_if^2) from `arms.att`, the nuisance models treated as known (plan F4). A5: se is the SD over posterior draws d of the ATT draw sum_i w_di (y_i - mu_d(X_i)) over members, with w_d the Dirichlet(1, ..., 1) weights of `a5_control_mean` (Bayesian bootstrap over members). It includes the posterior uncertainty of the outcome model and the bootstrap spread of the members' outcomes about their model means (outcome noise and effect variation). The members' covariate variation cancels within each draw, as it does in the error against the ATT. A5B (the two-part model) forms its interval the same way, with the two-part model's mu_d(X_i).
- **Labels:** Units are $1,000s (1982 dollars). Truth columns are *simulated truth*: the ATT over each replication's simulated members. Bias, SD, coverage and their MC SEs are Monte Carlo *estimate*s. Scenario forms and coefficients are *assumption*s (DESIGN_MEMO.md, "Simulation scenarios"). The simulation does not trim (plan F5).

## Summary by scenario and arm

| scenario | arm | n_reps | n_failed | bias | mc_se_bias | sd | mean_se | coverage | mc_se_coverage | n_dropped | mean_truth_att |
|---|---|---|---|---|---|---|---|---|---|---|---|
| b | A5B | 200 | 0 | 0.0521 | 0.0214 | 0.3035 | 0.2462 | 0.9700 | 0.0121 | 0 | 2.0616 |

## A3 fallback drops

A3 did not run.

## A5 sampler diagnostics

| scenario | arm | reps | worst_rhat | reps_rhat_over_1.01 | lowest_bulk_ess | divergences |
|---|---|---|---|---|---|---|
| b | A5B | 200 | 1.0347 | 103 | 249.5526 | 0 |
