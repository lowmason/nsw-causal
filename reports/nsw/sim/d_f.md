# Simulation: scenarios d, f; arms A0, A1, A2, A3, A4, A6

- **Command:** `uv run python scripts/nsw_sim.py --scenarios d,f --arms A0,A1,A2,A3,A4,A6 --reps 1000 --seed 20261206 --workers 8 --out reports/nsw/sim/d_f`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** f2fb2654b44f1e03c7d64f31c11e01ab0d342ffe
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **Replications:** 1000 per scenario
- **Scenarios finished:** d, f of d, f
- **Wall time:** 164 s
- **In-loop interval:** normal 95%, estimate -/+ 1.96 se. A0-A4: se = sqrt(s_t^2 / n_t + se_if^2) from `arms.att`, the nuisance models treated as known (plan F4). A5: se is the SD over posterior draws d of the ATT draw sum_i w_di (y_i - mu_d(X_i)) over members, with w_d the Dirichlet(1, ..., 1) weights of `a5_control_mean` (Bayesian bootstrap over members). It includes the posterior uncertainty of the outcome model and the bootstrap spread of the members' outcomes about their model means (outcome noise and effect variation). The members' covariate variation cancels within each draw, as it does in the error against the ATT. A5B (the two-part model) forms its interval the same way, with the two-part model's mu_d(X_i).
- **Labels:** Units are $1,000s (1982 dollars). Truth columns are *simulated truth*: the ATT over each replication's simulated members. Bias, SD, coverage and their MC SEs are Monte Carlo *estimate*s. Scenario forms and coefficients are *assumption*s (DESIGN_MEMO.md, "Simulation scenarios"). The simulation does not trim (plan F5).

## Summary by scenario and arm

| scenario | arm | n_reps | n_failed | bias | mc_se_bias | sd | mean_se | coverage | mc_se_coverage | n_dropped | mean_truth_att |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d | A0 | 1000 | 0 | -9.5995 | 0.0088 | 0.2734 | 0.2797 | 0.0000 | 0.0000 | 0 | 2.0643 |
| d | A1 | 1000 | 0 | 0.1990 | 0.0085 | 0.2689 | 0.3023 | 0.9400 | 0.0075 | 0 | 2.0643 |
| d | A2 | 1000 | 0 | 0.0148 | 0.0109 | 0.3447 | 0.3735 | 0.9730 | 0.0051 | 0 | 2.0643 |
| d | A3 | 1000 | 0 | 0.0603 | 0.0109 | 0.3446 | 0.3786 | 0.9740 | 0.0050 | 0 | 2.0643 |
| d | A4 | 1000 | 0 | 0.0734 | 0.0107 | 0.3399 | 0.3597 | 0.9610 | 0.0061 | 0 | 2.0643 |
| d | A6 | 1000 | 0 | 0.1264 | 0.0106 | 0.3360 | 0.3331 | 0.9380 | 0.0076 | 0 | 2.0643 |
| f | A0 | 1000 | 0 | -11.4121 | 0.0083 | 0.2598 | 0.2659 | 0.0000 | 0.0000 | 0 | 2.0609 |
| f | A1 | 1000 | 0 | -0.1693 | 0.0083 | 0.2637 | 0.2847 | 0.9190 | 0.0086 | 0 | 2.0609 |
| f | A2 | 1000 | 0 | -0.0021 | 0.0105 | 0.3330 | 0.3472 | 0.9600 | 0.0062 | 0 | 2.0609 |
| f | A3 | 1000 | 0 | -0.0002 | 0.0104 | 0.3300 | 0.3472 | 0.9620 | 0.0060 | 0 | 2.0609 |
| f | A4 | 1000 | 0 | -0.0000 | 0.0104 | 0.3306 | 0.3396 | 0.9560 | 0.0065 | 0 | 2.0609 |
| f | A6 | 1000 | 0 | 0.3150 | 0.0104 | 0.3308 | 0.3255 | 0.8300 | 0.0119 | 0 | 2.0609 |

## A3 fallback drops

None: A3 kept every term of phi in every replication.
