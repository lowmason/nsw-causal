# Interval check (plan F4): scenario (a), bootstrap beside the in-loop interval

- **Command:** `uv run python scripts/nsw_sim.py --interval-check --reps 200 --n-boot 500 --seed 20261206 --workers 8 --out reports/nsw/sim/interval_check`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** c4ba950e0787b768d2a8ff4df33af98de5c29760
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **Replications:** 200 per scenario
- **Bootstrap draws:** 500 per replication
- **Wall time:** 1825 s
- **In-loop interval:** normal 95%, estimate -/+ 1.96 se. A0-A4: se = sqrt(s_t^2 / n_t + se_if^2) from `arms.att`, the nuisance models treated as known (plan F4). A5: se is the SD over posterior draws d of the ATT draw sum_i w_di (y_i - mu_d(X_i)) over members, with w_d the Dirichlet(1, ..., 1) weights of `a5_control_mean` (Bayesian bootstrap over members). It includes the posterior uncertainty of the outcome model and the bootstrap spread of the members' outcomes about their model means (outcome noise and effect variation). The members' covariate variation cancels within each draw, as it does in the error against the ATT.
- **Bootstrap interval:** stratified bootstrap within members and comparison men (`bootstrap.stratified_bootstrap`), the arm refit in each replicate, 95% percentile interval of the ATT draws
- **Labels:** Units are $1,000s (1982 dollars). Truth columns are *simulated truth*: the ATT over each replication's simulated members. Bias, SD, coverage and their MC SEs are Monte Carlo *estimate*s. Scenario forms and coefficients are *assumption*s (DESIGN_MEMO.md, "Simulation scenarios"). The simulation does not trim (plan F5).

## Coverage

| scenario | arm | n_reps | n_failed | n_boot | n_boot_failed | coverage_in_loop | mc_se_in_loop | coverage_boot | mc_se_boot | sd | mean_se | mean_boot_sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | A2 | 200 | 0 | 500 | 0 | 0.9550 | 0.0147 | 0.9350 | 0.0174 | 0.3318 | 0.3484 | 0.3282 |
| a | A3 | 200 | 0 | 500 | 0 | 0.9550 | 0.0147 | 0.9400 | 0.0168 | 0.3265 | 0.3483 | 0.3241 |
