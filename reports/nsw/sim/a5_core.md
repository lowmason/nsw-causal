# Simulation: scenarios a, b; arms A5

- **Command:** `uv run python scripts/nsw_sim.py --scenarios a,b --arms A5 --reps 200 --seed 20261206 --workers 8 --out reports/nsw/sim/a5_core`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** c4ba950e0787b768d2a8ff4df33af98de5c29760
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **A5 sampler:** num_warmup=500, num_samples=500, num_chains=2 (chains run one after another)
- **Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **Replications:** 200 per scenario
- **Scenarios finished:** a, b of a, b
- **Wall time:** 2228 s
- **In-loop interval:** normal 95%, estimate -/+ 1.96 se. A0-A4: se = sqrt(s_t^2 / n_t + se_if^2) from `arms.att`, the nuisance models treated as known (plan F4). A5: se is the SD over posterior draws d of the ATT draw sum_i w_di (y_i - mu_d(X_i)) over members, with w_d the Dirichlet(1, ..., 1) weights of `a5_control_mean` (Bayesian bootstrap over members). It includes the posterior uncertainty of the outcome model and the bootstrap spread of the members' outcomes about their model means (outcome noise and effect variation). The members' covariate variation cancels within each draw, as it does in the error against the ATT.
- **Labels:** Units are $1,000s (1982 dollars). Truth columns are *simulated truth*: the ATT over each replication's simulated members. Bias, SD, coverage and their MC SEs are Monte Carlo *estimate*s. Scenario forms and coefficients are *assumption*s (DESIGN_MEMO.md, "Simulation scenarios"). The simulation does not trim (plan F5).

## Summary by scenario and arm

| scenario | arm | n_reps | n_failed | bias | mc_se_bias | sd | mean_se | coverage | mc_se_coverage | n_dropped | mean_truth_att |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a | A5 | 200 | 0 | -0.0065 | 0.0177 | 0.2528 | 0.2683 | 0.9500 | 0.0154 | 0 | 2.0616 |
| b | A5 | 200 | 0 | 2.0092 | 0.0283 | 0.4042 | 0.5127 | 0.0100 | 0.0070 | 0 | 2.0616 |

## A3 fallback drops

A3 did not run.

## A5 sampler diagnostics

| scenario | reps | worst_rhat | reps_rhat_over_1.01 | lowest_bulk_ess | divergences |
|---|---|---|---|---|---|
| a | 200 | 1.0233 | 59 | 303.2864 | 0 |
| b | 200 | 1.0196 | 58 | 328.3427 | 0 |

## A5 two-part model on scenario (b) (plan Task 18, Step 5)

The full table, header and diagnostics are in `a5_two_part_b.md` (arm `A5B`, 200 replications, the same seed, so A5B replication r pairs with A5's replication r above). Both models use sampler settings 500 warmup, 500 samples, 2 chains. The two-part priors are the implementer's choice and wait for Lowell's sign-off (Checkpoint L4).

| scenario | arm | n_reps | bias | mc_se_bias | sd | mean_se | coverage | mc_se_coverage | worst_rhat | reps_rhat_over_1.01 | lowest_bulk_ess | divergences |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b | A5 (linear) | 200 | 2.0092 | 0.0283 | 0.4042 | 0.5127 | 0.0100 | 0.0070 | 1.0196 | 58 | 328.3 | 0 |
| b | A5B (two-part) | 200 | 0.0521 | 0.0214 | 0.3035 | 0.2462 | 0.9700 | 0.0121 | 1.0347 | 103 | 249.6 | 0 |

*Estimate*s in $1,000s. A5B's bias is within 2.5 MC SE of zero. Its mean SE (0.246) is below its SD (0.304), so its intervals are narrow on average, while the coverage (0.970) is above nominal. A5B's R-hat exceeds 1.01 in 103 of 200 replications (worst 1.035), more than A5's 58.
