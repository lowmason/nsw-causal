# Simulation table (G2)

- **Built by:** `uv run python scripts/nsw_sim_table.py`, from the run files named under "Sources". It runs no simulation and reads no data file.
- **Labels:** Units are $1,000s (1982 dollars). Truth columns are *simulated truth*: the ATT over each replication's simulated members. Bias, SD, coverage and their MC SEs are Monte Carlo *estimate*s. Scenario forms and coefficients are *assumption*s (DESIGN_MEMO.md, "Simulation scenarios"). The simulation does not trim (plan F5). Tallies of the runs (n_reps, n_failed, A3 n_dropped, reps, reps_rhat_over_1.01, divergences, n_pairs, n_below_zero) are exact counts, labeled "count". They have no sampling error, so none of the four project labels fits them. Each column header of the main table carries its label.
- **Seeds:** root seed 20261206 in every run. Runs that share a scenario share its draws, replication by replication: the script checks that their truth_att and n_members agree.

## Sources

### `core` (`core.md`, `core.parquet`)

- **Command:** `uv run python scripts/nsw_sim.py --scenarios a,b,c,e --arms A0,A1,A2,A3,A4 --reps 1000 --seed 20261206 --workers 8 --out reports/nsw/sim/core --notes reports/nsw/sim/timing.md`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** c4ba950e0787b768d2a8ff4df33af98de5c29760
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Replications:** 1000 per scenario
- **Wall time:** 208 s

### `a5_core` (`a5_core.md`, `a5_core.parquet`)

- **Command:** `uv run python scripts/nsw_sim.py --scenarios a,b --arms A5 --reps 200 --seed 20261206 --workers 8 --out reports/nsw/sim/a5_core`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** c4ba950e0787b768d2a8ff4df33af98de5c29760
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **A5 sampler:** num_warmup=500, num_samples=500, num_chains=2 (chains run one after another)
- **Replications:** 200 per scenario
- **Wall time:** 2228 s

### `a5_two_part_b` (`a5_two_part_b.md`, `a5_two_part_b.parquet`)

- **Command:** `uv run python scripts/nsw_sim.py --scenarios b --arms A5B --reps 200 --seed 20261206 --workers 8 --out reports/nsw/sim/a5_two_part_b`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** 00ad03bec6160fa53cf1afd13b2d0490d3790833
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **A5 sampler:** num_warmup=500, num_samples=500, num_chains=2 (chains run one after another)
- **Replications:** 200 per scenario
- **Wall time:** 3727 s

### `a6_g` (`a6_g.md`, `a6_g.parquet`)

- **Command:** `uv run python scripts/nsw_sim.py --scenarios a,b,c,e,g --arms A6 --reps 1000 --seed 20261206 --workers 8 --out reports/nsw/sim/a6_g`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** 0205f45dc647d1fd228a71e43719dba06c87e823
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Replications:** 1000 per scenario
- **Wall time:** 148 s

### `g_levels` (`g_levels.md`, `g_levels.parquet`)

- **Command:** `uv run python scripts/nsw_sim.py --scenarios g --arms A0,A1,A2,A3,A4 --reps 1000 --seed 20261206 --workers 8 --out reports/nsw/sim/g_levels`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** 0205f45dc647d1fd228a71e43719dba06c87e823
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Replications:** 1000 per scenario
- **Wall time:** 55 s

### `d_f` (`d_f.md`, `d_f.parquet`)

- **Command:** `uv run python scripts/nsw_sim.py --scenarios d,f --arms A0,A1,A2,A3,A4,A6 --reps 1000 --seed 20261206 --workers 8 --out reports/nsw/sim/d_f`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** f2fb2654b44f1e03c7d64f31c11e01ab0d342ffe
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Replications:** 1000 per scenario
- **Wall time:** 164 s

### `interval_check` (`interval_check.md`, `interval_check.parquet`)

- **Command:** `uv run python scripts/nsw_sim.py --interval-check --reps 200 --n-boot 500 --seed 20261206 --workers 8 --out reports/nsw/sim/interval_check`
- **Seed:** 20261206 (`SeedSequence(20261206).spawn(reps)`: replication r uses child r)
- **Git SHA:** c4ba950e0787b768d2a8ff4df33af98de5c29760
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Replications:** 200 per scenario
- **Wall time:** 1825 s

## In-loop interval (plan F4)

normal 95%, estimate -/+ 1.96 se. A0-A4: se = sqrt(s_t^2 / n_t + se_if^2) from `arms.att`, the nuisance models treated as known (plan F4). A5: se is the SD over posterior draws d of the ATT draw sum_i w_di (y_i - mu_d(X_i)) over members, with w_d the Dirichlet(1, ..., 1) weights of `a5_control_mean` (Bayesian bootstrap over members). It includes the posterior uncertainty of the outcome model and the bootstrap spread of the members' outcomes about their model means (outcome noise and effect variation). The members' covariate variation cancels within each draw, as it does in the error against the ATT. A5B (the two-part model) forms its interval the same way, with the two-part model's mu_d(X_i).

## Interval check (plan F4)

Scenario (a), A2 and A3, the same replications as the in-loop rows. Bootstrap interval: stratified bootstrap within members and comparison men (`bootstrap.stratified_bootstrap`), the arm refit in each replicate, 95% percentile interval of the ATT draws. Coverages and SDs are *estimate*s.

| scenario | arm | n_reps | n_failed | n_boot | n_boot_failed | coverage_in_loop | mc_se_in_loop | coverage_boot | mc_se_boot | sd | mean_se | mean_boot_sd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | A2 | 200 | 0 | 500 | 0 | 0.9550 | 0.0147 | 0.9350 | 0.0174 | 0.3318 | 0.3484 | 0.3282 |
| a | A3 | 200 | 0 | 500 | 0 | 0.9550 | 0.0147 | 0.9400 | 0.0168 | 0.3265 | 0.3483 | 0.3241 |

The committed interval-check run predates drop logging, so its bootstrap A3 drops are not recorded. The core run (a) had 0 A3 drops in 1,000 replications (`A3 n_dropped` in the summary below).

## A5 sampler and diagnostics

Sampler: num_warmup=500, num_samples=500, num_chains=2 (chains run one after another), the same for A5 and A5B. The table counts the replications whose worst split R-hat exceeds 1.01. Diagnostics are *estimate*s.

| scenario | arm | reps | reps_rhat_over_1.01 | share_rhat_over_1.01 | worst_rhat | lowest_bulk_ess | divergences |
|---|---|---|---|---|---|---|---|
| a | A5 | 200 | 59 | 0.2950 | 1.0233 | 303.2864 | 0 |
| b | A5 | 200 | 58 | 0.2900 | 1.0196 | 328.3427 | 0 |
| b | A5B | 200 | 103 | 0.5150 | 1.0347 | 249.5526 | 0 |

## Cut scenarios and arms

Cut (spec §4 order): none. Every cell in the scope of spec §8.1 and plan Task 18 has rows in the run files.

## Summary by scenario and arm

| scenario | arm | n_reps (count) | n_failed (count) | bias (*estimate*) | mc_se_bias (*estimate*) | sd (*estimate*) | mean_se (*estimate*) | coverage (*estimate*) | mc_se_coverage (*estimate*) | mean_truth_att (*simulated truth*) | A3 n_dropped (count) | source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | A0 | 1000 | 0 | -12.3040 | 0.0083 | 0.2610 | 0.2684 | 0.0000 | 0.0000 | 2.0609 | n/a | `core` |
| a | A1 | 1000 | 0 | -0.0030 | 0.0083 | 0.2649 | 0.2865 | 0.9600 | 0.0062 | 2.0609 | n/a | `core` |
| a | A2 | 1000 | 0 | -0.0055 | 0.0105 | 0.3331 | 0.3472 | 0.9590 | 0.0063 | 2.0609 | n/a | `core` |
| a | A3 | 1000 | 0 | -0.0036 | 0.0104 | 0.3301 | 0.3473 | 0.9630 | 0.0060 | 2.0609 | 0 | `core` |
| a | A4 | 1000 | 0 | -0.0036 | 0.0104 | 0.3306 | 0.3394 | 0.9560 | 0.0065 | 2.0609 | n/a | `core` |
| a | A5 | 200 | 0 | -0.0065 | 0.0177 | 0.2528 | 0.2683 | 0.9500 | 0.0154 | 2.0616 | n/a | `a5_core` |
| a | A5B | not run (spec §8.1: A5 on (a) and (b) only; plan Task 18 Step 5: A5B on (b) only) |  |  |  |  |  |  |  |  |  |  |
| a | A6 | 1000 | 0 | 0.3088 | 0.0104 | 0.3309 | 0.3255 | 0.8340 | 0.0118 | 2.0609 | n/a | `a6_g` |
| b | A0 | 1000 | 0 | -13.1821 | 0.0093 | 0.2934 | 0.2892 | 0.0000 | 0.0000 | 2.0609 | n/a | `core` |
| b | A1 | 1000 | 0 | 1.9248 | 0.0114 | 0.3624 | 0.3504 | 0.0020 | 0.0014 | 2.0609 | n/a | `core` |
| b | A2 | 1000 | 0 | 0.0041 | 0.0084 | 0.2667 | 0.2840 | 0.9730 | 0.0051 | 2.0609 | n/a | `core` |
| b | A3 | 1000 | 0 | 0.0066 | 0.0084 | 0.2668 | 0.2841 | 0.9720 | 0.0052 | 2.0609 | 0 | `core` |
| b | A4 | 1000 | 0 | 0.0063 | 0.0086 | 0.2730 | 0.3141 | 0.9850 | 0.0038 | 2.0609 | n/a | `core` |
| b | A5 | 200 | 0 | 2.0092 | 0.0283 | 0.4042 | 0.5127 | 0.0100 | 0.0070 | 2.0616 | n/a | `a5_core` |
| b | A5B | 200 | 0 | 0.0521 | 0.0214 | 0.3035 | 0.2462 | 0.9700 | 0.0121 | 2.0616 | n/a | `a5_two_part_b` |
| b | A6 | 1000 | 0 | 0.2641 | 0.0088 | 0.2785 | 0.2707 | 0.8570 | 0.0111 | 2.0609 | n/a | `a6_g` |
| c | A0 | 1000 | 0 | -11.9051 | 0.0087 | 0.2700 | 0.2843 | 0.0000 | 0.0000 | 2.0533 | n/a | `core` |
| c | A1 | 1000 | 0 | -0.0056 | 0.0082 | 0.2612 | 0.3017 | 0.9730 | 0.0051 | 2.0533 | n/a | `core` |
| c | A2 | 1000 | 0 | 0.0386 | 0.0105 | 0.3330 | 0.3749 | 0.9680 | 0.0056 | 2.0533 | n/a | `core` |
| c | A3 | 1000 | 0 | -0.0063 | 0.0103 | 0.3256 | 0.3729 | 0.9730 | 0.0051 | 2.0533 | 0 | `core` |
| c | A4 | 1000 | 0 | -0.0063 | 0.0103 | 0.3280 | 0.3616 | 0.9650 | 0.0058 | 2.0533 | n/a | `core` |
| c | A5 | not run (spec §8.1: A5 on (a) and (b) only) |  |  |  |  |  |  |  |  |  |  |
| c | A5B | not run (spec §8.1: A5 on (a) and (b) only; plan Task 18 Step 5: A5B on (b) only) |  |  |  |  |  |  |  |  |  |  |
| c | A6 | 1000 | 0 | 0.3963 | 0.0105 | 0.3318 | 0.3356 | 0.7910 | 0.0129 | 2.0533 | n/a | `a6_g` |
| d | A0 | 1000 | 0 | -9.5995 | 0.0088 | 0.2734 | 0.2797 | 0.0000 | 0.0000 | 2.0643 | n/a | `d_f` |
| d | A1 | 1000 | 0 | 0.1990 | 0.0085 | 0.2689 | 0.3023 | 0.9400 | 0.0075 | 2.0643 | n/a | `d_f` |
| d | A2 | 1000 | 0 | 0.0148 | 0.0109 | 0.3447 | 0.3735 | 0.9730 | 0.0051 | 2.0643 | n/a | `d_f` |
| d | A3 | 1000 | 0 | 0.0603 | 0.0109 | 0.3446 | 0.3786 | 0.9740 | 0.0050 | 2.0643 | 0 | `d_f` |
| d | A4 | 1000 | 0 | 0.0734 | 0.0107 | 0.3399 | 0.3597 | 0.9610 | 0.0061 | 2.0643 | n/a | `d_f` |
| d | A5 | not run (spec §8.1: A5 on (a) and (b) only) |  |  |  |  |  |  |  |  |  |  |
| d | A5B | not run (spec §8.1: A5 on (a) and (b) only; plan Task 18 Step 5: A5B on (b) only) |  |  |  |  |  |  |  |  |  |  |
| d | A6 | 1000 | 0 | 0.1264 | 0.0106 | 0.3360 | 0.3331 | 0.9380 | 0.0076 | 2.0643 | n/a | `d_f` |
| e | A0 | 1000 | 0 | -10.7821 | 0.0091 | 0.2831 | 0.2918 | 0.0000 | 0.0000 | 2.0163 | n/a | `core` |
| e | A1 | 1000 | 0 | 1.5289 | 0.0091 | 0.2892 | 0.3085 | 0.0000 | 0.0000 | 2.0163 | n/a | `core` |
| e | A2 | 1000 | 0 | 1.7901 | 0.0105 | 0.3338 | 0.3572 | 0.0010 | 0.0010 | 2.0163 | n/a | `core` |
| e | A3 | 1000 | 0 | 1.7595 | 0.0104 | 0.3282 | 0.3555 | 0.0010 | 0.0010 | 2.0163 | 0 | `core` |
| e | A4 | 1000 | 0 | 1.7634 | 0.0104 | 0.3295 | 0.3476 | 0.0010 | 0.0010 | 2.0163 | n/a | `core` |
| e | A5 | not run (spec §8.1: A5 on (a) and (b) only) |  |  |  |  |  |  |  |  |  |  |
| e | A5B | not run (spec §8.1: A5 on (a) and (b) only; plan Task 18 Step 5: A5B on (b) only) |  |  |  |  |  |  |  |  |  |  |
| e | A6 | 1000 | 0 | 2.0734 | 0.0105 | 0.3307 | 0.3293 | 0.0000 | 0.0000 | 2.0163 | n/a | `a6_g` |
| f | A0 | 1000 | 0 | -11.4121 | 0.0083 | 0.2598 | 0.2659 | 0.0000 | 0.0000 | 2.0609 | n/a | `d_f` |
| f | A1 | 1000 | 0 | -0.1693 | 0.0083 | 0.2637 | 0.2847 | 0.9190 | 0.0086 | 2.0609 | n/a | `d_f` |
| f | A2 | 1000 | 0 | -0.0021 | 0.0105 | 0.3330 | 0.3472 | 0.9600 | 0.0062 | 2.0609 | n/a | `d_f` |
| f | A3 | 1000 | 0 | -0.0002 | 0.0104 | 0.3300 | 0.3472 | 0.9620 | 0.0060 | 2.0609 | 0 | `d_f` |
| f | A4 | 1000 | 0 | -0.0000 | 0.0104 | 0.3306 | 0.3396 | 0.9560 | 0.0065 | 2.0609 | n/a | `d_f` |
| f | A5 | not run (spec §8.1: A5 on (a) and (b) only) |  |  |  |  |  |  |  |  |  |  |
| f | A5B | not run (spec §8.1: A5 on (a) and (b) only; plan Task 18 Step 5: A5B on (b) only) |  |  |  |  |  |  |  |  |  |  |
| f | A6 | 1000 | 0 | 0.3150 | 0.0104 | 0.3308 | 0.3255 | 0.8300 | 0.0119 | 2.0609 | n/a | `d_f` |
| g | A0 | 1000 | 0 | -11.1757 | 0.0092 | 0.2827 | 0.2961 | 0.0000 | 0.0000 | 1.9881 | n/a | `g_levels` |
| g | A1 | 1000 | 0 | 0.3534 | 0.0082 | 0.2587 | 0.3077 | 0.8160 | 0.0123 | 1.9881 | n/a | `g_levels` |
| g | A2 | 1000 | 0 | 0.2907 | 0.0093 | 0.2930 | 0.3423 | 0.8930 | 0.0098 | 1.9881 | n/a | `g_levels` |
| g | A3 | 1000 | 0 | 0.3274 | 0.0093 | 0.2945 | 0.3432 | 0.8750 | 0.0105 | 1.9881 | 0 | `g_levels` |
| g | A4 | 1000 | 0 | 0.3280 | 0.0093 | 0.2936 | 0.3330 | 0.8580 | 0.0110 | 1.9881 | n/a | `g_levels` |
| g | A5 | not run (spec §8.1: A5 on (a) and (b) only) |  |  |  |  |  |  |  |  |  |  |
| g | A5B | not run (spec §8.1: A5 on (a) and (b) only; plan Task 18 Step 5: A5B on (b) only) |  |  |  |  |  |  |  |  |  |  |
| g | A6 | 1000 | 0 | 0.7199 | 0.0097 | 0.3039 | 0.3092 | 0.3670 | 0.0152 | 1.9881 | n/a | `a6_g` |

A5B is A5's two-part model (plan Task 18). Plan Task 18 Step 5 runs it on scenario (b) only.

## Paired shift from scenario (a) to scenario (f)

Scenario (f) draws exactly as (a), with the same seed, then caps the comparison men's recorded outcome at 26.2 (`simulate._draw_f`). Each (f) replication therefore has the members, potential outcomes and truth of (a)'s replication with the same index. The script checks that truth_att, truth_control_mean and n_members agree in every pair. The shift is the (f) estimate minus the (a) estimate: the cap's effect on each arm, replication by replication. Shifts are *estimate*s in $1,000s. A5 did not run on (f).

| arm | n_pairs | mean_shift | mc_se_shift | min_shift | max_shift | n_below_zero |
|---|---|---|---|---|---|---|
| A0 | 1000 | 0.8919 | 0.0005 | 0.8462 | 0.9450 | 0 |
| A1 | 1000 | -0.1663 | 0.0008 | -0.2406 | -0.0948 | 1000 |
| A2 | 1000 | 0.0034 | 0.0001 | 0.0001 | 0.0136 | 0 |
| A3 | 1000 | 0.0034 | 0.0001 | 0.0002 | 0.0141 | 0 |
| A4 | 1000 | 0.0036 | 0.0001 | -0.0154 | 0.0204 | 213 |
| A6 | 1000 | 0.0062 | 0.0001 | 0.0008 | 0.0193 | 0 |

## Observations that need Lowell

Facts only. Each figure is a Monte Carlo *estimate* in $1,000s from the tables above, except the mean truth ATT (*simulated truth*).

1. **Scenario (c), A2.** Bias 0.0386 (MC SE 0.0105): 3.7 MC SE from zero and 1.9% of the mean truth ATT 2.0533. Coverage 0.9680. A3 and A4 in (c): bias -0.0063 (MC SE 0.0103) and -0.0063 (MC SE 0.0103).
2. **A5 R-hat.** Replications whose worst split R-hat exceeds 1.01:
   - (a) A5: 59 of 200 replications (share 0.295), worst R-hat 1.0233, lowest bulk ESS 303.3, 0 divergences.
   - (b) A5: 58 of 200 replications (share 0.290), worst R-hat 1.0196, lowest bulk ESS 328.3, 0 divergences.
   - (b) A5B: 103 of 200 replications (share 0.515), worst R-hat 1.0347, lowest bulk ESS 249.6, 0 divergences.
   The sampler settings are fixed (plan Task 16, Step 5).
3. **A6 bias in (a) and (g).** (a): 0.3088 (MC SE 0.0104), coverage 0.8340. (g): 0.7199 (MC SE 0.0097), coverage 0.3670. A6 in every scenario: (a) 0.3088 (MC SE 0.0104), (b) 0.2641 (MC SE 0.0088), (c) 0.3963 (MC SE 0.0105), (d) 0.1264 (MC SE 0.0106), (e) 2.0734 (MC SE 0.0105), (f) 0.3150 (MC SE 0.0104), (g) 0.7199 (MC SE 0.0097). Spec §8.1 says "An arm that fails scenario (a) is fixed before G3." A6 in (a) has bias 0.3088 (MC SE 0.0104) and coverage 0.8340. Scenario (a) violates A6's own assumption by construction (memo section 5, the (a) paragraph on A6). Lowell rules at L4 on one of two options: A6's (a) bias is a property of the scenario and not an arm failure under §8.1, or A6 must be changed before G3.
4. **A5B against A5 in (b).** A5 (linear): 2.0092 (MC SE 0.0283), coverage 0.0100. A5B (two-part): 0.0521 (MC SE 0.0214), 2.4 MC SE from zero, coverage 0.9700. A5B's mean_se 0.2462 is below its SD 0.3035, and one replication drives the gap: replication 132 has estimate 4.812, truth 2.052, error 2.760 and se 2.746. Without it (199 of 200 replications) the bias is 0.0385 (MC SE 0.0165), and the error SD 0.23 and mean_se 0.23 agree. The A5B errors have a heavy right tail: that is the fact Lowell needs to sign off the two-part priors. The two runs share the scenario (b) draws, replication by replication. The two-part priors are the implementer's choice and wait for Lowell's sign-off (`a5_core.md`).
5. **Plan Task 19's Kang-Schafer clause, scenario (d).** The plan's test text forecasts that "A4's bias is not smaller than either alone". In (d): A1 0.1990 (MC SE 0.0085). A2 0.0148 (MC SE 0.0109), 1.4 MC SE from zero. A4 0.0734 (MC SE 0.0107). The clause does not hold as literally worded: A4's absolute bias is below A1's. The ledger moved this clause out of the unit tests, so it is a forecast scored here.
6. **Scenario (d), AE coefficient wording (DESIGN_MEMO.md, line 790).** The L2 record says that (d) keeps its AE coefficient of 0.01. In the (d) form, 0.01 is the AE coefficient of Y(0) and 0.02 that of the membership log-odds. The form's check (line 658) invited Lowell to scale the coefficient of the product that carries the membership misfit. The runs use 0.01 and 0.02, as drafted (`simulate.AE_Y`, `simulate.AE_S`).
7. **A5B switch rule.** `a5.switch_to_two_part` counts the near-treated comparison men's outcomes at or below zero. On earnings, which are never negative, that is the share of exact zeros. This counting choice is the implementer's and waits for Lowell's sign-off with the two-part priors. The simulation runs A5B directly on (b). It does not apply the switch rule.
8. **A1 weight diagnostics.** A1's implied weights can be negative. As implemented, `arms.kish_ess` is the unadjusted (sum w)^2 / sum w^2 and `arms.max_weight_share` is max |w| / sum w. The run files hold no weight-diagnostic column, so no A1 values are reported here.
