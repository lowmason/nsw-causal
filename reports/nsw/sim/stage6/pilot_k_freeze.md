# Stage 6 k pilot

- **Command:** `uv run python scripts/nsw_sim_pipeline.py pilot-k --settings 2000/2000/4 --workers 8 --out reports/nsw/sim/stage6/pilot_k_freeze`
- **Seed:** 20261219: pilot replication i uses child 1000 + i (children 1000 and up, apart from the main run's 0 to 999)
- **Git SHA:** f2990ce49ea0a55e637d00d52e47e3f71c398e44
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **BART:** ndpost=2000, nskip=2000, chains=4; one fit per replication (first BART slot), region at c = 0.9, q = 0.5
- **Replications:** 50 per k and scenario (a_low, e_low, the same children)
- **Target:** a_low's median Kish ESS of A2's odds weights 156.2 (band 140 to 175); a k is rejected when its share of replications that fail to trim (empty region or empty group) is above 0.05, in either scenario. Arm fit failures (`fail_A2_share`, `fail_A6_share`) are reported, not used to reject
- **Real R counts:** treated 154, control 204, comparison 3979
- **Wall time:** 14050 s
- **Labels:** Units are $1,000s. ESS, retained counts, errors, fail shares and timings are Monte Carlo *estimate*s; tau_R is *simulated truth*; k, the BART settings and the projections are *assumption*s. Every result is *exploratory* (after G5; no outcome is loaded, `ACCESS_LOG.md` gains no line).

**Chosen k = 1.5 (in band, nearest the target).**

## Search (every evaluation, sorted by k; `eval` is the evaluation order)

| k | eval | stage | median_ess | fail_share |
|---|---|---|---|---|
| 0.5000 | 1 | grid | 2938.2186 | 0.0000 |
| 0.7500 | 2 | grid | 1116.9743 | 0.0000 |
| 1.0000 | 3 | grid | 512.5167 | 0.0000 |
| 1.5000 | 4 | grid | 165.7626 | 0.0000 |
| 2.0000 | 5 | grid | 96.1402 | 0.0000 |
| 3.0000 | 6 | grid | 35.1656 | 0.0000 |
| 4.0000 | 7 | grid | 21.8557 | 0.0000 |

## a_low: ESS distribution, median counts (real R: 154, 204, 3979), errors

| k | a_low_median_ess | a_low_ess_p10 | a_low_ess_p90 | a_low_n_treated | a_low_n_control | a_low_n_comparison | a_low_fail_share | a_low_fail_A2_share | a_low_err_A2 | a_low_se_err_A2 | a_low_fail_A6_share | a_low_err_A6 | a_low_se_err_A6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5000 | 2938.2186 | 2438.8689 | 3538.3871 | 181.5000 | 263.0000 | 14632.0000 | 0.0000 | 0.0000 | -0.0330 | 0.0511 | 0.0000 | 0.2644 | 0.0534 |
| 0.7500 | 1116.9743 | 921.5032 | 1355.9824 | 184.0000 | 264.5000 | 10229.0000 | 0.0000 | 0.0000 | -0.0356 | 0.0542 | 0.0000 | 0.2577 | 0.0549 |
| 1.0000 | 512.5167 | 430.0603 | 640.9132 | 182.5000 | 261.5000 | 7268.5000 | 0.0000 | 0.0000 | -0.0962 | 0.0548 | 0.0000 | 0.2030 | 0.0543 |
| 1.5000 | 165.7626 | 136.2519 | 198.7351 | 171.5000 | 251.0000 | 3718.0000 | 0.0000 | 0.0000 | -0.0330 | 0.0717 | 0.0000 | 0.2523 | 0.0675 |
| 2.0000 | 96.1402 | 59.1641 | 133.8972 | 131.5000 | 189.5000 | 2371.5000 | 0.0000 | 0.0000 | 0.1475 | 0.0972 | 0.0000 | 0.4175 | 0.0872 |
| 3.0000 | 35.1656 | 10.2397 | 65.8235 | 96.0000 | 140.0000 | 950.0000 | 0.0000 | 0.0000 | 0.3785 | 0.1712 | 0.0000 | 0.7430 | 0.1219 |
| 4.0000 | 21.8557 | 4.9803 | 42.9428 | 82.0000 | 124.0000 | 756.5000 | 0.0000 | 0.0000 | 0.4806 | 0.2740 | 0.0000 | 1.0249 | 0.1513 |

## e_low: ESS distribution, median counts, Monte Carlo bias of A2 and A6

| k | e_low_median_ess | e_low_ess_p10 | e_low_ess_p90 | e_low_n_treated | e_low_n_control | e_low_n_comparison | e_low_fail_share | e_low_fail_A2_share | e_low_err_A2 | e_low_se_err_A2 | e_low_fail_A6_share | e_low_err_A6 | e_low_se_err_A6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5000 | 3043.0038 | 2506.5912 | 3616.4499 | 183.0000 | 262.0000 | 14854.0000 | 0.0000 | 0.0000 | 1.0206 | 0.0503 | 0.0000 | 1.3560 | 0.0510 |
| 0.7500 | 1274.8260 | 1031.3823 | 1589.1284 | 182.5000 | 258.5000 | 11330.5000 | 0.0000 | 0.0000 | 1.3866 | 0.0498 | 0.0000 | 1.7110 | 0.0521 |
| 1.0000 | 703.9831 | 585.8707 | 823.9873 | 186.0000 | 260.5000 | 7967.0000 | 0.0000 | 0.0000 | 1.7153 | 0.0523 | 0.0000 | 1.9981 | 0.0542 |
| 1.5000 | 319.7769 | 266.8017 | 413.5345 | 185.0000 | 261.0000 | 4860.0000 | 0.0000 | 0.0000 | 2.2060 | 0.0605 | 0.0000 | 2.4622 | 0.0576 |
| 2.0000 | 216.1858 | 182.5958 | 267.9212 | 183.0000 | 260.0000 | 3407.0000 | 0.0000 | 0.0000 | 2.6157 | 0.0716 | 0.0000 | 2.8510 | 0.0655 |
| 3.0000 | 150.9770 | 130.5042 | 198.7032 | 175.0000 | 245.0000 | 2423.0000 | 0.0000 | 0.0000 | 3.1252 | 0.0906 | 0.0000 | 3.3015 | 0.0800 |
| 4.0000 | 147.3955 | 113.7665 | 203.7718 | 157.5000 | 226.0000 | 1966.5000 | 0.0000 | 0.0000 | 3.3292 | 0.1032 | 0.0000 | 3.4658 | 0.0928 |

