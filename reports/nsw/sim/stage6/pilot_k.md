# Stage 6 k pilot

- **Command:** `uv run python scripts/nsw_sim_pipeline.py pilot-k --settings 1000/1000/2 --workers 8 --out reports/nsw/sim/stage6/pilot_k`
- **Seed:** 20261219: pilot replication i uses child 1000 + i (children 1000 and up, apart from the main run's 0 to 999)
- **Git SHA:** c68d6287a91eaf6687727e07e81c28a0214f9d95
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Workers:** 8
- **Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **BART:** ndpost=1000, nskip=1000, chains=2; one fit per replication (first BART slot), region at c = 0.9, q = 0.5
- **Replications:** 50 per k and scenario (a_low, e_low, the same children)
- **Target:** a_low's median Kish ESS of A2's odds weights 156.2 (band 140 to 175); a k is rejected when its share of replications that fail to trim (empty region or empty group) is above 0.05, in either scenario. Arm fit failures (`fail_A2_share`, `fail_A6_share`) are reported, not used to reject
- **Real R counts:** treated 154, control 204, comparison 3979
- **Wall time:** 4822 s
- **Labels:** Units are $1,000s. ESS, retained counts, errors, fail shares and timings are Monte Carlo *estimate*s; tau_R is *simulated truth*; k, the BART settings and the projections are *assumption*s. Every result is *exploratory* (after G5; no outcome is loaded, `ACCESS_LOG.md` gains no line).

**Chosen k = 1.5 (in band, nearest the target).**

## Search (every evaluation, sorted by k; `eval` is the evaluation order)

| k | eval | stage | median_ess | fail_share |
|---|---|---|---|---|
| 0.5000 | 1 | grid | 2939.1378 | 0.0000 |
| 0.7500 | 2 | grid | 1117.8047 | 0.0000 |
| 1.0000 | 3 | grid | 511.8941 | 0.0000 |
| 1.5000 | 4 | grid | 165.3928 | 0.0000 |
| 2.0000 | 5 | grid | 96.2516 | 0.0000 |
| 3.0000 | 6 | grid | 36.5070 | 0.0000 |
| 4.0000 | 7 | grid | 21.8660 | 0.0000 |

## a_low: ESS distribution, median counts (real R: 154, 204, 3979), errors

| k | a_low_median_ess | a_low_ess_p10 | a_low_ess_p90 | a_low_n_treated | a_low_n_control | a_low_n_comparison | a_low_fail_share | a_low_fail_A2_share | a_low_err_A2 | a_low_se_err_A2 | a_low_fail_A6_share | a_low_err_A6 | a_low_se_err_A6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5000 | 2939.1378 | 2438.0256 | 3522.9456 | 181.5000 | 263.0000 | 14651.5000 | 0.0000 | 0.0000 | -0.0332 | 0.0511 | 0.0000 | 0.2644 | 0.0534 |
| 0.7500 | 1117.8047 | 921.3397 | 1354.1042 | 184.0000 | 264.5000 | 10336.0000 | 0.0000 | 0.0000 | -0.0355 | 0.0542 | 0.0000 | 0.2576 | 0.0549 |
| 1.0000 | 511.8941 | 429.4268 | 640.7751 | 182.5000 | 261.5000 | 7142.5000 | 0.0000 | 0.0000 | -0.0961 | 0.0548 | 0.0000 | 0.2032 | 0.0542 |
| 1.5000 | 165.3928 | 136.3105 | 199.7119 | 171.5000 | 249.5000 | 3696.5000 | 0.0000 | 0.0000 | -0.0303 | 0.0707 | 0.0000 | 0.2541 | 0.0665 |
| 2.0000 | 96.2516 | 60.1302 | 129.7613 | 131.5000 | 189.0000 | 2300.0000 | 0.0000 | 0.0000 | 0.1563 | 0.0961 | 0.0000 | 0.4257 | 0.0859 |
| 3.0000 | 36.5070 | 10.0574 | 59.9001 | 97.0000 | 141.0000 | 950.5000 | 0.0000 | 0.0000 | 0.3691 | 0.1708 | 0.0000 | 0.7402 | 0.1216 |
| 4.0000 | 21.8660 | 5.0078 | 42.9618 | 83.5000 | 124.0000 | 748.0000 | 0.0000 | 0.0000 | 0.4807 | 0.2743 | 0.0000 | 1.0311 | 0.1496 |

## e_low: ESS distribution, median counts, Monte Carlo bias of A2 and A6

| k | e_low_median_ess | e_low_ess_p10 | e_low_ess_p90 | e_low_n_treated | e_low_n_control | e_low_n_comparison | e_low_fail_share | e_low_fail_A2_share | e_low_err_A2 | e_low_se_err_A2 | e_low_fail_A6_share | e_low_err_A6 | e_low_se_err_A6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5000 | 3042.3969 | 2506.0944 | 3616.0725 | 183.0000 | 262.0000 | 14723.0000 | 0.0000 | 0.0000 | 1.0206 | 0.0503 | 0.0000 | 1.3562 | 0.0510 |
| 0.7500 | 1276.5746 | 1031.5097 | 1587.3246 | 182.5000 | 258.5000 | 11290.0000 | 0.0000 | 0.0000 | 1.3866 | 0.0498 | 0.0000 | 1.7113 | 0.0521 |
| 1.0000 | 702.4620 | 584.6087 | 824.3250 | 186.0000 | 260.5000 | 8007.5000 | 0.0000 | 0.0000 | 1.7155 | 0.0523 | 0.0000 | 1.9986 | 0.0542 |
| 1.5000 | 319.2713 | 266.6725 | 414.6325 | 185.0000 | 261.0000 | 4939.0000 | 0.0000 | 0.0000 | 2.2061 | 0.0606 | 0.0000 | 2.4626 | 0.0577 |
| 2.0000 | 216.3197 | 181.3648 | 267.8201 | 183.0000 | 260.0000 | 3461.0000 | 0.0000 | 0.0000 | 2.6180 | 0.0717 | 0.0000 | 2.8541 | 0.0657 |
| 3.0000 | 152.1388 | 130.4427 | 198.9536 | 174.0000 | 243.5000 | 2420.5000 | 0.0000 | 0.0000 | 3.1261 | 0.0909 | 0.0000 | 3.3028 | 0.0802 |
| 4.0000 | 147.4147 | 113.0784 | 201.5239 | 158.0000 | 228.5000 | 1952.0000 | 0.0000 | 0.0000 | 3.3184 | 0.1048 | 0.0000 | 3.4597 | 0.0934 |

