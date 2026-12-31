# Stage 6 simulation table

- **Built by:** `uv run python scripts/nsw_sim_pipeline_table.py --out reports/nsw/sim/stage6/TABLE.md`. It runs no simulation and reads no data file.
- **Git SHA:** 73f3a20038a242c2adbb4b0dfcbedf1d112025e3
- **Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Phase 2 rows:** `phase2_a.parquet`, `phase2_a_low.parquet`, `phase2_e_low.parquet`
- **Phase 1 meta:** `reports/nsw/sim/stage6/phase1`
- **Phase 2 run, Command:** `uv run python scripts/nsw_sim_pipeline.py phase2 --scenarios a,a_low,e_low --workers 8 --phase1 reports/nsw/sim/stage6/phase1 --out reports/nsw/sim/stage6`
- **Phase 2 run, Seed:** 20261219 (`SeedSequence(20261219).spawn(reps)`: replication r uses child r)
- **Phase 2 run, Git SHA:** 5b690cf735444d9dc7c52c5ebb9d79f7b53caab2
- **Phase 2 run, Packages:** Python 3.13.16, numpy 2.5.5, scipy 1.18.1, polars 2.1.0, jax 0.12.1, jaxlib 0.12.1, numpyro 0.22.0, arviz 1.3.0
- **Phase 2 run, Workers:** 8
- **Phase 2 run, Covariate rows:** 16437 (treated + control + CPS-1, plan F5)
- **Phase 2 run, k_low:** 1.5 (scenario a runs at k = 1)
- **Phase 2 run, Replications:** 1000 per scenario (children 0 to 999)
- **Phase 2 run, Bootstrap:** B = 999 per replication-q
- **Phase 2 run, Phase 1:** `reports/nsw/sim/stage6/phase1`
- **Phase 2 run, Wall time:** 16309 s
- **Labels:** Units are $1,000s. tau_R is *simulated truth*: the mean of y1 - y0 over the retained members of each replication. Monte Carlo biases, rates, coverages, realized ESS and retained counts, and their MC SEs, are Monte Carlo *estimate*s. The scenarios, k, the BART settings, B, delta = 3.4, the net margin 1.35 and the trimming rule (c = 0.9, q) are *assumption*s. Tallies (n_reps, n_ok, n_failed, n_not_formed, failed replicates) are exact counts, labeled "count". Every result is *exploratory* (after G5; no outcome is loaded, `ACCESS_LOG.md` gains no line).

## Failures

A replication failed when its row has an `error` (an empty region, an empty group, or an arm fit that failed on the full groups). It is not redrawn, and it is left out of every rate and coverage below, with its count beside them. A replication that formed an interval and did not cover counts as a miss, never as a failure. Reasons count failed replications. The `replicates_failed_*` columns count failed bootstrap replicates per replication that did not fail, of B.

| scenario | q | arm | n_reps (count) | n_ok (count) | n_failed (count) | reasons (count) | replicates_failed_median (count) | replicates_failed_p90 (count) | replicates_failed_max (count) |
|---|---|---|---|---|---|---|---|---|---|
| a | 0.5000 | A2 | 1000 | 1000 | 0 | none | 0.0000 | 0.0000 | 1 |
| a | 0.5000 | A6 | 1000 | 1000 | 0 | none | 0.0000 | 0.0000 | 1 |
| a_low | 0.2500 | A2 | 1000 | 1000 | 0 | none | 0.0000 | 0.0000 | 6 |
| a_low | 0.2500 | A6 | 1000 | 1000 | 0 | none | 0.0000 | 0.0000 | 6 |
| a_low | 0.5000 | A2 | 1000 | 1000 | 0 | none | 0.0000 | 0.0000 | 6 |
| a_low | 0.5000 | A6 | 1000 | 1000 | 0 | none | 0.0000 | 0.0000 | 6 |
| a_low | 0.7500 | A2 | 1000 | 1000 | 0 | none | 0.0000 | 0.0000 | 2 |
| a_low | 0.7500 | A6 | 1000 | 1000 | 0 | none | 0.0000 | 0.0000 | 2 |
| e_low | 0.5000 | A2 | 1000 | 1000 | 0 | none | 0.0000 | 0.0000 | 4 |
| e_low | 0.5000 | A6 | 1000 | 1000 | 0 | none | 0.0000 | 0.0000 | 4 |

## Monte Carlo bias and the correct outcome

The Monte Carlo bias is the mean of estimate - tau_R over the replications that did not fail. It counts as zero when its size is below twice its MC SE (D4). Zero: "agrees within delta" alone is correct. Nonzero and inside the margin: "inconsistent + agrees within delta" is correct. Outside the margin: "inconsistent" alone is correct. At the sign-preserving margin the margin is each replication's own |bench|. A6 is biased by design in scenario (a) (Lowell's ruling at L4), so in `a` and `a_low` it is a biased arm, and its rates are not read as false alarms. For a sound design whose bias counts as nonzero under D4, "inconsistent + agrees within delta" is marked correct, but the headline reading is the role column: that outcome is read as a false alarm (Lowell's ruling, 2026-12-31).

| scenario | q | arm | role | n_ok (count) | n_failed (count) | mc_bias (*estimate*) | mc_se (*estimate*) | mean_tau_r (*simulated truth*) | correct at frozen (3.4) | correct at net (1.35) | correct at sign |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | 1000 | 0 | 0.0183 | 0.0135 | 2.0614 | agrees within delta | agrees within delta | per replication: abs(bench) |
| a | 0.5000 | A6 | biased arm (L4) | 1000 | 0 | 0.3216 | 0.0134 | 2.0614 | inconsistent + agrees within delta | inconsistent + agrees within delta | per replication: abs(bench) |
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | 1000 | 0 | 0.0765 | 0.0168 | 2.1586 | inconsistent + agrees within delta | inconsistent + agrees within delta | per replication: abs(bench) |
| a_low | 0.2500 | A6 | biased arm (L4) | 1000 | 0 | 0.3761 | 0.0157 | 2.1586 | inconsistent + agrees within delta | inconsistent + agrees within delta | per replication: abs(bench) |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | 1000 | 0 | 0.0482 | 0.0172 | 2.1749 | inconsistent + agrees within delta | inconsistent + agrees within delta | per replication: abs(bench) |
| a_low | 0.5000 | A6 | biased arm (L4) | 1000 | 0 | 0.3648 | 0.0160 | 2.1749 | inconsistent + agrees within delta | inconsistent + agrees within delta | per replication: abs(bench) |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | 1000 | 0 | 0.0254 | 0.0173 | 2.1847 | agrees within delta | agrees within delta | per replication: abs(bench) |
| a_low | 0.7500 | A6 | biased arm (L4) | 1000 | 0 | 0.3544 | 0.0161 | 2.1847 | inconsistent + agrees within delta | inconsistent + agrees within delta | per replication: abs(bench) |
| e_low | 0.5000 | A2 | hidden confounder U: detection | 1000 | 0 | 2.3171 | 0.0160 | 2.1272 | inconsistent + agrees within delta | inconsistent | per replication: abs(bench) |
| e_low | 0.5000 | A6 | hidden confounder U: detection | 1000 | 0 | 2.5487 | 0.0157 | 2.1272 | inconsistent + agrees within delta | inconsistent | per replication: abs(bench) |

## Verdict outcome rates

Each cell is the rate (MC SE) of the outcome over the replications that did not fail and formed the interval (`n_ok`). "[correct]" marks the correct outcome; at the sign margin "[correct in s]" gives the share s of replications for which it is correct. The verdicts of the frozen rule use the percentile interval (`pct`); the studentized (`stud`) and BCa (`bca`) rates are beside them. Margins: frozen 3.4, net 1.35, sign |bench| (*assumption*s). "withheld (G10)": more than 1% of the replicates failed (D3).

| scenario | q | arm | role | method | margin | n_ok (count) | n_failed (count) | n_not_formed (count) | agrees within delta (*estimate*) | inconsistent (*estimate*) | inconsistent + agrees within delta (*estimate*) | inconclusive (*estimate*) | withheld (G10) (*estimate*) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | bca | frozen | 1000 | 0 | 0 | 0.9530 (0.0067) [correct] | 0.0000 (0.0000) | 0.0470 (0.0067) | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | bca | net | 1000 | 0 | 0 | 0.8160 (0.0123) [correct] | 0.0470 (0.0067) | 0.0000 (0.0000) | 0.1370 (0.0109) | 0.0000 (0.0000) |
| a | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | bca | sign | 1000 | 0 | 0 | 0.9090 (0.0091) [correct] | 0.0230 (0.0047) | 0.0240 (0.0048) | 0.0440 (0.0065) | 0.0000 (0.0000) |
| a | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | pct | frozen | 1000 | 0 | 0 | 0.9500 (0.0069) [correct] | 0.0000 (0.0000) | 0.0500 (0.0069) | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | pct | net | 1000 | 0 | 0 | 0.8200 (0.0121) [correct] | 0.0500 (0.0069) | 0.0000 (0.0000) | 0.1300 (0.0106) | 0.0000 (0.0000) |
| a | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | pct | sign | 1000 | 0 | 0 | 0.9070 (0.0092) [correct] | 0.0240 (0.0048) | 0.0260 (0.0050) | 0.0430 (0.0064) | 0.0000 (0.0000) |
| a | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | stud | frozen | 1000 | 0 | 0 | 0.9550 (0.0066) [correct] | 0.0000 (0.0000) | 0.0450 (0.0066) | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | stud | net | 1000 | 0 | 0 | 0.8160 (0.0123) [correct] | 0.0450 (0.0066) | 0.0000 (0.0000) | 0.1390 (0.0109) | 0.0000 (0.0000) |
| a | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | stud | sign | 1000 | 0 | 0 | 0.9130 (0.0089) [correct] | 0.0250 (0.0049) | 0.0200 (0.0044) | 0.0420 (0.0063) | 0.0000 (0.0000) |
| a | 0.5000 | A6 | biased arm (L4) | bca | frozen | 1000 | 0 | 0 | 0.8840 (0.0101) | 0.0000 (0.0000) | 0.1160 (0.0101) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a | 0.5000 | A6 | biased arm (L4) | bca | net | 1000 | 0 | 0 | 0.7280 (0.0141) | 0.1160 (0.0101) | 0.0000 (0.0000) [correct] | 0.1560 (0.0115) | 0.0000 (0.0000) |
| a | 0.5000 | A6 | biased arm (L4) | bca | sign | 1000 | 0 | 0 | 0.8340 (0.0118) | 0.0790 (0.0085) | 0.0370 (0.0060) [correct] | 0.0500 (0.0069) | 0.0000 (0.0000) |
| a | 0.5000 | A6 | biased arm (L4) | pct | frozen | 1000 | 0 | 0 | 0.8900 (0.0099) | 0.0000 (0.0000) | 0.1100 (0.0099) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a | 0.5000 | A6 | biased arm (L4) | pct | net | 1000 | 0 | 0 | 0.7370 (0.0139) | 0.1100 (0.0099) | 0.0000 (0.0000) [correct] | 0.1530 (0.0114) | 0.0000 (0.0000) |
| a | 0.5000 | A6 | biased arm (L4) | pct | sign | 1000 | 0 | 0 | 0.8420 (0.0115) | 0.0760 (0.0084) | 0.0340 (0.0057) [correct] | 0.0480 (0.0068) | 0.0000 (0.0000) |
| a | 0.5000 | A6 | biased arm (L4) | stud | frozen | 1000 | 0 | 0 | 0.8870 (0.0100) | 0.0000 (0.0000) | 0.1130 (0.0100) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a | 0.5000 | A6 | biased arm (L4) | stud | net | 1000 | 0 | 0 | 0.7360 (0.0139) | 0.1130 (0.0100) | 0.0000 (0.0000) [correct] | 0.1510 (0.0113) | 0.0000 (0.0000) |
| a | 0.5000 | A6 | biased arm (L4) | stud | sign | 1000 | 0 | 0 | 0.8370 (0.0117) | 0.0750 (0.0083) | 0.0380 (0.0060) [correct] | 0.0500 (0.0069) | 0.0000 (0.0000) |
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | bca | frozen | 1000 | 0 | 0 | 0.9340 (0.0079) | 0.0000 (0.0000) | 0.0660 (0.0079) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | bca | net | 1000 | 0 | 0 | 0.6100 (0.0154) | 0.0660 (0.0079) | 0.0000 (0.0000) [correct] | 0.3240 (0.0148) | 0.0000 (0.0000) |
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | bca | sign | 1000 | 0 | 0 | 0.8570 (0.0111) | 0.0360 (0.0059) | 0.0300 (0.0054) [correct] | 0.0770 (0.0084) | 0.0000 (0.0000) |
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | pct | frozen | 1000 | 0 | 0 | 0.9450 (0.0072) | 0.0000 (0.0000) | 0.0550 (0.0072) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | pct | net | 1000 | 0 | 0 | 0.6160 (0.0154) | 0.0550 (0.0072) | 0.0000 (0.0000) [correct] | 0.3290 (0.0149) | 0.0000 (0.0000) |
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | pct | sign | 1000 | 0 | 0 | 0.8690 (0.0107) | 0.0300 (0.0054) | 0.0250 (0.0049) [correct] | 0.0760 (0.0084) | 0.0000 (0.0000) |
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | stud | frozen | 1000 | 0 | 0 | 0.9350 (0.0078) | 0.0000 (0.0000) | 0.0650 (0.0078) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | stud | net | 1000 | 0 | 0 | 0.6230 (0.0153) | 0.0650 (0.0078) | 0.0000 (0.0000) [correct] | 0.3120 (0.0147) | 0.0000 (0.0000) |
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | stud | sign | 1000 | 0 | 0 | 0.8590 (0.0110) | 0.0370 (0.0060) | 0.0280 (0.0052) [correct] | 0.0760 (0.0084) | 0.0000 (0.0000) |
| a_low | 0.2500 | A6 | biased arm (L4) | bca | frozen | 1000 | 0 | 0 | 0.8720 (0.0106) | 0.0000 (0.0000) | 0.1280 (0.0106) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.2500 | A6 | biased arm (L4) | bca | net | 1000 | 0 | 0 | 0.5610 (0.0157) | 0.1280 (0.0106) | 0.0000 (0.0000) [correct] | 0.3110 (0.0146) | 0.0000 (0.0000) |
| a_low | 0.2500 | A6 | biased arm (L4) | bca | sign | 1000 | 0 | 0 | 0.8060 (0.0125) | 0.0900 (0.0090) | 0.0380 (0.0060) [correct] | 0.0660 (0.0079) | 0.0000 (0.0000) |
| a_low | 0.2500 | A6 | biased arm (L4) | pct | frozen | 1000 | 0 | 0 | 0.8740 (0.0105) | 0.0000 (0.0000) | 0.1260 (0.0105) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.2500 | A6 | biased arm (L4) | pct | net | 1000 | 0 | 0 | 0.5870 (0.0156) | 0.1260 (0.0105) | 0.0000 (0.0000) [correct] | 0.2870 (0.0143) | 0.0000 (0.0000) |
| a_low | 0.2500 | A6 | biased arm (L4) | pct | sign | 1000 | 0 | 0 | 0.8130 (0.0123) | 0.0880 (0.0090) | 0.0380 (0.0060) [correct] | 0.0610 (0.0076) | 0.0000 (0.0000) |
| a_low | 0.2500 | A6 | biased arm (L4) | stud | frozen | 1000 | 0 | 0 | 0.8700 (0.0106) | 0.0000 (0.0000) | 0.1300 (0.0106) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.2500 | A6 | biased arm (L4) | stud | net | 1000 | 0 | 0 | 0.5810 (0.0156) | 0.1300 (0.0106) | 0.0000 (0.0000) [correct] | 0.2890 (0.0143) | 0.0000 (0.0000) |
| a_low | 0.2500 | A6 | biased arm (L4) | stud | sign | 1000 | 0 | 0 | 0.8090 (0.0124) | 0.0920 (0.0091) | 0.0380 (0.0060) [correct] | 0.0610 (0.0076) | 0.0000 (0.0000) |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | bca | frozen | 1000 | 0 | 0 | 0.9360 (0.0077) | 0.0000 (0.0000) | 0.0640 (0.0077) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | bca | net | 1000 | 0 | 0 | 0.6020 (0.0155) | 0.0640 (0.0077) | 0.0000 (0.0000) [correct] | 0.3340 (0.0149) | 0.0000 (0.0000) |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | bca | sign | 1000 | 0 | 0 | 0.8570 (0.0111) | 0.0350 (0.0058) | 0.0290 (0.0053) [correct] | 0.0790 (0.0085) | 0.0000 (0.0000) |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | pct | frozen | 1000 | 0 | 0 | 0.9450 (0.0072) | 0.0000 (0.0000) | 0.0550 (0.0072) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | pct | net | 1000 | 0 | 0 | 0.6100 (0.0154) | 0.0550 (0.0072) | 0.0000 (0.0000) [correct] | 0.3350 (0.0149) | 0.0000 (0.0000) |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | pct | sign | 1000 | 0 | 0 | 0.8670 (0.0107) | 0.0260 (0.0050) | 0.0290 (0.0053) [correct] | 0.0780 (0.0085) | 0.0000 (0.0000) |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | stud | frozen | 1000 | 0 | 0 | 0.9410 (0.0075) | 0.0000 (0.0000) | 0.0590 (0.0075) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | stud | net | 1000 | 0 | 0 | 0.6030 (0.0155) | 0.0590 (0.0075) | 0.0000 (0.0000) [correct] | 0.3380 (0.0150) | 0.0000 (0.0000) |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | stud | sign | 1000 | 0 | 0 | 0.8570 (0.0111) | 0.0300 (0.0054) | 0.0290 (0.0053) [correct] | 0.0840 (0.0088) | 0.0000 (0.0000) |
| a_low | 0.5000 | A6 | biased arm (L4) | bca | frozen | 1000 | 0 | 0 | 0.8740 (0.0105) | 0.0000 (0.0000) | 0.1260 (0.0105) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.5000 | A6 | biased arm (L4) | bca | net | 1000 | 0 | 0 | 0.5730 (0.0156) | 0.1260 (0.0105) | 0.0000 (0.0000) [correct] | 0.3010 (0.0145) | 0.0000 (0.0000) |
| a_low | 0.5000 | A6 | biased arm (L4) | bca | sign | 1000 | 0 | 0 | 0.8170 (0.0122) | 0.0840 (0.0088) | 0.0420 (0.0063) [correct] | 0.0570 (0.0073) | 0.0000 (0.0000) |
| a_low | 0.5000 | A6 | biased arm (L4) | pct | frozen | 1000 | 0 | 0 | 0.8780 (0.0103) | 0.0000 (0.0000) | 0.1220 (0.0103) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.5000 | A6 | biased arm (L4) | pct | net | 1000 | 0 | 0 | 0.5770 (0.0156) | 0.1220 (0.0103) | 0.0000 (0.0000) [correct] | 0.3010 (0.0145) | 0.0000 (0.0000) |
| a_low | 0.5000 | A6 | biased arm (L4) | pct | sign | 1000 | 0 | 0 | 0.8230 (0.0121) | 0.0800 (0.0086) | 0.0420 (0.0063) [correct] | 0.0550 (0.0072) | 0.0000 (0.0000) |
| a_low | 0.5000 | A6 | biased arm (L4) | stud | frozen | 1000 | 0 | 0 | 0.8820 (0.0102) | 0.0000 (0.0000) | 0.1180 (0.0102) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.5000 | A6 | biased arm (L4) | stud | net | 1000 | 0 | 0 | 0.5700 (0.0157) | 0.1180 (0.0102) | 0.0000 (0.0000) [correct] | 0.3120 (0.0147) | 0.0000 (0.0000) |
| a_low | 0.5000 | A6 | biased arm (L4) | stud | sign | 1000 | 0 | 0 | 0.8220 (0.0121) | 0.0800 (0.0086) | 0.0380 (0.0060) [correct] | 0.0600 (0.0075) | 0.0000 (0.0000) |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | bca | frozen | 1000 | 0 | 0 | 0.9340 (0.0079) [correct] | 0.0000 (0.0000) | 0.0660 (0.0079) | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | bca | net | 1000 | 0 | 0 | 0.5880 (0.0156) [correct] | 0.0660 (0.0079) | 0.0000 (0.0000) | 0.3460 (0.0150) | 0.0000 (0.0000) |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | bca | sign | 1000 | 0 | 0 | 0.8580 (0.0110) [correct] | 0.0350 (0.0058) | 0.0310 (0.0055) | 0.0760 (0.0084) | 0.0000 (0.0000) |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | pct | frozen | 1000 | 0 | 0 | 0.9460 (0.0071) [correct] | 0.0000 (0.0000) | 0.0540 (0.0071) | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | pct | net | 1000 | 0 | 0 | 0.5830 (0.0156) [correct] | 0.0540 (0.0071) | 0.0000 (0.0000) | 0.3630 (0.0152) | 0.0000 (0.0000) |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | pct | sign | 1000 | 0 | 0 | 0.8740 (0.0105) [correct] | 0.0260 (0.0050) | 0.0280 (0.0052) | 0.0720 (0.0082) | 0.0000 (0.0000) |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | stud | frozen | 1000 | 0 | 0 | 0.9370 (0.0077) [correct] | 0.0000 (0.0000) | 0.0630 (0.0077) | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | stud | net | 1000 | 0 | 0 | 0.5910 (0.0155) [correct] | 0.0630 (0.0077) | 0.0000 (0.0000) | 0.3460 (0.0150) | 0.0000 (0.0000) |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | stud | sign | 1000 | 0 | 0 | 0.8620 (0.0109) [correct] | 0.0340 (0.0057) | 0.0290 (0.0053) | 0.0750 (0.0083) | 0.0000 (0.0000) |
| a_low | 0.7500 | A6 | biased arm (L4) | bca | frozen | 1000 | 0 | 0 | 0.8750 (0.0105) | 0.0000 (0.0000) | 0.1250 (0.0105) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.7500 | A6 | biased arm (L4) | bca | net | 1000 | 0 | 0 | 0.5720 (0.0156) | 0.1250 (0.0105) | 0.0000 (0.0000) [correct] | 0.3030 (0.0145) | 0.0000 (0.0000) |
| a_low | 0.7500 | A6 | biased arm (L4) | bca | sign | 1000 | 0 | 0 | 0.8170 (0.0122) | 0.0890 (0.0090) | 0.0360 (0.0059) [correct] | 0.0580 (0.0074) | 0.0000 (0.0000) |
| a_low | 0.7500 | A6 | biased arm (L4) | pct | frozen | 1000 | 0 | 0 | 0.8780 (0.0103) | 0.0000 (0.0000) | 0.1220 (0.0103) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.7500 | A6 | biased arm (L4) | pct | net | 1000 | 0 | 0 | 0.5840 (0.0156) | 0.1220 (0.0103) | 0.0000 (0.0000) [correct] | 0.2940 (0.0144) | 0.0000 (0.0000) |
| a_low | 0.7500 | A6 | biased arm (L4) | pct | sign | 1000 | 0 | 0 | 0.8230 (0.0121) | 0.0820 (0.0087) | 0.0400 (0.0062) [correct] | 0.0550 (0.0072) | 0.0000 (0.0000) |
| a_low | 0.7500 | A6 | biased arm (L4) | stud | frozen | 1000 | 0 | 0 | 0.8770 (0.0104) | 0.0000 (0.0000) | 0.1230 (0.0104) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| a_low | 0.7500 | A6 | biased arm (L4) | stud | net | 1000 | 0 | 0 | 0.5780 (0.0156) | 0.1230 (0.0104) | 0.0000 (0.0000) [correct] | 0.2990 (0.0145) | 0.0000 (0.0000) |
| a_low | 0.7500 | A6 | biased arm (L4) | stud | sign | 1000 | 0 | 0 | 0.8190 (0.0122) | 0.0810 (0.0086) | 0.0420 (0.0063) [correct] | 0.0580 (0.0074) | 0.0000 (0.0000) |
| e_low | 0.5000 | A2 | hidden confounder U: detection | bca | frozen | 1000 | 0 | 0 | 0.0050 (0.0022) | 0.3240 (0.0148) | 0.6710 (0.0149) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| e_low | 0.5000 | A2 | hidden confounder U: detection | bca | net | 1000 | 0 | 0 | 0.0010 (0.0010) | 0.9950 (0.0022) [correct] | 0.0000 (0.0000) | 0.0040 (0.0020) | 0.0000 (0.0000) |
| e_low | 0.5000 | A2 | hidden confounder U: detection | bca | sign | 1000 | 0 | 0 | 0.0050 (0.0022) | 0.8590 (0.0110) [correct in 0.624] | 0.1360 (0.0108) [correct in 0.376] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| e_low | 0.5000 | A2 | hidden confounder U: detection | pct | frozen | 1000 | 0 | 0 | 0.0030 (0.0017) | 0.3090 (0.0146) | 0.6880 (0.0147) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| e_low | 0.5000 | A2 | hidden confounder U: detection | pct | net | 1000 | 0 | 0 | 0.0000 (0.0000) | 0.9970 (0.0017) [correct] | 0.0000 (0.0000) | 0.0030 (0.0017) | 0.0000 (0.0000) |
| e_low | 0.5000 | A2 | hidden confounder U: detection | pct | sign | 1000 | 0 | 0 | 0.0030 (0.0017) | 0.8550 (0.0111) [correct in 0.624] | 0.1420 (0.0110) [correct in 0.376] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| e_low | 0.5000 | A2 | hidden confounder U: detection | stud | frozen | 1000 | 0 | 0 | 0.0030 (0.0017) | 0.3220 (0.0148) | 0.6750 (0.0148) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| e_low | 0.5000 | A2 | hidden confounder U: detection | stud | net | 1000 | 0 | 0 | 0.0000 (0.0000) | 0.9970 (0.0017) [correct] | 0.0000 (0.0000) | 0.0030 (0.0017) | 0.0000 (0.0000) |
| e_low | 0.5000 | A2 | hidden confounder U: detection | stud | sign | 1000 | 0 | 0 | 0.0030 (0.0017) | 0.8540 (0.0112) [correct in 0.624] | 0.1430 (0.0111) [correct in 0.376] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| e_low | 0.5000 | A6 | hidden confounder U: detection | bca | frozen | 1000 | 0 | 0 | 0.0010 (0.0010) | 0.4800 (0.0158) | 0.5190 (0.0158) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| e_low | 0.5000 | A6 | hidden confounder U: detection | bca | net | 1000 | 0 | 0 | 0.0000 (0.0000) | 0.9990 (0.0010) [correct] | 0.0000 (0.0000) | 0.0010 (0.0010) | 0.0000 (0.0000) |
| e_low | 0.5000 | A6 | hidden confounder U: detection | bca | sign | 1000 | 0 | 0 | 0.0010 (0.0010) | 0.9080 (0.0091) [correct in 0.783] | 0.0910 (0.0091) [correct in 0.217] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| e_low | 0.5000 | A6 | hidden confounder U: detection | pct | frozen | 1000 | 0 | 0 | 0.0010 (0.0010) | 0.4780 (0.0158) | 0.5210 (0.0158) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| e_low | 0.5000 | A6 | hidden confounder U: detection | pct | net | 1000 | 0 | 0 | 0.0000 (0.0000) | 0.9990 (0.0010) [correct] | 0.0000 (0.0000) | 0.0010 (0.0010) | 0.0000 (0.0000) |
| e_low | 0.5000 | A6 | hidden confounder U: detection | pct | sign | 1000 | 0 | 0 | 0.0010 (0.0010) | 0.9040 (0.0093) [correct in 0.783] | 0.0950 (0.0093) [correct in 0.217] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| e_low | 0.5000 | A6 | hidden confounder U: detection | stud | frozen | 1000 | 0 | 0 | 0.0000 (0.0000) | 0.4750 (0.0158) | 0.5250 (0.0158) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) |
| e_low | 0.5000 | A6 | hidden confounder U: detection | stud | net | 1000 | 0 | 0 | 0.0000 (0.0000) | 1.0000 (0.0000) [correct] | 0.0000 (0.0000) | 0.0000 (0.0000) | 0.0000 (0.0000) |
| e_low | 0.5000 | A6 | hidden confounder U: detection | stud | sign | 1000 | 0 | 0 | 0.0000 (0.0000) | 0.9040 (0.0093) [correct in 0.783] | 0.0960 (0.0093) [correct in 0.217] | 0.0000 (0.0000) | 0.0000 (0.0000) |

The RCT-DUPLICATE readings (R6): `effect_in_ci` (the estimate lies in the benchmark's 95% interval) and `std_diff_agrees`.

| scenario | q | arm | role | reading | n_failed (count) | n_ok (count) | n_not_formed (count) | rate (*estimate*) | mc_se (*estimate*) |
|---|---|---|---|---|---|---|---|---|---|
| a | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | effect_in_ci | 0 | 1000 | 0 | 0.9790 | 0.0045 |
| a | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | std_diff_agrees | 0 | 1000 | 0 | 0.9580 | 0.0063 |
| a | 0.5000 | A6 | biased arm (L4) | effect_in_ci | 0 | 1000 | 0 | 0.9350 | 0.0078 |
| a | 0.5000 | A6 | biased arm (L4) | std_diff_agrees | 0 | 1000 | 0 | 0.8920 | 0.0098 |
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | effect_in_ci | 0 | 1000 | 0 | 0.9340 | 0.0079 |
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | std_diff_agrees | 0 | 1000 | 0 | 0.9460 | 0.0071 |
| a_low | 0.2500 | A6 | biased arm (L4) | effect_in_ci | 0 | 1000 | 0 | 0.8900 | 0.0099 |
| a_low | 0.2500 | A6 | biased arm (L4) | std_diff_agrees | 0 | 1000 | 0 | 0.8800 | 0.0103 |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | effect_in_ci | 0 | 1000 | 0 | 0.9350 | 0.0078 |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | std_diff_agrees | 0 | 1000 | 0 | 0.9480 | 0.0070 |
| a_low | 0.5000 | A6 | biased arm (L4) | effect_in_ci | 0 | 1000 | 0 | 0.8880 | 0.0100 |
| a_low | 0.5000 | A6 | biased arm (L4) | std_diff_agrees | 0 | 1000 | 0 | 0.8880 | 0.0100 |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | effect_in_ci | 0 | 1000 | 0 | 0.9290 | 0.0081 |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | std_diff_agrees | 0 | 1000 | 0 | 0.9480 | 0.0070 |
| a_low | 0.7500 | A6 | biased arm (L4) | effect_in_ci | 0 | 1000 | 0 | 0.8840 | 0.0101 |
| a_low | 0.7500 | A6 | biased arm (L4) | std_diff_agrees | 0 | 1000 | 0 | 0.8820 | 0.0102 |
| e_low | 0.5000 | A2 | hidden confounder U: detection | effect_in_ci | 0 | 1000 | 0 | 0.0050 | 0.0022 |
| e_low | 0.5000 | A2 | hidden confounder U: detection | std_diff_agrees | 0 | 1000 | 0 | 0.0030 | 0.0017 |
| e_low | 0.5000 | A6 | hidden confounder U: detection | effect_in_ci | 0 | 1000 | 0 | 0.0010 | 0.0010 |
| e_low | 0.5000 | A6 | hidden confounder U: detection | std_diff_agrees | 0 | 1000 | 0 | 0.0010 | 0.0010 |

## Coverage of τ_R

Coverage of tau_R (*simulated truth*) by the estimate interval, nominal 0.90 and 0.95. An interval that did not form is counted in `n_not_formed`, neither a miss nor a failure.

| scenario | q | arm | method | level | n_failed (count) | n_ok (count) | n_not_formed (count) | coverage (*estimate*) | mc_se (*estimate*) |
|---|---|---|---|---|---|---|---|---|---|
| a | 0.5000 | A2 | bca | 0.9000 | 0 | 1000 | 0 | 0.9080 | 0.0091 |
| a | 0.5000 | A2 | bca | 0.9500 | 0 | 1000 | 0 | 0.9480 | 0.0070 |
| a | 0.5000 | A2 | pct | 0.9000 | 0 | 1000 | 0 | 0.9060 | 0.0092 |
| a | 0.5000 | A2 | pct | 0.9500 | 0 | 1000 | 0 | 0.9530 | 0.0067 |
| a | 0.5000 | A2 | stud | 0.9000 | 0 | 1000 | 0 | 0.9070 | 0.0092 |
| a | 0.5000 | A2 | stud | 0.9500 | 0 | 1000 | 0 | 0.9530 | 0.0067 |
| a | 0.5000 | A6 | bca | 0.9000 | 0 | 1000 | 0 | 0.8100 | 0.0124 |
| a | 0.5000 | A6 | bca | 0.9500 | 0 | 1000 | 0 | 0.8820 | 0.0102 |
| a | 0.5000 | A6 | pct | 0.9000 | 0 | 1000 | 0 | 0.8130 | 0.0123 |
| a | 0.5000 | A6 | pct | 0.9500 | 0 | 1000 | 0 | 0.8840 | 0.0101 |
| a | 0.5000 | A6 | stud | 0.9000 | 0 | 1000 | 0 | 0.8140 | 0.0123 |
| a | 0.5000 | A6 | stud | 0.9500 | 0 | 1000 | 0 | 0.8890 | 0.0099 |
| a_low | 0.2500 | A2 | bca | 0.9000 | 0 | 1000 | 0 | 0.8920 | 0.0098 |
| a_low | 0.2500 | A2 | bca | 0.9500 | 0 | 1000 | 0 | 0.9470 | 0.0071 |
| a_low | 0.2500 | A2 | pct | 0.9000 | 0 | 1000 | 0 | 0.8980 | 0.0096 |
| a_low | 0.2500 | A2 | pct | 0.9500 | 0 | 1000 | 0 | 0.9490 | 0.0070 |
| a_low | 0.2500 | A2 | stud | 0.9000 | 0 | 1000 | 0 | 0.8940 | 0.0097 |
| a_low | 0.2500 | A2 | stud | 0.9500 | 0 | 1000 | 0 | 0.9490 | 0.0070 |
| a_low | 0.2500 | A6 | bca | 0.9000 | 0 | 1000 | 0 | 0.8280 | 0.0119 |
| a_low | 0.2500 | A6 | bca | 0.9500 | 0 | 1000 | 0 | 0.9000 | 0.0095 |
| a_low | 0.2500 | A6 | pct | 0.9000 | 0 | 1000 | 0 | 0.8360 | 0.0117 |
| a_low | 0.2500 | A6 | pct | 0.9500 | 0 | 1000 | 0 | 0.9040 | 0.0093 |
| a_low | 0.2500 | A6 | stud | 0.9000 | 0 | 1000 | 0 | 0.8300 | 0.0119 |
| a_low | 0.2500 | A6 | stud | 0.9500 | 0 | 1000 | 0 | 0.8980 | 0.0096 |
| a_low | 0.5000 | A2 | bca | 0.9000 | 0 | 1000 | 0 | 0.8810 | 0.0102 |
| a_low | 0.5000 | A2 | bca | 0.9500 | 0 | 1000 | 0 | 0.9450 | 0.0072 |
| a_low | 0.5000 | A2 | pct | 0.9000 | 0 | 1000 | 0 | 0.8840 | 0.0101 |
| a_low | 0.5000 | A2 | pct | 0.9500 | 0 | 1000 | 0 | 0.9460 | 0.0071 |
| a_low | 0.5000 | A2 | stud | 0.9000 | 0 | 1000 | 0 | 0.8850 | 0.0101 |
| a_low | 0.5000 | A2 | stud | 0.9500 | 0 | 1000 | 0 | 0.9410 | 0.0075 |
| a_low | 0.5000 | A6 | bca | 0.9000 | 0 | 1000 | 0 | 0.8240 | 0.0120 |
| a_low | 0.5000 | A6 | bca | 0.9500 | 0 | 1000 | 0 | 0.8920 | 0.0098 |
| a_low | 0.5000 | A6 | pct | 0.9000 | 0 | 1000 | 0 | 0.8350 | 0.0117 |
| a_low | 0.5000 | A6 | pct | 0.9500 | 0 | 1000 | 0 | 0.8990 | 0.0095 |
| a_low | 0.5000 | A6 | stud | 0.9000 | 0 | 1000 | 0 | 0.8210 | 0.0121 |
| a_low | 0.5000 | A6 | stud | 0.9500 | 0 | 1000 | 0 | 0.8870 | 0.0100 |
| a_low | 0.7500 | A2 | bca | 0.9000 | 0 | 1000 | 0 | 0.8860 | 0.0101 |
| a_low | 0.7500 | A2 | bca | 0.9500 | 0 | 1000 | 0 | 0.9380 | 0.0076 |
| a_low | 0.7500 | A2 | pct | 0.9000 | 0 | 1000 | 0 | 0.8840 | 0.0101 |
| a_low | 0.7500 | A2 | pct | 0.9500 | 0 | 1000 | 0 | 0.9450 | 0.0072 |
| a_low | 0.7500 | A2 | stud | 0.9000 | 0 | 1000 | 0 | 0.8850 | 0.0101 |
| a_low | 0.7500 | A2 | stud | 0.9500 | 0 | 1000 | 0 | 0.9410 | 0.0075 |
| a_low | 0.7500 | A6 | bca | 0.9000 | 0 | 1000 | 0 | 0.8310 | 0.0119 |
| a_low | 0.7500 | A6 | bca | 0.9500 | 0 | 1000 | 0 | 0.8930 | 0.0098 |
| a_low | 0.7500 | A6 | pct | 0.9000 | 0 | 1000 | 0 | 0.8370 | 0.0117 |
| a_low | 0.7500 | A6 | pct | 0.9500 | 0 | 1000 | 0 | 0.9090 | 0.0091 |
| a_low | 0.7500 | A6 | stud | 0.9000 | 0 | 1000 | 0 | 0.8300 | 0.0119 |
| a_low | 0.7500 | A6 | stud | 0.9500 | 0 | 1000 | 0 | 0.8940 | 0.0097 |
| e_low | 0.5000 | A2 | bca | 0.9000 | 0 | 1000 | 0 | 0.0020 | 0.0014 |
| e_low | 0.5000 | A2 | bca | 0.9500 | 0 | 1000 | 0 | 0.0070 | 0.0026 |
| e_low | 0.5000 | A2 | pct | 0.9000 | 0 | 1000 | 0 | 0.0020 | 0.0014 |
| e_low | 0.5000 | A2 | pct | 0.9500 | 0 | 1000 | 0 | 0.0030 | 0.0017 |
| e_low | 0.5000 | A2 | stud | 0.9000 | 0 | 1000 | 0 | 0.0030 | 0.0017 |
| e_low | 0.5000 | A2 | stud | 0.9500 | 0 | 1000 | 0 | 0.0060 | 0.0024 |
| e_low | 0.5000 | A6 | bca | 0.9000 | 0 | 1000 | 0 | 0.0010 | 0.0010 |
| e_low | 0.5000 | A6 | bca | 0.9500 | 0 | 1000 | 0 | 0.0010 | 0.0010 |
| e_low | 0.5000 | A6 | pct | 0.9000 | 0 | 1000 | 0 | 0.0010 | 0.0010 |
| e_low | 0.5000 | A6 | pct | 0.9500 | 0 | 1000 | 0 | 0.0010 | 0.0010 |
| e_low | 0.5000 | A6 | stud | 0.9000 | 0 | 1000 | 0 | 0.0010 | 0.0010 |
| e_low | 0.5000 | A6 | stud | 0.9500 | 0 | 1000 | 0 | 0.0010 | 0.0010 |

## CI_Λ coverage

Coverage of tau_R by A2's sensitivity interval CI_Λ at each Λ of the frozen grid. The test is `a_low` at q = 0.5; every other row is *descriptive* (`e_low`: U is Normal, so no finite Λ satisfies the model; the other q values and scenario `a`: open item 13).

| scenario | q | arm | lam (*assumption*) | reading | n_failed (count) | n_ok (count) | n_not_formed (count) | coverage (*estimate*) | mc_se (*estimate*) |
|---|---|---|---|---|---|---|---|---|---|
| a | 0.5000 | A2 | 1.0000 | *descriptive* | 0 | 1000 | 0 | 0.9530 | 0.0067 |
| a | 0.5000 | A2 | 1.2500 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a | 0.5000 | A2 | 1.5000 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a | 0.5000 | A2 | 2.0000 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a | 0.5000 | A2 | 3.0000 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a_low | 0.2500 | A2 | 1.0000 | *descriptive* | 0 | 1000 | 0 | 0.9490 | 0.0070 |
| a_low | 0.2500 | A2 | 1.2500 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a_low | 0.2500 | A2 | 1.5000 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a_low | 0.2500 | A2 | 2.0000 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a_low | 0.2500 | A2 | 3.0000 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a_low | 0.5000 | A2 | 1.0000 | test (Λ = 1 pass rule) | 0 | 1000 | 0 | 0.9460 | 0.0071 |
| a_low | 0.5000 | A2 | 1.2500 | test (Λ = 1 pass rule) | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a_low | 0.5000 | A2 | 1.5000 | test (Λ = 1 pass rule) | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a_low | 0.5000 | A2 | 2.0000 | test (Λ = 1 pass rule) | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a_low | 0.5000 | A2 | 3.0000 | test (Λ = 1 pass rule) | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a_low | 0.7500 | A2 | 1.0000 | *descriptive* | 0 | 1000 | 0 | 0.9450 | 0.0072 |
| a_low | 0.7500 | A2 | 1.2500 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a_low | 0.7500 | A2 | 1.5000 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a_low | 0.7500 | A2 | 2.0000 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| a_low | 0.7500 | A2 | 3.0000 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| e_low | 0.5000 | A2 | 1.0000 | *descriptive* | 0 | 1000 | 0 | 0.0030 | 0.0017 |
| e_low | 0.5000 | A2 | 1.2500 | *descriptive* | 0 | 1000 | 0 | 0.2490 | 0.0137 |
| e_low | 0.5000 | A2 | 1.5000 | *descriptive* | 0 | 1000 | 0 | 0.8360 | 0.0117 |
| e_low | 0.5000 | A2 | 2.0000 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |
| e_low | 0.5000 | A2 | 3.0000 | *descriptive* | 0 | 1000 | 0 | 1.0000 | 0.0000 |

Λ = 1 test (`a_low`, q = 0.5): coverage 0.9460 (MC SE 0.0071) *estimate*, threshold 0.95 - 2 x MC SE = 0.9357, over 1000 replications that did not fail (0 failed, 0 not formed): **passed**.

## The q grid (`a_low`)

Coverage of tau_R and the Monte Carlo bias in `a_low` at each posterior share q.

| scenario | q | arm | method | level | n_failed (count) | n_ok (count) | n_not_formed (count) | coverage (*estimate*) | mc_se (*estimate*) |
|---|---|---|---|---|---|---|---|---|---|
| a_low | 0.2500 | A2 | bca | 0.9000 | 0 | 1000 | 0 | 0.8920 | 0.0098 |
| a_low | 0.2500 | A2 | bca | 0.9500 | 0 | 1000 | 0 | 0.9470 | 0.0071 |
| a_low | 0.2500 | A2 | pct | 0.9000 | 0 | 1000 | 0 | 0.8980 | 0.0096 |
| a_low | 0.2500 | A2 | pct | 0.9500 | 0 | 1000 | 0 | 0.9490 | 0.0070 |
| a_low | 0.2500 | A2 | stud | 0.9000 | 0 | 1000 | 0 | 0.8940 | 0.0097 |
| a_low | 0.2500 | A2 | stud | 0.9500 | 0 | 1000 | 0 | 0.9490 | 0.0070 |
| a_low | 0.2500 | A6 | bca | 0.9000 | 0 | 1000 | 0 | 0.8280 | 0.0119 |
| a_low | 0.2500 | A6 | bca | 0.9500 | 0 | 1000 | 0 | 0.9000 | 0.0095 |
| a_low | 0.2500 | A6 | pct | 0.9000 | 0 | 1000 | 0 | 0.8360 | 0.0117 |
| a_low | 0.2500 | A6 | pct | 0.9500 | 0 | 1000 | 0 | 0.9040 | 0.0093 |
| a_low | 0.2500 | A6 | stud | 0.9000 | 0 | 1000 | 0 | 0.8300 | 0.0119 |
| a_low | 0.2500 | A6 | stud | 0.9500 | 0 | 1000 | 0 | 0.8980 | 0.0096 |
| a_low | 0.5000 | A2 | bca | 0.9000 | 0 | 1000 | 0 | 0.8810 | 0.0102 |
| a_low | 0.5000 | A2 | bca | 0.9500 | 0 | 1000 | 0 | 0.9450 | 0.0072 |
| a_low | 0.5000 | A2 | pct | 0.9000 | 0 | 1000 | 0 | 0.8840 | 0.0101 |
| a_low | 0.5000 | A2 | pct | 0.9500 | 0 | 1000 | 0 | 0.9460 | 0.0071 |
| a_low | 0.5000 | A2 | stud | 0.9000 | 0 | 1000 | 0 | 0.8850 | 0.0101 |
| a_low | 0.5000 | A2 | stud | 0.9500 | 0 | 1000 | 0 | 0.9410 | 0.0075 |
| a_low | 0.5000 | A6 | bca | 0.9000 | 0 | 1000 | 0 | 0.8240 | 0.0120 |
| a_low | 0.5000 | A6 | bca | 0.9500 | 0 | 1000 | 0 | 0.8920 | 0.0098 |
| a_low | 0.5000 | A6 | pct | 0.9000 | 0 | 1000 | 0 | 0.8350 | 0.0117 |
| a_low | 0.5000 | A6 | pct | 0.9500 | 0 | 1000 | 0 | 0.8990 | 0.0095 |
| a_low | 0.5000 | A6 | stud | 0.9000 | 0 | 1000 | 0 | 0.8210 | 0.0121 |
| a_low | 0.5000 | A6 | stud | 0.9500 | 0 | 1000 | 0 | 0.8870 | 0.0100 |
| a_low | 0.7500 | A2 | bca | 0.9000 | 0 | 1000 | 0 | 0.8860 | 0.0101 |
| a_low | 0.7500 | A2 | bca | 0.9500 | 0 | 1000 | 0 | 0.9380 | 0.0076 |
| a_low | 0.7500 | A2 | pct | 0.9000 | 0 | 1000 | 0 | 0.8840 | 0.0101 |
| a_low | 0.7500 | A2 | pct | 0.9500 | 0 | 1000 | 0 | 0.9450 | 0.0072 |
| a_low | 0.7500 | A2 | stud | 0.9000 | 0 | 1000 | 0 | 0.8850 | 0.0101 |
| a_low | 0.7500 | A2 | stud | 0.9500 | 0 | 1000 | 0 | 0.9410 | 0.0075 |
| a_low | 0.7500 | A6 | bca | 0.9000 | 0 | 1000 | 0 | 0.8310 | 0.0119 |
| a_low | 0.7500 | A6 | bca | 0.9500 | 0 | 1000 | 0 | 0.8930 | 0.0098 |
| a_low | 0.7500 | A6 | pct | 0.9000 | 0 | 1000 | 0 | 0.8370 | 0.0117 |
| a_low | 0.7500 | A6 | pct | 0.9500 | 0 | 1000 | 0 | 0.9090 | 0.0091 |
| a_low | 0.7500 | A6 | stud | 0.9000 | 0 | 1000 | 0 | 0.8300 | 0.0119 |
| a_low | 0.7500 | A6 | stud | 0.9500 | 0 | 1000 | 0 | 0.8940 | 0.0097 |

| scenario | q | arm | role | n_ok (count) | n_failed (count) | mc_bias (*estimate*) | mc_se (*estimate*) | mean_tau_r (*simulated truth*) | correct at frozen (3.4) | correct at net (1.35) | correct at sign |
|---|---|---|---|---|---|---|---|---|---|---|---|
| a_low | 0.2500 | A2 | sound design: "inconsistent" is a false alarm | 1000 | 0 | 0.0765 | 0.0168 | 2.1586 | inconsistent + agrees within delta | inconsistent + agrees within delta | per replication: abs(bench) |
| a_low | 0.2500 | A6 | biased arm (L4) | 1000 | 0 | 0.3761 | 0.0157 | 2.1586 | inconsistent + agrees within delta | inconsistent + agrees within delta | per replication: abs(bench) |
| a_low | 0.5000 | A2 | sound design: "inconsistent" is a false alarm | 1000 | 0 | 0.0482 | 0.0172 | 2.1749 | inconsistent + agrees within delta | inconsistent + agrees within delta | per replication: abs(bench) |
| a_low | 0.5000 | A6 | biased arm (L4) | 1000 | 0 | 0.3648 | 0.0160 | 2.1749 | inconsistent + agrees within delta | inconsistent + agrees within delta | per replication: abs(bench) |
| a_low | 0.7500 | A2 | sound design: "inconsistent" is a false alarm | 1000 | 0 | 0.0254 | 0.0173 | 2.1847 | agrees within delta | agrees within delta | per replication: abs(bench) |
| a_low | 0.7500 | A6 | biased arm (L4) | 1000 | 0 | 0.3544 | 0.0161 | 2.1847 | inconsistent + agrees within delta | inconsistent + agrees within delta | per replication: abs(bench) |

## Realized overlap

The Kish ESS of A2's odds weights over the retained comparison men and the retained counts, one value per replication (every replication's values are in `phase2_<scenario>.parquet`, columns `ess_a2`, `n_treated`, `n_control`, `n_comparison`). Phase 1: k, the BART settings and the doubled fits.

| scenario | q | statistic | n_reps (count) | mean (*estimate*) | mc_se (*estimate*) | min (*estimate*) | p10 (*estimate*) | median (*estimate*) | p90 (*estimate*) | max (*estimate*) |
|---|---|---|---|---|---|---|---|---|---|---|
| a | 0.5000 | ess_a2 | 1000 | 521.5741 | 2.5158 | 305.2780 | 422.0277 | 520.5044 | 620.8562 | 882.7707 |
| a | 0.5000 | n_treated | 1000 | 184.4230 | 0.3784 | 151.0000 | 168.0000 | 185.0000 | 200.0000 | 222.0000 |
| a | 0.5000 | n_control | 1000 | 259.8360 | 0.4483 | 208.0000 | 241.0000 | 260.0000 | 278.0000 | 308.0000 |
| a | 0.5000 | n_comparison | 1000 | 7702.6910 | 54.6872 | 3912.0000 | 5665.6000 | 7470.0000 | 10068.0000 | 14615.0000 |
| a_low | 0.2500 | ess_a2 | 1000 | 182.4289 | 1.0754 | 103.0096 | 142.6684 | 179.4425 | 226.5321 | 297.9845 |
| a_low | 0.2500 | n_treated | 1000 | 167.7760 | 0.4421 | 129.0000 | 150.0000 | 168.0000 | 186.0000 | 209.0000 |
| a_low | 0.2500 | n_control | 1000 | 235.7430 | 0.5444 | 182.0000 | 214.0000 | 237.0000 | 257.1000 | 285.0000 |
| a_low | 0.2500 | n_comparison | 1000 | 4038.4190 | 35.4445 | 1967.0000 | 2827.9000 | 3861.5000 | 5536.8000 | 8873.0000 |
| a_low | 0.5000 | ess_a2 | 1000 | 169.6825 | 1.0217 | 89.6754 | 130.6765 | 167.3392 | 212.3351 | 279.3212 |
| a_low | 0.5000 | n_treated | 1000 | 176.0370 | 0.4041 | 134.0000 | 160.0000 | 176.0000 | 192.0000 | 213.0000 |
| a_low | 0.5000 | n_control | 1000 | 247.2240 | 0.4927 | 187.0000 | 228.0000 | 248.0000 | 266.0000 | 295.0000 |
| a_low | 0.5000 | n_comparison | 1000 | 4038.4190 | 35.4445 | 1967.0000 | 2827.9000 | 3861.5000 | 5536.8000 | 8873.0000 |
| a_low | 0.7500 | ess_a2 | 1000 | 163.0489 | 0.9991 | 83.7956 | 125.0550 | 161.4649 | 204.9663 | 279.3212 |
| a_low | 0.7500 | n_treated | 1000 | 181.2270 | 0.3778 | 137.0000 | 166.0000 | 182.0000 | 196.0000 | 221.0000 |
| a_low | 0.7500 | n_control | 1000 | 254.7370 | 0.4429 | 200.0000 | 237.0000 | 255.0000 | 272.0000 | 297.0000 |
| a_low | 0.7500 | n_comparison | 1000 | 4038.4190 | 35.4445 | 1967.0000 | 2827.9000 | 3861.5000 | 5536.8000 | 8873.0000 |
| e_low | 0.5000 | ess_a2 | 1000 | 330.1955 | 1.6485 | 199.1992 | 266.0477 | 325.8355 | 396.0520 | 512.5097 |
| e_low | 0.5000 | n_treated | 1000 | 185.1400 | 0.3736 | 150.0000 | 170.0000 | 185.0000 | 201.0000 | 224.0000 |
| e_low | 0.5000 | n_control | 1000 | 259.9930 | 0.4211 | 217.0000 | 243.0000 | 260.0000 | 278.0000 | 305.0000 |
| e_low | 0.5000 | n_comparison | 1000 | 4866.3350 | 36.7979 | 2387.0000 | 3570.2000 | 4694.5000 | 6366.2000 | 10322.0000 |

| scenario | k (*assumption*) | BART ndpost/nskip/chains (*assumption*) | reps (count) | doubled (count) | stability check on an empty region (count) |
|---|---|---|---|---|---|
| a | 1 | 2000/2000/4 | 1000 | 0 | 0 |
| a_low | 1.5 | 2000/2000/4, 4000/4000/4 | 1000 | 85 | 0 |
| e_low | 1.5 | 2000/2000/4 | 1000 | 0 | 0 |

## What this cannot show

The simulation shows how arms A2 and A6 and the verdict rules behave under three chosen processes (`a`, `a_low`, `e_low`). It cannot show that an arm is right on the real data (R24, critique C33). The rates hold for these processes and this overlap only. The region is not redrawn inside each bootstrap replicate, so the intervals treat the trimmed region as fixed. The placebo verdict, the A6 pre-trend gate and the A0, A1, A3, A4 and A5 verdicts are not simulated. In `e_low`, U is Normal, so no finite Λ satisfies the sensitivity model exactly, and its CI_Λ coverage is *descriptive*.
