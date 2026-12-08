# Prediction scoring under two rules (R12, *exploratory*)

Written by `scripts/nsw_prediction_rules.py`. It is logged in `DEVIATIONS.md` ("After G5").
The memo and the predictions are unchanged. The memo scores stay as recorded.

The two-tier rule was chosen after the results were seen (critique C35). So its total of
40 hits, 4 misses and 5 not scored is *exploratory*. The first draft's rule (single bound
max(3s, 0.05 T), commit `51f1539`) is set beside it, so that you can see what the choice did.

- Command: `uv run python scripts/nsw_prediction_rules.py`, run from git HEAD `16da6baa5806fe616f13c9ee16b7d3b9bf38f587`.
- Packages: polars 2.1.0, numpy 2.5.5.
- No outcome load and no model fit. The inputs are the committed run files `core.parquet`, `a5_core.parquet`, `a5_two_part_b.parquet`, `a6_g.parquet`, `g_levels.parquet`, `d_f.parquet` in `reports/nsw/sim/`, read through `simrun.summarize`. Bias, MC SE and T are the unrounded values.
- Units: \$1,000s, as in the simulation. The simulation has scenarios (a) to (g), not
  regions. Each row names its scenario. Arm A5 is the Normal model. A5B is not claimed.
- Bounds: first rule B = max(3s, 0.05 T) for every claim. Two-tier rule
  B_U = max(3s, 0.10 T) for "approximately unbiased" and B_B = 3s for "biased"
  (*assumption*s: the factors 3, 0.05, 0.10). An unbiased claim hits when |b| <= B.
  A signed claim hits when |b| > B with that sign. A claim with no firm sign hits when
  |b| > B. Rows 12, 13, 20, 23 to 26, 28 and 40 carry no sign.

## Totals (49 rows, scenarios (a) to (g), *exploratory*)

- Two-tier rule: 40 hits, 4 misses, 5 not scored. Misses at rows 24, 36, 37, 38.
- First rule: 37 hits, 7 misses, 5 not scored. Misses at rows 20, 24, 25, 26, 36, 37, 38.
- Rows whose score differs between the rules: 20, 25, 26.
  Each is a hit under the two-tier rule and a miss under the first rule.
- Near the two-tier bound (|b| between 0.75 and 1.25 times it): row 20.
  The mark does not change the score.

## Counts by scenario (*exploratory*)

| Scenario | first rule, hit | first rule, miss | first rule, not scored | two-tier, hit | two-tier, miss | two-tier, not scored |
|---|---|---|---|---|---|---|
| (a) | 7 | 0 | 0 | 7 | 0 | 0 |
| (b) | 7 | 0 | 0 | 7 | 0 | 0 |
| (c) | 5 | 1 | 1 | 6 | 0 | 1 |
| (d) | 3 | 3 | 1 | 5 | 1 | 1 |
| (e) | 6 | 0 | 1 | 6 | 0 | 1 |
| (f) | 3 | 3 | 1 | 3 | 3 | 1 |
| (g) | 6 | 0 | 1 | 6 | 0 | 1 |

## The 49 rows (*exploratory*; bias, MC SE, bounds and T in \$1,000s)

| Row | Scenario | Arm | Claim | Bias (*exploratory*) | MC SE | T (*simulated truth*) | Bound, first rule | Score, first rule | Bound, two-tier | Score, two-tier | Near the two-tier bound |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | (a) | A1 | unbiased | -0.0030 | 0.0083 | 2.0609 | 0.1030 | hit | 0.2061 | hit |  |
| 2 | (a) | A2 | unbiased | -0.0055 | 0.0105 | 2.0609 | 0.1030 | hit | 0.2061 | hit |  |
| 3 | (a) | A3 | unbiased | -0.0036 | 0.0104 | 2.0609 | 0.1030 | hit | 0.2061 | hit |  |
| 4 | (a) | A4 | unbiased | -0.0036 | 0.0104 | 2.0609 | 0.1030 | hit | 0.2061 | hit |  |
| 5 | (a) | A5 | unbiased | -0.0065 | 0.0177 | 2.0616 | 0.1031 | hit | 0.2062 | hit |  |
| 6 | (a) | A0 | negative | -12.3040 | 0.0083 | 2.0609 | 0.1030 | hit | 0.0250 | hit |  |
| 7 | (a) | A6 | positive | 0.3088 | 0.0104 | 2.0609 | 0.1030 | hit | 0.0313 | hit |  |
| 8 | (b) | A2 | unbiased | 0.0041 | 0.0084 | 2.0609 | 0.1030 | hit | 0.2061 | hit |  |
| 9 | (b) | A3 | unbiased | 0.0066 | 0.0084 | 2.0609 | 0.1030 | hit | 0.2061 | hit |  |
| 10 | (b) | A4 | unbiased | 0.0063 | 0.0086 | 2.0609 | 0.1030 | hit | 0.2061 | hit |  |
| 11 | (b) | A0 | negative | -13.1821 | 0.0093 | 2.0609 | 0.1030 | hit | 0.0280 | hit |  |
| 12 | (b) | A1 | biased | 1.9248 | 0.0114 | 2.0609 | 0.1030 | hit | 0.0341 | hit |  |
| 13 | (b) | A5 | biased | 2.0092 | 0.0283 | 2.0616 | 0.1031 | hit | 0.0848 | hit |  |
| 14 | (b) | A6 | positive | 0.2641 | 0.0088 | 2.0609 | 0.1030 | hit | 0.0264 | hit |  |
| 15 | (c) | A1 | unbiased | -0.0056 | 0.0082 | 2.0533 | 0.1027 | hit | 0.2053 | hit |  |
| 16 | (c) | A3 | unbiased | -0.0063 | 0.0103 | 2.0533 | 0.1027 | hit | 0.2053 | hit |  |
| 17 | (c) | A4 | unbiased | -0.0063 | 0.0103 | 2.0533 | 0.1027 | hit | 0.2053 | hit |  |
| 18 | (c) | A5 | arm did not run |  |  |  |  | not scored |  | not scored |  |
| 19 | (c) | A0 | negative | -11.9051 | 0.0087 | 2.0533 | 0.1027 | hit | 0.0260 | hit |  |
| 20 | (c) | A2 | biased | 0.0386 | 0.0105 | 2.0533 | 0.1027 | miss | 0.0315 | hit | yes |
| 21 | (c) | A6 | positive | 0.3963 | 0.0105 | 2.0533 | 0.1027 | hit | 0.0314 | hit |  |
| 22 | (d) | A0 | negative | -9.5995 | 0.0088 | 2.0643 | 0.1032 | hit | 0.0264 | hit |  |
| 23 | (d) | A1 | biased | 0.1990 | 0.0085 | 2.0643 | 0.1032 | hit | 0.0254 | hit |  |
| 24 | (d) | A2 | biased | 0.0148 | 0.0109 | 2.0643 | 0.1032 | miss | 0.0326 | miss |  |
| 25 | (d) | A3 | biased | 0.0603 | 0.0109 | 2.0643 | 0.1032 | miss | 0.0326 | hit |  |
| 26 | (d) | A4 | biased | 0.0734 | 0.0107 | 2.0643 | 0.1032 | miss | 0.0321 | hit |  |
| 27 | (d) | A5 | arm did not run |  |  |  |  | not scored |  | not scored |  |
| 28 | (d) | A6 | biased | 0.1264 | 0.0106 | 2.0643 | 0.1032 | hit | 0.0318 | hit |  |
| 29 | (e) | A1 | positive | 1.5289 | 0.0091 | 2.0163 | 0.1008 | hit | 0.0274 | hit |  |
| 30 | (e) | A2 | positive | 1.7901 | 0.0105 | 2.0163 | 0.1008 | hit | 0.0316 | hit |  |
| 31 | (e) | A3 | positive | 1.7595 | 0.0104 | 2.0163 | 0.1008 | hit | 0.0311 | hit |  |
| 32 | (e) | A4 | positive | 1.7634 | 0.0104 | 2.0163 | 0.1008 | hit | 0.0312 | hit |  |
| 33 | (e) | A5 | arm did not run |  |  |  |  | not scored |  | not scored |  |
| 34 | (e) | A6 | positive | 2.0734 | 0.0105 | 2.0163 | 0.1008 | hit | 0.0314 | hit |  |
| 35 | (e) | A0 | negative | -10.7821 | 0.0091 | 2.0163 | 0.1008 | hit | 0.0273 | hit |  |
| 36 | (f) | A2 | positive | -0.0021 | 0.0105 | 2.0609 | 0.1030 | miss | 0.0315 | miss |  |
| 37 | (f) | A3 | positive | -0.0002 | 0.0104 | 2.0609 | 0.1030 | miss | 0.0312 | miss |  |
| 38 | (f) | A4 | positive | -0.0000 | 0.0104 | 2.0609 | 0.1030 | miss | 0.0312 | miss |  |
| 39 | (f) | A6 | positive | 0.3150 | 0.0104 | 2.0609 | 0.1030 | hit | 0.0313 | hit |  |
| 40 | (f) | A1 | biased | -0.1693 | 0.0083 | 2.0609 | 0.1030 | hit | 0.0249 | hit |  |
| 41 | (f) | A5 | arm did not run |  |  |  |  | not scored |  | not scored |  |
| 42 | (f) | A0 | negative | -11.4121 | 0.0083 | 2.0609 | 0.1030 | hit | 0.0249 | hit |  |
| 43 | (g) | A1 | positive | 0.3534 | 0.0082 | 1.9881 | 0.0994 | hit | 0.0246 | hit |  |
| 44 | (g) | A2 | positive | 0.2907 | 0.0093 | 1.9881 | 0.0994 | hit | 0.0279 | hit |  |
| 45 | (g) | A3 | positive | 0.3274 | 0.0093 | 1.9881 | 0.0994 | hit | 0.0280 | hit |  |
| 46 | (g) | A4 | positive | 0.3280 | 0.0093 | 1.9881 | 0.0994 | hit | 0.0279 | hit |  |
| 47 | (g) | A5 | arm did not run |  |  |  |  | not scored |  | not scored |  |
| 48 | (g) | A6 | positive | 0.7199 | 0.0097 | 1.9881 | 0.0994 | hit | 0.0291 | hit |  |
| 49 | (g) | A0 | negative | -11.1757 | 0.0092 | 1.9881 | 0.0994 | hit | 0.0276 | hit |  |

## Bundles under each rule (memo item 4, *exploratory*)

| Scenario and bundle (section 5) | Rows | First rule, scored rows that hit | First rule, verdict | Two-tier, scored rows that hit | Two-tier, verdict |
|---|---|---|---|---|---|
| (a) "A1, A2, A3, A4, A5" | 1 to 5 | 5 of 5 | hit | 5 of 5 | hit |
| (b) "A2, A3, A4" | 8 to 10 | 3 of 3 | hit | 3 of 3 | hit |
| (b) "A1 and A5: direction uncertain." | 12 to 13 | 2 of 2 | hit | 2 of 2 | hit |
| (c) "A1, A3, A4, A5" | 15 to 18 | 3 of 3 | hit | 3 of 3 | hit |
| (d) "Some bias expected in every arm." | 22 to 28 | 3 of 6 | partial | 5 of 6 | partial |
| (e) "A1-A6: expected positive." | 29 to 34 | 5 of 5 | hit | 5 of 5 | hit |
| (f) "A2, A3, A4 and A6: expected positive." | 36 to 39 | 1 of 4 | partial | 1 of 4 | partial |
| (f) "A1 and A5: direction uncertain." | 40 to 41 | 1 of 1 | hit | 1 of 1 | hit |
| (g) "A1-A6: expected positive." | 43 to 48 | 5 of 5 | hit | 5 of 5 | hit |

A bundle is a hit when all its scored rows hit, a miss when none hit and partial when only
some hit. Rows not scored do not count either way.

## Comparison claims

Comparison claims C1 to C4 (memo "Comparison claims", scored by memo item 6) do not depend on the
bound, so they are reported once, as the memo records them. Figures are *exploratory* and in
\$1,000s. They come from the memo, not from a new run.

- C1, scenario (d), A3 and A4 limit some of the bias: hit.
- C2, scenario (f), A6 positive total bias, the ceiling adding a nonnegative contribution: hit.
- C3, scenario (f), A0 shifted upward relative to (a), total bias still negative: hit.
- C4, scenario (g), A6 particularly vulnerable, with no fixed relation to the levels arms: hit.
