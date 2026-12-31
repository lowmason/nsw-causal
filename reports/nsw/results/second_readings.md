# Second readings of the stored replicates (after G5, *exploratory*)

Written by `scripts/nsw_second_readings.py`. Every number and label here is *exploratory*. It is
logged in `DEVIATIONS.md` ("After G5") and changes no frozen verdict, region or result file.
Edited by hand on 2026-12-31 (plan 9): *confirm* removed after the source was read. No number changed.

- Command: `uv run python scripts/nsw_second_readings.py`, run from git HEAD `3b704459a4a784a40252c71ec9f38297dabdffc8`.
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- No outcome load and no model fit. The readings use the stored replicates and the point values
  printed in `benchmark.md`, `psid.md`, `lalonde.md`, `dw_no74.md` and `pretrend.md`. The
  replicates are 2,000 stratified draws with seed 20261209. The intervals are percentile intervals.
  Units: the rules work in \$1,000s and the tables print dollars (1982).
- Parquet digests (SHA-256, *closed form*):
  - `boot_r_cps_step6.parquet` `96d06b979aa0c2ea7fb94ed6a11185e7f2d1b5f6b6219a2ebe6095ba37fb1fd1`
  - `boot_r_psid.parquet` `c44b9a9f96f4500379a1862c453ad51182df082267400e44cf83e08e7c5db853`
  - `boot_r_lalonde.parquet` `c4302b398cf8cd68a27961a3bb5610e8daaf06b2ecf0e9a656bf84123057de39`
  - `boot_r_dw_no74.parquet` `cda8cc4a458b0a312ce2ab1f9981985acb3b1e966e7ea68495668fbaabd4ced1`
  - `placebo_boot.parquet` `99bd75cc42e274a955e47607bfecefc3106cc62743dad1f7b9ac2c4c5ef7fdd6`
- Each reading uses the bias, benchmark and estimate of one region. The regions are set side by
  side and never combined. The frozen verdict stays as recorded beside every second reading.
- The net-of-transfer margin of \$1,350 is half of LaLonde's \$2,700 cost with wages treated as a
  transfer (LaLonde 1986, note 6, page 605, in 1982 dollars).
- The sign-preserving margin is the size of the benchmark point estimate on the same region.
- The standardized difference is the bias point over the standard deviation of its joint
  replicates (ddof 1, finite draws only). It adapts the RCT-DUPLICATE measure of Wang et al. (2023),
  who divide the difference of two independent estimates by the root of their summed variances
  and call it in agreement below 1.96. Here the estimate and the benchmark share the treated men,
  so the measure is an adaptation, not the authors' test. The effect-in-interval measure
  (estimate inside the other study's 95% interval) is named in Wang et al. (2023) and Franklin
  et al. (2021).
- The correspondence labels name Steiner and Wong's outcomes (Steiner and Wong 2018, Table 1,
  page 227). They are named here as the source of the labels, not as support.
- The bracketing reading is suggestive. Ding and Li (2019) give the bracketing result for
  difference-in-differences and lagged-dependent-variable adjustment. The reading is suggestive
  because Ding and Li's two testable conditions (Condition 1, stationarity, and Condition 2,
  stochastic monotonicity; pages 609-610) were not checked here, and the intervals overlap widely.


## R5: correspondence labels (*exploratory*)

The label follows the frozen verdict: "agrees within delta" is equivalence, "inconsistent" is difference, "inconsistent, agrees within delta" is trivial difference, and "inconclusive" is indeterminacy.

| region | arm | frozen verdict | correspondence |
|---|---|---|---|
| R | A2 | agrees within delta | equivalence |
| R | A6 | agrees within delta | equivalence |
| R_psid | A2 | agrees within delta | equivalence |
| R_psid | A6 | agrees within delta | equivalence |
| R_L | A2 | inconsistent, agrees within delta | trivial difference |
| R_L | A6 | agrees within delta | equivalence |
| R_N | A2 | agrees within delta | equivalence |
| R_N | A6 | agrees within delta | equivalence |

## R6: margins and RCT-DUPLICATE measures (*exploratory*)

Margins: the frozen \$3,400, the net-of-transfer \$1,350 and the sign-preserving margin shown in dollars. `effect in 95% CI` asks whether the effect estimate lies in the benchmark's 95% interval. `std diff` is the adapted standardized difference, with `n used` finite replicates, and `below 1.96` asks whether it is below 1.96 in size.

| region | arm | frozen (\$3,400) | at \$1,350 | sign margin (\$) | at sign margin | effect in 95% CI | std diff | n used | below 1.96 |
|---|---|---|---|---|---|---|---|---|---|
| R | A2 | agrees within delta | agrees within delta | 2,037 | agrees within delta | yes | -0.19 | 2,000 | yes |
| R | A6 | agrees within delta | agrees within delta | 2,037 | agrees within delta | yes | 0.34 | 2,000 | yes |
| R_psid | A2 | agrees within delta | inconclusive | 128 | inconclusive | yes | -0.77 | 1,997 | yes |
| R_psid | A6 | agrees within delta | inconclusive | 128 | inconclusive | yes | 0.25 | 1,997 | yes |
| R_L | A2 | inconsistent, agrees within delta | inconsistent | 1,004 | inconsistent | no | -3.02 | 2,000 | no |
| R_L | A6 | agrees within delta | agrees within delta | 1,004 | inconclusive | yes | -0.88 | 2,000 | yes |
| R_N | A2 | agrees within delta | inconclusive | 2,073 | agrees within delta | yes | -0.87 | 2,000 | yes |
| R_N | A6 | agrees within delta | inconclusive | 2,073 | agrees within delta | yes | 1.51 | 2,000 | yes |

## R7: the placebo read a second time (*exploratory*)

The R_P 90% interval is [-2,166, -687] dollars (*estimate*). A 90% interval that excludes zero and is not inside plus or minus \$1,000 is a detected difference. The frozen label stays in the record. The PSID-1 placebo verdict is withheld (G10, `DEVIATIONS.md` row of 2026-12-07), so no second reading is applied.

| region | frozen label | second reading |
|---|---|---|
| R_P | inconclusive | detected difference |
| R_P,psid | withheld (G10) | withheld (G10); second reading not applied |

## R10: bracketing (*exploratory*)

Suggestive only, as the header says. Estimates and benchmark are *estimate*s on one region each.

| region | benchmark (\$) | A2 (\$) | A6 (\$) | benchmark between | A2 conditioning |
|---|---|---|---|---|---|
| R | 2,037 | 1,925 | 2,230 | yes | A2 conditions on 1974 and 1975 earnings and the demographic terms |
| R_psid | 128 | -848 | 395 | yes | A2 conditions on 1974 and 1975 earnings and the demographic terms |
| R_L | 1,004 | -421 | 566 | no | A2 conditions on re75 and the demographic terms only |
| R_N | 2,073 | 1,566 | 2,858 | yes | A2 conditions on re75 and the demographic terms only |

## R11: the pre-trend gate on A6 (*exploratory*)

The gate marks an A6 verdict when the 90% interval of the pre-trend contrast excludes zero. R_L has no 1974 earnings and R_N has no pre-trend run. A count of failed replicates above 20 prints beside the gate.

| region | A6 frozen verdict | pre-trend gate |
|---|---|---|
| R | agrees within delta | pre-trend interval contains zero |
| R_psid | agrees within delta | not supported by the pre-trend (44 of 2,000 failed; G10 limit 20) |
| R_L | agrees within delta | no pre-trend contrast |
| R_N | agrees within delta | no pre-trend contrast |
