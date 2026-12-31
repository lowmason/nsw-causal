# Sharp bounds beside the frozen ones, on R and R_psid (after G5, *exploratory*)

Written by `scripts/nsw_sharp_bounds.py` on 2026-12-09 (UTC). This analysis ran after Lowell signed
off G5. It is logged in `reports/nsw/DEVIATIONS.md` ("After G5"), the row dated 2026-12-09, which
was committed before the two outcome loads. Every number in it is *exploratory*. It changes no
frozen value, verdict, region file or earlier results file, and no number here gets a verdict. It
is requirement 19 of `specs/completed/nsw-benchmark.md`. Edited by hand on 2026-12-31 (plan 9): *confirm* removed after the source was read. No number changed.

- Method: the sharp bounds of Dorn and Guo (2023), *Journal of the American Statistical
  Association* 118(544), 2645–2657, read in full as arXiv v3 (`specs/nsw-refrences.md`, the Dorn
  and Guo entry, parts (a) to (c)). At each Λ, each comparison man's A2 odds weight moves by a
  factor in [1/Λ, Λ], as in the frozen bounds. The sharp bounds add the two balance moments of
  their eq. (33): the total odds weight and the odds-weighted fitted quantile of RE78
  (`sharp.sharp_bounds`). The quantile model is an unweighted linear quantile regression of RE78
  on phi among the comparison men, at τ = 1/(1 + Λ) for ν⁻ and at τ = Λ/(1 + Λ) for ν⁺.
- Correction: their "Correction", *JASA* 119(548), 3188 (entry part (d)), read on 2026-12-31.
- Solver: HiGHS solves both the quantile LP and the sharp-bound LP with presolve off. When that
  first solve is not optimal, `sharp._highs` solves the LP once more with presolve on, and the
  run stops if that solve is not optimal either.
  Results are unchanged where the first solve is optimal.
  The run did not record whether any LP needed the retry.
- Replicates (D2): the frozen stratified replicates, unchanged: `bootstrap.stratified_bootstrap`,
  seed 20261209, 2,000 replicates, groups from `realdata.bootstrap_groups`. In each replicate
  the A2 model and both quantile models are refit on the drawn men. Replicates: 2,000 kept and 0 failed on R and 1,997 kept and 3 failed on R_psid, the same
  as the step files.
- Search: α = 0.05, bisection to 0.001, cap 96. The sharp Λ\* starts from the frozen
  Λ\*. The upper end of its bracket is the first grid Λ whose sharp CI_Λ holds 0, and past the
  grid a Λ that doubles from 3 up to 96. This bracket departs from plan G7, whose search
  starts at Λ = 1 (D6). The sharp Λ_b and both R8 bounds use the bracket of plan G7.
- Command: `uv run python scripts/nsw_sharp_bounds.py`, run from git HEAD `20ca59d093a1083e8219f822db9a48fccbab1394` (the script and this file are committed on top
  of it), with 14 worker processes for the sharp intervals.
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Outcome loads: `treated, cps` (R) and `treated, psid` (R_psid), purpose `post-G5 exploratory sharp bounds (R19)`. Each added one `granted` row to
  `reports/nsw/ACCESS_LOG.md`, shown below. The script checked both rows before it wrote this
  file.
- No control outcome was loaded. The control mean of each replicate is the `ybar_c` column of the
  stored step file. The point control mean ȳ_c is the value on record: \$4,871.65 on R (`benchmark.md:26`) and \$5,866.21 on R_psid (`psid.md:185`).
- Regions (SHA-256, *closed form*):
  - R (CPS-SSA-1): `region_cps.parquet` `ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8`, with 154 treated, 204 control and 3,979 comparison men.
  - R_psid (PSID-1): `region_psid.parquet` `cfb70c1b6f93af014ce5698d50413c26ffc8c69beda360761eeef00f58f086be`, with 64 treated, 69 control and 857 comparison men.
- Step files (SHA-256, *closed form*):
  - R: `boot_r_cps_step6.parquet` `96d06b979aa0c2ea7fb94ed6a11185e7f2d1b5f6b6219a2ebe6095ba37fb1fd1`
  - R_psid: `boot_r_psid.parquet` `c44b9a9f96f4500379a1862c453ad51182df082267400e44cf83e08e7c5db853`
- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`):
  - `nswre74_treated.txt` `e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3`
  - `nswre74_control.txt` `a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5`
  - `cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`
  - `psid_controls.txt` `73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc`
- Run time: 379 s on R and 50 s on R_psid from the outcome load on, 429 s in all.
- Units: the computation is in \$1,000s. The tables print 1982 dollars of RE78.

| time | samples | purpose | status | head |
|---|---|---|---|---|
| 2026-12-09T07:11:08+00:00 | treated, cps | post-G5 exploratory sharp bounds (R19) | granted | 20ca59d |
| 2026-12-09T07:17:27+00:00 | treated, psid | post-G5 exploratory sharp bounds (R19) | granted | 20ca59d |

Labels: ν⁻, ν⁺, CI_Λ, Λ\*, Λ_b and the R8 bound are *estimate*s, and *exploratory*. α, the seed,
the replicate count, the grid and the search rules are *assumption*s. Digests and group sizes are
*closed form*. Every number names its region: R for CPS-SSA-1 and R_psid for PSID-1. The two
regions are set side by side, never combined.

## Result (*exploratory*)

| region | sample | Λ\* frozen | Λ\* sharp | Λ_b frozen | Λ_b sharp | R8 bound frozen | R8 bound sharp |
|---|---|---|---|---|---|---|---|
| R | CPS-SSA-1 | 1.0752 | 1.0964 | 1.0225 | 1.0303 | 1.0000 | 1.0000 |
| R_psid | PSID-1 | 1.0000 | 1.0000 | 1.1738 | 1.2812 | 1.0000 | 1.0000 |

Λ\* is the smallest Λ at which CI_Λ, the 95% sensitivity interval on the A2 ATT, holds 0. Λ_b is the smallest Λ at which the point bounds on the A2 control mean hold ȳ_c, the retained control mean. "> 96" means that no Λ up to 96 does. Λ\* and Λ_b are bisected to 0.001. The sharp bounds lie inside the frozen ones at each Λ, so each sharp value is at least the frozen one, up to that tolerance.

The R8 bound is 1 on R and on R_psid under both the frozen and the sharp bounds (*exploratory*, D6). The R8 bound is the smallest Λ that the test of De Bartolomeis et al. does not reject (`lower_bound.md`). At Λ = 1 every weight factor is 1, so the sharp point bounds and the sharp test are the frozen ones, and the test accepts Λ = 1 on each region. So the trial cannot detect confounding at this sample size, on R or on R_psid. A bound of 1 is no evidence that A2 is unconfounded. The sharp Λ\* on R_psid is 1, as the frozen Λ\* is. Its sharp interval at Λ = 1 is the same under both and holds 0 (D6).

- R (CPS-SSA-1): the sharp Λ\* is 1.0964, and the frozen Λ\* is 1.0752. Bisection ran between the frozen Λ\* and 1.2500, the first Λ of the D6 bracket whose sharp CI_Λ holds 0. The sharp Λ_b is 1.0303, and the frozen Λ_b is 1.0225 (*exploratory*).
- R_psid (PSID-1): the sharp Λ\* is 1.0000, and the frozen Λ\* is 1.0000. The sharp CI_Λ at the frozen Λ\* holds 0. The sharp Λ_b is 1.2812, and the frozen Λ_b is 1.1738 (*exploratory*).

## What the sharp bounds guarantee here

- Dorn and Guo's sharpness and coverage results, their Theorems 3 and 4, need their Condition 2: a bounded conditional density of the outcome that is positive near both quantiles (`specs/nsw-refrences.md`, the Dorn and Guo entry, part (c)). RE78 has a point mass at zero, which breaks it. So here only the Λ = 1 equality and the nesting inside the frozen bounds are guaranteed. Both are algebraic: at Λ = 1 every weight factor is 1, and the sharp linear programs only add constraints to the frozen box. That the sharp bounds are sharp for RE78, and that the sharp CI_Λ covers the identified set, is not shown (*assumption*).
- The sharp CI_Λ need not be monotone in Λ. The quantile models are refit at a new τ for each Λ, in each replicate (D2), so the balance constraints change with Λ. So the sharp Λ\* comes from a bracket whose upper end holds 0 (D6), and the script checked 10 evenly spaced Λ below each sharp Λ\* and Λ_b (plan 6, Review Focus 5). A checked Λ that accepted would have stopped the run.
- Their correction, "Correction", *Journal of the American Statistical Association* 119(548), 3188 (entry part (d)), was read on 2026-12-31. It changes only the description of two simulation designs on page 2653, not the estimator, the quantile model or the tie rule. So nothing here changes.

## CI_Λ and the point bounds by Λ, frozen and sharp (*exploratory*)

*estimate*s, in dollars of RE78. ν⁻ and ν⁺ are the point bounds on the A2 control mean, from the full-group A2 odds of the comparison men. CI_Λ is the 95% interval on the A2 ATT over the kept replicates. "0 in CI_Λ" says whether CI_Λ holds 0. The frozen columns come from `sensitivity.msm_bounds` and `sensitivity.ci_lambda`, the sharp columns from `sharp.sharp_point_bounds` and `sharp.sharp_ci_lambda`.

### R (CPS-SSA-1, *exploratory*)

| Λ | ν⁻ frozen | ν⁻ sharp | ν⁺ frozen | ν⁺ sharp | CI_Λ low frozen | CI_Λ low sharp | CI_Λ high frozen | CI_Λ high sharp | 0 in CI_Λ frozen | 0 in CI_Λ sharp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4,983.53 | 4,983.53 | 4,983.53 | 4,983.53 | 370.92 | 370.92 | 3,552.70 | 3,552.70 | no | no |
| 1.25 | 3,917.68 | 4,177.17 | 6,161.29 | 5,879.12 | -813.12 | -557.94 | 4,591.19 | 4,338.02 | yes | yes |
| 1.5 | 3,158.33 | 3,582.57 | 7,179.82 | 6,678.11 | -1,873.00 | -1,465.80 | 5,302.97 | 4,897.93 | yes | yes |
| 2 | 2,161.29 | 2,768.69 | 8,934.67 | 8,037.35 | -3,647.49 | -3,010.82 | 6,231.83 | 5,646.03 | yes | yes |
| 3 | 1,178.36 | 1,887.14 | 11,535.00 | 10,146.79 | -6,208.87 | -5,210.27 | 7,132.78 | 6,487.91 | yes | yes |

### R_psid (PSID-1, *exploratory*)

| Λ | ν⁻ frozen | ν⁻ sharp | ν⁺ frozen | ν⁺ sharp | CI_Λ low frozen | CI_Λ low sharp | CI_Λ high frozen | CI_Λ high sharp | 0 in CI_Λ frozen | 0 in CI_Λ sharp |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 6,842.29 | 6,842.29 | 6,842.29 | 6,842.29 | -3,248.31 | -3,248.31 | 1,390.55 | 1,390.55 | yes | yes |
| 1.25 | 5,503.95 | 5,956.87 | 8,346.49 | 7,844.79 | -4,972.42 | -4,415.25 | 2,467.50 | 2,062.27 | yes | yes |
| 1.5 | 4,553.90 | 5,289.28 | 9,688.39 | 8,746.47 | -6,520.62 | -5,501.58 | 3,293.32 | 2,610.74 | yes | yes |
| 2 | 3,309.14 | 4,259.72 | 11,960.87 | 10,272.99 | -8,962.62 | -7,271.50 | 4,438.94 | 3,479.53 | yes | yes |
| 3 | 1,980.62 | 2,934.31 | 15,276.83 | 12,817.47 | -13,137.62 | -9,812.62 | 5,721.01 | 4,698.04 | yes | yes |

## Checks before writing (plan 6, Task 6 Step 4)

All six asserts passed before this file was written. A failure would have stopped the run before any write. Before the first load, the script also checked that the R19 row of `reports/nsw/DEVIATIONS.md`, dated 2026-12-09, is committed at HEAD. After each load it checked that the outcomes are present for the treated and comparison men and absent for the controls.

| assert | what | R | R_psid |
|---|---|---|---|
| 1 | The replicates reproduce the stored `att_A2` within 1e-10 (\$1,000s), with the same failed replicates (0 on R, 3 on R_psid). | 2,000 kept and 0 failed, the replicates of the step file with `fail_A2` = 0; largest gap from the stored `att_A2` 6.8e-14 thousands of dollars (limit 1e-10) | 1,997 kept and 3 failed, the replicates of the step file with `fail_A2` = 0; largest gap from the stored `att_A2` 5e-14 thousands of dollars (limit 1e-10) |
| 2 | The recomputed frozen CI_Λ, Λ\* and Λ_b equal the printed values at their printed digits. | CI_Λ at the 5 grid Λ as printed (`sensitivity.md:25` to `sensitivity.md:29`), largest gap 0.0035 dollars; Λ\* 1.0752 (`sensitivity.md:35`); Λ_b 1.0225 (`sensitivity.md:91`) | CI_Λ at the 5 grid Λ as printed (`psid.md:288` to `psid.md:292`), largest gap 0.02 dollars; Λ\* 1.0000 (`psid.md:300`); Λ_b 1.1738 (`psid.md:302`) |
| 3 | At Λ = 1 the sharp point bounds and CI_Λ equal the frozen ones exactly. At each larger grid Λ they lie inside the frozen ones. | at Λ = 1 the sharp point bounds and CI_Λ equal the frozen ones exactly; at Λ = 1.25, 1.5, 2, 3 they lie inside the frozen ones | at Λ = 1 the sharp point bounds and CI_Λ equal the frozen ones exactly; at Λ = 1.25, 1.5, 2, 3 they lie inside the frozen ones |
| 4 | At Λ = 1 the sharp test equals the frozen test, which accepts, so the R8 bound is 1 under both (D6). | at Λ = 1 the sharp test equals the frozen one: T⁻ = 0.1880, T⁺ = -0.1880, so it accepts; the R8 bound is 1.0000 frozen and 1.0000 sharp | at Λ = 1 the sharp test equals the frozen one: T⁻ = 0.7694, T⁺ = -0.7694, so it accepts; the R8 bound is 1.0000 frozen and 1.0000 sharp |
| 5 | The sharp Λ\* is 1 where the frozen Λ\* is 1 (D6). The sharp CI_Λ excludes 0 at 10 evenly spaced Λ below the sharp Λ\*, and the sharp point bounds exclude ȳ_c at 10 below the sharp Λ_b. | sharp Λ\* 1.0964 from the frozen Λ\* 1.0752, bracket upper end 1.2500; 10 Λ from 1.0752 to 1.0954 checked, none holds 0. sharp Λ_b 1.0303; 10 Λ from 1.0000 to 1.0293 checked, none brackets ȳ_c | sharp Λ\* 1.0000 from the frozen Λ\* 1.0000, bracket upper end none, as the frozen Λ\* holds 0; no Λ lies below it by more than the tolerance, so none was checked, none holds 0. sharp Λ_b 1.2812; 10 Λ from 1.0000 to 1.2803 checked, none brackets ȳ_c |
| 6 | The access log gained exactly the two `granted` rows of the run, in load order, and no existing byte changed. Every processed parquet has the same SHA-256 after the run. | 2 `granted` rows added, in load order; the old log is a byte prefix of the new. all 8 parquet files in `data/processed/nsw/` have the same SHA-256 after the run. | 2 `granted` rows added, in load order; the old log is a byte prefix of the new. all 8 parquet files in `data/processed/nsw/` have the same SHA-256 after the run. |
