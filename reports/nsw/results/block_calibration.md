# Block calibration of Λ on R and R_psid (after G5, *exploratory*)

Written by `scripts/nsw_block_calibration.py` on 2026-12-09 (UTC). This analysis ran after Lowell
signed off G5. It is logged in `reports/nsw/DEVIATIONS.md` ("After G5"), the row dated
2026-12-09, which was committed before the run. It reads covariates only: no outcome was loaded,
and `reports/nsw/ACCESS_LOG.md` is unchanged. Every number in it is *exploratory*. It changes no
frozen value, verdict, region file or earlier results file, and no number here gets a verdict. It
is requirement 20 of `specs/completed/nsw-benchmark.md`.

- Method (plan 6, D3): for each block, the A2 logistic model of treated against comparison men is
  refit on phi without the block's terms. For each retained comparison man, r_j is his A2 odds on
  the full phi over his A2 odds on the reduced phi (`block_calibration.block_ratios`, which calls
  `sensitivity.calibration_ratios`). The `re75` block leaves out `re75`, `re75_2` and `u75`, so
  its r_j is the frozen calibration ratio.
- Blocks (D3), one per source covariate: `age` (`age`, `age2`), `educ` (`educ`, `educ2`), `black`, `hisp`, `married`, `nodegree`, `re74` (`re74`, `re74_2`, `u74`), `re75` (`re75`, `re75_2`, `u75`).
- Columns (D3): the frozen uncentered summary of r. `q05` to `q95` are the quantiles 0.05, 0.25,
  0.5, 0.75 and 0.95, by NumPy's linear rule, and `mean` is the mean of r. `share_<Λ>` is the
  share of r in [1/Λ, Λ] at each grid Λ. The added column `spread_centered` is the median over
  the comparison men of max(r/g, g/r), with g the geometric mean of r. It is 1 when r is
  constant, and never below 1. The last two columns give the share of r in [1/Λ\*, Λ\*] at the
  frozen and at the sharp Λ\*.
- Λ\* on record (*estimate*s, read by the script at these lines): R: frozen 1.0752 (`sensitivity.md:35`), sharp 1.0964 (`sharp_bounds.md:66`); R_psid: frozen 1.0000 (`psid.md:300`), sharp 1.0000 (`sharp_bounds.md:67`). The shares at Λ\*
  use these printed values.
- Failed fits: a reduced fit that raises one of `sampledef.FAILURES` gives a row marked failed,
  with its reason, and that block gets no comparison. Rows marked failed: none.
- Calibration by leaving covariates out: the idea comes from Masten, Poirier and Zhang (2024),
  *Journal of Business & Economic Statistics* 42(1), 1–13 (`specs/nsw-refrences.md`, the Masten,
  Poirier and Zhang entry). R20 adapts it in three ways. It leaves out blocks of covariates, not
  single covariates. It measures the shift on the odds scale of the marginal sensitivity model,
  not on the probability scale of c-dependence. It works on the project's regions, not on the
  paper's PSID-1 subsample. No value or conclusion of the paper is used here.
- Command: `uv run python scripts/nsw_block_calibration.py`, run from git HEAD `e0a14b749911ee41cf465527615284e7b97c54ca` (the script and this file are committed on top
  of it).
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Outcomes: none loaded. During the computation the script refused `nsw.load_outcomes`,
  `nsw.log_access` and `region_frames.read_lalonde_outcomes`, and none was called.
  `reports/nsw/ACCESS_LOG.md` has the SHA-256 `b390ad528a9bb52584cae7d9947f5089242a6017768b19c51d8be4b45204e7e0` before and after the run.
- Regions (SHA-256, *closed form*):
  - R (CPS-SSA-1): `region_cps.parquet` `ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8`, with 154 treated, 204 control and 3,979 comparison men.
  - R_psid (PSID-1): `region_psid.parquet` `cfb70c1b6f93af014ce5698d50413c26ffc8c69beda360761eeef00f58f086be`, with 64 treated, 69 control and 857 comparison men.
- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS` by
  `region_frames.covariate_frame`, which reads the covariate columns only):
  - `nswre74_treated.txt` `e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3`
  - `nswre74_control.txt` `a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5`
  - `cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`
  - `psid_controls.txt` `73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc`
- Units: r_j, its quantiles, its mean and `spread_centered` are ratios of odds, with no unit. The
  shares are fractions of the retained comparison men. The file prints no dollar amount.
- Run time: 0 s on R and 0 s on R_psid, 0 s in all.

Labels: r_j, its summary, `spread_centered` and the shares are *estimate*s, and *exploratory*. The
Λ\* values are *estimate*s on record. The blocks, the grid and the quantile levels are
*assumption*s (D3, spec §9). Digests and group sizes are *closed form*. Every number names its
region: R for CPS-SSA-1 and R_psid for PSID-1. The two regions are set side by side, never
combined.

## R (CPS-SSA-1, *exploratory*)

*estimate*s, *exploratory*, on R (CPS-SSA-1), over the 3,979 retained comparison men. The frozen Λ\* is 1.0752 (`sensitivity.md:35`), and the sharp Λ\* is 1.0964 (`sharp_bounds.md:66`). The `re75` row is the frozen calibration (`sensitivity.md:45` to `sensitivity.md:65`), reproduced at the printed digits.

| block | terms left out | q05 | q25 | q50 | q75 | q95 | mean | share_1 | share_1.25 | share_1.5 | share_2 | share_3 | spread_centered | share at Λ\* frozen | share at Λ\* sharp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `age` | `age`, `age2` | 0.15252 | 0.586131 | 0.853681 | 1.49778 | 2.83153 | 1.13626 | 0 | 0.216637 | 0.408394 | 0.707967 | 0.880875 | 1.54983 | 0.0673536 | 0.084192 |
| `educ` | `educ`, `educ2` | 0.325954 | 0.876395 | 1.06613 | 1.26852 | 1.52233 | 1.04651 | 0 | 0.578789 | 0.83237 | 0.930887 | 0.948982 | 1.2398 | 0.213119 | 0.252325 |
| `black` | `black` | 0.102567 | 0.147197 | 0.189572 | 1.32164 | 5.43864 | 1.18493 | 0 | 0.0824328 | 0.135461 | 0.183715 | 0.247298 | 2.93416 | 0.0261372 | 0.030661 |
| `hisp` | `hisp` | 0.669735 | 0.704157 | 0.731937 | 0.99833 | 3.16189 | 1.13883 | 0 | 0.263383 | 0.804976 | 0.844433 | 0.900226 | 1.34939 | 0.226439 | 0.241518 |
| `married` | `married` | 0.400869 | 0.605605 | 1.04881 | 1.34683 | 2.26329 | 1.10693 | 0 | 0.337522 | 0.486303 | 0.77708 | 0.97914 | 1.51781 | 0.156069 | 0.173159 |
| `nodegree` | `nodegree` | 0.78114 | 0.839674 | 0.987684 | 1.1561 | 1.33533 | 1.03472 | 0 | 0.804222 | 0.96381 | 0.982659 | 1 | 1.1777 | 0.221664 | 0.312893 |
| `re74` | `re74`, `re74_2`, `u74` | 0.377921 | 0.628159 | 0.850539 | 1.26804 | 2.39388 | 1.04818 | 0 | 0.288515 | 0.553154 | 0.797939 | 0.94848 | 1.41588 | 0.0663483 | 0.0826841 |
| `re75` | `re75`, `re75_2`, `u75` | 0.146056 | 0.63914 | 0.980479 | 1.14369 | 2.59578 | 1.1868 | 0 | 0.473486 | 0.608193 | 0.742649 | 0.85147 | 1.35541 | 0.207841 | 0.246796 |

## R_psid (PSID-1, *exploratory*)

*estimate*s, *exploratory*, on R_psid (PSID-1), over the 857 retained comparison men. The frozen Λ\* is 1.0000 (`psid.md:300`), and the sharp Λ\* is 1.0000 (`sharp_bounds.md:67`). On R_psid the frozen and the sharp Λ\* are 1, so [1/Λ\*, Λ\*] is the single point 1, and the share at Λ\* is the share of the comparison men whose r_j equals 1 exactly, as in `share_1`. The `re75` row is the frozen calibration (`psid.md:307` to `psid.md:316`), reproduced at the printed digits.

| block | terms left out | q05 | q25 | q50 | q75 | q95 | mean | share_1 | share_1.25 | share_1.5 | share_2 | share_3 | spread_centered | share at Λ\* frozen | share at Λ\* sharp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `age` | `age`, `age2` | 0.312056 | 0.823057 | 1.01273 | 1.22366 | 1.70632 | 1.02522 | 0 | 0.536756 | 0.747958 | 0.876313 | 0.946324 | 1.23232 | 0 | 0 |
| `educ` | `educ`, `educ2` | 0.30563 | 0.845799 | 1.10209 | 1.23687 | 1.51364 | 1.03964 | 0 | 0.549592 | 0.835473 | 0.926488 | 0.947491 | 1.24902 | 0 | 0 |
| `black` | `black` | 0.289241 | 0.562105 | 1.18555 | 1.50258 | 2.03158 | 1.11371 | 0 | 0.208868 | 0.441074 | 0.722287 | 0.891482 | 1.6135 | 0 | 0 |
| `hisp` | `hisp` | 0.683014 | 0.806122 | 0.94092 | 1.00731 | 3.4331 | 1.07704 | 0 | 0.703617 | 0.897316 | 0.934656 | 0.938156 | 1.09208 | 0 | 0 |
| `married` | `married` | 0.49665 | 0.65412 | 0.84352 | 1.51616 | 2.90674 | 1.16864 | 0 | 0.269545 | 0.473746 | 0.787631 | 0.95916 | 1.51523 | 0 | 0 |
| `nodegree` | `nodegree` | 0.736346 | 0.854524 | 1.02644 | 1.18716 | 1.22278 | 1.01106 | 0 | 0.831972 | 0.97783 | 1 | 1 | 1.18627 | 0 | 0 |
| `re74` | `re74`, `re74_2`, `u74` | 0.402045 | 0.728242 | 0.916481 | 1.1003 | 2.76788 | 1.11133 | 0 | 0.505251 | 0.707118 | 0.86231 | 0.912485 | 1.22707 | 0 | 0 |
| `re75` | `re75`, `re75_2`, `u75` | 0.136173 | 0.313724 | 0.75306 | 1.1669 | 3.72239 | 1.15149 | 0 | 0.26021 | 0.367561 | 0.493582 | 0.66161 | 1.87651 | 0 | 0 |

## Reading (*exploratory*)

Requirement 20 reads Λ\* against the spreads. For each region and block, the reading says whether the frozen and the sharp Λ\* lie below the block's `spread_centered`. `spread_centered` is the median over the comparison men of the factor by which r_j lies above or below g, the geometric mean of r. So Λ\* lies below it when that median factor is larger than Λ\*. The reading makes no other comparison and sets no threshold. Like the frozen calibration, it is informal: an unmeasured factor need not relate to the covariates as a block does (*assumption*).

Λ also absorbs misspecification of the logistic odds model, so a Λ\* near 1 means fragile to any departure, not to confounding alone (requirement 9, `specs/completed/nsw-benchmark.md:45`).

- R (CPS-SSA-1), `age`: `spread_centered` is 1.54983. The frozen Λ\* (1.0752) lies below it. The sharp Λ\* (1.0964) lies below it.
- R (CPS-SSA-1), `educ`: `spread_centered` is 1.2398. The frozen Λ\* (1.0752) lies below it. The sharp Λ\* (1.0964) lies below it.
- R (CPS-SSA-1), `black`: `spread_centered` is 2.93416. The frozen Λ\* (1.0752) lies below it. The sharp Λ\* (1.0964) lies below it.
- R (CPS-SSA-1), `hisp`: `spread_centered` is 1.34939. The frozen Λ\* (1.0752) lies below it. The sharp Λ\* (1.0964) lies below it.
- R (CPS-SSA-1), `married`: `spread_centered` is 1.51781. The frozen Λ\* (1.0752) lies below it. The sharp Λ\* (1.0964) lies below it.
- R (CPS-SSA-1), `nodegree`: `spread_centered` is 1.1777. The frozen Λ\* (1.0752) lies below it. The sharp Λ\* (1.0964) lies below it.
- R (CPS-SSA-1), `re74`: `spread_centered` is 1.41588. The frozen Λ\* (1.0752) lies below it. The sharp Λ\* (1.0964) lies below it.
- R (CPS-SSA-1), `re75`: `spread_centered` is 1.35541. The frozen Λ\* (1.0752) lies below it. The sharp Λ\* (1.0964) lies below it.
- R_psid (PSID-1), `age`: `spread_centered` is 1.23232. The frozen Λ\* (1.0000) lies below it. The sharp Λ\* (1.0000) lies below it.
- R_psid (PSID-1), `educ`: `spread_centered` is 1.24902. The frozen Λ\* (1.0000) lies below it. The sharp Λ\* (1.0000) lies below it.
- R_psid (PSID-1), `black`: `spread_centered` is 1.6135. The frozen Λ\* (1.0000) lies below it. The sharp Λ\* (1.0000) lies below it.
- R_psid (PSID-1), `hisp`: `spread_centered` is 1.09208. The frozen Λ\* (1.0000) lies below it. The sharp Λ\* (1.0000) lies below it.
- R_psid (PSID-1), `married`: `spread_centered` is 1.51523. The frozen Λ\* (1.0000) lies below it. The sharp Λ\* (1.0000) lies below it.
- R_psid (PSID-1), `nodegree`: `spread_centered` is 1.18627. The frozen Λ\* (1.0000) lies below it. The sharp Λ\* (1.0000) lies below it.
- R_psid (PSID-1), `re74`: `spread_centered` is 1.22707. The frozen Λ\* (1.0000) lies below it. The sharp Λ\* (1.0000) lies below it.
- R_psid (PSID-1), `re75`: `spread_centered` is 1.87651. The frozen Λ\* (1.0000) lies below it. The sharp Λ\* (1.0000) lies below it.

## Checks before writing (plan 6, Task 7 Step 5)

All four checks passed before this file was written. A failed check would have stopped the run before any write. Check 1, before any covariate was read: the R20 row of `reports/nsw/DEVIATIONS.md`, dated 2026-12-09, is committed at HEAD (read with `git show`), and the working file equals HEAD. Checks 2 to 4:

| check | what | R | R_psid |
|---|---|---|---|
| 2 | The `re75` row reproduces the frozen calibration at the printed digits. | the 11 values on record equal the `re75` row at their printed digits: q05 0.146056 (`sensitivity.md:49`), q25 0.63914 (`sensitivity.md:50`), q50 0.980479 (`sensitivity.md:51`), q75 1.14369 (`sensitivity.md:52`), q95 2.59578 (`sensitivity.md:53`), mean 1.187 (`sensitivity.md:45`), share_1 0 (`sensitivity.md:61`), share_1.25 0.473486 (`sensitivity.md:62`), share_1.5 0.608193 (`sensitivity.md:63`), share_2 0.742649 (`sensitivity.md:64`), share_3 0.85147 (`sensitivity.md:65`) | the 10 values on record equal the `re75` row at their printed digits: q05 0.136173 (`psid.md:307`), q25 0.313724 (`psid.md:308`), q50 0.75306 (`psid.md:309`), q75 1.1669 (`psid.md:310`), q95 3.72239 (`psid.md:311`), share_1 0 (`psid.md:312`), share_1.25 0.26021 (`psid.md:313`), share_1.5 0.367561 (`psid.md:314`), share_2 0.493582 (`psid.md:315`), share_3 0.66161 (`psid.md:316`) |
| 3 | No outcome route was called. | `nsw_causal.nsw.load_outcomes`, `nsw_causal.nsw.log_access`, `nsw_causal.region_frames.read_lalonde_outcomes`: refused during the computation, and none was called | `nsw_causal.nsw.load_outcomes`, `nsw_causal.nsw.log_access`, `nsw_causal.region_frames.read_lalonde_outcomes`: refused during the computation, and none was called |
| 4 | `reports/nsw/ACCESS_LOG.md` is unchanged, byte for byte. | SHA-256 `b390ad528a9bb52584cae7d9947f5089242a6017768b19c51d8be4b45204e7e0` before and after the run; no row added | SHA-256 `b390ad528a9bb52584cae7d9947f5089242a6017768b19c51d8be4b45204e7e0` before and after the run; no row added |
