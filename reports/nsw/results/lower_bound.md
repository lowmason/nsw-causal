# Lower bound on confounding strength, on R and R_psid (after G5, *exploratory*)

Written by `scripts/nsw_lower_bound.py` on 2026-12-07. This analysis ran after
Lowell signed off G5. It is logged in `DEVIATIONS.md` ("After G5"), and every number in it is
*exploratory*. It changes no frozen verdict, region file or results file. It is requirement 8 of
`specs/completed/nsw-benchmark.md`: the lower bound of De Bartolomeis, Abad, Donhauser and Yang
(2024), PMLR version, for arm A2, beside Λ\* and Λ_b.

- Command: `uv run python scripts/nsw_lower_bound.py`, run from git HEAD `673481e` (the script and this file are committed on top
  of it).
- Outcome loads: `treated, cps`, purpose `After G5 R8 lower bound cps` and `treated, psid`, purpose `After G5 R8 lower bound psid`. Each added one `granted` row to `reports/nsw/ACCESS_LOG.md`. The script
  checked both rows before it wrote this file.
- No control outcome was loaded. The control mean of each replicate is the `ybar_c` column of the
  stored step file. The point control mean is the value that `benchmark.md` and `psid.md` print.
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
- Replicates: 2,000 stratified replicates, seed 20261209, groups `treated`, `control` and
  `comparison` (freeze §6.2). A2 is refitted on phi in each (`sensitivity.collect_replicates`,
  plan 4 D3). The controls are drawn but their outcomes are not read. Kept: 2,000 on R (0 failed A2 refits) and 1,997 on R_psid (3 failed A2 refits), the same
  replicates as the step files.
- Test: α = 0.05, so z_α/2 = -1.96. Bracketing rule of plan G7: 1 if Λ = 1 is accepted,
  otherwise an upper bracket from 3 that doubles up to 96, then bisection to 0.001.
- Packages: numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Run time: 16 s on R and 7 s on R_psid for the A2 refits, 27 s in all.
- Units: the computation is in \$1,000s. The tables print 1982 dollars of RE78.

Labels: b̂, the bias bounds, the SDs, the statistics T, the lower bound and the overlap counts are
*estimate*s, and *exploratory*. α, the seed, the replicate count and the bracketing rule are
*assumption*s. Λ\* and Λ_b are copied from the record, where they are *estimate*s. Digests and
group sizes are *closed form*. Every number names its region: R for CPS-SSA-1 and R_psid for
PSID-1. The two regions are set side by side, never combined.

## Result (*exploratory*)

- R (CPS-SSA-1): the lower bound is 1. **At this sample size the trial cannot detect confounding on R.** The test accepts Λ = 1, which is no confounding. At Λ = 1 it rejects only when |b̂| / sd exceeds 1.96, that is, for a bias larger than about \$1,167 on R. Here |b̂| / sd = 0.1880. A bound of 1 does not show that A2 is unconfounded.
- R_psid (PSID-1): the lower bound is 1. **At this sample size the trial cannot detect confounding on R_psid.** The test accepts Λ = 1, which is no confounding. At Λ = 1 it rejects only when |b̂| / sd exceeds 1.96, that is, for a bias larger than about \$2,486 on R_psid. Here |b̂| / sd = 0.7694. A bound of 1 does not show that A2 is unconfounded.

| region | sample | b̂ at Λ = 1, dollars | sd at Λ = 1, dollars | \|b̂\| / sd | lower bound | Λ\* on record | Λ_b on record |
|---|---|---|---|---|---|---|---|
| R | CPS-SSA-1 | -111.876 | 595.212 | 0.1880 | 1.0000 | 1.0752 (`sensitivity.md:35`) | 1.0225 (`sensitivity.md:91`) |
| R_psid | PSID-1 | -976.082 | 1268.57 | 0.7694 | 1.0000 | 1.0000 (`psid.md:300`) | 1.1738 (`psid.md:302`) |

b̂ is the A2 bias on the region, the ATT minus the benchmark. At Λ = 1 it is the retained control mean minus the A2 control mean (memo D3). sd is its joint-replicate SD (D2). ȳ_c enters as the record prints it, to the cent, so b̂ can differ from the recorded b_A2 (-111.874 dollars on R, -976.08 dollars on R_psid) by up to 0.0055 dollars. Here it differs by 0.002 dollars on R and 0.0018 dollars on R_psid.

Λ\* and Λ_b are copied from the record, not recomputed. Λ_b uses point bounds with no sampling error. The lower bound adds the sampling error of b̂, so it can lie below Λ_b. It does on R and R_psid.

The paper flags a study as confounded when the bound exceeds Γ̂_CT, the smallest Γ at which the sensitivity interval contains zero (Section 5, equation (5) in PMLR). Λ\* is the analogue here. The bound does not exceed Λ\* on either region, so the flag is off on both.

## The test (plan 4, D2)

The bias is b = ATT − benchmark. The treated mean cancels, so b = ȳ_c − ν, the retained control
mean minus the A2 control mean (memo D3). At Λ the bias bounds are b⁻ = ȳ_c − ν⁺(Λ) and
b⁺ = ȳ_c − ν⁻(Λ). Here ν⁻ and ν⁺ are the MSM bounds on the A2 control mean from the full-group A2
odds on phi (`sensitivity.msm_bounds`). In each kept replicate, b⁻_b = ȳ_c,b − ν⁺_b and
b⁺_b = ȳ_c,b − ν⁻_b, with ȳ_c,b from the step file. sd⁻ and sd⁺ are their SDs (ddof 1).
T⁺ = b⁺ / sd⁺ and T⁻ = −b⁻ / sd⁻. The test rejects H0(Λ) when min(T⁺, T⁻) < z_α/2 = -1.96
(Algorithm 1, step 5, PMLR). The bound is the smallest Λ that the test does not reject (equation
(3) in PMLR). At Λ = 1, T⁺ = −T⁻ = b̂ / sd, so the bound is 1 exactly when |b̂| / sd ≤ 1.96: the
standardized difference of R6 (`second_readings.md`).

The paper searches a grid upward from Γ = 1 with the bootstrap bags fixed across Γ (footnote 3
in PMLR). Here the replicates are fixed across Λ too. The bracketing rule finds the first
acceptance when the test is monotone in Λ, and assert 5 checks that on the grid.

## Bias bounds and the test by Λ (*exploratory*)

*estimate*s, in dollars of RE78. `reject` says whether the test rejects H0(Λ) at α = 0.05.

### R (CPS-SSA-1)

| Λ | b⁻, dollars | b⁺, dollars | sd⁻, dollars | sd⁺, dollars | T⁻ | T⁺ | reject |
|---|---|---|---|---|---|---|---|
| 1 | -111.876 | -111.876 | 595.212 | 595.212 | 0.1880 | -0.1880 | no |
| 1.25 | -1289.64 | 953.97 | 627.366 | 554.442 | 2.0556 | 1.7206 | no |
| 1.5 | -2308.17 | 1713.32 | 653.98 | 519.38 | 3.5294 | 3.2988 | no |
| 2 | -4063.02 | 2710.36 | 707.509 | 472.308 | 5.7427 | 5.7385 | no |
| 3 | -6663.35 | 3693.29 | 722.158 | 420.234 | 9.2270 | 8.7886 | no |

### R_psid (PSID-1)

| Λ | b⁻, dollars | b⁺, dollars | sd⁻, dollars | sd⁺, dollars | T⁻ | T⁺ | reject |
|---|---|---|---|---|---|---|---|
| 1 | -976.082 | -976.082 | 1268.57 | 1268.57 | 0.7694 | -0.7694 | no |
| 1.25 | -2480.28 | 362.265 | 1397.69 | 1140.93 | 1.7745 | 0.3175 | no |
| 1.5 | -3822.18 | 1312.31 | 1505.3 | 1042.78 | 2.5392 | 1.2585 | no |
| 2 | -6094.66 | 2557.07 | 1666.89 | 918.695 | 3.6563 | 2.7834 | no |
| 3 | -9410.62 | 3885.59 | 1960.17 | 817.136 | 4.8009 | 4.7551 | no |

## Overlap of the treated men by comparison men (plan 4, D6; diagnostic, *estimate*)

The MSM bounds are finite without extrapolation only where comparison men cover the treated men's covariates (memo D1, condition (P)). `lower_bound.support_inclusion` checks this on covariates only, before the outcome load. It is a diagnostic and does not stop the run. A sample minimum, maximum or empty pattern is an *estimate* of a population support. The counts below are treated men in a binary pattern with no comparison man, or outside a comparison range of a continuous covariate.

| region | treated men | outside comparison support | in a pattern with no comparison man | outside a comparison range |
|---|---|---|---|---|
| R | 154 | 2 | 0 | `re74` 2 |
| R_psid | 64 | 3 | 2 | `age` 1 |

### R (CPS-SSA-1)

- `re74`: 2 treated men outside the comparison range [\$0.00, \$25,862.32]. The treated range is [\$0.00, \$35,040.07].

Binary patterns of the treated men (`support_inclusion`, *estimate*):

| black | hisp | married | nodegree | u74 | u75 | treated men | comparison men | covered |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 2 | 429 | yes |
| 0 | 0 | 0 | 0 | 1 | 0 | 1 | 135 | yes |
| 0 | 0 | 0 | 0 | 1 | 1 | 4 | 172 | yes |
| 0 | 0 | 0 | 1 | 0 | 0 | 1 | 446 | yes |
| 0 | 0 | 0 | 1 | 1 | 0 | 2 | 164 | yes |
| 0 | 0 | 0 | 1 | 1 | 1 | 5 | 213 | yes |
| 0 | 0 | 1 | 0 | 0 | 0 | 1 | 29 | yes |
| 0 | 0 | 1 | 0 | 1 | 1 | 1 | 198 | yes |
| 0 | 0 | 1 | 1 | 1 | 0 | 1 | 29 | yes |
| 0 | 1 | 0 | 0 | 0 | 0 | 1 | 90 | yes |
| 0 | 1 | 0 | 1 | 0 | 0 | 2 | 94 | yes |
| 0 | 1 | 0 | 1 | 1 | 0 | 1 | 30 | yes |
| 0 | 1 | 0 | 1 | 1 | 1 | 4 | 21 | yes |
| 0 | 1 | 1 | 0 | 0 | 0 | 1 | 64 | yes |
| 0 | 1 | 1 | 1 | 0 | 0 | 1 | 205 | yes |
| 0 | 1 | 1 | 1 | 1 | 1 | 1 | 16 | yes |
| 1 | 0 | 0 | 0 | 0 | 0 | 11 | 174 | yes |
| 1 | 0 | 0 | 0 | 1 | 0 | 2 | 13 | yes |
| 1 | 0 | 0 | 0 | 1 | 1 | 24 | 23 | yes |
| 1 | 0 | 0 | 1 | 0 | 0 | 22 | 137 | yes |
| 1 | 0 | 0 | 1 | 0 | 1 | 1 | 12 | yes |
| 1 | 0 | 0 | 1 | 1 | 0 | 10 | 25 | yes |
| 1 | 0 | 0 | 1 | 1 | 1 | 26 | 35 | yes |
| 1 | 0 | 1 | 0 | 0 | 0 | 4 | 279 | yes |
| 1 | 0 | 1 | 0 | 1 | 1 | 2 | 40 | yes |
| 1 | 0 | 1 | 1 | 0 | 0 | 6 | 234 | yes |
| 1 | 0 | 1 | 1 | 0 | 1 | 1 | 10 | yes |
| 1 | 0 | 1 | 1 | 1 | 0 | 5 | 4 | yes |
| 1 | 0 | 1 | 1 | 1 | 1 | 11 | 17 | yes |

Ranges of the continuous covariates (dollars for `re74` and `re75`, *estimate*):

| covariate | treated min | treated max | comparison min | comparison max | inside |
|---|---|---|---|---|---|
| `age` | 17 | 48 | 16 | 55 | yes |
| `educ` | 4 | 16 | 0 | 18 | yes |
| `re74` | \$0.00 | \$35,040.07 | \$0.00 | \$25,862.32 | no |
| `re75` | \$0.00 | \$25,142.24 | \$0.00 | \$25,243.55 | yes |

### R_psid (PSID-1)

- Pattern (0, 0, 0, 1, 1, 0) of (black, hisp, married, nodegree, u74, u75): 1 treated man, no comparison man.
- Pattern (1, 0, 1, 1, 1, 0) of (black, hisp, married, nodegree, u74, u75): 1 treated man, no comparison man.
- `age`: 1 treated man outside the comparison range [18, 55]. The treated range is [17, 48].

Binary patterns of the treated men (`support_inclusion`, *estimate*):

| black | hisp | married | nodegree | u74 | u75 | treated men | comparison men | covered |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 0 | 0 | 2 | 76 | yes |
| 0 | 0 | 0 | 0 | 1 | 0 | 1 | 6 | yes |
| 0 | 0 | 0 | 0 | 1 | 1 | 4 | 8 | yes |
| 0 | 0 | 0 | 1 | 0 | 0 | 1 | 20 | yes |
| 0 | 0 | 0 | 1 | 1 | 0 | 1 | 0 | no |
| 0 | 0 | 0 | 1 | 1 | 1 | 2 | 2 | yes |
| 0 | 0 | 1 | 0 | 0 | 0 | 1 | 12 | yes |
| 0 | 0 | 1 | 0 | 1 | 1 | 1 | 51 | yes |
| 0 | 0 | 1 | 1 | 1 | 0 | 1 | 5 | yes |
| 0 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | yes |
| 0 | 1 | 0 | 1 | 0 | 0 | 1 | 2 | yes |
| 0 | 1 | 1 | 0 | 0 | 0 | 1 | 25 | yes |
| 0 | 1 | 1 | 1 | 0 | 0 | 1 | 15 | yes |
| 0 | 1 | 1 | 1 | 1 | 1 | 1 | 4 | yes |
| 1 | 0 | 0 | 0 | 0 | 0 | 11 | 54 | yes |
| 1 | 0 | 0 | 0 | 1 | 1 | 3 | 2 | yes |
| 1 | 0 | 0 | 1 | 0 | 0 | 11 | 61 | yes |
| 1 | 0 | 0 | 1 | 0 | 1 | 1 | 3 | yes |
| 1 | 0 | 0 | 1 | 1 | 1 | 1 | 7 | yes |
| 1 | 0 | 1 | 0 | 0 | 0 | 4 | 171 | yes |
| 1 | 0 | 1 | 0 | 1 | 1 | 2 | 5 | yes |
| 1 | 0 | 1 | 1 | 0 | 0 | 6 | 162 | yes |
| 1 | 0 | 1 | 1 | 0 | 1 | 1 | 12 | yes |
| 1 | 0 | 1 | 1 | 1 | 0 | 1 | 0 | no |
| 1 | 0 | 1 | 1 | 1 | 1 | 4 | 17 | yes |

Ranges of the continuous covariates (dollars for `re74` and `re75`, *estimate*):

| covariate | treated min | treated max | comparison min | comparison max | inside |
|---|---|---|---|---|---|
| `age` | 17 | 48 | 18 | 55 | no |
| `educ` | 4 | 16 | 2 | 17 | yes |
| `re74` | \$0.00 | \$35,040.07 | \$0.00 | \$50,940.94 | yes |
| `re75` | \$0.00 | \$25,142.24 | \$0.00 | \$62,661.29 | yes |

## Paper check: Propositions 3.1 and 3.2 (PMLR version, arXiv v4 where it differs)

One line per condition, from the definitions recorded in `specs/nsw-refrences.md` ("Second
readings", De Bartolomeis et al.). Spec requirement 8 asks for this check before the bound is
reported.

- **Setting (Section 2), the marginal sensitivity model.** The paper bounds the odds of treatment
  given (X, U) over the odds given X by Γ. Here Λ bounds how far each comparison man's A2 odds
  weight may move (memo, "Sensitivity model for odds weights"). The A2 odds come from a logistic
  model on phi, so Λ also absorbs misspecification of that model (`paper_check.md`, point 3).
  *assumption*.
- **Assumption 2.1, transportability.** The paper needs E[Y(1) − Y(0) | X] to be equal in the
  trial and the observational study, because each study estimates an effect on its own
  population. Here both contrasts target one parameter on one set of men: the ATT of the
  retained treated men on the region (memo D2, spec §6.3). The trial reaches their untreated mean
  through the controls. The observational study bounds it through the comparison men. The
  treated mean cancels in b̂ (memo D3). So no effect is carried from one population to another,
  and the condition holds by construction in this ATT adaptation, given (RA) and (BR) of memo D2
  (*assumption*s). The effect on comparison men is never needed (memo D1), so the paper's literal
  condition for them is neither needed nor checked. A gap in untreated earnings between NSW men
  and comparison men with the same X is confounding here, which Λ measures. The paper notes that
  a failure of transportability can show up as confounding (Section 6).
- **Assumption 2.2, internal validity.** The trial needs treatment independent of (X, U), with
  P(T = 1) = π in (0, 1). The lottery makes assignment independent of the potential outcomes and
  of every pre-assignment variable among the 445 NSW men (memo D2, (RA), *assumption*). R and
  R_psid are sets of covariate values fit on the NSW men without arm labels (memo D2, (BR)
  for R, and the same `trim.fit_membership_bart` fit with S as the response for R_psid, `psid.md`,
  "Regions"). The independence survives restriction to such a
  set (*closed form*, memo D2, spec §6.3). The treated share is 154 / 358 = 0.430 on R and 64 / 133 = 0.481 on R_psid (*estimate*).
- **Assumption 2.3, support inclusion.** The paper needs supp(P^rct_X) ⊆ supp(P^os_X). Here the
  trial's covariate law is that of the NSW men in the region. Under (RA) and (BR) the treated men
  have the same law, and they are part of the observational sample. So the trial's support lies
  inside the observational support by construction (*closed form*, given (RA) and (BR)). This
  does not give the overlap that the MSM bounds need, which is the next line.
- **Overlap of the treated men by comparison men (D6).** Finite MSM bounds without
  extrapolation need comparison men wherever treated men have covariates (memo D1, condition
  (P)). The check fails in the sample on both regions: 2 of 154 treated men on R and 3 of 64 treated men on R_psid lie in a binary pattern with no
  comparison man or outside a comparison range (*estimate*, section above). The logistic A2 model
  gives these men finite odds by extrapolation, so the bound can be computed. For them the
  paper's own warning applies: outside the common support the confounding could be arbitrarily
  high, and the authors call the bound "optimistic" (Section 6 and Appendix A.3).
- **Proposition 3.1 (i), the trial-population test.** The test here targets the trial
  population, the retained NSW men, whose ATE on the region is the ATT (memo D2). PMLR asks for
  bound estimators with L2(P^rct) error o_P(n_rct^−1/2), which the authors expect only when
  n_os ≫ n_rct. arXiv v4 asks for n_rct / n_os → 0 and error O_P(n_os^−1/2). The ratio of trial
  men to comparison men is 358 / 3,979 = 0.090 on R and 133 / 857 = 0.155 on R_psid (*closed form* counts). It is finite here, and the condition
  is a limit, so it holds at best as an approximation (*assumption*). The parametric bounds
  estimate the bounds of the best logistic fit. They are the paper's bounds only if the logistic
  model is correct (*assumption*).
- **Proposition 3.1 (ii), the other test.** It targets the observational population restricted
  to the trial's support (Lemma 3.2). It is not used here. Its added conditions in arXiv v4,
  n_rct / (n_rct + n_os) → ρ in (0, 1) and E[w(X)²] < ∞, are not checked.
- **Proposition 3.2, the bound.** P(Γ̂_LB ≤ Γ\*) ≥ 1 − α − o(1), where Γ\* is the true
  confounding strength. PMLR states it under Assumptions 2.1–2.3 and the setting of Section 2.
  arXiv v4 states it under the conditions of Proposition 3.1. The proof uses only the validity of
  the test at Γ\*, so the bound here rests on every line above and on the adaptations below. The
  guarantee is one-sided. A bound of 1 always satisfies it and is no evidence against
  confounding.

## Adaptations of the paper (`src/nsw_causal/lower_bound.py`)

- The estimand is the ATT on the region, where the paper has an ATE over the trial population.
  On the region the two are one parameter (memo D2).
- The bounds are the parametric MSM bounds from the A2 odds (`sensitivity.msm_bounds`), where the
  paper uses B-Learner, DVDS or QB.
- The SD is the joint-replicate SD (plan 4, D2): the control mean and the bounds come from the
  same stratified replicate. The paper uses the independent-sample formula. Here the trial and
  the observational contrast share the treated men, and the treated mean cancels in b̂.

## Checks before writing (plan 4, Task 5 Step 2)

All seven asserts passed before this file was written. A failure would have stopped the run.

| assert | what | R | R_psid |
|---|---|---|---|
| 1 | The kept replicates are the step-file replicates with `fail_A2` = 0. | 2,000 kept replicates and 0 failed A2 refits; the step file keeps 2,000 (`fail_A2` = 0), same indices: True | 1,997 kept replicates and 3 failed A2 refits; the step file keeps 1,997 (`fail_A2` = 0), same indices: True |
| 2 | The refits give the stored `ybar_t` and Λ = 1 control mean `cm_A2` within 1e-10. | largest gap from the step file, in thousands of dollars: `ybar_t` 0, `cm_A2` 6.75e-14 (limit 1e-10) | largest gap from the step file, in thousands of dollars: `ybar_t` 0, `cm_A2` 4.97e-14 (limit 1e-10) |
| 3 | The point A2 control mean, the control mean and b̂ match the printed values within half a unit of each printed last digit. | A2 control mean printed 4983.53 (`sensitivity.md:90`), gap 0.004 ≤ 0.005; control mean (treated mean minus printed benchmark) printed 4871.65 (`benchmark.md:26`), gap 0.0011 ≤ 0.01; b̂ at Λ = 1 printed -111.874 (`benchmark.md:48`), gap 0.002 ≤ 0.0055 (dollars) | A2 control mean printed 6842.29 (`psid.md:306`), gap 0.0018 ≤ 0.005; control mean (treated mean minus printed benchmark) printed 5866.21 (`psid.md:185`), gap 0.0025 ≤ 0.0055; b̂ at Λ = 1 printed -976.08 (`psid.md:210`), gap 0.0018 ≤ 0.0055 (dollars) |
| 4 | T⁺ at Λ = 1 equals the R6 standardized difference within 1e-9. | T⁺ at Λ = 1 is -0.187960; the standardized difference over the 2,000 finite `b_A2` draws is -0.187960; gap 3.3e-16 (limit 1e-09) | T⁺ at Λ = 1 is -0.769433; the standardized difference over the 1,997 finite `b_A2` draws is -0.769433; gap 2.2e-16 (limit 1e-09) |
| 5 | `reject` never turns from no back to yes along the grid. The bound is the first acceptance. | reject along the grid (1.0, 1.25, 1.5, 2.0, 3.0): [False, False, False, False, False]; turns back to True at none; bound 1.0000, first acceptance on the grid 1.0 | reject along the grid (1.0, 1.25, 1.5, 2.0, 3.0): [False, False, False, False, False]; turns back to True at none; bound 1.0000, first acceptance on the grid 1.0 |
| 6 | The old access log is a byte prefix of the new one, with one `granted` row per load. | old log is a byte prefix of the new one: True; rows added: 1; cells ['treated, cps', 'After G5 R8 lower bound cps', 'granted', '673481e'] | old log is a byte prefix of the new one: True; rows added: 1; cells ['treated, psid', 'After G5 R8 lower bound psid', 'granted', '673481e'] |
| 6 | Whole run. | 2 rows added in all, expected 2, all `granted`; the log before the run is a byte prefix of the log after it | 2 rows added in all, expected 2, all `granted`; the log before the run is a byte prefix of the log after it |
| 7 | Every `data/processed/nsw/*.parquet` has the same SHA-256 after the run. | 8 parquet files, changed: none | 8 parquet files, changed: none |
