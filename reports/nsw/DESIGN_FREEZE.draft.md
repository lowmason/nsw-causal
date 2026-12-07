# NSW benchmark: design freeze (G3)

**Status.** Drafted by Claude on 2026-12-06 over head `741786f`, for Lowell's G3 sign-off at Checkpoint L6. It becomes the freeze when Lowell's sign-off commit adds his line below, fills the blank in section 9 item 5, and renames it from `DESIGN_FREEZE.draft.md` to `reports/nsw/DESIGN_FREEZE.md`. The rename opens the `re78` lock (spec §6.4, §8.3).

**What this file does.** It records the design choices before any outcome is loaded. The pre-registration is this file together with `reports/nsw/DESIGN_MEMO.md` and the code in `src/nsw_causal/`, all as they stand at the tag. The memo holds the full arm definitions A0–A6, A6's pre-trend check, and the sensitivity design of spec §9 (memo sections "Sensitivity model for odds weights" and "Λ\*, Λ_b and the grid": $\Lambda \in \{1, 1.25, 1.5, 2, 3\}$, $\Lambda^*$ by bisection over shared replicates). Where this file and the memo differ, this file wins, because it is later. After the rename, every design change goes to `reports/nsw/DEVIATIONS.md`, and its results are labeled exploratory (spec §8.3).

**Tag.** The freeze commit gets the annotated tag `nsw-design-freeze-v1` on the commit on `main` that carries this file after the G3 merge (plan F6). This file does not cite the SHA of its own commit.

**Labels.** The project convention applies (spec preamble, memo "Labels"):

- *closed form*: follows exactly from a definition, a derivation or a computation with no sampling error.
- *estimate*: computed from the data files (covariates only before the freeze).
- *assumption*: a chosen setting, or a claim that no data or primary text settles.
- *confirmed*: read in a primary text during the audit (memo "Labels").
- *confirm*: from a secondary copy, a tool summary or memory. Checking it is still open.
- *simulated truth*: not used here.

Chosen settings (seeds, $c$, $q$, δ, priors, sampler settings) are *assumption*s, as in `reports/nsw/figures/design_tables.md`.

## 1. Q2 case and design configuration

**Q2 case:** `default` (Lowell, Checkpoint L1, 2026-12-6). Source: `src/nsw_causal/design.py:Q2_DECISION`, and the memo's "Q2 decision" paragraph.

**`DesignConfig`.** Source: `src/nsw_causal/design.py:CONFIG`, which is `config_for(Q2_DECISION)`. Printed with `uv run python -c` on 2026-12-06. No data was read for it.

| Field | Value |
|---|---|
| `phi_terms` | `('age', 'age2', 'educ', 'educ2', 'black', 'hisp', 'married', 'nodegree', 're74', 're75', 're74_2', 're75_2', 'u74', 'u75')` |
| `phi_d_terms` | `('age', 'age2', 'educ', 'educ2', 'black', 'hisp', 'married', 'nodegree', 're74', 're74_2', 'u74')` |
| `bart_covariates` | `('age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 're75', 'u74', 'u75')` |
| `placebo_outcome` | `'re75'` |
| `placebo_bart_covariates` | `('age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 'u74')` |
| `a6_enabled` | `True` |
| `scenario_g_enabled` | `True` |
| `sensitivity_calibration_terms` | `('re75', 're75_2', 'u75')` |

- The basis $\phi$ is an intercept plus the 14 terms of `phi_terms`. `src/nsw_causal/basis.py` puts the intercept column first. Earnings enter the basis in \$1,000s (spec §7.2).
- `phi_d_terms` is A6's basis $\phi_D$: `phi_terms` without `re75`, `re75_2` and `u75`.
- The placebo's basis drops `u75` (memo section 4, "The placebo's basis"). It lacks `re75`, `re75_2` and `u75`, the same terms as $\phi_D$.
- The ruling on `re74_post` is not in force (memo section 4). The case stays in `config_for` as an unused switch.
- Change to the defaults of spec §7.2: one, the step-4 seed-stability rule (Lowell, L5; section 5.5). The basis, $c$, $q$ and probit BART were confirmed unchanged at L5 (memo "Design-stage revisions").

## 2. Estimation choices

All from memo section 4, "Pre-specified choices (Lowell)", made at Checkpoint L2, 2026-12-06, unless the line says otherwise.

| Choice | Value | Label | Source |
|---|---|---|---|
| Primary arm | A2, odds weights | *assumption* | memo section 4 |
| $c$, CPS-SSA-1 | 0.9 | *assumption* | memo section 4; confirmed unchanged at L5 (memo "Design-stage revisions") |
| $c$, PSID-1 | 0.8 | *assumption* | memo section 4 |
| $q$ | 0.5 (a cut on the posterior median) | *assumption* | memo section 4; confirmed unchanged at L5 |
| Margin δ | \$3,400 in 1982 dollars, half of LaLonde's \$6,800 cost per non-AFDC trainee | δ: *assumption*; \$6,800: *confirmed* (audit Q6) | memo section 4 |
| Membership model | probit BART | *assumption* | spec §7.2; confirmed unchanged at L5 |
| Role of the regression-adjusted benchmark | check only. Verdicts use the unadjusted benchmark. The report says so if the two differ by more than the unadjusted benchmark's standard error. | *assumption* | memo section 4; spec §8.2 |
| Sign of threat row 2 for the levels arms | $b > 0$ from the dip alone | *assumption* | memo section 4 |

**Verdicts.** Two estimates get a verdict (spec §8.2): the primary arm A2's $\hat b$ and A6's $\hat b$. Each uses spec §8.2's table with δ = \$3,400:

| Verdict | Rule (spec §8.2) |
|---|---|
| Inconsistent | The 95% interval excludes zero |
| Agrees within δ | The 90% interval lies inside $[-\delta, \delta]$ (two one-sided tests at 5%) |
| Inconclusive | Neither |

The placebo verdict does not use this table. It uses the rule in section 4 below (memo section 4). A5 never gets a verdict (spec §8.2).

**PSID-1.** PSID-1 runs through the frozen pipeline with only its threshold $c$ changed, to 0.8 (spec §8.4, memo section 4). Its region R is built in the G4–G5 plan with the same pipeline, seeds, settings and group keys (section 9, item 3).

## 3. Arm A5

### 3.1 Priors of the Normal baseline

Set P1b (memo section 4, "A5 priors"; memo "A5 prior candidates"). All values in \$1,000s. Source: `src/nsw_causal/design.py:A5_PRIORS`, printed as `A5Priors(beta_scale=2.5, intercept_loc=13.65, intercept_scale=9.0, sigma_scale=10.0)`.

| Parameter | Prior | Label |
|---|---|---|
| Intercept $a$ (mean earnings at the comparison men's mean of $\phi$) | Normal($m_a$ = 13.65, $s_a$ = 9) | *assumption*. $m_a$ is CPS-1 men's mean RE75, an *estimate* (audit Q1). |
| Each coefficient $\beta_k$ (per standard deviation of basis term $k$) | Normal(0, $s_\beta$ = 2.5) | *assumption* |
| Residual SD $\sigma$ | HalfNormal($s_\sigma$ = 10) | *assumption* |

The model is `a5_linear_model` in `src/nsw_causal/a5.py`.

### 3.2 Sampler settings

`src/nsw_causal/a5.py:fit_a5` defaults: NUTS, `num_warmup` = 1000, `num_samples` = 1000, `num_chains` = 4, `chain_method='sequential'` (*assumption*). The A5 interval combines posterior draws with a Bayesian bootstrap over the treated men (`a5.a5_control_mean`, spec §7.4).

### 3.3 The switch rule

Source: `src/nsw_causal/a5.py:SwitchRule` and `A5_SWITCH_RULE`, printed as `SwitchRule(level=0.9, statistic='share of zeros among near-treated comparison men')`. Lowell confirmed the level and the statistic at L2 (the `SwitchRule` docstring).

1. Fit the Normal baseline.
2. Among the near-treated comparison men (section 3.5), take the share of outcomes at or below zero in each posterior predictive draw.
3. Switch to the two-part model when the observed share falls outside the central 90% interval of those per-draw shares (the 5% and 95% quantiles). The bounds belong to the interval.

`a5.switch_to_two_part` applies the rule. Two details are the implementer's choices, not Lowell's (section 9).

### 3.4 Priors of the two-part model

Source: `src/nsw_causal/a5.py:two_part_priors`, `LOGIT_INTERCEPT_SCALE` and `LOGIT_BETA_SCALE`. Values printed by `two_part_priors(A5_PRIORS)` on 2026-12-06. These were the implementer's choices in G2 (section 9).

| Part | Parameter | Prior | Label |
|---|---|---|---|
| Logit (log-odds of $Y > 0$) | intercept, at the comparison mean of $\phi$ | Normal(0, 2.5) | *assumption* |
| Logit | each coefficient, per SD | Normal(0, 1) | *assumption* |
| Amount (log of earnings in \$1,000s, when $Y > 0$) | intercept | Normal(2.613739521630969, 0.6593406593406593), that is Normal(log 13.65, 9 / 13.65) | *closed form* from P1b by the delta method |
| Amount | each coefficient, per SD | Normal(0, 0.18315018315018314), that is 2.5 / 13.65 | *closed form* from P1b |
| Amount | residual SD of the log amount | HalfNormal(0.7326007326007326), that is 10 / 13.65 | *closed form* from P1b |

The delta method is taken at the linear prior's center $m_a$: d log y = dy / $m_a$. The model is `a5_two_part_model` in `src/nsw_causal/a5.py`.

### 3.5 The near-treated comparison men (D-3)

**N25** (Lowell, Checkpoint L5, 2026-12-06; memo "Design-stage revisions"; `design_tables.md`, "D-3 decision"). N25 is the CPS men in R whose posterior-mean BART score is at least the 25th percentile of the retained NSW men's scores.

- Cut point: 0.3007 (*estimate*).
- Count: 142 CPS men, out of 3,979 in R (*estimate*).
- `a5.predictive_check` and `a5.switch_to_two_part` use this set.

**How to rebuild N25.** The region files hold `sample`, `row`, `kept` and `reason`, but no scores. So N25 cannot be read from a frozen file. Rebuild it from covariates only, as `notebooks/nsw_02_design.py` did:

1. `frame = load_covariates(('treated', 'control', 'cps'))` (`nsw_causal.nsw`).
2. `fit = fit_membership_bart(frame, CONFIG.bart_covariates, 20261207, ndpost=2000, nskip=2000, chains=4)` (`nsw_causal.trim`).
3. `region = retained_region(fit, 0.9, 0.5)`. The score of each man is `fit.mean`, his posterior-mean membership probability.
4. The cut is the 25th percentile of the retained NSW men's scores (treated and control, `s == 1` and `kept`), computed with Polars `Series.quantile(0.25, interpolation='linear')`. Polars' default interpolation is `'nearest'`, which can give a different cut.
5. N25 is the retained CPS men with score at or above the cut.

Accept the rebuild only if `region.keep`, sorted by `sample, row` and written to parquet, reproduces the digest of `region_cps.parquet` in section 5.4, and N25 has 142 men.

## 4. The placebo

From memo section 4, "Placebo decision rule and tolerance" (§8.2, D6). The G4 placebo verdict uses this rule and $\delta_P$.

- **Outcome:** RE75 (`CONFIG.placebo_outcome`), on the placebo region $R_P$.
- **Basis:** the approved placebo basis, $\phi$ without `re75`, `re75_2` and `u75` (section 1).
- **Contrast:**
  $$
  \widehat\Delta_P = \overline{\mathrm{RE75}}_{T,R_P} - \sum_{j\in\mathrm{comparison},\,R_P} \widehat w_{Pj}\,\mathrm{RE75}_j,
  $$
  where the A2 odds model uses the approved placebo basis.
- **Interval:** a two-sided 90% bootstrap interval $[L_P, U_P]$, from the stratified bootstrap in section 6, with the A2 placebo weights refitted in each replicate.
- **Tolerance:** $\delta_P$ = \$1,000 in 1982 dollars (*assumption*). It is a separate choice from δ = \$3,400. It is about the size of NSW men's mean RE75, \$1,300 to \$1,500 (*estimate*s, audit Q1).

| Verdict | Criterion |
|---|---|
| Pass: practical equivalence demonstrated | $L_P > -\delta_P$ and $U_P < \delta_P$ |
| Material discrepancy demonstrated | $U_P < -\delta_P$ or $L_P > \delta_P$ |
| Inconclusive | Every other interval placement |

If the implementation needs a binary pass indicator, only the first row receives "pass". The other two keep separate labels.

**Scoring of Lowell's real-data prediction, item 2.** Its sign is scored at G4, when the placebo runs (Lowell's ruling, 2026-12-06; memo "Prediction scoring", "Real data"). Until G4, no output computes a weighted RE75 contrast or RE75 balance on $R_P$.

**A6's pre-trend check.** RE75 − RE74 as the outcome on $R_P$, with weights on $\phi_D$ without the RE74 terms. It gets no verdict (spec §8.2).

**A6 in scenario (a).** Lowell's ruling (2026-12-06; memo "Prediction scoring", "Real data"): A6's bias in (a) is a property of the scenario, not an arm failure under spec §8.1. A6 is not changed before G3.

## 5. Regions R and $R_P$

### 5.1 BART settings and seeds

Source: `design_tables.md`, "BART settings and seeds"; memo "Design-stage revisions" (L5). All settings are *assumption*s. Wall times are *estimate*s.

| Region | Library | Type | Covariates | Seed | ndpost | nskip | Chains | ntree | keepevery | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| R | bartz 0.15.0 | pbart | age, educ, black, hisp, married, nodegree, re74, re75, u74, u75 | 20261207 | 2000 | 2000 | 4 | 50 | 10 | 106.2 |
| R | bartz 0.15.0 | pbart | age, educ, black, hisp, married, nodegree, re74, re75, u74, u75 | 20261208 | 2000 | 2000 | 4 | 50 | 10 | 106.9 |
| R_P | bartz 0.15.0 | pbart | age, educ, black, hisp, married, nodegree, re74, u74 | 20261207 | 2000 | 2000 | 4 | 50 | 10 | 153.4 |
| R_P | bartz 0.15.0 | pbart | age, educ, black, hisp, married, nodegree, re74, u74 | 20261208 | 2000 | 2000 | 4 | 50 | 10 | 148.6 |

- `ndpost` and `nskip` are per chain, as `src/nsw_causal/trim.py:fit_membership_bart` defines them. Each of the 4 chains discards 2,000 burn-in iterations and keeps 2,000 draws. `fit_membership_bart` passes `ndpost * chains` = 8,000 to bartz's `mc_gbart`, because bartz counts `ndpost` over all chains. The memo's "per fit" means per chain in this sense.
- The region files come from the first seed, 20261207, for each region (`design_tables.md`).
- The 2,000/2,000 setting replaces the 1,000/1,000 default of plan Task 21 (Lowell, L5).
- Fit on all 445 NSW men and the 15,992 CPS-SSA-1 men (spec §7.2, step 1).

### 5.2 Trimming rule

Spec §7.2, steps 2 and 3, with $c$ = 0.9 and $q$ = 0.5:

1. Drop NSW man $i$ if $P(e_i \ge c \mid \text{data}) \ge q$.
2. Drop comparison men whose posterior-mean $e_i$ is below the smallest posterior mean among retained NSW men.

### 5.3 Counts kept and dropped

Source: `design_tables.md`, "R: counts by sample and reason" and "R_P: counts by sample and reason". All counts are *estimate*s.

| Region | Sample | Kept | Dropped | Reason for the drop |
|---|---|---|---|---|
| R | treated | 154 | 31 | nsw: membership share at or above c reaches q |
| R | control | 204 | 56 | nsw: membership share at or above c reaches q |
| R | cps | 3,979 | 12,013 | comparison: mean membership below the lowest retained NSW man |
| $R_P$ | treated | 154 | 31 | nsw: membership share at or above c reaches q |
| $R_P$ | control | 207 | 53 | nsw: membership share at or above c reaches q |
| $R_P$ | cps | 6,547 | 9,445 | comparison: mean membership below the lowest retained NSW man |

Floors (lowest posterior-mean score among retained NSW men, seed 20261207): 0.001347 for R and 0.0002337 for $R_P$ (*estimate*s).

### 5.4 Region files

The region files are the frozen record of membership. Their SHA-256 digests (*closed form*, computed 2026-12-06 with `shasum -a 256` on a clean working tree):

```
ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8  data/processed/nsw/region_cps.parquet
481b4b574d786c77e30b35e164ee7a34abc208db02e7df64af1ddeb96044f2d1  data/processed/nsw/region_placebo_cps.parquet
```

For information: the files were first committed in `f4b8f7f` on the G3 branch. The L5 rerun in `78f6b09` left them byte-for-byte unchanged. The digests above are the pin, because the merge to `main` rewrites branch commit SHAs.

### 5.5 Seed stability

**Rule** (Lowell, L5; memo "Design-stage revisions"; spec §7.2, step 4). Count only the NSW men, treated and control, whose retained status differs between seeds 20261207 and 20261208. If more than 5 differ, double ndpost and nskip once. CPS men who change status are reported on a separate line, as information only. Reason: NSW men define the estimand, and step 3 "changes no estimand" (spec §7.2).

Results at 2,000/2,000 (`design_tables.md`, "Region stability between the two seeds"). All are *estimate*s.

| Region | NSW men changed (rule; limit 5) | Treated | Control | CPS men changed (information) | Doubled |
|---|---|---|---|---|---|
| R | 1 | 1 | 0 | 194 | No |
| $R_P$ | 0 | 0 | 0 | 210 | No |

Both regions pass the rule. The memo's "195 in R" counts every man in R who changed: 1 NSW man plus 194 CPS men. The memo's "210 in $R_P$" is 0 NSW men plus 210 CPS men. So the memo and the tables agree.

**A2 weight on the near-floor CPS men** (`design_tables.md`, "R: A2 weight carried by near-floor CPS men"). All are *estimate*s.

| Group | n | Share of total A2 weight |
|---|---|---|
| CPS men in R (seed 1) dropped in seed 2 | 34 | 0.0003236 |
| CPS men dropped in seed 1 but kept in seed 2 (A2 refit on the seed-2 region) | 160 | 0.001546 |

The two groups hold the 194 CPS men who changed (34 + 160). Each carries less than 0.2% of the A2 weight.

## 6. A3 fallback and the bootstrap

### 6.1 A3 fallback

- **Order** (spec §7.4, "A3 fallback"; `src/nsw_causal/calibrate.py:FALLBACK_ORDER`): `('re75_2', 're74_2', 'educ2', 'age2')`, that is RE75², RE74², education², age². Each drop is logged and reported.
- **Drops on R:** none (`design_tables.md`, "R: weights of A1, A2 and A3", column `a3_dropped`; *estimate*).
- In the bootstrap, any replicate that drops a term is counted and reported (`src/nsw_causal/simrun.py`, `n_boot_dropped`).

### 6.2 Bootstrap

Spec §7.4 (spec line 274); `src/nsw_causal/bootstrap.py:stratified_bootstrap`.

- 2,000 replicates (`n_boot = 2000`, *assumption*).
- Stratified: resample with replacement inside each of the three groups, retained treated, retained experimental controls and comparison men. Group sizes are kept in every replicate.
- **Group keys.** Every real-data call passes `groups` with exactly the three keys `'treated'`, `'control'` and `'comparison'`, each holding the row indices of that group's retained men (*assumption*, proposed by Claude, section 9 item 3). `stratified_bootstrap` draws the groups in sorted key order (`'comparison'`, `'control'`, `'treated'`) from one generator per replicate (`src/nsw_causal/bootstrap.py`). So the replicates depend on the seed, the key names and which groups are present. The simulation calls it with two other keys, `'members'` and `'comparison'` (`src/nsw_causal/simrun.py`), so its keys do not carry over.
- **All three groups from step 3 on.** Every bootstrap on R passes all three groups, from spec §8.3 step 3 on, including the control indices. The control men's outcomes stay unused until step 6. If step 3 passed only two groups, every draw would shift, and the replicates of steps 3, 4 and 6 would not be the same. The bootstrap on $R_P$ also passes all three groups, because the placebo runs on the experimental arms too (spec §8.3 step 2).
- The retained region is held fixed in every replicate. The nuisance models are refitted in each replicate.
- The estimate, the benchmark and $\hat b$ come from the same replicate (spec §7.4).
- Percentile intervals (`bootstrap.percentile_ci`): 95% and 90% for the verdicts of spec §8.2, and 90% for the placebo (section 4).
- The coverage level $1 - \alpha$ of the sensitivity interval $\text{CI}_\Lambda$ (spec §9; memo "Interval" under "Sensitivity model for odds weights") is not set by any source. $\Lambda^*$ depends on it. Lowell sets it at L6 (section 9 item 5).
- Seeds for G4 (*assumption*, proposed by Claude; no source has chosen them yet; Lowell confirms them at L6, section 9). Each is passed directly as the `seed` argument:
  - `stratified_bootstrap(seed=20261209)` for every bootstrap on R: all arms' estimates, the benchmark, $\hat b$, A6, and the sensitivity analysis. They share one set of replicates (spec §7.4; memo "Λ\*, Λ_b and the grid").
  - `stratified_bootstrap(seed=20261209)` also for every bootstrap on $R_P$: the placebo and A6's pre-trend check (section 4; spec §8.2). Its retained men differ from R's, so its replicates are its own.
  - A5, Normal baseline: `fit_a5(..., seed=20261210)`, `a5_control_mean(..., seed=20261211)`, `predictive_check(..., seed=20261212)` and `switch_to_two_part(..., seed=20261212)`. The last two share a seed so that they use the same replicates (`switch_to_two_part` docstring). `predictive_check`'s default seed is 0, so the seed must be passed.
  - A5, two-part model, if the switch fires: `fit_a5(..., model='two_part', seed=20261213)` and `a5_control_mean(..., seed=20261214)`.
- Inside `stratified_bootstrap`, replicate $r$ uses child $r$ of `numpy.random.SeedSequence(seed).spawn(2000)` (`src/nsw_causal/bootstrap.py`).

## 7. Raw data digests

Content of `data/raw/nsw/SHA256SUMS`, copied as it is:

```
e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3  nswre74_treated.txt
a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5  nswre74_control.txt
dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8  cps_controls.txt
73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc  psid_controls.txt
```

Check run on 2026-12-06: `(cd data/raw/nsw && shasum -a 256 -c SHA256SUMS)` printed `OK` for all four files.

## 8. Software

Python 3.13.16 (`uv run python --version`, 2026-12-06). The spec §4 pins, as `pyproject.toml` declares them, as `uv.lock` resolves them and as `uv pip list` reports them installed:

| Package | Spec §4 pin | `uv.lock` | Installed |
|---|---|---|---|
| jax | 0.12.1 | 0.12.1 | 0.12.1 |
| numpyro | 0.22.0 | 0.22.0 | 0.22.0 |
| polars | 2.1.0 | 2.1.0 | 2.1.0 |
| arviz | 1.3.0 | 1.3.0 | 1.3.0 |
| numpy | 2.5.5 | 2.5.5 | 2.5.5 |
| scipy | 1.18.1 | 1.18.1 | 1.18.1 |
| matplotlib | 3.11.2 | 3.11.2 | 3.11.2 |
| bartz | 0.15.0 | 0.15.0 | 0.15.0 |

`jax_enable_x64` stays off in every module (spec §4).

Full `uv pip list` output, 2026-12-06. The editable path of `nsw-causal` is removed, because it names a local worktree.

```
Package           Version
----------------- ---------
arviz             1.3.0
arviz-base        1.3.1
arviz-plots       1.3.2
arviz-stats       1.3.3
bartz             0.15.0
contourpy         1.4.0
cycler            0.12.1
equinox           0.13.8
fonttools         4.69.1
iniconfig         2.3.1
jax               0.12.1
jaxlib            0.12.1
jaxtyping         0.3.11
kiwisolver        1.5.1
lazy-loader       0.6
matplotlib        3.11.2
ml-dtypes         0.7.0
multipledispatch  1.0.0
narwhals          2.30.0
nsw-causal        0.1.0     (editable)
numpy             2.5.5
numpyro           0.22.0
opt-einsum        3.4.0
packaging         26.4
pandas            3.1.2
pillow            13.0.0
pluggy            1.7.0
polars            2.1.0
polars-runtime-32 2.1.0
pygments          2.21.0
pyparsing         3.3.3
pytest            9.2.0
python-dateutil   4.0.0
ruff              0.17.6
scipy             1.18.1
tqdm              4.70.1
typing-extensions 4.16.0
tzdata            2026.6
wadler-lindig     0.1.8
xarray            2026.12.0
xarray-einstats   0.11.0
```

## 9. Items for Lowell to confirm at L6

These values enter the freeze, but no Lowell decision records them yet. Each one stands as written unless Lowell changes it here, in the draft, before the rename. Item 5 has no value yet: Lowell fills its blank before the rename.

1. **Two-part model priors** (D-4; implementer's choice in G2). Logit part: intercept Normal(0, 2.5) and each coefficient Normal(0, 1) per SD. Amount part: P1b carried to the log scale by the delta method (section 3.4). Source: `src/nsw_causal/a5.py:LOGIT_INTERCEPT_SCALE`, `LOGIT_BETA_SCALE` and `two_part_priors`.
2. **Switch rule details** (D-4; implementer's choices in G2). (a) Both the observed and the predicted shares count outcomes at or below zero. On earnings, which are never negative, the observed share is the share of exact zeros. (b) The bounds of the 90% interval belong to the interval, so an observed share equal to a bound does not switch. Source: `src/nsw_causal/a5.py:switch_to_two_part` and `SwitchRule`.
3. **Seeds and bootstrap group keys for G4** (*assumption*, proposed by Claude): 20261209 for every stratified bootstrap (R and $R_P$), 20261210 for the A5 fit, 20261211 for A5's Bayesian bootstrap, 20261212 for both `predictive_check` and the switch check, 20261213 for the two-part fit if the switch fires, and 20261214 for the two-part fit's `a5_control_mean`. Every bootstrap passes the three group keys `'treated'`, `'control'` and `'comparison'`, all three from spec §8.3 step 3 on. Each is passed directly, as section 6.2 lists, so no seed or group key of the CPS-SSA-1 analysis is left for a later document to choose. PSID-1 uses the same values: BART seeds 20261207 and 20261208 with the settings of section 5.1, the stability rule of section 5.5, and every seed and group key above. Only its $c$ changes (spec §8.4).
4. **Placebo verdict rule.** Memo section 4's rule with $\delta_P$ = \$1,000 (section 4) replaces spec §8.2's table for the placebo. Spec §8.2's table, with δ = \$3,400, stays in force for A2's and A6's $\hat b$.
5. **Coverage level of $\text{CI}_\Lambda$** (spec §9). No source sets it, and $\Lambda^*$ depends on it. Lowell sets it at L6. Level: ____ (Lowell)

## 10. Outcome access before the freeze

`reports/nsw/ACCESS_LOG.md` holds a header and one data row:

```
| 2026-12-06T04:35:41+00:00 | treated, control, cps, psid | G0 reproduce | granted | f265f0d |
```

- This is plan Task 4's run of `scripts/nsw_g0_reproduce.py`, which prints only `PASS` or `FAIL` lines.
- The row shows head `f265f0d`. The script that ran is the one committed in `176250b`.
- The log has no refusal rows. The loader logs refusals too (`src/nsw_causal/nsw.py:load_outcomes`), so no outcome request was refused.
- `grep granted reports/nsw/ACCESS_LOG.md` on 2026-12-06 returned this row only. Its purpose is `G0 reproduce`. No other grant exists.

## 11. Order of unblinding (spec §8.3)

Copied verbatim from spec §8.3 (spec lines 320–325 and 327). In step 4, "section 9" means spec §9.

1. **G3: design frozen.** No outcome column has been loaded.
2. **Placebo**, on the placebo region $R_P$. Run it on the experimental arms too. RE75 is a covariate, so its values were visible during design. The placebo is therefore a pre-registered diagnostic, not a blinded test. Say so in the report.
3. **Non-experimental estimates** for 1978 earnings, all arms including A6, and A6's pre-trend check.
4. **Sensitivity analysis** (section 9).
5. **Blinded statement**, `reports/nsw/BLINDED_STATEMENT.md`, 300 words at most, committed before step 6. It says what you would tell a decision-maker about the effect, and how far you would trust it, from steps 1 to 4 alone.
6. **Experimental control outcomes**: benchmark, $\hat b$, verdicts.

A failed placebo does not reopen the design. Any redesign after G3 is reported as exploratory.

No outcome column was loaded during design. The only grant of `re78` before this freeze is the G0 reproduce row in section 10, which printed only pass or fail lines.
