# A5 under both outcome models, and the retransformation check (after G5, *exploratory*)

Written by `scripts/nsw_a5_both.py` (plan 5, Task 5) on 2026-12-08. Every number and label here is
*exploratory*: the analysis ran after G5 and is logged in `DEVIATIONS.md` ("After G5", the row
dated 2026-12-08 for requirement 17), which was committed before the loads. A5 gets **no
verdict** (spec §8.2): its posterior interval is not on the footing of the stratified bootstrap.
No frozen value, verdict, region file or earlier results file changes. Every number names its
region: R (CPS-SSA-1) or R_psid (PSID-1).

- Command: `uv run python scripts/nsw_a5_both.py`, run from git HEAD `8f9a916d5b5e3a2443364a5ccbbb07d0373c8836`. The script and these results are committed on
  top of it.
- Packages: numpyro 0.22.0, jax 0.12.1, arviz 1.3.0, numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Outcome loads, purpose `post-G5 exploratory A5 both models (R17)`, through `realdata.outcomes_thousands`, in this order:
  `treated, cps` (R) and `treated, psid` (R_psid). Each wrote one `granted` row in
  `ACCESS_LOG.md`:
  - `| 2026-12-08T15:48:04+00:00 | treated, cps | post-G5 exploratory A5 both models (R17) | granted | 8f9a916 |`
  - `| 2026-12-08T15:48:04+00:00 | treated, psid | post-G5 exploratory A5 both models (R17) | granted | 8f9a916 |`
- No control outcome was loaded. b̂ is the retained control mean on record, held fixed, minus each
  posterior draw of the control mean, as the frozen A5 lines do: \$4,871.65 on R
  (`benchmark.md:26`) and \$5,866.21 on R_psid (`psid.md:185`). b̂ has the sign of every arm's
  b̂: positive means the estimate overstates the effect. Its interval leaves out the controls'
  sampling variance.
- Raw files (SHA-256, *closed form*, checked against `SHA256SUMS`):
  - `data/raw/nsw/cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`
  - `data/raw/nsw/nswre74_control.txt` `a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5`
  - `data/raw/nsw/nswre74_treated.txt` `e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3`
  - `data/raw/nsw/psid_controls.txt` `73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc`
- Region files (SHA-256, *closed form*, checked against the pinned digests):
  - R: `region_cps.parquet` `ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8`
  - R_psid: `region_psid.parquet` `cfb70c1b6f93af014ce5698d50413c26ffc8c69beda360761eeef00f58f086be`
- No switch rule. The frozen rule (freeze §3.3) chose the two-part model on R (`a5.md`) and the
  Normal baseline on R_psid (`psid.md`). Here both models are reported on both regions, and
  neither is selected.
- Sampler: NUTS, 1000 warmup and 1000 samples in each of
  4 chains, run one after another (freeze §3.2). Seeds (fit, control mean):
  Normal 20261210, 20261211; two-part 20261213,
  20261214 (freeze §6.2); unequal variance 20261215,
  20261216 (plan 5). Seeds and settings are *assumption*s.
- Labels: every point, interval and diagnostic is an *estimate*, and *exploratory*. Priors,
  seeds and sampler settings are *assumption*s. Digests are *closed form*.

## Models and priors (*assumption*)

- Normal baseline (`a5.a5_linear_model`, freeze §3.1, P1b): Y ~ Normal(phi @ coef, sigma), Y in \$1,000s. Intercept Normal(13.65, 9.0) at the comparison men's mean of phi, each coefficient Normal(0, 2.5) per SD of its basis term, sigma HalfNormal(10.0).
- Two-part model (`a5.a5_two_part_model`, freeze §3.4): P(Y > 0 | X) = expit(phi @ logit_coef), and log Y given Y > 0 ~ Normal(phi @ amount_coef, sigma). Logit intercept Normal(0.0, 2.5), logit coefficients Normal(0, 1.0); amount intercept Normal(2.6137, 0.6593), amount coefficients Normal(0, 0.1832), sigma HalfNormal(0.7326). Each man's mean is expit(eta) * exp(mu + sigma^2 / 2).
- Two-part model with unequal log-scale variance (`a5_het.a5_two_part_het_model`, R only, plan 5 D3): as the two-part model, with log sigma_i = s0 + z_i @ s on the same standardized basis. s0 ~ Normal(log 0.4941, 0.5), centered at the median of the frozen HalfNormal(0.7326), 0.7326 × 0.6745; each slope ~ Normal(0, 0.05) per SD of its basis term. The logit and amount parts keep the two-part priors. Each man's mean is expit(eta_i) * exp(mu_i + sigma_i^2 / 2). Lowell set this prior on 2026-12-08 after a prior predictive check on the covariates of R (1,000 draws, seed 20261206): its tail is no heavier than the frozen two-part prior's. The 99th percentile of earnings is \$79,900 in the median draw against \$81,300, and \$413,000 in the 95th-percentile draw against \$564,000 (*estimate*, [`a5_het_prior.md`](a5_het_prior.md)).
- Estimand: the control mean E[Y(0) | treated, in the region], over the population of treated men like the region's retained treated men, RE78 in 1982 dollars. Each posterior draw carries its own Dirichlet(1, ..., 1) weights over the treated men (`a5.a5_control_mean`).
- The intervals include the posterior uncertainty of the outcome model's parameters and the Bayesian bootstrap over the treated men's covariates. They leave out the controls' sampling variance, the uncertainty of the region, the choice of basis and any failure of the causal assumptions (no unmeasured confounding, overlap, consistency).

## R: control mean and b̂ (dollars of RE78), no verdict (*exploratory*)

4,000 posterior draws per model (*estimate*). `mean` is the point estimate; `lo90`/`hi90` and `lo95`/`hi95` are central posterior intervals (equal-tailed quantiles). b̂ = \$4,871.65 (held fixed) minus the control-mean draw. **No verdict.**

| quantity | model | mean (\$) | median (\$) | sd (\$) | lo90 (\$) | hi90 (\$) | lo95 (\$) | hi95 (\$) |
|---|---|---|---|---|---|---|---|---|
| control mean | Normal baseline | 5664.11 | 5667.59 | 356.559 | 5089.89 | 6242.4 | 4974.61 | 6353.63 |
| control mean | two-part model | 6359.69 | 6344.65 | 439.704 | 5666.79 | 7105.03 | 5541.81 | 7272.71 |
| control mean | two-part model, unequal log-scale variance | 7837.81 | 7826.61 | 566.244 | 6943.84 | 8826.1 | 6798.69 | 9013.51 |
| b̂ | Normal baseline | -792.455 | -795.943 | 356.559 | -1370.75 | -218.238 | -1481.98 | -102.963 |
| b̂ | two-part model | -1488.04 | -1473 | 439.704 | -2233.38 | -795.144 | -2401.06 | -670.159 |
| b̂ | two-part model, unequal log-scale variance | -2966.16 | -2954.96 | 566.244 | -3954.45 | -2072.19 | -4141.86 | -1927.04 |

## R_psid: control mean and b̂ (dollars of RE78), no verdict (*exploratory*)

4,000 posterior draws per model (*estimate*). `mean` is the point estimate; `lo90`/`hi90` and `lo95`/`hi95` are central posterior intervals (equal-tailed quantiles). b̂ = \$5,866.21 (held fixed) minus the control-mean draw. **No verdict.**

| quantity | model | mean (\$) | median (\$) | sd (\$) | lo90 (\$) | hi90 (\$) | lo95 (\$) | hi95 (\$) |
|---|---|---|---|---|---|---|---|---|
| control mean | Normal baseline | 7577.13 | 7572.79 | 802.383 | 6233.15 | 8898.77 | 6015.58 | 9153.05 |
| control mean | two-part model | 7299.38 | 7266.4 | 796.842 | 6051.63 | 8651.88 | 5811.2 | 8940.21 |
| b̂ | Normal baseline | -1710.92 | -1706.58 | 802.383 | -3032.56 | -366.939 | -3286.84 | -149.366 |
| b̂ | two-part model | -1433.17 | -1400.19 | 796.842 | -2785.67 | -185.416 | -3074 | 55.0111 |

## The retransformation check on R (*exploratory*)

On R, b̂ is −\$1,488 under the two-part model and −\$2,966 under the two-part model with unequal log-scale variance. The change is −\$1,478. Allowing unequal variance moves b̂ \$1,478 away from zero. So the constant-variance retransformation accounts for none of the −\$1,488: with unequal variance, b̂ is larger in size. The change is the difference of the two posterior means. The fits are independent, so no draw-by-draw difference is taken. It is a reading with no threshold and no verdict.

## Sampler diagnostics (*exploratory*)

Over the model parameters, with ArviZ 1.x `rhat` and bulk `ess` (`a5._diagnostics`): Normal `intercept`, `beta`, `sigma`; two-part `logit_*`, `amount_*`, `amount_sigma`; unequal variance `logit_*`, `amount_*`, `log_sigma_*`. `n_divergences` counts divergent transitions after warmup over all chains. Reported as found, not tuned. They check the computation, not identification (spec §4).

| region | model | fit seed | control-mean seed | max_rhat | min_bulk_ess | n_divergences | seconds |
|---|---|---|---|---|---|---|---|
| R | Normal baseline | 20261210 | 20261211 | 1.00202 | 2093.26 | 0 | 16 |
| R | two-part model | 20261213 | 20261214 | 1.00274 | 2700.61 | 0 | 36 |
| R | two-part model, unequal log-scale variance | 20261215 | 20261216 | 1.00333 | 2489.74 | 0 | 51 |
| R_psid | Normal baseline | 20261210 | 20261211 | 1.00228 | 2556.91 | 0 | 8 |
| R_psid | two-part model | 20261213 | 20261214 | 1.00248 | 2401.69 | 0 | 18 |

## Checks before the file was written (*exploratory*)

The first three rows were asserted before any file was written (`asserted`: yes), each at six significant digits as printed: the R two-part control mean, the R Normal diagnostics (seed, max_rhat, min_bulk_ess, n_divergences) and the R_psid Normal control mean (mean, median, sd, lo90, hi90, lo95, hi95). Also asserted: the access log kept its old bytes and gained exactly the two rows of the header, and every `data/processed/nsw/*.parquet` kept its SHA-256. The other rows are shown, not asserted. The b̂ rows can differ in the cents, because the held-fixed control means are the printed values, rounded to the cent.

| record | row | asserted | recorded | this run | equal |
|---|---|---|---|---|---|
| `a5.md:24` | control mean, E[Y(0) given S = 1] | yes | 6359.69, 6344.65, 439.704, 5666.79, 7105.03, 5541.81, 7272.71 | 6359.69, 6344.65, 439.704, 5666.79, 7105.03, 5541.81, 7272.71 | yes |
| `a5.md:33` | Normal baseline | yes | 20261210, 1.00202, 2093.26, 0 | 20261210, 1.00202, 2093.26, 0 | yes |
| `psid.md:251` | control mean, E[Y(0) given S = 1] | yes | 7577.13, 7572.79, 802.383, 6233.15, 8898.77, 6015.58, 9153.05 | 7577.13, 7572.79, 802.383, 6233.15, 8898.77, 6015.58, 9153.05 | yes |
| `a5.md:34` | two-part model | no | 20261213, 1.00274, 2700.61, 0 | 20261213, 1.00274, 2700.61, 0 | yes |
| `psid.md:261` | Normal baseline | no | 20261210, 1.00228, 2556.91, 0 | 20261210, 1.00228, 2556.91, 0 | yes |
| `benchmark.md:68` | b̂ of A5: ybar_c minus the control-mean draw | no | -1488.04, -1473, 439.704, -2233.38, -795.142, -2401.05, -670.157 | -1488.04, -1473, 439.704, -2233.38, -795.144, -2401.06, -670.159 | no |
| `psid.md:253` | b: retained control mean minus control-mean draw | no | -1710.92, -1706.58, 802.383, -3032.56, -366.937, -3286.84, -149.364 | -1710.92, -1706.58, 802.383, -3032.56, -366.939, -3286.84, -149.366 | no |
