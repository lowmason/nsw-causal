# The change in A5 predictions on R (after G5, *exploratory*)

Written by `scripts/nsw_a5_shift.py` (plan 10) on 2026-12-31. Every number is *exploratory* and refers to R (CPS-SSA-1). The analysis follows the entry in `DEVIATIONS.md` committed before the load. A5 gets **no verdict** (spec §8.2).

Each fitted value, contrast, share and interval is an *estimate*. Settings and the ceiling are *assumption*s. Digests, counts and arithmetic checks are *closed form*.

Under Unequal, predicted dollar earnings have infinite posterior expectation (*closed form*, Plan 10, D12). This applies to the treated mean and both CPS earnings rows, for workers and for all men. Each draw gives a finite prediction. The dollar averages, contrasts, component shares and empirical dispersion summarize 4,000 retained draws per model, conditional on the recorded seeds and draw pairing. The recorded bias also describes this run. None of these summaries gives a finite posterior mean for Unequal dollar earnings. Posterior medians and other quantiles remain meaningful.

Under Frozen, predicted dollar earnings have a finite posterior mean and an infinite posterior variance (*closed form*, Plan 10, D18). This holds for the treated mean and both CPS earnings rows. The recorded Frozen SD in `a5_both.md` describes the retained draws. It does not estimate a finite posterior SD.

- Command `uv run python scripts/nsw_a5_shift.py` at git HEAD `44cdbed708bcc922fec551b841a6640217a6aa76`.
- Packages used were numpyro 0.22.0, jax 0.12.1, arviz 1.3.0, numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- One CPS load through `realdata.outcomes_thousands` added this row to `ACCESS_LOG.md`.
  - `| 2026-12-31T18:53:46+00:00 | cps | post-G5 exploratory A5 shift on R | granted | 44cdbed |`
- Raw SHA-256 digests match `SHA256SUMS`.
  - `data/raw/nsw/cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`
  - `data/raw/nsw/nswre74_control.txt` `a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5`
  - `data/raw/nsw/nswre74_treated.txt` `e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3`
  - `data/raw/nsw/psid_controls.txt` `73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc`
- R uses `region_cps.parquet` with pinned SHA-256 `ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8`.
- NUTS ran 4 sequential chains per model with 1,000 warmup draws and 1,000 retained draws each. JAX x64 was off.
- The fit and control-mean seeds were Frozen (20261213, 20261214) and Unequal (20261215, 20261216), as in `a5_both.md`. Frozen uses a common variance of log earnings. Unequal lets it vary with covariates.

## The split of the rise on R

We split only the change of \$1,485.57 in average predictions with equal weights on the 154 treated men.

The recorded predictions in `a5_both.md` (lines 57–58) use new Bayesian bootstrap weights on the treated men at each draw. The difference of the two medians is a separate comparison of distribution centers.

| Recorded summary | Frozen | Unequal | Change |
|---|---|---|---|
| Retained-draw average | \$6,359.69 | \$7,837.81 | \$1,478.12 |
| Posterior median | \$6,344.65 | \$7,826.61 | \$1,481.96 |

The printed bootstrap change minus the equal-weight change is −\$7.45. This difference reflects the weights and rounding of the printed averages.

Each prediction multiplies the probability of working, typical earnings for a worker (exp μ), and the adjustment for spread (exp(σ² / 2)). We pair draws in chain order and average each part’s contribution over all six orders of switching from Frozen to Unequal (Shapley split).

The lowest and highest chain averages describe the range across retained chains. Signed shares can be negative or exceed 100% when parts offset one another. We name the largest share only if it exceeds half and has no tie.

| Part | Change | Share | Lowest chain mean | Highest chain mean |
|---|---|---|---|---|
| participation | \$1.37 | 0.1% | −\$2.52 | \$6.44 |
| amount | \$556.80 | 37.5% | \$549.30 | \$571.66 |
| variance | \$927.40 | 62.4% | \$918.90 | \$934.61 |
| Total | \$1,485.57 | 100.0% | \$1,465.68 | \$1,508.04 |

| Treated men | Share of total |
|---|---|
| 15 largest rises | 18.3% |

The next table groups the treated men by earnings in 1974 and 1975. Each change is an average within the group.

| Years with earnings | Men | participation | amount | variance | Total |
|---|---|---|---|---|---|
| Neither year | 78 | \$3.08 | \$456.07 | \$1,380.64 | \$1,839.79 |
| At least one year | 76 | −\$0.39 | \$660.17 | \$462.24 | \$1,122.02 |

These averages cover all treated men and all draws. μ and σ² refer to the mean and variance of log earnings in thousands of dollars conditional on working.

| Model | P(works) | μ | σ² |
|---|---|---|---|
| Frozen | 0.707 | 1.552 | 1.064 |
| Unequal | 0.707 | 1.648 | 1.458 |

## Each model beside the CPS men's earnings

We use A2 odds weights on the same CPS men used to fit the models. Worker rows restrict both sides to men with positive earnings and rescale their weights to sum to one. Log earnings use thousands of dollars. The observed variance row averages squared residuals around each draw’s fitted log mean. The bounds give the central 90% interval for the weighted prediction across draws. They omit sampling variation in the observed CPS quantities.

The ceiling is \$25,564, just below the recorded maximum so that men at the maximum count (`re78_audit.md`, line 30). A ceiling gap can reflect sampling variation. On its own it cannot establish misfit or explain the shift.

| Model | Quantity | Observed | Predicted | 5% | 95% |
|---|---|---|---|---|---|
| Frozen | share with earnings | 0.673 | 0.697 | 0.664 | 0.729 |
| Frozen | mean log earnings, workers | 1.373 | 1.574 | 1.501 | 1.646 |
| Frozen | variance of log earnings, workers | 1.938 | 1.064 | 1.021 | 1.107 |
| Frozen | mean earnings, workers | \$7,401.69 | \$8,815.79 | \$8,236.49 | \$9,445.59 |
| Frozen | share at or above the ceiling, workers | 0.015 | 0.064 | 0.056 | 0.072 |
| Frozen | mean earnings, all | \$4,983.53 | \$6,101.90 | \$5,637.16 | \$6,606.98 |
| Unequal | share with earnings | 0.673 | 0.697 | 0.664 | 0.729 |
| Unequal | mean log earnings, workers | 1.373 | 1.668 | 1.595 | 1.740 |
| Unequal | variance of log earnings, workers | 2.013 | 1.401 | 1.279 | 1.538 |
| Unequal | mean earnings, workers | \$7,401.69 | \$10,917.46 | \$9,905.76 | \$12,056.65 |
| Unequal | share at or above the ceiling, workers | 0.015 | 0.095 | 0.081 | 0.109 |
| Unequal | mean earnings, all | \$4,983.53 | \$7,604.16 | \$6,818.22 | \$8,481.25 |

The equal-weight treated prediction minus the observed CPS mean equals the sum in brackets. The first compares predictions at different covariates. The second is the prediction gap on the weighted CPS men. Change subtracts Frozen from Unequal. The observed CPS mean has a bootstrap SD of \$466.369 (`estimates.md`, line 49).

| Model | Total | [Treated prediction − CPS prediction] | [CPS prediction − observed CPS mean] |
|---|---|---|---|
| Frozen | \$1,373.83 | \$255.45 | \$1,118.38 |
| Unequal | \$2,859.40 | \$238.76 | \$2,620.64 |
| Change | \$1,485.57 | −\$16.69 | \$1,502.26 |

## Reading

The change in the spread of earnings accounts for 62.4% of the change. The unequal-variance prediction is further from the observed CPS mean (absolute gaps of \$2,620.64 for unequal variance and \$1,118.38 for frozen variance). The observed mean has a bootstrap SD of \$466.369, so neither gap is exact.

The weighted CPS predictions change by \$1,502.26. When we subtract the signed gaps, the observed CPS mean cancels. This difference gives no independent confirmation of the shift.

The remainder of −\$16.69 measures how much the prediction change differs between the two covariate distributions (treated minus weighted CPS). The weighted aggregate alone cannot assess this remainder. A nonzero remainder need not indicate a lack of overlap.

The split describes how two fitted models differ. It measures no causal effect. Calibration cannot assess unmeasured confounding.

Both models use the same participation likelihood and prior. We therefore use the participation contribution as a finite-run diagnostic. Its size depends on the retained draws and their pairing. The shared model gives no guarantee that this dollar contribution has a finite posterior mean.

## Checks before the file was written

| Check on R | Result |
|---|---|
| Recorded bootstrap averages at six significant digits | Frozen 6359.69 and Unequal 7837.81 match `a5_both.md`. |
| A2 mean to the cent | 4983.53 matches `sharp_bounds.md`. |
| Endpoints | Both reproduce the fitted means for every draw and man within 1e-10 relative. |
| Addition | The parts and each pair of bracketed terms sum to their totals within \$0.01. |
| Files | The access log gained one granted CPS row. All processed parquet digests match. |
