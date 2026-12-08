# The prior predictive gate for the unequal-variance prior of R17 (after G5, *exploratory*)

Written by `scripts/nsw_a5_het_prior.py` (plan 5, Task 5, Step 3) on 2026-12-08. This is the check
behind the prior of plan 5, D3, which `a5_both.md` uses for its third fit on R. Every number here
is *exploratory*: the check ran after G5. No outcome is read: earnings are drawn from each prior
on the covariates of R alone, so the check writes no `ACCESS_LOG.md` row. No frozen value,
verdict, region file or earlier results file changes.

- Command: `uv run python scripts/nsw_a5_het_prior.py`.
- Run from git HEAD `1b7eefd3bf3ac30c53506c6f5c2a1a27493dd529`. The script and these results are committed on top of it.
- Packages: numpyro 0.22.0, jax 0.12.1, numpy 2.5.5, polars 2.1.0, scipy 1.18.1.
- Region: R (CPS-SSA-1), its 3,979 retained comparison men, through
  `region_frames.covariate_frame`, which holds no `re78`. Basis `CONFIG.phi_terms`.
  - `region_cps.parquet` `ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8` (*closed form*)
- Gate (plan 5, D3):
  "no heavier predictive tail than the frozen two-part prior".
  - Each prior draw gives earnings for every comparison man on R. The draw's tail is the 99th
    percentile of those earnings.
  - The gate compares that tail at the median draw and at the 95th-percentile draw. The
    unequal-variance prior passes at a seed when its tail is no higher than the frozen two-part
    prior's at both. Pass or fail uses the unrounded values.
- Frozen two-part prior (`a5.a5_two_part_model`, freeze §3.4):
  - logit intercept Normal(0.0, 2.5), logit
    coefficients Normal(0, 1.0);
  - amount intercept Normal(2.6137, 0.6593),
    amount coefficients Normal(0, 0.1832);
  - sigma HalfNormal(0.7326).
- Unequal-variance prior (`a5_het.a5_two_part_het_model`, plan 5, D3): the two-part prior, with
  log sigma_i = s0 + z_i @ s on the same standardized basis.
  - s0 ~ Normal(log 0.4941, 0.5), that is
    Normal(-0.7050, 0.5), centered at the median of the frozen
    HalfNormal(0.7326);
  - each slope ~ Normal(0, 0.05) per SD of its basis term.
- Draws: 1,000 prior predictive draws for each prior and seed, through
  `numpyro.infer.Predictive` with `jax.random.key(seed)`, x64 off.
  - Seeds: 20261206, 1, 2, 3 and 4. 20261206 is the pinned seed of the memo's A5 prior
    candidates check.
  - A float32 amount that overflows to infinity is kept above every finite amount (10^12 in
    \$1,000s).
- Labels: priors and seeds are *assumption*s. Tails and gaps are *estimate*s, and *exploratory*.

## The 99th percentile of earnings on R, in dollars (*estimate*s, *exploratory*)

Tails are at three significant figures. A gap is the unequal-variance tail minus the frozen one,
to the nearest \$100.

| seed | frozen, median draw | unequal variance, median draw | gap, median draw | frozen, 95th-percentile draw | unequal variance, 95th-percentile draw | gap, 95th-percentile draw | gate |
|---|---|---|---|---|---|---|---|
| 20261206 (pinned) | \$81,300 | \$79,900 | −\$1,300 | \$564,000 | \$413,000 | −\$151,200 | passes |
| 1 | \$76,900 | \$76,400 | −\$500 | \$485,000 | \$408,000 | −\$76,400 | passes |
| 2 | \$74,400 | \$74,300 | −\$100 | \$482,000 | \$375,000 | −\$106,500 | passes |
| 3 | \$74,500 | \$74,800 | \$300 | \$498,000 | \$380,000 | −\$118,200 | fails |
| 4 | \$78,500 | \$74,500 | −\$4,000 | \$489,000 | \$427,000 | −\$62,000 | passes |

On R, the gate passes at the pinned seed 20261206. It passes at seeds 1, 2 and 4. At seed 3 it fails: the unequal-variance tail is higher by \$300 in the median draw. (*estimate*s, *exploratory*.)
