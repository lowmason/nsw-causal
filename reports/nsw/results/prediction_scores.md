# Proposed scores of Lowell's real-data predictions

This file holds Claude's proposed scores for the three real-data predictions in `reports/nsw/DESIGN_MEMO.md`, section 5, "Real data". Every score is a proposal. Lowell rules on each one. The memo and the freeze are not changed by this file.

The readings that turn each prediction into a hit or a miss are the plan's default G11 (`specs/plans/2-nsw-benchmark-spec.md`). They are Claude's proposals too. Numbers carry the project labels *estimate*, *closed form* and *assumption*.

Item 2 was scored at G4, when the placebo ran. Lowell ruled on it at L7. Items 1 and 3 were scored at G5 step 6, when the benchmark ran. Lowell ruled on them at L8.

## Item 2: observational placebo (Claude's proposal; Lowell ruled hit at L7)

### The prediction

Memo section 5, "Real data", item 2, as Lowell wrote it:

> 2. **Observational placebo: I predict a negative A2 placebo contrast on $R_P$**, using the approved basis that excludes `re75`, `re75_2` and `u75`. G2 will score this sign prediction. I make no prediction that the placebo will fail. Whether it passes follows the decision rule in section 4, and a negative contrast alone does not decide that: a negative estimate can be small and precise enough to pass.
>    After adjustment for demographics and RE74, I expect NSW men still to have lower RE75 than the comparison men reconstructed by the primary arm. Recent-earnings selection and the DW subsample rule both support that prediction. Dropping `re75`, `re75_2` and `u75` prevents those differences from being balanced away mechanically.
>    A failed placebo would not by itself establish bias in the 1978 levels estimates: its outcome, conditioning set and retained region differ. The experimental treated-versus-control placebo remains centered at zero under randomization.
>    (Memo §1.4; §2, rows 2 and 11; D6 and N6.)

### The reading

Plan default G11: item 2 is a hit when the A2 placebo point estimate $\widehat\Delta_P$ is below zero. Its verdict under freeze §4 is an observation. It does not change the score.

The item says that G2 will score the sign. Lowell ruled otherwise on 2026-12-06 (memo, "Prediction scoring", "Real data"; freeze §4): the sign is scored at G4, when the placebo runs. This file follows that ruling.

### The figures

All figures are *estimate*s in dollars of RE75 (1982 dollars). They come from `reports/nsw/results/placebo.md`, written by `uv run python notebooks/nsw_03_placebo.py`. The run uses region $R_P$ (154 treated men, 207 experimental controls, 6,547 CPS men), 2,000 stratified bootstrap replicates and seed 20261209 (*assumption*s, freeze §6.2). No outcome was loaded.

| Quantity | Value |
|---|---|
| $\widehat\Delta_P$, A2 placebo contrast (point) | -\$1,379 |
| 90% interval $[L_P, U_P]$ | [-\$2,166, -\$687] |
| 95% interval | [-\$2,334, -\$563] |
| Bootstrap SD | \$452 |
| Failed A2 replicates | 0 of 2,000 |
| Verdict, freeze §4 rule with $\delta_P$ = \$1,000 | inconclusive |
| Treated mean of RE75 | \$1,774 |
| A2-weighted comparison mean of RE75 | \$3,153 |
| Unweighted comparison mean of RE75 (context) | \$7,965 |
| Kish ESS of the A2 weights | 148.35 (of 6,547 comparison men) |
| Largest A2 weight share | 0.0305 |
| Experimental contrast (treated minus controls) | +\$228 |
| Its 90% interval | [-\$348, \$807] |
| Its 95% interval | [-\$482, \$915] |

### Proposed score: hit

Ruling (Lowell, L7, 2026-12-07): hit.

The point estimate $\widehat\Delta_P$ is -\$1,379. It is below zero, so the sign prediction is a hit under G11.

### Observations (they do not change the score)

- Both the 90% interval and the 95% interval lie below zero. A stricter reading, "the interval excludes zero on the negative side", would also give a hit.
- The verdict is inconclusive. $L_P$ = -\$2,166 is below $-\delta_P$ = -\$1,000, so the pass rule fails. $U_P$ = -\$687 is above $-\delta_P$, so the material-discrepancy rule fails. The interval reaches past the tolerance on one side only.
- The item says Lowell makes no prediction that the placebo will fail, and that a negative contrast alone does not decide the verdict. The result is consistent with both statements: the placebo did not pass, and it did not show a material discrepancy.
- The item expects NSW men to have lower RE75 than the comparison men that A2 reconstructs. The treated mean (\$1,774) is below the A2-weighted comparison mean (\$3,153).
- The experimental contrast is +\$228. Its 90% and 95% intervals both contain zero. This agrees with the item's statement that the experimental placebo stays centered at zero under randomization.
- The placebo is a pre-registered diagnostic, not a blinded test (spec §8.3 step 2). RE75 was a covariate, so its values were visible during design.

## Item 1: sign of the unadjusted bias (Claude's proposal; Lowell ruled hit at L8)

### The prediction

Memo section 5, "Real data", item 1, as Lowell wrote it:

> 1. **Sign of the unadjusted bias: negative.**
>    I predict $b_0<0$: the unweighted comparison mean on $R$ will exceed the experimental controls' mean on the same region, making A0's ATT too low. The documented differences in earnings history and selection into NSW support this expectation. I expect those differences to dominate the opposing upward contributions from a transitory dip and, for CPS, the earnings ceiling.
>    (Memo §2; D3.)

### The reading

Plan default G11: item 1 is a hit when the point estimate of A0's $\hat b$ on R is below zero. Whether its 95% interval excludes zero is an observation. It does not change the score.

### The figures

All figures are *estimate*s in dollars of RE78 (1982 dollars). They come from `reports/nsw/results/benchmark.md`, written by `uv run python notebooks/nsw_07_benchmark.py`. The run uses region R (154 treated men, 204 experimental controls, 3,979 CPS men), 2,000 stratified bootstrap replicates and seed 20261209 (*assumption*s, freeze §6.2). $\hat b$ is the arm's ATT minus the benchmark, so for A0 it is the retained control mean minus the unweighted comparison mean.

| Quantity | Value |
|---|---|
| Retained control mean | \$4,872 |
| Unweighted CPS mean on R (A0 control mean) | \$8,887 |
| $\hat b_0$, A0 bias (point) | -\$4,016 |
| 90% interval | [-\$4,693, -\$3,347] |
| 95% interval | [-\$4,814, -\$3,143] |
| Bootstrap SD | \$411 |
| Failed A0 replicates | 0 of 2,000 |
| Benchmark (treated mean minus control mean) | \$2,037, 95% interval [\$593, \$3,624] |

### Proposed score: hit

Ruling (Lowell, L8, 2026-12-07): hit.

The point estimate $\hat b_0$ is -\$4,016. It is below zero, so the sign prediction is a hit under G11.

### Observations (they do not change the score)

- The 95% interval lies below zero. A stricter reading, "the interval excludes zero on the negative side", would also give a hit.
- The item's mechanism is that the unweighted comparison mean exceeds the controls' mean. It does: \$8,887 against \$4,872.
- A0 gets no verdict (spec §8.2). This score is not a verdict.
- The item expects the downward differences to dominate the upward contributions of the dip and the CPS ceiling. This run gives the total bias only. It does not split it into those parts.

## Item 3: least-trusted arm (Claude's proposal; Lowell ruled miss at L8)

### The prediction

Memo section 5, "Real data", item 3, as Lowell wrote it:

> 3. **Least-trusted arm: A0 overall.**
>    It makes no adjustment for the documented differences between the NSW and comparison populations.
>    Among the adjusted arms, I trust A6 least. Its conditional parallel-trends assumption is directly threatened by selection on a transitory earnings dip, the DW subsample rule and differences in earnings measurement and timing. Removing stable level differences is useful, but those mechanisms can create different untreated earnings changes.
>    (Memo §2, rows 2–5 and 11; D3, A6 note.)

### The reading

Plan default G11: item 3 is a hit when |$\hat b$| of A0 is the largest of all arms, and |$\hat b$| of A6 is the largest among A1–A6. A5 enters by its posterior mean. Each ordering is shown with its intervals. Both parts must hold for a hit.

### The figures

All figures are *estimate*s in dollars of RE78 (1982 dollars), from `reports/nsw/results/benchmark.md`. A0 to A4 and A6 come from the shared stratified bootstrap (2,000 replicates, seed 20261209). A5 comes from the two-part model that G4 selected, refitted in step 6 with G4's seeds (20261213, 20261214). Its control-mean summary reproduced `a5.md` at six significant digits. The A5 row is the retained control mean minus each posterior control-mean draw, with the control mean held fixed. Its interval is a posterior interval, not on the footing of the others, and A5 gets no verdict (spec §8.2).

Arms ordered by |$\hat b$|, largest first:

| Rank | Arm | $\hat b$ (point) | \|$\hat b$\| | 90% interval | 95% interval |
|---|---|---|---|---|---|
| 1 | A0 | -\$4,016 | \$4,016 | [-\$4,693, -\$3,347] | [-\$4,814, -\$3,143] |
| 2 | A5 (posterior mean) | -\$1,488 | \$1,488 | [-\$2,233, -\$795] | [-\$2,401, -\$670] |
| 3 | A1 | -\$737 | \$737 | [-\$1,539, \$83] | [-\$1,687, \$263] |
| 4 | A3 | -\$383 | \$383 | [-\$1,280, \$538] | [-\$1,467, \$731] |
| 5 | A4 | -\$372 | \$372 | [-\$1,354, \$617] | [-\$1,587, \$807] |
| 6 | A6 | \$193 | \$193 | [-\$722, \$1,154] | [-\$900, \$1,305] |
| 7 | A2 | -\$112 | \$112 | [-\$1,071, \$899] | [-\$1,259, \$1,050] |

### Proposed score: miss (first part hit, second part miss)

Ruling (Lowell, L8, 2026-12-07): miss.

- First part, A0 least trusted overall: hit. |$\hat b$| of A0 (\$4,016) is the largest of all seven arms.
- Second part, A6 least trusted among the adjusted arms: miss. |$\hat b$| of A6 (\$193) is the second smallest of the six adjusted arms. A5 (\$1,488) has the largest, then A1 (\$737).

G11 needs both parts, so the proposed score is a miss. Lowell may prefer to score the two parts separately.

### Observations (they do not change the score)

- Without A5, the second part is still a miss: among A1–A4 and A6, A1 has the largest |$\hat b$| and A6 ranks fourth of five.
- The ordering among A1–A4 and A6 is weak. Their 95% intervals all contain zero and overlap widely. A0's interval lies wholly below every other arm's point estimate.
- A2 and A6, the two arms with a verdict, both "agree within δ" (δ = \$3,400) and neither is "inconsistent".
- The prediction is about trust in an assumption, while the reading scores the size of one realized bias. A6's assumption can be fragile even when its bias in this sample is small.
- G12: spec §5.1 expects A6 to be biased upward and the levels arms downward. A6's point $\hat b$ is positive (\$193) and A1–A4's are negative, but every one of those intervals contains zero. Lowell's threat-row-2 ruling expects $b > 0$ for the levels arms from the dip alone. The report (Task 10) states both expectations.
