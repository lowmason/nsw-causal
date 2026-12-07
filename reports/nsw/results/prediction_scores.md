# Proposed scores of Lowell's real-data predictions

This file holds Claude's proposed scores for the three real-data predictions in `reports/nsw/DESIGN_MEMO.md`, section 5, "Real data". Every score is a proposal. Lowell rules on each one. The memo and the freeze are not changed by this file.

The readings that turn each prediction into a hit or a miss are the plan's default G11 (`specs/plans/2-nsw-benchmark-spec.md`). They are Claude's proposals too. Numbers carry the project labels *estimate*, *closed form* and *assumption*.

This version holds item 2, scored at G4 when the placebo ran. Items 1 and 3 are added later, when their figures exist. Lowell rules on item 2 at L7 and on items 1 and 3 at L8.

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
