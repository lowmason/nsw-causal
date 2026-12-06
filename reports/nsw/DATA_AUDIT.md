# NSW data audit, gate G0

Claude's first draft, for Lowell's review at Checkpoint L1. It answers the seven audit questions of spec §6.4. Each question has one section. A list of open items that need a primary source follows Q7. The closing section gives a recommendation for the §6.4 checkpoint. Lowell records the Q2 decision himself.

## How the audit was run

- **Notebook.** `uv run python notebooks/nsw_01_audit.py`, run on 2026-12-06 on top of commit `8a91446`. It took 2.2 s (*estimate*, one run). The tables below are transcribed from its output.
- **Covariates only.** Every frame comes from `nsw_causal.nsw.load_covariates`, which never parses column 10 (`re78`). The notebook calls no outcome loader. A search of the whole output for `re78` found 0 matches (*estimate*). `reports/nsw/ACCESS_LOG.md` did not change.
- **Data.** `(cd data/raw/nsw && shasum -a 256 -c SHA256SUMS)` printed `OK` for all four files. `wc -l` gave 185, 260, 15,992 and 2,490 lines (*estimate*s).
- **Seeds and versions.** Permutation test: `seed=20261205`, `n_perm=9999`. Polars 2.1.0, NumPy 2.5.5, JAX 0.12.1 and bartz 0.15.0, as locked in `uv.lock`.

## Labels

Every number carries a label, as the spec preamble asks.

- *estimate*: a number computed from the data files, including exact counts, or a number printed in a paper.
- *closed form*: a number that follows exactly from a formula or a definition.
- *assumption*: a reading or an inference that no data or primary text in this audit settles.
- *confirmed*: a statement read in the primary text during this audit, cited with its page.
- *confirm*: a statement from a secondary source, a tool summary, memory or an earlier session. Checking it is still open.

Page citations: the working papers print no page number on their table pages, so tables are cited by PDF page. Text is cited by printed page.

## Sources

| Source | Where | Status |
|---|---|---|
| Dehejia and Wahba (1999), NBER w6586 | `nber.org/system/files/working_papers/w6586/w6586.pdf` | Read: text pp. 2–3, Tables 1–3 (PDF pp. 19–21). The JASA version was not read |
| Dehejia and Wahba (2002), NBER w6829 | `nber.org/system/files/working_papers/w6829/w6829.pdf` | Read: note 5 (p. 11), text p. 15, Tables 1–3 (PDF pp. 25, 27, 28) |
| Dehejia (2005), reply, *J. Econometrics* 125, 355–364 | `users.nber.org/~rdehejia/papers/practical_pscore.pdf` | Read pp. 355–361. Searched pp. 362–364 for earnings timing |
| Calonico and Smith (2015), NBER conference draft of 14 August 2015 | `conference.nber.org/conf_papers/f83034/f83034.pdf` | Read the passages cited below |
| Smith and Todd (2005), *J. Econometrics* 125, 305–353 | DOI `10.1016/j.jeconom.2004.04.011` | **Not reachable.** The publisher returned 403. The open copy that OpenAlex lists (SSRN 286297) also returned 403 |
| LaLonde (1986), *AER* 76(4) | `jstor.org/stable/1806062` | **Not reachable.** JSTOR returned no text. OpenAlex lists no open copy |

No Imbens–Xu page, repository or tutorial was opened (spec §10).

## Q1. Counts, column order, Table 1 means and the published figures

**Answer.** The row counts, the column order and all 36 cells of Dehejia and Wahba's Table 1 reproduce (*estimate*s, detailed below). Each of the six published figures passes under one formula, in the nine-line script output below. The two CPS-1 standard errors come from two different papers.

### Counts

All counts are *estimate*s from the loader. They match spec §6.2.

| Sample | File | Rows | Spec §6.2 | Rows with `a = 1` |
|---|---|---|---|---|
| treated | `nswre74_treated.txt` | 185 | 185 | 185 |
| control | `nswre74_control.txt` | 260 | 260 | 0 |
| cps | `cps_controls.txt` | 15,992 | 15,992 | 0 |
| psid | `psid_controls.txt` | 2,490 | 2,490 | 0 |

### Column order

A headerless file cannot show its column order directly. The loader reads the first nine columns as `treat, age, educ, black, hisp, married, nodegree, re74, re75`. Four indirect checks agree with that order (*estimate*s):

- `a` is 1 for all 185 treated men and 0 in the other three files.
- `black`, `hisp`, `married` and `nodegree` hold only 0 and 1 in every sample.
- Age runs from 16 to 55. Schooling runs from 0 to 18 years. Earnings are never negative.
- The 36 Table 1 cells below match. A swap of two columns would break them.

### Covariate means beside Dehejia and Wahba (1999), Table 1

Source: NBER w6586, Table 1, "RE74 subset" rows, PSID-1 and CPS-1 (PDF p. 19). Each cell shows the printed value, then the loader mean. Printed values are *estimate*s from the paper. Loader means are *estimate*s from the files. A cell marked (t) matches only when the loader mean is cut off at the printed digit, not rounded.

| Covariate | Treated | Control | PSID-1 | CPS-1 |
|---|---|---|---|---|
| n | 185 / 185 | 260 / 260 | 2,490 / 2,490 | 15,992 / 15,992 |
| age | 25.81 / 25.816 (t) | 25.05 / 25.054 | 34.85 / 34.851 | 33.22 / 33.225 (t) |
| educ | 10.35 / 10.346 | 10.09 / 10.088 | 12.11 / 12.117 (t) | 12.02 / 12.028 (t) |
| black | 0.84 / 0.8432 | 0.83 / 0.8269 | 0.25 / 0.2506 | 0.07 / 0.0735 |
| hisp | 0.059 / 0.0595 | 0.1 / 0.1077 | 0.032 / 0.0325 (t) | 0.07 / 0.0720 |
| nodegree | 0.71 / 0.7081 | 0.83 / 0.8346 | 0.31 / 0.3052 | 0.29 / 0.2958 (t) |
| married | 0.19 / 0.1892 | 0.15 / 0.1538 | 0.87 / 0.8663 | 0.71 / 0.7117 |
| re74 | 2,096 / 2,095.57 | 2,107 / 2,107.03 | 19,429 / 19,428.75 | 14,016 / 14,016.80 (t) |
| re75 | 1,532 / 1,532.06 | 1,267 / 1,266.91 | 19,063 / 19,063.34 | 13,650 / 13,650.80 (t) |

- 28 cells round to the printed value, 8 match only by truncation, and none differs (*estimate*).
- The truncated cells are printed rounded in w6829 Tables 2 and 3 (PDF pp. 27–28): for example 33.23, 12.03, 0.30, 14017 and 13651 for CPS. So the files match both papers up to how each paper displays digits (*estimate*).
- w6829 is not consistent either. Its Table 2 prints 2095 for treated RE74, where w6586 prints 2,096 (*estimate*).
- Table 1 has no `u74` or `u75` column. Q3 covers the shares that w6829 prints.

### Published figures: the G0 pass/fail script

`scripts/nsw_g0_reproduce.py` ran once on the real files, at head `f265f0d`. The script that ran is the one committed in `176250b`. The access log records the run as granted at 2026-12-06T04:35:41Z. A check passes when the statistic, rounded to the nearest dollar, equals the published figure. Its nine lines, verbatim:

```
PASS experimental difference 1794
FAIL experimental SE 633 (unequal variances)
PASS experimental SE 633 (pooled)
PASS CPS-1 unadjusted -8498
PASS PSID-1 unadjusted -15205
PASS CPS-1 SE 583 (unequal variances)
FAIL CPS-1 SE 583 (pooled)
FAIL CPS-1 SE 712 (unequal variances)
PASS CPS-1 SE 712 (pooled)
```

- The three point figures reproduce: $1,794, −$8,498 and −$15,205 (published *estimate*s).
- Each SE target passes under exactly one formula. 633 and 712 pass under the pooled-variance formula. 583 passes under the unequal-variance formula (published *estimate*s, checked by the script).

**Which table each CPS-1 SE comes from** (*confirmed*, read in the working papers):

- **712** is in DW (1999), w6586 Table 2, Panels B and C, column (1), CPS-1 row (PDF p. 20). It is also in Table 3, column (1), CPS-1 row (PDF p. 21).
- **583** is in DW (2002), w6829 Table 2, "Full CPS" row, column "Treatment effect (diff. in means)" (PDF p. 27). Note C of that table says the SE in the last two columns applies to the treatment effect. The text on p. 15 gives the −$8,498 without its SE.
- Both papers print the experimental $1,794 with SE 633. In w6586 it is in the NSW row of Table 2, Panels B and C, column (1) (PDF p. 20), and of Table 3, column (1) (PDF p. 21). In w6829 it is in the NSW row of Tables 2 and 3, treatment-effect column (PDF pp. 27–28).
- Reading (*estimate*, an inference from the pass/fail pattern): DW 1999 used pooled-variance SEs for these differences. DW 2002 used an unequal-variance SE for the CPS comparison. The reference list's 712 is the DW 1999 figure.

**PSID-1 SE, not checked.** The papers print it three ways: 1155 (w6586 Table 2), 1154 (w6586 Table 3) and 657 (w6829 Table 3, PDF p. 28). These are published *estimate*s. The pass/fail script checks no PSID-1 SE, and it is not rerun for G0.

### PSID-1 count gap and the CPS-1 definition

- LaLonde reports 2,493 PSID-1 men. The DW file and w6586 Table 1 have 2,490 (*estimate*). The LaLonde figure is in spec §6.2. LaLonde was not read in this audit, so it is *confirm* here.
- w6586 Table 1, note c, says PSID-1 to PSID-3 and CPS-1 "are identical to those used in Lalonde" (*confirmed*, PDF p. 19). That note conflicts with the gap of 3 men. The cause is unknown.
- The same note defines CPS-1 as all CPS men under 55. It omits the labor-force and income rules that spec §6.2 records from LaLonde (*confirmed* for the note). Whether the file applies those rules cannot be checked from covariates alone.
- Both comparison files hold men aged 55, the maximum age in CPS-1 and in PSID-1 (*estimate*). "Under 55" may refer to age at another date. The cause is unknown (*assumption*).

## Q2. RE74 and RE75 relative to each man's assignment month

**Answer.** The sources disagree on the clock. Under every reading, each man's RE74 and RE75 windows end before his own assignment month. The assignment-relative readings do so by definition. The calendar-year readings do so because calendar 1975 ends before January 1976, the earliest assignment in the sample. No source read here places any month of RE75 after a man's assignment. The Smith–Todd text could not be read, so the RE74 timing stays *confirm*.

### What each source says

| Reading | Source | Status |
|---|---|---|
| REx is earnings in calendar year 19x | DW (1999), w6586 Table 1 notes (PDF p. 19). DW (2002), w6829 data legend below Table 1 (PDF p. 25) | *confirmed* that the papers say so |
| Re74 and Re75 are earnings one and two years before treatment | Dehejia (2005), Table 2 notes, p. 359. A search of pp. 355–364 found no other statement on timing | *confirmed* that the paper says so |
| "1974" is earnings in months 13 to 24 before random assignment | Calonico and Smith (2015), p. 17, following Smith and Todd (2005) | *confirm*: secondary. Smith and Todd not read |
| RE75 is earnings in calendar year 1975 | Calonico and Smith (2015), p. 21 | *confirm*: secondary |
| "Real earnings 24 months before training" is 2,096 (treated) and 2,107 (control) | DW (2002), w6829 Table 1 (PDF p. 25) | *confirmed* |
| "Real earnings 12 months before training" is 1,689 and 1,425 | Same table | *confirmed* |

The w6829 table gives the strongest evidence. Its "24 months before training" means equal the RE74 means to the dollar (2,096 and 2,107 in w6586 Table 1, 2,095.57 and 2,107.03 from the loader). Its "12 months before training" means do **not** equal the RE75 means (1,532 and 1,267). So the RE74 column is an assignment-relative variable, and RE75 is not the 12 months before assignment (*estimate*, an inference from matching means).

Two readings remain consistent with all of this:

- RE74 is earnings in months 13 to 24 before assignment (*confirm*). The w6829 match supports it, and Calonico and Smith state it.
- RE75 is calendar-year 1975 earnings (*confirm*). Calonico and Smith state it, and w6829 rules out the 12 months before assignment.

Dehejia's 2005 note conflicts with the second point and with DW's own calendar-year notes. His reply does not respond to the Smith–Todd timing claim in the pages read.

### Do RE74 or RE75 include months after assignment?

No, under any reading above. The test is each man's own assignment month, not one date for the whole sample. Under an assignment-relative reading, a late assignee's windows reach into 1976 or 1977. For a July 1977 assignee, months 13 to 24 before assignment run from mid-1975 to mid-1976, and "one year before" runs from mid-1976 to mid-1977 (*closed form*, from the dates). Both still end before his own assignment.

- An assignment-relative variable (months 13 to 24, or "one and two years before") ends before that man's assignment by its definition (*closed form*). Its reference point is random assignment, not program entry. w6829 Table 1 reports the "before training" means for the controls too, who had no training (*confirmed*, PDF p. 25). The baseline interview covers the two years before random assignment (Calonico and Smith, p. 5, note 3, *confirm*).
- A calendar-year variable for 1974 or 1975 ends in December 1975. LaLonde's sample holds men assigned from January 1976 to July 1977 (DW 1999, p. 3, *confirmed* that DW say so). So calendar 1975 ends before the earliest assignment, and therefore before every man's own assignment (*closed form*, given that date range).
- One gap remains. Assignment months were not in the public file. Calonico and Smith rebuild them from the site unemployment rates recorded before each interview, and say this replicates LaLonde's work (p. 10, note 12, *confirm*). An error at the January 1976 boundary is the only route found for a post-assignment month in RE75 (*assumption*).

Smith and Todd's text could upgrade the RE74 timing from *confirm* to *confirmed*. It cannot change the answer above, because under each candidate reading every man's windows already end before his own assignment.

### What this means for the placebo

- **Experimental contrast.** RE75 is pre-assignment, so assignment cannot change it. The placebo's true value is zero for the treated-against-control contrast (*assumption*: no anticipation of a lottery not yet held).
- **Observational contrast.** Zero there needs exchangeability for RE75 given the placebo covariates (D6). DW's sample rule works against it, under the readings above. Calonico and Smith report that DW keep a man with non-zero "1974" earnings only if he was assigned in January to April 1976 (p. 17, *confirm*). So every DW man assigned later has RE74 equal to zero by selection.
- For a man assigned between May 1976 and July 1977, months 13 to 24 before assignment overlap calendar 1975 by 4 to 12 months (*closed form*, from the dates). He was kept only if he earned nothing in that window. So the sample rule pushes his RE75 toward zero. No comparison man is selected this way.
- The expected sign is negative: NSW RE75 below the comparison prediction, even if 1978 exchangeability held (*assumption*). The placebo can then fail for a reason that has nothing to do with D1.
- The data agree with this but do not prove it. Among men with zero RE74, the share with zero RE75 is 0.83 (treated) and 0.88 (control), against 0.62 (CPS-1) and 0.75 (PSID-1) (*estimate*s, table below). NSW men also have weaker earnings records in general, which could explain the gap too.

| Sample | Men with RE74 = 0 | Of them, RE75 = 0 | Share | Men with RE74 > 0 | Of them, RE75 = 0 |
|---|---|---|---|---|---|
| treated | 131 | 109 | 0.832 | 54 | 2 |
| control | 195 | 171 | 0.877 | 65 | 7 |
| CPS-1 | 1,913 | 1,181 | 0.617 | 14,079 | 567 |
| PSID-1 | 215 | 162 | 0.753 | 2,275 | 87 |

All counts and shares are *estimate*s.

### What this means for the comparison with calendar-year earnings

- **RE74.** For NSW men it covers months 13 to 24 before assignment. That runs from calendar 1974 for January 1976 assignees to mid-1975 through mid-1976 for July 1977 assignees (*closed form*, given the *confirm* reading). CPS-1 and PSID-1 RE74 is calendar 1974. Matching on RE74 therefore matches different calendar periods for late assignees (*assumption*).
- **`u74`.** On the NSW side, `u74 = 1` partly marks the assignment cohort: every late assignee has it by selection. On the comparison side it marks zero earnings only. Balancing `u74` across samples balances a mix of cohort and earnings (*assumption*, from the *confirm* rule).
- **RE75.** All three sources use calendar 1975 under the readings above, so the clocks align (*confirm*). The sources still differ: interviews for NSW, Social Security records for CPS, a household survey for PSID. The NSW baseline interview covers only the two years before assignment (Calonico and Smith, p. 5, note 3, *confirm*). For a 1977 assignee, part of calendar 1975 lies more than 24 months back. How LaLonde filled those months is unknown (*confirm*).
- **A6.** Its pre-trend check uses RE75 − RE74. For late assignees RE74 is zero, so the check reduces to RE75. The mechanical drop in RE75 also raises ΔY = RE78 − RE75 for them, which pushes A6 upward on top of the dip (*assumption*). These points belong in the G1 threat table row on DW's sample rule and in D1 and D6.

## Q3. Zeros in RE74 and RE75, and the Social Security ceiling

**Answer.** NSW men mostly have zero earnings history, comparison men mostly do not. The ceiling is plainly visible: about one CPS-1 man in five sits at one value in each year (*estimate*s, detailed below).

### Zeros

All counts and shares are *estimate*s from `zero_counts`.

| Sample | RE74 zeros | Share | RE75 zeros | Share |
|---|---|---|---|---|
| treated | 131 | 0.708 | 111 | 0.600 |
| control | 195 | 0.750 | 178 | 0.685 |
| CPS-1 | 1,913 | 0.120 | 1,748 | 0.109 |
| PSID-1 | 215 | 0.086 | 249 | 0.100 |

**A cross-check on DW (2002).** w6829 prints columns headed U74 and U75, "1 if unemployed" (Tables 2 and 3, PDF pp. 27–28). The printed values are not one quantity (*estimate*s):

- NSW (0.29, 0.40) and CPS (0.88, 0.89) match the share with **non-zero** earnings: 0.292 and 0.400, then 0.880 and 0.891.
- PSID (0.10, 0.09) matches the **zero** shares with the two years swapped: 0.086 for RE74 and 0.100 for RE75.

This project defines `u74` and `u75` as 1 when that year's earnings are zero (spec §6.2), and keeps that definition.

### Social Security ceiling

Source: `ceiling_mass`. All counts and maxima are *estimate*s.

| Column | CPS-1 maximum | CPS-1 men at the maximum | Share of 15,992 | NSW and PSID-1 |
|---|---|---|---|---|
| RE74 | $25,862.32 | 3,052 | 0.191 | 1 man at each sample's maximum |
| RE75 | $25,243.55 | 3,007 | 0.188 | 1 man at each sample's maximum |

- No CPS-1 man lies within $1 below the maximum without being at it. The mass sits at one exact value (*estimate*).
- The CPS-1 maxima are 1.959 and 1.790 times the nominal Social Security taxable maxima of $13,200 (1974) and $14,100 (1975). Those ratios are close to the rise in consumer prices from 1974 and 1975 to 1982, about 1.96 and 1.79. The taxable maxima and the price figures are from memory (*confirm*). The ratios themselves are *estimate*s.
- So the CPS-1 RE74 and RE75 columns are top-coded at the deflated cap. Earnings above the cap are unknown for about 19% of CPS-1 men in each year (*estimate*).
- LaLonde's 21% is for all men in the CPS-SSA file in 1976 (spec §6.2, *confirm* in this audit). It is not the same population or year, so it does not check these shares.
- Whether censored CPS-1 men matter depends on how many fall inside region R. That is a design-stage diagnostic (spec §7.2).

The same questions for 1978 earnings wait until G3.

## Q4. Balance within the 445 NSW men

**Answer.** The joint test rejects balance at the 5% level, but only just (*estimate*, detailed below). One covariate, `nodegree`, drives most of it. Its gap is already present in LaLonde's full sample.

`permutation_balance` on the ten BART covariates (age, educ, black, hisp, married, nodegree, re74, re75, u74, u75), with `n_perm=9999` and `seed=20261205`:

- Hotelling's T² = 20.47 (*estimate*).
- Permutation p = 0.0327 (*estimate*). Its Monte Carlo standard error is about 0.0018, from √(p(1 − p)/n_perm) (*closed form* formula, *estimate* value).

Per-covariate gaps, sorted by size. "Std. diff." is the difference over the root mean of the two arm variances. "z" is the difference over its unequal-variance standard error. The z values are marginal and not adjusted for multiplicity. All are *estimate*s.

| Covariate | Treated | Control | Difference | Std. diff. | z |
|---|---|---|---|---|---|
| nodegree | 0.708 | 0.835 | −0.127 | −0.30 | −3.11 |
| u75 | 0.600 | 0.685 | −0.085 | −0.18 | −1.83 |
| hisp | 0.059 | 0.108 | −0.048 | −0.17 | −1.86 |
| educ | 10.35 | 10.09 | 0.26 | 0.14 | 1.44 |
| age | 25.82 | 25.05 | 0.76 | 0.11 | 1.11 |
| u74 | 0.708 | 0.750 | −0.042 | −0.09 | −0.97 |
| married | 0.189 | 0.154 | 0.035 | 0.09 | 0.97 |
| re75 | 1,532 | 1,267 | 265 | 0.08 | 0.87 |
| black | 0.843 | 0.827 | 0.016 | 0.04 | 0.46 |
| re74 | 2,096 | 2,107 | −11 | −0.002 | −0.02 |

What the result says:

- DW (1999, p. 3) state that none of the arm differences in their Table 1 is statistically significant (*confirmed* that they say so). The `nodegree` gap, with z = −3.11, contradicts that at conventional levels (*estimate*).
- The gap is not created by the DW subset. In LaLonde's full sample, DW's Table 1 shows `nodegree` 0.73 (treated) against 0.81 (control) (*estimate*s, w6586 PDF p. 19).
- Assignment timing looks balanced. w6829 Table 1 gives mean assignment month 18.49 (SE 0.36) for treated and 17.86 (SE 0.35) for controls, counted back from January 1978 (*estimate*s, PDF p. 25). The difference, 0.63 months, has z ≈ 1.25 (*estimate*).
- DW's rule uses only pre-assignment facts, applied the same way in both arms. It cannot by itself create imbalance in expectation (*assumption*: the rule was applied without regard to arm).
- Two explanations remain. The first is chance: p is about 1 in 30 under the null (*estimate*). The second is an exclusion after assignment that differs by arm (Q5).
- With the asymmetric rule, `u74` balance across arms is balance on a mix of cohort and zero earnings (Q2). It is balanced here (z = −0.97, *estimate*).

The design review (`reports/nsw/causal-design.md`, §1) says that imbalance beyond chance makes τ_R conditional and calls for a regression-adjusted benchmark. Spec §8.2 already reports one beside the unadjusted benchmark, as a check. Whether this result raises its role is Lowell's call at G1.

## Q5. Who is missing from LaLonde's male sample

**Answer.** Not settled. LaLonde (1986) could not be read in this audit, so every statement here is *confirm*.

- Spec §6.2 records, from a 2026-12-05 reading of a scanned copy, that LaLonde excludes men who were in Supported Work in January 1978 or who entered before January 1976 (*confirm* in this audit).
- `causal-design.md` records, from the same reading, that men without complete 1978 earnings were excluded (LaLonde, note 10, *confirm*).
- Calonico and Smith (p. 5, note 3, *confirm*) report that the 27th-month interview was scheduled for only 65% of participants. The 36th-month interview was scheduled for 24% of non-AFDC participants. They say response rates were an issue and point to LaLonde's discussion.

Could the missing men differ by arm?

- **Interview schedule.** It depended on the assignment date. Randomization balanced dates across arms, so schedule-driven gaps should not differ by arm (*assumption*).
- **Response.** Treated men in the program may have been easier to find than controls. If so, complete 1978 earnings would be more common among the treated (*assumption*).
- **The January 1978 rule.** Only treated men can be "in Supported Work". If LaLonde dropped those men with no matching rule for controls, the arms differ by a selection after assignment (*assumption*). The dropped men would be late assignees with long program stays. This is the first thing to check in LaLonde's text.

Any of these could also explain part of the Q4 imbalance.

## Q6. Cost per trainee for the non-AFDC groups

**Answer.** Not settled. LaLonde (1986) could not be read.

- The recalled figure is about $6,800 per trainee (spec §6.4, *confirm*). Its dollar year is unknown.
- Calonico and Smith (p. 5) give about $14,000 per participant in direct operating costs, in 1997 dollars (*confirm*). That covers all participants, counts only direct operating costs and uses another dollar year. It is **not** a substitute for LaLonde's figure.

The margin δ (spec §8.2) needs the LaLonde figure and its dollar year before the G1 memo.

## Q7. bartz check

**Answer.** All three checks pass. bartz stays, and the `stochtree` fallback is not needed. Source: Task 6, one CPU run on 2026-12-06 (*estimate*s unless marked).

- **Install.** bartz 0.15.0 installs with the §4 pins and is locked in `uv.lock`.
- **Import path.** `from bartz.BART import mc_gbart`.
- **Fit.** `mc_gbart(type='pbart')` through `fit_membership_bart`, on 16,437 rows (185 treated, 260 control, 15,992 CPS-1) and the ten BART covariates. Settings: seed 20261205, 1,000 kept draws and 1,000 burn-in iterations per chain, 4 chains, 50 trees, thinning 10.
- **Time and memory.** 52.96 s wall for the whole command, 51.2 s for the fit alone. Peak memory (max RSS) 1,046,003,712 bytes, about 1.0 GB. Draws array shape (4000, 16437).
- **`y_train`.** It accepts bool, int64, float32 and float64, with identical fits. bartz annotates it as float32. `fit_membership_bart` passes float32 0/1.
- **Shapes.** `x_train` is (n, p), rows by features. `prob_train` is (draws, n).
- **Chains.** bartz's `ndpost` is the total over all chains. `fit_membership_bart` passes `ndpost * chains` with `mc_cores=chains`.
- **Devices.** JAX saw one CPU device, so the 4 chains ran on it. Setting `jax_num_cpu_devices` may speed this up (untested).
- **A first look.** 0.6404 of the 445 NSW men have posterior-mean membership probability above 0.5. That is not the trimming rule (spec §7.2: c = 0.9, q = 0.5). Region R is built later, at the design stage.

## Open items that need a primary source

- Smith and Todd (2005), data section: the RE74 and RE75 definitions and DW's rule. Needs library access.
- LaLonde (1986): the exclusions by arm (Q5), note 10, the non-AFDC cost per trainee and its dollar year (Q6), and the 2,493 PSID-1 count (*confirm*).
- DW (1999), JASA version: whether its Tables 1–3 match w6586.
- The nominal Social Security taxable maxima for 1974 and 1975, and the deflator LaLonde used.

## Q2 recommendation for the §6.4 checkpoint

**Recommendation: `default`.** Keep the spec's design as written: RE75, RE75² and `u75` stay in the basis φ, the placebo outcome stays RE75 on its own region R_P, and A6 and scenario (g) stay in.

Q2 stays *confirm*, because Smith and Todd (2005) could not be reached. The spec's "default rule" (spec §6.4, "Checkpoint between G0 and G1", line 188) applies only when RE75 is found to include post-assignment months, and it is the same thing as Task 8's `re75_post` case. Task 8's `default` means the spec as written. Lowell decides.

Reasons:

1. The §6.4 rule applies when Q2 finds that RE75 includes months after assignment for some NSW men. No source read here says so. Under every reading found, each man's RE74 and RE75 windows end before his own assignment month. The assignment-relative readings do so by definition. The calendar-year readings do so because calendar 1975 ends before January 1976, the earliest assignment in LaLonde's sample (Q2). This per-man test is the one the §6.4 trigger asks about, so the corrected premise does not weaken the recommendation.
2. The missing Smith–Todd text blocks only an upgrade of the RE74 timing from *confirm* to *confirmed*. It does not block the case choice, because under each candidate reading every window ends before the man's own assignment.
3. `re75_post` would move the placebo to RE74. Under the Calonico–Smith account of DW's rule, RE74 is zero by selection for every man assigned after April 1976. That placebo would be worse than the RE75 one, not better.

Caveat for Lowell at Checkpoint L1: the DW rule likely pushes NSW RE75 down for late assignees (Q2). That does not trigger §6.4, but it changes what a failed placebo means, and it adds an upward push to A6. It belongs in the G1 memo, D6 and the threat table.
