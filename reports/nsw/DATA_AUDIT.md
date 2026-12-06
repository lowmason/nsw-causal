# NSW data audit, gate G0

Claude's first draft, for Lowell's review at Checkpoint L1. It answers the seven audit questions of spec §6.4. Each question has one section. A list of open items that still need a primary source follows Q7. The closing section gives a recommendation for the §6.4 checkpoint. Lowell records the Q2 decision himself.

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

Page citations: NBER w6586 and w6829 print no page number on their table pages, so tables are cited by PDF page. Text is cited by printed page, with the PDF page where it helps. PDFs of all papers are in `specs/pdfs/` (untracked).

## Sources

| Source | Where | Status |
|---|---|---|
| Dehejia and Wahba (1999), NBER w6586 | `nber.org/system/files/working_papers/w6586/w6586.pdf` | Read: text pp. 2–3, Tables 1–3 (PDF pp. 19–21) |
| Dehejia and Wahba (1999), *JASA* 94(448), 1053–1062 | PDF in `specs/pdfs/` | Read: text p. 1054 (PDF p. 3), Tables 1–2 (PDF pp. 4–5). Table 3 not compared |
| Dehejia and Wahba (2002), NBER w6829 (the post-*ReStat* version) | `nber.org/system/files/working_papers/w6829/w6829.pdf` | Read: note 5 (p. 11), text p. 15, Tables 1–3 (PDF pp. 25, 27, 28) |
| Dehejia (2005), reply, *J. Econometrics* 125, 355–364 | `users.nber.org/~rdehejia/papers/practical_pscore.pdf` | Read pp. 355–361. Searched pp. 362–364 for earnings timing |
| *National Supported Work Evaluation Study, 1975–1979: User Guide*, Mathematica Policy Research and Social and Scientific Systems, MDRC 1981 original, ICPSR 7865 PDF of October 2004 | `specs/pdfs/07865-User_guide.pdf` (an 82-page scan with noisy OCR) | Read (printed p. = PDF p. − 10 for the main text) |
| Heckman, LaLonde and Smith (1999), "The Economics and Econometrics of Active Labor Market Programs", *Handbook of Labor Economics* 3A, ch. 31, pp. 1865–2097 | `specs/pdfs/HLE Chapter 31.pdf` (printed p. = PDF p. + 1864) | A survey, not a data description. Cited where used below |
| Policy Impacts Library, "National Supported Work Demonstration" pages for Ex-Offenders, Youth and Adult Women (Hendren and Sprung-Keyser 2020, *QJE*) | Saved PDFs in `specs/pdfs/` | Secondary source. Cited in Q6 |
| LaLonde (1984), Princeton IRS Working Paper 183, "Evaluating the Econometric Evaluations of Training Programs with Experimental Data" | PDF in `specs/pdfs/` (a scan) | Read pp. 10, 38–43, 73–75 and Tables 2.3, 2.6, A-1 (cited as printed p. / PDF p.) |
| Calonico and Smith (2017), *J. Labor Economics* 35(S1), S65–S97 | PDF in `specs/pdfs/` | Read. It covers the women's AFDC sample, not the male sample. Only the cost figure is cited from it |
| Smith and Todd (2005), *J. Econometrics* 125, 305–353 | DOI `10.1016/j.jeconom.2004.04.011` | Read: S321–S325 (PDF pp. 17–21). Printed page = PDF page + 304 |
| LaLonde (1986), *AER* 76(4) | `jstor.org/stable/1806062` | Read: text pp. 605–606 (PDF pp. 3–5), Table 3 and note 10 (p. 608, PDF p. 6), note 14 (p. 611, PDF p. 9) |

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

Source: NBER w6586, Table 1, "RE74 subset" rows, PSID-1 and CPS-1 (PDF p. 19). Each cell shows the printed value, then the loader mean. Printed values are *estimate*s from the paper. Loader means are *estimate*s from the files. DW (1999), *JASA* Table 1 (p. 1055, PDF p. 4) prints the same values for the RE74-subset, PSID-1 and CPS-1 rows, and all 36 cells match the w6586 values above (*confirmed*). A cell marked (t) matches only when the loader mean is cut off at the printed digit, not rounded.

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

**Which table each CPS-1 SE comes from** (*confirmed*, read in NBER w6586 and w6829):

- **712** is in DW (1999), w6586 Table 2, Panels B and C, column (1), CPS-1 row (PDF p. 20). It is also in Table 3, column (1), CPS-1 row (PDF p. 21). The *JASA* version prints 712 in Table 2 (p. 1056, PDF p. 5).
- **583** is in DW (2002), w6829 (the post-*ReStat* NBER version) Table 2, "Full CPS" row, column "Treatment effect (diff. in means)" (PDF p. 27). Note C of that table says the SE in the last two columns applies to the treatment effect. The text on p. 15 gives the −$8,498 without its SE.
- Both papers print the experimental $1,794 with SE 633. In w6586 it is in the NSW row of Table 2, Panels B and C, column (1) (PDF p. 20), and of Table 3, column (1) (PDF p. 21). In w6829 it is in the NSW row of Tables 2 and 3, treatment-effect column (PDF pp. 27–28).
- The split is *confirmed* from both papers: 712 belongs to DW (1999) and 583 to DW (2002).
- Reading (*estimate*, an inference from the pass/fail pattern): DW 1999 used pooled-variance SEs for these differences. DW 2002 used an unequal-variance SE for the CPS comparison. The reference list's 712 is the DW 1999 figure.

**PSID-1 SE, not checked.** The papers print it three ways: 1155 (w6586 Table 2, and *JASA* Table 2, p. 1056, PDF p. 5), 1154 (w6586 Table 3) and 657 (w6829 Table 3, PDF p. 28). These are published *estimate*s. The pass/fail script checks no PSID-1 SE, and it is not rerun for G0.

### PSID-1 count gap and the CPS-1 definition

- LaLonde (1986), Table 3, p. 608 (PDF p. 6), prints 2,493 PSID-1 men and 15,992 CPS-SSA-1 men (*confirmed*). The DW file and w6586 Table 1 have 2,490 PSID-1 men (*estimate*). The gap of 3 men stays unexplained.
- w6586 Table 1, note c, says PSID-1 to PSID-3 and CPS-1 "are identical to those used in Lalonde" (*confirmed*, PDF p. 19). That note conflicts with the gap of 3 men. The cause is unknown.
- The same note defines CPS-1 as all CPS men under 55. LaLonde's Table 3 note a and note 14 (p. 611, PDF p. 9) define CPS-SSA-1 as males under Westat's criteria, except those over 55. The Westat sample holds people in the labor force in March 1976 with nominal income under $20,000 and household income under $30,000 (*confirmed*). Smith and Todd (2005), S325 (PDF p. 21), say the same (income caps of $20,000 own and $30,000 family in 1975), and say "Men over age 55 are also excluded" (*confirmed*). Whether the file applies the income rules cannot be checked from covariates alone.
- LaLonde (1984) agrees. Table 2.6 note (printed p. 43a / PDF 66) and p. 43 / PDF 65 define PSID-1 as male household heads continuously present 1975–1978, under 55, not retired in 1975, N = 2,493. They define CPS-SSA-1 as males meeting Westat criteria except those over 55, N = 15,992, "55 years and under". Fn 14 (pp. 74–75 / PDF 108–109) excludes own income above $20,000 or family income above $30,000 "with some unexplained exceptions" (*confirmed*).
- So 55-year-olds stay in CPS-1, which explains the maximum age of 55 in CPS-1 (*confirmed* from the definitions). DW's label "under 55" is loose.
- LaLonde defines PSID-1 as household heads continuously present 1975 to 1978, "less than 55-years-old", and not retired in 1975 (Table 3 note a, p. 608, *confirmed*). The PSID-1 file also holds men aged 55 (*estimate*). That stays unexplained. One possibility is age measured at another date (*assumption*).
- Smith and Todd (2005), S325 (PDF p. 21), footnote 35, say three LaLonde PSID men with missing education were dropped (*confirmed*). That may explain the 3-man gap between 2,493 and 2,490 (*estimate*, an inference, since DW's file is a different one).

## Q2. RE74 and RE75 relative to each man's assignment month

**Answer.** The sources disagree on the clock. Under every reading, each man's RE74 and RE75 windows end before his own assignment month. The assignment-relative readings do so by definition. The calendar-year readings do so because calendar 1975 ends before January 1976, the earliest assignment in the sample. No source read here places any month of RE75 after a man's assignment. Smith and Todd (2005) now confirm the RE74 timing.

### What each source says

| Reading | Source | Status |
|---|---|---|
| REx is earnings in calendar year 19x | DW (1999), w6586 Table 1 notes (PDF p. 19). DW (2002), w6829 data legend below Table 1 (PDF p. 25) | *confirmed* that the papers say so |
| Re74 and Re75 are earnings one and two years before treatment | Dehejia (2005), Table 2 notes, p. 359. A search of pp. 355–364 found no other statement on timing | *confirmed* that the paper says so |
| "Real Earnings in 1974" (Re74 in DW) is earnings in months 13 to 24 before the month of random assignment. For early assignees these months largely overlap calendar 1974. For later assignees they largely overlap 1975 | Smith and Todd (2005), S321–S322 (PDF pp. 17–18) | *confirmed* |
| RE75 is earnings in calendar year 1975 | Smith and Todd (2005), S321–S322 (PDF pp. 17–18) | *confirmed* |
| "Real earnings 24 months before training" is 2,096 (treated) and 2,107 (control) | DW (2002), w6829 Table 1 (PDF p. 25) | *confirmed* |
| "Real earnings 12 months before training" is 1,689 and 1,425 | Same table | *confirmed* |

The w6829 table gives the strongest evidence. Its "24 months before training" means equal the RE74 means to the dollar (2,096 and 2,107 in w6586 Table 1, 2,095.57 and 2,107.03 from the loader). Its "12 months before training" means do **not** equal the RE75 means (1,532 and 1,267). So the RE74 column is an assignment-relative variable, and RE75 is not the 12 months before assignment (*estimate*, an inference from matching means).

Two readings remain consistent with all of this:

- RE74 is earnings in months 13 to 24 before assignment (*confirmed*, Smith and Todd 2005, S321–S322, PDF pp. 17–18). The w6829 match supports it.
- RE75 is calendar-year 1975 earnings (*confirmed*, same pages). w6829 rules out the 12 months before assignment.

Dehejia's 2005 note conflicts with the second point and with DW's own calendar-year notes. His reply does not respond to the Smith–Todd timing claim in the pages read.

### Do RE74 or RE75 include months after assignment?

No, under any reading above. The test is each man's own assignment month, not one date for the whole sample. Under an assignment-relative reading, a late assignee's windows reach into 1976 or 1977. For a July 1977 assignee, months 13 to 24 before assignment run from mid-1975 to mid-1976, and "one year before" runs from mid-1976 to mid-1977 (*closed form*, from the dates). Both still end before his own assignment.

- An assignment-relative variable (months 13 to 24, or "one and two years before") ends before that man's assignment by its definition (*closed form*). Its reference point is random assignment, not program entry. w6829 Table 1 reports the "before training" means for the controls too, who had no training (*confirmed*, PDF p. 25). The baseline interview is a retrospective interview "generally covering the previous two years" (User Guide, p. 2 / PDF 12). Its Employment History module covers all jobs in the two years before enrollment (p. 14 / PDF 24), and its time line covers the two years before assignment, 48 semi-months (p. 38 / PDF 48) (*confirmed*). The guide states no variation by target group or respondent.
- A calendar-year variable for 1974 or 1975 ends in December 1975. DW (1999), *JASA* p. 1054 (PDF p. 3), say candidates were randomized between March 1975 and July 1977, and that LaLonde kept men assigned after December 1975 (*confirmed*). So LaLonde's sample holds men assigned after December 1975, and randomization ended in July 1977. So calendar 1975 ends before the earliest assignment, and therefore before every man's own assignment (*closed form*, given that date range).
- One gap remains. Assignment months are not in the public file. In the User Guide, month 0 is the month of assignment, the reference for all questions (p. 38 and pp. 43–44 / PDF 48, 53–54). "The site code identifier and the date fields have been masked" (p. 37 footnote / PDF 47), and start-month variables were deleted (p. 45 / PDF 55) (*confirmed*). The guide does not describe site unemployment rates (searched), so LaLonde (1984) is the only source for that method. LaLonde (1984) says the data hold no calendar dates (LaLonde 1984, p. 10 / PDF 15, and fn 8, p. 73 / PDF 107, *confirmed*). Each interview records the site unemployment rate for the 2nd, 5th and 8th months before the interview. LaLonde matched each person's series to the series in *Employment and Earnings*, found the baseline month and year, and then computed real earnings for 1975–78 (p. 10 / PDF 15, and fn 9, *confirmed*). An error at the January 1976 boundary is the only route found for a post-assignment month in RE75 (*assumption*).

The Smith–Todd text upgrades the RE74 timing from *confirm* to *confirmed*. It does not change the answer above, because under each reading every man's windows already end before his own assignment.

### What this means for the placebo

- **Experimental contrast.** RE75 is pre-assignment, so assignment cannot change it. The placebo's true value is zero for the treated-against-control contrast (*assumption*: no anticipation of a lottery not yet held).
- **Observational contrast.** Zero there needs exchangeability for RE75 given the placebo covariates (D6). DW's sample rule works against it, under the readings above. Smith and Todd state the DW-sample rule: include everyone randomly assigned in January to April 1976, and, of those assigned after April 1976, include only men with zero earnings in months 13 to 24 before assignment (S323, PDF p. 19, *confirmed*). The authors call the second part "not appropriate" (*confirmed*). So every DW man assigned later has RE74 equal to zero by selection. Smith and Todd's sample counts are 297 treated and 425 control for the LaLonde sample and 185 and 260 for the DW sample (Table 1, S322, PDF p. 18, the 260 also in DW's own text, *JASA* p. 1054), and 108 and 142 for the Early-RA sample (S324, PDF p. 20) (*confirmed*).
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

- **RE74.** For NSW men it covers months 13 to 24 before assignment. That runs from calendar 1974 for January 1976 assignees to mid-1975 through mid-1976 for July 1977 assignees (*closed form*, given the *confirmed* reading). CPS-1 and PSID-1 RE74 is calendar 1974. Matching on RE74 therefore matches different calendar periods for late assignees (*assumption*).
- **`u74`.** On the NSW side, `u74 = 1` partly marks the assignment cohort: every late assignee has it by selection. On the comparison side it marks zero earnings only. Balancing `u74` across samples balances a mix of cohort and earnings (*assumption*, from the *confirmed* rule).
- **RE75.** All three sources use calendar 1975 under the readings above, so the clocks align (*confirmed* for NSW from Smith and Todd, *confirm* otherwise). The sources still differ: interviews for NSW, Social Security records for CPS, a household survey for PSID. The NSW baseline interview covers two years before assignment (User Guide, p. 2 / PDF 12, *confirmed*). So for a man assigned in mid-1977, the baseline covers only about mid-1975 on, and calendar 1975 is partly unobserved for late-1977 assignees (*closed form*, from the window). The guide gives every enrollee the same look-back, with no late-enrollment caveat, and names no calendar-year coverage. For the women's sample, LaLonde (1984) fn 11 (p. 74 / PDF 108, *confirmed*) says entrants in the first three months of 1977 have 9 to 11 months of 1975 earnings observed, and each missing month is set to the monthly average of the observed months. He says this understates 1975 earnings. The guide's window is two years. The 9 to 11 observed months in fn 11 are for women and the 24-month window does not explain them, a small tension that stays unresolved (*estimate*). The pages read do not state the same rule for men. The men's rule is probably the same (*assumption*, by analogy). The guide records earnings on a semi-monthly time line of hours and wages per employment period, and its baseline tables use dollars. It never says "nominal" and gives no deflator, so the CPI-W deflator stays sourced to LaLonde (1984) fn 10 alone.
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

- The NSW row of Table 2 has 185 observations, so its U74 and U75 values are for the treated arm only (*confirmed*).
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
- The CPS-1 maxima are 1.959 and 1.790 times the nominal Social Security taxable maxima of $13,200 (1974) and $14,100 (1975) (*estimate*s). The BLS "Historical CPI-U" table (April 2021 edition, p. 4, annual averages, 1982–84 = 100) gives 49.3 for 1974, 53.8 for 1975 and 96.5 for 1982. The ratios 1982/1974 = 1.957 and 1982/1975 = 1.794 follow from those values (*closed form*). The audit ratios match them within 0.01 (*estimate*).
- LaLonde says earnings are in 1982 dollars (1986, p. 606 note 9, PDF p. 5, *confirmed*). He deflated with the monthly CPI-W from the *Survey of Current Business* (1984, fn 10, p. 74 / PDF 108, *confirmed*). The index base month is not stated. So the CPI-U ratios are a close proxy, not LaLonde's own deflator (*estimate*). The CPI-W ratios are not checked.
- The taxable maxima come from a search summary of the SSA table, and SSA refused automated access (*confirm*). The page to check is `ssa.gov/oact/cola/cbb.html`.
- LaLonde (1984) says CPS-SSA earnings are truncated at the Social Security maximum, with about one fifth of men above it (fn 6, PDF 117, *confirmed*). Quarterly nominal earnings relative to baseline are divided by three to give monthly earnings (Table A-1 note, PDF 129, *confirmed*).
- So the CPS-1 RE74 and RE75 columns are top-coded at the deflated cap. Earnings above the cap are unknown for about 19% of CPS-1 men in each year (*estimate*).
- LaLonde's note 14 (p. 611, PDF p. 9) says that in 1976 21 percent of the males had earnings at the Social Security maximum, for the CPS-SSA sample (*confirmed*). It is not the same population or year, so it does not check these shares.
- Whether censored CPS-1 men matter depends on how many fall inside region R. That is a design-stage diagnostic (spec §7.2).

The same questions for 1978 earnings wait until G3.

## Q4. Balance within the 445 NSW men

**Answer.** The joint test rejects balance at the 5% level, but only just (*estimate*, detailed below). One covariate, `nodegree`, drives most of it. DW flag this gap themselves, so the audit's finding agrees with DW. The gap is already present in LaLonde's full sample.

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

- DW (1999), *JASA* p. 1054 (PDF p. 3), say that none of the Table 1 differences is significantly different from 0 at 5% "with the exception of the indicator for 'no degree'" (*confirmed*). DW flag the `nodegree` gap themselves, so the audit's finding agrees with DW. Here z = −3.11 (*estimate*).
- The gap is not created by the DW subset. In LaLonde's full sample, DW's Table 1 shows `nodegree` 0.73 (treated) against 0.81 (control) (*estimate*s, w6586 PDF p. 19, and *JASA* Table 1, p. 1055, PDF p. 4, *confirmed*).
- Assignment timing looks balanced. w6829 Table 1 gives mean assignment month 18.49 (SE 0.36) for treated and 17.86 (SE 0.35) for controls, counted back from January 1978 (*estimate*s, PDF p. 25). The difference, 0.63 months, has z ≈ 1.25 (*estimate*).
- DW's rule uses only pre-assignment facts, applied the same way in both arms. It cannot by itself create imbalance in expectation (*assumption*: the rule was applied without regard to arm).
- Two explanations remain. The first is chance: p is about 1 in 30 under the null (*estimate*). The second is an exclusion after assignment that differs by arm (Q5).
- With the asymmetric rule, `u74` balance across arms is balance on a mix of cohort and zero earnings (Q2). It is balanced here (z = −0.97, *estimate*).

The design review (`reports/nsw/causal-design.md`, §1) says that imbalance beyond chance makes τ_R conditional and calls for a regression-adjusted benchmark. Spec §8.2 already reports one beside the unadjusted benchmark, as a check. Whether this result raises its role is Lowell's call at G1.

## Q5. Who is missing from LaLonde's male sample

**Answer.** Partly settled. LaLonde (1986) and (1984) are now read. The exclusions are *confirmed*. Whether they differ by arm is still open.

- LaLonde's note 10 (p. 608, PDF p. 6) excludes males who were in Supported Work in January 1978 or entered before January 1976 (*confirmed*). The sample is limited to men with complete pre- and postprogram earnings, so attrition is a second form of exclusion (*confirmed*).
- LaLonde (1986, p. 606, PDF p. 4) says a 27th-month interview was scheduled for only 65% of participants, and a 36th-month interview for only 24% of non-AFDC participants (*confirmed*).
- LaLonde (1984, p. 39 / PDF 53) gives 70% and 24% scheduled for the 27th- and 36th-month interviews, and 46% and 16% completing them, for the men (*confirmed* that the text says so).
- The User Guide settles the 65% against 70% question. Up to four follow-ups ran at 9, 18, 27 and 36 months after assignment. All were scheduled for 9 and 18 months. Those enrolled before the end of December 1976 were scheduled for 27 months, and those before the end of March 1976 for 36 months, except AFDC. AFDC had a Resurvey in fall 1979, 27 to 46 months after assignment (pp. 2, 11–12, 44 / PDF 12, 20–22, 54, *confirmed*).
- The guide gives scheduled shares of 65% for 27-month interviews and 18% for 36-month interviews, in the whole sample (p. 19 / PDF 29, and Table 5, PDF 31: 4,304 and 1,198 of 6,616, *confirmed*). The 24% for non-AFDC is not printed. 1,198 of 5,014 non-AFDC is about 24% (*estimate*, arithmetic from the guide's counts). The printed 70% is the 27-month completion rate (p. 19), as LaLonde (1986, p. 607) also says. Overall completion is 98% at baseline, 79% at 9 months, 73% at 18, 70% at 27 and 64% at 36 (*confirmed*). So 65% scheduled and 70% completed agree with LaLonde (1986). The 1984 paper's 70% is then probably a completion rate (*estimate*: the reading of the 1984 page is uncertain).
- Experimentals "responded at a significantly higher rate than controls across all interview types", most at 9 months (User Guide, pp. 19–27 / PDF 29–37, *confirmed*). Baseline completion is 99.2% for experimentals and 97.4% for controls (Table 4). The 18-month nonresponse analysis found bias "not pervasive and systematic, nor likely to be very large" (p. 27 / PDF 37, *confirmed*).
- Male sample rule (1984, p. 40 / PDF 55, *confirmed*): men who applied after January 1976, left training before January 1978, and have at least three quarters of earnings observed in each of 1975 and 1978. Admissions ran March 1975 to June 1977, 4,903 persons (pp. 38–39 / PDF 52–53). DW say March 1975 to July 1977, the User Guide says enrollment ran April 1975 to July 1977 (p. 2 / PDF 12, *confirmed*), and LaLonde (1984) says March 1975 to June 1977. The three statements differ and the difference stays unresolved. It does not touch the sample, which starts after December 1975. Table 2.3 (PDF 60) gives 2,083 treated and 2,193 control in the full male sample, and 297 and 425 in the complete-earnings sample.
- The three-quarters rule for 1975 selects on observed 1975 earnings. That may bias the 1975 earnings of the kept men (*assumption*). The 1984 text (p. 41 / PDF 61) flags that late-entering treatments are less likely to be in the sample than late-entering controls (*confirmed*).
- For the 27th-month interview, 72% of treatments and 68% of controls completed it (LaLonde, printed p. 606, PDF p. 4, *confirmed* figures). LaLonde says response rates were significantly higher for treatments, but they differ by only a few points.

Could the missing men differ by arm?

- **Interview schedule.** It depended on the assignment date. Randomization balanced dates across arms, so schedule-driven gaps should not differ by arm (*assumption*).
- **Response.** Treated men in the program may have been easier to find than controls. If so, complete 1978 earnings would be more common among the treated (*assumption*). The 72% against 68% completion figures above fit this direction.
- **The January 1978 rule.** Only treated men can be "in Supported Work". If LaLonde dropped those men with no matching rule for controls, the arms differ by a selection after assignment (*assumption*). The dropped men would be late assignees with long program stays. This is the first thing to check in LaLonde's text.

- **Attrition level.** Heckman, LaLonde and Smith (1999, p. 1912 / PDF 48) say attrition by the 18-month follow-up was 10% for adult women and over 30% for male participants (*confirmed* that the chapter says so).
- **Design.** The chapter (pp. 1905–06 / PDF 41–42) describes 9 to 18 months of guaranteed work, 10 sites, four target groups, and a third party who randomly assigns half of the qualified applicants. It quotes Hollister et al. (1984) for the eligibility rules (p. 1932 note / PDF 68): adult women on AFDC for 30 of the last 36 months with a youngest child aged 6 or older, and youth aged 17 to 20 without a high school diploma and out of school for 6 months. One baseline and up to four follow-up surveys were used (p. 1993 / PDF 129) (*confirmed*).

Any of these could also explain part of the Q4 imbalance.

## Q6. Cost per trainee for the non-AFDC groups

**Answer.** Settled. The program cost about $6,800 per non-AFDC trainee, in 1982 dollars.

- LaLonde (p. 605, PDF p. 3, and note 6) says the program cost "$9,100 per AFDC participant and approximately $6,800 for the other target group trainees", in 1982 dollars (*confirmed*). The $6,800 and its dollar year are both *confirmed*. Spec §6.4 uses the same figure, so the spec is consistent with LaLonde.
- Calonico and Smith (2017), S68 (PDF p. 5), Section II, give about $14,000 per participant in direct operating costs, in 1997 dollars (*confirmed*). Their sample is women. The figure counts only direct operating costs and uses another dollar year. It is **not** a substitute for LaLonde's figure.
- The User Guide gives no program cost. It points to Kemper, Long and Thornton (1980) for benefit-cost (its Appendix A).
- Heckman, LaLonde and Smith (1999), Table 18 (p. 2046 / PDF 182), give NSW operating costs of $13,850 per treatment for female welfare applicants and recipients, in 1997 dollars (*confirmed*). The table covers women only. It agrees with Calonico and Smith's roughly $14,000 in 1997 dollars, since the population and dollar year are the same (*estimate*). It gives no male or non-AFDC cost, and neither the $6,800 nor the $9,100 is in the chapter. Table 19 (pp. 2049–50) uses 1978 dollars. The footnote on p. 2047 (PDF 183) names Kemper et al. (1981), Tables IV.1 (p. 100), IV.2 (p. 106) and IV.6 (p. 121). The reference list also has Kemper, Long and Thornton (1984), "A benefit-cost analysis of the supported work experiment".
- The Policy Impacts Library Ex-Offenders page prints a program cost of $4,153 per participant, of which $2,489 is payments to participants (PDF p. 1). It attributes the figure to Hollister, Kemper and Maynard (1984), with no table or page (*confirm*: secondary copy, dollar year unknown). The page prints no dollar year (its "Year of Implementation" is 1976, and the program was "begun in 1975"), no other component split, no statement on whether the value of participant output is netted out, and no sex split. The Youth and Adult Women pages print no cost per participant. No page gives a male or AFDC versus non-AFDC cost, enrollment dates, baseline window or interview schedule.
- The $4,153 does not check LaLonde's $6,800. The group differs (ex-offenders, against an average of non-AFDC trainees). The dollar year is unknown. LaLonde's note 6 nets out the value of program output, and the page is silent on it. As a rough scale check only, CPI-U 1982 over 1975 is 96.5/53.8 = 1.79 (*closed form*, from the BLS values in Q3). So $4,153 in 1975 dollars would be about $7,450 in 1982 dollars (*estimate*, since the dollar year is unknown). The cost tables in Hollister, Kemper and Maynard (1984) or in Kemper, Long and Thornton (1984) would settle the dollar year and the components.
- The $6,800 rests on LaLonde (1986) p. 605 alone. An independent check needs Kemper et al. (1981) or Kemper, Long and Thornton (1984).

The margin δ (spec §8.2) can use $6,800 in 1982 dollars. The choice of δ stays with Lowell at G1.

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

## Open items that still need a primary source

- The nominal Social Security taxable maxima for 1974 and 1975 (*confirm*). Check `ssa.gov/oact/cola/cbb.html`.
- The men's fill rule for partial calendar years of 1975 earnings (*assumption*). The 1984 paper states it for women only (fn 11), and the User Guide does not state it.
- A PDF of Kemper et al. (1981), Kemper, Long and Thornton (1984) or Hollister, Kemper and Maynard (1984), for an independent check of the $6,800 and of the Policy Impacts $4,153. Low priority, since the 1986 paper is the source.
- The CPI-W index values. The audit checked only CPI-U ratios.
- The three enrollment-end dates (June or July 1977, and the March or April 1975 start). Low priority.
- DW (1999), *JASA* Table 1 matches w6586 in all 36 cells, and Table 2 prints 633, 712 and 1,155 in column (1) of Panels B and C (p. 1056, PDF p. 5), matching w6586. Table 3 of the *JASA* version was not compared.

The Heckman, LaLonde and Smith (1999) chapter does not hold enrollment dates, baseline history length, interview timing, calendar versus experimental time, DW or its sample rule, the Social Security maximum, the PSID-1 and CPS-SSA-1 definitions, or the deflator (searched). It closes none of the open items on those, so nobody needs to search it again.

PDFs of all papers are in `specs/pdfs/` (untracked).

## Q2 recommendation for the §6.4 checkpoint

**Recommendation: `default`.** Keep the spec's design as written: RE75, RE75² and `u75` stay in the basis φ, the placebo outcome stays RE75 on its own region R_P, and A6 and scenario (g) stay in.

Q2 no longer rests on missing sources. The RE74 and RE75 timing is *confirmed* from Smith and Todd (2005). The baseline look-back is *confirmed* as two years (User Guide, p. 2). The spec's "default rule" (spec §6.4, "Checkpoint between G0 and G1", line 188) applies only when RE75 is found to include post-assignment months, and it is the same thing as Task 8's `re75_post` case. Task 8's `default` means the spec as written.

Reasons:

1. The §6.4 rule applies when Q2 finds that RE75 includes months after assignment for some NSW men. No source read here says so. Under every reading found, each man's RE74 and RE75 windows end before his own assignment month. The assignment-relative readings do so by definition. The calendar-year readings do so because calendar 1975 ends before January 1976, the earliest assignment in LaLonde's sample (Q2). This per-man test is the one the §6.4 trigger asks about, so the corrected premise does not weaken the recommendation.
2. Smith and Todd (2005) now confirm the RE74 and RE75 timing. It does not change the case choice, because under each reading every window ends before the man's own assignment.
3. `re75_post` would move the placebo to RE74. Under Smith and Todd's account of DW's rule (S323), RE74 is zero by selection for every man assigned after April 1976. That placebo would be worse than the RE75 one, not better.

Caveat for Lowell at Checkpoint L1: the DW rule likely pushes NSW RE75 down for late assignees (Q2). That does not trigger §6.4, but it changes what a failed placebo means, and it adds an upward push to A6. It belongs in the G1 memo, D6 and the threat table.

Carried into G1 (the audit's findings, not decisions):

1. The `nodegree` imbalance (z = −3.11, p = 0.033, flagged by DW) goes into the G1 threat table. No extra analysis is run now.
2. RE75 and arm A6 stay. The DW sample rule goes into the G1 threat table row and into D1 and D6. Late-assigned men enter only with RE74 = 0, which pulls their RE75 down and may push A6 up.

Q2 decision (Lowell, 2026-12-6): default
