# Early-assignment check (requirement 23), *exploratory*

The raw files do not identify the early assignees.

## Field counts (*closed form*)

DW files hold 10 fields and LaLonde files 9. No file has a date or site column.

| file | fields | lines | expected lines |
|---|---|---|---|
| data/raw/nsw/nswre74_treated.txt | 10 | 185 | 185 |
| data/raw/nsw/nswre74_control.txt | 10 | 260 | 260 |
| data/raw/nsw_lalonde/nsw_treated.txt | 9 | 297 | 297 |
| data/raw/nsw_lalonde/nsw_control.txt | 9 | 425 | 425 |

## Documentation evidence

- Dehejia data page (users.nber.org/~rdehejia/data/): 22 files, no descriptions (*confirmed*)
- Dehejia page .nswdata2.html lists treat, age, educ, black, hisp, married, nodegree, re74, re75 and the outcome only: no assignment month, no early-RA flag (*confirmed*)
- Imbens-Xu repository (xuyiqing/lalonde), data file names only: cps_controls*.dta, nsw.dta, nsw_dw.dta, psid_controls*.dta, datasets.csv, source.txt. No name marks early assignment. Their contents were not read (*confirmed*)
- NSW User Guide masks date fields and deletes start-month variables (DATA_AUDIT.md:156) (*confirmed*)
- Smith and Todd (2005) S322, S324 give the DW sizes 185 and 260 and the early-RA sizes 108 and 142 (DATA_AUDIT.md:163) (*confirmed*)

## Counts

`n_dw` and `n_re74_positive` are *closed form* (from the files). `n_early_ra` is *confirmed* (Smith and Todd). `n_early_zero` = `n_early_ra` - `n_re74_positive`, and `n_late` = `n_dw` - `n_early_ra`.

| group | n_dw | n_re74_positive | n_early_ra | n_early_zero | n_late |
|---|---|---|---|---|---|
| treated | 185 | 54 | 108 | 54 | 77 |
| control | 260 | 65 | 142 | 77 | 118 |

The men with RE74 > 0 are a selection on a covariate, not the early-assignment sample, so no run on them stands in for R23.

No outcome was read.
