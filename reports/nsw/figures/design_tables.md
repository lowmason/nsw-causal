# Design-stage tables (plan Task 21)

Written by `notebooks/nsw_02_design.py` on 2026-12-06. Covariates and S only:
no outcome was loaded. Labels follow the project convention. Counts, scores, weights and
standardized differences are *estimate*s from the covariates. Seeds, c, q and sampler
settings are *assumption*s (chosen settings).

## BART settings and seeds

*assumption* (chosen settings); `seconds` is the wall time of each fit (*estimate*).

| region | library | type | covariates | seed | ndpost | nskip | chains | ntree | keepevery | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| R | bartz 0.15.0 | pbart | age, educ, black, hisp, married, nodegree, re74, re75, u74, u75 | 20261207 | 2000 | 2000 | 4 | 50 | 10 | 106.2 |
| R | bartz 0.15.0 | pbart | age, educ, black, hisp, married, nodegree, re74, re75, u74, u75 | 20261208 | 2000 | 2000 | 4 | 50 | 10 | 106.9 |
| R_P | bartz 0.15.0 | pbart | age, educ, black, hisp, married, nodegree, re74, u74 | 20261207 | 2000 | 2000 | 4 | 50 | 10 | 153.4 |
| R_P | bartz 0.15.0 | pbart | age, educ, black, hisp, married, nodegree, re74, u74 | 20261208 | 2000 | 2000 | 4 | 50 | 10 | 148.6 |

## Region stability between the two seeds (rule on NSW men only)

`changed_nsw`: NSW men (treated and control) whose retained status differs between seeds 20261207 and 20261208 (*estimate*). Rule (Lowell, L5): more than 5 NSW men doubles ndpost and nskip once. `changed_cps_info`: CPS men whose status differs, reported as information only; the rule does not apply to them. `floor_seed1` and `floor_seed2`: the lowest posterior-mean score among retained NSW men in each fit; CPS men below it are dropped (step 3). The region files come from the first seed of the last row for each region.

| region | ndpost | nskip | changed_nsw | changed_treated | changed_control | changed_cps_info | floor_seed1 | floor_seed2 | doubled |
|---|---|---|---|---|---|---|---|---|---|
| R | 2000 | 2000 | 1 | 1 | 0 | 194 | 0.001347 | 0.001218 | False |
| R_P | 2000 | 2000 | 0 | 0 | 0 | 210 | 0.0002337 | 0.0002278 | False |

## R: counts by sample and reason

*estimate*

| sample | kept | reason | n |
|---|---|---|---|
| treated | False | nsw: membership share at or above c reaches q | 31 |
| treated | True | retained | 154 |
| control | False | nsw: membership share at or above c reaches q | 56 |
| control | True | retained | 204 |
| cps | False | comparison: mean membership below the lowest retained NSW man | 12013 |
| cps | True | retained | 3979 |

## R_P: counts by sample and reason

*estimate*

| sample | kept | reason | n |
|---|---|---|---|
| treated | False | nsw: membership share at or above c reaches q | 31 |
| treated | True | retained | 154 |
| control | False | nsw: membership share at or above c reaches q | 53 |
| control | True | retained | 207 |
| cps | False | comparison: mean membership below the lowest retained NSW man | 9445 |
| cps | True | retained | 6547 |

## R: profile of retained and dropped men (means; earnings in $1,000s)

*estimate*

| sample | kept | n | mean_score | age | educ | black | hisp | married | nodegree | re74 | re75 | u74 | u75 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| treated | False | 31 | 0.9492 | 25.74 | 9.484 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | True | 154 | 0.4767 | 25.83 | 10.52 | 0.8117 | 0.07143 | 0.2273 | 0.6494 | 2.517 | 1.84 | 0.6494 | 0.5195 |
| control | False | 56 | 0.9474 | 24.84 | 9.661 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | True | 204 | 0.5204 | 25.11 | 10.21 | 0.7794 | 0.1373 | 0.1961 | 0.7892 | 2.685 | 1.615 | 0.6814 | 0.598 |
| cps | False | 12013 | 0.0001471 | 35.36 | 12.41 | 0.01007 | 0.04462 | 0.813 | 0.2158 | 16.62 | 16.34 | 0.04703 | 0.05511 |
| cps | True | 3979 | 0.04484 | 26.77 | 10.87 | 0.2651 | 0.1548 | 0.4059 | 0.5376 | 6.172 | 5.523 | 0.3388 | 0.2729 |

## R: dropped and borderline NSW men, posterior interval of e_i

*estimate*. Borderline: share of draws >= c between 0.3 and 0.7. Interval: 5% to 95% posterior quantiles. Earnings in dollars.

| sample | row | status | score | share_ge_c | lo | hi | age | educ | black | hisp | married | nodegree | re74 | re75 | u74 | u75 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| treated | 150 | borderline | 0.8692 | 0.3013 | 0.7733 | 0.9389 | 28 | 10 | 1 | 0 | 0 | 1 | 0 | 2837 | 1 | 0 |
| control | 203 | borderline | 0.8839 | 0.4025 | 0.8007 | 0.9459 | 29 | 9 | 1 | 0 | 0 | 1 | 0 | 1204 | 1 | 0 |
| treated | 131 | borderline | 0.8842 | 0.3952 | 0.807 | 0.9439 | 28 | 11 | 1 | 0 | 0 | 1 | 0 | 1284 | 1 | 0 |
| treated | 64 | dropped | 0.9053 | 0.6119 | 0.8069 | 0.9694 | 29 | 4 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 4 | dropped | 0.9055 | 0.6205 | 0.8139 | 0.9645 | 33 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 44 | dropped | 0.9066 | 0.6254 | 0.8422 | 0.9546 | 20 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 44 | dropped | 0.9076 | 0.6358 | 0.8165 | 0.9656 | 32 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 122 | dropped | 0.9083 | 0.642 | 0.8346 | 0.9608 | 20 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 14 | dropped | 0.9083 | 0.6419 | 0.8346 | 0.9608 | 20 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 36 | dropped | 0.9097 | 0.6562 | 0.8473 | 0.9567 | 20 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 78 | dropped | 0.9097 | 0.6562 | 0.8473 | 0.9567 | 20 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 163 | dropped | 0.9133 | 0.6973 | 0.8513 | 0.9589 | 20 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 157 | dropped | 0.9133 | 0.6973 | 0.8513 | 0.9589 | 20 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 105 | dropped | 0.9162 | 0.7183 | 0.8455 | 0.9636 | 33 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 93 | dropped | 0.9181 | 0.7358 | 0.848 | 0.9646 | 32 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 7 | dropped | 0.9181 | 0.7358 | 0.848 | 0.9646 | 32 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 100 | dropped | 0.9205 | 0.7579 | 0.8526 | 0.9658 | 32 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 64 | dropped | 0.9208 | 0.7361 | 0.8401 | 0.9739 | 26 | 5 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 36 | dropped | 0.9208 | 0.735 | 0.8406 | 0.9742 | 25 | 5 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 48 | dropped | 0.9208 | 0.735 | 0.8405 | 0.9742 | 25 | 5 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 51 | dropped | 0.9246 | 0.7936 | 0.8668 | 0.9668 | 21 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 113 | dropped | 0.9293 | 0.7956 | 0.857 | 0.9775 | 26 | 6 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 77 | dropped | 0.9301 | 0.8415 | 0.875 | 0.971 | 21 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 24 | dropped | 0.9339 | 0.8759 | 0.8811 | 0.9722 | 31 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 82 | dropped | 0.9339 | 0.8759 | 0.8811 | 0.9722 | 31 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 108 | dropped | 0.9343 | 0.8728 | 0.8804 | 0.9722 | 30 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 92 | dropped | 0.942 | 0.9018 | 0.8817 | 0.9775 | 24 | 7 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 72 | dropped | 0.942 | 0.9018 | 0.8817 | 0.9775 | 24 | 7 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 79 | dropped | 0.9521 | 0.9815 | 0.916 | 0.9764 | 22 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 66 | dropped | 0.9521 | 0.9815 | 0.916 | 0.9764 | 22 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 76 | dropped | 0.9524 | 0.9702 | 0.9101 | 0.9795 | 22 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 104 | dropped | 0.9539 | 0.9872 | 0.9197 | 0.977 | 23 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 20 | dropped | 0.9539 | 0.9872 | 0.9198 | 0.977 | 23 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 54 | dropped | 0.9539 | 0.9872 | 0.9198 | 0.977 | 23 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 119 | dropped | 0.9539 | 0.9872 | 0.9198 | 0.977 | 23 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 49 | dropped | 0.9539 | 0.9872 | 0.9198 | 0.977 | 23 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 71 | dropped | 0.954 | 0.9885 | 0.9202 | 0.9771 | 22 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 101 | dropped | 0.954 | 0.9885 | 0.9202 | 0.9771 | 22 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 130 | dropped | 0.9541 | 0.9799 | 0.9151 | 0.9799 | 23 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 23 | dropped | 0.9546 | 0.9884 | 0.9208 | 0.9774 | 24 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 57 | dropped | 0.9546 | 0.9884 | 0.9208 | 0.9774 | 24 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 48 | dropped | 0.9546 | 0.9884 | 0.9208 | 0.9774 | 24 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 29 | dropped | 0.9546 | 0.9884 | 0.9208 | 0.9774 | 24 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 61 | dropped | 0.9547 | 0.9685 | 0.9097 | 0.9819 | 29 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 69 | dropped | 0.9547 | 0.9685 | 0.9097 | 0.9819 | 29 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 46 | dropped | 0.9556 | 0.992 | 0.9229 | 0.978 | 23 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 108 | dropped | 0.9556 | 0.992 | 0.9229 | 0.978 | 23 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 17 | dropped | 0.9556 | 0.992 | 0.9229 | 0.978 | 23 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 126 | dropped | 0.9556 | 0.992 | 0.9229 | 0.978 | 23 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 0 | dropped | 0.9556 | 0.992 | 0.9229 | 0.978 | 23 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 2 | dropped | 0.956 | 0.9905 | 0.9229 | 0.9794 | 22 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 58 | dropped | 0.956 | 0.9905 | 0.9229 | 0.9794 | 22 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 5 | dropped | 0.956 | 0.9905 | 0.9229 | 0.9794 | 22 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 100 | dropped | 0.9562 | 0.9925 | 0.924 | 0.9784 | 24 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 63 | dropped | 0.9562 | 0.9925 | 0.924 | 0.9784 | 24 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 39 | dropped | 0.9562 | 0.9925 | 0.924 | 0.9784 | 24 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 111 | dropped | 0.9562 | 0.9925 | 0.924 | 0.9784 | 24 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 16 | dropped | 0.9562 | 0.9926 | 0.924 | 0.9784 | 24 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 50 | dropped | 0.9564 | 0.9745 | 0.9146 | 0.9822 | 28 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 22 | dropped | 0.9589 | 0.9819 | 0.9191 | 0.9837 | 27 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 84 | dropped | 0.9589 | 0.9819 | 0.9191 | 0.9837 | 27 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 23 | dropped | 0.9592 | 0.9848 | 0.9211 | 0.9837 | 25 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 89 | dropped | 0.9592 | 0.9848 | 0.9211 | 0.9837 | 25 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 56 | dropped | 0.9604 | 0.9921 | 0.9277 | 0.9823 | 29 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 59 | dropped | 0.9619 | 0.9956 | 0.9341 | 0.9827 | 28 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 68 | dropped | 0.9644 | 0.9998 | 0.9402 | 0.9836 | 27 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 3 | dropped | 0.9644 | 0.9998 | 0.9402 | 0.9836 | 27 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 66 | dropped | 0.9644 | 0.9998 | 0.9402 | 0.9836 | 27 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 63 | dropped | 0.9644 | 0.9998 | 0.9402 | 0.9836 | 27 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 102 | dropped | 0.9645 | 0.9998 | 0.9407 | 0.984 | 25 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 18 | dropped | 0.9645 | 0.9998 | 0.9407 | 0.984 | 25 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 33 | dropped | 0.9645 | 0.9998 | 0.9407 | 0.984 | 25 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 92 | dropped | 0.9645 | 0.9998 | 0.9407 | 0.984 | 25 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 97 | dropped | 0.9645 | 0.9998 | 0.9407 | 0.984 | 25 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 26 | dropped | 0.9645 | 0.9998 | 0.9407 | 0.984 | 25 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 87 | dropped | 0.9646 | 0.9998 | 0.9407 | 0.9838 | 26 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 40 | dropped | 0.9646 | 0.9998 | 0.9407 | 0.9838 | 26 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 65 | dropped | 0.965 | 0.999 | 0.9394 | 0.9849 | 28 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 11 | dropped | 0.965 | 0.999 | 0.9394 | 0.9849 | 28 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 38 | dropped | 0.9656 | 0.9999 | 0.9421 | 0.9844 | 27 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 106 | dropped | 0.9656 | 0.9999 | 0.9421 | 0.9844 | 27 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 52 | dropped | 0.9657 | 0.9999 | 0.9426 | 0.9847 | 25 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 62 | dropped | 0.9657 | 0.9999 | 0.9426 | 0.9847 | 25 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 34 | dropped | 0.9657 | 0.9999 | 0.9426 | 0.9847 | 25 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 98 | dropped | 0.9657 | 0.9999 | 0.9426 | 0.9847 | 25 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 110 | dropped | 0.9657 | 0.9999 | 0.9426 | 0.9847 | 25 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 101 | dropped | 0.9658 | 0.9999 | 0.9427 | 0.9845 | 26 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 61 | dropped | 0.9658 | 0.9999 | 0.9427 | 0.9845 | 26 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 95 | dropped | 0.9658 | 0.9999 | 0.9427 | 0.9845 | 26 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 70 | dropped | 0.9671 | 1 | 0.9437 | 0.986 | 27 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |

## R: calibration by posterior-mean score bin

*estimate*. Observed share of NSW men (both arms) in each bin, with a Jeffreys 90% interval. Upper bins are split finer because the base rate is low.

| bin | n | n_nsw | mean_score | observed_share | jeffreys_90_lo | jeffreys_90_hi |
|---|---|---|---|---|---|---|
| [0, 0.01) | 14315 | 7 | 0.000818 | 0.000489 | 0.0002536 | 0.0008729 |
| [0.01, 0.02) | 488 | 4 | 0.01424 | 0.008197 | 0.003413 | 0.01725 |
| [0.02, 0.05) | 478 | 16 | 0.03342 | 0.03347 | 0.02194 | 0.04916 |
| [0.05, 0.1) | 305 | 16 | 0.07275 | 0.05246 | 0.0345 | 0.07666 |
| [0.1, 0.2) | 233 | 22 | 0.1433 | 0.09442 | 0.0666 | 0.1296 |
| [0.2, 0.3) | 120 | 24 | 0.2451 | 0.2 | 0.1455 | 0.265 |
| [0.3, 0.4) | 105 | 46 | 0.3423 | 0.4381 | 0.3604 | 0.5183 |
| [0.4, 0.5) | 46 | 28 | 0.4427 | 0.6087 | 0.4877 | 0.7199 |
| [0.5, 0.6) | 54 | 28 | 0.5513 | 0.5185 | 0.4078 | 0.6278 |
| [0.6, 0.7) | 72 | 58 | 0.6422 | 0.8056 | 0.7206 | 0.8727 |
| [0.7, 0.75) | 21 | 15 | 0.7325 | 0.7143 | 0.5376 | 0.8499 |
| [0.75, 0.8) | 53 | 47 | 0.7781 | 0.8868 | 0.8002 | 0.943 |
| [0.8, 0.85) | 27 | 23 | 0.8261 | 0.8519 | 0.7145 | 0.9362 |
| [0.85, 0.9) | 27 | 24 | 0.8615 | 0.8889 | 0.7606 | 0.9588 |
| [0.9, 0.925) | 21 | 18 | 0.914 | 0.8571 | 0.6996 | 0.9465 |
| [0.925, 0.95) | 7 | 7 | 0.9351 | 1 | 0.7675 | 1 |
| [0.95, 0.975) | 65 | 62 | 0.9594 | 0.9538 | 0.8955 | 0.9831 |
| [0.975, 1) | 0 | 0 | nan | nan | nan | nan |

## R_P: profile of retained and dropped men (means; earnings in $1,000s)

*estimate*

| sample | kept | n | mean_score | age | educ | black | hisp | married | nodegree | re74 | u74 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| treated | False | 31 | 0.943 | 25.81 | 9.677 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | True | 154 | 0.4492 | 25.82 | 10.48 | 0.8117 | 0.07143 | 0.2273 | 0.6494 | 2.517 | 0.6494 |
| control | False | 53 | 0.9419 | 24.96 | 9.717 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | True | 207 | 0.4949 | 25.08 | 10.18 | 0.7826 | 0.1353 | 0.1932 | 0.7923 | 2.647 | 0.686 |
| cps | False | 9445 | 4.203e-05 | 37.26 | 12.63 | 0.001376 | 0.02435 | 0.9106 | 0.1923 | 18.46 | 0.02022 |
| cps | True | 6547 | 0.02923 | 27.41 | 11.17 | 0.1776 | 0.1408 | 0.4248 | 0.4452 | 7.606 | 0.263 |

## R_P: dropped and borderline NSW men, posterior interval of e_i

*estimate*. Borderline: share of draws >= c between 0.3 and 0.7. Interval: 5% to 95% posterior quantiles. Earnings in dollars.

| sample | row | status | score | share_ge_c | lo | hi | age | educ | black | hisp | married | nodegree | re74 | u74 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control | 44 | borderline | 0.8725 | 0.3195 | 0.7784 | 0.9431 | 32 | 8 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 100 | borderline | 0.8741 | 0.3108 | 0.7909 | 0.9404 | 32 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 64 | borderline | 0.884 | 0.4826 | 0.764 | 0.9613 | 29 | 4 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 51 | dropped | 0.9006 | 0.5459 | 0.8256 | 0.9583 | 21 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 77 | dropped | 0.908 | 0.6151 | 0.835 | 0.9614 | 21 | 9 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 24 | dropped | 0.9104 | 0.6478 | 0.8405 | 0.9618 | 31 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 188 | dropped | 0.9104 | 0.6478 | 0.8405 | 0.9618 | 31 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 82 | dropped | 0.9104 | 0.6478 | 0.8405 | 0.9618 | 31 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 135 | dropped | 0.9114 | 0.6569 | 0.8418 | 0.9633 | 31 | 9 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 64 | dropped | 0.9115 | 0.6631 | 0.8259 | 0.9686 | 26 | 5 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 36 | dropped | 0.912 | 0.6669 | 0.8272 | 0.9686 | 25 | 5 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 48 | dropped | 0.912 | 0.6667 | 0.8272 | 0.9686 | 25 | 5 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 108 | dropped | 0.9124 | 0.674 | 0.8416 | 0.9616 | 30 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 211 | dropped | 0.9134 | 0.6753 | 0.8406 | 0.9663 | 30 | 8 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 113 | dropped | 0.9172 | 0.7109 | 0.8371 | 0.9696 | 26 | 6 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 72 | dropped | 0.933 | 0.8504 | 0.8631 | 0.9727 | 24 | 7 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 92 | dropped | 0.933 | 0.8504 | 0.8631 | 0.9727 | 24 | 7 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 66 | dropped | 0.9385 | 0.9281 | 0.8912 | 0.9682 | 22 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 79 | dropped | 0.9385 | 0.9281 | 0.8912 | 0.9682 | 22 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 218 | dropped | 0.9413 | 0.9447 | 0.8978 | 0.9694 | 22 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 71 | dropped | 0.9413 | 0.9447 | 0.8978 | 0.9694 | 22 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 101 | dropped | 0.9413 | 0.9447 | 0.8978 | 0.9694 | 22 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 76 | dropped | 0.9421 | 0.9375 | 0.8958 | 0.9732 | 22 | 8 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 58 | dropped | 0.9421 | 0.944 | 0.8977 | 0.9709 | 22 | 9 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 2 | dropped | 0.9421 | 0.944 | 0.8977 | 0.9709 | 22 | 9 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 187 | dropped | 0.9421 | 0.944 | 0.8977 | 0.9709 | 22 | 9 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 5 | dropped | 0.9421 | 0.944 | 0.8977 | 0.9709 | 22 | 9 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 56 | dropped | 0.9428 | 0.9451 | 0.8972 | 0.9715 | 29 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 119 | dropped | 0.9431 | 0.9673 | 0.9062 | 0.9689 | 23 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 215 | dropped | 0.9431 | 0.9673 | 0.9062 | 0.9689 | 23 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 104 | dropped | 0.9431 | 0.9673 | 0.9062 | 0.9689 | 23 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 49 | dropped | 0.9431 | 0.9673 | 0.9062 | 0.9689 | 23 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 54 | dropped | 0.9431 | 0.9673 | 0.9062 | 0.9689 | 23 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 20 | dropped | 0.9431 | 0.9673 | 0.9062 | 0.9689 | 23 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 69 | dropped | 0.9435 | 0.9303 | 0.8908 | 0.9758 | 29 | 8 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 61 | dropped | 0.9435 | 0.9303 | 0.8908 | 0.9758 | 29 | 8 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 29 | dropped | 0.9442 | 0.9736 | 0.9089 | 0.9694 | 24 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 48 | dropped | 0.9442 | 0.9736 | 0.9089 | 0.9694 | 24 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 57 | dropped | 0.9442 | 0.9736 | 0.9089 | 0.9694 | 24 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 206 | dropped | 0.9442 | 0.9736 | 0.9089 | 0.9694 | 24 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 23 | dropped | 0.9442 | 0.9736 | 0.9089 | 0.9694 | 24 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 163 | dropped | 0.945 | 0.954 | 0.902 | 0.973 | 29 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 46 | dropped | 0.9455 | 0.9784 | 0.9115 | 0.9706 | 23 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 126 | dropped | 0.9455 | 0.9784 | 0.9115 | 0.9706 | 23 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 108 | dropped | 0.9455 | 0.9784 | 0.9115 | 0.9706 | 23 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 0 | dropped | 0.9455 | 0.9784 | 0.9115 | 0.9706 | 23 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 17 | dropped | 0.9455 | 0.9784 | 0.9115 | 0.9706 | 23 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 203 | dropped | 0.9456 | 0.9545 | 0.9022 | 0.974 | 29 | 9 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 130 | dropped | 0.946 | 0.9637 | 0.9054 | 0.9747 | 23 | 8 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 111 | dropped | 0.9465 | 0.9822 | 0.9137 | 0.9711 | 24 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 16 | dropped | 0.9465 | 0.9822 | 0.9137 | 0.9711 | 24 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 63 | dropped | 0.9465 | 0.9822 | 0.9137 | 0.9711 | 24 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 39 | dropped | 0.9465 | 0.9822 | 0.9137 | 0.9711 | 24 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 100 | dropped | 0.9465 | 0.9822 | 0.9137 | 0.9711 | 24 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 131 | dropped | 0.9499 | 0.9901 | 0.9192 | 0.9743 | 28 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 59 | dropped | 0.9499 | 0.9901 | 0.9192 | 0.9743 | 28 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 50 | dropped | 0.9508 | 0.9778 | 0.9142 | 0.978 | 28 | 8 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 3 | dropped | 0.9516 | 0.9935 | 0.9227 | 0.9757 | 27 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 66 | dropped | 0.9516 | 0.9935 | 0.9227 | 0.9757 | 27 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 68 | dropped | 0.9516 | 0.9935 | 0.9227 | 0.9757 | 27 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 63 | dropped | 0.9516 | 0.9935 | 0.9227 | 0.9757 | 27 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 150 | dropped | 0.952 | 0.9946 | 0.9232 | 0.9753 | 28 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 87 | dropped | 0.9521 | 0.9942 | 0.9233 | 0.9756 | 26 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 40 | dropped | 0.9521 | 0.9942 | 0.9233 | 0.9756 | 26 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 26 | dropped | 0.9522 | 0.9946 | 0.9237 | 0.9758 | 25 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 97 | dropped | 0.9522 | 0.9946 | 0.9237 | 0.9758 | 25 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 102 | dropped | 0.9522 | 0.9946 | 0.9237 | 0.9758 | 25 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 18 | dropped | 0.9522 | 0.9946 | 0.9237 | 0.9758 | 25 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 92 | dropped | 0.9522 | 0.9946 | 0.9237 | 0.9758 | 25 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 33 | dropped | 0.9522 | 0.9946 | 0.9237 | 0.9758 | 25 | 11 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 65 | dropped | 0.9525 | 0.9916 | 0.9221 | 0.9763 | 28 | 9 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 11 | dropped | 0.9525 | 0.9916 | 0.9221 | 0.9763 | 28 | 9 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 84 | dropped | 0.9527 | 0.9852 | 0.9188 | 0.9788 | 27 | 8 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 22 | dropped | 0.9527 | 0.9852 | 0.9188 | 0.9788 | 27 | 8 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 89 | dropped | 0.9536 | 0.9862 | 0.9203 | 0.9791 | 25 | 8 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 23 | dropped | 0.9536 | 0.9862 | 0.9203 | 0.9791 | 25 | 8 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 106 | dropped | 0.9536 | 0.997 | 0.9261 | 0.9767 | 27 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 38 | dropped | 0.9536 | 0.997 | 0.9261 | 0.9767 | 27 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 61 | dropped | 0.9541 | 0.9974 | 0.9265 | 0.9767 | 26 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 95 | dropped | 0.9541 | 0.9974 | 0.9265 | 0.9767 | 26 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 101 | dropped | 0.9541 | 0.9974 | 0.9265 | 0.9767 | 26 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 70 | dropped | 0.9541 | 0.994 | 0.9252 | 0.9777 | 27 | 9 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 62 | dropped | 0.9542 | 0.998 | 0.9272 | 0.9767 | 25 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 52 | dropped | 0.9542 | 0.998 | 0.9272 | 0.9767 | 25 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 34 | dropped | 0.9542 | 0.998 | 0.9272 | 0.9767 | 25 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| treated | 98 | dropped | 0.9542 | 0.998 | 0.9272 | 0.9767 | 25 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |
| control | 110 | dropped | 0.9542 | 0.998 | 0.9272 | 0.9767 | 25 | 10 | 1 | 0 | 0 | 1 | 0 | 1 |

## R_P: calibration by posterior-mean score bin

*estimate*. Observed share of NSW men (both arms) in each bin, with a Jeffreys 90% interval. Upper bins are split finer because the base rate is low.

| bin | n | n_nsw | mean_score | observed_share | jeffreys_90_lo | jeffreys_90_hi |
|---|---|---|---|---|---|---|
| [0, 0.01) | 14111 | 10 | 0.0007817 | 0.0007087 | 0.0004108 | 0.001157 |
| [0.01, 0.02) | 604 | 2 | 0.0157 | 0.003311 | 0.000949 | 0.009134 |
| [0.02, 0.05) | 482 | 12 | 0.03086 | 0.0249 | 0.01522 | 0.03876 |
| [0.05, 0.1) | 343 | 19 | 0.07023 | 0.05539 | 0.03777 | 0.07853 |
| [0.1, 0.2) | 283 | 34 | 0.1419 | 0.1201 | 0.09123 | 0.1548 |
| [0.2, 0.3) | 139 | 36 | 0.2424 | 0.259 | 0.2019 | 0.3234 |
| [0.3, 0.4) | 73 | 30 | 0.3451 | 0.411 | 0.32 | 0.5071 |
| [0.4, 0.5) | 57 | 26 | 0.4461 | 0.4561 | 0.351 | 0.5645 |
| [0.5, 0.6) | 85 | 50 | 0.5351 | 0.5882 | 0.4992 | 0.6729 |
| [0.6, 0.7) | 29 | 25 | 0.6493 | 0.8621 | 0.7325 | 0.9407 |
| [0.7, 0.75) | 68 | 54 | 0.7303 | 0.7941 | 0.7052 | 0.8649 |
| [0.75, 0.8) | 21 | 20 | 0.7759 | 0.9524 | 0.8283 | 0.9916 |
| [0.8, 0.85) | 32 | 27 | 0.8213 | 0.8438 | 0.7176 | 0.9259 |
| [0.85, 0.9) | 22 | 16 | 0.8685 | 0.7273 | 0.5556 | 0.8572 |
| [0.9, 0.925) | 12 | 12 | 0.9108 | 1 | 0.8549 | 1 |
| [0.925, 0.95) | 44 | 41 | 0.9435 | 0.9318 | 0.8482 | 0.975 |
| [0.95, 0.975) | 32 | 31 | 0.9529 | 0.9688 | 0.8842 | 0.9945 |
| [0.975, 1) | 0 | 0 | nan | nan | nan | nan |

## R: BART region beside the logistic region

*estimate*. `floor`: the lowest score among retained NSW men; comparison men below it are dropped (spec §7.2 step 3).

| model | nsw_dropped | cps_dropped | floor |
|---|---|---|---|
| BART (posterior mean) | 87 | 12013 | 0.001347 |
| logistic on phi | 93 | 8336 | 0.0001726 |

## R: cross-tab of retained status, BART against logistic

*estimate*. `kept`: BART region; `kept_logit`: logistic region.

| sample | kept | kept_logit | n |
|---|---|---|---|
| treated | False | False | 25 |
| treated | False | True | 6 |
| treated | True | False | 6 |
| treated | True | True | 148 |
| control | False | False | 47 |
| control | False | True | 9 |
| control | True | False | 15 |
| control | True | True | 189 |
| cps | False | False | 8269 |
| cps | False | True | 3744 |
| cps | True | False | 67 |
| cps | True | True | 3912 |

## R: who differs between the two regions (means; earnings in $1,000s)

*estimate*. NSW men differ when one model puts them at or above c and the other does not. Comparison men differ when the two models give different floors or different scores near the floor.

| sample | direction | n | bart_score | bart_share_ge_c | p_logit | age | educ | black | hisp | married | nodegree | re74 | re75 | u74 | u75 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| treated | BART keeps, logistic drops | 6 | 0.8586 | 0.2295 | 0.9307 | 32.83 | 10 | 1 | 0 | 0 | 1 | 0 | 0.9699 | 1 | 0.5 |
| treated | logistic keeps, BART drops | 6 | 0.9226 | 0.755 | 0.8599 | 23.67 | 7.5 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | BART keeps, logistic drops | 15 | 0.8315 | 0.1892 | 0.946 | 33 | 9.4 | 1 | 0 | 0 | 1 | 4.891 | 0.6693 | 0.8667 | 0.7333 |
| control | logistic keeps, BART drops | 9 | 0.9178 | 0.7225 | 0.8617 | 21 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| cps | BART keeps, logistic drops | 67 | 0.004481 | 0 | 8.749e-05 | 46.73 | 9.373 | 0.3433 | 0.1045 | 0.6866 | 0.7612 | 10.01 | 10.41 | 0.5075 | 0.4179 |
| cps | logistic keeps, BART drops | 3744 | 0.0003845 | 0 | 0.001357 | 29.37 | 11.66 | 0.01175 | 0.07318 | 0.6215 | 0.3096 | 10.99 | 9.501 | 0.09241 | 0.1165 |

## R: NSW men whose status differs between the two models

*estimate*. Earnings in dollars.

| sample | row | kept | kept_logit | score | share_ge_c | p_logit | age | educ | black | hisp | married | nodegree | re74 | re75 | u74 | u75 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control | 243 | True | False | 0.6897 | 0.07587 | 0.9865 | 21 | 8 | 1 | 0 | 0 | 1 | 3.957e+04 | 6608 | 0 | 0 |
| control | 177 | True | False | 0.6926 | 0.09312 | 0.9774 | 21 | 7 | 1 | 0 | 0 | 1 | 3.38e+04 | 0 | 0 | 1 |
| control | 211 | True | False | 0.7887 | 0.078 | 0.9294 | 30 | 8 | 1 | 0 | 0 | 1 | 0 | 1707 | 1 | 0 |
| treated | 135 | True | False | 0.8233 | 0.1059 | 0.9352 | 31 | 9 | 1 | 0 | 0 | 1 | 0 | 1699 | 1 | 0 |
| control | 188 | True | False | 0.8311 | 0.1345 | 0.942 | 31 | 10 | 1 | 0 | 0 | 1 | 0 | 520.4 | 1 | 0 |
| control | 41 | True | False | 0.8354 | 0.1289 | 0.9281 | 38 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 85 | True | False | 0.8509 | 0.143 | 0.9192 | 38 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 19 | True | False | 0.8536 | 0.1664 | 0.92 | 39 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 47 | True | False | 0.8543 | 0.1595 | 0.9308 | 38 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 87 | True | False | 0.8543 | 0.1595 | 0.9308 | 38 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 56 | True | False | 0.8595 | 0.1961 | 0.9435 | 37 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 35 | True | False | 0.8613 | 0.2162 | 0.9466 | 35 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 65 | True | False | 0.8615 | 0.2101 | 0.9489 | 36 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 9 | True | False | 0.8615 | 0.2102 | 0.9489 | 36 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 62 | True | False | 0.8647 | 0.2357 | 0.9545 | 35 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 31 | True | False | 0.8647 | 0.2356 | 0.9545 | 35 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 79 | True | False | 0.868 | 0.2729 | 0.9513 | 34 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 150 | True | False | 0.8692 | 0.3013 | 0.9139 | 28 | 10 | 1 | 0 | 0 | 1 | 0 | 2837 | 1 | 0 |
| control | 42 | True | False | 0.8712 | 0.2954 | 0.9585 | 34 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 203 | True | False | 0.8839 | 0.4025 | 0.9368 | 29 | 9 | 1 | 0 | 0 | 1 | 0 | 1204 | 1 | 0 |
| treated | 131 | True | False | 0.8842 | 0.3952 | 0.9181 | 28 | 11 | 1 | 0 | 0 | 1 | 0 | 1284 | 1 | 0 |
| treated | 64 | False | True | 0.9053 | 0.6119 | 0.8323 | 29 | 4 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 44 | False | True | 0.9066 | 0.6254 | 0.8319 | 20 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 122 | False | True | 0.9083 | 0.642 | 0.8488 | 20 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 14 | False | True | 0.9083 | 0.6419 | 0.8488 | 20 | 8 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 36 | False | True | 0.9097 | 0.6562 | 0.854 | 20 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 78 | False | True | 0.9097 | 0.6562 | 0.854 | 20 | 10 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 163 | False | True | 0.9133 | 0.6973 | 0.8592 | 20 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 157 | False | True | 0.9133 | 0.6973 | 0.8592 | 20 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 64 | False | True | 0.9208 | 0.7361 | 0.8735 | 26 | 5 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 36 | False | True | 0.9208 | 0.735 | 0.8576 | 25 | 5 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 48 | False | True | 0.9208 | 0.735 | 0.8576 | 25 | 5 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 51 | False | True | 0.9246 | 0.7936 | 0.8659 | 21 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 77 | False | True | 0.9301 | 0.8415 | 0.8885 | 21 | 9 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| treated | 79 | False | True | 0.9521 | 0.9815 | 0.8915 | 22 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |
| control | 66 | False | True | 0.9521 | 0.9815 | 0.8915 | 22 | 11 | 1 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |

## R: weights of A1, A2 and A3

*estimate*. Kish ESS = (sum w)^2 / sum w^2. `max_weight_share`: largest |w| over sum w. `neg_share` and `neg_mass`: A1 only, share of comparison men with w < 0 and the total absolute weight on them. `a3_dropped`: A3's fallback drops, in order.

| arm | n_treated | n_comparison | kish_ess | max_weight_share | neg_share | neg_mass | a3_dropped | error |
|---|---|---|---|---|---|---|---|---|
| A1 | 154 | 3979 | 644 | 0.002708 | 0.3669 | 0.4162 |  |  |
| A2 | 154 | 3979 | 156.2 | 0.03043 |  |  |  |  |
| A3 | 154 | 3979 | 229.6 | 0.02171 |  |  | none |  |

## R: A2 weight carried by near-floor CPS men (status differs between seeds)

*estimate*. `a2_weight_share`: their share of total A2 weight. The first row uses the A2 weights on R (seed 1, the region file). The second row has no weight on R, so it uses A2 weights refitted on the seed-2 region, with the seed-2 retained treated and CPS men.

| group | n | a2_weight_share |
|---|---|---|
| CPS men in R (seed 1) dropped in seed 2 | 34 | 0.0003236 |
| CPS men dropped in seed 1 but kept in seed 2 (A2 refit on seed-2 region) | 160 | 0.001546 |

## R: standardized differences, treated against weighted CPS men

*estimate*. Columns A0 to A3 hold standardized differences; nan marks a term with zero variance in R. re74: cut points 0 and 7.312 ($1,000s, *estimate*); re74: the first cut point is 0, so re74_t1 equals u74 and repeats a basis term; re75: cut points 0.5496 and 5.99 ($1,000s, *estimate*).

| term | where | treated_mean | A0 | A1 | A2 | A3 |
|---|---|---|---|---|---|---|
| age | phi | 25.83 | -0.1082 | 1.644e-14 | -0.06198 | 1.29e-12 |
| age2 | phi | 726.7 | -0.1458 | -6.266e-16 | -0.04898 | 9.612e-13 |
| educ | phi | 10.52 | -0.1583 | 1.191e-14 | 0.04002 | 4.322e-12 |
| educ2 | phi | 114.6 | -0.2127 | 1.206e-14 | 0.04505 | 4.263e-12 |
| black | phi | 0.8117 | 1.309 | 3.19e-15 | -0.05308 | 7.123e-13 |
| hisp | phi | 0.07143 | -0.2653 | -1.148e-15 | 0.03682 | -9.666e-13 |
| married | phi | 0.2273 | -0.3907 | 6.375e-15 | 0.06339 | 6.486e-13 |
| nodegree | phi | 0.6494 | 0.2287 | 1.59e-15 | -0.04916 | -4.349e-12 |
| re74 | phi | 2.517 | -0.5506 | 2.543e-15 | 0.03389 | -1.996e-12 |
| re75 | phi | 1.84 | -0.6734 | -6.132e-15 | 0.03526 | -1.658e-12 |
| re74_2 | phi | 33.81 | -0.4209 | -2.981e-14 | 0.02711 | -1.509e-12 |
| re75_2 | phi | 15.2 | -0.5428 | 2.258e-15 | 0.01149 | -8.467e-13 |
| u74 | phi | 0.6494 | 0.6524 | 4.664e-16 | -0.05375 | 2.656e-12 |
| u75 | phi | 0.5195 | 0.5199 | 2.107e-15 | -0.04293 | 3.558e-12 |
| age*educ | off phi | 271.8 | -0.1511 | -0.02134 | -0.03696 | -0.009683 |
| age*re74 | off phi | 64.96 | -0.563 | -0.1164 | -0.01023 | -0.0396 |
| educ*re75 | off phi | 19.08 | -0.6563 | 0.009764 | 0.03955 | 0.003478 |
| black*re74 | off phi | 2.183 | -0.1039 | -0.4838 | 0.05194 | 0.02967 |
| black*u75 | off phi | 0.4221 | 0.9908 | 0.4351 | -0.1021 | -0.02797 |
| hisp*u74 | off phi | 0.03896 | 0.03098 | -0.2208 | 0.03431 | 0.00363 |
| married*u75 | off phi | 0.1039 | -0.04444 | -0.1552 | -0.00599 | -0.03785 |
| nodegree*u74 | off phi | 0.4286 | 0.5911 | 0.0488 | -0.07012 | 0.0003008 |
| re74*re75 | off phi | 15.76 | -0.5405 | -0.01988 | 0.003398 | -0.01262 |
| re74_t1 | off phi | 0.6494 | 0.6524 | 4.664e-16 | -0.05375 | 2.657e-12 |
| re74_t2 | off phi | 0.2208 | -0.2416 | 0.03599 | 0.04976 | 0.01673 |
| re74_t3 | off phi | 0.1299 | -0.4962 | -0.03896 | 0.008568 | -0.01811 |
| re75_t1 | off phi | 0.5779 | 0.5054 | -0.07994 | -0.09664 | -0.04374 |
| re75_t2 | off phi | 0.3442 | 0.02301 | 0.1358 | 0.125 | 0.1047 |
| re75_t3 | off phi | 0.07792 | -0.6653 | -0.06705 | -0.03266 | -0.07425 |

## D-3 candidates for the near-treated comparison men

*estimate*. Out of 3979 CPS men in R. `cut`: the score cut point (N25, N50) or the smallest A2 weight included (W90). Lowell chose N25 at L5; no check is applied here.

| candidate | definition | cut | n |
|---|---|---|---|
| N25 | CPS men in R with score >= 25th percentile of retained NSW scores | 0.3007 | 142 |
| N50 | CPS men in R with score >= median of retained NSW scores | 0.5709 | 46 |
| W90 | fewest CPS men in R that carry 90% of the A2 weight | 0.0001008 | 905 |

## D-3 decision (Lowell, Checkpoint L5, 2026-12-06)

Decided: N25 (142 CPS men in R, *estimate*). `a5.predictive_check` and `a5.switch_to_two_part` use this set (memo, "Design-stage revisions"). Claude proposed it because it is defined by the BART scores of R, blind to arm labels, and keeps enough men to estimate a share of zeros.
