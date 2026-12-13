# R21 candidate cuts on the offset-corrected odds scale (no outcome)

- Branch commit: 689be8cbafc60c28e2f0cfdf0da37221ec341d55
- Command: `uv run python scripts/nsw_odds_region.py candidates`
- Library: bartz 0.15.0, `mc_gbart(type="pbart")`
- Seeds: 20261207 (defines the region), 20261208 (stability refit)
- Settings: ndpost 2000, nskip 2000, chains 4, q = 0.5; ndpost seen [2000], nskip seen [2000]; stability rule: more than 5 NSW men changing status doubles both once. Doubled: {'cps main': False, 'cps placebo': False, 'psid main': False, 'psid placebo': False}
- n_nsw = 445; n_comparison = {'cps': 15992, 'psid': 2490}
- Labels: c and the density ratios are *closed form*. The counts and the Kish ESS are *estimate*. Every number here is *exploratory*.
- Input files (SHA-256):
- `nswre74_treated.txt`: e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3
- `nswre74_control.txt`: a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5
- `cps_controls.txt`: dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8
- `psid_controls.txt`: 73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc
- `region_cps.parquet`: ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8
- `region_placebo_cps.parquet`: 481b4b574d786c77e30b35e164ee7a34abc208db02e7df64af1ddeb96044f2d1
- `region_psid.parquet`: cfb70c1b6f93af014ce5698d50413c26ffc8c69beda360761eeef00f58f086be
- `region_placebo_psid.parquet`: dc2b6cc92aa8f7991317b02c4d8f9ca53ae33bfe60449d8a2fe1802de80270d2

## Reproduction of the four frozen regions (*estimate*, *exploratory*)

The refit at the frozen cut, with the same model and seeds, equals each frozen region file (`reproduced`). `differing` is the number of men whose status differs from the file.

| sample | kind | file | reproduced | differing | doubled |
|---|---|---|---|---|---|
| cps | main | region_cps.parquet | True | 0 | False |
| cps | placebo | region_placebo_cps.parquet | True | 0 | False |
| psid | main | region_psid.parquet | True | 0 | False |
| psid | placebo | region_placebo_psid.parquet | True | 0 | False |

## Candidate cuts (covariate-only; *exploratory*)

One row per density ratio r*, sample and kind. `c` is the membership-probability cut that means r* in that sample (*closed form*). The table shows no outcome, no placebo contrast and no pre-trend contrast. It does not rank the candidates.

| ratio | sample | kind | c | treated | control | comparison | nsw_dropped | changed_nsw | kish_ess | max_weight_share | overlap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 22.382 | cps | main | 0.383785 | 62 | 68 | 3979 | 315 | 1 | 934.014 | 0.0075437 | yes |
| 22.382 | cps | placebo | 0.383785 | 66 | 74 | 6547 | 305 | 1 | 1031 | 0.00632321 | yes |
| 22.382 | psid | main | 0.8 | 64 | 69 | 857 | 312 | 1 | 51.303 | 0.0967297 | yes |
| 22.382 | psid | placebo | 0.8 | 71 | 79 | 1051 | 295 | 0 | 103.563 | 0.0346799 | yes |
| 43.6386 | cps | main | 0.548391 | 81 | 94 | 3979 | 270 | 2 | 647.036 | 0.0103273 | yes |
| 43.6386 | cps | placebo | 0.548391 | 92 | 113 | 6547 | 240 | 4 | 563.554 | 0.010106 | yes |
| 43.6386 | psid | main | 0.886349 | 88 | 105 | 857 | 252 | 7 | 21.3687 | 0.172974 | yes |
| 43.6386 | psid | placebo | 0.886349 | 93 | 112 | 1051 | 240 | 0 | 33.3552 | 0.0752239 | yes |
| 85.0829 | cps | main | 0.703048 | 110 | 133 | 3979 | 202 | 3 | 363.525 | 0.0163338 | yes |
| 85.0829 | cps | placebo | 0.703048 | 109 | 134 | 6547 | 202 | 0 | 341.546 | 0.0169586 | yes |
| 85.0829 | psid | main | 0.938293 | 104 | 121 | 857 | 220 | 0 | 15.1796 | 0.212286 | yes |
| 85.0829 | psid | placebo | 0.938293 | 106 | 127 | 1051 | 212 | 2 | 26.9436 | 0.0844512 | yes |
| 165.888 | cps | main | 0.821939 | 139 | 176 | 3979 | 130 | 9 | 201.598 | 0.0241553 | yes |
| 165.888 | cps | placebo | 0.821939 | 143 | 186 | 6547 | 116 | 6 | 175.271 | 0.0268078 | yes |
| 165.888 | psid | main | 0.96737 | 125 | 142 | 857 | 178 | 0 | 12.6192 | 0.234134 | yes |
| 165.888 | psid | placebo | 0.96737 | 120 | 144 | 1051 | 181 | 2 | 23.4162 | 0.0917509 | yes |
| 323.434 | cps | main | 0.9 | 154 | 204 | 3979 | 87 | 1 | 156.176 | 0.0304329 | yes |
| 323.434 | cps | placebo | 0.9 | 154 | 207 | 6547 | 84 | 0 | 148.35 | 0.0304618 | yes |
| 323.434 | psid | main | 0.982994 | 134 | 167 | 857 | 144 | 4 | 11.8615 | 0.242362 | yes |
| 323.434 | psid | placebo | 0.982994 | 130 | 167 | 1051 | 148 | 2 | 21.8098 | 0.0968458 | yes |

The two end rows reproduce one frozen region each: r* = 22.38 is the PSID-1 frozen region (c = 0.8) and r* = 323.43 is the CPS-SSA-1 frozen region (c = 0.9) (*closed form*).
