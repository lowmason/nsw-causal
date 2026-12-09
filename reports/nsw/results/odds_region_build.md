# R21 regions built at the picked cut (no outcome)

- Branch commit: a70c44102029fd526a06bd619f2191656ba18ae8
- Command: `uv run python scripts/nsw_odds_region.py build`
- Library: bartz 0.15.0, `mc_gbart(type="pbart")`
- Pick: density ratio 85.083, logged in `reports/nsw/DEVIATIONS.md` (After G5)
- Seeds: 20261207 (defines the region), 20261208 (stability refit)
- Settings: ndpost 2000, nskip 2000, chains 4, q = 0.5; stability rule: more than 5 NSW men changing status doubles both once.
- Labels: c is *closed form*. The counts, `changed_nsw` and `same_as_frozen` are *estimate*. Every number here is *exploratory*.

## The four regions

`changed_nsw` is the number of NSW men whose status differs between the two seeds at the picked cut. `doubled` says whether the stability rule doubled ndpost and nskip. `same_as_frozen` compares sample, row, kept and reason with the frozen region of the same sample and kind.

| sample | kind | region | c | doubled | changed_nsw | file | sha256 | frozen_file | same_as_frozen |
|---|---|---|---|---|---|---|---|---|---|
| cps | main | R_O | 0.703048 | False | 3 | region_odds_cps.parquet | c4b3fd613b0938277427201945b86ee0d4ea64071554cb2a0a7be09c21f6a4b8 | region_cps.parquet | False |
| cps | placebo | R_O,P | 0.703048 | False | 0 | region_odds_placebo_cps.parquet | 6f1c4e8de07c26bf75929841e8740a25ec0a41b4f8f8e837dde4392a71ddb39f | region_placebo_cps.parquet | False |
| psid | main | R_O,psid | 0.938293 | False | 0 | region_odds_psid.parquet | 59331f4bd14ebd8575c243392e19f8b894143c25faec52071239af1fc8d2c4bc | region_psid.parquet | False |
| psid | placebo | R_O,P,psid | 0.938293 | False | 2 | region_odds_placebo_psid.parquet | ae96c60084945b581a0db599dc0788ebc50bf02feca7d469122ce61337a4d3bd | region_placebo_psid.parquet | False |

## Counts by sample and reason

| region | sample | kept | reason | n |
|---|---|---|---|---|
| R_O | control | False | nsw: membership share at or above c reaches q | 127 |
| R_O | control | True | retained | 133 |
| R_O | cps | False | comparison: mean membership below the lowest retained NSW man | 12013 |
| R_O | cps | True | retained | 3979 |
| R_O | treated | False | nsw: membership share at or above c reaches q | 75 |
| R_O | treated | True | retained | 110 |
| R_O,P | control | False | nsw: membership share at or above c reaches q | 126 |
| R_O,P | control | True | retained | 134 |
| R_O,P | cps | False | comparison: mean membership below the lowest retained NSW man | 9445 |
| R_O,P | cps | True | retained | 6547 |
| R_O,P | treated | False | nsw: membership share at or above c reaches q | 76 |
| R_O,P | treated | True | retained | 109 |
| R_O,psid | control | False | nsw: membership share at or above c reaches q | 139 |
| R_O,psid | control | True | retained | 121 |
| R_O,psid | psid | False | comparison: mean membership below the lowest retained NSW man | 1633 |
| R_O,psid | psid | True | retained | 857 |
| R_O,psid | treated | False | nsw: membership share at or above c reaches q | 81 |
| R_O,psid | treated | True | retained | 104 |
| R_O,P,psid | control | False | nsw: membership share at or above c reaches q | 133 |
| R_O,P,psid | control | True | retained | 127 |
| R_O,P,psid | psid | False | comparison: mean membership below the lowest retained NSW man | 1439 |
| R_O,P,psid | psid | True | retained | 1051 |
| R_O,P,psid | treated | False | nsw: membership share at or above c reaches q | 79 |
| R_O,P,psid | treated | True | retained | 106 |
