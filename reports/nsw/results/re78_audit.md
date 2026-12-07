# RE78 zero counts and ceiling check (plan D2, plan 1 F7)

Written by `notebooks/nsw_04_estimates.py` on 2026-12-07. This is the first load of 1978 earnings. It covers the treated men, the CPS-SSA-1 men and the PSID-1 men, on the full samples (not the regions). The experimental controls are not in this file: their zero counts and ceiling check wait for step 6 (plan D2, spec §8.3).

- Command: `uv run python notebooks/nsw_04_estimates.py`, run from the head `2615169` (the notebook and these results are committed on top of it).
- Outcome load: `treated, cps, psid`, purpose `G4 step 3 RE78 audit`. The loader added one row to `reports/nsw/ACCESS_LOG.md`.
- Units: the loader gives RE78 in dollars, `outcomes_thousands` divides by 1,000, and this notebook multiplies back by 1,000. The tables print dollars (1982 dollars).
- Functions: `audit.zero_counts(frame, ("re78",))` and `audit.ceiling_mass(frame, "re78")`. `n_within_1` counts rows within \$1 of the maximum.
- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): `nswre74_treated.txt` `e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3`; `nswre74_control.txt` `a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5`; `cps_controls.txt` `dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8`; `psid_controls.txt` `73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc`.

Labels: every count, share and maximum is an *estimate* of the sample as it sits in the file. The digests are *closed form*.

## Zeros in RE78, by sample

*estimate*. `n` is the number of men in the sample. `n_zero` is the count with RE78 equal to 0 and `share` is `n_zero / n`.

| sample | n | n_zero | share |
|---|---|---|---|
| treated | 185 | 45 | 0.243243 |
| cps | 15992 | 2172 | 0.135818 |
| psid | 2490 | 286 | 0.114859 |

## Ceiling check on RE78, by sample (dollars)

*estimate*. `maximum` is the largest RE78 in the sample. `n_at_max` counts the men at the maximum and `n_within_1` the men within \$1 of it. A ceiling would show as many men at the maximum. One man at the maximum is no ceiling.

| sample | n | maximum | n_at_max | n_within_1 |
|---|---|---|---|---|
| treated | 185 | 60307.9 | 1 | 1 |
| cps | 15992 | 25564.7 | 4145 | 4145 |
| psid | 2490 | 121174 | 1 | 1 |

## Step 6: the experimental controls (plan D2)

Appended by `notebooks/nsw_07_benchmark.py` on 2026-12-07, run from the head `fce01f9`. Command: `uv run python notebooks/nsw_07_benchmark.py`. Outcome load: `control`, purpose `G5 step 6 RE78 audit`, with `allow_control=True`, after `BLINDED_STATEMENT.md` was on `refs/heads/main`. The load added one `granted` row to `reports/nsw/ACCESS_LOG.md`. It covers the full control sample (not the region), with the functions and units above.

### Zeros in RE78, controls

*estimate*. Columns as in the table above.

| sample | n | n_zero | share |
|---|---|---|---|
| control | 260 | 92 | 0.353846 |

### Ceiling check on RE78, controls (dollars)

*estimate*. Columns as in the table above. One man at the maximum is no ceiling.

| sample | n | maximum | n_at_max | n_within_1 |
|---|---|---|---|---|
| control | 260 | 39483.5 | 1 | 1 |
