# NSW benchmark: deviations after the design freeze

Every change to frozen code or to the frozen design goes in this log. The freeze is `reports/nsw/DESIGN_FREEZE.md` (tag `nsw-design-freeze-v1`). The rule comes from spec §8.3 ("Any redesign after G3 is reported as exploratory") and from `CLAUDE.md` ("Blinding rules"). Each row gives the change, the files, its timing relative to the six unblinding steps of spec §8.3, the reason, and the label. Results that depend on a change carry the label *exploratory*. Add one row for each change. Do not edit an old row. When the code and the freeze disagree (decision D4 of plan 2), the frozen text wins, the code is corrected, and the correction gets a row here.

| Date | Change | Files | Timing (spec §8.3 step) | Reason | Label |
|---|---|---|---|---|---|
| 2026-12-06 | `a5.predictive_check` takes `seed` as a keyword-only argument with no default. Before, the signature was `seed: int = 0`, so a call that left out the seed ran with seed 0. Now that call raises `TypeError`. | `src/nsw_causal/a5.py`, `tests/test_a5.py`, `tests/test_freeze_pins.py` | After step 1 (design frozen), before step 2 (placebo). No outcome was loaded. | D4. Freeze §6.2 pins `predictive_check(..., seed=20261212)`, but the code default was 0. Every G4 call passes 20261212 explicitly, so no result depends on the change. | *exploratory* |
