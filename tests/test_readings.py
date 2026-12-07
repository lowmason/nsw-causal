"""Second-reading rules beside the frozen labels (plan 4, Task 2). Values in $1,000s."""

import numpy as np
import pytest

from nsw_causal.readings import (
  DELTA_NET,
  DIFFERENCE,
  NO_PRETREND,
  NOT_SUPPORTED,
  SUPPORTED,
  Z_975,
  brackets,
  correspondence,
  effect_in_ci,
  placebo_second_reading,
  pretrend_gate,
  sign_preserving_delta,
  standardized_difference,
  std_diff_agrees,
)
from nsw_causal.verdicts import (
  AGREES,
  INCONCLUSIVE,
  INCONSISTENT,
  MATERIAL,
  PASS,
  bias_verdict,
)


def test_margin_readings_four_cases():
  # bias_verdict at DELTA_NET: inside only, excludes zero only, both, neither
  assert bias_verdict((-1.0, 1.0), (-0.9, 0.9), DELTA_NET) == (AGREES,)
  assert bias_verdict((1.5, 3.0), (1.6, 2.9), DELTA_NET) == (INCONSISTENT,)
  assert bias_verdict((0.1, 1.2), (0.2, 1.1), DELTA_NET) == (INCONSISTENT, AGREES)
  assert bias_verdict((-2.0, 1.0), (-1.9, 0.9), DELTA_NET) == (INCONCLUSIVE,)


def test_correspondence_maps_four_labels():
  assert correspondence((INCONSISTENT, AGREES)) == 'trivial difference'
  assert correspondence((INCONCLUSIVE,)) == 'indeterminacy'
  with pytest.raises(KeyError):
    correspondence((AGREES, INCONSISTENT))


def test_sign_preserving_margin():
  assert sign_preserving_delta(-0.128368) == pytest.approx(0.128368)


def test_effect_in_ci_inclusive():
  assert effect_in_ci(0.593491, (0.593491, 3.62354))
  assert not effect_in_ci(0.5934, (0.593491, 3.62354))


def test_standardized_difference_and_boundary():
  draws = np.array([-1.0, 0.0, 1.0])  # sd = 1
  assert standardized_difference(0.5, draws) == (0.5, 3)
  assert not std_diff_agrees(Z_975)
  assert std_diff_agrees(np.nextafter(Z_975, 0))


def test_standardized_difference_skips_nan():
  assert standardized_difference(1.0, np.array([-1.0, np.nan, 0.0, 1.0])) == (1.0, 3)
  with pytest.raises(ValueError):
    standardized_difference(1.0, np.array([np.nan, 2.0]))


def test_placebo_second_reading_four_cases_and_edges():
  assert placebo_second_reading((-0.5, 0.5)) == PASS  # inside only
  assert placebo_second_reading((-2.16622, -0.686959)) == DIFFERENCE  # excludes zero only
  assert placebo_second_reading((0.1, 0.9)) == PASS  # both
  assert placebo_second_reading((-1.5, 0.5)) == INCONCLUSIVE  # neither
  assert placebo_second_reading((-3.0, -1.5)) == MATERIAL
  assert placebo_second_reading((-1.0, -0.2)) == DIFFERENCE  # -delta_P < lo is strict
  assert placebo_second_reading((-2.0, -1.0)) == DIFFERENCE  # hi < -delta_P is strict


def test_brackets_inclusive():
  assert brackets(1.0, 1.0, 2.0) and brackets(1.0, 2.0, 0.5)
  assert not brackets(1.003610, -0.420914, 0.565647)


def test_pretrend_gate():
  assert pretrend_gate((-3.22795, -0.818625)) == NOT_SUPPORTED
  assert pretrend_gate((-1.07417, 0.159327)) == SUPPORTED
  assert pretrend_gate(None) == NO_PRETREND


def test_correspondence_all_four_labels():
  assert correspondence((AGREES,)) == 'equivalence'
  assert correspondence((INCONSISTENT,)) == 'difference'
  assert correspondence((INCONSISTENT, AGREES)) == 'trivial difference'
  assert correspondence((INCONCLUSIVE,)) == 'indeterminacy'


def test_constants():
  assert DELTA_NET == 1.35
  assert Z_975 == pytest.approx(1.959964, abs=1e-6)


def test_sign_preserving_margin_positive_and_nonfinite():
  assert sign_preserving_delta(0.5) == 0.5
  for bad in (np.nan, np.inf, -np.inf):
    with pytest.raises(ValueError):
      sign_preserving_delta(bad)


def test_effect_in_ci_upper_end_outside_and_bad_interval():
  assert effect_in_ci(3.62354, (0.593491, 3.62354))
  assert not effect_in_ci(3.7, (0.593491, 3.62354))
  with pytest.raises(ValueError):
    effect_in_ci(1.0, (2.0, 1.0))


def test_standardized_difference_ddof_one_and_negative_sign():
  draws = np.array([0.0, 2.0])  # sd with ddof 1 is sqrt(2)
  z, n = standardized_difference(-2.0, draws)
  assert n == 2
  assert z == pytest.approx(-2.0 / np.sqrt(2.0))


def test_standardized_difference_degenerate_draws():
  with pytest.raises(ValueError):
    standardized_difference(1.0, np.array([3.0, 3.0, 3.0]))
  with pytest.raises(ValueError):
    standardized_difference(1.0, np.array([1.0]))
  with pytest.raises(ValueError):
    standardized_difference(1.0, np.array([]))


def test_std_diff_agrees_negative_and_beyond():
  assert std_diff_agrees(-1.0)
  assert std_diff_agrees(np.nextafter(-Z_975, 0))
  assert not std_diff_agrees(-Z_975)
  assert not std_diff_agrees(-3.0)
  assert not std_diff_agrees(3.0)


def test_placebo_second_reading_mixed_edges_and_custom_delta():
  assert placebo_second_reading((0.2, 1.0)) == DIFFERENCE  # hi < delta_P is strict
  assert placebo_second_reading((1.0, 2.0)) == DIFFERENCE  # lo > delta_P is strict, lo > 0
  assert placebo_second_reading((1.5, 3.0)) == MATERIAL
  assert placebo_second_reading((0.0, 0.5)) == PASS  # zero at an end is inside
  assert placebo_second_reading((-0.5, 0.0)) == PASS
  assert placebo_second_reading((-0.3, 1.4)) == INCONCLUSIVE
  assert placebo_second_reading((-1.0, 1.0)) == INCONCLUSIVE  # both strict
  assert placebo_second_reading((-1.0, 1.0), delta_p=2.0) == PASS
  assert placebo_second_reading((-3.0, -2.5), delta_p=2.0) == MATERIAL
  with pytest.raises(ValueError):
    placebo_second_reading((1.0, -1.0))


def test_brackets_endpoints_and_outside():
  assert brackets(2.0, 1.0, 2.0) and brackets(2.0, 2.0, 1.0)
  assert brackets(1.5, 2.0, 1.0)
  assert not brackets(0.9, 1.0, 2.0) and not brackets(2.1, 2.0, 1.0)


def test_pretrend_gate_zero_edges_and_positive():
  assert pretrend_gate((0.0, 1.0)) == SUPPORTED
  assert pretrend_gate((-1.0, 0.0)) == SUPPORTED
  assert pretrend_gate((0.1, 1.0)) == NOT_SUPPORTED
  with pytest.raises(ValueError):
    pretrend_gate((1.0, -1.0))


def test_placebo_second_reading_zero_at_an_end_is_inconclusive():
  # "excludes zero" is strict: an interval that touches zero and leaves +-delta_P is not detected
  assert placebo_second_reading((0.0, 1.5)) == INCONCLUSIVE
  assert placebo_second_reading((-1.5, 0.0)) == INCONCLUSIVE
