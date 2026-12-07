"""Verdict rules: spec §8.2 for the bias, freeze §4 for the placebo. Values in $1,000s."""

import pytest

from nsw_causal.verdicts import DELTA, DELTA_P, bias_verdict, placebo_verdict


def test_margins_match_freeze():
  # Freeze §2: delta = $3,400. Freeze §4: delta_P = $1,000.
  assert DELTA == 3.4
  assert DELTA_P == 1.0


def test_bias_verdict_boundaries():
  wide = (-10.0, 10.0)
  # The 90% interval equal to (-delta, delta) lies inside the closed interval: agrees.
  assert bias_verdict(wide, (-3.4, 3.4)) == ('agrees within delta',)
  # A 95% interval with lo == 0 does not exclude zero: not inconsistent.
  assert bias_verdict((0.0, 2.0), (0.5, 1.5)) == ('agrees within delta',)
  assert bias_verdict((0.0, 5.0), (0.5, 4.5)) == ('inconclusive',)
  # Both can hold: a detectable bias smaller than delta.
  assert bias_verdict((0.1, 2.0), (0.5, 1.5)) == ('inconsistent', 'agrees within delta')


def test_bias_verdict_other_shapes():
  wide = (-10.0, 10.0)
  # hi95 == 0 does not exclude zero either.
  assert bias_verdict((-2.0, 0.0), (-1.5, -0.5)) == ('agrees within delta',)
  # Either side excluding zero is inconsistent.
  assert bias_verdict((-5.0, -0.1), (-4.5, -0.5)) == ('inconsistent',)
  assert bias_verdict((0.1, 5.0), (0.5, 4.5)) == ('inconsistent',)
  # One end of the 90% interval outside [-delta, delta] is not agreement.
  assert bias_verdict(wide, (-3.4001, 3.0)) == ('inconclusive',)
  assert bias_verdict(wide, (-3.0, 3.4001)) == ('inconclusive',)
  # The margin argument is used.
  assert bias_verdict(wide, (-2.0, 2.0), delta=1.0) == ('inconclusive',)


@pytest.mark.parametrize('interval', [(float('nan'), 1.0), (2.0, 1.0)])
def test_bias_verdict_rejects_bad_intervals(interval):
  with pytest.raises(ValueError):
    bias_verdict(interval, (-1.0, 1.0))
  with pytest.raises(ValueError):
    bias_verdict((-1.0, 1.0), interval)


def test_placebo_verdict_boundaries():
  # L_P == -delta_P is not a pass (strict inequality, freeze §4).
  assert placebo_verdict((-1.0, 0.5)) == 'inconclusive'
  # U_P == -delta_P is not a material discrepancy.
  assert placebo_verdict((-3.0, -1.0)) == 'inconclusive'
  assert placebo_verdict((-0.99, 0.99)) == 'pass'


def test_placebo_verdict_other_shapes():
  assert placebo_verdict((-0.5, 1.0)) == 'inconclusive'  # U_P == delta_P
  assert placebo_verdict((1.0, 3.0)) == 'inconclusive'  # L_P == delta_P
  assert placebo_verdict((-3.0, -1.01)) == 'material discrepancy'
  assert placebo_verdict((1.01, 3.0)) == 'material discrepancy'
  assert placebo_verdict((-2.0, 2.0)) == 'inconclusive'
  assert placebo_verdict((-0.5, 0.5), delta_p=0.4) == 'inconclusive'
  assert placebo_verdict((0.5, 0.8), delta_p=0.4) == 'material discrepancy'
  assert placebo_verdict((-0.8, -0.5), delta_p=0.4) == 'material discrepancy'


@pytest.mark.parametrize('interval', [(float('nan'), 1.0), (2.0, 1.0)])
def test_placebo_verdict_rejects_bad_intervals(interval):
  with pytest.raises(ValueError):
    placebo_verdict(interval)
