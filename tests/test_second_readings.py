"""Tests for `scripts/nsw_second_readings.py` on the stored replicates. No outcome loads."""

import importlib.util
import sys
from pathlib import Path

import polars as pl
import pytest

from nsw_causal.readings import DIFFERENCE

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'nsw_second_readings.py'


def _load_script():
  spec = importlib.util.spec_from_file_location('nsw_second_readings', SCRIPT)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


script = _load_script()


def test_frozen_verdicts_reproduce():
  for (region, arm), frozen in script.FROZEN.items():
    rows = script.region_readings(region, script.POINTS[region], script.load_draws(region))
    assert rows.filter(pl.col('arm').eq(arm)).item(0, 'frozen') == frozen


def test_sign_preserving_margin_rl():
  rows = script.region_readings('R_L', script.POINTS['R_L'], script.load_draws('R_L'))
  assert rows.item(0, 'delta_sign') == pytest.approx(1.00361)
  assert rows.filter(pl.col('arm').eq('A2')).item(0, 'verdict_sign') == 'inconsistent'


def test_points_identity():
  for p in script.POINTS.values():
    assert p.att_a2 - p.bench == pytest.approx(p.b_a2, abs=1e-5)
    assert p.att_a6 - p.bench == pytest.approx(p.b_a6, abs=1e-5)


def test_psid_readings_finite():
  rows = script.region_readings('R_psid', script.POINTS['R_psid'], script.load_draws('R_psid'))
  assert rows.get_column('n_used').to_list() == [1997, 1997]
  assert rows.get_column('std_diff').is_finite().all()


def test_psid_placebo_not_read():
  rows = script.placebo_rows(script.load_placebo_draws())
  assert rows.filter(pl.col('region').eq('R_P,psid')).item(0, 'second') == (
    'withheld (G10); second reading not applied'
  )
  assert rows.filter(pl.col('region').eq('R_P')).item(0, 'second') == DIFFERENCE


def test_placebo_interval_matches_record():
  lo, hi = script.placebo_ci90(script.load_placebo_draws())
  assert (lo, hi) == pytest.approx((-2.16622, -0.686959), abs=5e-6)


def _arm(region: str, arm: str) -> dict:
  rows = script.region_readings(region, script.POINTS[region], script.load_draws(region))
  return rows.filter(pl.col('arm').eq(arm)).row(0, named=True)


def test_net_margin_verdicts():
  assert _arm('R_psid', 'A2')['verdict_net'] == 'inconclusive'
  assert _arm('R_L', 'A2')['verdict_net'] == 'inconsistent'
  assert _arm('R', 'A6')['verdict_net'] == 'agrees within delta'


def test_sign_margin_equals_bench_size():
  for region, points in script.POINTS.items():
    for arm in ('A2', 'A6'):
      assert _arm(region, arm)['delta_sign'] == pytest.approx(abs(points.bench))
  assert _arm('R_L', 'A6')['verdict_sign'] == 'inconclusive'
  assert _arm('R_N', 'A2')['verdict_sign'] == 'agrees within delta'


def test_correspondence_labels():
  assert _arm('R_L', 'A2')['correspondence'] == 'trivial difference'
  assert _arm('R', 'A2')['correspondence'] == 'equivalence'


def test_effect_in_ci_by_region():
  assert _arm('R_L', 'A2')['effect_in_ci'] is False
  assert _arm('R_L', 'A6')['effect_in_ci'] is True
  assert _arm('R', 'A2')['effect_in_ci'] is True


def test_std_diff_values_and_agreement():
  rl = _arm('R_L', 'A2')
  assert rl['std_diff'] == pytest.approx(-3.02, abs=0.01)
  assert rl['std_diff_agrees'] is False
  assert rl['n_used'] == 2000
  assert _arm('R_N', 'A6')['std_diff'] == pytest.approx(1.51, abs=0.01)
  assert _arm('R_N', 'A6')['std_diff_agrees'] is True


def test_n_used_counts_finite_draws_per_region():
  for region in script.POINTS:
    draws = script.load_draws(region)
    for arm in ('A2', 'A6'):
      finite = draws.get_column(f'b_{arm}').is_finite().sum()
      assert _arm(region, arm)['n_used'] == finite


def test_draws_belong_to_their_region():
  for region, points in script.POINTS.items():
    draws = script.load_draws(region)
    assert draws.get_column('bench').median() == pytest.approx(points.bench, abs=0.4)
    assert draws.get_column('att_A6').median() == pytest.approx(points.att_a6, abs=0.4)


def test_pretrend_gate_text():
  assert _arm('R_psid', 'A6')['pretrend'] == (
    'not supported by the pre-trend (44 of 2,000 failed; G10 limit 20)'
  )
  assert _arm('R_psid', 'A6')['pretrend_failed'] == 44
  assert _arm('R', 'A6')['pretrend'] == 'pre-trend interval contains zero'
  assert _arm('R', 'A6')['pretrend_failed'] == 0
  assert _arm('R_L', 'A6')['pretrend'] == 'no pre-trend contrast'
  assert _arm('R_N', 'A6')['pretrend'] == 'no pre-trend contrast'
  assert _arm('R_psid', 'A2')['pretrend'] is None


def test_bracketing_rows():
  rows = script.bracketing_rows()
  assert rows.get_column('region').to_list() == ['R', 'R_psid', 'R_L', 'R_N']
  assert rows.get_column('brackets').to_list() == [True, True, False, True]


def test_placebo_frozen_label_stays():
  rows = script.placebo_rows(script.load_placebo_draws())
  assert rows.filter(pl.col('region').eq('R_P')).item(0, 'frozen') == 'inconclusive'
  assert rows.filter(pl.col('region').eq('R_P,psid')).item(0, 'frozen') == 'withheld (G10)'


def test_main_writes_the_tables(tmp_path, monkeypatch):
  monkeypatch.setattr(script, 'OUTPUT', tmp_path / 'out.md')
  script.main()
  text = (tmp_path / 'out.md').read_text()
  assert '*exploratory*' in text
  assert 'not supported by the pre-trend (44 of 2,000 failed; G10 limit 20)' in text
  assert 'withheld (G10); second reading not applied' in text
  assert '| R_L | A2 | inconsistent, agrees within delta | trivial difference |' in text


def test_effect_in_ci_uses_the_95_percent_interval():
  # R_L benchmark intervals (dollars 1,000s): 90% [0.178, 1.872], 95% [0.005, 2.070].
  base = script.POINTS['R_L']
  draws = script.load_draws('R_L')
  for att, expected in ((0.1, True), (2.0, True), (0.0, False), (2.2, False)):
    points = script.Points(base.bench, att, att, base.b_a2, base.b_a6)
    rows = script.region_readings('R_L', points, draws)
    assert rows.get_column('effect_in_ci').to_list() == [expected, expected]


def test_bracketing_wording_per_region(tmp_path, monkeypatch):
  monkeypatch.setattr(script, 'OUTPUT', tmp_path / 'out.md')
  script.main()
  text = (tmp_path / 'out.md').read_text()
  section = text.split('## R10')[1].split('## R11')[0]
  rows = {line.split(' | ')[0].lstrip('| '): line for line in section.splitlines()}
  assert 'conditions on 1974 and 1975 earnings' in rows['R']
  assert 'conditions on 1974 and 1975 earnings' in rows['R_psid']
  assert 'conditions on re75 and the demographic terms only' in rows['R_L']
  assert 'conditions on re75 and the demographic terms only' in rows['R_N']
  flat = ' '.join(text.split())
  assert 'measure of Wang et al. (2023), who divide' in flat
  assert 'Wang et al. (2023) and Franklin et al. (2021), who divide' not in flat
  assert (
    "The reading is suggestive because Ding and Li's two testable conditions (Condition 1, "
    'stationarity, and Condition 2, stochastic monotonicity; pages 609-610) were not checked '
    'here, and the intervals overlap widely.'
  ) in flat
  for old in ('A2 also conditions on 1974 earnings', 'still do not hold exactly'):
    assert old not in flat
  assert 'do not hold exactly' not in flat


def test_every_heading_and_the_header_carry_exploratory(tmp_path, monkeypatch):
  monkeypatch.setattr(script, 'OUTPUT', tmp_path / 'out.md')
  script.main()
  lines = (tmp_path / 'out.md').read_text().splitlines()
  headings = [line for line in lines if line.startswith('#')]
  assert len(headings) == 6
  assert all('*exploratory*' in line for line in headings)
  assert any('Every number and label here is *exploratory*' in line for line in lines)


def test_g10_count_text_boundary(monkeypatch):
  interval = (-3.22795, -0.818625)
  for failed, printed in ((20, False), (21, True)):
    monkeypatch.setitem(script.PRETREND, 'R_psid', (interval, failed))
    gate, count = script.pretrend_text('R_psid')
    assert count == failed
    assert gate.startswith('not supported by the pre-trend')
    assert ('G10 limit 20' in gate) is printed
    if printed:
      assert gate.endswith('(21 of 2,000 failed; G10 limit 20)')
