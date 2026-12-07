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
