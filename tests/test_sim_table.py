"""Tests for `scripts/nsw_sim_table.py` on tiny synthetic run frames. No simulation runs."""

import importlib.util
import sys
from pathlib import Path

import polars as pl
import pytest

from nsw_causal.simrun import SCHEMA

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'nsw_sim_table.py'


def _load_script():
  spec = importlib.util.spec_from_file_location('nsw_sim_table', SCRIPT)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


table = _load_script()


def _rows(scenario: str, arm: str, estimates: list[float], **extra) -> pl.DataFrame:
  n = len(estimates)
  values = {
    'scenario': [scenario] * n,
    'rep': list(range(n)),
    'arm': [arm] * n,
    'estimate': estimates,
    'se': [0.5] * n,
    'truth_att': [2.0] * n,
    'covered': [True, False, True, True][:n],
    'truth_control_mean': [1.0] * n,
    'truth_ate_pooled': [1.0] * n,
    'n_members': [445] * n,
    'dropped': [None] * n,
    'max_rhat': [None] * n,
    'min_bulk_ess': [None] * n,
    'n_divergences': [None] * n,
    'error': [None] * n,
  }
  return pl.DataFrame(values | extra, schema=SCHEMA)


def test_summary_grid_fills_every_cell_in_order():
  frames = {
    'core': pl.concat(
      [
        _rows('a', 'A0', [1.0, 2.0, 3.0, 4.0]),
        _rows('a', 'A3', [2.0, 2.0, 2.0, 2.0], dropped=['', 're75_2', '', '']),
      ]
    ),
    'a5_core': _rows('b', 'A5', [2.5, 2.5, 2.5, 2.5]),
  }
  grid = table.summary_grid(table.run_summaries(frames))
  assert grid.height == len(table.SCENARIOS) * len(table.ARMS)
  assert grid.select('scenario', 'arm').rows() == sorted(grid.select('scenario', 'arm').rows())

  def cell(scenario: str, arm: str) -> dict:
    return grid.filter(pl.col('scenario').eq(scenario), pl.col('arm').eq(arm)).row(0, named=True)

  a0 = cell('a', 'A0')
  assert a0['bias (*estimate*)'] == '0.5000'  # mean of estimate - truth: 2.5 - 2.0
  assert a0['coverage (*estimate*)'] == '0.7500'
  assert a0['mean_truth_att (*simulated truth*)'] == '2.0000'
  assert a0['A3 n_dropped'] == 'n/a'
  assert a0['source'] == '`core`'
  assert cell('a', 'A3')['A3 n_dropped'] == '1'
  assert cell('b', 'A5')['n_reps'] == '4'
  assert cell('c', 'A5')['n_reps'] == 'not run (spec §8.1: A5 on (a) and (b) only)'
  assert cell('c', 'A5')['bias (*estimate*)'] == ''
  assert cell('a', 'A5B')['n_reps'].startswith('not run (spec §8.1: A5 on (a) and (b) only;')


def test_run_summaries_rejects_a_cell_in_two_runs():
  frames = {'core': _rows('a', 'A2', [2.0, 2.1]), 'interval_check': _rows('a', 'A2', [2.0, 1.9])}
  with pytest.raises(ValueError, match='more than one run'):
    table.run_summaries(frames)


def test_paired_shift_by_replication():
  base = pl.concat([_rows('a', 'A2', [2.0, 2.0, 2.0]), _rows('a', 'A0', [1.0, 1.0, 1.0])])
  capped = pl.concat([_rows('f', 'A2', [2.1, 2.3, 2.2]), _rows('f', 'A0', [0.9, 1.0, 1.2])])
  shift = table.paired_shift(base, capped)
  assert shift.get_column('arm').to_list() == ['A0', 'A2']
  a2 = shift.filter(pl.col('arm').eq('A2')).row(0, named=True)
  assert a2['n_pairs'] == 3
  assert a2['mean_shift'] == pytest.approx(0.2)
  assert a2['min_shift'] == pytest.approx(0.1)
  assert a2['n_below_zero'] == 0
  assert shift.filter(pl.col('arm').eq('A0')).get_column('n_below_zero').item() == 1


def test_paired_shift_rejects_unpaired_draws():
  base = _rows('a', 'A2', [2.0, 2.0])
  capped = _rows('f', 'A2', [2.1, 2.2], truth_att=[2.0, 2.5])
  with pytest.raises(ValueError, match='do not share'):
    table.paired_shift(base, capped)


def test_read_header_stops_at_first_section():
  md = (
    '# Title\n\n- **Command:** `uv run x`\n- **Seed:** 7 (child r)\n\n## Summary\n- **Seed:** 9\n'
  )
  assert table.read_header(md) == {'Command': '`uv run x`', 'Seed': '7 (child r)'}
