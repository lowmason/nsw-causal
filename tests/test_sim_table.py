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
  assert a0['A3 n_dropped (count)'] == 'n/a'
  assert a0['source'] == '`core`'
  assert cell('a', 'A3')['A3 n_dropped (count)'] == '1'
  assert cell('b', 'A5')['n_reps (count)'] == '4'
  assert cell('c', 'A5')['n_reps (count)'] == 'not run (spec §8.1: A5 on (a) and (b) only)'
  assert cell('c', 'A5')['bias (*estimate*)'] == ''
  assert cell('a', 'A5B')['n_reps (count)'].startswith(
    'not run (spec §8.1: A5 on (a) and (b) only;'
  )
  # In scope but absent from the runs: cut, not "not run".
  assert cell('a', 'A5')['n_reps (count)'] == 'cut (spec §4 order)'
  assert cell('d', 'A1')['n_reps (count)'] == 'cut (spec §4 order)'
  assert cell('b', 'A5B')['n_reps (count)'] == 'cut (spec §4 order)'


def _cells(cells) -> pl.DataFrame:
  return pl.DataFrame(
    {'scenario': [s for s, _ in cells], 'arm': [a for _, a in cells]},
    schema={'scenario': pl.String, 'arm': pl.String},
  )


def test_cut_cells_follow_the_runs_present():
  scope = [(s, arm) for arm, scenarios in table.SCOPE.items() for s in scenarios]
  assert len(scope) == 7 * 6 + 2 + 1
  assert table.cut_cells(_cells(scope)) == []
  assert table.cut_lines(_cells(scope))[0].startswith('Cut (spec §4 order): none.')

  without = [cell for cell in scope if cell not in {('d', 'A2'), ('f', 'A6'), ('b', 'A5B')}]
  assert table.cut_cells(_cells(without)) == [('b', 'A5B'), ('d', 'A2'), ('f', 'A6')]
  assert table.cut_lines(_cells(without)) == [
    'Cut (spec §4 order): (b) A5B, (d) A2, (f) A6. These cells are in scope but have no rows.'
  ]
  # Out-of-scope cells present in the runs do not hide a cut, and are never called cut.
  assert table.cut_cells(_cells([*without, ('c', 'A5')])) == table.cut_cells(_cells(without))
  assert table.missing_reason('e', 'A5') == 'not run (spec §8.1: A5 on (a) and (b) only)'
  assert table.missing_reason('f', 'A0') == 'cut (spec §4 order)'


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


def test_a5b_tail_names_the_replication_that_drives_the_gap():
  errors = [0.1, -0.1, 0.2, -0.2, 0.1, -0.1, 0.2, -0.2, 5.0]
  frame = _rows(
    'b',
    'A5B',
    [2.0 + e for e in errors],
    rep=list(range(9)),
    se=[0.2] * 8 + [4.0],
    covered=[True] * 9,
  )
  tail = table.a5b_tail(frame)
  assert tail['rep'] == 8
  assert tail['error'] == pytest.approx(5.0)
  assert tail['se'] == pytest.approx(4.0)
  assert tail['bias_without'] == pytest.approx(0.0)
  assert tail['mean_se_without'] == pytest.approx(0.2)
  assert tail['sd_without'] == pytest.approx(pl.Series(errors[:8]).std(), rel=1e-9)
  assert tail['n_without'] == 8


def _interval_frame(**extra) -> pl.DataFrame:
  rows = _rows('a', 'A3', [2.1, 1.9]).with_columns(
    n_boot=pl.lit(4, dtype=pl.Int64),
    n_boot_failed=pl.lit(0, dtype=pl.Int64),
    boot_sd=pl.lit(0.3),
    covered_boot=pl.lit(True),
    **extra,
  )
  return rows


def test_interval_summary_copes_with_a_run_that_predates_drop_logging():
  old = table.interval_summary(_interval_frame())
  assert 'n_boot_dropped' not in old.columns  # not recorded, so not shown as 0
  new = table.interval_summary(_interval_frame(n_boot_dropped=pl.lit(3, dtype=pl.Int64)))
  assert new.get_column('n_boot_dropped').item() == 6
