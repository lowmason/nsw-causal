"""Tests for `nsw_causal.scoring` and `scripts/nsw_prediction_rules.py`. No outcome is loaded."""

import importlib.util
import sys
from pathlib import Path

import polars as pl

from nsw_causal.scoring import BUNDLES, CLAIMS, score

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'nsw_prediction_rules.py'


def _load_script():
  spec = importlib.util.spec_from_file_location('nsw_prediction_rules', SCRIPT)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


rules = _load_script()


def test_rules_on_hand_made_rows():
  assert score('unbiased', 0.15, 0.01, 2.0, 'two_tier') == 'hit'  # 0.15 <= 0.20
  assert score('unbiased', 0.15, 0.01, 2.0, 'single_005') == 'miss'  # 0.15 > 0.10
  assert score('positive', 0.0386, 0.0105, 2.0, 'two_tier') == 'hit'
  assert score('biased', 0.0386, 0.0105, 2.0, 'single_005') == 'miss'
  assert score('negative', 0.2, 0.01, 2.0, 'two_tier') == 'miss'  # wrong sign


def test_two_tier_reproduces_memo():
  table = rules.score_table()  # reads reports/nsw/sim/*.parquet, no outcome
  counts = dict(table.group_by('two_tier').len().sort('two_tier').iter_rows())
  assert counts == {'hit': 40, 'miss': 4, 'not scored': 5}
  single = dict(table.group_by('single_005').len().sort('single_005').iter_rows())
  assert single == {'hit': 37, 'miss': 7, 'not scored': 5}
  assert table.filter(pl.col('two_tier').eq('miss')).get_column('row').to_list() == [24, 36, 37, 38]


def test_first_rule_flips_rows_20_25_26():
  table = rules.score_table()
  changed = table.filter(pl.col('two_tier').ne(pl.col('single_005')))
  assert changed.get_column('row').to_list() == [20, 25, 26]


def test_boundaries_are_inclusive_for_unbiased_and_strict_for_biased():
  # unbiased: |b| <= B_U is a hit. T = 2, s tiny, so B_U = 0.2.
  assert score('unbiased', 0.2, 0.001, 2.0, 'two_tier') == 'hit'
  assert score('unbiased', -0.2, 0.001, 2.0, 'two_tier') == 'hit'
  assert score('unbiased', 0.2001, 0.001, 2.0, 'two_tier') == 'miss'
  assert score('unbiased', 0.1, 0.001, 2.0, 'single_005') == 'hit'
  assert score('unbiased', 0.1001, 0.001, 2.0, 'single_005') == 'miss'
  # 3s dominates when it is larger than the share of T.
  assert score('unbiased', 0.3, 0.1, 2.0, 'two_tier') == 'hit'
  assert score('unbiased', 0.3, 0.1, 2.0, 'single_005') == 'hit'
  assert score('unbiased', 0.3001, 0.1, 2.0, 'single_005') == 'miss'
  # biased: |b| > B_B is a hit, B_B = 3s.
  assert score('biased', 0.03, 0.01, 2.0, 'two_tier') == 'miss'
  assert score('biased', -0.0301, 0.01, 2.0, 'two_tier') == 'hit'
  assert score('positive', 0.03, 0.01, 2.0, 'two_tier') == 'miss'
  assert score('positive', 0.0301, 0.01, 2.0, 'two_tier') == 'hit'
  assert score('negative', -0.0301, 0.01, 2.0, 'two_tier') == 'hit'
  assert score('positive', -0.5, 0.01, 2.0, 'two_tier') == 'miss'
  assert score('negative', 0.5, 0.01, 2.0, 'two_tier') == 'miss'


def test_biased_kind_ignores_sign_and_uses_the_tier_bound():
  assert score('biased', -0.5, 0.01, 2.0, 'two_tier') == 'hit'
  assert score('biased', 0.5, 0.01, 2.0, 'two_tier') == 'hit'
  # single_005 bound for a biased claim is max(3s, 0.05 T) = 0.1.
  assert score('biased', 0.09, 0.01, 2.0, 'single_005') == 'miss'
  assert score('biased', 0.09, 0.01, 2.0, 'two_tier') == 'hit'
  assert score('biased', 0.1001, 0.01, 2.0, 'single_005') == 'hit'


def test_claims_have_49_rows_and_five_not_scored():
  assert [row for row, *_ in CLAIMS] == list(range(1, 50))
  assert [row for row, _, _, kind in CLAIMS if kind is None] == [18, 27, 33, 41, 47]
  assert {arm for _, _, arm, _ in CLAIMS} <= {'A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6'}
  kinds = {row: kind for row, _, _, kind in CLAIMS}
  assert kinds[6] == 'negative'
  assert kinds[7] == 'positive'
  assert kinds[12] == 'biased'
  assert kinds[36] == 'positive'


def test_bundle_verdicts_match_the_memo_under_two_tier():
  table = rules.score_table()
  verdicts = rules.bundle_table(table).get_column('two_tier').to_list()
  assert verdicts == ['hit', 'hit', 'hit', 'hit', 'partial', 'hit', 'partial', 'hit', 'hit']
  assert len(BUNDLES) == 9


def test_bundle_verdict_all_none_partial():
  assert rules.bundle_verdict(['hit', 'hit', 'not scored']) == 'hit'
  assert rules.bundle_verdict(['miss', 'miss']) == 'miss'
  assert rules.bundle_verdict(['hit', 'miss']) == 'partial'
  assert rules.bundle_verdict(['not scored']) == 'not scored'


def test_near_bound_mark_is_within_25_percent_of_the_deciding_bound():
  table = rules.score_table()
  near = table.filter(pl.col('near_two_tier')).get_column('row').to_list()
  assert near == [20]


def test_bundles_hold_the_memo_rows():
  assert [rows for _, rows in BUNDLES] == [
    (1, 2, 3, 4, 5),
    (8, 9, 10),
    (12, 13),
    (15, 16, 17, 18),
    (22, 23, 24, 25, 26, 27, 28),
    (29, 30, 31, 32, 33, 34),
    (36, 37, 38, 39),
    (40, 41),
    (43, 44, 45, 46, 47, 48),
  ]


MEMO = Path(__file__).resolve().parents[1] / 'reports' / 'nsw' / 'DESIGN_MEMO.md'
SIM_TABLE = Path(__file__).resolve().parents[1] / 'scripts' / 'nsw_sim_table.py'


def _memo_rows() -> dict[int, tuple[str, str, str]]:
  """Row -> (scenario, arm, bias cell) from the memo's "Scores" table."""
  out = {}
  for line in MEMO.read_text().splitlines():
    cells = [c.strip() for c in line.split('|')]
    if (
      len(cells) > 6
      and cells[1].isdigit()
      and cells[2].startswith('(')
      and cells[3].startswith('A')
    ):
      out[int(cells[1])] = (cells[2].strip('()'), cells[3], cells[5])
  return out


def test_claims_match_the_memo_scenario_arm_and_bias():
  memo = _memo_rows()
  assert sorted(memo) == list(range(1, 50))
  table = rules.score_table()
  for r in table.iter_rows(named=True):
    scenario, arm, bias_cell = memo[r['row']]
    assert (r['scenario'], r['arm']) == (scenario, arm), r['row']
    if r['kind'] is None:
      assert bias_cell == 'not run', r['row']
    else:
      assert bias_cell.startswith(f'{r["bias"]:.4f} '), r['row']


def _rendered() -> list[str]:
  table = rules.score_table()
  return rules.render(table, rules.bundle_table(table)).splitlines()


def test_written_file_has_both_totals_and_both_score_cells():
  text = '\n'.join(_rendered())
  assert '- Two-tier rule: 40 hits, 4 misses, 5 not scored.' in text
  assert '- First rule: 37 hits, 7 misses, 5 not scored.' in text
  assert '*exploratory*' in text.split('## Totals')[1].split('\n')[0]
  for row in (20, 25, 26):
    cells = [
      c.strip() for c in next(x for x in _rendered() if x.startswith(f'| {row} |')).split('|')
    ]
    assert cells[9] == 'miss'  # score under the first rule
    assert cells[11] == 'hit'  # score under the two-tier rule


def test_written_comparison_claims_match_the_memo():
  memo = {}
  for line in MEMO.read_text().splitlines():
    cells = [c.strip() for c in line.split('|')]
    if len(cells) > 7 and cells[1] in ('C1', 'C2', 'C3', 'C4'):
      memo[cells[1]] = cells[6]
  assert memo == dict.fromkeys(('C1', 'C2', 'C3', 'C4'), 'hit')
  lines = _rendered()
  for claim, verdict in memo.items():
    assert any(x.startswith(f'- {claim}, ') and x.endswith(f': {verdict}.') for x in lines)


def test_runs_match_the_sim_table_script_and_the_header_names_them():
  spec = importlib.util.spec_from_file_location('nsw_sim_table_for_runs', SIM_TABLE)
  sim_table = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = sim_table
  spec.loader.exec_module(sim_table)
  assert rules.RUNS == sim_table.RUNS
  header = next(x for x in _rendered() if x.startswith('- No outcome load'))
  for run in sim_table.RUNS:
    assert f'`{run}.parquet`' in header
