"""The Stage 6 summaries and TABLE.md builder, on synthetic phase 2 rows. No simulation runs."""

import importlib.util
import math
from pathlib import Path

import polars as pl
import pytest

from nsw_causal import readings, simpipe_run, simrun, verdicts
from nsw_causal.intervals import LEVELS, METHODS
from nsw_causal.sensitivity import GRID
from nsw_causal.simpipe_run import PHASE1_META_SCHEMA, PHASE2_SCHEMA
from nsw_causal.simpipe_stat import (
  MARGINS,
  ROW_COLUMNS,
  TARGETS,
  WITHHELD,
  interval_column,
  lambda_name,
)
from nsw_causal.simpipe_table import (
  OUTCOMES,
  correct_outcome,
  coverage,
  failure_summary,
  label_rates,
  lambda_coverage,
  lambda_one_test,
  mc_bias,
  overlap_summary,
  reading_rates,
  render,
)

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / 'scripts' / 'nsw_sim_pipeline_table.py'
BOTH = 'inconsistent + agrees within delta'
SECTIONS = (
  '## Failures',
  '## Monte Carlo bias and the correct outcome',
  '## Verdict outcome rates',
  '## Coverage of τ_R',
  '## CI_Λ coverage',
  '## The q grid (`a_low`)',
  '## Realized overlap',
  '## What this cannot show',
)


def _intervals(lo: float, hi: float, targets=TARGETS, methods=METHODS) -> dict:
  return {
    interval_column(method, target, level, end): value
    for method in methods
    for target in targets
    for level in LEVELS
    for end, value in (('lo', lo), ('hi', hi))
  }


def _cil(lo: float, hi: float) -> dict:
  return {f'cil_{end}_{lambda_name(lam)}': v for lam in GRID for end, v in (('lo', lo), ('hi', hi))}


def make_row(rep: int, **over) -> dict:
  """A non-failed row whose every interval covers tau_R = 1 and whose verdicts all agree."""
  base = dict.fromkeys(ROW_COLUMNS) | {
    'scenario': 'a_low',
    'k': 2.0,
    'rep': rep,
    'q': 0.5,
    'arm': 'A2',
    'n_treated': 150,
    'n_control': 200,
    'n_comparison': 4000,
    'ess_a2': 150.0,
    'tau_r': 1.0,
    'bench': 1.5,
    'estimate': 1.0,
    'se': 0.5,
    'bias': -0.5,
    'se_bias': 0.6,
    'n_boot': 999,
    'n_boot_failed': 0,
    'effect_in_ci': True,
    'std_diff': 0.1,
    'std_diff_agrees': True,
  }
  base |= _intervals(0.0, 2.0) | _cil(0.0, 2.0)
  base |= {f'verdict_{m}_{g}': verdicts.AGREES for m in METHODS for g in MARGINS}
  return base | over


def failed_row(rep: int, error: str = 'OverlapError: the retained region is empty', **over):
  """A failed row that still carries tau_R, the benchmark and the counts (an arm-fit failure)."""
  return make_row(rep, error=error, n_boot_failed=None, **over)


def frame(rows: list[dict]) -> pl.DataFrame:
  return pl.DataFrame(rows, schema=PHASE2_SCHEMA)


def missing(rep: int, **over) -> dict:
  """A non-failed row whose estimate intervals miss tau_R = 1."""
  return make_row(rep, **(_intervals(1.5, 2.5, targets=('est',)) | over))


# correct_outcome --------------------------------------------------------------------------


def test_correct_outcome_rule():
  assert correct_outcome(0.01, 0.05, 3.4) == 'agrees within delta'
  assert correct_outcome(1.79, 0.05, 3.4) == 'inconsistent + agrees within delta'
  assert correct_outcome(4.0, 0.05, 3.4) == 'inconsistent'
  assert correct_outcome(1.79, 0.05, 1.35) == 'inconsistent'


def test_correct_outcome_boundaries():
  # "below twice its MC SE" is strict; "inside the margin" includes the endpoint (verdicts.py).
  assert correct_outcome(0.0999, 0.05, 3.4) == verdicts.AGREES
  assert correct_outcome(0.1, 0.05, 3.4) == BOTH
  assert correct_outcome(-0.0999, 0.05, 3.4) == verdicts.AGREES
  assert correct_outcome(0.15, 0.1, 3.4) == verdicts.AGREES
  assert correct_outcome(3.4, 0.05, 3.4) == BOTH
  assert correct_outcome(-3.4, 0.05, 3.4) == BOTH
  assert correct_outcome(-3.41, 0.05, 3.4) == verdicts.INCONSISTENT
  assert correct_outcome(0.0, 0.0, 3.4) == verdicts.AGREES
  assert correct_outcome(1e-9, 0.0, 3.4) == BOTH
  assert correct_outcome(1.0, math.nan, 3.4) is None
  assert correct_outcome(1.0, 0.05, math.nan) is None


def test_outcomes_match_the_verdict_labels():
  both = ' + '.join(verdicts.bias_verdict((0.5, 1.0), (0.5, 1.0), 3.4))
  assert OUTCOMES == (verdicts.AGREES, verdicts.INCONSISTENT, both, verdicts.INCONCLUSIVE, WITHHELD)
  assert BOTH in OUTCOMES


# coverage ---------------------------------------------------------------------------------


def test_failure_is_not_a_miss():
  # 10 rows: 2 with error, 1 formed-but-missed, 7 covered
  rows = frame([failed_row(0), failed_row(1)] + [missing(2)] + [make_row(r) for r in range(3, 10)])
  row = coverage(rows).row(0, named=True)
  assert (row['n_failed'], row['n_ok'], row['coverage']) == (2, 8, pytest.approx(7 / 8))


def test_failed_rows_are_found_by_error_alone():
  """A failed row that carries a missing interval is not counted, and a non-failed row with a
  null estimate, benchmark and SE still counts."""
  rows = frame(
    [failed_row(0, estimate=1.0, **_intervals(5.0, 6.0))]
    + [make_row(1, estimate=None, bench=None, se=None)]
    + [make_row(r) for r in range(2, 5)]
  )
  for out in coverage(rows).iter_rows(named=True):
    assert (out['n_failed'], out['n_ok'], out['coverage']) == (1, 4, 1.0)
  assert mc_bias(rows).row(0, named=True)['n_failed'] == 1


def test_coverage_groups_and_mc_se():
  rows = frame(
    [missing(0, **_intervals(0.0, 2.0, methods=('pct',)))] + [make_row(r) for r in (1, 2, 3)]
  )
  out = coverage(rows)
  assert out.columns[:5] == ['scenario', 'q', 'arm', 'method', 'level']
  assert out.height == len(METHODS) * len(LEVELS)
  assert out.select('method', 'level').rows() == sorted((m, lvl) for m in METHODS for lvl in LEVELS)
  pct = out.filter(pl.col('method').eq('pct'))
  assert pct.get_column('coverage').to_list() == [1.0, 1.0]
  stud = out.filter(pl.col('method').eq('stud')).row(0, named=True)
  assert stud['coverage'] == pytest.approx(0.75)
  assert stud['mc_se'] == pytest.approx(math.sqrt(0.75 * 0.25 / 4))


def test_coverage_endpoints_count_as_covered():
  rows = frame([make_row(0, **_intervals(1.0, 2.0)), make_row(1, **_intervals(0.0, 1.0))])
  assert coverage(rows).get_column('coverage').to_list() == [1.0] * (len(METHODS) * len(LEVELS))


def test_not_formed_bca_is_neither_miss_nor_failure():
  bca_null = _intervals(None, None, methods=('bca',))
  bca_nan = _intervals(math.nan, math.nan, methods=('bca',))
  bca_reversed = _intervals(2.0, 0.0, methods=('bca',))
  rows = frame(
    [
      make_row(0, **bca_null),
      make_row(1, **bca_nan),
      make_row(2, **bca_reversed),
      failed_row(3),
      missing(4),
    ]
    + [make_row(r) for r in range(5, 10)]
  )
  out = coverage(rows)
  bca = out.filter(pl.col('method').eq('bca')).row(0, named=True)
  assert (bca['n_failed'], bca['n_not_formed'], bca['n_ok']) == (1, 3, 6)
  assert bca['coverage'] == pytest.approx(5 / 6)
  pct = out.filter(pl.col('method').eq('pct')).row(0, named=True)
  assert (pct['n_failed'], pct['n_not_formed'], pct['n_ok']) == (1, 0, 9)
  assert pct['coverage'] == pytest.approx(8 / 9)


def test_coverage_by_scenario_q_and_arm():
  rows = frame(
    [make_row(0, arm='A6', **_intervals(3.0, 4.0, targets=('est',)))]
    + [make_row(0, q=0.25), make_row(0, scenario='e_low', k=2.0)]
    + [make_row(0)]
  )
  out = coverage(rows).filter(pl.col('method').eq('pct') & pl.col('level').eq(0.95))
  assert out.select('scenario', 'q', 'arm', 'coverage').rows() == [
    ('a_low', 0.25, 'A2', 1.0),
    ('a_low', 0.5, 'A2', 1.0),
    ('a_low', 0.5, 'A6', 0.0),
    ('e_low', 0.5, 'A2', 1.0),
  ]


# mc_bias ----------------------------------------------------------------------------------


def test_mc_bias_over_rows_that_did_not_fail():
  rows = frame(
    [make_row(0, estimate=1.5), make_row(1, estimate=2.0, tau_r=0.5), make_row(2, estimate=1.0)]
    + [failed_row(3, estimate=50.0)]
  )
  out = mc_bias(rows).row(0, named=True)
  errors = [0.5, 1.5, 0.0]
  sd = math.sqrt(sum((e - 2 / 3) ** 2 for e in errors) / 2)
  assert (out['n_ok'], out['n_failed']) == (3, 1)
  assert out['mc_bias'] == pytest.approx(2 / 3)
  assert out['mc_se'] == pytest.approx(sd / math.sqrt(3))
  assert out['mean_tau_r'] == pytest.approx((1.0 + 0.5 + 1.0) / 3)


# label_rates ------------------------------------------------------------------------------


def _verdicts(value, methods=METHODS, margins=MARGINS) -> dict:
  return {f'verdict_{m}_{g}': value for m in methods for g in margins}


def test_label_rates_sum_to_one_with_withheld():
  values = [verdicts.AGREES] * 4 + [verdicts.INCONSISTENT, BOTH, verdicts.INCONCLUSIVE]
  values += [WITHHELD, WITHHELD, None]
  rows = frame([make_row(r, **_verdicts(v)) for r, v in enumerate(values)] + [failed_row(10)])
  out = label_rates(rows)
  assert out.height == len(METHODS) * len(MARGINS) * len(OUTCOMES)
  sums = out.group_by('method', 'margin').agg(pl.col('rate').sum()).get_column('rate')
  assert sums.to_list() == pytest.approx([1.0] * (len(METHODS) * len(MARGINS)))
  cell = out.filter(pl.col('method').eq('pct') & pl.col('margin').eq('frozen'))
  rates = dict(zip(cell.get_column('outcome'), cell.get_column('rate'), strict=True))
  assert rates == pytest.approx(
    {
      verdicts.AGREES: 4 / 9,
      verdicts.INCONSISTENT: 1 / 9,
      BOTH: 1 / 9,
      verdicts.INCONCLUSIVE: 1 / 9,
      WITHHELD: 2 / 9,
    }
  )
  first = cell.row(0, named=True)
  assert (first['n_ok'], first['n_failed'], first['n_not_formed']) == (9, 1, 1)
  withheld = cell.filter(pl.col('outcome').eq(WITHHELD)).row(0, named=True)
  assert withheld['mc_se'] == pytest.approx(math.sqrt(2 / 9 * 7 / 9 / 9))


def test_label_rates_zero_outcomes_are_listed_and_sorted():
  rows = frame([make_row(r) for r in range(3)])
  out = label_rates(rows)
  assert out.columns[:6] == ['scenario', 'q', 'arm', 'method', 'margin', 'outcome']
  cell = out.filter(pl.col('method').eq('stud') & pl.col('margin').eq('net'))
  assert cell.get_column('outcome').to_list() == list(OUTCOMES)
  assert cell.get_column('rate').to_list() == [1.0, 0.0, 0.0, 0.0, 0.0]
  assert out.select('method', 'margin').unique(maintain_order=True).rows() == sorted(
    (m, g) for m in METHODS for g in MARGINS
  )


def test_label_rates_ignore_verdicts_on_failed_rows():
  rows = frame([make_row(0), failed_row(1, **_verdicts(verdicts.INCONSISTENT))])
  out = label_rates(rows).filter(pl.col('outcome').eq(verdicts.INCONSISTENT))
  assert out.get_column('rate').to_list() == [0.0] * (len(METHODS) * len(MARGINS))
  assert out.get_column('n_failed').to_list() == [1] * (len(METHODS) * len(MARGINS))


def test_label_rates_rejects_an_unknown_verdict():
  with pytest.raises(ValueError, match='unknown verdict'):
    label_rates(frame([make_row(0, verdict_pct_frozen='agrees')]))


def test_label_rates_mark_the_correct_outcome():
  """MC bias 2.0 with MC SE 0: frozen (3.4) -> both labels, net (1.35) -> inconsistent. At the
  sign margin each replication's own |bench| is the margin: 3 of 4 have |bench| >= 2."""
  benches = [2.5, -3.0, 2.0, 1.0]
  rows = frame([make_row(r, estimate=3.0, bench=b) for r, b in enumerate(benches)])
  out = label_rates(rows).filter(pl.col('method').eq('pct'))

  def share(margin: str, outcome: str) -> float:
    cell = out.filter(pl.col('margin').eq(margin) & pl.col('outcome').eq(outcome))
    return cell.get_column('correct_share').item()

  assert share('frozen', BOTH) == 1.0
  assert share('frozen', verdicts.INCONSISTENT) == 0.0
  assert share('frozen', verdicts.AGREES) == 0.0
  assert share('net', verdicts.INCONSISTENT) == 1.0
  assert share('net', BOTH) == 0.0
  assert share('sign', BOTH) == pytest.approx(0.75)
  assert share('sign', verdicts.INCONSISTENT) == pytest.approx(0.25)
  assert share('sign', WITHHELD) == 0.0


def test_label_rates_correct_outcome_uses_each_q_and_arm():
  rows = frame(
    [make_row(r, estimate=0.9 + 0.1 * r) for r in range(3)]
    + [make_row(r, estimate=r + 9.0, q=0.25) for r in range(3)]
    + [make_row(r, estimate=r + 2.0, arm='A6') for r in range(3)]
  )
  out = label_rates(rows).filter(
    pl.col('method').eq('pct') & pl.col('margin').eq('frozen') & pl.col('correct_share').eq(1.0)
  )
  assert out.select('q', 'arm', 'outcome').rows() == [
    (0.25, 'A2', verdicts.INCONSISTENT),
    (0.5, 'A2', verdicts.AGREES),
    (0.5, 'A6', BOTH),
  ]


# readings ---------------------------------------------------------------------------------


def test_reading_rates():
  rows = frame(
    [make_row(0), make_row(1, effect_in_ci=False), make_row(2, std_diff_agrees=None, std_diff=None)]
    + [failed_row(3, effect_in_ci=False, std_diff_agrees=False)]
  )
  out = reading_rates(rows)
  assert out.get_column('reading').to_list() == ['effect_in_ci', 'std_diff_agrees']
  eff, std = out.iter_rows(named=True)
  assert (eff['n_ok'], eff['n_failed'], eff['n_not_formed']) == (3, 1, 0)
  assert eff['rate'] == pytest.approx(2 / 3)
  assert eff['mc_se'] == pytest.approx(math.sqrt(2 / 3 / 3 / 3))
  assert (std['n_ok'], std['n_not_formed'], std['rate']) == (2, 1, 1.0)


# CI_Lambda --------------------------------------------------------------------------------


def _cil_at(lam: float, lo: float, hi: float) -> dict:
  return {f'cil_lo_{lambda_name(lam)}': lo, f'cil_hi_{lambda_name(lam)}': hi}


def test_lambda_coverage_reads_a2_only():
  rows = frame(
    [make_row(0), make_row(1, **_cil_at(1.0, 2.0, 3.0)), make_row(2, **_cil_at(1.5, None, None))]
    + [make_row(0, arm='A6', **_cil(5.0, 6.0)), failed_row(3, **_cil(5.0, 6.0))]
  )
  out = lambda_coverage(rows)
  assert out.get_column('arm').unique().to_list() == ['A2']
  assert out.get_column('lam').to_list() == list(GRID)
  by_lam = {r['lam']: r for r in out.iter_rows(named=True)}
  assert by_lam[1.0]['coverage'] == pytest.approx(2 / 3)
  assert by_lam[1.0]['mc_se'] == pytest.approx(math.sqrt(2 / 9 / 3))
  assert (by_lam[1.5]['n_ok'], by_lam[1.5]['n_not_formed'], by_lam[1.5]['coverage']) == (2, 1, 1.0)
  assert by_lam[3.0]['n_failed'] == 1


def _lambda_rows(n: int, n_covered: int, **over) -> list[dict]:
  return [
    make_row(r, **(_cil_at(1.0, 0.0, 2.0) if r < n_covered else _cil_at(1.0, 2.0, 3.0)), **over)
    for r in range(n)
  ]


def test_lambda_one_pass_rule():
  # coverage 0.94 over 1000 -> mc_se 0.00751, threshold 0.935, passed; 0.93 -> not passed
  passed = lambda_one_test(frame(_lambda_rows(1000, 940)))
  assert passed['coverage'] == pytest.approx(0.94)
  assert passed['mc_se'] == pytest.approx(0.00751, abs=5e-6)
  assert passed['threshold'] == pytest.approx(0.935, abs=5e-4)
  assert passed['passed'] is True
  failed = lambda_one_test(frame(_lambda_rows(1000, 930)))
  assert failed['coverage'] == pytest.approx(0.93)
  assert failed['passed'] is False


def test_lambda_one_test_reads_a_low_at_half_and_lambda_one():
  rows = (
    _lambda_rows(100, 100)
    + _lambda_rows(100, 0, q=0.25)
    + _lambda_rows(100, 0, scenario='e_low')
    + [failed_row(200 + r) for r in range(5)]
  )
  rows = [r | _cil_at(1.25, 2.0, 3.0) if r['q'] == 0.5 else r for r in rows]
  out = lambda_one_test(frame(rows))
  assert out['coverage'] == 1.0
  assert out['mc_se'] == 0.0
  assert out['threshold'] == pytest.approx(0.95)
  assert out['passed'] is True
  assert (out['n_ok'], out['n_failed']) == (100, 5)


def test_lambda_one_test_needs_a_low_rows():
  with pytest.raises(ValueError, match='a_low'):
    lambda_one_test(frame([make_row(0, scenario='e_low')]))


# failures and overlap ---------------------------------------------------------------------


def test_failure_summary():
  rows = frame(
    [failed_row(0, arm=arm) for arm in ('A2', 'A6')]
    + [failed_row(1, arm=arm, error='EmptyGroupError: no man') for arm in ('A2', 'A6')]
    + [failed_row(2, arm=arm) for arm in ('A2', 'A6')]
    + [failed_row(3, arm='A6', error='LinAlgError: singular'), make_row(3)]
    + [make_row(r, n_boot_failed=r - 4) for r in range(4, 14)]
    + [make_row(r, arm='A6', n_boot_failed=0) for r in range(4, 14)]
  )
  out = failure_summary(rows)
  assert out.select('scenario', 'q', 'arm').rows() == [('a_low', 0.5, 'A2'), ('a_low', 0.5, 'A6')]
  a2, a6 = out.iter_rows(named=True)
  assert (a2['n_reps'], a2['n_failed'], a2['n_ok']) == (14, 3, 11)
  assert a2['reasons'] == 'EmptyGroupError: 1; OverlapError: 2'
  assert a6['reasons'] == 'EmptyGroupError: 1; LinAlgError: 1; OverlapError: 2'
  assert (a2['replicates_failed_median'], a2['replicates_failed_max']) == (4.0, 9)
  assert a2['replicates_failed_p90'] == pytest.approx(8.0)
  assert a6['replicates_failed_max'] == 0
  none = failure_summary(frame([make_row(0)])).row(0, named=True)
  assert none['reasons'] == 'none'


def test_overlap_summary_counts_each_replication_once():
  rows = frame(
    [make_row(r, ess_a2=100.0 + 10 * r, n_comparison=1000 + r) for r in range(5)]
    + [make_row(r, arm='A6', ess_a2=100.0 + 10 * r, n_comparison=1000 + r) for r in range(5)]
    + [failed_row(5, ess_a2=None, n_treated=None, n_control=None, n_comparison=None)]
  )
  out = overlap_summary(rows)
  ess = out.filter(pl.col('statistic').eq('ess_a2')).row(0, named=True)
  assert ess['n_reps'] == 5
  assert ess['median'] == 120.0
  assert ess['mean'] == pytest.approx(120.0)
  assert ess['mc_se'] == pytest.approx(math.sqrt(250.0) / math.sqrt(5))
  assert (ess['min'], ess['max']) == (100.0, 140.0)
  assert out.get_column('statistic').to_list() == [
    'ess_a2',
    'n_treated',
    'n_control',
    'n_comparison',
  ]


# render -----------------------------------------------------------------------------------


def _scenario_rows() -> pl.DataFrame:
  rows = []
  for scenario, k, qs in (
    ('a', 1.0, (0.5,)),
    ('a_low', 2.0, (0.25, 0.5, 0.75)),
    ('e_low', 2.0, (0.5,)),
  ):
    for q in qs:
      for arm in ('A2', 'A6'):
        rows += [make_row(r, scenario=scenario, k=k, q=q, arm=arm) for r in range(4)]
        rows.append(failed_row(4, scenario=scenario, k=k, q=q, arm=arm))
  return frame(rows)


def _meta() -> pl.DataFrame:
  return pl.DataFrame(
    [
      {
        'rep': rep,
        'name': name,
        'k': k,
        'doubled': rep == 0,
        'changed_nsw': 2,
        'ndpost': 500,
        'nskip': 500,
        'chains': 2,
        'n_draws': 1000,
        'seed_first': 1,
        'seed_second': 2,
      }
      for name, k in (('a', 1.0), ('a_low', 2.0), ('e_low', 2.0))
      for rep in range(5)
    ],
    schema=PHASE1_META_SCHEMA,
  )


def _section(text: str, heading: str) -> str:
  start = text.index(heading)
  rest = text[start + len(heading) :]
  ends = [rest.index(h) for h in SECTIONS if h in rest]
  return rest[: min(ends)] if ends else rest


def test_render_has_every_goal_section_and_labels():
  # every section heading above; the strings '*estimate*', '*simulated truth*', '*assumption*', '*exploratory*'  # noqa: E501
  # the e_low CI_Lambda rows carry '*descriptive*'; the A6 a_low rows carry 'biased arm (L4)'
  text = render(_scenario_rows(), _meta(), {'Built by': '`test`'})
  positions = [text.index(heading) for heading in SECTIONS]
  assert positions == sorted(positions)
  assert text.index('- **Built by:** `test`') < positions[0]
  for label in ('*estimate*', '*simulated truth*', '*assumption*', '*exploratory*'):
    assert label in text[: positions[0]]
  lam_rows = [
    line for line in _section(text, '## CI_Λ coverage').splitlines() if '| e_low |' in line
  ]
  assert lam_rows and all('*descriptive*' in line for line in lam_rows)
  for heading in SECTIONS[1:3]:
    a6 = [
      line
      for line in _section(text, heading).splitlines()
      if '| a_low |' in line and '| A6 |' in line
    ]
    assert a6 and all('biased arm (L4)' in line for line in a6)
    assert all('false alarm' not in line for line in a6)


def test_render_tables_are_well_formed():
  """Every table row has as many cells as its header: no cell text breaks the table."""
  text = render(_scenario_rows(), _meta(), {})
  tables = 0
  width = None
  for line in text.splitlines():
    if not line.startswith('|'):
      width = None
      continue
    if width is None:
      width, tables = line.count('|'), tables + 1
    assert line.count('|') == width, line
  assert tables == 10


def test_render_lambda_rows_and_test_line():
  text = render(_scenario_rows(), _meta(), {})
  lam = _section(text, '## CI_Λ coverage')
  lines = lam.splitlines()
  test_rows = [line for line in lines if '| a_low | 0.5000 |' in line]
  other_q = [line for line in lines if '| a_low | 0.2500 |' in line or '| a_low | 0.7500 |' in line]
  assert test_rows and all('test' in line and 'descriptive' not in line for line in test_rows)
  assert other_q and all('*descriptive*' in line for line in other_q)
  assert 'Λ = 1 test (`a_low`, q = 0.5): coverage 1.0000 (MC SE 0.0000)' in lam
  assert 'passed' in lam and 'not passed' not in lam


def test_render_a2_roles_and_q_grid():
  text = render(_scenario_rows(), _meta(), {})
  bias = _section(text, '## Monte Carlo bias and the correct outcome')
  a2 = [line for line in bias.splitlines() if '| a_low |' in line and '| A2 |' in line]
  assert a2 and all('sound design' in line for line in a2)
  e_low = [line for line in bias.splitlines() if '| e_low |' in line]
  assert e_low and all('detection' in line for line in e_low)
  assert 'the headline reading is the role column' in bias
  assert 'is read as a false alarm' in bias
  assert 'Both readings are in the verdict rates.' not in bias
  grid = _section(text, '## The q grid (`a_low`)')
  for q in ('0.2500', '0.5000', '0.7500'):
    assert f'| a_low | {q} |' in grid
  assert '| e_low |' not in grid and '| a |' not in grid
  overlap = _section(text, '## Realized overlap')
  assert 'ess_a2' in overlap and 'doubled' in overlap
  assert 'C33' in _section(text, '## What this cannot show')


def test_render_marks_correct_outcomes_and_failures():
  text = render(_scenario_rows(), _meta(), {})
  rates = _section(text, '## Verdict outcome rates')
  assert '[correct]' in rates
  assert 'effect_in_ci' in rates and 'std_diff_agrees' in rates
  failures = _section(text, '## Failures')
  assert 'OverlapError: 1' in failures


# the script -------------------------------------------------------------------------------


def _script():
  spec = importlib.util.spec_from_file_location('nsw_sim_pipeline_table', SCRIPT)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def _write_inputs(stage6: Path) -> Path:
  rows = _scenario_rows()
  for name in ('a', 'a_low', 'e_low'):
    rows.filter(pl.col('scenario').eq(name)).write_parquet(stage6 / f'phase2_{name}.parquet')
  phase1 = stage6 / 'phase1'
  meta = _meta()
  for name in ('a', 'a_low', 'e_low'):
    (phase1 / name).mkdir(parents=True)
    meta.filter(pl.col('name').eq(name)).write_parquet(phase1 / name / 'meta-0000.parquet')
  return phase1


def _no_simulation(*args, **kwargs):
  raise AssertionError('the table script must run no simulation')


def test_script_builds_table_from_parquet_only(tmp_path, monkeypatch):
  for module, name in (
    (simpipe_run, 'run_phase1'),
    (simpipe_run, 'run_phase2'),
    (simpipe_run, 'phase1_replication'),
    (simpipe_run, 'phase2_replication'),
    (simrun, 'run_scenario'),
  ):
    monkeypatch.setattr(module, name, _no_simulation)
  stage6 = tmp_path / 'stage6'
  stage6.mkdir()
  phase1 = _write_inputs(stage6)
  script = _script()
  assert (
    script.main(['nsw_sim_pipeline_table.py', '--dir', str(stage6), '--phase1', str(phase1)]) == 0
  )
  text = (stage6 / 'TABLE.md').read_text()
  assert text.startswith('# Stage 6 simulation table')
  assert all(heading in text for heading in SECTIONS)
  assert f'- **Phase 1 meta:** `{phase1}`' in text
  assert '| e_low |' in text and '| a |' in text
  assert sorted(p.name for p in stage6.iterdir()) == [
    'TABLE.md',
    'phase1',
    'phase2_a.parquet',
    'phase2_a_low.parquet',
    'phase2_e_low.parquet',
  ]


def test_header_prints_the_phase1_path_relative_to_the_repo_root():
  script = _script()
  stage6 = script.STAGE6_DIR
  line = script.header(['nsw_sim_pipeline_table.py'], stage6, stage6 / 'phase1')['Phase 1 meta']
  assert line == '`reports/nsw/sim/stage6/phase1`'
  assert '/Users/' not in line and str(REPO) not in line


def test_script_reads_every_scenario_file(tmp_path):
  stage6 = tmp_path / 'stage6'
  stage6.mkdir()
  phase1 = _write_inputs(stage6)
  rows, meta = _script().load(stage6, phase1)
  assert rows.sort('scenario', 'q', 'arm', 'rep').equals(
    _scenario_rows().sort('scenario', 'q', 'arm', 'rep')
  )
  assert meta.sort('name', 'rep').equals(_meta().sort('name', 'rep'))


def test_script_default_paths():
  script = _script()
  assert script.STAGE6_DIR == REPO / 'reports' / 'nsw' / 'sim' / 'stage6'
  assert script.SCENARIOS == ('a', 'a_low', 'e_low')
  assert readings.DELTA_NET == 1.35


def test_render_marks_correct_cells_in_the_rate_table():
  """The mark sits in the table cell: "[correct]" at a fixed margin, the share at `sign`."""
  benches = [2.5, -3.0, 2.0, 1.0]
  rows = frame([make_row(r, estimate=3.0, bench=b) for r, b in enumerate(benches)])
  rates = _section(render(rows, _meta(), {}), '## Verdict outcome rates')
  cells = [line for line in rates.splitlines() if line.startswith('| a_low |')]
  frozen = next(line for line in cells if '| pct | frozen |' in line)
  sign = next(line for line in cells if '| pct | sign |' in line)
  assert '0.0000 (0.0000) [correct]' in frozen
  assert '[correct in 0.750]' in sign and '[correct in 0.250]' in sign
  assert '[correct]' not in sign
