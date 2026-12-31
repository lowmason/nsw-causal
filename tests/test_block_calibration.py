"""Tests for `src/nsw_causal/block_calibration.py` and `scripts/nsw_block_calibration.py` (plan 6,
Task 7, R20). No outcome loads.

The plan's three tests come first, as the plan wrote them. The module tests use synthetic ratios
and frames, and the real covariate frames through `region_frames.covariate_frame`. The script
tests check its helpers on synthetic inputs, its readers on the committed results files, `main` on
stubs, and the committed `block_calibration.md` of the one real run. An autouse fixture makes the
outcome routes and the access-log writer raise, and a guarded `np.loadtxt` refuses any read of the
re78 column of a real raw file, so a wrong call fails instead of loading.
"""

import ast
import dataclasses
import importlib.util
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import nsw_causal.block_calibration as block_calibration
from nsw_causal import nsw, realdata, region_frames, sensitivity
from nsw_causal.block_calibration import (
  BLOCKS,
  QUANTILES,
  BlockRow,
  block_ratios,
  block_row,
  block_rows,
  block_summary,
  reduced_terms,
  share_in_box,
  share_key,
  spread_centered,
)
from nsw_causal.calibrate import CalibrationError
from nsw_causal.design import CONFIG
from nsw_causal.realdata import retained_frame
from nsw_causal.region_frames import REGIONS, covariate_frame
from nsw_causal.sensitivity import GRID, _a2_odds_on, calibration_ratios
from nsw_causal.trim import LogisticConvergenceError
from tests.test_realdata import make_covariates, make_region

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'reports' / 'nsw' / 'results'
REAL_LOG = ROOT / 'reports' / 'nsw' / 'ACCESS_LOG.md'
SPEC = ROOT / 'specs' / 'completed' / 'nsw-benchmark.md'


def _load(name: str):
  spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


script = _load('nsw_block_calibration')
Printed = script.Printed


@pytest.fixture(autouse=True)
def _no_outcome_route(monkeypatch):
  def refuse(*args, **kwargs):
    raise RuntimeError('a test tried to load outcomes or write the access log')

  monkeypatch.setattr(nsw, 'load_outcomes', refuse)
  monkeypatch.setattr(nsw, 'log_access', refuse)
  monkeypatch.setattr(region_frames, 'read_lalonde_outcomes', refuse)


REAL_RAW = {
  nsw.REPO_ROOT / 'data/raw/nsw': 9,  # column index of re78
  nsw.REPO_ROOT / 'data/raw/nsw_lalonde': 8,
}
_REAL_LOADTXT = np.loadtxt


def _guarded_loadtxt(fname, *args, **kwargs):
  """Refuse a real raw file unless `usecols` is given and leaves out its re78 column."""
  if isinstance(fname, str | os.PathLike):
    path = Path(fname).resolve()
    for folder, outcome in REAL_RAW.items():
      if path.is_relative_to(folder):
        usecols = kwargs.get('usecols')
        if usecols is None or outcome in np.atleast_1d(list(usecols)) or -1 in list(usecols):
          raise RuntimeError(f'a test tried to read the outcome column of {path.name}')
  return _REAL_LOADTXT(fname, *args, **kwargs)


@pytest.fixture(autouse=True)
def _block_real_raw_files(monkeypatch):
  """Replace the conftest guard, which refuses every read of data/raw/nsw: a real raw file is read
  only through `usecols` that leave out re78, so the covariate frames can be built."""
  monkeypatch.setattr(np, 'loadtxt', _guarded_loadtxt)


# Plan tests (plan 6, Task 7 Step 1).


def test_re75_block_is_the_frozen_ratio():
  frame = covariate_frame(REGIONS['R'])
  assert block_ratios(frame, 're75') == pytest.approx(calibration_ratios(frame), rel=1e-12)


def test_blocks_cover_phi_once():
  assert sorted(t for terms in BLOCKS.values() for t in terms) == sorted(CONFIG.phi_terms)


def test_spread_is_one_for_a_constant_ratio():
  assert block_summary(np.full(100, 1.3), GRID)['spread_centered'] == pytest.approx(1.0)


# The blocks of D3 and the reduced fits.


def test_blocks_are_those_of_d3_in_order():
  assert list(BLOCKS.items()) == [
    ('age', ('age', 'age2')),
    ('educ', ('educ', 'educ2')),
    ('black', ('black',)),
    ('hisp', ('hisp',)),
    ('married', ('married',)),
    ('nodegree', ('nodegree',)),
    ('re74', ('re74', 're74_2', 'u74')),
    ('re75', ('re75', 're75_2', 'u75')),
  ]


@pytest.mark.parametrize('block', list(BLOCKS))
def test_reduced_terms_leave_out_the_whole_block_in_phi_order(block):
  reduced = reduced_terms(block)
  assert reduced == tuple(t for t in CONFIG.phi_terms if t not in BLOCKS[block])
  assert len(reduced) == len(CONFIG.phi_terms) - len(BLOCKS[block])
  assert not set(reduced) & set(BLOCKS[block])


def test_the_re75_block_leaves_out_the_frozen_calibration_terms():
  assert reduced_terms('re75') == sensitivity.REDUCED_TERMS
  assert BLOCKS['re75'] == CONFIG.sensitivity_calibration_terms


def test_reduced_terms_refuse_an_unknown_block():
  with pytest.raises(KeyError):
    reduced_terms('re78')


@pytest.mark.parametrize('block', list(BLOCKS))
def test_block_ratios_are_the_frozen_ratio_on_the_full_and_the_reduced_phi(block, monkeypatch):
  calls = []

  def spy(frame, full_terms, reduced):
    calls.append((frame, tuple(full_terms), tuple(reduced)))
    return np.array([1.0, 2.0])

  monkeypatch.setattr(block_calibration, 'calibration_ratios', spy)
  frame = object()
  assert block_ratios(frame, block).tolist() == [1.0, 2.0]
  assert calls == [(frame, CONFIG.phi_terms, reduced_terms(block))]


@pytest.fixture(scope='module')
def synthetic_frame():
  covariates = make_covariates({'treated': 60, 'control': 40, 'cps': 400}, 11)
  return retained_frame(covariates, make_region(covariates, {'cps': (0, 1, 2)}))


@pytest.mark.parametrize('block', ['age', 'black', 're74'])
def test_block_ratios_on_a_synthetic_region(synthetic_frame, block):
  r = block_ratios(synthetic_frame, block)
  expected = _a2_odds_on(synthetic_frame, CONFIG.phi_terms) / _a2_odds_on(
    synthetic_frame, reduced_terms(block)
  )
  assert r.shape == (397,)
  np.testing.assert_array_equal(r, expected)


# The summary of D3: the frozen uncentered summary and `spread_centered`.


def test_quantiles_are_those_of_the_frozen_calibration():
  assert QUANTILES == (0.05, 0.25, 0.5, 0.75, 0.95)


def test_share_key_prints_lambda_as_the_frozen_table_does():
  assert [share_key(lam) for lam in GRID] == [
    'share_1',
    'share_1.25',
    'share_1.5',
    'share_2',
    'share_3',
  ]
  assert share_key(1.0752) == 'share_1.0752'


def test_block_summary_keys_on_the_grid():
  summary = block_summary(np.array([0.5, 1.0, 2.0]), GRID)
  assert list(summary) == [
    'q05',
    'q25',
    'q50',
    'q75',
    'q95',
    'mean',
    'share_1',
    'share_1.25',
    'share_1.5',
    'share_2',
    'share_3',
    'spread_centered',
  ]


def test_block_summary_takes_its_lambdas_from_the_argument():
  summary = block_summary(np.array([0.5, 1.0, 2.0]), (2.0, 1.0))
  assert [k for k in summary if k.startswith('share_')] == ['share_2', 'share_1']
  assert summary['share_2'] == 1.0
  assert summary['share_1'] == pytest.approx(1 / 3)


def test_block_summary_quantiles_use_the_linear_rule_and_the_mean_is_uncentered():
  summary = block_summary(np.array([5.0, 1.0, 4.0, 2.0, 3.0]), GRID)
  assert [summary[k] for k in ('q05', 'q25', 'q50', 'q75', 'q95')] == pytest.approx(
    [1.2, 2.0, 3.0, 4.0, 4.8]
  )
  assert summary['mean'] == 3.0


def test_block_summary_matches_the_frozen_expressions_on_random_ratios():
  r = np.exp(np.random.default_rng(3).normal(0.1, 0.8, 501))
  summary = block_summary(r, GRID)
  for q, key in zip(QUANTILES, ('q05', 'q25', 'q50', 'q75', 'q95'), strict=True):
    assert summary[key] == float(np.quantile(r, q))
  assert summary['mean'] == float(r.mean())
  for lam in GRID:
    assert summary[share_key(lam)] == float(np.mean((r >= 1.0 / lam) & (r <= lam)))
  assert summary['spread_centered'] == spread_centered(r)


def test_share_in_box_is_closed_at_both_ends():
  r = np.array([0.5, 2.0, 0.4999999, 2.0000001, 1.0])
  assert share_in_box(r, 2.0) == pytest.approx(3 / 5)
  assert share_in_box(r, 1.25) == pytest.approx(1 / 5)


def test_share_at_lambda_one_is_the_share_of_ratios_equal_to_one():
  r = np.array([1.0, 1.0, 1.0 + 1e-12, 1.0 - 1e-12])
  assert share_in_box(r, 1.0) == 0.5
  assert block_summary(r, GRID)['share_1'] == 0.5


@pytest.mark.parametrize(
  ('r', 'expected'),
  [
    ((1.0, 4.0), 2.0),  # g = 2; the arithmetic mean 2.5 would give 2.05
    ((1.0, 1.0, 1.0, 8.0), 8.0**0.25),  # the median, not the mean, of the factors
    ((1.0, 2.0, 8.0), np.cbrt(16.0)),  # g = 16^(1/3); the man at 1 sits at g/r
    ((0.25, 0.5, 2.0, 4.0), 3.0),  # g = 1; factors 4, 2, 2, 4; median 3
  ],
  ids=['two men', 'median of four', 'below g', 'even count'],
)
def test_spread_centered_is_the_median_factor_from_the_geometric_mean(r, expected):
  assert spread_centered(np.array(r)) == pytest.approx(expected, rel=1e-12)
  assert block_summary(np.array(r), GRID)['spread_centered'] == pytest.approx(expected, rel=1e-12)


def test_spread_centered_ignores_the_scale_of_r_and_is_never_below_one():
  rng = np.random.default_rng(5)
  for _ in range(20):
    r = np.exp(rng.normal(rng.normal(), rng.uniform(0.01, 2.0), rng.integers(1, 40)))
    assert spread_centered(r) >= 1.0 - 1e-12
    assert spread_centered(7.0 * r) == pytest.approx(spread_centered(r), rel=1e-9)


@pytest.mark.parametrize(
  'r',
  [
    np.array([]),
    np.array([1.0, 0.0]),
    np.array([1.0, -2.0]),
    np.array([1.0, np.inf]),
    np.array([1.0, np.nan]),
    np.ones((2, 2)),
  ],
  ids=['empty', 'zero', 'negative', 'infinite', 'nan', 'two-d'],
)
def test_block_summary_and_the_spread_refuse_ratios_that_are_not_positive_and_finite(r):
  with pytest.raises(ValueError, match='ratios'):
    block_summary(r, GRID)
  with pytest.raises(ValueError, match='ratios'):
    spread_centered(r)


# A failed reduced fit (sampledef.FAILURES) gives a row marked failed.


@pytest.mark.parametrize(
  'error',
  [
    LogisticConvergenceError('no convergence in 50 Newton steps'),
    CalibrationError('balance failed'),
    np.linalg.LinAlgError('Singular matrix'),
  ],
  ids=['logistic', 'calibration', 'linalg'],
)
def test_block_row_marks_a_failed_fit_with_its_reason(error, monkeypatch):
  def fail(frame, block):
    raise error

  monkeypatch.setattr(block_calibration, 'block_ratios', fail)
  row = block_row(object(), 'educ', GRID)
  assert row.block == 'educ'
  assert row.failed
  assert row.ratios is None and row.summary is None
  assert row.error == f'{type(error).__name__}: {error}'


@pytest.mark.parametrize(
  'error', [ValueError('bad frame'), RuntimeError('a test tried'), KeyError('re78')]
)
def test_block_row_lets_any_other_error_through(error, monkeypatch):
  def fail(frame, block):
    raise error

  monkeypatch.setattr(block_calibration, 'block_ratios', fail)
  with pytest.raises(type(error)):
    block_row(object(), 'educ', GRID)


def test_block_row_holds_the_ratios_and_their_summary(monkeypatch):
  r = np.array([0.5, 1.0, 1.0, 3.0])
  monkeypatch.setattr(block_calibration, 'block_ratios', lambda frame, block: r)
  row = block_row(object(), 'hisp', (1.0, 2.0))
  assert isinstance(row, BlockRow)
  assert not row.failed and row.error is None
  assert row.ratios is r
  assert row.summary == block_summary(r, (1.0, 2.0))


def test_block_rows_run_every_block_in_order_and_keep_a_failure_to_its_row(monkeypatch):
  def ratios(frame, block):
    if block == 'married':
      raise LogisticConvergenceError('separation')
    return np.full(3, 1.0 + list(BLOCKS).index(block))

  monkeypatch.setattr(block_calibration, 'block_ratios', ratios)
  rows = block_rows(object(), GRID)
  assert list(rows) == list(BLOCKS)
  assert [row.block for row in rows.values()] == list(BLOCKS)
  assert [b for b, row in rows.items() if row.failed] == ['married']
  assert rows['married'].error == 'LogisticConvergenceError: separation'
  for i, block in enumerate(BLOCKS):
    if block != 'married':
      assert rows[block].summary['mean'] == 1.0 + i
      assert rows[block].summary['spread_centered'] == pytest.approx(1.0)


def test_block_rows_on_a_synthetic_region_match_block_ratios(synthetic_frame):
  rows = block_rows(synthetic_frame, GRID)
  for block, row in rows.items():
    r = block_ratios(synthetic_frame, block)
    np.testing.assert_array_equal(row.ratios, r)
    assert row.summary == block_summary(r, GRID)
    assert math.isfinite(row.summary['spread_centered'])


# The script: settings and its inputs on record.


def test_settings_are_the_pinned_ones():
  assert script.OUTPUT == RESULTS / 'block_calibration.md'
  assert script.RESULTS_DIR == RESULTS
  assert script.COMMAND == 'uv run python scripts/nsw_block_calibration.py'
  assert script.DEVIATIONS == Path('reports/nsw/DEVIATIONS.md')
  assert script.ROW_TAG == 'Block calibration of Λ (requirement 20'
  assert script.REGION_NAMES == ('R', 'R_psid')
  assert script.LABELS == {'R': 'CPS-SSA-1', 'R_psid': 'PSID-1'}
  assert script.STAR_KINDS == ('frozen', 'sharp')
  assert script.SIGNIFICANT == 6
  assert script.MEAN_SIGNIFICANT == 4
  assert script.GRID == GRID
  assert script.SUMMARY_KEYS == (
    'q05',
    'q25',
    'q50',
    'q75',
    'q95',
    'mean',
    'share_1',
    'share_1.25',
    'share_1.5',
    'share_2',
    'share_3',
    'spread_centered',
  )
  assert [(module.__name__, name) for module, name in script.OUTCOME_ROUTES] == [
    ('nsw_causal.nsw', 'load_outcomes'),
    ('nsw_causal.nsw', 'log_access'),
    ('nsw_causal.region_frames', 'read_lalonde_outcomes'),
  ]


def test_importing_the_script_prints_and_logs_nothing(capsys):
  before = REAL_LOG.read_bytes()
  spec = importlib.util.spec_from_file_location(
    'nsw_block_calibration_again', ROOT / 'scripts' / 'nsw_block_calibration.py'
  )
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  assert tuple(capsys.readouterr()) == ('', '')
  assert REAL_LOG.read_bytes() == before
  assert callable(module.main)


def test_the_script_calls_main_only_under_the_main_guard():
  # Read from the source, not by import: a broken guard would run the real analysis on import.
  tree = ast.parse((ROOT / 'scripts' / 'nsw_block_calibration.py').read_text())
  *rest, guard = tree.body
  assert ast.unparse(guard) == "if __name__ == '__main__':\n    main()"
  calls = [
    ast.unparse(node)
    for statement in rest
    if not isinstance(statement, ast.FunctionDef | ast.ClassDef)
    for node in ast.walk(statement)
    if isinstance(node, ast.Call)
  ]
  # The module level builds constants only; it calls no function that reads or writes a file.
  effects = re.compile(r'\b(main|read_\w+|write_\w+|_git|run_region|prepare)\(')
  assert [c for c in calls if effects.search(c)] == []


STARS_ON_RECORD = {
  'R': {'frozen': ('1.0752', 'sensitivity.md:35'), 'sharp': ('1.0964', 'sharp_bounds.md:66')},
  'R_psid': {'frozen': ('1.0000', 'psid.md:300'), 'sharp': ('1.0000', 'sharp_bounds.md:67')},
}


def test_lambda_stars_are_read_from_the_cited_lines():
  for region, expected in STARS_ON_RECORD.items():
    found = script.read_stars(region)
    assert list(found) == ['frozen', 'sharp']
    assert {kind: (p.text, p.source) for kind, p in found.items()} == expected


def test_the_sharp_lambda_star_is_the_sharp_column_of_its_region_row():
  lines = (RESULTS / 'sharp_bounds.md').read_text().splitlines()
  assert cells(lines[63])[:4] == ['region', 'sample', 'Λ\\* frozen', 'Λ\\* sharp']
  for region, line in (('R', 66), ('R_psid', 67)):
    row = cells(lines[line - 1])
    stars = script.read_stars(region)
    assert row[:2] == [region, script.LABELS[region]]
    # The frozen value in the sharp-bounds row is the one on record in the frozen file.
    assert row[2:4] == [stars['frozen'].text, stars['sharp'].text]


RECORD_ON_FILE = {
  'R': {
    'q05': ('0.146056', 'sensitivity.md:49', 6),
    'q25': ('0.63914', 'sensitivity.md:50', 6),
    'q50': ('0.980479', 'sensitivity.md:51', 6),
    'q75': ('1.14369', 'sensitivity.md:52', 6),
    'q95': ('2.59578', 'sensitivity.md:53', 6),
    'mean': ('1.187', 'sensitivity.md:45', 4),
    'share_1': ('0', 'sensitivity.md:61', 6),
    'share_1.25': ('0.473486', 'sensitivity.md:62', 6),
    'share_1.5': ('0.608193', 'sensitivity.md:63', 6),
    'share_2': ('0.742649', 'sensitivity.md:64', 6),
    'share_3': ('0.85147', 'sensitivity.md:65', 6),
  },
  'R_psid': {
    'q05': ('0.136173', 'psid.md:307', 6),
    'q25': ('0.313724', 'psid.md:308', 6),
    'q50': ('0.75306', 'psid.md:309', 6),
    'q75': ('1.1669', 'psid.md:310', 6),
    'q95': ('3.72239', 'psid.md:311', 6),
    'share_1': ('0', 'psid.md:312', 6),
    'share_1.25': ('0.26021', 'psid.md:313', 6),
    'share_1.5': ('0.367561', 'psid.md:314', 6),
    'share_2': ('0.493582', 'psid.md:315', 6),
    'share_3': ('0.66161', 'psid.md:316', 6),
  },
}


def test_the_record_is_read_from_the_cited_lines():
  for region, expected in RECORD_ON_FILE.items():
    found = script.read_record(region)
    assert {key: (p.text, p.source, digits) for key, (p, digits) in found.items()} == expected


def test_the_record_covers_the_frozen_summary():
  # Every frozen summary value on file: no spread (D3 adds it), and psid.md prints no mean.
  assert set(script.RECORD['R']) == set(script.SUMMARY_KEYS) - {'spread_centered'}
  assert set(script.RECORD['R_psid']) == set(script.SUMMARY_KEYS) - {'spread_centered', 'mean'}
  sensitivity_md = (RESULTS / 'sensitivity.md').read_text().splitlines()
  assert sensitivity_md[46] == '| quantile | r |'
  assert sensitivity_md[58] == '| lambda | share_in_box |'
  assert 'r_j is his A2 odds on the full phi over his A2 odds on phi without' in sensitivity_md[44]
  psid_md = (RESULTS / 'psid.md').read_text().splitlines()
  assert psid_md[293] == '## R_psid: Λ*, Λ_b and calibration ratios'


def test_read_printed_reads_the_value_of_a_matching_line():
  source = script.Source('x.md', 2, script._row('0.05'))
  assert source.cite == 'x.md:2'
  assert script.read_printed(source, 'head\n| 0.05 | 0.123 |\n') == Printed('0.123', 'x.md:2')
  star = script.read_printed(script.STARS['R']['frozen'], '\n' * 34 + 'Λ\\* = 1.2345\n')
  assert star == Printed('1.2345', 'sensitivity.md:35')
  assert star.value == 1.2345


@pytest.mark.parametrize(
  ('source', 'text'),
  [
    (script.Source('x.md', 2, script._row('0.05')), 'head\n| 0.25 | 0.123 |\n'),
    (script.Source('x.md', 3, script._row('0.05')), 'head\n| 0.05 | 0.123 |\n'),
    (script.Source('x.md', 0, script._row('0.05')), '| 0.05 | 0.123 |\n'),
    (script.STARS['R']['frozen'], '\n' * 34 + 'Λ\\* = > 96\n'),
    (script.STARS['R']['frozen'], '\n' * 34 + 'Λ\\* = 1.0752 (frozen)\n'),
  ],
  ids=['another label', 'past the end', 'line 0', 'not a number', 'more text on the line'],
)
def test_read_printed_refuses_a_line_that_does_not_match(source, text):
  with pytest.raises(ValueError, match=re.escape(source.cite)):
    script.read_printed(source, text)


# The record check: the `re75` row at the printed digits.


def _record(region: str) -> dict:
  return {
    key: (Printed(text, source), digits)
    for key, (text, source, digits) in RECORD_ON_FILE[region].items()
  }


def _re75_rows(region: str, **changes) -> dict:
  summary = {key: float(text) for key, (text, _, _) in RECORD_ON_FILE[region].items()}
  summary |= {'spread_centered': 1.5} | changes
  return {'re75': BlockRow('re75', np.ones(2), summary)}


@pytest.mark.parametrize('region', ['R', 'R_psid'])
def test_record_errors_accept_the_record(region):
  errors, detail = script.record_errors(region, _re75_rows(region), _record(region))
  assert errors == []
  for key, (text, source, _) in RECORD_ON_FILE[region].items():
    assert f'{key} {text} (`{source}`)' in detail
  assert detail.startswith(f'the {len(RECORD_ON_FILE[region])} values on record equal')


def test_record_errors_compare_the_mean_at_its_four_printed_digits():
  rows = _re75_rows('R', mean=1.18712)
  assert script.record_errors('R', rows, _record('R'))[0] == []


@pytest.mark.parametrize(
  ('region', 'key', 'value'),
  [
    ('R', 'q05', 0.146057),
    ('R', 'mean', 1.1876),
    ('R', 'share_1', 1e-7),
    ('R', 'share_3', 0.85148),
    ('R_psid', 'q95', 3.72238),
    ('R_psid', 'share_1.25', 0.26022),
  ],
)
def test_record_errors_flag_each_value_off_its_printed_digits(region, key, value):
  errors, _ = script.record_errors(region, _re75_rows(region, **{key: value}), _record(region))
  (text, source, _) = RECORD_ON_FILE[region][key]
  assert len(errors) == 1
  assert errors[0].startswith(f'{region}: the re75 {key} prints ')
  assert f'the record {text} ({source})' in errors[0]


@pytest.mark.parametrize(
  ('rows', 'message'),
  [
    ({'re75': BlockRow('re75', None, None, 'LinAlgError: Singular matrix')}, 'failed (LinAlgError'),
    ({}, 'is missing'),
  ],
  ids=['failed', 'missing'],
)
def test_record_errors_need_a_re75_row(rows, message):
  errors, _ = script.record_errors('R_psid', rows, _record('R_psid'))
  assert len(errors) == 1 and errors[0].startswith('R_psid: the re75 row') and message in errors[0]


# The DEVIATIONS row (R1): committed at HEAD before the run.

DEV_HEAD = (
  '# Deviations\n\n| Date | Change | Files | Timing | Reason | Label |\n|---|---|---|---|---|---|\n'
  '| 2026-12-06 | old | f | t | r | l |\n\n## After G5 (exploratory)\n\n'
  '| Date | Change | Files | Timing | Reason | Label |\n|---|---|---|---|---|---|\n'
  '| 2026-12-09 | sharp bounds, purpose `post-G5 sharp bounds (R19)` | f | t | r | x |\n'
)


def _dev_row(date: str = '2026-12-09', change: str = script.ROW_TAG + ', plan 6, D3)') -> str:
  return f'| {date} | {change} on R and R_psid | f | t | r | *exploratory* |\n'


def test_deviation_rows_find_the_row_below_after_g5_that_starts_with_the_tag():
  assert script.deviation_rows(DEV_HEAD + _dev_row()) == [_dev_row().rstrip('\n')]
  assert script.deviation_rows(DEV_HEAD) == []
  # Above the "After G5" heading a row does not count.
  above = DEV_HEAD.replace('| 2026-12-06 | old |', _dev_row().split(' on R and')[0])
  assert script.deviation_rows(above) == []
  assert script.deviation_rows(_dev_row()) == []
  # The tag must start the Change cell.
  assert script.deviation_rows(DEV_HEAD + _dev_row(change='See ' + script.ROW_TAG)) == []
  assert script.deviation_rows(DEV_HEAD + _dev_row(change='Block calibration of Λ')) == []


def test_deviation_errors_accept_the_committed_row_on_or_after_its_date():
  text = DEV_HEAD + _dev_row()
  assert script.deviation_errors(text, text, '2026-12-09') == []
  assert script.deviation_errors(text, text, '2026-12-10') == []


@pytest.mark.parametrize(
  ('head', 'work', 'today', 'message'),
  [
    (DEV_HEAD, DEV_HEAD + _dev_row(), '2026-12-09', 'differs from HEAD'),
    (DEV_HEAD, DEV_HEAD, '2026-12-09', '0 "After G5" rows'),
    (DEV_HEAD + _dev_row() * 2, DEV_HEAD + _dev_row() * 2, '2026-12-09', '2 "After G5" rows'),
    (DEV_HEAD + _dev_row(), DEV_HEAD + _dev_row(), '2026-12-08', "dated '2026-12-09'"),
    # Not ISO, and it sorts before the run's date, so only the form check refuses it.
    (
      DEV_HEAD + _dev_row('12/09/2026'),
      DEV_HEAD + _dev_row('12/09/2026'),
      '2026-12-09',
      "dated '12/09/2026'",
    ),
  ],
  ids=['uncommitted', 'no row', 'two rows', 'dated after the run', 'not a date'],
)
def test_deviation_errors_refuse_each_wrong_log(head, work, today, message):
  errors = script.deviation_errors(head, work, today)
  assert len(errors) == 1 and message in errors[0]


def _committed_deviations() -> str:
  return subprocess.run(
    ['git', '-C', str(ROOT), 'show', 'HEAD:reports/nsw/DEVIATIONS.md'],
    check=True,
    capture_output=True,
    text=True,
  ).stdout


def test_deviations_texts_read_head_through_git_show_and_the_working_file():
  head, work = script.deviations_texts()
  assert work == (ROOT / 'reports' / 'nsw' / 'DEVIATIONS.md').read_text()
  # HEAD is read on its own: a later analysis may write its row before committing it.
  assert head == _committed_deviations()
  assert len(script.deviation_rows(head)) == 1


def test_deviations_texts_take_head_from_git_show_when_the_working_file_differs(
  tmp_path, monkeypatch
):
  # A working file that holds a row not yet committed: HEAD must still come from `git show`.
  calls = []

  def git(*args):
    calls.append(args)
    return 'the text at HEAD\n'

  (tmp_path / 'reports' / 'nsw').mkdir(parents=True)
  (tmp_path / 'reports' / 'nsw' / 'DEVIATIONS.md').write_text('the working text\n')
  monkeypatch.setattr(script, '_git', git)
  monkeypatch.setattr(script, 'ROOT', tmp_path)
  assert script.deviations_texts() == ('the text at HEAD\n', 'the working text\n')
  assert calls == [('show', 'HEAD:reports/nsw/DEVIATIONS.md')]


def test_the_committed_row_states_the_change():
  (row,) = script.deviation_rows(_committed_deviations())
  for snippet in (
    'requirement 20',
    'D3',
    'R (CPS-SSA-1) and R_psid (PSID-1)',
    '`sensitivity.calibration_ratios`',
    *(f'`{block}`' for block in BLOCKS),
    '`spread_centered`',
    'max(r/g, g/r), with g the geometric mean of r',
    '0.05, 0.25, 0.5, 0.75 and 0.95',
    '1.0752 (`sensitivity.md:35`)',
    '1.0964 (`sharp_bounds.md:66`)',
    '1.0000 (`psid.md:300`)',
    '1.0000 (`sharp_bounds.md:67`)',
    'equals 1 exactly',
    '`sampledef.FAILURES`',
    'marked failed',
    '`sensitivity.md:47`',
    '`sensitivity.md:45`',
    '`psid.md:307`',
    '`psid.md:312`',
    'byte for byte',
    'no outcome loader was called',
    'no threshold beyond that comparison',
    'requirement 9',
    'no outcome is loaded',
    '*exploratory*',
    '`scripts/nsw_block_calibration.py`',
    '`reports/nsw/results/block_calibration.md`',
  ):
    assert snippet in row, snippet


# The access log and the outcome routes.

LOG = (
  b'| time | samples | purpose | status | head |\n|---|---|---|---|---|\n'
  b'| t | a | p | granted | x |\n'
)


@pytest.mark.parametrize(
  'after',
  [
    LOG + b'| t2 | treated, cps | p | granted | y |\n',
    LOG.replace(b'| t |', b'| T |'),
    LOG[:-1],
  ],
  ids=['row added', 'byte changed', 'byte removed'],
)
def test_access_log_errors_refuse_any_change(after):
  errors = script.access_log_errors(LOG, after)
  assert len(errors) == 1 and 'ACCESS_LOG.md changed' in errors[0]


def test_access_log_errors_accept_an_unchanged_log():
  assert script.access_log_errors(LOG, bytes(LOG)) == []


ROUTE_NAMES = [
  'nsw_causal.nsw.load_outcomes',
  'nsw_causal.nsw.log_access',
  'nsw_causal.region_frames.read_lalonde_outcomes',
]


def _routes() -> list:
  return [getattr(module, name) for module, name in script.OUTCOME_ROUTES]


def test_outcome_routes_refused_record_each_call_and_restore_the_routes():
  before = _routes()
  calls = []
  with script.outcome_routes_refused(calls) as recorded:
    assert recorded is calls
    assert all(a is not b for a, b in zip(_routes(), before, strict=True))
    for route, name in zip(_routes(), ROUTE_NAMES, strict=True):
      with pytest.raises(AssertionError, match=re.escape(f'{name} was called')):
        route(('treated', 'cps'), 'p')
  assert calls == ROUTE_NAMES
  assert all(a is b for a, b in zip(_routes(), before, strict=True))


def test_outcome_routes_are_restored_after_an_error():
  before = _routes()
  with pytest.raises(KeyError), script.outcome_routes_refused([]):
    raise KeyError('stop')
  assert all(a is b for a, b in zip(_routes(), before, strict=True))


def test_the_realdata_outcome_route_is_refused_inside():
  # `realdata.outcomes_thousands` reaches the loader as `nsw.load_outcomes`, so it is refused too.
  calls = []
  with script.outcome_routes_refused(calls), pytest.raises(AssertionError, match='was called'):
    realdata.outcomes_thousands(('treated', 'cps'), 'post-G5 test')
  assert calls == ['nsw_causal.nsw.load_outcomes']


def test_route_errors_name_every_call():
  assert script.route_errors([]) == []
  (error,) = script.route_errors(ROUTE_NAMES[:2])
  assert 'outcome route was called' in error and ROUTE_NAMES[0] in error and ROUTE_NAMES[1] in error


# One region: covariates, block rows and the shares at Lambda*.


def test_prepare_reads_each_region_on_covariates_only():
  for region in script.REGION_NAMES:
    frame, sizes = script.prepare(region)
    assert sizes == REGIONS[region].sizes
    assert 're78' not in frame.columns
    assert frame.height == sum(sizes.values())


def test_prepare_refuses_other_group_sizes(monkeypatch):
  spec = REGIONS['R_psid']
  wrong = dataclasses.replace(spec, sizes=spec.sizes | {'comparison': 856})
  monkeypatch.setattr(script, 'REGIONS', REGIONS | {'R_psid': wrong})
  with pytest.raises(ValueError, match='R_psid: the group sizes'):
    script.prepare('R_psid')


def test_compute_rows_are_the_block_rows_on_the_grid(monkeypatch):
  calls = []
  monkeypatch.setattr(script, 'block_rows', lambda frame, lambdas: calls.append((frame, lambdas)))
  frame = object()
  script.compute_rows(frame)
  assert calls == [(frame, GRID)]


def test_star_shares_use_the_printed_lambda_stars_and_skip_failed_rows():
  r = np.array([0.5, 0.93, 1.0, 1.07, 1.5, 2.0])
  rows = {
    'age': BlockRow('age', r, block_summary(r, GRID)),
    'educ': BlockRow('educ', None, None, 'LogisticConvergenceError: x'),
  }
  stars = {'frozen': Printed('1.0752', 's:1'), 'sharp': Printed('2.0000', 's:2')}
  assert script.star_shares(rows, stars) == {
    'age': {'frozen': share_in_box(r, 1.0752), 'sharp': share_in_box(r, 2.0)}
  }
  # 1/1.0752 is 0.93006, so 0.93 is just outside: only 1.0 and 1.07 are in the box.
  assert share_in_box(r, 1.0752) == pytest.approx(2 / 6)
  assert share_in_box(r, 2.0) == 1.0


# The results file: tables, reading and parsers, on made-up rows.

FAKE_SPREADS = {
  'age': 1.5,
  'educ': 1.08,
  'black': 1.0,
  'hisp': 1.2,
  'married': 2.0,
  'nodegree': 1.05,
  're74': 3.0,
  're75': 1.3,
}
FAKE_STARS = {
  region: {kind: Printed(text, source) for kind, (text, source) in stars.items()}
  for region, stars in STARS_ON_RECORD.items()
}


def _fake_rows(failed: tuple[str, ...] = ()) -> dict:
  rows = {}
  for block, s in FAKE_SPREADS.items():
    if block in failed:
      rows[block] = BlockRow(block, None, None, 'LogisticConvergenceError: separation')
    else:
      r = np.array([1.0 / s, s, 1.0 / s, s, 1.0])
      rows[block] = BlockRow(block, r, block_summary(r, GRID))
  return rows


def _fake_run(region: str, failed: tuple[str, ...] = (), stars=None) -> object:
  rows = _fake_rows(failed)
  stars = FAKE_STARS[region] if stars is None else stars
  return script.RegionRun(
    region=region,
    sizes=dict(REGIONS[region].sizes),
    stars=stars,
    rows=rows,
    star_shares=script.star_shares(rows, stars),
    record_detail=f'record detail of {region}',
    seconds=1.0,
  )


def test_spread_of_the_fake_rows():
  for block, row in _fake_rows().items():
    assert row.summary['spread_centered'] == pytest.approx(FAKE_SPREADS[block])


def test_block_table_round_trips_through_table_rows():
  run = _fake_run('R')
  rows = script.table_rows('R', script.region_section(run))
  assert list(rows) == list(BLOCKS)
  for block, row in run.rows.items():
    printed = rows[block]
    assert printed['terms left out'] == ', '.join(f'`{t}`' for t in BLOCKS[block])
    for key in script.SUMMARY_KEYS:
      assert printed[key] == f'{row.summary[key]:.6g}'
    assert printed['share at Λ\\* frozen'] == f'{share_in_box(row.ratios, 1.0752):.6g}'
    assert printed['share at Λ\\* sharp'] == f'{share_in_box(row.ratios, 1.0964):.6g}'


def test_block_table_marks_a_failed_row_with_its_reason():
  run = _fake_run('R_psid', failed=('married',))
  rows = script.table_rows('R_psid', script.region_section(run))
  assert rows['married']['q05'] == 'failed: LogisticConvergenceError: separation'
  assert set(list(rows['married'].values())[2:]) == {'—'}
  assert rows['age']['q05'] != 'failed'
  assert 'The reduced fit failed for `married`' in script.region_section(run)
  assert 'reduced fit failed' not in script.region_section(_fake_run('R_psid'))


def test_table_rows_refuse_another_header_or_a_missing_region():
  text = script.region_section(_fake_run('R'))
  with pytest.raises(ValueError, match='0 lines read'):
    script.table_rows('R_psid', text)
  with pytest.raises(ValueError, match='no header'):
    script.table_rows('R', text.replace('| spread_centered |', '| spread |'))


def test_region_section_names_the_region_the_lambda_stars_and_the_record():
  text = script.region_section(_fake_run('R'))
  assert text.startswith('## R (CPS-SSA-1, *exploratory*)\n')
  assert '*estimate*s, *exploratory*, on R (CPS-SSA-1), over the 3,979 retained comparison' in text
  assert 'The frozen Λ\\* is 1.0752 (`sensitivity.md:35`), and the sharp Λ\\* is 1.0964' in text
  assert '(`sharp_bounds.md:66`)' in text
  assert 'the frozen calibration (`sensitivity.md:45` to `sensitivity.md:65`)' in text
  psid = script.region_section(_fake_run('R_psid'))
  assert psid.startswith('## R_psid (PSID-1, *exploratory*)\n')
  assert 'the frozen calibration (`psid.md:307` to `psid.md:316`)' in psid


def test_ones_text_states_the_single_point_for_a_lambda_star_of_one():
  both = script.ones_text(_fake_run('R_psid'))
  assert both.startswith(' On R_psid the frozen and the sharp Λ\\* are 1, so [1/Λ\\*, Λ\\*] is')
  assert 'the single point 1' in both
  assert 'whose r_j equals 1 exactly, as in `share_1`.' in both
  one = script.ones_text(
    _fake_run('R', stars={'frozen': Printed('1.0000', 'a:1'), 'sharp': Printed('1.2000', 'b:2')})
  )
  assert one.startswith(' On R the frozen Λ\\* is 1, so')
  assert script.ones_text(_fake_run('R')) == ''
  assert both in script.region_section(_fake_run('R_psid'))


@pytest.mark.parametrize(
  ('spread', 'frozen', 'sharp'),
  [
    (1.5, 'lies', 'lies'),
    (1.08, 'lies', 'does not lie'),
    (1.05, 'does not lie', 'does not lie'),
    (1.0752, 'does not lie', 'does not lie'),  # strictly below
  ],
)
def test_reading_line_states_each_comparison(spread, frozen, sharp):
  run = _fake_run('R')
  r = np.array([1.0 / spread, spread])
  run.rows['age'] = BlockRow('age', r, block_summary(r, GRID))
  assert script.reading_line(run, 'age') == (
    f'- R (CPS-SSA-1), `age`: `spread_centered` is {spread:.6g}. The frozen Λ\\* (1.0752) '
    f'{frozen} below it. The sharp Λ\\* (1.0964) {sharp} below it.'
  )


def test_reading_line_for_a_failed_block_makes_no_comparison():
  run = _fake_run('R_psid', failed=('nodegree',))
  assert script.reading_line(run, 'nodegree') == (
    '- R_psid (PSID-1), `nodegree`: the reduced fit failed (LogisticConvergenceError: '
    'separation), so no comparison is made.'
  )


def _spec_caveat() -> str:
  return SPEC.read_text().splitlines()[44]


def test_the_caveat_is_requirement_9_in_the_spec_words():
  assert script.CAVEAT.replace('\\*', '*') + '.' in _spec_caveat()
  assert _spec_caveat().startswith('9. **Wording for Λ*.**')


def test_reading_section_reads_every_block_on_every_region_with_the_caveat():
  runs = [_fake_run('R'), _fake_run('R_psid', failed=('hisp',))]
  text = script.reading_section(runs)
  assert text.startswith('## Reading (*exploratory*)\n')
  assert f'{script.CAVEAT} (requirement 9, `specs/completed/nsw-benchmark.md:45`).' in text
  assert 'sets no threshold' in text and '(*assumption*)' in text
  bullets = [line for line in text.splitlines() if line.startswith('- ')]
  assert bullets == [script.reading_line(run, block) for run in runs for block in BLOCKS]


# The words the file must not use: the frozen verdict labels, the pre-trend label of requirement
# 11, and labels for a block. The R9 caveat uses "fragile" in the spec's words and is left out.
VERDICT_WORDS = ('agrees', 'inconsistent', 'inconclusive', 'not supported by the pre-trend')
BLOCK_WORDS = ('important', 'robust', 'fragile', 'safe')
# Critique C31 reads Masten et al.'s "not robust" (for ATE >= 0) as an ATT verdict.
C31_WORDS = ('not robust', 'breakdown', '0.049', '0.037', 'att', 'ate')


def _words_left(text: str) -> str:
  return text.replace(script.CAVEAT, '').lower()


def _words_found(text: str) -> list[str]:
  """The banned words in `text`, as whole words, outside the R9 caveat."""
  left = _words_left(text)
  words = (*VERDICT_WORDS, *BLOCK_WORDS, *C31_WORDS)
  return [w for w in words if re.search(rf'(?<![\w.]){re.escape(w)}(?!\w)', left)]


def test_the_word_check_finds_whole_words_only():
  assert _words_found('the covariates relate') == []
  assert _words_found('a robust block; the ATE; att; 0.037') == ['robust', '0.037', 'att', 'ate']
  assert _words_found(script.CAVEAT) == []
  assert _words_found('fragile') == ['fragile']


def test_reading_names_no_block_with_a_label():
  assert _words_found(script.reading_section([_fake_run('R'), _fake_run('R_psid')])) == []


# `main` on stubs: no covariate or results file is read or written for real.


def cells(line: str) -> list[str]:
  return [cell.strip() for cell in line.strip().strip('|').split('|')]


def _fake_record(region: str, rows: dict) -> dict:
  summary = rows['re75'].summary
  digits = {'mean': 4}
  keys = RECORD_ON_FILE[region]
  return {
    key: (Printed(f'{summary[key]:.{digits.get(key, 6)}g}', f'fake.md:{i}'), digits.get(key, 6))
    for i, key in enumerate(keys, start=1)
  }


class FakeMain:
  """`main` with its inputs, computations and files replaced.

  `failing` names the stop to cause: 'deviations' (an uncommitted row), 'log at deviations' (the
  log changes after `main` read it), or (what, region) with what one of 'stars', 'record',
  'prepare', 're75' (a value off the record), 're75 failed', 'swallowed' (an outcome route called
  and its error caught), 'log' (the access log changes during the region step), or a route name
  (the computation calls that outcome route).
  """

  def __init__(self, tmp_path, monkeypatch, failing=None):
    self.failing = (failing,) if isinstance(failing, str) else failing
    self.calls = []
    self.guarded = []
    self.results = tmp_path / 'results'
    self.results.mkdir()
    self.log = tmp_path / 'ACCESS_LOG.md'
    self.log.write_bytes(LOG)
    self.originals = _routes()
    for name, value in (
      ('OUTPUT', self.results / 'block_calibration.md'),
      ('_git', lambda *args: 'abc1234\n'),
      ('utc_today', lambda: '2026-12-09'),
      ('deviations_texts', self.deviations_texts),
      ('read_stars', self.read_stars),
      ('read_record', self.read_record),
      ('prepare', self.prepare),
      ('compute_rows', self.compute_rows),
    ):
      monkeypatch.setattr(script, name, value)
    monkeypatch.setattr(nsw, 'ACCESS_LOG', self.log)  # absolute: `ROOT / ACCESS_LOG` is this file

  def breaks(self, what: str, region: str | None = None) -> bool:
    return self.failing == ((what,) if region is None else (what, region))

  def deviations_texts(self):
    self.calls.append('deviations')
    text = DEV_HEAD + _dev_row()
    if self.breaks('log at deviations'):
      with self.log.open('ab') as log:
        log.write(b'| t3 | x | p | granted | z |\n')
    return (text, text + 'x') if self.breaks('deviations') else (text, text)

  def read_stars(self, region):
    self.calls.append(f'stars {region}')
    if self.breaks('stars', region):
      raise ValueError(f'`{STARS_ON_RECORD[region]["frozen"][1]}` does not hold the value')
    return FAKE_STARS[region]

  def read_record(self, region):
    self.calls.append(f'record {region}')
    if self.breaks('record', region):
      raise ValueError(f'`fake.md:1` of {region} does not hold the expected value')
    return _fake_record(region, _fake_rows())

  def _check_guarded(self):
    self.guarded.append(all(a is not b for a, b in zip(_routes(), self.originals, strict=True)))

  def prepare(self, region):
    self.calls.append(f'prepare {region}')
    self._check_guarded()
    if self.breaks('prepare', region):
      raise ValueError(f'{region}: the group sizes are wrong')
    return f'frame of {region}', dict(REGIONS[region].sizes)

  def compute_rows(self, frame):
    region = frame.removeprefix('frame of ')
    self.calls.append(f'rows {region}')
    self._check_guarded()
    for module, name in script.OUTCOME_ROUTES:
      if self.breaks(f'{module.__name__}.{name}', region):
        getattr(module, name)(('treated', 'cps'), 'p')
    if self.breaks('swallowed', region):
      try:
        nsw.load_outcomes(('treated', 'cps'), 'p')
      except AssertionError:
        pass
    if self.breaks('log', region):
      with self.log.open('ab') as log:
        log.write(b'| t3 | x | p | granted | z |\n')
    rows = _fake_rows(('re75',) if self.breaks('re75 failed', region) else ())
    if self.breaks('re75', region):
      rows['re75'].summary['q50'] *= 1.001
    return rows


STOPS = [
  ('deviations', AssertionError, 'DEVIATIONS.md differs from HEAD', False),
  ('log at deviations', AssertionError, 'ACCESS_LOG.md changed', True),
  *(
    stop
    for region in ('R', 'R_psid')
    for stop in (
      (('stars', region), ValueError, 'does not hold the value', False),
      (('record', region), ValueError, f'of {region} does not hold', False),
      (('prepare', region), ValueError, f'{region}: the group sizes', False),
      (('re75', region), AssertionError, f'{region}: the re75 q50 prints', False),
      (('re75 failed', region), AssertionError, f'{region}: the re75 row failed', False),
      *(((route, region), AssertionError, f'{route} was called', False) for route in ROUTE_NAMES),
      (('swallowed', region), AssertionError, 'an outcome route was called', False),
      (('log', region), AssertionError, 'ACCESS_LOG.md changed', True),
    )
  ),
]


@pytest.mark.parametrize(
  ('failing', 'kind', 'message', 'log_changed'),
  STOPS,
  ids=[str(stop[0]) for stop in STOPS],
)
def test_main_stops_before_any_write(tmp_path, monkeypatch, failing, kind, message, log_changed):
  real_log = REAL_LOG.read_bytes()
  fake = FakeMain(tmp_path, monkeypatch, failing)
  with pytest.raises(kind, match=re.escape(message)):
    script.main()
  assert sorted(p.name for p in fake.results.iterdir()) == []
  # No load: the access log is as it was, unless the stop is the fake's own write to it.
  assert fake.log.read_bytes() == (LOG + b'| t3 | x | p | granted | z |\n' if log_changed else LOG)
  assert REAL_LOG.read_bytes() == real_log
  assert all(a is b for a, b in zip(_routes(), fake.originals, strict=True))


def test_main_reads_the_record_before_any_covariate_in_order(tmp_path, monkeypatch):
  fake = FakeMain(tmp_path, monkeypatch)
  script.main()
  assert fake.calls == [
    'deviations',
    'stars R',
    'stars R_psid',
    'record R',
    'record R_psid',
    'prepare R',
    'rows R',
    'prepare R_psid',
    'rows R_psid',
  ]
  # The covariates are read and the blocks computed with every outcome route refused.
  assert fake.guarded == [True] * 4


def _flat(text: str) -> str:
  """`text` with its line breaks and indents as single spaces: the prose wraps at 100 columns."""
  return ' '.join(text.split())


def test_main_writes_the_file_once_every_check_passes(tmp_path, monkeypatch):
  real_log = REAL_LOG.read_bytes()
  fake = FakeMain(tmp_path, monkeypatch)
  script.main()
  assert sorted(p.name for p in fake.results.iterdir()) == ['block_calibration.md']
  text = (fake.results / 'block_calibration.md').read_text()
  for region in ('R', 'R_psid'):
    run = _fake_run(region)
    assert script.table_rows(region, text) == script.table_rows(region, script.region_section(run))
    for block in BLOCKS:
      assert script.reading_line(run, block) in text
  assert 'the row dated 2026-12-09' in _flat(text)
  assert fake.log.read_bytes() == LOG
  assert REAL_LOG.read_bytes() == real_log


def test_render_states_every_header_item(tmp_path, monkeypatch):
  fake = FakeMain(tmp_path, monkeypatch)
  script.main()
  text = (fake.results / 'block_calibration.md').read_text()
  head = _flat(text.split('\n## ', 1)[0])
  log_sha = __import__('hashlib').sha256(LOG).hexdigest()
  for snippet in (
    '# Block calibration of Λ on R and R_psid (after G5, *exploratory*)',
    'Written by `scripts/nsw_block_calibration.py` on 2026-12-09 (UTC)',
    'the row dated 2026-12-09, which was committed before the run',
    'no outcome was loaded',
    'Every number in it is *exploratory*',
    'no number here gets a verdict',
    'requirement 20 of `specs/completed/nsw-benchmark.md`',
    'plan 6, D3',
    '`block_calibration.block_ratios`',
    '`sensitivity.calibration_ratios`',
    '`age` (`age`, `age2`), `educ` (`educ`, `educ2`), `black`, `hisp`, `married`, `nodegree`, '
    '`re74` (`re74`, `re74_2`, `u74`), `re75` (`re75`, `re75_2`, `u75`)',
    'max(r/g, g/r), with g the geometric mean of r',
    "NumPy's linear rule",
    'R: frozen 1.0752 (`sensitivity.md:35`), sharp 1.0964 (`sharp_bounds.md:66`); R_psid: frozen '
    '1.0000 (`psid.md:300`), sharp 1.0000 (`sharp_bounds.md:67`)',
    '`sampledef.FAILURES`',
    'Rows marked failed: none.',
    'Masten, Poirier and Zhang (2024)',
    '*Journal of Business & Economic Statistics* 42(1), 1–13',
    '`specs/nsw-refrences.md`, the Masten, Poirier and Zhang entry',
    'It leaves out blocks of covariates, not single covariates.',
    'odds scale of the marginal sensitivity model',
    'not on the probability scale of c-dependence',
    "not on the paper's PSID-1 subsample",
    'No value or conclusion of the paper is used here.',
    'uv run python scripts/nsw_block_calibration.py',
    'abc1234',
    'numpy ',
    'polars ',
    'scipy ',
    '`nsw.load_outcomes`',
    '`region_frames.read_lalonde_outcomes`',
    f'`{log_sha}` before and after the run',
    REGIONS['R'].region_sha256,
    REGIONS['R_psid'].region_sha256,
    'with 154 treated, 204 control and 3,979 comparison men',
    'with 64 treated, 69 control and 857 comparison men',
    *(script.sha256(ROOT / nsw.RAW_DIR / nsw.FILES[s]) for s in nsw.FILES),
    'ratios of odds, with no unit',
    'The file prints no dollar amount.',
    'Every number names its region: R for CPS-SSA-1 and R_psid for PSID-1.',
  ):
    assert snippet in head, snippet
  assert re.findall(r'^## .*$', text, flags=re.MULTILINE) == [
    '## R (CPS-SSA-1, *exploratory*)',
    '## R_psid (PSID-1, *exploratory*)',
    '## Reading (*exploratory*)',
    '## Checks before writing (plan 6, Task 7 Step 5)',
  ]
  checks = text.split('## Checks before writing', 1)[1]
  assert (
    'Check 1, before any covariate was read: the R20 row of `reports/nsw/DEVIATIONS.md`, dated '
    '2026-12-09, is committed at HEAD (read with `git show`), and the working file equals HEAD.'
  ) in _flat(checks)
  for number_, detail in (
    ('2', 'the 11 values on record equal the `re75` row at their printed digits'),
    ('2', 'the 10 values on record equal the `re75` row at their printed digits'),
    ('3', 'none was called'),
    ('4', f'SHA-256 `{log_sha}` before and after the run; no row added'),
  ):
    assert f'\n| {number_} | ' in checks
    assert detail in checks


def test_render_marks_failed_rows_in_the_header(tmp_path, monkeypatch):
  fake = FakeMain(tmp_path, monkeypatch)
  runs = [_fake_run('R', failed=('educ',)), _fake_run('R_psid', failed=('re74', 'black'))]
  text = script.render(
    runs,
    today='2026-12-09',
    head='abc',
    row_date='2026-12-09',
    log_sha256='0' * 64,
    routes='r',
    log='l',
    seconds=1.0,
  )
  assert 'Rows marked failed: `educ` on R, `black` on R_psid, `re74` on R_psid.' in text
  assert fake.calls == []


def test_the_rendered_file_gives_no_verdict_and_cites_masten_only_for_the_idea(
  tmp_path, monkeypatch
):
  fake = FakeMain(tmp_path, monkeypatch)
  script.main()
  text = (fake.results / 'block_calibration.md').read_text()
  assert _words_found(text) == []
  _check_masten_and_caveat(text)


def _check_masten_and_caveat(text: str) -> None:
  # Masten et al. appear in one bullet only, for the idea and the three-part adaptation.
  bullets = [_flat(b) for b in re.split(r'\n(?=- |\n)', text) if 'Masten' in b]
  assert len(bullets) == 1
  assert bullets[0].startswith('- Calibration by leaving covariates out: the idea comes from')
  assert bullets[0].endswith('No value or conclusion of the paper is used here.')
  assert text.count(script.CAVEAT) == 1
  assert f'{script.CAVEAT} (requirement 9, `specs/completed/nsw-benchmark.md:45`).' in text


# The committed output of the one real run.


def read_results() -> str:
  return (RESULTS / 'block_calibration.md').read_text()


def _committed_head() -> str:
  (head,) = re.findall(r'run from git HEAD `([0-9a-f]{40})`', read_results())
  return head


def test_results_file_header():
  text = read_results()
  head = _flat(text.split('\n## ', 1)[0])
  for snippet in (
    '# Block calibration of Λ on R and R_psid (after G5, *exploratory*)',
    'It reads covariates only: no outcome was loaded',
    'Every number in it is *exploratory*',
    'no number here gets a verdict',
    'Rows marked failed: none.',
    'uv run python scripts/nsw_block_calibration.py',
    'with 154 treated, 204 control and 3,979 comparison men',
    'with 64 treated, 69 control and 857 comparison men',
    'ratios of odds, with no unit',
    'R: frozen 1.0752 (`sensitivity.md:35`), sharp 1.0964 (`sharp_bounds.md:66`); R_psid: frozen '
    '1.0000 (`psid.md:300`), sharp 1.0000 (`sharp_bounds.md:67`)',
  ):
    assert snippet in head, snippet
  for region in ('R', 'R_psid'):
    assert REGIONS[region].region_sha256 in head
  for sample in ('treated', 'control', 'cps', 'psid'):
    assert script.sha256(ROOT / nsw.RAW_DIR / nsw.FILES[sample]) in head
  # The row the run checked is the committed R20 row, and the run's HEAD is an ancestor of HEAD.
  (row,) = script.deviation_rows(_committed_deviations())
  assert f'the row dated {cells(row)[0]}, which was committed before the run' in head
  written = re.search(r'on (\d{4}-\d{2}-\d{2}) \(UTC\)', head)[1]
  assert cells(row)[0] <= written
  git = ['git', '-C', str(ROOT)]
  assert (
    subprocess.run([*git, 'merge-base', '--is-ancestor', _committed_head(), 'HEAD']).returncode == 0
  )
  # The access log at the run's HEAD has the digest the file prints, and that HEAD holds the row.
  log_then = subprocess.run(
    [*git, 'show', f'{_committed_head()}:reports/nsw/ACCESS_LOG.md'],
    check=True,
    capture_output=True,
  ).stdout
  assert (
    f'has the SHA-256 `{__import__("hashlib").sha256(log_then).hexdigest()}` before and' in head
  )
  dev_then = subprocess.run(
    [*git, 'show', f'{_committed_head()}:reports/nsw/DEVIATIONS.md'],
    check=True,
    capture_output=True,
    text=True,
  ).stdout
  assert script.deviation_rows(dev_then) == [row]


def test_committed_tables_have_every_block_and_no_failed_row():
  for region in ('R', 'R_psid'):
    rows = script.table_rows(region)
    assert list(rows) == list(BLOCKS)
    for block, printed in rows.items():
      assert printed['terms left out'] == ', '.join(f'`{t}`' for t in BLOCKS[block])
      assert not printed['q05'].startswith('failed')
      assert float(printed['spread_centered']) >= 1.0


def test_committed_re75_rows_reproduce_the_record():
  for region in ('R', 'R_psid'):
    printed = script.table_rows(region)['re75']
    for key, (text, _, digits) in RECORD_ON_FILE[region].items():
      # The table prints six significant digits; sensitivity.md:45 prints the mean at four.
      assert f'{float(printed[key]):.{digits}g}' == text, (region, key)


def test_committed_tables_recompute_on_the_real_covariates():
  # Covariates only: the autouse fixtures refuse every outcome route and guard np.loadtxt.
  before = REAL_LOG.read_bytes()
  for region in ('R', 'R_psid'):
    frame, sizes = script.prepare(region)
    assert sizes == REGIONS[region].sizes
    stars = script.read_stars(region)
    printed = script.table_rows(region)
    for block in BLOCKS:
      r = block_ratios(frame, block)
      assert r.size == sizes['comparison']
      summary = block_summary(r, GRID)
      for key in script.SUMMARY_KEYS:
        assert printed[block][key] == f'{summary[key]:.6g}', (region, block, key)
      for kind in ('frozen', 'sharp'):
        share = share_in_box(r, stars[kind].value)
        assert printed[block][f'share at Λ\\* {kind}'] == f'{share:.6g}', (region, block, kind)
  assert REAL_LOG.read_bytes() == before


def test_committed_shares_at_lambda_star_nest_and_equal_share_1_at_one():
  for region in ('R', 'R_psid'):
    stars = script.read_stars(region)
    for block, printed in script.table_rows(region).items():
      frozen = float(printed['share at Λ\\* frozen'])
      sharp = float(printed['share at Λ\\* sharp'])
      # The sharp Lambda* is never below the frozen one, so its box holds the frozen box.
      assert stars['sharp'].value >= stars['frozen'].value
      assert sharp >= frozen, (region, block)
      for kind, share in (('frozen', frozen), ('sharp', sharp)):
        if stars[kind].value == 1.0:
          assert printed[f'share at Λ\\* {kind}'] == printed['share_1'], (region, block)
          assert share == 0.0  # no r_j equals 1 exactly on R_psid


def test_committed_reading_follows_the_tables():
  text = read_results()
  bullets = [line for line in text.splitlines() if line.startswith(('- R (', '- R_psid ('))]
  expected = []
  for region, label in (('R', 'CPS-SSA-1'), ('R_psid', 'PSID-1')):
    stars = {kind: p.text for kind, p in script.read_stars(region).items()}
    for block, printed in script.table_rows(region).items():
      spread = printed['spread_centered']
      line = f'- {region} ({label}), `{block}`: `spread_centered` is {spread}.'
      for kind in ('frozen', 'sharp'):
        verb = 'lies' if float(stars[kind]) < float(spread) else 'does not lie'
        line += f' The {kind} Λ\\* ({stars[kind]}) {verb} below it.'
      expected.append(line)
  assert bullets == expected
  reading = text.split('## Reading (*exploratory*)', 1)[1].split('\n## ', 1)[0]
  assert all(line in reading for line in expected)


def test_committed_file_states_lambda_star_one_and_the_checks():
  text = read_results()
  r_section = text.split('## R (CPS-SSA-1, *exploratory*)', 1)[1].split('\n## ', 1)[0]
  psid_section = text.split('## R_psid (PSID-1, *exploratory*)', 1)[1].split('\n## ', 1)[0]
  assert 'the single point 1' not in r_section
  assert (
    'On R_psid the frozen and the sharp Λ\\* are 1, so [1/Λ\\*, Λ\\*] is the single point 1, and '
    'the share at Λ\\* is the share of the comparison men whose r_j equals 1 exactly, as in '
    '`share_1`.'
  ) in _flat(psid_section)
  assert (
    'The `re75` row is the frozen calibration (`sensitivity.md:45` to `sensitivity.md:65`)'
    in (_flat(r_section))
  )
  assert 'The `re75` row is the frozen calibration (`psid.md:307` to `psid.md:316`)' in (
    _flat(psid_section)
  )
  # The committed sections are what the script's templates give for the Lambda* on record.
  for region, section in (('R', r_section), ('R_psid', psid_section)):
    run = script.RegionRun(region, {}, script.read_stars(region), {}, {}, '', 0.0)
    assert f'{script.region_heading(region)}\n' in text
    assert _flat(script.stars_text(run) + script.ones_text(run)) in _flat(section)
    assert f'the frozen calibration ({script.record_span(region)})' in _flat(section)
  checks = text.split('## Checks before writing (plan 6, Task 7 Step 5)', 1)[1]
  assert 'All four checks passed before this file was written.' in checks
  assert 'the 11 values on record equal the `re75` row at their printed digits' in checks
  assert 'the 10 values on record equal the `re75` row at their printed digits' in checks
  assert re.findall(r'^## .*$', text, flags=re.MULTILINE) == [
    '## R (CPS-SSA-1, *exploratory*)',
    '## R_psid (PSID-1, *exploratory*)',
    '## Reading (*exploratory*)',
    '## Checks before writing (plan 6, Task 7 Step 5)',
  ]


def test_committed_file_gives_no_verdict_and_cites_masten_only_for_the_idea():
  text = read_results()
  assert 're78' not in text
  # Words anywhere; the C31 numbers only in prose, since a printed ratio could read 0.049.
  prose = '\n'.join(line for line in text.splitlines() if not line.startswith('|'))
  assert _words_found(prose) == []
  assert [w for w in _words_found(text) if not w[0].isdigit()] == []
  _check_masten_and_caveat(text)
