"""Tests for `scripts/nsw_sharp_bounds.py` (plan 6, Task 6). No outcome loads.

The plan's two tests read the committed `sharp_bounds.md` of the one real run. The other tests
check the script's helpers on synthetic inputs, the committed file against what those helpers
give, and `main` on stubs. An autouse fixture makes the outcome route and the access-log writer
raise, and a guarded `np.loadtxt` refuses any read of the re78 column of a real raw file, so a
wrong call fails instead of loading.
"""

import dataclasses
import importlib.util
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from nsw_causal import nsw, sharp
from nsw_causal.basis import phi
from nsw_causal.design import CONFIG
from nsw_causal.lower_bound import BoundTest, bound_test, lower_bound
from nsw_causal.realdata import GROUP_DTYPE, bootstrap_groups, retained_frame
from nsw_causal.sensitivity import (
  GRID,
  MsmReplicates,
  _a2_odds_on,
  ci_lambda,
  lambda_b,
  lambda_star,
  msm_bounds,
)
from nsw_causal.sharp import (
  SharpReplicates,
  collect_sharp_replicates,
  sharp_bound_test,
  sharp_ci_lambda,
  sharp_lambda_b,
  sharp_lower_bound,
  sharp_point_bounds,
)
from tests.test_realdata import make_covariates, make_region, make_y

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'reports' / 'nsw' / 'results'
REAL_LOG = ROOT / 'reports' / 'nsw' / 'ACCESS_LOG.md'


def _load(name: str):
  spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


script = _load('nsw_sharp_bounds')


@pytest.fixture(autouse=True)
def _no_outcome_route(monkeypatch):
  def refuse(*args, **kwargs):
    raise RuntimeError('a test tried to load outcomes or write the access log')

  monkeypatch.setattr(nsw, 'load_outcomes', refuse)
  monkeypatch.setattr(nsw, 'log_access', refuse)


RE78_COLUMN = 9
REAL_RAW_DIR = nsw.REPO_ROOT / 'data' / 'raw' / 'nsw'
_REAL_LOADTXT = np.loadtxt


def _guarded_loadtxt(fname, *args, **kwargs):
  """Refuse a real raw file unless `usecols` is given and leaves out its re78 column."""
  if isinstance(fname, str | os.PathLike) and Path(fname).resolve().is_relative_to(REAL_RAW_DIR):
    usecols = kwargs.get('usecols')
    if usecols is None or RE78_COLUMN in list(usecols) or -1 in list(usecols):
      raise RuntimeError(f'a test tried to read the outcome column of {Path(fname).name}')
  return _REAL_LOADTXT(fname, *args, **kwargs)


@pytest.fixture(autouse=True)
def _block_real_raw_files(monkeypatch):
  """Replace the conftest guard, which refuses every read of data/raw/nsw: a real raw file is read
  only through `usecols` that leave out re78, so the covariate frames can be built."""
  monkeypatch.setattr(np, 'loadtxt', _guarded_loadtxt)


def read_results() -> str:
  return script.OUTPUT.read_text()


def cells(line: str) -> list[str]:
  return [cell.strip() for cell in line.strip().strip('|').split('|')]


# Plan tests (plan 6, Task 6 Step 1). They read the committed `sharp_bounds.md`.


def test_sharp_at_one_equals_frozen_and_nests_above():
  for region in ('R', 'R_psid'):
    rows = script.grid_rows(region)
    assert rows[1.0].sharp == rows[1.0].frozen
    assert all(
      r.frozen.ci_lo <= r.sharp.ci_lo <= r.sharp.ci_hi <= r.frozen.ci_hi
      for lam, r in rows.items()
      if lam > 1
    )


def test_values_fixed_by_lambda_one():
  assert script.result('R_psid').sharp_lambda_star == 1.0
  assert script.result('R').sharp_bound == script.result('R_psid').sharp_bound == 1.0


# Settings and the inputs on record.


def test_settings_are_the_pinned_ones():
  assert script.PURPOSE == 'post-G5 exploratory sharp bounds (R19)'
  assert script.LOADS == (('treated', 'cps'), ('treated', 'psid'))
  assert script.SEED == 20261209
  assert script.N_BOOT == 2000
  assert script.ALPHA == 0.05
  assert script.TOL == 1e-3
  assert script.CAP == 96.0
  assert script.GRID == (1.0, 1.25, 1.5, 2.0, 3.0) == GRID
  assert script.REPLICATE_TOL == 1e-10
  assert script.N_CHECK == 10
  assert script.FAILED == {'R': 0, 'R_psid': 3}
  assert script.OUTPUT == RESULTS / 'sharp_bounds.md'
  assert script.COMMAND == 'uv run python scripts/nsw_sharp_bounds.py'
  assert script.DEVIATIONS == Path('reports/nsw/DEVIATIONS.md')


def test_samples_are_those_of_the_lower_bound_script():
  lower = _load('nsw_lower_bound')
  assert [s.region for s in script.SAMPLES] == ['R', 'R_psid']
  assert [s.name for s in script.SAMPLES] == ['cps', 'psid']
  for mine, theirs in zip(script.SAMPLES, lower.SAMPLES, strict=True):
    assert dataclasses.asdict(mine) == dataclasses.asdict(theirs)
  assert script.SAMPLE_OF == {s.region: s for s in script.SAMPLES}
  r, psid = script.SAMPLES
  assert (r.step_file, psid.step_file) == ('boot_r_cps_step6.parquet', 'boot_r_psid.parquet')
  assert (r.ybar_c.text, r.ybar_c.source) == ('4871.65', 'benchmark.md:26')
  assert (psid.ybar_c.text, psid.ybar_c.source) == ('5866.21', 'psid.md:185')
  assert (r.lambda_star.text, psid.lambda_star.text) == ('1.0752', '1.0000')
  assert (r.lambda_b.text, psid.lambda_b.text) == ('1.0225', '1.1738')


def test_printed_ci_transcribes_the_cited_lines():
  # Assert 2: each transcribed CI_Lambda end is the cell of the line it cites.
  for region, by_lam in script.PRINTED_CI.items():
    assert list(by_lam) == list(GRID)
    for lam, (lo, hi) in by_lam.items():
      assert lo.source == hi.source
      name, line = lo.source.split(':')
      row = cells((RESULTS / name).read_text().splitlines()[int(line) - 1])
      assert float(row[0]) == lam, (region, lam)
      ci = (row[5], row[6]) if name == 'sensitivity.md' else (row[3], row[4])
      assert (lo.text, hi.text) == ci, (region, lam)
  assert script.PRINTED_CI['R'][1.0][0].source == 'sensitivity.md:25'
  assert script.PRINTED_CI['R_psid'][3.0][1].source == 'psid.md:292'


def test_importing_the_script_prints_and_logs_nothing(capsys):
  before = REAL_LOG.read_bytes()
  spec = importlib.util.spec_from_file_location(
    'nsw_sharp_bounds_again', ROOT / 'scripts' / 'nsw_sharp_bounds.py'
  )
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  assert tuple(capsys.readouterr()) == ('', '')
  assert REAL_LOG.read_bytes() == before
  assert callable(module.main)


# The DEVIATIONS row (R1): committed at HEAD before any load.

DEV_HEAD = (
  '# Deviations\n\n| Date | Change | Files | Timing | Reason | Label |\n|---|---|---|---|---|---|\n'
  '| 2026-12-06 | old | f | t | r | l |\n\n## After G5 (exploratory)\n\n'
  '| Date | Change | Files | Timing | Reason | Label |\n|---|---|---|---|---|---|\n'
  '| 2026-12-08 | FRW, purpose `post-G5 exploratory fractional-random-weight bootstrap (R18)` '
  '| f | t | r | *exploratory* |\n'
)


def _dev_row(date: str = '2026-12-09', purpose: str = script.PURPOSE) -> str:
  return f'| {date} | sharp bounds, purpose `{purpose}` | f | t | r | *exploratory* |\n'


def test_deviation_rows_find_the_row_below_after_g5_that_names_the_purpose():
  text = DEV_HEAD + _dev_row()
  assert script.deviation_rows(text) == [_dev_row().rstrip('\n')]
  assert script.deviation_rows(DEV_HEAD) == []
  # Above the "After G5" heading a row does not count.
  above = DEV_HEAD.replace('| 2026-12-06 | old |', _dev_row().rstrip('\n').rsplit(' | f |', 1)[0])
  assert script.deviation_rows(above) == []
  assert script.deviation_rows(_dev_row()) == []
  # The purpose must be the whole backticked name.
  assert script.deviation_rows(DEV_HEAD + _dev_row(purpose='post-G5 exploratory sharp')) == []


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


def test_deviations_texts_read_head_and_the_working_file():
  head, work = script.deviations_texts()
  assert work == (ROOT / 'reports' / 'nsw' / 'DEVIATIONS.md').read_text()
  # HEAD is read on its own: a later analysis writes its DEVIATIONS row before committing it.
  committed = subprocess.run(
    ['git', '-C', str(ROOT), 'show', 'HEAD:reports/nsw/DEVIATIONS.md'],
    check=True,
    capture_output=True,
    text=True,
  ).stdout
  assert head == committed
  assert len(script.deviation_rows(head)) == 1


def test_the_committed_row_states_the_change_and_precedes_the_loads():
  # specs/completed/nsw-benchmark.md:29 and :94: the row is dated on or before the two log rows.
  (row,) = script.deviation_rows((ROOT / 'reports' / 'nsw' / 'DEVIATIONS.md').read_text())
  date = cells(row)[0]
  for snippet in (
    'R19',
    'requirement 19',
    '20261209',
    '2,000',
    'refit',
    'D2',
    'D6',
    'plan G7',
    '1.0752',
    '`treated, cps`',
    '`treated, psid`',
    'No control outcome is loaded',
    'Condition 2',
    '*confirm*',
    '*exploratory*',
    '`scripts/nsw_sharp_bounds.py`',
    '`reports/nsw/results/sharp_bounds.md`',
  ):
    assert snippet in row, snippet
  logged = [line for line in REAL_LOG.read_text().splitlines() if f'| {script.PURPOSE} |' in line]
  assert [cells(line)[1] for line in logged] == ['treated, cps', 'treated, psid']
  assert all(cells(line)[3] == 'granted' for line in logged)
  assert all(date <= cells(line)[0][:10] for line in logged)


# The access log and the processed parquets (assert 6).

LOG = (
  b'| time | samples | purpose | status | head |\n|---|---|---|---|---|\n'
  b'| t | a | p | granted | x |\n'
)


def _log_rows(loads, purpose=None, status='granted', head='abc1234') -> bytes:
  purpose = script.PURPOSE if purpose is None else purpose
  return b''.join(
    f'| 2026-12-09T00:00:00+00:00 | {", ".join(s)} | {purpose} | {status} | {head} |\n'.encode()
    for s in loads
  )


def test_access_log_errors_accept_the_two_rows():
  after = LOG + _log_rows(script.LOADS)
  assert script.access_log_errors(LOG, after, 'abc1234') == []
  assert script.new_log_rows(LOG, after) == after[len(LOG) :].decode().splitlines()
  assert len(script.new_log_rows(LOG, after)) == 2


@pytest.mark.parametrize(
  ('after', 'message'),
  [
    (LOG.replace(b'| t |', b'| T |') + _log_rows(script.LOADS), 'existing byte'),
    (LOG + _log_rows(script.LOADS[:1]), 'gained 1 rows'),
    (LOG + _log_rows((*script.LOADS, script.LOADS[1])), 'gained 3 rows'),
    (LOG + _log_rows(script.LOADS[::-1]), 'is not'),
    (LOG + _log_rows(script.LOADS, status='refused'), 'is not'),
    (LOG + _log_rows(script.LOADS, purpose='After G5 R8 lower bound cps'), 'is not'),
    (LOG + _log_rows(script.LOADS, head='fff0000'), 'is not'),
    (LOG + _log_rows([('treated', 'control', 'cps'), ('treated', 'psid')]), 'is not'),
  ],
  ids=[
    'changed byte',
    'missing row',
    'extra row',
    'wrong order',
    'wrong status',
    'wrong purpose',
    'wrong head',
    'control loaded',
  ],
)
def test_access_log_errors_refuse_each_wrong_log(after, message):
  errors = script.access_log_errors(LOG, after, 'abc1234')
  assert errors and message in errors[0]
  if message == 'existing byte':
    assert script.new_log_rows(LOG, after) is None


def test_changed_digests():
  assert script.changed_digests({'a': '1', 'b': '2'}, {'a': '1', 'b': '2'}) == []
  assert script.changed_digests({'a': '1', 'b': '2'}, {'a': '1', 'b': '3', 'c': '4'}) == ['b', 'c']
  assert script.changed_digests({'a': '1'}, {}) == ['a']


def test_parquet_digests_cover_every_processed_parquet():
  digests = script.parquet_digests(script.PROCESSED_DIR)
  assert sorted(digests) == sorted(p.name for p in script.PROCESSED_DIR.glob('*.parquet'))
  for sample in script.SAMPLES:
    assert digests[sample.region_file] == sample.region_sha256


# The outcome load and its check.


def _tiny_frame(name: str = 'cps') -> pl.DataFrame:
  """Two treated men, two controls and three comparison men, with the loader's keys."""
  samples = ['treated'] * 2 + ['control'] * 2 + [name] * 3
  rows = [0, 1, 0, 1, 0, 1, 2]
  groups = ['treated'] * 2 + ['control'] * 2 + ['comparison'] * 3
  return pl.DataFrame(
    {
      'sample': pl.Series(samples, dtype=nsw.SAMPLE_DTYPE),
      'row': pl.Series(rows, dtype=pl.UInt32),
      'group': pl.Series(groups, dtype=GROUP_DTYPE),
    }
  )


def _loaded(samples, values=None) -> pl.DataFrame:
  rows = [(s, r) for s in samples for r in range(2 if s == 'treated' else 3)]
  return pl.DataFrame(
    {
      'sample': pl.Series([s for s, _ in rows], dtype=nsw.SAMPLE_DTYPE),
      'row': pl.Series([r for _, r in rows], dtype=pl.UInt32),
      're78': values or [1000.0 * (i + 1) for i in range(len(rows))],
    }
  )


def test_load_outcomes_is_one_treated_and_comparison_load_in_thousands(monkeypatch):
  calls = []

  def load(samples, purpose, root=None):
    calls.append((tuple(samples), purpose))
    return _loaded(samples)

  monkeypatch.setattr(nsw, 'load_outcomes', load)
  for sample in script.SAMPLES:
    calls.clear()
    y = script.load_outcomes(sample, _tiny_frame(sample.name))
    assert calls == [(('treated', sample.name), script.PURPOSE)]
    assert y[:2].tolist() == [1.0, 2.0]
    assert np.isnan(y[2:4]).all()
    assert y[4:].tolist() == [3.0, 4.0, 5.0]


def test_outcome_errors():
  groups = bootstrap_groups(_tiny_frame())
  y = np.array([1.0, 2.0, math.nan, math.nan, 3.0, 4.0, 5.0])
  assert script.outcome_errors('R', y, groups) == []
  missing_t = y.copy()
  missing_t[1] = math.nan
  assert script.outcome_errors('R', missing_t, groups) == [
    'R: an outcome is missing for a treated man'
  ]
  missing_k = y.copy()
  missing_k[6] = math.inf
  assert script.outcome_errors('R_psid', missing_k, groups) == [
    'R_psid: an outcome is missing for a comparison man'
  ]
  control = y.copy()
  control[3] = 0.0
  assert script.outcome_errors('R', control, groups) == ['R: a control outcome is present']


# The A2 replicates (assert 1).


def _fake_reps(n_boot: int, failed: tuple[int, ...]) -> MsmReplicates:
  """Kept replicate i: odds 1, y = (1, 2, 3) + i and a treated mean 5 + i, so att_A2 = 3."""
  kept = [i for i in range(n_boot) if i not in failed]
  return MsmReplicates(
    odds=[np.ones(3) for _ in kept],
    y=[np.array([1.0, 2.0, 3.0]) + i for i in kept],
    ybar_t=np.array([5.0 + i for i in kept]),
    failed=failed,
  )


def _fake_step(n_boot: int, failed: tuple[int, ...], att: float = 3.0) -> pl.DataFrame:
  fail = [float(i in failed) for i in range(n_boot)]
  return pl.DataFrame(
    {
      'rep': list(range(n_boot)),
      'fail_A2': fail,
      'att_A2': [math.nan if f else att for f in fail],
      'ybar_c': [4.0 + 0.1 * i for i in range(n_boot)],
    }
  )


def test_replicate_att_is_the_treated_mean_minus_the_a2_control_mean():
  reps = MsmReplicates(
    odds=[np.array([1.0, 3.0]), np.array([2.0, 2.0, 4.0])],
    y=[np.array([4.0, 0.0]), np.array([1.0, 2.0, 3.0])],
    ybar_t=np.array([5.0, 7.0]),
  )
  assert script.replicate_att(reps).tolist() == pytest.approx([5.0 - 1.0, 7.0 - 9.0 / 4.0])


def test_replicate_errors_accept_the_stored_replicates():
  for region, failed in (('R', ()), ('R_psid', (2, 5, 7))):
    reps = _fake_reps(10, failed)
    kept = np.array([i for i in range(10) if i not in failed])
    errors, detail = script.replicate_errors(
      region, kept, script.replicate_att(reps), reps.n_failed, _fake_step(10, failed)
    )
    assert errors == []
    assert f'{kept.size:,} kept and {len(failed)} failed' in detail


@pytest.mark.parametrize(
  ('case', 'message'),
  [
    ('gap', 'differs from the step file by 2e-10'),
    ('nan', 'differs from the step file by nan'),
    ('shorter', 'differs from the step file by inf'),
    ('other kept', 'kept replicates are not'),
    ('failed count', '1 failed A2 refits here and 1 in the step file, expected 0'),
  ],
)
def test_replicate_errors_flag_each_difference(case, message):
  failed = (4,) if case == 'failed count' else ()
  kept = np.array([i for i in range(10) if i not in failed])
  att = np.full(kept.size, 3.0)
  step = _fake_step(10, failed)
  if case == 'gap':
    att[3] += 2e-10
  if case == 'nan':
    att[0] = math.nan
  if case == 'shorter':
    att = att[:-1]
  if case == 'other kept':
    kept = kept[::-1]
  errors, _ = script.replicate_errors('R', kept, att, len(failed), step)
  assert any(message in e for e in errors), errors
  assert all(e.startswith('R (assert 1): ') for e in errors)


def test_replicate_errors_allow_a_gap_of_1e_10():
  att = np.full(10, 3.0)
  att[5] += 0.9e-10
  errors, _ = script.replicate_errors('R', np.arange(10), att, 0, _fake_step(10, ()))
  assert errors == []


def test_replicate_errors_need_three_failures_on_r_psid():
  errors, _ = script.replicate_errors(
    'R_psid', np.arange(10), np.full(10, 3.0), 0, _fake_step(10, ())
  )
  assert errors == ['R_psid (assert 1): 0 failed A2 refits here and 0 in the step file, expected 3']


def test_collect_uses_the_frozen_seed_and_2000_replicates(monkeypatch):
  calls = []
  monkeypatch.setattr(
    script, 'collect_sharp_replicates', lambda *args, **kwargs: calls.append((args, kwargs))
  )
  frame, y = object(), object()
  script.collect(frame, y)
  assert calls == [((frame, y, 20261209, 2000), {})]


# Synthetic regions for the computations.

SYN_SIZES = {'treated': 32, 'control': 12, 'cps': 156}
SYN_BOOT = 8


@pytest.fixture(scope='module')
def synthetic():
  covariates = make_covariates(SYN_SIZES, 20261209)
  frame = retained_frame(covariates, make_region(covariates, {}))
  groups = bootstrap_groups(frame)
  y = make_y(frame)
  y[groups['control']] = math.nan
  sreps = collect_sharp_replicates(frame, y, 20261209, SYN_BOOT)
  prep = script.Prepared(
    sample=script.SAMPLE_OF['R'],
    raw={},
    frame=frame,
    sizes={k: int(v.size) for k, v in groups.items()},
    step=pl.DataFrame(),
    step_sha256='',
    odds=_a2_odds_on(frame, CONFIG.phi_terms),
    basis_k=phi(frame, CONFIG.phi_terms)[groups['comparison']],
  )
  y_c = y[groups['comparison']]
  return prep, y_c, sreps


def _shifted(sreps: SharpReplicates, above: float = 0.5) -> SharpReplicates:
  """`sreps` with the treated means moved so that CI_1 lies `above` 0 at its low end."""
  shift = above - ci_lambda(sreps.reps, 1.0)[0]
  reps = sreps.reps
  moved = MsmReplicates(odds=reps.odds, y=reps.y, ybar_t=reps.ybar_t + shift, failed=reps.failed)
  return SharpReplicates(reps=moved, rows=sreps.rows, basis=sreps.basis)


def test_frozen_values_are_the_frozen_bounds_interval_lambda_star_and_lambda_b(synthetic):
  prep, y_c, sreps = synthetic
  reps = _shifted(sreps).reps
  ybar_c = msm_bounds(prep.odds, y_c, 1.0)[0] + 0.4
  frozen = script.frozen_values(prep, y_c, ybar_c, reps)
  assert list(frozen.grid) == list(GRID)
  for lam in GRID:
    assert frozen.grid[lam] == script.Bounds(
      *msm_bounds(prep.odds, y_c, lam), *ci_lambda(reps, lam, 0.05)
    )
  assert frozen.lambda_star == lambda_star(reps, 0.05, 1e-3, 96.0)
  assert frozen.lambda_star > 1.0
  assert frozen.lambda_b == lambda_b(prep.odds, y_c, ybar_c, 1e-3, 96.0)
  assert frozen.lambda_b > 1.0


def test_sharp_grid_is_the_sharp_point_bounds_and_interval(synthetic, monkeypatch):
  prep, y_c, sreps = synthetic
  seen = []
  real = script.sharp_ci_lambda

  def recording(s, lam, alpha=0.05, *, workers=1):
    seen.append((lam, alpha, workers))
    return real(s, lam, alpha, workers=1)

  monkeypatch.setattr(script, 'sharp_ci_lambda', recording)
  grid = script.sharp_grid(prep, y_c, sreps, 3)
  assert list(grid) == list(GRID)
  assert seen == [(lam, 0.05, 3) for lam in GRID]
  for lam in GRID:
    assert grid[lam] == script.Bounds(
      *sharp_point_bounds(prep.odds, prep.basis_k, y_c, lam), *sharp_ci_lambda(sreps, lam, 0.05)
    )


def test_bound_values_are_the_two_tests_and_the_two_bounds(synthetic):
  prep, y_c, sreps = synthetic
  ybar_c = msm_bounds(prep.odds, y_c, 1.0)[0] + 0.1
  per_rep = np.array(
    [msm_bounds(o, y, 1.0)[0] for o, y in zip(sreps.reps.odds, sreps.reps.y, strict=True)]
  )
  ybar_c_reps = per_rep + np.random.default_rng(3).normal(0.0, 0.3, per_rep.size)
  got = script.bound_values(prep, y_c, ybar_c, sreps, ybar_c_reps)
  reps = sreps.reps
  assert got.frozen_test == bound_test(prep.odds, y_c, ybar_c, reps, ybar_c_reps, 1.0, 0.05)
  assert got.sharp_test == sharp_bound_test(
    prep.odds, prep.basis_k, y_c, ybar_c, sreps, ybar_c_reps, 1.0, 0.05
  )
  assert got.frozen_bound == lower_bound(prep.odds, y_c, ybar_c, reps, ybar_c_reps, 0.05)
  assert got.sharp_bound == sharp_lower_bound(
    prep.odds, prep.basis_k, y_c, ybar_c, sreps, ybar_c_reps, 0.05
  )
  # Far from the A2 mean the test rejects at Lambda = 1, so the bound is above 1.
  far = script.bound_values(prep, y_c, ybar_c + 5.0, sreps, ybar_c_reps + 5.0)
  assert far.frozen_test.reject and far.frozen_bound > 1.0
  # There the sharp search runs past the frozen one: the sharp intervals are narrower.
  assert far.sharp_bound == sharp_lower_bound(
    prep.odds, prep.basis_k, y_c, ybar_c + 5.0, sreps, ybar_c_reps + 5.0, 0.05
  )
  assert far.sharp_bound > far.frozen_bound


def test_search_on_synthetic_replicates(synthetic):
  prep, y_c, sreps = synthetic
  shifted = _shifted(sreps)
  ybar_c = msm_bounds(prep.odds, y_c, 1.0)[1] + 0.3
  frozen = script.frozen_values(prep, y_c, ybar_c, shifted.reps)
  grid = script.sharp_grid(prep, y_c, shifted, 1)
  found = script.search(prep, y_c, ybar_c, shifted, frozen, grid, 1)

  def holds(lam):
    lo, hi = sharp_ci_lambda(shifted, lam)
    return lo <= 0.0 <= hi

  def bisect(low, high):
    return sharp.sharp_lambda_star(shifted, low, high, 0.05, 1e-3)

  star, high = script.sharp_star(frozen.lambda_star, holds, bisect)
  assert found.sharp_lambda_star == star > frozen.lambda_star
  assert found.high == high
  points = script.check_points(frozen.lambda_star, star)
  assert [lam for lam, _ in found.star_points] == points and len(points) == 10
  assert [ok for _, ok in found.star_points] == [holds(lam) for lam in points]
  assert found.sharp_lambda_b == sharp_lambda_b(prep.odds, prep.basis_k, y_c, ybar_c, 1e-3, 96.0)
  b_points = script.check_points(1.0, found.sharp_lambda_b)
  assert [lam for lam, _ in found.b_points] == b_points and len(b_points) == 10
  for lam, ok in found.b_points:
    lo, hi = sharp_point_bounds(prep.odds, prep.basis_k, y_c, lam)
    assert ok == (lo <= ybar_c <= hi)


# Assert 2: the frozen values against the record.


def _printed_frozen(region: str) -> object:
  sample = script.SAMPLE_OF[region]
  grid = {}
  for lam, (lo, hi) in script.PRINTED_CI[region].items():
    grid[lam] = script.Bounds(4.0 - lam, 4.0 + lam, lo.value / 1000.0, hi.value / 1000.0)
  return script.Frozen(grid, float(sample.lambda_star.text), float(sample.lambda_b.text))


def test_printed_errors_accept_the_record():
  for region in ('R', 'R_psid'):
    errors, detail = script.printed_errors(region, _printed_frozen(region))
    assert errors == []
    assert script.SAMPLE_OF[region].lambda_star.source in detail


@pytest.mark.parametrize(
  ('region', 'change', 'message'),
  [
    ('R', ('ci_lo', 1.5, 0.0004), None),
    ('R', ('ci_lo', 1.5, 0.006), 'CI_Λ low end at Λ = 1.5'),
    ('R_psid', ('ci_hi', 3.0, -0.006), 'CI_Λ high end at Λ = 3'),
    ('R', ('ci_lo', 1.0, 0.0006), 'CI_Λ low end at Λ = 1 '),
    ('R', ('lambda_star', 1.07525), 'the frozen Λ* is 1.0753'),
    ('R_psid', ('lambda_star', 1.001), 'the frozen Λ* is 1.0010'),
    ('R', ('lambda_b', None), 'the frozen Λ_b is > 96'),
  ],
)
def test_printed_errors_flag_each_value_off_its_printed_digits(region, change, message):
  frozen = _printed_frozen(region)
  if change[0] in ('ci_lo', 'ci_hi'):
    name, lam, dollars = change
    row = frozen.grid[lam]
    grid = frozen.grid | {
      lam: dataclasses.replace(row, **{name: getattr(row, name) + dollars / 1000.0})
    }
    frozen = dataclasses.replace(frozen, grid=grid)
  else:
    frozen = dataclasses.replace(frozen, **{change[0]: change[1]})
  errors, _ = script.printed_errors(region, frozen)
  if message is None:
    assert errors == []
  else:
    assert len(errors) == 1 and message in errors[0], errors
    assert errors[0].startswith(f'{region} (assert 2): ')


# Assert 3: equality at Lambda = 1 and nesting above it.


def _nested_rows() -> dict:
  rows = {}
  for lam in GRID:
    frozen = script.Bounds(4.0 - lam, 4.0 + lam, -2.0 * lam, 1.0 + 2.0 * lam)
    if lam == 1.0:
      sharp_ = frozen
    else:
      sharp_ = script.Bounds(3.5 - 0.5 * lam, 4.5 + 0.5 * lam, -1.5 * lam, 1.0 + 1.5 * lam)
    rows[lam] = script.GridRow(frozen, sharp_)
  return rows


def test_nesting_errors_accept_nested_rows_and_equal_ends():
  assert script.nesting_errors('R', _nested_rows())[0] == []
  rows = _nested_rows()
  row = rows[2.0]
  rows[2.0] = script.GridRow(row.frozen, row.frozen)  # equal ends nest
  assert script.nesting_errors('R', rows)[0] == []


@pytest.mark.parametrize(
  ('lam', 'field', 'delta', 'message'),
  [
    (1.0, 'nu_minus', 1e-12, 'at Λ = 1 the sharp'),
    (1.0, 'ci_hi', -1e-12, 'at Λ = 1 the sharp'),
    (1.25, 'nu_minus', -1.0, 'point bounds at Λ = 1.25'),
    (1.5, 'nu_plus', 2.0, 'point bounds at Λ = 1.5'),
    (2.0, 'ci_lo', -1.5, 'CI_Λ at Λ = 2'),
    (3.0, 'ci_hi', 2.0, 'CI_Λ at Λ = 3'),
    (3.0, 'nu_minus', 4.5, 'point bounds at Λ = 3'),  # the ends cross
    (2.0, 'ci_lo', 7.5, 'CI_Λ at Λ = 2'),
  ],
)
def test_nesting_errors_flag_each_break(lam, field, delta, message):
  rows = _nested_rows()
  row = rows[lam]
  moved = dataclasses.replace(row.sharp, **{field: getattr(row.sharp, field) + delta})
  rows[lam] = script.GridRow(row.frozen, moved)
  errors, _ = script.nesting_errors('R_psid', rows)
  assert len(errors) == 1 and message in errors[0], errors
  assert errors[0].startswith('R_psid (assert 3): ')


def test_nesting_errors_need_every_grid_lambda():
  rows = _nested_rows()
  del rows[1.5]
  errors, _ = script.nesting_errors('R', rows)
  assert errors == [
    'R (assert 3): the grid is (1.0, 1.25, 2.0, 3.0), not (1.0, 1.25, 1.5, 2.0, 3.0)'
  ]


# Assert 4: the R8 bound under both (D6).

TEST_AT_ONE = BoundTest(1.0, -0.2, 0.1, 0.3, 0.3, 0.6, 0.4, False)


def _bound(**changes) -> object:
  return dataclasses.replace(script.Bound(TEST_AT_ONE, TEST_AT_ONE, 1.0, 1.0), **changes)


def test_bound_errors_accept_equal_accepting_tests_and_bounds_of_1():
  errors, detail = script.bound_errors('R', _bound())
  assert errors == []
  assert 'T⁺ = 0.4000' in detail and '1.0000 frozen and 1.0000 sharp' in detail


@pytest.mark.parametrize(
  ('changes', 'message'),
  [
    ({'sharp_test': dataclasses.replace(TEST_AT_ONE, sd_plus=0.31)}, 'sharp test differs'),
    (
      {
        'frozen_test': dataclasses.replace(TEST_AT_ONE, reject=True),
        'sharp_test': dataclasses.replace(TEST_AT_ONE, reject=True),
      },
      'the test rejects Λ = 1',
    ),
    ({'frozen_bound': 1.5}, 'the frozen R8 bound is 1.5000'),
    ({'sharp_bound': 1.25}, 'D6 fixes the sharp R8 bound at 1, but it is 1.2500'),
    ({'sharp_bound': None}, 'D6 fixes the sharp R8 bound at 1, but it is > 96'),
  ],
)
def test_bound_errors_flag_each_break(changes, message):
  errors, _ = script.bound_errors('R_psid', _bound(**changes))
  assert any(message in e for e in errors), errors
  assert all(e.startswith('R_psid (assert 4): ') for e in errors)


def test_bound_errors_say_to_stop_and_report_a_sharp_bound_above_1():
  (error,) = script.bound_errors('R', _bound(sharp_bound=1.1))[0]
  assert 'Stop and report' in error and 'first-acceptance' in error


# Assert 5: the bracket of D6, the bisection and the checks below each value.


def _holds_from(threshold: float, calls: list):
  def holds(lam: float) -> bool:
    calls.append(lam)
    return lam >= threshold

  return holds


def test_bracket_high_takes_the_first_grid_lambda_above_low_that_holds():
  calls = []
  assert script.bracket_high(_holds_from(1.4, calls), 1.0752) == 1.5
  assert calls == [1.25, 1.5]
  calls.clear()
  # Grid points at or below low are skipped.
  assert script.bracket_high(_holds_from(1.0, calls), 1.25) == 1.5
  assert calls == [1.5]


def test_bracket_high_doubles_from_3_up_to_the_cap():
  calls = []
  assert script.bracket_high(_holds_from(20.0, calls), 1.0752) == 24.0
  assert calls == [1.25, 1.5, 2.0, 3.0, 6.0, 12.0, 24.0]
  calls.clear()
  assert script.bracket_high(_holds_from(96.0, calls), 1.0752) == 96.0
  assert calls[-3:] == [24.0, 48.0, 96.0]
  calls.clear()
  assert script.bracket_high(_holds_from(100.0, calls), 1.0752) is None
  assert calls == [1.25, 1.5, 2.0, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0]


def test_sharp_star_is_low_when_its_interval_holds_0():
  # D6: on R_psid the frozen Lambda* is 1, where the sharp interval is the frozen one.
  def bisect(low, high):
    raise AssertionError('no bisection when low already holds 0')

  calls = []
  assert script.sharp_star(1.0, _holds_from(1.0, calls), bisect) == (1.0, None)
  assert calls == [1.0]


def test_sharp_star_bisects_between_low_and_the_bracket():
  calls, bisected = [], []

  def bisect(low, high):
    bisected.append((low, high))
    return 1.3

  assert script.sharp_star(1.0752, _holds_from(1.3, calls), bisect) == (1.3, 1.5)
  assert bisected == [(1.0752, 1.5)]
  assert calls == [1.0752, 1.25, 1.5]
  assert script.sharp_star(1.0752, _holds_from(200.0, []), bisect) == (None, None)


def test_check_points_are_10_evenly_spaced_below_the_value():
  points = script.check_points(1.0752, 1.2)
  assert points == pytest.approx(np.linspace(1.0752, 1.199, 10).tolist(), abs=1e-15)
  assert len(points) == 10 and points[0] == 1.0752 and points[-1] == pytest.approx(1.199)
  assert script.check_points(1.0, 1.1738) == pytest.approx(np.linspace(1.0, 1.1728, 10).tolist())


def test_check_points_at_the_edges():
  # Nothing lies below a value equal to low, or within the tolerance of it.
  assert script.check_points(1.0, 1.0) == []
  assert script.check_points(1.0752, 1.0758) == []
  assert script.check_points(1.0, 1.0015) == pytest.approx(np.linspace(1.0, 1.0005, 10).tolist())
  # "> 96": every Lambda up to the cap.
  assert script.check_points(1.0, None) == pytest.approx(np.linspace(1.0, 96.0, 10).tolist())


def _frozen_at(star: float) -> object:
  grid = {lam: script.Bounds(0.0, 1.0, 0.1, 1.0) for lam in GRID}
  return script.Frozen(grid, star, 1.0225)


def test_search_errors_accept_a_clean_search():
  found = script.Search(1.3, 1.5, ((1.1, False),) * 10, 1.4, ((1.2, False),) * 10)
  errors, detail = script.search_errors('R', _frozen_at(1.0752), found)
  assert errors == []
  for snippet in ('sharp Λ* 1.3000', 'frozen Λ* 1.0752', 'upper end 1.5000', 'sharp Λ_b 1.4000'):
    assert snippet in detail
  psid = script.Search(1.0, None, (), 1.2, ((1.1, False),) * 10)
  assert script.search_errors('R_psid', _frozen_at(1.0), psid)[0] == []


@pytest.mark.parametrize(
  ('region', 'frozen_star', 'found', 'message'),
  [
    (
      'R',
      1.0752,
      script.Search(1.3, 1.5, ((1.1, False), (1.2, True)), 1.4, ()),
      'the sharp CI_Λ holds 0 at Λ = 1.2000, below the sharp Λ* 1.3000 (Review Focus 5)',
    ),
    (
      'R_psid',
      1.0,
      script.Search(1.0, None, (), 1.4, ((1.1, False), (1.3, True))),
      'the sharp point bounds hold ȳ_c at Λ = 1.3000, below the sharp Λ_b 1.4000',
    ),
    (
      'R_psid',
      1.0,
      script.Search(1.02, 1.25, (), 1.4, ()),
      'D6 fixes the sharp Λ* at 1, as the frozen Λ* is, but it is 1.0200',
    ),
    (
      'R',
      1.0,
      script.Search(None, None, (), 1.4, ()),
      'D6 fixes the sharp Λ* at 1, as the frozen Λ* is, but it is > 96',
    ),
  ],
  ids=['star point holds', 'lambda_b point holds', 'D6 on R_psid', 'D6 on any region'],
)
def test_search_errors_flag_each_break(region, frozen_star, found, message):
  errors, _ = script.search_errors(region, _frozen_at(frozen_star), found)
  assert len(errors) == 1 and errors[0] == f'{region} (assert 5): {message}'


def _bounds_with_ci(lo: float, hi: float) -> object:
  return script.Bounds(0.0, 1.0, lo, hi)


def test_search_uses_the_grid_intervals_and_the_bracket_of_d6(monkeypatch):
  prep = script.Prepared(
    sample=script.SAMPLE_OF['R'],
    raw={},
    frame=pl.DataFrame(),
    sizes={},
    step=pl.DataFrame(),
    step_sha256='',
    odds=np.ones(3),
    basis_k=np.ones((3, 1)),
  )
  threshold = 1.31
  intervals, bisections, points = [], [], []

  def interval(s, lam, alpha=0.05, *, workers=1):
    intervals.append((lam, alpha, workers))
    return (-1.0, 1.0) if lam >= threshold else (0.2, 1.0)

  def star(s, low, high, alpha=0.05, tol=1e-3, *, workers=1):
    bisections.append((low, high, alpha, tol, workers))
    return threshold

  def point_bounds(odds, basis_k, y_c, lam):
    points.append(lam)
    return (0.0, 1.0) if lam >= 1.4 else (0.0, 0.5)

  monkeypatch.setattr(script, 'sharp_ci_lambda', interval)
  monkeypatch.setattr(script, 'sharp_lambda_star', star)
  monkeypatch.setattr(script, 'sharp_point_bounds', point_bounds)
  monkeypatch.setattr(script, 'sharp_lambda_b', lambda *args: (args, 1.4)[1])
  grid = {lam: _bounds_with_ci(*interval(None, lam)) for lam in GRID}
  intervals.clear()
  frozen = _frozen_at(1.0752)
  found = script.search(prep, np.zeros(3), 0.8, 'sreps', frozen, grid, 7)
  assert found.sharp_lambda_star == threshold and found.high == 1.5
  assert bisections == [(1.0752, 1.5, 0.05, 1e-3, 7)]
  # Only Lambda off the grid needs a new interval: the frozen Lambda* and the ten checks.
  expected = script.check_points(1.0752, threshold)
  assert [lam for lam, _ in found.star_points] == expected
  assert all(not ok for _, ok in found.star_points)
  assert intervals == [(lam, 0.05, 7) for lam in dict.fromkeys([1.0752, *expected])]
  assert found.sharp_lambda_b == 1.4
  assert [lam for lam, _ in found.b_points] == script.check_points(1.0, 1.4)
  assert points == script.check_points(1.0, 1.4)
  assert all(not ok for _, ok in found.b_points)


def test_search_takes_lambda_b_from_the_sharp_point_bounds(monkeypatch):
  calls = []
  monkeypatch.setattr(script, 'sharp_lambda_b', lambda *args: calls.append(args) or 1.0)
  prep = script.Prepared(
    sample=script.SAMPLE_OF['R_psid'],
    raw={},
    frame=pl.DataFrame(),
    sizes={},
    step=pl.DataFrame(),
    step_sha256='',
    odds=np.ones(2),
    basis_k=np.ones((2, 1)),
  )
  grid = {lam: _bounds_with_ci(-1.0, 1.0) for lam in GRID}
  y_c = np.array([1.0, 2.0])
  found = script.search(prep, y_c, 1.5, 'sreps', _frozen_at(1.0), grid, 1)
  assert found == script.Search(1.0, None, (), 1.0, ())
  assert len(calls) == 1
  odds, basis_k, got_y, ybar_c, tol, cap = calls[0]
  assert odds is prep.odds and basis_k is prep.basis_k and got_y is y_c
  assert (ybar_c, tol, cap) == (1.5, 1e-3, 96.0)


# The results file: tables, statements and their parsers.


def test_money_and_lam_text():
  assert script.money(4.87165) == '4,871.65'
  assert script.money(-13.1376) == '-13,137.60'
  assert script.money(0.0) == '0.00'
  assert script.lam_text(1.0) == '1.0000'
  assert script.lam_text(1.07519) == '1.0752'
  assert script.lam_text(None) == '> 96'
  assert script.parse_lam('> 96') is None
  assert script.parse_lam('1.0752') == 1.0752
  assert script.parse_money('-13,137.60') == -13137.6


def _dollars(row: object) -> object:
  def cents(b):
    return script.Bounds(*(round(v * 1000.0, 2) for v in dataclasses.astuple(b)))

  return script.GridRow(cents(row.frozen), cents(row.sharp))


def test_grid_table_round_trips_through_grid_rows():
  rows = _nested_rows()
  text = f'## Grid\n\n### R_psid (PSID-1, *exploratory*)\n\n{script.grid_table(rows)}\n\nafter\n'
  text = text.replace('R_psid', 'R') + text
  assert script.grid_rows('R_psid', text) == {lam: _dollars(r) for lam, r in rows.items()}
  assert script.grid_rows('R', text) == {lam: _dollars(r) for lam, r in rows.items()}
  lines = script.grid_table(rows).splitlines()
  assert cells(lines[0]) == list(script.GRID_HEADER)
  assert cells(lines[2]) == [
    '1',
    '3,000.00',
    '3,000.00',
    '5,000.00',
    '5,000.00',
    '-2,000.00',
    '-2,000.00',
    '3,000.00',
    '3,000.00',
    'yes',
    'yes',
  ]
  assert cells(lines[3])[1:3] == ['2,750.00', '2,875.00']


def test_grid_rows_refuse_another_header_or_a_missing_region():
  table = script.grid_table(_nested_rows()).replace('ν⁻ sharp', 'nu sharp')
  with pytest.raises(ValueError, match='header'):
    script.grid_rows('R', f'### R (CPS-SSA-1)\n\n{table}\n')
  with pytest.raises(ValueError, match='not 1'):
    script.grid_rows('R_psid', f'### R (CPS-SSA-1)\n\n{table}\n')


RESULTS_BOTH = {
  'R': script.SharpResult(1.0752, 1.3, 1.0225, None, 1.0, 1.0),
  'R_psid': script.SharpResult(1.0, 1.0, 1.1738, 1.25, 1.0, 1.0),
}


def test_summary_table_round_trips_through_result():
  text = f'## Result (*exploratory*)\n\n{script.summary_table(RESULTS_BOTH)}\n\nafter\n'
  assert script.result('R', text) == RESULTS_BOTH['R']
  assert script.result('R_psid', text) == RESULTS_BOTH['R_psid']
  lines = script.summary_table(RESULTS_BOTH).splitlines()
  assert cells(lines[0]) == list(script.SUMMARY_HEADER)
  assert cells(lines[2]) == [
    'R',
    'CPS-SSA-1',
    '1.0752',
    '1.3000',
    '1.0225',
    '> 96',
    '1.0000',
    '1.0000',
  ]
  with pytest.raises(ValueError, match='R_L'):
    script.result('R_L', text)


def test_d6_statement_states_the_values_fixed_by_lambda_one():
  text = script.d6_statement(RESULTS_BOTH)
  assert 'The R8 bound is 1 on R and on R_psid under both the frozen and the sharp bounds' in text
  assert 'the trial cannot detect confounding at this sample size, on R or on R_psid' in text
  assert 'the test accepts Λ = 1 on each region' in text
  assert 'The sharp Λ\\* on R_psid is 1, as the frozen Λ\\* is' in text
  assert 'interval at Λ = 1 is the same under both and holds 0' in text
  assert '*exploratory*' in text and 'D6' in text
  assert 'on R is 1' not in text


@pytest.mark.parametrize(
  'changes',
  [
    {'R': dataclasses.replace(RESULTS_BOTH['R'], sharp_bound=1.1)},
    {'R_psid': dataclasses.replace(RESULTS_BOTH['R_psid'], bound=None)},
    {'R_psid': dataclasses.replace(RESULTS_BOTH['R_psid'], sharp_lambda_star=1.01)},
  ],
)
def test_d6_statement_refuses_values_that_d6_does_not_allow(changes):
  with pytest.raises(ValueError, match='D6'):
    script.d6_statement(RESULTS_BOTH | changes)


def test_notes_state_the_guarantees_the_correction_and_the_lack_of_monotonicity():
  text = script.notes_section()
  assert text.startswith('## What the sharp bounds guarantee here')
  for snippet in (
    'Condition 2',
    'bounded conditional density',
    'positive near both quantiles',
    'point mass at zero',
    'only the Λ = 1 equality and the nesting inside the frozen bounds are guaranteed',
    'part (c)',
    'read on 2026-12-31',
    '119(548), 3188',
    'part (d)',
    'need not be monotone in Λ',
    'refit at a new τ for each Λ',
    'Review Focus 5',
    'D2',
  ):
    assert snippet in text, snippet


# `main` and `run_region` on stubs: no covariate, outcome or results file is read or written for
# real.

N_FAKE = 10
FAKE_FAILED = {'R': (), 'R_psid': (2, 5, 7)}
FAKE_STAR = {'R': 1.2, 'R_psid': 1.0}
CHECK_FUNCTIONS = {
  1: 'replicate_errors',
  2: 'printed_errors',
  3: 'nesting_errors',
  4: 'bound_errors',
  5: 'search_errors',
}


def _fake_frozen(region: str) -> object:
  return _printed_frozen(region)


def _fake_sharp(frozen: object) -> dict:
  out = {}
  for lam, b in frozen.grid.items():
    if lam == 1.0:
      out[lam] = b
    else:
      w, c = b.nu_plus - b.nu_minus, b.ci_hi - b.ci_lo
      out[lam] = script.Bounds(
        b.nu_minus + 0.1 * w, b.nu_plus - 0.1 * w, b.ci_lo + 0.1 * c, b.ci_hi - 0.1 * c
      )
  return out


class FakeMain:
  """`main` with its covariates, computations, outcome route and files replaced.

  `failing` names the check to break, with its region where it has one: 'deviations',
  ('prepare', region), ('outcome', region), ('assert k', region) for k in 1 to 5,
  ('D6 bound', region), ('D6 star', 'R_psid'), 'assert 6' (a refused row) or 'digests'
  (a processed parquet changes during the run).
  """

  def __init__(self, tmp_path, monkeypatch, failing=None):
    self.failing = (failing,) if isinstance(failing, str) else failing
    self.calls = []
    self.workers = []
    self.results = tmp_path / 'results'
    self.processed = tmp_path / 'processed'
    self.log = tmp_path / 'ACCESS_LOG.md'
    self.results.mkdir()
    self.processed.mkdir()
    (self.processed / 'region_x.parquet').write_bytes(b'x')
    self.log.write_bytes(LOG)
    for name, value in (
      ('OUTPUT', self.results / 'sharp_bounds.md'),
      ('PROCESSED_DIR', self.processed),
      ('_git', lambda *args: 'abc1234'),
      ('utc_today', lambda: '2026-12-09'),
      ('deviations_texts', self.deviations_texts),
      ('prepare', self.prepare),
      ('collect', self.collect),
      ('frozen_values', self.frozen_values),
      ('sharp_grid', self.sharp_grid),
      ('bound_values', self.bound_values),
      ('search', self.search),
    ):
      monkeypatch.setattr(script, name, value)
    monkeypatch.setattr(nsw, 'ACCESS_LOG', self.log)  # absolute: `ROOT / ACCESS_LOG` is this file
    monkeypatch.setattr(nsw, 'load_outcomes', self.load)
    if self.failing and self.failing[0] in {f'assert {k}' for k in CHECK_FUNCTIONS}:
      number, region = int(self.failing[0].split()[1]), self.failing[1]
      real = getattr(script, CHECK_FUNCTIONS[number])

      def broken(region_, *args):
        errors, detail = real(region_, *args)
        if region_ == region:
          errors = [*errors, f'{region_} (assert {number}): fake']
        return errors, detail

      monkeypatch.setattr(script, CHECK_FUNCTIONS[number], broken)

  def breaks(self, what: str, region: str | None = None) -> bool:
    return self.failing is not None and self.failing == (
      (what,) if region is None else (what, region)
    )

  def deviations_texts(self):
    self.calls.append('deviations')
    text = DEV_HEAD + _dev_row()
    return (text, text + 'x') if self.breaks('deviations') else (text, text)

  def prepare(self, sample):
    self.calls.append(f'prepare {sample.region}')
    if self.breaks('prepare', sample.region):
      raise ValueError(f'{sample.region}: group sizes differ')
    return script.Prepared(
      sample=sample,
      raw={f'{sample.name}.txt': 'd' * 64},
      frame=_tiny_frame(sample.name),
      sizes=dict(sample.sizes),
      step=_fake_step(N_FAKE, FAKE_FAILED[sample.region]),
      step_sha256='e' * 64,
      odds=np.ones(3),
      basis_k=np.ones((3, 1)),
    )

  def load(self, samples, purpose, root=None):
    self.calls.append(f'load {", ".join(samples)}')
    refused = self.failing == ('assert 6',) and 'psid' in samples
    with self.log.open('ab') as log:
      log.write(_log_rows([samples], purpose, 'refused' if refused else 'granted'))
    loaded = _loaded(samples)
    region = 'R' if 'cps' in samples else 'R_psid'
    if self.breaks('outcome', region):
      loaded = loaded.head(loaded.height - 1)
    return loaded

  def collect(self, frame, y):
    region = 'R' if frame.get_column('sample').cast(pl.String).eq('cps').any() else 'R_psid'
    self.calls.append(f'collect {region}')
    assert np.isfinite(y[:2]).all() and np.isnan(y[2:4]).all()
    if self.breaks('digests') and region == 'R_psid':
      (self.processed / 'region_x.parquet').write_bytes(b'changed')
    reps = _fake_reps(N_FAKE, FAKE_FAILED[region])
    return SharpReplicates(
      reps=reps, rows=[np.arange(3) for _ in reps.odds], basis=np.zeros((7, 1))
    )

  def frozen_values(self, prep, y_c, ybar_c, reps):
    sample = prep.sample
    assert y_c.tolist() == [3.0, 4.0, 5.0]
    assert ybar_c == sample.ybar_c.value / 1000.0
    return _fake_frozen(sample.region)

  def sharp_grid(self, prep, y_c, sreps, workers):
    self.workers.append(workers)
    return _fake_sharp(_fake_frozen(prep.sample.region))

  def bound_values(self, prep, y_c, ybar_c, sreps, ybar_c_reps):
    region = prep.sample.region
    kept = [i for i in range(N_FAKE) if i not in FAKE_FAILED[region]]
    assert ybar_c_reps.tolist() == pytest.approx([4.0 + 0.1 * i for i in kept])
    sharp_bound = 1.25 if self.breaks('D6 bound', region) else 1.0
    return script.Bound(TEST_AT_ONE, TEST_AT_ONE, 1.0, sharp_bound)

  def search(self, prep, y_c, ybar_c, sreps, frozen, sharp_, workers):
    self.workers.append(workers)
    region = prep.sample.region
    star = 1.1 if self.breaks('D6 star', region) else FAKE_STAR[region]
    points = tuple((lam, False) for lam in script.check_points(frozen.lambda_star, star))
    b_points = tuple((lam, False) for lam in script.check_points(1.0, 1.3))
    return script.Search(star, 1.25 if star > 1.0 else None, points, 1.3, b_points)

  def new_rows(self) -> int:
    return self.log.read_bytes()[len(LOG) :].decode().count('\n')


STOPS = [
  ('deviations', 'DEVIATIONS.md', 0),
  (('prepare', 'R'), 'R: group sizes', 0),
  (('prepare', 'R_psid'), 'R_psid: group sizes', 0),
  (('outcome', 'R'), 'R: an outcome is missing for a comparison man', 1),
  (('outcome', 'R_psid'), 'R_psid: an outcome is missing for a comparison man', 2),
  *((f'assert {k}', region) for k in range(1, 6) for region in ('R', 'R_psid')),
  (('D6 bound', 'R'), 'D6 fixes the sharp R8 bound', 1),
  (('D6 bound', 'R_psid'), 'D6 fixes the sharp R8 bound', 2),
  (('D6 star', 'R_psid'), 'D6 fixes the sharp Λ\\*', 2),
  ('assert 6', 'ACCESS_LOG.md row', 2),
  ('digests', 'processed parquets changed', 2),
]


def _stop_case(item):
  if len(item) == 3:
    return item
  name, region = item
  return (name, region), rf'{region} \({name}\): fake', 1 if region == 'R' else 2


@pytest.mark.parametrize(
  ('failing', 'message', 'rows'),
  [_stop_case(item) for item in STOPS],
  ids=[str(_stop_case(item)[0]) for item in STOPS],
)
def test_main_stops_at_a_failed_check_before_any_write(
  tmp_path, monkeypatch, failing, message, rows
):
  real_log = REAL_LOG.read_bytes()
  fake = FakeMain(tmp_path, monkeypatch, failing)
  kind = ValueError if fake.failing[0] == 'prepare' else AssertionError
  with pytest.raises(kind, match=message):
    script.main()
  assert sorted(p.name for p in fake.results.iterdir()) == []
  # R's checks run between the first and the second load; nothing loads before the prepares.
  assert fake.new_rows() == rows
  assert REAL_LOG.read_bytes() == real_log


def test_main_checks_the_deviations_row_and_both_regions_before_the_loads_in_order(
  tmp_path, monkeypatch
):
  fake = FakeMain(tmp_path, monkeypatch)
  script.main()
  assert fake.calls == [
    'deviations',
    'prepare R',
    'prepare R_psid',
    'load treated, cps',
    'collect R',
    'load treated, psid',
    'collect R_psid',
  ]


def test_main_writes_the_file_once_every_check_passes(tmp_path, monkeypatch):
  real_log = REAL_LOG.read_bytes()
  fake = FakeMain(tmp_path, monkeypatch)
  script.main()
  assert fake.new_rows() == 2
  assert sorted(p.name for p in fake.results.iterdir()) == ['sharp_bounds.md']
  text = (fake.results / 'sharp_bounds.md').read_text()
  for region in ('R', 'R_psid'):
    frozen = _fake_frozen(region)
    rows = {lam: script.GridRow(frozen.grid[lam], s) for lam, s in _fake_sharp(frozen).items()}
    assert script.grid_rows(region, text) == {lam: _dollars(r) for lam, r in rows.items()}
    assert script.result(region, text) == script.SharpResult(
      frozen.lambda_star, FAKE_STAR[region], frozen.lambda_b, 1.3, 1.0, 1.0
    )
  # The intervals use every CPU (`workers` = the CPU count).
  assert fake.workers == [os.cpu_count()] * 4
  logged = fake.log.read_text().splitlines()[-2:]
  for line in logged:
    assert line.strip() in text
  assert 'the row dated 2026-12-09' in text
  assert REAL_LOG.read_bytes() == real_log


def test_main_records_the_log_and_digests_before_the_deviations_check(tmp_path, monkeypatch):
  # A row written before `main` starts is not one of its two.
  fake = FakeMain(tmp_path, monkeypatch)
  with fake.log.open('ab') as log:
    log.write(_log_rows([script.LOADS[0]], 'other', 'granted'))
  before = fake.log.read_bytes()
  script.main()
  assert fake.log.read_bytes().startswith(before)


def test_render_states_every_header_item(tmp_path, monkeypatch):
  fake = FakeMain(tmp_path, monkeypatch)
  script.main()
  text = (fake.results / 'sharp_bounds.md').read_text()
  head = text.split('\n## ', 1)[0]
  for snippet in (
    '*exploratory*',
    'uv run python scripts/nsw_sharp_bounds.py',
    'abc1234',
    'numpy ',
    'polars ',
    'scipy ',
    'Dorn and Guo (2023)',
    '`specs/nsw-refrences.md`',
    'parts (a) to (c)',
    '119(548), 3188',
    'read on 2026-12-31',
    'D2',
    'D6',
    'plan G7',
    '20261209',
    '2,000',
    'No control outcome was loaded',
    'both the quantile LP and the sharp-bound LP',
    'once more with presolve on',
    'Results are unchanged where the first solve is optimal.',
    'The run did not record whether any LP needed the retry.',
    '`benchmark.md:26`',
    '`psid.md:185`',
    'e' * 64,
    'd' * 64,
    script.SAMPLE_OF['R'].region_sha256,
    script.SAMPLE_OF['R_psid'].region_sha256,
    '10 kept and 0 failed on R',
    '7 kept and 3 failed on R_psid',
  ):
    assert snippet in head, snippet
  # The run did not record a retry, so the header makes no claim about results without one.
  assert 'without the retry' not in head
  found = re.findall(r'^## .*$', text, flags=re.MULTILINE)
  assert found == [
    '## Result (*exploratory*)',
    '## What the sharp bounds guarantee here',
    '## CI_Λ and the point bounds by Λ, frozen and sharp (*exploratory*)',
    '## Checks before writing (plan 6, Task 6 Step 4)',
  ]
  assert re.findall(r'^### .*$', text, flags=re.MULTILINE) == [
    '### R (CPS-SSA-1, *exploratory*)',
    '### R_psid (PSID-1, *exploratory*)',
  ]
  assert script.d6_statement({r: script.result(r, text) for r in ('R', 'R_psid')}) in text
  assert script.notes_section() in text
  checks = text.split('## Checks before writing', 1)[1]
  for number in range(1, 6):
    assert f'\n| {number} | ' in checks
  assert 'gained exactly the two `granted` rows' in checks
  assert '1 parquet files' in checks


# `prepare` on the real covariates (no outcome).


def test_prepare_reads_each_region_on_covariates_only():
  for sample in script.SAMPLES:
    prep = script.prepare(sample)
    groups = bootstrap_groups(prep.frame)
    assert prep.sizes == sample.sizes
    assert {k: int(v.size) for k, v in groups.items()} == sample.sizes
    assert prep.odds.shape == (sample.sizes['comparison'],)
    assert np.array_equal(prep.odds, _a2_odds_on(prep.frame, CONFIG.phi_terms))
    assert np.array_equal(prep.basis_k, phi(prep.frame, CONFIG.phi_terms)[groups['comparison']])
    assert prep.step.get_column('rep').to_list() == list(range(2000))
    assert prep.step_sha256 == script.sha256(RESULTS / sample.step_file)
    assert sorted(prep.raw) == sorted(
      [nsw.FILES['treated'], nsw.FILES['control'], nsw.FILES[sample.name]]
    )


def test_prepare_refuses_other_group_sizes():
  sample = script.SAMPLE_OF['R_psid']
  wrong = dataclasses.replace(sample, sizes=sample.sizes | {'comparison': 856})
  with pytest.raises(ValueError, match='group sizes'):
    script.prepare(wrong)


# The committed outputs of the one real run.


def test_results_file_header():
  text = read_results()
  head = text.split('\n## ', 1)[0]
  for snippet in (
    '*exploratory*',
    'uv run python scripts/nsw_sharp_bounds.py',
    'Dorn and Guo (2023)',
    'read on 2026-12-31',
    'D2',
    'D6',
    '20261209',
    'both the quantile LP and the sharp-bound LP',
    'once more with presolve on',
    'Results are unchanged where the first solve is optimal.',
    'The run did not record whether any LP needed the retry.',
  ):
    assert snippet in head, snippet
  assert 'without the retry' not in head
  for sample in script.SAMPLES:
    assert sample.region_sha256 in head
    assert script.sha256(RESULTS / sample.step_file) in head
  logged = [line for line in REAL_LOG.read_text().splitlines() if f'| {script.PURPOSE} |' in line]
  assert len(logged) == 2
  for line in logged:
    assert line.strip() in head
  (row,) = script.deviation_rows((ROOT / 'reports' / 'nsw' / 'DEVIATIONS.md').read_text())
  assert f'the row dated {cells(row)[0]}' in head


def test_committed_frozen_values_match_the_record():
  for region in ('R', 'R_psid'):
    sample = script.SAMPLE_OF[region]
    found = script.result(region)
    assert script.lam_text(found.lambda_star) == sample.lambda_star.text
    assert script.lam_text(found.lambda_b) == sample.lambda_b.text
    assert found.bound == 1.0
    rows = script.grid_rows(region)
    for lam, (lo, hi) in script.PRINTED_CI[region].items():
      # The file prints cents; the record prints six significant figures.
      assert abs(rows[lam].frozen.ci_lo - lo.value) <= lo.half_unit + 0.005
      assert abs(rows[lam].frozen.ci_hi - hi.value) <= hi.half_unit + 0.005


def test_committed_point_bounds_equal_at_one_and_nest_above():
  for region in ('R', 'R_psid'):
    rows = script.grid_rows(region)
    assert list(rows) == list(GRID)
    for lam, r in rows.items():
      if lam == 1.0:
        assert r.sharp == r.frozen
      else:
        assert r.frozen.nu_minus <= r.sharp.nu_minus <= r.sharp.nu_plus <= r.frozen.nu_plus


def test_committed_sharp_values_are_never_below_the_frozen_ones():
  # Nesting at every Lambda makes the sharp Lambda* and Lambda_b at least the frozen ones.
  for region in ('R', 'R_psid'):
    found = script.result(region)
    assert found.sharp_lambda_star >= found.lambda_star - 1e-3
    assert found.sharp_lambda_b is None or found.sharp_lambda_b >= found.lambda_b - 1e-3


def test_committed_file_states_d6_the_notes_and_every_region():
  text = read_results()
  results = {region: script.result(region) for region in ('R', 'R_psid')}
  assert script.d6_statement(results) in text
  assert script.notes_section() in text
  assert '### R (CPS-SSA-1, *exploratory*)' in text
  assert '### R_psid (PSID-1, *exploratory*)' in text
  checks = text.split('## Checks before writing', 1)[1]
  assert 'All six asserts passed before this file was written' in checks


# The four verdict labels of the frozen rules, and the pre-trend label of requirement 11.
VERDICT_WORDS = ('agrees', 'inconsistent', 'inconclusive', 'not supported by the pre-trend')


def test_the_file_gives_no_verdict_and_no_masten_reading(tmp_path, monkeypatch):
  # Brief R1: no new number gets a frozen verdict. Critique C31 reads Masten, Poirier and Zhang's
  # "not robust" (for ATE >= 0) as an ATT verdict; the file does not cite them at all.
  fake = FakeMain(tmp_path, monkeypatch)
  script.main()
  for text in ((fake.results / 'sharp_bounds.md').read_text(), read_results()):
    lowered = text.lower()
    for word in VERDICT_WORDS:
      assert word not in lowered, word
    assert 'masten' not in lowered and 'not robust' not in lowered
