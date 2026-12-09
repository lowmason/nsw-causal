"""Tests for `scripts/nsw_odds_region_run.py` (plan 7, Task 5): the dry run and the pick gate.

No test loads an outcome: `nsw.load_outcomes` is monkeypatched to raise in each test that runs
`main`. The dry run reads the real covariates and region files, and writes only
`reports/nsw/results/odds_region.dry.md`, which the test deletes.
"""

import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from nsw_causal import nsw
from nsw_causal.odds_region import PICK_MARKER, PickNotLoggedError

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts' / 'nsw_odds_region_run.py'
RESULTS = ROOT / 'reports' / 'nsw' / 'results'
DRY = RESULTS / 'odds_region.dry.md'


def _load_script():
  spec = importlib.util.spec_from_file_location('nsw_odds_region_run', SCRIPT)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


script = _load_script()


REAL_RAW = ROOT / 'data' / 'raw' / 'nsw'
RE78_COLUMN = 9
_REAL_LOADTXT = np.loadtxt


def _guarded_loadtxt(fname, *args, **kwargs):
  """Refuse a real raw file unless `usecols` is given and leaves out its re78 column."""
  if isinstance(fname, str | os.PathLike) and Path(fname).resolve().is_relative_to(REAL_RAW):
    usecols = kwargs.get('usecols')
    if usecols is None or RE78_COLUMN in list(usecols) or -1 in list(usecols):
      raise RuntimeError(f'a test tried to read the outcome column of {Path(fname).name}')
  return _REAL_LOADTXT(fname, *args, **kwargs)


@pytest.fixture(autouse=True)
def _block_real_raw_files(monkeypatch):
  """Replace the conftest guard: real raw files only through `usecols` without re78."""
  monkeypatch.setattr(np, 'loadtxt', _guarded_loadtxt)


def _no_loader(*args, **kwargs):
  raise AssertionError('nsw.load_outcomes was called')


@pytest.fixture
def no_loader(monkeypatch):
  monkeypatch.setattr(nsw, 'load_outcomes', _no_loader)


@pytest.fixture
def dry_file():
  """Delete the dry file, and any parquet that a wrong dry run wrote, after the test."""
  before = set(RESULTS.glob('*.parquet'))
  yield DRY
  DRY.unlink(missing_ok=True)
  for path in set(RESULTS.glob('*.parquet')) - before:
    path.unlink()


def test_dry_run_writes_no_log_row(no_loader, dry_file):
  log = ROOT / nsw.ACCESS_LOG
  before = log.read_bytes()
  parquets = sorted(RESULTS.glob('*.parquet'))
  assert script.main(['--dry-run', '--n-boot', '50']) == 0
  assert log.read_bytes() == before
  assert sorted(RESULTS.glob('*.parquet')) == parquets
  assert not list(RESULTS.glob('boot_odds_*.parquet'))
  assert not (RESULTS / 'odds_region.md').exists()
  text = dry_file.read_text()
  assert text.startswith('# DRY RUN')
  for heading in script.SECTION_HEADINGS:
    assert f'\n## {heading}\n' in text
  for region in ('R_O', 'R_O,psid', 'R_O,P', 'R_O,P,psid'):
    assert f'| {region} |' in text
  assert 'Conditions 1 and 2' in text and 'share the treated men' in text
  assert script.r21_row_date(script.committed_deviations(ROOT)) in text


def _git(root: Path, *args: str) -> None:
  subprocess.run(['git', '-C', str(root), *args], check=True, capture_output=True)


def _repo(tmp_path: Path, committed: str, working: str | None = None) -> Path:
  path = tmp_path / script.DEVIATIONS
  path.parent.mkdir(parents=True)
  path.write_text(committed)
  _git(tmp_path, 'init', '-q')
  _git(tmp_path, 'add', '.')
  _git(tmp_path, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'x')
  if working is not None:
    path.write_text(working)
  return tmp_path


def _row(ratio: float) -> str:
  return f'## After G5\n\n| 2026-12-09 | {PICK_MARKER.format(ratio=ratio)}, picked |\n'


@pytest.mark.parametrize('dry', [False, True])
def test_run_refuses_without_committed_pick(tmp_path, monkeypatch, no_loader, dry):
  monkeypatch.setattr(script, 'covariate_frame', _no_loader)
  root = _repo(tmp_path, '## After G5\n\n| 2026-12-09 | nothing |\n', _row(script.PICKED_RATIO))
  argv = ['--dry-run', '--n-boot', '5'] if dry else []
  with pytest.raises(PickNotLoggedError):
    script.main(argv, root=root)
  assert not (root / nsw.ACCESS_LOG).exists()


def test_pick_gate_passes_on_committed_row(tmp_path):
  root = _repo(tmp_path, _row(script.PICKED_RATIO))
  text = script.committed_deviations(root)
  script.require_logged_pick(text, script.PICKED_RATIO)
  assert script.r21_row_date(text) == '2026-12-09'


def test_r21_row_date_reads_the_marker_row():
  text = '## After G5\n\n| 2026-12-01 | other |\n' + _row(script.PICKED_RATIO)[13:]
  assert script.r21_row_date(text) == '2026-12-09'


def test_purpose_names_the_display_region():
  assert script.purpose('R_O') == 'After G5 R21 second region R_O'
  assert script.purpose('R_O_psid') == 'After G5 R21 second region R_O,psid'


def test_regions_and_samples():
  assert script.MAIN_REGIONS == {'R_O': 'R_O_P', 'R_O_psid': 'R_O_P_psid'}
  assert script.load_samples('R_O') == ('treated', 'control', 'cps')
  assert script.load_samples('R_O_psid') == ('treated', 'control', 'psid')
  assert (script.N_BOOT, script.SEED, script.DRY_SEED) == (2000, 20261209, 0)


def test_synthetic_outcomes_are_seeded_and_finite():
  frame = pl.DataFrame({'sample': ['treated', 'control', 'cps'] * 4})
  a, b = script.synthetic_outcomes(frame), script.synthetic_outcomes(frame)
  assert a.shape == (12,) and np.isfinite(a).all() and (a >= 0).all()
  np.testing.assert_array_equal(a, b)


def test_frozen_bias_match():
  draws = np.array([0.1, np.nan, 0.3])
  assert script.frozen_bias_match(0.2, draws, 0.2, draws)
  assert script.frozen_bias_match(0.2, draws[:2], 0.2 + 5e-11, np.array([0.1, np.nan, 9.0]))
  assert not script.frozen_bias_match(0.2, draws, 0.2 + 2e-10, draws)
  assert not script.frozen_bias_match(0.2, draws, 0.2, draws + 2e-10)
  assert not script.frozen_bias_match(0.2, draws, 0.2, np.array([0.1, 0.2, 0.3]))


def test_check_access_log_two_granted_rows():
  before = b'| head |\n'
  rows = [
    f'| t | treated, control, {s} | {script.purpose(r)} | granted | abc |\n'
    for r, s in (('R_O', 'cps'), ('R_O_psid', 'psid'))
  ]
  after = before + ''.join(rows).encode()
  assert len(script.check_access_log(before, after)) == 2
  with pytest.raises(AssertionError):
    script.check_access_log(before, before + rows[0].encode())
  with pytest.raises(AssertionError):
    script.check_access_log(b'| other |\n', after)
  refused = after.replace(b'granted', b'refused', 1)
  with pytest.raises(AssertionError):
    script.check_access_log(before, refused)


def test_picked_ratio_matches_the_build_script():
  spec = importlib.util.spec_from_file_location(
    'nsw_odds_region', SCRIPT.with_name('nsw_odds_region.py')
  )
  build = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(build)
  assert script.PICKED_RATIO == build.PICKED_RATIO


def _synthetic_loader(samples, purpose, root=ROOT):
  """Log the load as the real loader does, and return synthetic re78 for every man."""
  nsw.log_access(root, list(samples), purpose, 'granted')
  covariates = nsw.load_covariates(samples, ROOT)
  rng = np.random.default_rng(1)
  return covariates.select('sample', 'row').with_columns(
    pl.Series('re78', rng.exponential(5000.0, covariates.height))
  )


def test_real_mode_logs_two_rows_and_writes_every_output(tmp_path, monkeypatch):
  log = tmp_path / 'ACCESS_LOG.md'
  log.write_text(nsw.LOG_HEADER)
  results = tmp_path / 'results'
  results.mkdir()
  monkeypatch.setattr(nsw, 'ACCESS_LOG', log)
  monkeypatch.setattr(nsw, 'load_outcomes', _synthetic_loader)
  monkeypatch.setattr(script, 'RESULTS', results)
  monkeypatch.setattr(script, 'N_BOOT', 20)
  assert script.main([]) == 0
  rows = log.read_text()[len(nsw.LOG_HEADER) :].splitlines()
  assert len(rows) == 2
  assert [row.split('|')[3].strip() for row in rows] == [
    script.purpose('R_O'),
    script.purpose('R_O_psid'),
  ]
  assert all(row.split('|')[4].strip() == 'granted' for row in rows)
  names = sorted(path.name for path in results.glob('*.parquet'))
  assert names == sorted(
    [
      'boot_odds_R_O.parquet',
      'boot_odds_R_O_psid.parquet',
      'boot_odds_R_O_P.parquet',
      'boot_odds_R_O_P_psid.parquet',
      'boot_odds_pretrend_R_O.parquet',
      'boot_odds_pretrend_R_O_psid.parquet',
    ]
  )
  main_point = json.loads(pl.read_parquet_metadata(results / 'boot_odds_R_O.parquet')['point'])
  assert {'bench', 'b_A2', 'b_A6', 'ybar_c', 'cm_A2'} <= set(main_point)
  for name in names:
    assert 'point' in pl.read_parquet_metadata(results / name)
    assert pl.read_parquet(results / name).height == 20
  text = (results / 'odds_region.md').read_text()
  assert not text.startswith('# DRY RUN')
  headings = [line[3:] for line in text.splitlines() if line.startswith('## ')]
  assert headings == list(script.SECTION_HEADINGS)
  assert script.purpose('R_O_psid') in text
  before = log.read_bytes()
  with pytest.raises(FileExistsError):
    script.main([])
  assert log.read_bytes() == before


def test_frozen_match_yes_when_the_region_is_the_frozen_one(monkeypatch):
  monkeypatch.setitem(
    script.REGIONS,
    'R_O',
    dataclasses.replace(
      script.REGIONS['R_O'],
      region_file=script.REGIONS['R'].region_file,
      region_sha256=script.REGIONS['R'].region_sha256,
    ),
  )
  point = json.loads(pl.read_parquet_metadata(RESULTS / 'boot_new_R.parquet')['point'])
  draws = pl.read_parquet(RESULTS / script.REGIONS['R'].stored_boot).head(50)
  run = script.MainRun('R_O', None, None, point, draws, {}, None, {}, None, 0.0)
  rows = {row['region']: row for row in script.frozen_match({'R_O': run}, ROOT)}
  assert rows['R_O']['same_as_frozen'] is True and rows['R_O']['a2_match'] == 'yes'
  assert rows['R_O,psid']['a2_match'] == 'n/a: not the same region'
  assert rows['R_O,P']['a2_match'] == 'n/a: placebo region'
  shifted = script.MainRun(
    'R_O', None, None, point | {'b_A2': point['b_A2'] + 1e-9}, draws, {}, None, {}, None, 0.0
  )
  rows = {row['region']: row for row in script.frozen_match({'R_O': shifted}, ROOT)}
  assert rows['R_O']['a2_match'] == 'no'


def test_pretrend_runs_on_the_placebo_region(no_loader):
  # freeze section 4: A6's pre-trend check is on R_P, the region built without re75
  assert script.PRETREND_REGION == {'R_O': 'R_O_P', 'R_O_psid': 'R_O_P_psid'}
  frames = {name: script.covariate_frame(script.REGIONS[name], ROOT) for name in ('R_O', 'R_O_P')}
  run = script.run_main('R_O', frames, 3, True, ROOT)
  placebo = frames['R_O_P']
  expected = script.pretrend_stat(placebo)(script.bootstrap_groups(placebo))
  on_main = script.pretrend_stat(frames['R_O'])(script.bootstrap_groups(frames['R_O']))
  assert run.pretrend_point == expected
  assert run.pretrend_point != on_main
  section = script._pretrend_section(
    {'R_O': run}, {'R_O': script.bias_rows(run.point, run.draws, None)}
  )
  assert '| R_O | R_O,P |' in section and 'built without re75' in section
