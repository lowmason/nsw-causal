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
  real_outputs = {RESULTS / 'odds_region.md', *RESULTS.glob('boot_odds_*.parquet')}
  real_outputs |= set(script.output_paths(ROOT))
  outputs_before = {path: path.read_bytes() if path.exists() else None for path in real_outputs}
  assert script.main(['--dry-run', '--n-boot', '50']) == 0
  assert log.read_bytes() == before
  assert sorted(RESULTS.glob('*.parquet')) == parquets
  outputs_after = {path: path.read_bytes() if path.exists() else None for path in real_outputs}
  assert outputs_after == outputs_before
  text = dry_file.read_text()
  assert text.startswith('# DRY RUN')
  for heading in script.SECTION_HEADINGS:
    assert f'\n## {heading}\n' in text
  for region in ('R_O', 'R_O,psid', 'R_O,P', 'R_O,P,psid'):
    assert f'| {region} |' in text
  assert 'Conditions 1 and 2' in text and 'share the treated men' in text
  assert script.r21_row_date(script.committed_deviations(ROOT)) in text
  # The sizes come from BART draws, so they are an estimate. Only the digests are closed form.
  assert 'The digests are *closed form*. The sizes are *estimate*.' in text
  assert 'retained group sizes (*estimate*)' in text
  assert 'The digests and the sizes are *closed form*' not in text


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


def _stored_boot(name):
  path = RESULTS / f'boot_odds_{name}.parquet'
  return json.loads(pl.read_parquet_metadata(path)['point']), pl.read_parquet(path)


def _table_rows(section):
  return [line for line in section.splitlines() if line.startswith('|')]


def test_stored_bootstraps_reproduce_odds_region_tables(no_loader, monkeypatch):
  monkeypatch.delattr(nsw, 'load_covariates')
  monkeypatch.delattr(nsw, 'log_access')
  runs, summaries, bias = {}, {}, {}
  for region, placebo in script.MAIN_REGIONS.items():
    point, draws = _stored_boot(region)
    pre_point, pre_draws = _stored_boot(f'pretrend_{region}')
    placebo_point, placebo_draws = _stored_boot(placebo)
    runs[region] = script.MainRun(
      region=region,
      frame=pl.DataFrame(),
      y=np.empty(0),
      point=point,
      draws=draws,
      pretrend_point=pre_point,
      pretrend_draws=pre_draws,
      placebo_point=placebo_point,
      placebo_draws=placebo_draws,
      seconds=0.0,
    )
    summaries[region] = script.summarize_boot(point, draws, script.SUMMARY_COLUMNS)
    pre = script.summarize_boot(pre_point, pre_draws, ['pretrend']).row(0, named=True)
    bias[region] = script.bias_rows(point, draws, (pre['lo90'], pre['hi90']))

  # Compare the printed precision and all labels, independently of the surrounding prose.
  report = (RESULTS / 'odds_region.md').read_text()
  saved = {part.splitlines()[0]: _table_rows(part) for part in report.split('\n## ')[1:]}
  for section in (
    script._estimates_section(summaries),
    script._readings_section(runs, bias),
    script._bracketing_section(runs),
    script._pretrend_section(runs, bias),
    script._placebo_section(runs),
  ):
    heading = section.splitlines()[0].removeprefix('## ')
    assert _table_rows(section) == saved[heading], heading


def _reps_and_draws(ybar_shift: float = 0.0, failed: tuple[int, ...] = (1,)):
  """Four replicates, replicate 1 failed, with step-3 draws that the refits reproduce."""
  odds = [np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 1.0]), np.array([1.0, 1.0, 4.0])]
  y = [np.array([0.0, 1.0, 5.0]), np.array([2.0, 0.0, 3.0]), np.array([4.0, 4.0, 1.0])]
  ybar_t = np.array([1.5, 2.5, 3.5])
  reps = script.MsmReplicates(odds=odds, y=y, ybar_t=ybar_t, failed=failed)
  cm = [script.msm_bounds(o, y_k, 1.0)[0] for o, y_k in zip(odds, y, strict=True)]
  keep = [r for r in range(4) if r not in failed]
  draws = pl.DataFrame(
    {
      'rep': list(range(4)),
      'fail_A2': [float(r in failed) for r in range(4)],
      'ybar_t': [ybar_t[keep.index(r)] + ybar_shift if r in keep else np.nan for r in range(4)],
      'cm_A2': [cm[keep.index(r)] if r in keep else np.nan for r in range(4)],
    }
  )
  return reps, draws


def test_reproduction_checks_pass_on_matching_draws():
  reps, draws = _reps_and_draws()
  details = script.reproduction_checks(reps, draws)
  assert len(details) == 2 and 'same indices: True' in details[0]


def test_reproduction_checks_refuse_other_kept_replicates():
  reps, draws = _reps_and_draws()
  with pytest.raises(AssertionError, match='assert 1'):
    script.reproduction_checks(reps, draws.with_columns(fail_A2=pl.lit(0.0)))


def test_reproduction_checks_refuse_a_treated_mean_gap_above_the_limit():
  reps, draws = _reps_and_draws(ybar_shift=2e-10)
  with pytest.raises(AssertionError, match='assert 2'):
    script.reproduction_checks(reps, draws)
  reps, draws = _reps_and_draws(ybar_shift=5e-11)
  assert script.reproduction_checks(reps, draws)


@pytest.fixture(scope='module')
def small_run():
  frames = {name: script.covariate_frame(script.REGIONS[name], ROOT) for name in ('R_O', 'R_O_P')}
  return script.run_main('R_O', frames, 10, True, ROOT)


def _stub_bound(monkeypatch, bound):
  calls = []
  monkeypatch.setattr(script, 'lower_bound', lambda *args: bound)
  monkeypatch.setattr(
    script,
    'fine_grid_check',
    lambda odds, y_c, ybar_c, reps, ybar_c_reps, to, points: (
      calls.append((to, points)) or (True, None)
    ),
  )
  return calls


def test_run_sensitivity_checks_the_grid_up_to_the_bound_less_the_tolerance(small_run, monkeypatch):
  calls = _stub_bound(monkeypatch, 1.5)
  sens = script.run_sensitivity(small_run, 10)
  assert calls == [(pytest.approx(1.5 - script.TOL), script.FINE_GRID_POINTS)]
  assert sens.fine == (True, None) and sens.bound == 1.5
  assert sens.n_kept + sens.n_failed == 10 and len(sens.checks) == 2


def test_run_sensitivity_has_no_grid_to_check_when_the_bound_is_one(small_run, monkeypatch):
  calls = _stub_bound(monkeypatch, 1.0)
  sens = script.run_sensitivity(small_run, 10)
  assert calls == [] and sens.fine is None


def test_run_sensitivity_checks_up_to_the_cap_when_the_bound_is_above_it(small_run, monkeypatch):
  calls = _stub_bound(monkeypatch, None)
  script.run_sensitivity(small_run, 10)
  assert calls == [(script.CAP, script.FINE_GRID_POINTS)]


def _sensitivity(support, bound, fine, fine_to=None):
  return script.Sensitivity(
    'R_O', support, 9, 1, 1.25, 1.5, bound, fine, fine_to, ['one', 'two'], 0.0
  )


def _support(treated_age: int):
  frame = pl.DataFrame(
    {
      'group': ['treated', 'treated', 'comparison', 'comparison'],
      **{c: [0, 1, 0, 1] for c in script.BINARY},
      'age': [treated_age, 30, 20, 40],
      'educ': [10, 10, 9, 12],
      're74': [0.0, 1.0, 0.0, 2.0],
      're75': [0.0, 1.0, 0.0, 2.0],
    }
  )
  return script.support_inclusion(frame)


def _section(sens):
  run = script.MainRun('R_O', None, None, {}, None, {}, None, {}, None, 0.0, sens)
  return script._sensitivity_section({'R_O': run})


def test_sensitivity_section_says_plainly_that_a_bound_of_one_detects_nothing():
  text = _section(_sensitivity(_support(25), 1.0, None))
  assert 'The trial cannot detect confounding at this sample size' in text
  assert 'also absorbs misspecification of the logistic odds model' in text
  assert 'a Λ* near 1 means fragile to any departure, not to confounding alone' in text
  assert 'support inclusion holds' in text and '| R_O | 9 | 1 | 1.2500 | 1.5000 | 1.0000 |' in text


def test_sensitivity_section_reports_the_fine_grid_and_a_support_failure():
  held = _section(_sensitivity(_support(25), 1.8, (True, None), 1.799))
  assert 'the test rejects every one' in held and 'up to, not including, 1.7990' in held
  broken = _section(_sensitivity(_support(15), 1.8, (False, 1.3), 1.799))
  assert 'does not reject Λ = 1.3000' in broken
  assert 'support inclusion fails' in broken and '`age`' in broken


def test_run_sensitivity_wires_the_inputs(small_run, monkeypatch):
  taken = []
  monkeypatch.setattr(script, 'lower_bound', lambda *args: taken.append(args) or 1.0)
  sens = script.run_sensitivity(small_run, 10)
  odds, y_c, ybar_c, reps, ybar_c_reps, alpha, tol, cap = taken[0]
  groups = script.bootstrap_groups(small_run.frame)
  kept = small_run.draws.filter(pl.col('fail_A2').eq(0)).sort('rep')
  assert ybar_c == small_run.point['ybar_c']
  np.testing.assert_array_equal(y_c, small_run.y[groups['comparison']])
  np.testing.assert_array_equal(ybar_c_reps, kept.get_column('ybar_c').to_numpy())
  np.testing.assert_array_equal(reps.ybar_t, kept.get_column('ybar_t').to_numpy())
  assert (alpha, tol, cap) == (0.05, 1e-3, 96.0)
  assert sens.lam_b == script.lambda_b(odds, y_c, ybar_c, tol, cap)
  assert sens.lam_star == script.lambda_star(reps, alpha, tol, cap)
