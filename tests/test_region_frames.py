"""Task 3: the region frames, rebuilt with no outcome."""

import dataclasses
import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from nsw_causal import nsw
from nsw_causal.realdata import REGION_DIGESTS, bootstrap_groups
from nsw_causal.region_frames import (
  REGIONS,
  RegionDigestError,
  covariate_frame,
  read_lalonde_outcomes,
)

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
  """Replace the conftest guard, which covers only data/raw/nsw and refuses every read.

  Real raw files may be read here only through `usecols` that leave out re78.
  """
  monkeypatch.setattr(np, 'loadtxt', _guarded_loadtxt)


PROCESSED = nsw.REPO_ROOT / 'data/processed/nsw'
RESULTS = nsw.REPO_ROOT / 'reports/nsw/results'


@pytest.mark.parametrize('name', list(REGIONS))
def test_region_sizes_match_record(name):
  frame = covariate_frame(REGIONS[name])
  sizes = {k: v.size for k, v in bootstrap_groups(frame).items()}
  assert sizes == REGIONS[name].sizes
  assert 're78' not in frame.columns


def test_no74_regions_have_no_re74_terms():
  for name in ('R_L', 'R_N'):
    assert not {'re74', 're74_2', 'u74'} & set(REGIONS[name].phi_terms + REGIONS[name].phi_d_terms)


def test_a_wrong_digest_stops():
  with pytest.raises(RegionDigestError):
    covariate_frame(dataclasses.replace(REGIONS['R_N'], region_sha256='0' * 64))


def test_region_names_and_files():
  assert list(REGIONS) == [
    'R',
    'R_psid',
    'R_L',
    'R_N',
    'R_P',
    'R_O',
    'R_O_psid',
    'R_O_P',
    'R_O_P_psid',
  ]
  assert {n: s.name for n, s in REGIONS.items()} == {n: n for n in REGIONS}
  assert {n: s.region_file for n, s in REGIONS.items()} == {
    'R': 'region_cps.parquet',
    'R_psid': 'region_psid.parquet',
    'R_L': 'region_lalonde_cps.parquet',
    'R_N': 'region_dw_no74_cps.parquet',
    'R_P': 'region_placebo_cps.parquet',
    'R_O': 'region_odds_cps.parquet',
    'R_O_psid': 'region_odds_psid.parquet',
    'R_O_P': 'region_odds_placebo_cps.parquet',
    'R_O_P_psid': 'region_odds_placebo_psid.parquet',
  }
  assert {n: s.stored_boot for n, s in REGIONS.items()} == {
    'R': 'boot_r_cps_step6.parquet',
    'R_psid': 'boot_r_psid.parquet',
    'R_L': 'boot_r_lalonde.parquet',
    'R_N': 'boot_r_dw_no74.parquet',
    'R_P': 'placebo_boot.parquet',
    'R_O': 'boot_odds_R_O.parquet',
    'R_O_psid': 'boot_odds_R_O_psid.parquet',
    'R_O_P': 'boot_odds_R_O_P.parquet',
    'R_O_P_psid': 'boot_odds_R_O_P_psid.parquet',
  }
  assert {n: (s.nsw_source, s.comparison) for n, s in REGIONS.items()} == {
    'R': ('dw', 'cps'),
    'R_psid': ('dw', 'psid'),
    'R_L': ('lalonde', 'cps'),
    'R_N': ('dw', 'cps'),
    'R_P': ('dw', 'cps'),
    'R_O': ('dw', 'cps'),
    'R_O_psid': ('dw', 'psid'),
    'R_O_P': ('dw', 'cps'),
    'R_O_P_psid': ('dw', 'psid'),
  }


# Task 7's real run writes the stored bootstraps of the four R21 regions (Task 5's dry run writes
# none). Task 7 removes the skip of the stored-bootstrap check below (the
# `if name not in R21_REGIONS` guard) once they exist, and the check is then enabled.
R21_REGIONS = ('R_O', 'R_O_psid', 'R_O_P', 'R_O_P_psid')


@pytest.mark.parametrize('name', list(REGIONS))
def test_pinned_digest_is_the_file_and_the_record(name):
  spec = REGIONS[name]
  actual = hashlib.sha256((PROCESSED / spec.region_file).read_bytes()).hexdigest()
  assert spec.region_sha256 == actual
  if name not in R21_REGIONS:
    assert (RESULTS / spec.stored_boot).is_file()
  if spec.region_file in REGION_DIGESTS:
    assert spec.region_sha256 == REGION_DIGESTS[spec.region_file]


def test_terms_follow_the_region():
  from nsw_causal.design import CONFIG
  from nsw_causal.sampledef import NO74_PHI, NO74_PHI_D

  for name in ('R', 'R_psid', 'R_P', *R21_REGIONS):
    assert REGIONS[name].phi_terms == CONFIG.phi_terms
    assert REGIONS[name].phi_d_terms == CONFIG.phi_d_terms
  for name in ('R_L', 'R_N'):
    assert REGIONS[name].phi_terms == NO74_PHI
    assert REGIONS[name].phi_d_terms == NO74_PHI_D


@pytest.mark.parametrize('name', list(REGIONS))
def test_frame_order_columns_and_groups(name):
  frame = covariate_frame(REGIONS[name])
  assert frame.select('sample', 'row').equals(frame.select('sample', 'row').sort('sample', 'row'))
  assert frame.get_column('group').dtype == pl.Enum(['treated', 'control', 'comparison'])
  has74 = {'re74', 'u74'} <= set(frame.columns)
  assert has74 is (name not in ('R_L', 'R_N'))
  comparison = {REGIONS[name].comparison}
  groups = frame.select(pl.col('sample').cast(pl.String), pl.col('group').cast(pl.String))
  assert set(groups.filter(pl.col('group').eq('comparison')).get_column('sample')) == comparison


def test_odds_region_frames_match_sizes():
  # Plan 7, Task 4: the four R21 regions, rebuilt with no outcome, hold the built men.
  for name in R21_REGIONS:
    spec = REGIONS[name]
    frame = covariate_frame(spec)
    sizes = {k: v.size for k, v in bootstrap_groups(frame).items()}
    assert sizes == spec.sizes
    assert 're78' not in frame.columns
    assert spec.nsw_source == 'dw'


def test_lalonde_frame_uses_the_lalonde_men():
  frame = covariate_frame(REGIONS['R_L'])
  dw = covariate_frame(REGIONS['R_N'])
  assert frame.filter(pl.col('sample').eq('treated')).height == 267
  # LaLonde's rows are not Dehejia-Wahba's: the treated rows must come from the other file.
  assert frame.filter(pl.col('group').eq('treated')).get_column('row').max() >= 185
  assert dw.filter(pl.col('group').eq('treated')).get_column('row').max() < 185
  assert (
    frame.get_column('s').to_list()
    == [1] * frame.filter(pl.col('s').eq(1)).height + [0] * frame.filter(pl.col('s').eq(0)).height
  )


def _copy_raw(root, *, tamper=None):
  raw = root / 'data/raw/nsw'
  raw.mkdir(parents=True)
  for path in (nsw.REPO_ROOT / nsw.RAW_DIR).iterdir():
    shutil.copy(path, raw / path.name)
  lal = root / 'data/raw/nsw_lalonde'
  lal.mkdir(parents=True)
  for path in (nsw.REPO_ROOT / 'data/raw/nsw_lalonde').iterdir():
    shutil.copy(path, lal / path.name)
  shutil.copytree(PROCESSED, root / 'data/processed/nsw')
  if tamper:
    folder, name = tamper
    sums = root / folder / 'SHA256SUMS'
    lines = sums.read_text().splitlines()
    flipped = [
      ('0' if line[0] != '0' else '1') + line[1:] if line.endswith(name) else line for line in lines
    ]
    sums.write_text('\n'.join(flipped) + '\n')
  return root


@pytest.mark.parametrize('name', ['R', 'R_L'])
def test_untampered_copy_builds(tmp_path, name):
  root = _copy_raw(tmp_path)
  frame = covariate_frame(REGIONS[name], root=root)
  assert frame.equals(covariate_frame(REGIONS[name]))


@pytest.mark.parametrize(
  ('name', 'folder', 'file'),
  [
    ('R', 'data/raw/nsw', 'cps_controls.txt'),
    ('R', 'data/raw/nsw', 'nswre74_control.txt'),
    ('R_psid', 'data/raw/nsw', 'psid_controls.txt'),
    ('R_L', 'data/raw/nsw_lalonde', 'nsw_treated.txt'),
    ('R_L', 'data/raw/nsw', 'cps_controls.txt'),
  ],
)
def test_a_wrong_raw_digest_stops(tmp_path, name, folder, file):
  root = _copy_raw(tmp_path, tamper=(folder, file))
  with pytest.raises(ValueError, match='SHA-256'):
    covariate_frame(REGIONS[name], root=root)


def test_only_the_files_a_region_reads_are_checked(tmp_path):
  # R_N reads no LaLonde file, and R_L reads only the DW CPS file from the DW folder.
  root = _copy_raw(tmp_path, tamper=('data/raw/nsw_lalonde', 'nsw_treated.txt'))
  covariate_frame(REGIONS['R_N'], root=root)
  root = _copy_raw(tmp_path / 'b', tamper=('data/raw/nsw', 'psid_controls.txt'))
  covariate_frame(REGIONS['R'], root=root)


def test_a_frame_with_re78_is_refused(monkeypatch):
  real = nsw.load_covariates

  def with_outcome(samples, root=nsw.REPO_ROOT):
    return real(samples, root).with_columns(pl.lit(0.0).alias('re78'))

  monkeypatch.setattr(nsw, 'load_covariates', with_outcome)
  with pytest.raises(ValueError, match='re78'):
    covariate_frame(REGIONS['R'])


def test_covariate_frame_writes_no_log_row():
  log = nsw.REPO_ROOT / nsw.ACCESS_LOG
  before = log.read_bytes()
  for spec in REGIONS.values():
    covariate_frame(spec)
  assert log.read_bytes() == before


def _synthetic_lalonde(root):
  """Synthetic LaLonde files of the real shapes. The last column is 1000 * (row + 1) dollars."""
  folder = root / 'data/raw/nsw_lalonde'
  folder.mkdir(parents=True)
  sums = []
  for sample, n, treat in (('treated', 297, 1), ('control', 425, 0)):
    rows = [f'{treat} 25 10 1 0 0 1 0.0 {1000.0 * (i + 1)}' for i in range(n)]
    name = f'nsw_{sample}.txt'
    (folder / name).write_text('\n'.join(rows) + '\n')
    sums.append(f'{hashlib.sha256((folder / name).read_bytes()).hexdigest()}  {name}')
  (folder / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
  return root


def test_read_lalonde_outcomes_takes_the_last_column_in_thousands(tmp_path):
  out = read_lalonde_outcomes(_synthetic_lalonde(tmp_path))
  assert list(out) == ['treated', 'control']
  assert out['treated'].tolist() == [float(i + 1) for i in range(297)]
  assert out['control'].tolist() == [float(i + 1) for i in range(425)]


def test_read_lalonde_outcomes_checks_the_digests_and_logs_nothing(tmp_path):
  root = _synthetic_lalonde(tmp_path)
  (root / 'data/raw/nsw_lalonde/nsw_control.txt').write_text('0 25 10 1 0 0 1 0.0 5.0\n')
  with pytest.raises(ValueError, match='SHA-256'):
    read_lalonde_outcomes(root)
  assert not (root / nsw.ACCESS_LOG).exists()


def _rewrite_lalonde(root, name, text):
  """Replace one LaLonde file and keep SHA256SUMS in step, so only the content check can fail."""
  folder = root / 'data/raw/nsw_lalonde'
  (folder / name).write_text(text)
  lines = []
  for line in (folder / 'SHA256SUMS').read_text().splitlines():
    digest = hashlib.sha256((folder / line.split()[1]).read_bytes()).hexdigest()
    lines.append(f'{digest}  {line.split()[1]}')
  (folder / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')


def test_swapped_lalonde_files_are_refused(tmp_path):
  root = _copy_raw(tmp_path)
  folder = root / 'data/raw/nsw_lalonde'
  treated, control = (
    (folder / 'nsw_treated.txt').read_text(),
    (folder / 'nsw_control.txt').read_text(),
  )
  _rewrite_lalonde(root, 'nsw_treated.txt', control)
  _rewrite_lalonde(root, 'nsw_control.txt', treated)
  with pytest.raises(ValueError, match='shape|treated and the control'):
    covariate_frame(REGIONS['R_L'], root=root)


def test_a_lalonde_file_of_the_wrong_shape_is_refused(tmp_path):
  root = _copy_raw(tmp_path)
  text = (root / 'data/raw/nsw_lalonde/nsw_treated.txt').read_text()
  _rewrite_lalonde(root, 'nsw_treated.txt', '\n'.join(text.splitlines()[:-1]) + '\n')
  with pytest.raises(ValueError, match='shape'):
    covariate_frame(REGIONS['R_L'], root=root)


def test_a_lalonde_treated_file_without_treated_men_is_refused(tmp_path):
  root = _copy_raw(tmp_path)
  text = (root / 'data/raw/nsw_lalonde/nsw_treated.txt').read_text()
  rows = ['0' + line.lstrip()[1:] for line in text.splitlines()]
  assert len(rows) == 297
  _rewrite_lalonde(root, 'nsw_treated.txt', '\n'.join(rows) + '\n')
  with pytest.raises(ValueError, match='treated and the control'):
    covariate_frame(REGIONS['R_L'], root=root)


@pytest.mark.parametrize(
  ('folder', 'name', 'usecols'),
  [
    ('data/raw/nsw_lalonde', 'nsw_treated.txt', None),
    ('data/raw/nsw_lalonde', 'nsw_treated.txt', (8,)),
    ('data/raw/nsw_lalonde', 'nsw_treated.txt', (0, 8)),
    ('data/raw/nsw_lalonde', 'nsw_treated.txt', (-1,)),
    ('data/raw/nsw', 'nswre74_treated.txt', None),
    ('data/raw/nsw', 'nswre74_treated.txt', (9,)),
  ],
)
def test_the_guard_refuses_a_real_outcome_read(folder, name, usecols):
  with pytest.raises(RuntimeError, match='outcome column'):
    np.loadtxt(nsw.REPO_ROOT / folder / name, usecols=usecols, ndmin=2)


def test_the_guard_lets_a_covariate_read_through():
  values = np.loadtxt(
    nsw.REPO_ROOT / 'data/raw/nsw_lalonde/nsw_treated.txt', usecols=range(8), ndmin=2
  )
  assert values.shape == (297, 8)


def test_a_lalonde_file_with_an_extra_column_is_refused(tmp_path):
  root = _copy_raw(tmp_path)
  text = (root / 'data/raw/nsw_lalonde/nsw_treated.txt').read_text()
  _rewrite_lalonde(root, 'nsw_treated.txt', '\n'.join(f'{x} 7' for x in text.splitlines()) + '\n')
  with pytest.raises(ValueError, match='columns'):
    covariate_frame(REGIONS['R_L'], root=root)
