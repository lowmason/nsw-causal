"""Shared fixtures. Tests use synthetic files in `tmp_path`, never `data/raw/nsw/`.

`fake_root` writes the four Dehejia file names with 3 synthetic rows each and makes
`tmp_path` a git repository on branch `main`, with the data in its first commit. Column 10
of every synthetic row is a distinct sentinel, listed in `SENTINELS`, so a test can prove
that no outcome value reached a covariate frame.
"""

import os
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from nsw_causal.nsw import SAMPLE_DTYPE

REAL_RAW_DIR = Path(__file__).resolve().parents[1] / 'data' / 'raw' / 'nsw'

# Hardcoded, not imported from nsw.FILES, so a wrong mapping in the loader cannot rewrite
# the fixture to match itself.
FILE_NAMES = {
  'treated': 'nswre74_treated.txt',
  'control': 'nswre74_control.txt',
  'cps': 'cps_controls.txt',
  'psid': 'psid_controls.txt',
}

# Columns: treat, age, educ, black, hisp, married, nodegree, re74, re75, re78.
# Ages differ by sample. Some rows have re74 == 0 with re75 != 0, others the reverse.
ROWS = {
  'treated': (
    '1 20 10 1 0 0 1 0.0 0.0 11111.0',
    '1 21 11 0 1 1 0 1500.25 0.0 22222.0',
    '1 22 12 1 0 0 1 2500.0 3500.0 33333.0',
  ),
  'control': (
    '0 30 8 1 0 1 1 0.0 0.0 44444.0',
    '0 31 9 0 0 0 1 4200.0 0.0 55555.0',
    '0 32 10 1 0 0 0 0.0 6100.5 66666.0',
  ),
  'cps': (
    # Mixed spaces, a tab and scientific notation. Line 0, re75 == 12000.
    '0 2.5e+01  12 \t1 0 0 1   0.0 1.2e+04  5000.5',
    '   0 26 13 0 0 1 0 8000.0 0.0 77777.0',
    '0 27 14 0 1 1 0 9100.0 9200.0 88888.0',
  ),
  'psid': (
    '0 40 11 1 0 1 0 0.0 0.0 99999.0',
    '0 41 12 0 0 1 1 12500.0 0.0 111110.0',
    '0 42 16 0 0 1 0 0.0 13750.0 122221.0',
  ),
}

RE78 = {sample: tuple(float(line.split()[9]) for line in lines) for sample, lines in ROWS.items()}
SENTINELS = tuple(value for values in RE78.values() for value in values)


def git(root: Path, *args: str) -> str:
  done = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True, check=True)
  return done.stdout.strip()


@pytest.fixture(autouse=True)
def _block_real_raw_files(monkeypatch):
  """Make `np.loadtxt` refuse the real raw files, so a wrong path never reads real re78."""
  real_loadtxt = np.loadtxt

  def guarded(fname, *args, **kwargs):
    if isinstance(fname, str | os.PathLike) and Path(fname).resolve().is_relative_to(REAL_RAW_DIR):
      raise RuntimeError('a test tried to read data/raw/nsw')
    return real_loadtxt(fname, *args, **kwargs)

  monkeypatch.setattr(np, 'loadtxt', guarded)


@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
  raw = tmp_path / 'data' / 'raw' / 'nsw'
  raw.mkdir(parents=True)
  for sample, lines in ROWS.items():
    (raw / FILE_NAMES[sample]).write_text('\n'.join(lines) + '\n')
  (tmp_path / 'reports' / 'nsw').mkdir(parents=True)
  git(tmp_path, 'init', '--quiet', '-b', 'main')
  git(tmp_path, 'config', 'user.name', 'Fixture')
  git(tmp_path, 'config', 'user.email', 'fixture@example.com')
  git(tmp_path, 'config', 'commit.gpgsign', 'false')
  git(tmp_path, 'add', 'data')
  git(tmp_path, 'commit', '--quiet', '-m', 'fixture data')
  return tmp_path


def synthetic_covariates(n: int, seed: int = 7) -> pl.DataFrame:
  """A loader-schema frame: about 15% NSW-like rows, the rest CPS-like. Earnings in dollars.

  `sample`, `s`, `a` and `row` are filled as the loader fills them. The simulator must ignore them.
  """
  rng = np.random.default_rng(seed)
  nsw = rng.uniform(size=n) < 0.15
  age = np.where(nsw, rng.integers(17, 41, n), rng.integers(16, 56, n)).astype(float)
  educ = np.where(nsw, rng.integers(5, 13, n), rng.integers(0, 19, n)).astype(float)
  zero74 = rng.uniform(size=n) < np.where(nsw, 0.7, 0.12)
  zero75 = rng.uniform(size=n) < np.where(nsw, 0.6, 0.10)
  earn74 = np.where(nsw, rng.lognormal(np.log(4000), 0.8, n), rng.lognormal(np.log(14_000), 0.6, n))
  earn75 = np.where(nsw, rng.lognormal(np.log(3000), 0.8, n), rng.lognormal(np.log(13_600), 0.6, n))
  re74 = np.where(zero74, 0.0, np.minimum(earn74, 25_862.0))
  re75 = np.where(zero75, 0.0, np.minimum(earn75, 25_244.0))
  sample = np.where(nsw, 'treated', 'cps')
  return pl.DataFrame(
    {
      'sample': sample,
      's': nsw.astype(np.int8),
      'a': nsw.astype(np.int8),
      'age': age,
      'educ': educ,
      'black': (rng.uniform(size=n) < np.where(nsw, 0.8, 0.07)).astype(np.int8),
      'hisp': (rng.uniform(size=n) < np.where(nsw, 0.1, 0.07)).astype(np.int8),
      'married': (rng.uniform(size=n) < np.where(nsw, 0.15, 0.7)).astype(np.int8),
      'nodegree': (educ < 12).astype(np.int8),
      're74': re74,
      're75': re75,
      'u74': zero74.astype(np.int8),
      'u75': zero75.astype(np.int8),
      'row': np.arange(n, dtype=np.uint32),
    }
  ).with_columns(pl.col('sample').cast(SAMPLE_DTYPE))


@pytest.fixture(scope='module')
def frame3000() -> pl.DataFrame:
  return synthetic_covariates(3000)
