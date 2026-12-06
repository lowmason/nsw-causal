"""Outcome-withholding loader for the four Dehejia NSW files (spec §6.4, §8.3).

`load_covariates` reads columns 1 to 9 and never parses column 10 (`re78`).
`load_outcomes` is the only route to `re78`, behind two locks:

- the freeze lock opens when `reports/nsw/DESIGN_FREEZE.md` exists;
- the control lock also needs `reports/nsw/BLINDED_STATEMENT.md` committed on `main`.

Every `load_outcomes` call appends a line to `reports/nsw/ACCESS_LOG.md`, refusals included.
The lock is an honor system: the raw files stay readable.
"""

import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl

SAMPLES: tuple[str, ...] = ('treated', 'control', 'cps', 'psid')
FILES: dict[str, str] = {
  'treated': 'nswre74_treated.txt',
  'control': 'nswre74_control.txt',
  'cps': 'cps_controls.txt',
  'psid': 'psid_controls.txt',
}
NSW_SAMPLES = ('treated', 'control')
SAMPLE_DTYPE = pl.Enum(SAMPLES)

RAW_DIR = Path('data/raw/nsw')
FREEZE_FILE = Path('reports/nsw/DESIGN_FREEZE.md')
BLINDED_STATEMENT = 'reports/nsw/BLINDED_STATEMENT.md'
ACCESS_LOG = Path('reports/nsw/ACCESS_LOG.md')

# The first nine columns of each raw file. Column 10 is re78.
RAW_COLUMNS = ('treat', 'age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 're75')
RE78_COLUMN = 9

LOG_HEADER = '| time | samples | purpose | status | head |\n|---|---|---|---|---|\n'


class BlindingError(RuntimeError):
  """A lock withholds the requested `re78` values."""


def _find_repo_root(start: Path) -> Path:
  for directory in start.resolve().parents:
    if (directory / 'pyproject.toml').is_file():
      return directory
  raise FileNotFoundError(f'no pyproject.toml above {start}')


REPO_ROOT = _find_repo_root(Path(__file__))


def _requested(samples: Sequence[str]) -> tuple[str, ...]:
  """Return the requested samples in `SAMPLES` order, without repeats."""
  if isinstance(samples, str):
    raise ValueError(f'samples must be a sequence of names, not the string {samples!r}')
  unknown = sorted(set(samples).difference(SAMPLES))
  if unknown:
    raise ValueError(f'unknown samples {unknown}; expected names from {SAMPLES}')
  if not samples:
    raise ValueError('no samples requested')
  return tuple(sample for sample in SAMPLES if sample in samples)


def _raw_path(root: Path, sample: str) -> Path:
  return root / RAW_DIR / FILES[sample]


def _read_covariates(root: Path, sample: str) -> pl.DataFrame:
  values = np.loadtxt(_raw_path(root, sample), usecols=range(len(RAW_COLUMNS)), ndmin=2)
  return pl.DataFrame(values, schema=list(RAW_COLUMNS), orient='row').select(
    pl.lit(sample, dtype=SAMPLE_DTYPE).alias('sample'),
    pl.lit(int(sample in NSW_SAMPLES), dtype=pl.Int8).alias('s'),
    pl.col('treat').cast(pl.Int8).alias('a'),
    pl.col('age', 'educ'),
    pl.col('black', 'hisp', 'married', 'nodegree').cast(pl.Int8),
    pl.col('re74', 're75'),
    pl.col('re74').eq(0).cast(pl.Int8).alias('u74'),
    pl.col('re75').eq(0).cast(pl.Int8).alias('u75'),
    pl.int_range(pl.len(), dtype=pl.UInt32).alias('row'),
  )


def _read_outcomes(root: Path, sample: str) -> pl.DataFrame:
  values = np.loadtxt(_raw_path(root, sample), usecols=(RE78_COLUMN,), ndmin=1)
  return pl.DataFrame({'re78': values}).select(
    pl.lit(sample, dtype=SAMPLE_DTYPE).alias('sample'),
    pl.int_range(pl.len(), dtype=pl.UInt32).alias('row'),
    pl.col('re78'),
  )


def load_covariates(samples: Sequence[str], root: Path = REPO_ROOT) -> pl.DataFrame:
  """Covariates in the shared frame schema, sorted by `sample` (in `SAMPLES` order), `row`.

  Earnings stay in dollars. `u74` and `u75` are 1 when that year's earnings are zero.
  `row` is the 0-based line number in the sample's file.
  """
  frames = [_read_covariates(root, sample) for sample in _requested(samples)]
  return pl.concat(frames).sort('sample', 'row')


def _git(root: Path, *args: str) -> str | None:
  """Run git in `root`. Return its stripped stdout, or None when git fails or is missing."""
  try:
    done = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
  except OSError:
    return None
  return done.stdout.strip() if done.returncode == 0 else None


def freeze_lock_open(root: Path) -> bool:
  return (root / FREEZE_FILE).is_file()


def control_lock_open(root: Path) -> bool:
  if not freeze_lock_open(root):
    return False
  # The full ref: a bare `main:` would resolve a tag named main before the branch.
  return _git(root, 'cat-file', '-e', f'refs/heads/main:{BLINDED_STATEMENT}') is not None


def _log_cell(text: str) -> str:
  """Keep a log entry on one line and inside its table cell."""
  return ' '.join(text.split()).replace('|', '\\|')


def log_access(
  root: Path, samples: Sequence[str], purpose: str, status: Literal['granted', 'refused']
) -> None:
  """Append one row to `reports/nsw/ACCESS_LOG.md`. Write the header row on first use."""
  if status not in ('granted', 'refused'):
    raise ValueError(f"status must be 'granted' or 'refused', not {status!r}")
  head = _git(root, 'rev-parse', '--short', 'HEAD') or 'no-git'
  time = datetime.now(UTC).isoformat(timespec='seconds')
  row = (time, _log_cell(', '.join(samples)), _log_cell(purpose), status, head)
  path = root / ACCESS_LOG
  path.parent.mkdir(parents=True, exist_ok=True)
  is_new = not path.exists()
  with path.open('a', encoding='utf-8') as log:
    if is_new:
      log.write(LOG_HEADER)
    log.write('| ' + ' | '.join(row) + ' |\n')


def _refusal(root: Path, samples: tuple[str, ...]) -> str | None:
  if not freeze_lock_open(root):
    return f're78 is withheld until {FREEZE_FILE} exists'
  if 'control' in samples and not control_lock_open(root):
    return f'control re78 is withheld until {BLINDED_STATEMENT} is committed on main'
  return None


def load_outcomes(samples: Sequence[str], purpose: str, root: Path = REPO_ROOT) -> pl.DataFrame:
  """`re78` with columns `sample, row, re78`, sorted like `load_covariates`.

  Raise `BlindingError` unless the locks pass. Log every call, refusals included, before
  any outcome is read. A malformed sample list is logged as refused and raises `ValueError`.
  """
  try:
    requested = _requested(samples)
  except ValueError:
    log_access(root, [samples] if isinstance(samples, str) else list(samples), purpose, 'refused')
    raise
  refusal = _refusal(root, requested)
  log_access(root, requested, purpose, 'refused' if refusal else 'granted')
  if refusal:
    raise BlindingError(refusal)
  frames = [_read_outcomes(root, sample) for sample in requested]
  return pl.concat(frames).sort('sample', 'row')
