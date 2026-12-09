"""The five regions' covariate frames, rebuilt with no outcome (plan 5, Task 3).

Each frame is the retained men of one region, in `realdata.retained_frame` order, built from
the same covariate columns as the notebook that wrote the region file. A frame never holds
`re78`. `read_lalonde_outcomes` is the one function here that reads an outcome column. It
writes no log row: its caller does.

Earnings in the frames stay in dollars, as `nsw.load_covariates` returns them.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from nsw_causal import nsw
from nsw_causal.design import CONFIG
from nsw_causal.realdata import (
  REGION_DIGESTS,
  RegionDigestError,
  load_region,
  retained_frame,
)
from nsw_causal.sampledef import NO74_PHI, NO74_PHI_D

__all__ = [
  'REGIONS',
  'RegionDigestError',
  'RegionSpec',
  'covariate_frame',
  'read_lalonde_outcomes',
]

RAW_LALONDE = Path('data/raw/nsw_lalonde')
PROCESSED = Path('data/processed/nsw')
LALONDE_FILES = {'treated': 'nsw_treated.txt', 'control': 'nsw_control.txt'}
LALONDE_COLUMNS = ('treat', 'age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're75', 're78')
LALONDE_ROWS = {'treated': 297, 'control': 425}
EARNINGS_SCALE = 1000.0
# The columns of nsw_10_lalonde.py and nsw_11_dw_no74.py `FRAME_COLUMNS`: no re74, no u74.
NO74_FRAME_COLUMNS = (
  'sample',
  's',
  'a',
  'age',
  'educ',
  'black',
  'hisp',
  'married',
  'nodegree',
  're75',
  'u75',
  'row',
)


@dataclass(frozen=True)
class RegionSpec:
  name: str
  region_file: str
  region_sha256: str
  nsw_source: str  # 'dw' or 'lalonde'
  comparison: str  # 'cps' or 'psid'
  phi_terms: tuple[str, ...]
  phi_d_terms: tuple[str, ...]
  stored_boot: str  # file name in reports/nsw/results/
  sizes: dict[str, int]  # treated / control / comparison, as `bootstrap_groups` counts them


REGIONS: dict[str, RegionSpec] = {
  'R': RegionSpec(
    name='R',
    region_file='region_cps.parquet',
    region_sha256=REGION_DIGESTS['region_cps.parquet'],
    nsw_source='dw',
    comparison='cps',
    phi_terms=CONFIG.phi_terms,
    phi_d_terms=CONFIG.phi_d_terms,
    stored_boot='boot_r_cps_step6.parquet',
    sizes={'treated': 154, 'control': 204, 'comparison': 3979},
  ),
  'R_psid': RegionSpec(
    name='R_psid',
    region_file='region_psid.parquet',
    region_sha256='cfb70c1b6f93af014ce5698d50413c26ffc8c69beda360761eeef00f58f086be',
    nsw_source='dw',
    comparison='psid',
    phi_terms=CONFIG.phi_terms,
    phi_d_terms=CONFIG.phi_d_terms,
    stored_boot='boot_r_psid.parquet',
    sizes={'treated': 64, 'control': 69, 'comparison': 857},
  ),
  'R_L': RegionSpec(
    name='R_L',
    region_file='region_lalonde_cps.parquet',
    region_sha256='1db7de9ecd52c8963a84cfd1e00b87a83c2e4b77f30ed60348f1a8f53f095911',
    nsw_source='lalonde',
    comparison='cps',
    phi_terms=NO74_PHI,
    phi_d_terms=NO74_PHI_D,
    stored_boot='boot_r_lalonde.parquet',
    sizes={'treated': 267, 'control': 378, 'comparison': 7951},
  ),
  'R_N': RegionSpec(
    name='R_N',
    region_file='region_dw_no74_cps.parquet',
    region_sha256='f1b9b9b23101a4cf098ec48ca6d115e6f54d9d8f2ce7e014f9a48cf6bec38e58',
    nsw_source='dw',
    comparison='cps',
    phi_terms=NO74_PHI,
    phi_d_terms=NO74_PHI_D,
    stored_boot='boot_r_dw_no74.parquet',
    sizes={'treated': 161, 'control': 217, 'comparison': 5230},
  ),
  'R_P': RegionSpec(
    name='R_P',
    region_file='region_placebo_cps.parquet',
    region_sha256=REGION_DIGESTS['region_placebo_cps.parquet'],
    nsw_source='dw',
    comparison='cps',
    phi_terms=CONFIG.phi_terms,
    phi_d_terms=CONFIG.phi_d_terms,
    stored_boot='placebo_boot.parquet',
    sizes={'treated': 154, 'control': 207, 'comparison': 6547},
  ),
  # R21 (plan 7, Task 4): the four regions at Lowell's cut on the odds scale.
  'R_O': RegionSpec(
    name='R_O',
    region_file='region_odds_cps.parquet',
    region_sha256='c4b3fd613b0938277427201945b86ee0d4ea64071554cb2a0a7be09c21f6a4b8',
    nsw_source='dw',
    comparison='cps',
    phi_terms=CONFIG.phi_terms,
    phi_d_terms=CONFIG.phi_d_terms,
    stored_boot='boot_odds_R_O.parquet',
    sizes={'treated': 110, 'control': 133, 'comparison': 3979},
  ),
  'R_O_psid': RegionSpec(
    name='R_O_psid',
    region_file='region_odds_psid.parquet',
    region_sha256='59331f4bd14ebd8575c243392e19f8b894143c25faec52071239af1fc8d2c4bc',
    nsw_source='dw',
    comparison='psid',
    phi_terms=CONFIG.phi_terms,
    phi_d_terms=CONFIG.phi_d_terms,
    stored_boot='boot_odds_R_O_psid.parquet',
    sizes={'treated': 104, 'control': 121, 'comparison': 857},
  ),
  'R_O_P': RegionSpec(
    name='R_O_P',
    region_file='region_odds_placebo_cps.parquet',
    region_sha256='6f1c4e8de07c26bf75929841e8740a25ec0a41b4f8f8e837dde4392a71ddb39f',
    nsw_source='dw',
    comparison='cps',
    phi_terms=CONFIG.phi_terms,
    phi_d_terms=CONFIG.phi_d_terms,
    stored_boot='boot_odds_R_O_P.parquet',
    sizes={'treated': 109, 'control': 134, 'comparison': 6547},
  ),
  'R_O_P_psid': RegionSpec(
    name='R_O_P_psid',
    region_file='region_odds_placebo_psid.parquet',
    region_sha256='ae96c60084945b581a0db599dc0788ebc50bf02feca7d469122ce61337a4d3bd',
    nsw_source='dw',
    comparison='psid',
    phi_terms=CONFIG.phi_terms,
    phi_d_terms=CONFIG.phi_d_terms,
    stored_boot='boot_odds_R_O_P_psid.parquet',
    sizes={'treated': 106, 'control': 127, 'comparison': 1051},
  ),
}


def _check_raw(folder: Path, names: list[str]) -> None:
  """Raise `ValueError` unless each file in `folder` has the SHA-256 its `SHA256SUMS` lists."""
  sums = dict(
    reversed(line.split()) for line in (folder / 'SHA256SUMS').read_text().splitlines() if line
  )
  for name in names:
    actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    if actual != sums[name]:
      raise ValueError(f'{folder / name} has SHA-256 {actual}; SHA256SUMS lists {sums[name]}')


def _check_lalonde_width(path: Path) -> None:
  """Raise `ValueError` unless the first data line has one token for each LaLonde column.

  The tokens are counted as text. No field is converted to a number.
  """
  with path.open() as lines:
    first = next((line.split() for line in lines if line.strip()), [])
  if len(first) != len(LALONDE_COLUMNS):
    raise ValueError(f'{path} has shape (?, {len(first)}), not {len(LALONDE_COLUMNS)} columns')


def _read_lalonde_raw(root: Path, sample: str, *, outcome: bool = False) -> np.ndarray:
  """The covariate columns, or with `outcome` only the last column (re78), as a 1-D array.

  The covariate read passes `usecols` that leave out the last column, so re78 is never parsed.
  """
  path = root / RAW_LALONDE / LALONDE_FILES[sample]
  _check_lalonde_width(path)
  last = len(LALONDE_COLUMNS) - 1
  usecols = (last,) if outcome else range(last)
  values = np.loadtxt(path, usecols=usecols, ndmin=2)
  if values.shape[0] != LALONDE_ROWS[sample]:
    raise ValueError(
      f'LaLonde {sample} file has shape {values.shape}, not {LALONDE_ROWS[sample]} rows'
    )
  return values[:, 0] if outcome else values


def _lalonde_covariates(sample: str, values: np.ndarray) -> pl.DataFrame:
  """As `notebooks/nsw_10_lalonde.py` `lalonde_covariates`: no re74, no u74, and no re78."""
  body = pl.DataFrame(values, schema=list(LALONDE_COLUMNS[:-1]), orient='row')
  return body.select(
    pl.lit(sample, dtype=nsw.SAMPLE_DTYPE).alias('sample'),
    pl.lit(1, dtype=pl.Int8).alias('s'),
    pl.col('treat').cast(pl.Int8).alias('a'),
    pl.col('age', 'educ'),
    pl.col('black', 'hisp', 'married', 'nodegree').cast(pl.Int8),
    pl.col('re75'),
    pl.col('re75').eq(0).cast(pl.Int8).alias('u75'),
    pl.int_range(pl.len(), dtype=pl.UInt32).alias('row'),
  )


def _all_covariates(spec: RegionSpec, root: Path) -> pl.DataFrame:
  """The covariates of every man in the region's three source files."""
  if spec.nsw_source == 'lalonde':
    _check_raw(root / RAW_LALONDE, list(LALONDE_FILES.values()))
    _check_raw(root / nsw.RAW_DIR, [nsw.FILES[spec.comparison]])
    raw = {sample: _read_lalonde_raw(root, sample) for sample in LALONDE_FILES}
    if not (raw['treated'][:, 0] == 1).all() or not (raw['control'][:, 0] == 0).all():
      raise ValueError('the LaLonde files do not hold the treated and the control men')
    return pl.concat(
      [
        _lalonde_covariates('treated', raw['treated']),
        _lalonde_covariates('control', raw['control']),
        nsw.load_covariates((spec.comparison,), root).select(NO74_FRAME_COLUMNS),
      ]
    ).sort('sample', 'row')
  samples = ('treated', 'control', spec.comparison)
  _check_raw(root / nsw.RAW_DIR, [nsw.FILES[sample] for sample in samples])
  covariates = nsw.load_covariates(samples, root)
  if spec.phi_terms == NO74_PHI:
    covariates = covariates.select(NO74_FRAME_COLUMNS)
  return covariates


def covariate_frame(spec: RegionSpec, root: Path = nsw.REPO_ROOT) -> pl.DataFrame:
  """The retained men of `spec`, in `realdata.retained_frame` order, with no outcome column.

  Checks the raw files it reads against their `SHA256SUMS` (`ValueError`) and the region file
  against `spec.region_sha256` (`RegionDigestError`). Raises `ValueError` when the frame has a
  `re78` column. Reads no outcome, so it writes no `ACCESS_LOG.md` row.
  """
  covariates = _all_covariates(spec, root)
  if 're78' in covariates.columns:
    raise ValueError('the covariates hold re78; a region frame carries no outcome')
  region = load_region(root / PROCESSED / spec.region_file, spec.region_sha256)
  frame = retained_frame(covariates, region)
  if 're78' in frame.columns:
    raise ValueError('the frame holds re78; a region frame carries no outcome')
  return frame


def read_lalonde_outcomes(root: Path = nsw.REPO_ROOT) -> dict[str, np.ndarray]:
  """`re78 / 1000` of LaLonde's `treated` and `control` men, in file order.

  The only function in this module that reads an outcome. It checks the files' digests and
  writes no `ACCESS_LOG.md` row: the caller logs the load.
  """
  _check_raw(root / RAW_LALONDE, list(LALONDE_FILES.values()))
  return {
    sample: _read_lalonde_raw(root, sample, outcome=True) / EARNINGS_SCALE
    for sample in LALONDE_FILES
  }
