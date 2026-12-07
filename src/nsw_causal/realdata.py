"""Real-data helpers for gates G4 and G5 (spec §8.3 steps 2 to 6; freeze §3.5, §4, §5.4, §6.2).

- `load_region` reads a frozen region file only when its SHA-256 is the freeze §5.4 digest.
- `retained_frame` and `bootstrap_groups` give the retained men and the three bootstrap groups
  `'treated'`, `'control'` and `'comparison'`, the same in every step (freeze §6.2).
- `outcomes_thousands` is the only route to `re78` in this plan. It refuses `control` unless
  `allow_control=True`, before the loader is called, so a refusal leaves no log row.
- `arm_stat`, `placebo_stat` and `pretrend_stat` return the per-replicate statistics for
  `bootstrap.stratified_bootstrap`. The point value is the statistic called on the full groups.
  `arm_stat` reads the controls' outcomes only with `with_benchmark=True` (step 6).

Outcomes enter in $1,000s, as the basis does (spec §7.2).
"""

import hashlib
import io
import math
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import polars as pl

import nsw_causal.arms as arm_module
from nsw_causal import nsw
from nsw_causal.basis import phi
from nsw_causal.bootstrap import percentile_ci
from nsw_causal.design import CONFIG
from nsw_causal.simrun import ARM_FAILURES
from nsw_causal.trim import MembershipFit, Region

REPO_ROOT = nsw.REPO_ROOT
EARNINGS_SCALE = 1000.0

# Freeze §5.4, copied verbatim.
REGION_DIGESTS: dict[str, str] = {
  'region_cps.parquet': 'ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8',
  'region_placebo_cps.parquet': '481b4b574d786c77e30b35e164ee7a34abc208db02e7df64af1ddeb96044f2d1',
}
REGION_COLUMNS = ('sample', 'row', 'kept', 'reason')

GROUPS = ('treated', 'control', 'comparison')
GROUP_DTYPE = pl.Enum(GROUPS)
GROUP_OF = {'treated': 'treated', 'control': 'control', 'cps': 'comparison', 'psid': 'comparison'}
COMPARISON_SAMPLES = ('cps', 'psid')

ARMS_BOOT = ('A0', 'A1', 'A2', 'A3', 'A4', 'A6')
PRETREND_TERMS = ('age', 'age2', 'educ', 'educ2', 'black', 'hisp', 'married', 'nodegree')

SUMMARY_SCHEMA: dict[str, pl.DataType] = {
  'column': pl.String,
  'point': pl.Float64,
  'lo90': pl.Float64,
  'hi90': pl.Float64,
  'lo95': pl.Float64,
  'hi95': pl.Float64,
  'n_failed': pl.Int64,
  'boot_sd': pl.Float64,
}

Stat = Callable[[dict[str, np.ndarray]], dict[str, float]]


class RegionDigestError(ValueError):
  """A region file's SHA-256 is not the digest the freeze pins."""


def load_region(path: Path, expected_sha256: str) -> pl.DataFrame:
  """The region file's columns `sample, row, kept, reason`, after a digest check.

  The bytes are hashed and parsed from one read. Raises `RegionDigestError`, naming both
  digests, when the SHA-256 differs from `expected_sha256`.
  """
  data = Path(path).read_bytes()
  actual = hashlib.sha256(data).hexdigest()
  if actual != expected_sha256:
    raise RegionDigestError(f'{path} has SHA-256 {actual}; the freeze pins {expected_sha256}')
  return pl.read_parquet(io.BytesIO(data)).select(REGION_COLUMNS)


def _keys() -> list[pl.Expr]:
  """`sample` and `row` in the loader's dtypes, so joins match whatever the source wrote."""
  return [pl.col('sample').cast(nsw.SAMPLE_DTYPE), pl.col('row').cast(pl.UInt32)]


def retained_frame(covariates: pl.DataFrame, region: pl.DataFrame) -> pl.DataFrame:
  """The covariates of the kept men, sorted by `sample, row`, plus `group`.

  `group` is an Enum of `GROUPS`: `cps` and `psid` men map to `'comparison'`. Raises
  `ValueError` when a kept man has no covariate row, or more than one.
  """
  kept = region.filter(pl.col('kept')).select(_keys())
  out = covariates.with_columns(_keys()).join(kept, on=('sample', 'row'), how='inner')
  if out.height != kept.height:
    raise ValueError(
      f'{kept.height} men are kept in the region, but {out.height} covariate rows match them'
    )
  group = pl.col('sample').cast(pl.String).replace_strict(GROUP_OF, return_dtype=GROUP_DTYPE)
  return out.sort('sample', 'row').with_columns(group.alias('group'))


def bootstrap_groups(frame: pl.DataFrame) -> dict[str, np.ndarray]:
  """The positions in `frame` of each group, ascending, as int64, under exactly `GROUPS`' keys.

  Raises `ValueError` when a group is empty: a missing key would change every draw.
  """
  group = frame.get_column('group').cast(pl.String)
  groups = {}
  for key in GROUPS:
    positions = np.flatnonzero(group.eq(key).to_numpy()).astype(np.int64)
    if positions.size == 0:
      raise ValueError(f'no retained man in group {key!r}')
    groups[key] = positions
  return groups


def outcomes_thousands(
  samples: Sequence[str], purpose: str, *, allow_control: bool = False, root: Path = REPO_ROOT
) -> pl.DataFrame:
  """`re78 / 1000` as `sample, row, y`, through `nsw.load_outcomes` (which logs the access).

  Without `allow_control`, raises `ValueError` before the loader runs when `samples` lists
  `control` or `purpose` names the controls, so no log row is written.
  """
  if not allow_control:
    if 'control' in samples:
      raise ValueError('control outcomes stay locked until spec §8.3 step 6 (allow_control)')
    if 'control' in purpose.lower():
      raise ValueError(f'the purpose {purpose!r} names the controls; reword it')
  return nsw.load_outcomes(samples, purpose, root=root).select(
    'sample', 'row', pl.col('re78').truediv(EARNINGS_SCALE).alias('y')
  )


def outcome_vector(frame: pl.DataFrame, outcomes: pl.DataFrame) -> np.ndarray:
  """`outcomes['y']` aligned to the rows of `frame`, NaN where `outcomes` has no row.

  Raises `ValueError` when `outcomes` holds a `(sample, row)` more than once.
  """
  right = outcomes.select(*_keys(), pl.col('y').cast(pl.Float64))
  if right.select('sample', 'row').is_duplicated().any():
    raise ValueError('outcomes must hold each (sample, row) once')
  joined = (
    frame.select(_keys())
    .with_row_index('position')
    .join(right, on=('sample', 'row'), how='left')
    .sort('position')
  )
  return joined.get_column('y').fill_null(math.nan).to_numpy().astype(np.float64)


def _fingerprint(draw: dict[str, np.ndarray]) -> float:
  """crc32 of the drawn indices, concatenated in sorted key order as int64 bytes.

  Sorted order is ('comparison', 'control', 'treated'), the order `stratified_bootstrap` draws.
  """
  data = b''.join(np.asarray(draw[key], dtype=np.int64).tobytes() for key in sorted(draw))
  return float(zlib.crc32(data))


def _unpack(draw: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  return tuple(np.asarray(draw[key]) for key in GROUPS)


def _fit_arm(
  arm: str,
  frame: pl.DataFrame,
  basis: np.ndarray,
  basis_d: np.ndarray,
  t: np.ndarray,
  k: np.ndarray,
  y_k: np.ndarray,
  dy_k: np.ndarray,
) -> arm_module.ArmFit:
  """Fit one arm on the treated rows `t` and comparison rows `k`. Looked up at call time."""
  match arm:
    case 'A0':
      return arm_module.a0_unweighted(y_k)
    case 'A1':
      return arm_module.a1_linear(basis[t], basis[k], y_k)
    case 'A2':
      return arm_module.a2_odds(basis[t], basis[k], y_k)
    case 'A3':
      return arm_module.a3_calibration(frame[t], frame[k], y_k, CONFIG.phi_terms)
    case 'A4':
      return arm_module.a4_augmented(basis[t], basis[k], y_k)
    case 'A6':
      return arm_module.a6_cdid(basis_d[t], basis_d[k], dy_k)
  raise ValueError(f'unknown arm {arm!r}')


def _check_outcomes(y: np.ndarray, frame: pl.DataFrame, keys: Sequence[str]) -> None:
  groups = bootstrap_groups(frame)
  for key in keys:
    if not np.isfinite(y[groups[key]]).all():
      raise ValueError(f'y is missing or not finite for some {key} men')


def arm_stat(
  frame: pl.DataFrame,
  y: np.ndarray,
  arms: Sequence[str] = ARMS_BOOT,
  *,
  with_benchmark: bool = False,
) -> Stat:
  """The step-3 statistic, and with `with_benchmark` the step-6 statistic, for one replicate.

  `frame` is a `retained_frame` and `y` its outcomes in $1,000s (`outcome_vector`). Per
  replicate the statistic returns `fingerprint` (`_fingerprint`), `ybar_t`, `ybar_t_dy` (the
  treated mean of DeltaY = y - re75 / 1000), and per arm `cm_<arm>`, `att_<arm>` and
  `fail_<arm>`. A0-A4 use phi(CONFIG.phi_terms); A6 uses DeltaY and phi(CONFIG.phi_d_terms).
  With A3, `a3_dropped` counts its fallback drops. An arm that raises one of
  `simrun.ARM_FAILURES` gives NaN and `fail_<arm>` = 1.0 in that replicate only.

  With `with_benchmark`, it also returns `ybar_c`, `bench = ybar_t - ybar_c`, `bench_adj` (the
  coefficient on A in least squares of y on [1, A, phi] among the drawn NSW men; plan G9) and
  `b_<arm> = att_<arm> - bench`. Without it, `y` is never read at control positions.
  """
  unknown = sorted(set(arms).difference(ARMS_BOOT))
  if unknown:
    raise ValueError(f'unknown arms {unknown}; expected names from {ARMS_BOOT}')
  y = np.asarray(y, dtype=np.float64)
  if y.shape != (frame.height,):
    raise ValueError(f'y has shape {y.shape}; the frame has {frame.height} rows')
  _check_outcomes(y, frame, GROUPS if with_benchmark else ('treated', 'comparison'))
  arms = tuple(arms)
  basis = phi(frame, CONFIG.phi_terms)
  basis_d = phi(frame, CONFIG.phi_d_terms)
  re75 = frame.get_column('re75').to_numpy().astype(np.float64) / EARNINGS_SCALE
  a = frame.get_column('a').to_numpy().astype(np.float64)

  def stat(draw: dict[str, np.ndarray]) -> dict[str, float]:
    t, c, k = _unpack(draw)
    y_t, y_k = y[t], y[k]
    dy_k = y_k - re75[k]
    ybar_t = float(y_t.mean())
    ybar_t_dy = float((y_t - re75[t]).mean())
    out = {'fingerprint': _fingerprint(draw), 'ybar_t': ybar_t, 'ybar_t_dy': ybar_t_dy}
    if with_benchmark:
      y_c = y[c]
      bench = ybar_t - float(y_c.mean())
      nsw_rows = np.concatenate([t, c])
      design = np.column_stack([basis[nsw_rows], a[nsw_rows]])
      coef = np.linalg.lstsq(design, y[nsw_rows], rcond=None)[0]
      out |= {'ybar_c': float(y_c.mean()), 'bench': bench, 'bench_adj': float(coef[-1])}
    for arm in arms:
      try:
        fit = _fit_arm(arm, frame, basis, basis_d, t, k, y_k, dy_k)
      except ARM_FAILURES:
        fit = None
      cm = math.nan if fit is None else fit.control_mean
      att = (ybar_t_dy if arm == 'A6' else ybar_t) - cm
      out |= {f'cm_{arm}': cm, f'att_{arm}': att, f'fail_{arm}': float(fit is None)}
      if arm == 'A3':
        out['a3_dropped'] = math.nan if fit is None else float(len(fit.info['dropped']))
      if with_benchmark:
        out[f'b_{arm}'] = att - out['bench']
    return out

  return stat


def _a2_contrast(
  basis: np.ndarray, outcome: np.ndarray, t: np.ndarray, k: np.ndarray
) -> tuple[float, float]:
  """(treated mean minus A2-weighted comparison mean, failure flag) for one replicate."""
  try:
    fit = arm_module.a2_odds(basis[t], basis[k], outcome[k])
  except ARM_FAILURES:
    return math.nan, 1.0
  return float(outcome[t].mean()) - fit.control_mean, 0.0


def placebo_stat(frame: pl.DataFrame) -> Stat:
  """Step 2 on R_P (freeze §4): the outcome is RE75 / 1000 and the basis phi(CONFIG.phi_d_terms).

  Returns `delta_p` (A2: treated mean minus the A2-weighted comparison mean), `exp_p` (treated
  mean minus control mean; RE75 is a covariate) and `fail_A2`. No outcome is read.
  """
  bootstrap_groups(frame)
  re75 = frame.get_column('re75').to_numpy().astype(np.float64) / EARNINGS_SCALE
  basis = phi(frame, CONFIG.phi_d_terms)

  def stat(draw: dict[str, np.ndarray]) -> dict[str, float]:
    t, c, k = _unpack(draw)
    delta_p, failed = _a2_contrast(basis, re75, t, k)
    exp_p = float(re75[t].mean() - re75[c].mean())
    return {'delta_p': delta_p, 'exp_p': exp_p, 'fail_A2': failed}

  return stat


def pretrend_stat(frame: pl.DataFrame) -> Stat:
  """A6's pre-trend check (freeze §4): outcome (RE75 - RE74) / 1000, A2 odds weights on
  phi(PRETREND_TERMS), that is phi_D without the RE74 terms. Returns `pretrend` and
  `fail_pretrend`. No outcome is read."""
  bootstrap_groups(frame)
  change = (
    frame.get_column('re75').to_numpy().astype(np.float64)
    - frame.get_column('re74').to_numpy().astype(np.float64)
  ) / EARNINGS_SCALE
  basis = phi(frame, PRETREND_TERMS)

  def stat(draw: dict[str, np.ndarray]) -> dict[str, float]:
    t, _, k = _unpack(draw)
    pretrend, failed = _a2_contrast(basis, change, t, k)
    return {'pretrend': pretrend, 'fail_pretrend': failed}

  return stat


def summarize_boot(
  point: dict[str, float], draws: pl.DataFrame, columns: Sequence[str]
) -> pl.DataFrame:
  """One row per column, in input order: `point`, the 90% and 95% percentile intervals and
  `boot_sd` (ddof=1) over the non-NaN draws, and `n_failed`, the count of NaN draws.

  With fewer than 2 non-NaN draws, the interval ends and `boot_sd` are NaN.
  """
  rows = []
  for column in columns:
    values = draws.get_column(column).cast(pl.Float64).fill_null(math.nan).to_numpy()
    finite = values[np.isfinite(values)]
    row = {'column': column, 'point': float(point[column]), 'n_failed': values.size - finite.size}
    if finite.size >= 2:
      lo90, hi90 = percentile_ci(finite, 0.90)
      lo95, hi95 = percentile_ci(finite, 0.95)
      sd = float(finite.std(ddof=1))
    else:
      lo90 = hi90 = lo95 = hi95 = sd = math.nan
    rows.append(row | {'lo90': lo90, 'hi90': hi90, 'lo95': lo95, 'hi95': hi95, 'boot_sd': sd})
  return pl.DataFrame(rows, schema=SUMMARY_SCHEMA)


def near_treated(
  fit: MembershipFit, region: Region, comparison: str, quantile: float = 0.25
) -> pl.DataFrame:
  """`sample, row` of the freeze §3.5 set: the retained `comparison` men whose posterior-mean
  score is at least the `quantile` of the retained NSW men's scores.

  The cut uses Polars `Series.quantile(quantile, interpolation='linear')`; Polars' default,
  'nearest', can give a different cut. Sorted by `sample, row`.
  """
  if comparison not in COMPARISON_SAMPLES:
    raise ValueError(f'comparison must be one of {COMPARISON_SAMPLES}, not {comparison!r}')
  scores = fit.rows.select(_keys()).with_columns(pl.Series('score', fit.mean))
  keep = region.keep.select(*_keys(), 'kept')
  joined = keep.join(scores, on=('sample', 'row'), how='inner')
  if not joined.height == keep.height == scores.height:
    raise ValueError('the membership fit and the region must cover the same men')
  retained = joined.filter(pl.col('kept'))
  nsw_scores = retained.filter(pl.col('sample').is_in(nsw.NSW_SAMPLES)).get_column('score')
  cut = nsw_scores.quantile(quantile, interpolation='linear')
  return (
    retained.filter(pl.col('sample').eq(comparison), pl.col('score').ge(cut))
    .select('sample', 'row')
    .sort('sample', 'row')
  )
