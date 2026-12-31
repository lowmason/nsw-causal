"""Phase 2 core of Stage 6: the pipeline statistic on a simulated region and one replication's rows.

Spec `specs/nsw-benchmark-stage6-simulation.md`, "Each replication's experiment", "Intervals",
"Verdicts", "Sensitivity interval coverage" and "Failures". `make_stat` mirrors the frozen
`realdata.arm_stat` for A2 and A6 with the benchmark, and adds each replicate's SEs and A2's
sensitivity replicates (`sensitivity.collect_replicates`) in the same bootstrap pass.
`replication_rows` turns one replication into one row per arm in `ARMS6`. The simulated y are
drawn, never read from the outcome files. Outcomes are in $1,000s.
"""

import math
from collections.abc import Callable

import numpy as np
import polars as pl

import nsw_causal.arms as arm_module
from nsw_causal import readings, simrun, trim
from nsw_causal.basis import phi
from nsw_causal.bootstrap import percentile_ci, stratified_bootstrap
from nsw_causal.design import CONFIG
from nsw_causal.intervals import LEVELS, METHODS, acceleration, bca_ci, studentized_ci
from nsw_causal.nsw import NSW_SAMPLES, SAMPLE_DTYPE
from nsw_causal.realdata import EARNINGS_SCALE, GROUP_DTYPE, GROUP_OF, GROUPS, bootstrap_groups
from nsw_causal.sensitivity import GRID, MIN_REPLICATES, MsmReplicates, ci_lambda
from nsw_causal.simulate import SimData
from nsw_causal.trim import Region
from nsw_causal.verdicts import DELTA, bias_verdict

ARMS6 = ('A2', 'A6')


class EmptyGroupError(ValueError):
  """The retained region holds no treated man, no experimental control or no comparison man."""


FAILURES = (*simrun.ARM_FAILURES, trim.OverlapError, np.linalg.LinAlgError, EmptyGroupError)

G10_SHARE = 0.01  # a verdict is withheld when more than this share of replicates failed (D3)
WITHHELD = 'withheld (G10)'
MARGINS = ('frozen', 'net', 'sign')
TARGETS = ('est', 'bias')
META_KEYS = ('scenario', 'k', 'rep', 'q')
# exp underflows to 0.0 for log-odds below about -745, and `msm_bounds` needs odds above 0
ODDS_FLOOR = float(np.finfo(np.float64).tiny)


def level_name(level: float) -> int:
  """90 for 0.90, 95 for 0.95."""
  return round(level * 100)


def lambda_name(lam: float) -> str:
  """The Lambda suffix of the CI_Lambda columns: `1.0`, `1.25`, ..."""
  return f'{lam}'


def interval_column(method: str, target: str, level: float, end: str) -> str:
  return f'{method}_{target}_{level_name(level)}_{end}'


VERDICT_KEYS = tuple(f'verdict_{method}_{margin}' for method in METHODS for margin in MARGINS)
READING_KEYS = ('effect_in_ci', 'std_diff', 'std_diff_agrees')
ROW_COLUMNS: tuple[str, ...] = (
  *META_KEYS,
  'arm',
  'error',
  'n_treated',
  'n_control',
  'n_comparison',
  'ess_a2',
  'tau_r',
  'bench',
  'estimate',
  'se',
  'bias',
  'se_bias',
  'n_boot',
  'n_boot_failed',
  *(
    interval_column(method, target, level, end)
    for method in METHODS
    for target in TARGETS
    for level in LEVELS
    for end in ('lo', 'hi')
  ),
  *VERDICT_KEYS,
  *READING_KEYS,
  *(f'cil_{end}_{lambda_name(lam)}' for lam in GRID for end in ('lo', 'hi')),
)

_NAN_PAIR = (math.nan, math.nan)


def sim_retained_frame(
  covariates: pl.DataFrame, data: SimData, treated: np.ndarray, region: Region
) -> tuple[pl.DataFrame, np.ndarray, float]:
  """The kept men as a `realdata.retained_frame`, their outcomes, and tau_R (*simulated truth*).

  The region carries `bart_frame`'s labels (every member `treated`), so the kept rows are
  relabeled by row: treated men `treated`, the other members `control`, non-members `cps`. The
  frame holds the analyst's covariates (`simrun.analyst_frame`), `sample`, `row`, `a` and `group`,
  sorted by `sample, row`. y is y1 for treated men, y0 for controls and the recorded outcome for
  comparison men. tau_R is the mean of y1 - y0 over the kept members. Raises `EmptyGroupError`
  when a group is empty.
  """
  n = covariates.height
  s = np.asarray(data.s, dtype=bool)
  treated = np.asarray(treated, dtype=bool)
  if s.shape != (n,) or treated.shape != (n,):
    raise ValueError(f's {s.shape} and treated {treated.shape} must have {n} entries')
  if (treated & ~s).any():
    raise ValueError('every treated man must be a member')
  kept = region.keep.filter(pl.col('kept'))
  rows = kept.get_column('row').cast(pl.Int64).to_numpy()
  labeled_nsw = kept.get_column('sample').cast(pl.String).is_in(list(NSW_SAMPLES)).to_numpy()
  if not np.array_equal(labeled_nsw, s[rows]):
    raise ValueError("the region's NSW labels disagree with the draw's membership")
  control = s & ~treated
  y_all = np.array(data.y1, dtype=np.float64)
  y_all[~s] = data.y_obs_c
  y_all[control] = data.y0[control]
  effect = np.asarray(data.y1, dtype=np.float64) - np.asarray(data.y0, dtype=np.float64)
  mask = np.zeros(n, dtype=bool)
  mask[rows] = True
  sample = np.where(treated, 'treated', np.where(s, 'control', 'cps'))
  full = simrun.analyst_frame(covariates, data).with_columns(
    pl.Series('sample', sample, dtype=pl.String).cast(SAMPLE_DTYPE),
    pl.Series('row', np.arange(n), dtype=pl.UInt32),
    pl.Series('a', treated.astype(np.int8), dtype=pl.Int8),
    pl.Series('_y', y_all),
    pl.Series('_effect', effect),
    pl.Series('_member', s),
  )
  group = pl.col('sample').cast(pl.String).replace_strict(GROUP_OF, return_dtype=GROUP_DTYPE)
  out = full.filter(pl.Series(mask)).sort('sample', 'row').with_columns(group.alias('group'))
  present = set(out.get_column('group').cast(pl.String).unique().to_list())
  for key in GROUPS:
    if key not in present:
      raise EmptyGroupError(f'no retained man in group {key!r}')
  y = out.get_column('_y').to_numpy().astype(np.float64)
  member = out.get_column('_member').to_numpy()
  tau_r = float(out.get_column('_effect').to_numpy()[member].mean())
  return out.drop('_y', '_effect', '_member'), y, tau_r


class _Arms:
  """The arrays both arms read, and their fits and values on given rows."""

  def __init__(self, frame: pl.DataFrame, y: np.ndarray):
    y = np.asarray(y, dtype=np.float64)
    if y.shape != (frame.height,):
      raise ValueError(f'y has shape {y.shape}; the frame has {frame.height} rows')
    self.groups = bootstrap_groups(frame)
    for key in GROUPS:
      if not np.isfinite(y[self.groups[key]]).all():
        raise ValueError(f'y is missing or not finite for some {key} men')
    self.y = y
    self.basis = phi(frame, CONFIG.phi_terms)
    self.basis_d = phi(frame, CONFIG.phi_d_terms)
    self.re75 = frame.get_column('re75').to_numpy().astype(np.float64) / EARNINGS_SCALE

  def outcome(self, arm: str, rows: np.ndarray) -> np.ndarray:
    """y for A2, DeltaY = y - RE75 / 1000 for A6."""
    return self.y[rows] - self.re75[rows] if arm == 'A6' else self.y[rows]

  def fit(self, arm: str, t: np.ndarray, k: np.ndarray) -> arm_module.ArmFit:
    """The arm on treated rows `t` and comparison rows `k`, looked up at call time."""
    match arm:
      case 'A2':
        return arm_module.a2_odds(self.basis[t], self.basis[k], self.y[k])
      case 'A6':
        return arm_module.a6_cdid(self.basis_d[t], self.basis_d[k], self.outcome('A6', k))
    raise ValueError(f'unknown arm {arm!r}; expected one of {ARMS6}')

  def bench(self, t: np.ndarray, c: np.ndarray) -> float:
    return float(self.y[t].mean()) - float(self.y[c].mean())

  def values(
    self, arm: str, fit: arm_module.ArmFit | None, t: np.ndarray, c: np.ndarray, bench: float
  ) -> dict[str, float]:
    """`att`, `se`, `b`, `se_b` and `fail` of one arm; NaN and `fail` 1.0 when `fit` is None."""
    if fit is None:
      nan = math.nan
      return {f'att_{arm}': nan, f'se_{arm}': nan, f'b_{arm}': nan, f'se_b_{arm}': nan} | {
        f'fail_{arm}': 1.0
      }
    att, se = arm_module.att(self.outcome(arm, t), fit)
    var_b = self.y[c].var(ddof=1) / c.size + fit.se_if**2
    if arm == 'A6':
      var_b += self.re75[t].var(ddof=1) / t.size
    return {
      f'att_{arm}': att,
      f'se_{arm}': se,
      f'b_{arm}': att - bench,
      f'se_b_{arm}': float(math.sqrt(var_b)),
      f'fail_{arm}': 0.0,
    }


def _unpack(draw: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  return tuple(np.asarray(draw[key]) for key in GROUPS)


def make_stat(
  frame: pl.DataFrame, y: np.ndarray
) -> tuple[Callable[[dict], dict], Callable[[], MsmReplicates]]:
  """The per-replicate statistic, and a callable that returns A2's sensitivity replicates.

  The statistic returns `bench` and, per arm in `ARMS6`, `att_<arm>`, `se_<arm>` (`arms.att`'s
  SE), `b_<arm>`, `se_b_<arm>` and `fail_<arm>`. An arm that raises one of `simrun.ARM_FAILURES`
  gives NaN and `fail_<arm>` = 1.0 in that replicate only. Each call also records A2's odds, the
  drawn comparison outcomes and the treated mean, as `sensitivity.collect_replicates` does, or
  the replicate's index (in call order) when A2's refit failed. The recorded odds are floored at
  `ODDS_FLOOR`, the smallest positive normal float, so that an underflow to 0 does not stop
  `sensitivity.msm_bounds`; inf and NaN odds pass through and still raise there.
  """
  arms = _Arms(frame, y)
  odds: list[np.ndarray] = []
  y_c: list[np.ndarray] = []
  ybar_t: list[float] = []
  failed: list[int] = []

  def stat(draw: dict[str, np.ndarray]) -> dict[str, float]:
    t, c, k = _unpack(draw)
    out = {'bench': arms.bench(t, c)}
    for arm in ARMS6:
      try:
        fit = arms.fit(arm, t, k)
      except simrun.ARM_FAILURES:
        fit = None
      out |= arms.values(arm, fit, t, c, out['bench'])
      if arm == 'A2':
        if fit is None:
          failed.append(len(odds) + len(failed))
        else:
          odds.append(np.maximum(np.exp(arms.basis[k] @ fit.info['beta']), ODDS_FLOOR))
          y_c.append(arms.y[k])
          ybar_t.append(float(arms.y[t].mean()))
    return out

  def finish() -> MsmReplicates:
    return MsmReplicates(
      odds=list(odds),
      y=list(y_c),
      ybar_t=np.array(ybar_t, dtype=np.float64),
      failed=tuple(failed),
    )

  return stat, finish


def influence_terms(frame: pl.DataFrame, y: np.ndarray, arm: str, target: str) -> np.ndarray:
  """Each man's contribution to the arm's estimate (`'est'`) or bias (`'bias'`), in frame order.

  On the full groups. A2 est: treated (y_j - ybar_t) / n_t, comparison -w_j (y_j - cm). A2 bias:
  controls (y_j - ybar_c) / n_c, comparison -w_j (y_j - cm). A6 uses DeltaY for treated and
  comparison men, and its bias adds treated -(re75_j - mean re75_t) / (1000 n_t). Men who do not
  enter the target get 0.
  """
  if target not in TARGETS:
    raise ValueError(f'target must be one of {TARGETS}, not {target!r}')
  arms = _Arms(frame, y)
  t, c, k = _unpack(arms.groups)
  fit = arms.fit(arm, t, k)
  d = np.zeros(frame.height, dtype=np.float64)
  d[k] = -fit.weights * (arms.outcome(arm, k) - fit.control_mean)
  if target == 'est':
    out_t = arms.outcome(arm, t)
    d[t] = (out_t - out_t.mean()) / t.size
    return d
  y_c = arms.y[c]
  d[c] = (y_c - y_c.mean()) / c.size
  if arm == 'A6':
    re75_t = arms.re75[t]
    d[t] = -(re75_t - re75_t.mean()) / t.size
  return d


def _formed(interval: tuple[float, float]) -> bool:
  lo, hi = interval
  return math.isfinite(lo) and math.isfinite(hi) and lo <= hi


def verdict_columns(
  b_point: float,
  b_ci: dict[str, dict[float, tuple[float, float]]],
  bench_point: float,
  bench_ci95: tuple[float, float],
  est_point: float,
  b_draws: np.ndarray,
  n_failed: int,
  n_boot: int,
) -> dict:
  """The verdicts and readings of one arm in one replication.

  `verdict_<method>_<margin>` is `verdicts.bias_verdict` on the method's bias intervals at the
  margin (frozen 3.4, net 1.35, sign |bench|), labels joined by ' + '. Every verdict is
  `WITHHELD` when `n_failed > G10_SHARE * n_boot`. Otherwise a method whose interval did not
  form gives None, and a non-finite benchmark point gives None at the `sign` margin. The readings
  are None when they cannot be formed: `effect_in_ci` with no benchmark interval, `std_diff` and
  `std_diff_agrees` with fewer than 2 finite bias draws or an SD of 0.
  """
  withheld = n_failed > G10_SHARE * n_boot
  sign = readings.sign_preserving_delta(bench_point) if math.isfinite(bench_point) else None
  deltas = {'frozen': DELTA, 'net': readings.DELTA_NET, 'sign': sign}
  out: dict = {}
  for method in METHODS:
    ci95, ci90 = b_ci[method][0.95], b_ci[method][0.90]
    formed = _formed(ci95) and _formed(ci90)
    for margin in MARGINS:
      delta = deltas[margin]
      if withheld:
        verdict = WITHHELD
      elif not formed or delta is None:
        verdict = None
      else:
        verdict = ' + '.join(bias_verdict(ci95, ci90, delta))
      out[f'verdict_{method}_{margin}'] = verdict
  out['effect_in_ci'] = (
    readings.effect_in_ci(est_point, bench_ci95) if _formed(bench_ci95) else None
  )
  draws = np.asarray(b_draws, dtype=np.float64)
  finite = draws[np.isfinite(draws)]
  if finite.size >= 2 and float(np.std(finite, ddof=1)) > 0.0:
    z, _ = readings.standardized_difference(b_point, draws)
    out['std_diff'] = z
    out['std_diff_agrees'] = readings.std_diff_agrees(z)
  else:
    out['std_diff'] = out['std_diff_agrees'] = None
  return out


def _percentile(draws: np.ndarray, level: float) -> tuple[float, float]:
  finite = draws[np.isfinite(draws)]
  return percentile_ci(finite, level) if finite.size >= 2 else _NAN_PAIR


def _acceleration(d: np.ndarray) -> float:
  """`intervals.acceleration`, or NaN when every term is 0 (BCa then does not form)."""
  return acceleration(d) if np.any(d != 0.0) else math.nan


def _bca(point: float, draws: np.ndarray, accel: float, level: float) -> tuple[float, float]:
  return bca_ci(point, draws, accel, level) if math.isfinite(accel) else _NAN_PAIR


def _finite_or_none(value):
  if isinstance(value, float | np.floating):
    return float(value) if math.isfinite(value) else None
  return value


def replication_rows(
  meta: dict,
  covariates: pl.DataFrame,
  data: SimData,
  treated: np.ndarray,
  region: Region | None,
  n_boot: int,
  boot_seed: int,
) -> list[dict]:
  """One row per arm in `ARMS6`, keyed by `ROW_COLUMNS`, for one replication at one q.

  `meta` gives `scenario`, `k`, `rep` and `q`. `region=None` (an empty region upstream) or a
  `FAILURES` error gives rows with `error` set and the rest null. An arm whose full-group fit
  fails gets its own error row. Any other error propagates and stops the run.
  """
  base = dict.fromkeys(ROW_COLUMNS) | {key: meta[key] for key in META_KEYS}

  def failed(error: str) -> list[dict]:
    return [base | {'arm': arm, 'error': error} for arm in ARMS6]

  if region is None:
    return failed('OverlapError: the retained region is empty')
  try:
    return _rows(base, covariates, data, treated, region, n_boot, boot_seed)
  except FAILURES as error:
    return failed(f'{type(error).__name__}: {error}')


def _rows(
  base: dict,
  covariates: pl.DataFrame,
  data: SimData,
  treated: np.ndarray,
  region: Region,
  n_boot: int,
  boot_seed: int,
) -> list[dict]:
  frame, y, tau_r = sim_retained_frame(covariates, data, treated, region)
  arms = _Arms(frame, y)
  t, c, k = _unpack(arms.groups)
  bench = arms.bench(t, c)
  fits: dict[str, arm_module.ArmFit | Exception] = {}
  for arm in ARMS6:
    try:
      fits[arm] = arms.fit(arm, t, k)
    except FAILURES as error:
      fits[arm] = error

  stat, finish = make_stat(frame, y)
  draws = stratified_bootstrap(arms.groups, stat, n_boot, seed=boot_seed)
  reps = finish()
  bench_ci95 = _percentile(draws.get_column('bench').to_numpy(), 0.95)
  a2_fit = fits['A2']
  common = {
    'n_treated': int(t.size),
    'n_control': int(c.size),
    'n_comparison': int(k.size),
    'ess_a2': None if isinstance(a2_fit, Exception) else arm_module.kish_ess(a2_fit.weights),
    'tau_r': tau_r,
    'bench': bench,
    'n_boot': n_boot,
  }
  rows = []
  for arm in ARMS6:
    row = base | {'arm': arm} | common
    fit = fits[arm]
    if isinstance(fit, Exception):
      rows.append(row | {'error': f'{type(fit).__name__}: {fit}'})
      continue
    point = arms.values(arm, fit, t, c, bench)
    n_failed = int(draws.get_column(f'fail_{arm}').sum())
    row |= {
      'estimate': point[f'att_{arm}'],
      'se': point[f'se_{arm}'],
      'bias': point[f'b_{arm}'],
      'se_bias': point[f'se_b_{arm}'],
      'n_boot_failed': n_failed,
    }
    b_ci: dict[str, dict[float, tuple[float, float]]] = {method: {} for method in METHODS}
    for target, key, se_key in (('est', 'att', 'se'), ('bias', 'b', 'se_b')):
      est, se = point[f'{key}_{arm}'], point[f'{se_key}_{arm}']
      boot = draws.get_column(f'{key}_{arm}').to_numpy().astype(np.float64)
      boot_se = draws.get_column(f'{se_key}_{arm}').to_numpy().astype(np.float64)
      accel = _acceleration(influence_terms(frame, y, arm, target))
      for level in LEVELS:
        intervals = {
          'pct': _percentile(boot, level),
          'stud': studentized_ci(est, se, boot, boot_se, level),
          'bca': _bca(est, boot, accel, level),
        }
        for method, (lo, hi) in intervals.items():
          row[interval_column(method, target, level, 'lo')] = lo
          row[interval_column(method, target, level, 'hi')] = hi
          if target == 'bias':
            b_ci[method][level] = (lo, hi)
    b_draws = draws.get_column(f'b_{arm}').to_numpy().astype(np.float64)
    row |= verdict_columns(
      point[f'b_{arm}'], b_ci, bench, bench_ci95, point[f'att_{arm}'], b_draws, n_failed, n_boot
    )
    if arm == 'A2' and len(reps.odds) >= MIN_REPLICATES:
      for lam in GRID:
        lo, hi = ci_lambda(reps, lam)
        row[f'cil_lo_{lambda_name(lam)}'] = lo
        row[f'cil_hi_{lambda_name(lam)}'] = hi
    rows.append(row)
  return [{key: _finite_or_none(value) for key, value in row.items()} for row in rows]
