"""Simulation harness (spec §8.1, plan F4 and F5): run the arms on simulated replications.

The simulation does not trim (F5). `covariates` is the pooled treated + control + CPS covariate
frame from `nsw.load_covariates`. The harness keeps only the ten covariates, so the loader's real
`s`, `a`, `sample` and `row` never reach a scenario. No outcome is ever read.

Seeds. `SeedSequence(seed).spawn(n_rep)` gives one child per replication. Each child is split by
spawn key into the data draw (0), the A5 fit (1), A5's Bayesian bootstrap (2) and the interval
check's bootstrap (3). Replication r therefore draws the same data for any arm set, any `n_rep`
and any worker count.

In-loop interval (F4): normal 95%, estimate -/+ 1.96 se, with se from `arms.att`:
sqrt(s_t^2 / n_t + se_if^2), the nuisance models treated as known. For A5, se_if is the SD of the
Bayesian-bootstrap draws of `a5.a5_control_mean`, never of `fit.control_mean_draws`.

Arm `A5B` is A5's pre-specified second model, the two-part model (plan Task 18). It shares A5's
seed slots, priors, sampler settings and interval, so A5 and A5B are paired within a replication.
"""

import math
import platform
import subprocess
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import norm

from nsw_causal.a5 import a5_control_mean, fit_a5
from nsw_causal.arms import (
  ArmFit,
  a0_unweighted,
  a1_linear,
  a2_odds,
  a3_calibration,
  a4_augmented,
  a6_cdid,
  att,
  att_a6,
)
from nsw_causal.basis import phi
from nsw_causal.bootstrap import percentile_ci, stratified_bootstrap
from nsw_causal.calibrate import CalibrationError
from nsw_causal.design import A5_PRIORS, CONFIG
from nsw_causal.nsw import REPO_ROOT
from nsw_causal.simulate import EARNINGS_SCALE, SCENARIOS, SimData
from nsw_causal.trim import LogisticConvergenceError

Z95 = float(norm.ppf(0.975))
COVARIATES: tuple[str, ...] = (
  'age',
  'educ',
  'black',
  'hisp',
  'married',
  'nodegree',
  're74',
  're75',
  'u74',
  'u75',
)
# The errors an arm may raise on one replication's data. Any other error stops the run.
ARM_FAILURES = (CalibrationError, LogisticConvergenceError)
PACKAGES = ('numpy', 'scipy', 'polars', 'jax', 'jaxlib', 'numpyro', 'arviz')

_DATA, _A5_FIT, _A5_BOOT, _INTERVAL_BOOT = 0, 1, 2, 3  # spawn-key slots of a replication's seed


@dataclass(frozen=True)
class A5Settings:
  """Fixed NUTS settings for A5 in simulation (plan Task 16, Step 5)."""

  num_warmup: int = 500
  num_samples: int = 500
  num_chains: int = 2


A5_SETTINGS = A5Settings()


@dataclass(frozen=True)
class Replicate:
  """What the arms see in one replication: members (`_t`) and comparison men (`_c`).

  Frames hold the analyst's covariates with earnings in dollars; phi follows
  `CONFIG.phi_terms`; outcomes are recorded outcomes in $1,000s.
  """

  frame_t: pl.DataFrame
  frame_c: pl.DataFrame
  phi_t: np.ndarray
  phi_c: np.ndarray
  y_t: np.ndarray
  y_c: np.ndarray
  seed: np.random.SeedSequence


@dataclass(frozen=True)
class ArmResult:
  estimate: float
  se: float
  extras: dict


def _sub_seed(seed: np.random.SeedSequence, slot: int) -> np.random.SeedSequence:
  return np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, slot))


def _int_seed(seed: np.random.SeedSequence, slot: int) -> int:
  """A 31-bit integer seed, for APIs that take an int (JAX keys, `stratified_bootstrap`)."""
  return int(_sub_seed(seed, slot).generate_state(1)[0] % 2**31)


def _point(fit: ArmFit, rep: Replicate, extras: dict | None = None) -> ArmResult:
  estimate, se = att(rep.y_t, fit)
  return ArmResult(estimate, se, extras or {})


def _run_a0(rep: Replicate, settings: A5Settings) -> ArmResult:
  return _point(a0_unweighted(rep.y_c), rep)


def _run_a1(rep: Replicate, settings: A5Settings) -> ArmResult:
  return _point(a1_linear(rep.phi_t, rep.phi_c, rep.y_c), rep)


def _run_a2(rep: Replicate, settings: A5Settings) -> ArmResult:
  return _point(a2_odds(rep.phi_t, rep.phi_c, rep.y_c), rep)


def _run_a3(rep: Replicate, settings: A5Settings) -> ArmResult:
  fit = a3_calibration(rep.frame_t, rep.frame_c, rep.y_c, CONFIG.phi_terms)
  return _point(fit, rep, {'dropped': ','.join(fit.info['dropped'])})


def _run_a4(rep: Replicate, settings: A5Settings) -> ArmResult:
  return _point(a4_augmented(rep.phi_t, rep.phi_c, rep.y_c), rep)


def _a5_arm(rep: Replicate, settings: A5Settings, model: str) -> ArmResult:
  """NUTS fit of A5's `model`, then posterior ATT draws by Bayesian bootstrap over the members
  (spec §7.4).

  `a5_control_mean` averages each posterior draw's member means mu_d(X_i) with its own
  Dirichlet(1, ..., 1) weights w_d. The same weights, regenerated from the same seed, average the
  members' recorded outcomes, so ATT draw d is sum_i w_di (y_i - mu_d(X_i)). The members'
  covariate variation cancels within each draw, as it does in the error against the ATT. The
  estimate is the members' mean outcome minus the mean control-mean draw. The se is the SD of
  the ATT draws: posterior uncertainty plus the bootstrap spread of y_i - mu_d(X_i).
  """
  fit = fit_a5(
    rep.phi_t,
    rep.phi_c,
    rep.y_c,
    A5_PRIORS,
    seed=_int_seed(rep.seed, _A5_FIT),
    num_warmup=settings.num_warmup,
    num_samples=settings.num_samples,
    num_chains=settings.num_chains,
    model=model,
  )
  seed = _int_seed(rep.seed, _A5_BOOT)
  control = a5_control_mean(fit, rep.y_t.size, seed=seed)
  # a5_control_mean draws its weights this way (a5.py). Check it, so a change there cannot pair
  # the outcomes with the wrong weights.
  weights = np.random.default_rng(seed).dirichlet(np.ones(rep.y_t.size), size=control.size)
  if not np.allclose(np.einsum('dn,dn->d', weights, fit.mu_t_draws), control):
    raise RuntimeError('a5_control_mean no longer draws the Dirichlet weights the harness pairs')
  att_draws = weights @ rep.y_t - control
  estimate = float(rep.y_t.mean() - control.mean())
  return ArmResult(estimate, float(att_draws.std(ddof=1)), dict(fit.diagnostics))


def _run_a5(rep: Replicate, settings: A5Settings) -> ArmResult:
  """A5: the Normal linear baseline."""
  return _a5_arm(rep, settings, 'linear')


def _run_a5b(rep: Replicate, settings: A5Settings) -> ArmResult:
  """A5B: A5's pre-specified second model, the two-part model (plan Task 18).

  Same priors (carried over by `a5.two_part_priors`), sampler settings and interval as A5. It
  draws its fit and bootstrap seeds from A5's slots, so in each replication A5 and A5B share the
  NUTS seed and the Dirichlet weights: their estimates are paired. The two-part model needs
  outcomes >= 0, so A5B runs on scenario (b), whose Y(0) is a hurdle. On a scenario whose
  outcomes go negative it raises ValueError and stops the run.
  """
  return _a5_arm(rep, settings, 'two_part')


def _run_a6(rep: Replicate, settings: A5Settings) -> ArmResult:
  """A6: DeltaY = outcome - the analyst's RE75 ($1,000s), weights from A2 on phi_D.

  Under scenario (g) the frames hold the shocked RE75, so DeltaY = Y - RE75^s.
  """
  if CONFIG.phi_d_terms is None:
    raise RuntimeError('A6 needs CONFIG.phi_d_terms; the Q2 decision dropped it')
  dy_t = rep.y_t - rep.frame_t.get_column('re75').to_numpy() / EARNINGS_SCALE
  dy_c = rep.y_c - rep.frame_c.get_column('re75').to_numpy() / EARNINGS_SCALE
  fit = a6_cdid(phi(rep.frame_t, CONFIG.phi_d_terms), phi(rep.frame_c, CONFIG.phi_d_terms), dy_c)
  estimate, se = att_a6(dy_t, fit)
  return ArmResult(estimate, se, {})


ArmRunner = Callable[[Replicate, A5Settings], ArmResult]
# A runner reads what it needs from the Replicate.
ARMS: dict[str, ArmRunner] = {
  'A0': _run_a0,
  'A1': _run_a1,
  'A2': _run_a2,
  'A3': _run_a3,
  'A4': _run_a4,
  'A5': _run_a5,
  'A5B': _run_a5b,
  'A6': _run_a6,
}
A5_ARMS = ('A5', 'A5B')  # the arms that run NUTS with `A5Settings`

SCHEMA: dict[str, pl.DataType] = {
  'scenario': pl.String,
  'rep': pl.Int64,
  'arm': pl.String,
  'estimate': pl.Float64,  # estimate, $1,000s
  'se': pl.Float64,
  'truth_att': pl.Float64,  # simulated truth
  'covered': pl.Boolean,
  'truth_control_mean': pl.Float64,  # simulated truth
  'truth_ate_pooled': pl.Float64,  # simulated truth
  'n_members': pl.Int64,
  'dropped': pl.String,  # A3 only: fallback drops, comma-joined, '' for none
  'max_rhat': pl.Float64,  # A5 and A5B only
  'min_bulk_ess': pl.Float64,  # A5 and A5B only
  'n_divergences': pl.Int64,  # A5 and A5B only
  'error': pl.String,  # null, or the arm's error when it failed on this replication
}
INTERVAL_SCHEMA: dict[str, pl.DataType] = SCHEMA | {
  'n_boot': pl.Int64,
  'n_boot_failed': pl.Int64,
  'n_boot_dropped': pl.Int64,  # A3 only: bootstrap refits that dropped a term in the fallback
  'boot_sd': pl.Float64,
  'boot_lo': pl.Float64,  # 95% percentile interval of the bootstrap ATT draws
  'boot_hi': pl.Float64,
  'covered_boot': pl.Boolean,
}


def analyst_frame(covariates: pl.DataFrame, data: SimData) -> pl.DataFrame:
  """The covariates the arms see: the ten covariates, with RE75 rebuilt when a scenario shocks it.

  With `data.re75_obs` set, RE75 is floored at 0 and `u75` recomputed from it, so phi and phi_D
  carry the shock.
  """
  frame = covariates.select(COVARIATES)
  if data.re75_obs is None:
    return frame
  re75 = np.maximum(np.asarray(data.re75_obs, dtype=np.float64), 0.0)
  return frame.with_columns(
    pl.Series('re75', re75), pl.Series('u75', (re75 == 0).astype(np.int8), dtype=pl.Int8)
  )


def _recorded(data: SimData) -> np.ndarray:
  """Recorded outcomes of all rows: Y(1) for members, `y_obs_c` for comparison men."""
  y = np.array(data.y1, dtype=np.float64)
  y[~data.s] = data.y_obs_c
  return y


def _replicate(frame: pl.DataFrame, data: SimData, seed: np.random.SeedSequence) -> Replicate:
  seen = analyst_frame(frame, data)
  s = pl.Series(data.s)
  basis = phi(seen, CONFIG.phi_terms)
  return Replicate(
    frame_t=seen.filter(s),
    frame_c=seen.filter(~s),
    phi_t=basis[data.s],
    phi_c=basis[~data.s],
    y_t=np.asarray(data.y1[data.s], dtype=np.float64),
    y_c=np.asarray(data.y_obs_c, dtype=np.float64),
    seed=seed,
  )


def draw_replicate(
  name: str, covariates: pl.DataFrame, seed: np.random.SeedSequence
) -> tuple[SimData, Replicate]:
  """Draw replication data for scenario `name` from the child seed of one replication."""
  frame = covariates.select(COVARIATES)
  data = SCENARIOS[name].draw(frame, np.random.default_rng(_sub_seed(seed, _DATA)))
  return data, _replicate(frame, data, seed)


def _arm_rows(
  name: str, rep: int, data: SimData, replicate: Replicate, arms: Sequence[str], settings
) -> list[dict]:
  truth = data.truth
  base = {
    'scenario': name,
    'rep': rep,
    'truth_att': truth['att'],
    'truth_control_mean': truth['control_mean'],
    'truth_ate_pooled': truth['ate_pooled'],
    'n_members': int(data.s.sum()),
  }
  rows = []
  for arm in arms:
    try:
      result = ARMS[arm](replicate, settings)
    except ARM_FAILURES as error:
      rows.append(base | {'arm': arm, 'error': f'{type(error).__name__}: {error}'})
      continue
    covered = abs(result.estimate - truth['att']) <= Z95 * result.se
    rows.append(
      base
      | {'arm': arm, 'estimate': result.estimate, 'se': result.se, 'covered': bool(covered)}
      | result.extras
    )
  return rows


def _replicate_rows(
  name: str, frame: pl.DataFrame, arms: tuple[str, ...], settings: A5Settings, job
) -> list[dict]:
  rep, seed = job
  data, replicate = draw_replicate(name, frame, seed)
  return _arm_rows(name, rep, data, replicate, arms, settings)


def _pool(workers: int) -> AbstractContextManager[ProcessPoolExecutor | None]:
  """A pool of spawned processes (JAX is not fork-safe), or no pool for one worker."""
  if workers <= 1:
    return nullcontext(None)
  return ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'))


def _map(
  fn: Callable, jobs: list, workers: int, pool: ProcessPoolExecutor | None = None
) -> list[dict]:
  """Apply `fn` to every job and flatten the rows, in `pool` or in a new pool of `workers`."""
  if workers <= 1:
    return [row for job in jobs for row in fn(job)]
  chunksize = max(1, len(jobs) // (4 * workers))
  if pool is not None:
    return [row for rows in pool.map(fn, jobs, chunksize=chunksize) for row in rows]
  with _pool(workers) as own:
    return [row for rows in own.map(fn, jobs, chunksize=chunksize) for row in rows]


def _to_frame(rows: Iterable[dict], schema: dict[str, pl.DataType]) -> pl.DataFrame:
  return pl.DataFrame([{key: row.get(key) for key in schema} for row in rows], schema=schema)


def _check(name: str, arms: Sequence[str]) -> None:
  if name not in SCENARIOS:
    raise KeyError(f'unknown scenario {name!r}; expected one of {sorted(SCENARIOS)}')
  unknown = [arm for arm in arms if arm not in ARMS]
  if unknown:
    raise KeyError(f'unknown arm {unknown}; expected names from {sorted(ARMS)}')


def run_scenario(
  name: str,
  covariates: pl.DataFrame,
  n_rep: int,
  seed: int,
  arms: Sequence[str],
  *,
  a5_settings: A5Settings = A5_SETTINGS,
  workers: int = 1,
) -> pl.DataFrame:
  """One row per (rep, arm), sorted by (`arm`, `rep`). See `SCHEMA` for the columns.

  `covered` is the normal 95% interval of F4 around the estimate, checked against the
  replication's ATT. An arm that raises one of `ARM_FAILURES` gets a row with null estimate and
  its error in `error`. The output does not depend on `workers`.
  """
  _check(name, arms)
  frame = covariates.select(COVARIATES)
  jobs = list(enumerate(np.random.SeedSequence(seed).spawn(n_rep)))
  fn = partial(_replicate_rows, name, frame, tuple(arms), a5_settings)
  return _to_frame(_map(fn, jobs, workers), SCHEMA).sort('arm', 'rep')


def _coverage_stats(covered: pl.Expr, n_ok: pl.Expr, names: tuple[str, str]) -> list[pl.Expr]:
  """The coverage rate and its Monte Carlo SE sqrt(p (1 - p) / n), named `names`."""
  rate = covered.cast(pl.Float64).mean()
  mc_se = rate.mul(pl.lit(1.0).sub(rate)).truediv(n_ok).sqrt()
  return [rate.alias(names[0]), mc_se.alias(names[1])]


def summarize(df: pl.DataFrame) -> pl.DataFrame:
  """By (scenario, arm): bias, SD, coverage and their Monte Carlo SEs, sorted by scenario, arm.

  The truth changes from replication to replication, so the bias is the mean of
  estimate - truth_att and its MC SE is SD(estimate - truth_att) / sqrt(n). The coverage MC SE
  is sqrt(p (1 - p) / n). Failed replications are counted in `n_failed` and left out of the rest.
  `n_dropped` counts A3 replications with at least one fallback drop.
  """
  error = pl.col('estimate').sub(pl.col('truth_att'))
  n_ok = pl.col('estimate').count().cast(pl.Float64)
  return (
    df.group_by('scenario', 'arm')
    .agg(
      pl.len().alias('n_reps'),
      pl.col('error').is_not_null().sum().alias('n_failed'),
      error.mean().alias('bias'),
      error.std().truediv(n_ok.sqrt()).alias('mc_se_bias'),
      pl.col('estimate').std().alias('sd'),
      pl.col('se').mean().alias('mean_se'),
      *_coverage_stats(pl.col('covered'), n_ok, ('coverage', 'mc_se_coverage')),
      pl.col('dropped').str.len_chars().gt(0).sum().alias('n_dropped'),
      pl.col('truth_att').mean().alias('mean_truth_att'),
    )
    .sort('scenario', 'arm')
  )


# --- Interval validation (plan Task 16, Step 6) ------------------------------------------------

BOOTSTRAP_ARMS = ('A2', 'A3')
A3_DROPPED = 'A3_dropped'


def _boot_estimates(
  data: SimData, seen: pl.DataFrame, arms: Sequence[str], n_boot: int, seed: int
) -> pl.DataFrame:
  """ATT draws of each arm, refit in each replicate. A failed refit gives NaN.

  With A3 in `arms`, the column `A3_dropped` is 1.0 where the refit dropped a term in the
  fallback, else 0.0."""
  basis = phi(seen, CONFIG.phi_terms)
  y = _recorded(data)

  def stat(draw: dict[str, np.ndarray]) -> dict[str, float]:
    t, c = draw['members'], draw['comparison']
    boot = Replicate(seen[t], seen[c], basis[t], basis[c], y[t], y[c], np.random.SeedSequence(0))
    out = {}
    for arm in arms:
      try:
        fit = ARMS[arm](boot, A5_SETTINGS)
      except ARM_FAILURES:
        out[arm] = math.nan
        if arm == 'A3':
          out[A3_DROPPED] = 0.0
        continue
      out[arm] = fit.estimate
      if arm == 'A3':
        out[A3_DROPPED] = float(bool(fit.extras['dropped']))
    return out

  groups = {'members': np.flatnonzero(data.s), 'comparison': np.flatnonzero(~data.s)}
  return stratified_bootstrap(groups, stat, n_boot, seed=seed)


def _interval_rows(frame: pl.DataFrame, arms: tuple[str, ...], n_boot: int, job) -> list[dict]:
  rep, seed = job
  data, replicate = draw_replicate('a', frame, seed)
  rows = _arm_rows('a', rep, data, replicate, arms, A5_SETTINGS)
  draws = _boot_estimates(
    data, analyst_frame(frame, data), arms, n_boot, _int_seed(seed, _INTERVAL_BOOT)
  )
  for row in rows:
    values = draws.get_column(row['arm']).to_numpy()
    finite = values[np.isfinite(values)]
    row |= {'n_boot': n_boot, 'n_boot_failed': int(values.size - finite.size)}
    if row['arm'] == 'A3':
      row['n_boot_dropped'] = int(draws.get_column(A3_DROPPED).sum())
    if finite.size >= 2:
      low, high = percentile_ci(finite, 0.95)
      row |= {
        'boot_sd': float(finite.std(ddof=1)),
        'boot_lo': low,
        'boot_hi': high,
        'covered_boot': bool(low <= row['truth_att'] <= high),
      }
  return rows


def interval_check(
  covariates: pl.DataFrame,
  n_rep: int,
  n_boot: int,
  seed: int,
  *,
  arms: Sequence[str] = BOOTSTRAP_ARMS,
  workers: int = 1,
) -> pl.DataFrame:
  """Scenario (a): the in-loop normal interval beside a stratified bootstrap that refits the arm.

  Each replication's members and comparison men are resampled within their groups `n_boot` times
  (`bootstrap.stratified_bootstrap`), the arm is refit in each replicate, and the 95% percentile
  interval of the ATT draws is checked against the replication's ATT. The in-loop columns are
  the rows `run_scenario('a', ...)` gives for the same seed, so the two coverages are paired.
  """
  unknown = [arm for arm in arms if arm not in BOOTSTRAP_ARMS]
  if unknown:
    raise KeyError(f'arm {unknown} is not in the interval check; expected {BOOTSTRAP_ARMS}')
  frame = covariates.select(COVARIATES)
  jobs = list(enumerate(np.random.SeedSequence(seed).spawn(n_rep)))
  fn = partial(_interval_rows, frame, tuple(arms), n_boot)
  return _to_frame(_map(fn, jobs, workers), INTERVAL_SCHEMA).sort('arm', 'rep')


def summarize_interval_check(df: pl.DataFrame) -> pl.DataFrame:
  """By arm: in-loop and bootstrap coverage with their MC SEs, the SD of the estimates, the mean
  in-loop SE and the mean bootstrap SD. Sorted by arm."""
  n_ok = pl.col('estimate').count().cast(pl.Float64)
  n_boot_ok = pl.col('covered_boot').count().cast(pl.Float64)
  return (
    df.group_by('scenario', 'arm')
    .agg(
      pl.len().alias('n_reps'),
      pl.col('error').is_not_null().sum().alias('n_failed'),
      pl.col('n_boot').max().alias('n_boot'),
      pl.col('n_boot_failed').sum().alias('n_boot_failed'),
      pl.col('n_boot_dropped').sum().alias('n_boot_dropped'),
      *_coverage_stats(pl.col('covered'), n_ok, ('coverage_in_loop', 'mc_se_in_loop')),
      *_coverage_stats(pl.col('covered_boot'), n_boot_ok, ('coverage_boot', 'mc_se_boot')),
      pl.col('estimate').std().alias('sd'),
      pl.col('se').mean().alias('mean_se'),
      pl.col('boot_sd').mean().alias('mean_boot_sd'),
    )
    .sort('scenario', 'arm')
  )


# --- Timing (plan Task 16, Step 5a) -------------------------------------------------------------


def _seconds(fn: Callable[[], object]) -> float:
  start = time.perf_counter()
  fn()
  return time.perf_counter() - start


def time_steps(
  covariates: pl.DataFrame, seed: int, *, a5_settings: A5Settings = A5_SETTINGS
) -> pl.DataFrame:
  """Wall seconds of one scenario-(a) replication: the draw, each arm A0-A5 once, and one
  bootstrap replicate that refits A2 and A3. Runs in this process, one step at a time."""
  frame = covariates.select(COVARIATES)
  child = np.random.SeedSequence(seed).spawn(1)[0]
  start = time.perf_counter()
  data, replicate = draw_replicate('a', frame, child)
  steps = [('draw scenario (a)', time.perf_counter() - start)]
  for arm in ('A0', 'A1', 'A2', 'A3', 'A4'):
    steps.append((arm, _seconds(lambda arm=arm: ARMS[arm](replicate, a5_settings))))
  label = (
    f'A5: NUTS {a5_settings.num_warmup}/{a5_settings.num_samples}/{a5_settings.num_chains} '
    'chains, then Bayesian bootstrap'
  )
  steps.append((label, _seconds(lambda: ARMS['A5'](replicate, a5_settings))))
  seen = analyst_frame(frame, data)
  boot = _seconds(lambda: _boot_estimates(data, seen, BOOTSTRAP_ARMS, 1, 0))
  steps.append(('one bootstrap replicate refitting A2 and A3', boot))
  return pl.DataFrame(steps, schema={'step': pl.String, 'seconds': pl.Float64}, orient='row')


def _no_rows(job) -> list[dict]:
  return []


def pilot_throughput(
  covariates: pl.DataFrame,
  seed: int,
  workers: int,
  *,
  a5_settings: A5Settings = A5_SETTINGS,
  core_reps: int = 1000,
  a5_reps: int = 200,
  check_reps: int = 200,
  check_boot: int = 500,
) -> pl.DataFrame:
  """Time short batches in one pool of `workers` processes and project the planned jobs.

  The pool starts first, with empty jobs, and that start-up time is recorded. The pilots then
  run in the warm pool, so their time per unit excludes start-up. A projection is one start-up
  plus the time per unit times the planned units. Core assumes scenarios cost as much as (a).
  """
  frame = covariates.select(COVARIATES)
  core_arms = ('A0', 'A1', 'A2', 'A3', 'A4')
  check_pilot_boot = 50
  # (job, function, replications, pilot units, planned units)
  pilots = [
    (
      'core: A0-A4, 4 scenarios',
      partial(_replicate_rows, 'a', frame, core_arms, a5_settings),
      25 * workers,
      25 * workers,
      4 * core_reps,
    ),
    (
      'A5: scenarios a and b',
      partial(_replicate_rows, 'a', frame, ('A5',), a5_settings),
      workers,
      workers,
      2 * a5_reps,
    ),
    (
      f'interval check: {check_reps} reps x {check_boot} draws, A2 and A3',
      partial(_interval_rows, frame, BOOTSTRAP_ARMS, check_pilot_boot),
      workers,
      workers * check_pilot_boot,
      check_reps * check_boot,
    ),
  ]
  rows = []
  with _pool(workers) as pool:
    startup = _seconds(lambda: _map(_no_rows, list(range(workers)), workers, pool))
    for job, fn, n_rep, units, planned in pilots:
      jobs = list(enumerate(np.random.SeedSequence(seed).spawn(n_rep)))
      wall = _seconds(lambda fn=fn, jobs=jobs: _map(fn, jobs, workers, pool))
      projected = startup + wall / units * planned
      rows.append((job, units, wall, wall / units, planned, projected / 3600))
  schema = {
    'job': pl.String,
    'pilot_units': pl.Int64,
    'pilot_wall_seconds': pl.Float64,
    'seconds_per_unit': pl.Float64,
    'planned_units': pl.Int64,
    'projected_hours': pl.Float64,
  }
  table = pl.DataFrame(rows, schema=schema, orient='row')
  return table.with_columns(pl.lit(workers).alias('workers'), pl.lit(startup).alias('startup_s'))


# --- Output ---------------------------------------------------------------------------------


def _git(*args: str) -> str | None:
  """Run git at the repository root, so pathspecs such as `src` resolve from there."""
  try:
    done = subprocess.run(['git', *args], capture_output=True, text=True, cwd=REPO_ROOT)
  except OSError:
    return None
  return done.stdout.strip() if done.returncode == 0 else None


def provenance(
  argv: Sequence[str], *, seed: int, workers: int, a5_settings: A5Settings | None = None
) -> dict[str, str]:
  """Header lines for an output table: command, seed, git SHA, package versions, settings."""
  sha = _git('rev-parse', 'HEAD') or 'unknown'
  dirty = _git('status', '--porcelain', '--', 'src', 'scripts', 'pyproject.toml', 'uv.lock')
  packages = ', '.join(f'{name} {version(name)}' for name in PACKAGES)
  header = {
    'Command': f'`uv run python {" ".join(argv)}`',
    'Seed': f'{seed} (`SeedSequence({seed}).spawn(reps)`: replication r uses child r)',
    'Git SHA': f'{sha}' + (' (uncommitted changes in src or scripts)' if dirty else ''),
    'Packages': f'Python {platform.python_version()}, {packages}',
    'Workers': str(workers),
  }
  if a5_settings is not None:
    header['A5 sampler'] = (
      f'num_warmup={a5_settings.num_warmup}, num_samples={a5_settings.num_samples}, '
      f'num_chains={a5_settings.num_chains} (chains run one after another)'
    )
  return header


def _cell(value) -> str:
  if value is None:
    return 'n/a'
  if isinstance(value, float):
    return 'n/a' if math.isnan(value) else f'{value:.4f}'
  return str(value)


def markdown_table(df: pl.DataFrame) -> str:
  lines = ['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * df.width]
  lines += ['| ' + ' | '.join(_cell(v) for v in row) + ' |' for row in df.iter_rows()]
  return '\n'.join(lines)


IN_LOOP_RULE = (
  'normal 95%, estimate -/+ 1.96 se. A0-A4: se = sqrt(s_t^2 / n_t + se_if^2) from `arms.att`, '
  'the nuisance models treated as known (plan F4). A5: se is the SD over posterior draws d of '
  'the ATT draw sum_i w_di (y_i - mu_d(X_i)) over members, with w_d the Dirichlet(1, ..., 1) '
  'weights of `a5_control_mean` (Bayesian bootstrap over members). It includes the posterior '
  "uncertainty of the outcome model and the bootstrap spread of the members' outcomes about "
  "their model means (outcome noise and effect variation). The members' covariate variation "
  'cancels within each draw, as it does in the error against the ATT. A5B (the two-part model) '
  "forms its interval the same way, with the two-part model's mu_d(X_i)."
)
LABELS = (
  'Units are $1,000s (1982 dollars). Truth columns are *simulated truth*: the ATT over each '
  "replication's simulated members. Bias, SD, coverage and their MC SEs are Monte Carlo "
  '*estimate*s. Scenario forms and coefficients are *assumption*s (DESIGN_MEMO.md, "Simulation '
  'scenarios"). The simulation does not trim (plan F5).'
)


def _header_lines(title: str, header: dict[str, str]) -> list[str]:
  lines = [f'# {title}', '']
  lines += [f'- **{key}:** {value}' for key, value in header.items()]
  return [*lines, f'- **Labels:** {LABELS}', '']


def _drops_section(df: pl.DataFrame) -> list[str]:
  a3 = df.filter(pl.col('arm').eq('A3') & pl.col('error').is_null())
  lines = ['## A3 fallback drops', '']
  if a3.is_empty():
    return [*lines, 'A3 did not run.', '']
  drops = a3.group_by('scenario', 'dropped').agg(pl.len().alias('reps')).sort('scenario', 'dropped')
  if drops.filter(pl.col('dropped').ne('')).is_empty():
    return [*lines, 'None: A3 kept every term of phi in every replication.', '']
  drops = drops.with_columns(pl.col('dropped').replace('', '(none)'))
  return [*lines, markdown_table(drops), '']


def _a5_section(df: pl.DataFrame) -> list[str]:
  a5 = df.filter(pl.col('arm').is_in(A5_ARMS) & pl.col('error').is_null())
  if a5.is_empty():
    return []
  table = (
    a5.group_by('scenario', 'arm')
    .agg(
      pl.len().alias('reps'),
      pl.col('max_rhat').max().alias('worst_rhat'),
      pl.col('max_rhat').gt(1.01).sum().alias('reps_rhat_over_1.01'),
      pl.col('min_bulk_ess').min().alias('lowest_bulk_ess'),
      pl.col('n_divergences').sum().alias('divergences'),
    )
    .sort('scenario', 'arm')
  )
  return ['## A5 sampler diagnostics', '', markdown_table(table), '']


def _failures_section(df: pl.DataFrame) -> list[str]:
  failed = df.filter(pl.col('error').is_not_null())
  if failed.is_empty():
    return []
  table = failed.group_by('scenario', 'arm', 'error').agg(pl.len().alias('reps'))
  return ['## Failed replications', '', markdown_table(table.sort('scenario', 'arm', 'error')), '']


def _write(out: Path, df: pl.DataFrame, lines: list[str], notes: str | None) -> None:
  out = Path(out)
  out.parent.mkdir(parents=True, exist_ok=True)
  df.write_parquet(out.with_suffix('.parquet'))
  if notes:
    # Two levels down, so a note's own title and sections sit under "## Notes".
    nested = [f'##{line}' if line.startswith('#') else line for line in notes.strip().splitlines()]
    lines = [*lines, '## Notes', '', *nested, '']
  out.with_suffix('.md').write_text('\n'.join(lines))


def write_run(
  out: Path, df: pl.DataFrame, header: dict[str, str], title: str, notes: str | None = None
) -> None:
  """Write `out`.parquet (the replication rows) and `out`.md (header, summary, drops, A5)."""
  lines = [*_header_lines(title, {**header, 'In-loop interval': IN_LOOP_RULE})]
  lines += ['## Summary by scenario and arm', '', markdown_table(summarize(df)), '']
  lines += _drops_section(df) + _a5_section(df) + _failures_section(df)
  _write(out, df, lines, notes)


def write_timing(
  out: Path,
  steps: pl.DataFrame,
  checks: pl.DataFrame,
  pilots: pl.DataFrame | None,
  header: dict[str, str],
  title: str,
) -> None:
  """Write `out`.md: one-replication timings, pilot throughput and the memo checks."""
  lines = _header_lines(title, header)
  lines += ['## One scenario-(a) replication, one step at a time (seconds)', '']
  lines += [markdown_table(steps), '']
  if pilots is not None:
    lines += ['## Pilot batches with worker processes, projected to the planned jobs', '']
    lines += [markdown_table(pilots), '']
  lines += ['## Simulator checks against the memo (covariates only, no outcomes)', '']
  lines += [markdown_table(checks), '']
  out = Path(out)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.with_suffix('.md').write_text('\n'.join(lines))


def write_interval_check(
  out: Path, df: pl.DataFrame, header: dict[str, str], title: str, notes: str | None = None
) -> None:
  """Write `out`.parquet and `out`.md: bootstrap coverage beside the in-loop coverage."""
  boot_rule = (
    'stratified bootstrap within members and comparison men (`bootstrap.stratified_bootstrap`), '
    'the arm refit in each replicate, 95% percentile interval of the ATT draws'
  )
  lines = _header_lines(
    title, {**header, 'In-loop interval': IN_LOOP_RULE, 'Bootstrap interval': boot_rule}
  )
  lines += ['## Coverage', '', markdown_table(summarize_interval_check(df)), '']
  lines += _failures_section(df)
  _write(out, df, lines, notes)
