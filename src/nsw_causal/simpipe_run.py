"""Stage 6 runner: phase 1 (trimming) and phase 2 (the pipeline) in resumable chunked part files.

Spec `specs/nsw-benchmark-stage6-simulation.md`, "Build", "Seeds" and "Failures".

Seeds. Replication r uses `simulate_low.replication_seed(root, r)`, split by spawn key: the data
draw (slot 0), the arm split (1), the two BART seeds (2 and 3, "two seeds spawned from its
seed") and the bootstrap (4). Phase 2 rebuilds the data draw from the seed, so phase 1 stores
only the trimming summaries, and phase 2 refuses to run when the redrawn `s` or the scenario's
scale differs from what phase 1 stored.

Resume. Replications run in chunks of consecutive reps. Each chunk is written to its own part
file, through a temporary name and a rename, so a part file is complete or absent. A run skips
every chunk whose files exist, so rerunning the same command resumes from the last chunk written
and gives the same rows as one uninterrupted run.

Failures. An empty region at some q (`trim.OverlapError` from `region_from_shares`) gives that q
failure rows through `replication_rows(..., region=None)`. The replication is not redrawn: its
rep keeps its rows, marked failed. Any other error stops the run.

Pilots. `pilot_k` runs the covariate-only k pilot (spec, "The low-overlap knob") and `search_k`
searches k on `a_low`'s median Kish ESS. `time_pipeline` times phase 1 and phase 2 in one warm
pool and projects the hours of each scenario. Pilot replications are children
`PILOT_FIRST_CHILD`, `PILOT_FIRST_CHILD + 1`, ..., apart from the main run's 0 to 999.

Workers are spawned processes (`simrun._pool`). The thread variables of `scripts/nsw_sim.py` are
set while the pool runs, so each worker starts single-threaded. Nothing here turns on
`jax_enable_x64` (bartz refuses it). No outcome is read: the y are drawn from the seed.
"""

import hashlib
import math
import os
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from nsw_causal import simrun
from nsw_causal.arms import att, kish_ess
from nsw_causal.design import CONFIG
from nsw_causal.nsw import SAMPLE_DTYPE
from nsw_causal.simpipe_stat import (
  ARMS6,
  FAILURES,
  READING_KEYS,
  ROW_COLUMNS,
  VERDICT_KEYS,
  _Arms,
  _unpack,
  replication_rows,
  sim_retained_frame,
)
from nsw_causal.simpipe_trim import (
  C_CPS,
  Q_STABILITY,
  BartSettings,
  TrimShares,
  bart_frame,
  fit_and_check,
  region_from_shares,
)
from nsw_causal.simulate_low import (
  BART_SLOTS,
  BOOT_SLOT,
  N_REP,
  PILOT_FIRST_CHILD,
  ROOT_SEED,
  SCENARIO_BASE,
  arm_split,
  draw_replication,
  replication_seed,
  scenario_k,
)
from nsw_causal.trim import MembershipFit, OverlapError, fit_membership_bart, retained_region

# As in `scripts/nsw_sim.py`: set for spawned workers, so N workers do not fight over cores.
THREAD_VARIABLES = (
  'OMP_NUM_THREADS',
  'OPENBLAS_NUM_THREADS',
  'MKL_NUM_THREADS',
  'VECLIB_MAXIMUM_THREADS',
)
XLA_SINGLE_THREAD = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'

PHASE1_META_SCHEMA: dict[str, pl.DataType] = {
  'rep': pl.Int64,
  'name': pl.String,
  # The scale applied to the draw, `scenario_k(name, k_low)`: k_low for the low-overlap
  # scenarios, 1.0 for scenario `a`.
  'k': pl.Float64,
  'doubled': pl.Boolean,
  # `TrimResult.changed_nsw`: the NSW count of the one stability check, on the fits at the
  # original settings. When `doubled`, it is the count (above 5) that triggered the doubling,
  # not a count for the doubled fits. Null when either region at q = 0.5 was empty.
  'changed_nsw': pl.Int64,
  'ndpost': pl.Int64,  # the settings of the kept fits: doubled when `doubled`
  'nskip': pl.Int64,
  'chains': pl.Int64,
  'n_draws': pl.Int64,
  'seed_first': pl.Int64,  # BART seed of fit 0, which defines the region
  'seed_second': pl.Int64,
}

_INT_COLUMNS = ('rep', 'n_treated', 'n_control', 'n_comparison', 'n_boot', 'n_boot_failed')
_STRING_COLUMNS = ('scenario', 'arm', 'error', *VERDICT_KEYS)
_BOOL_COLUMNS = tuple(key for key in READING_KEYS if key != 'std_diff')


def _row_dtype(column: str) -> pl.DataType:
  if column in _INT_COLUMNS:
    return pl.Int64
  if column in _STRING_COLUMNS:
    return pl.String
  if column in _BOOL_COLUMNS:
    return pl.Boolean
  return pl.Float64


# Fixed, so a chunk of failure rows (all nulls) has the same schema as any other chunk.
PHASE2_SCHEMA: dict[str, pl.DataType] = {column: _row_dtype(column) for column in ROW_COLUMNS}

_KEY_ORDER = ('rep', 'q', 'arm', 'fit', 'row')

# The q values each scenario runs in phase 2 (spec, "The q grid").
SCENARIO_QS: dict[str, tuple[float, ...]] = {
  'a': (0.5,),
  'a_low': (0.25, 0.5, 0.75),
  'e_low': (0.5,),
}
N_BOOT = 999  # bootstrap replicates per replication-q (spec, "Intervals")
MAIN_SETTINGS: BartSettings | None = BartSettings(2000, 2000, 4)  # the freeze setting, plan D6

# The k pilot (spec, "The low-overlap knob").
ESS_TARGET = 156.2  # the real median Kish ESS of A2's odds weights on R (*estimate*)
ESS_BAND = (140.0, 175.0)
REAL_R_COUNTS = {'treated': 154, 'control': 204, 'comparison': 3979}  # the real R, for context
PILOT_FAIL_MAX = 0.05  # a k is rejected when more than this share of its replications fail
K_GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
PILOT_REPS = 50
MAX_BISECT = 6
PILOT_SCENARIOS = ('a_low', 'e_low')
BUDGET_HOURS = 24.0  # the budget of each scenario's run, phase 1 and phase 2 together

_clock = time.perf_counter  # the timing pilot's clock (replaced in tests)


# --- Workers and part files -----------------------------------------------------------------


@contextmanager
def _single_thread_env() -> Iterator[None]:
  """Set the thread variables for spawned children, then restore the parent's environment."""
  saved = {name: os.environ.get(name) for name in (*THREAD_VARIABLES, 'XLA_FLAGS')}
  try:
    for name in THREAD_VARIABLES:
      os.environ.setdefault(name, '1')
    flags = os.environ.get('XLA_FLAGS', '')
    if 'intra_op_parallelism_threads' not in flags:
      os.environ['XLA_FLAGS'] = f'{flags} {XLA_SINGLE_THREAD}'.strip()
    yield
  finally:
    for name, value in saved.items():
      if value is None:
        os.environ.pop(name, None)
      else:
        os.environ[name] = value


@contextmanager
def _workers(workers: int) -> Iterator:
  """No pool for one worker. Otherwise a spawned pool whose workers start single-threaded."""
  if workers <= 1:
    yield None
    return
  with _single_thread_env(), simrun._pool(workers) as pool:
    yield pool


def _map(fn: Callable, jobs: list, pool) -> list:
  if pool is None:
    return [fn(job) for job in jobs]
  return list(pool.map(fn, jobs))


def _chunks(reps: Sequence[int], chunk: int) -> list[list[int]]:
  if chunk < 1:
    raise ValueError(f'chunk must be at least 1, got {chunk}')
  reps = list(reps)
  return [reps[i : i + chunk] for i in range(0, len(reps), chunk)]


def _write(frame: pl.DataFrame, path: Path) -> None:
  """Write through a temporary name that no part glob matches, then rename."""
  tmp = path.with_name(f'.{path.name}.tmp')
  frame.write_parquet(tmp)
  os.replace(tmp, path)


def _run_chunks(
  reps: Sequence[int],
  chunk: int,
  workers: int,
  max_chunks: int | None,
  paths: Callable[[int], tuple[Path, ...]],
  job: Callable,
  write: Callable[[list, tuple[Path, ...]], None],
  *,
  on_chunk: Callable[[list[int], list, float, int, int], None] | None = None,
  stop_file: Path | None = None,
) -> None:
  """Run `job` on each chunk whose files are not all present, and write it.

  `max_chunks` counts only the chunks run here, never the chunks skipped. `on_chunk(block,
  results, seconds, chunks_done, chunks_total)` runs after each chunk is written: `seconds` is
  the chunk's job map plus write, `chunks_done` counts the chunks run here, and `chunks_total`
  counts the chunks not skipped at the start. When `stop_file` exists before a chunk starts, the
  run returns, so a resume skips the finished chunks.
  """
  blocks = _chunks(reps, chunk)
  total = sum(not all(path.exists() for path in paths(block[0])) for block in blocks)
  done = 0
  with _workers(workers) as pool:
    for block in blocks:
      if max_chunks is not None and done >= max_chunks:
        return
      targets = paths(block[0])
      if all(path.exists() for path in targets):
        continue
      if stop_file is not None and stop_file.exists():
        return
      started = time.perf_counter()
      results = _map(job, block, pool)
      write(results, targets)
      done += 1
      if on_chunk is not None:
        on_chunk(block, results, time.perf_counter() - started, done, total)


def progress_line(
  kind: str,
  name: str,
  block: Sequence[int],
  results: list,
  seconds: float,
  chunks_done: int,
  chunks_total: int,
  elapsed: float,
) -> str:
  """One log line of `key=value` fields for a finished chunk (no clock read, no newline).

  `kind` is `phase1` (`results` are `(meta, long)` pairs) or `phase2` (lists of row dicts).
  The ETA is the chunks left times the mean seconds per chunk so far (`elapsed / chunks_done`).
  """
  mean = elapsed / chunks_done
  fields = [
    kind,
    name,
    f'reps={block[0]}-{block[-1]}',
    f'chunk={chunks_done}/{chunks_total}',
    f'sec={seconds:.1f}',
    f'elapsed_h={elapsed / 3600:.2f}',
    f'eta_h={(chunks_total - chunks_done) * mean / 3600:.2f}',
  ]
  if kind == 'phase1':
    metas = [meta for meta, _ in results]
    fields.append(f'doubled={sum(bool(meta["doubled"]) for meta in metas)}')
    fields.append(f'empty_region={sum(meta["changed_nsw"] is None for meta in metas)}')
  else:
    rows = [row for rep_rows in results for row in rep_rows]
    failed = sum(row['error'] is not None for row in rows)
    boot = [row['n_boot_failed'] for row in rows if row.get('n_boot_failed') is not None]
    fields.append(f'failed={failed}')
    fields.append(f'fail_share={failed / len(rows) if rows else 0.0:.3f}')
    fields.append(f'boot_failed_max={max(boot, default=0)}')
    fields.append(f'boot_failed_over9={sum(n > 9 for n in boot)}')
  return ' '.join(fields)


def _logger(kind: str, name: str, log: Path | None) -> Callable | None:
  """An `on_chunk` that appends `progress_line` to `log` and prints it; None without a log."""
  if log is None:
    return None
  started = time.perf_counter()

  def on_chunk(block, results, seconds, chunks_done, chunks_total) -> None:
    elapsed = time.perf_counter() - started
    line = progress_line(kind, name, block, results, seconds, chunks_done, chunks_total, elapsed)
    with open(log, 'a') as handle:
      handle.write(line + '\n')
      handle.flush()
      os.fsync(handle.fileno())
    print(line, flush=True)

  return on_chunk


def merge_parts(part_dir: Path, pattern: str = 'part-*.parquet') -> pl.DataFrame:
  """Every part file in `part_dir` matching `pattern`, sorted by `rep` (then `q`, `arm`, `fit`,
  `row` where present). Raises `ValueError` when a key appears twice."""
  paths = sorted(Path(part_dir).glob(pattern))
  if not paths:
    raise FileNotFoundError(f'no {pattern} in {part_dir}')
  frame = pl.concat([pl.read_parquet(path) for path in paths], how='vertical')
  key = [column for column in _KEY_ORDER if column in frame.columns]
  repeated = frame.select(key).filter(pl.struct(key).is_duplicated())
  if repeated.height:
    raise ValueError(f'{repeated.height} rows repeat a key {key} in {part_dir}: {repeated.head(3)}')
  return frame.sort(key)


def manifest(paths: Sequence[Path], root: Path | None = None) -> str:
  """`<sha256>  <path>` lines for `shasum -a 256 -c`, sorted by path.

  Each path is written relative to `root` (run the check from `root`), or as given.
  """
  entries = []
  for path in paths:
    path = Path(path)
    name = path.relative_to(root) if root is not None else path
    with path.open('rb') as handle:
      digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    entries.append((name.as_posix(), digest))
  return ''.join(f'{digest}  {name}\n' for name, digest in sorted(entries))


# --- Phase 1 --------------------------------------------------------------------------------


def _long(rep: int, fit_id: int, shares: TrimShares, s: np.ndarray) -> pl.DataFrame:
  """One fit's stored summaries, one line per covariate row, sorted by `row`."""
  return (
    pl.DataFrame(
      {
        'rep': pl.Series([rep] * s.size, dtype=pl.Int64),
        'fit': pl.Series([fit_id] * s.size, dtype=pl.Int8),
        'row': shares.rows.get_column('row').cast(pl.UInt32),
        'count': pl.Series(shares.count.astype(np.int32), dtype=pl.Int32),
        'mean': pl.Series(shares.mean),  # the fit's own dtype
      }
    )
    .with_columns(pl.Series('s', s[shares.rows.get_column('row').to_numpy()]))
    .select('rep', 'fit', 'row', 's', 'count', 'mean')
    .sort('row')
  )


def phase1_replication(
  covariates: pl.DataFrame,
  name: str,
  k_low: float,
  rep: int,
  root: int,
  settings: BartSettings,
  fitter: Callable[..., MembershipFit] = fit_membership_bart,
) -> tuple[dict, pl.DataFrame]:
  """Draw replication `rep` of scenario `name`, fit BART twice and apply the stability rule.

  Returns the meta (`PHASE1_META_SCHEMA`) and the long frame `rep, fit, row, s, count, mean`:
  fit 0 is the first seed's fit, which defines the region; `mean` keeps the fit's dtype.
  """
  covariates = covariates.select(simrun.COVARIATES)
  seed = replication_seed(root, rep)
  data = draw_replication(covariates, name, k_low, seed)
  s = np.asarray(data.s, dtype=bool)
  seeds = tuple(simrun._int_seed(seed, slot) for slot in BART_SLOTS)
  result = fit_and_check(bart_frame(covariates, s), seeds, settings, fitter=fitter)
  meta = {
    'rep': rep,
    'name': name,
    'k': scenario_k(name, k_low),
    'doubled': result.doubled,
    'changed_nsw': result.changed_nsw,
    'ndpost': result.settings.ndpost,
    'nskip': result.settings.nskip,
    'chains': result.settings.chains,
    'n_draws': result.first.n_draws,
    'seed_first': seeds[0],
    'seed_second': seeds[1],
  }
  long = pl.concat([_long(rep, 0, result.first, s), _long(rep, 1, result.second, s)])
  return meta, long


def _phase1_job(covariates, name, k_low, root, settings, fitter, rep):
  return phase1_replication(covariates, name, k_low, rep, root, settings, fitter)


def run_phase1(
  covariates: pl.DataFrame,
  name: str,
  k_low: float,
  reps: Sequence[int],
  root: int,
  settings: BartSettings,
  out_dir: Path,
  *,
  chunk: int = 25,
  workers: int = 1,
  fitter: Callable[..., MembershipFit] = fit_membership_bart,
  max_chunks: int | None = None,
  log: Path | None = None,
  stop_file: Path | None = None,
) -> None:
  """Write `out_dir/<name>/part-<first:04d>.parquet` and `meta-<first:04d>.parquet` per chunk.

  A chunk is skipped only when both its files exist. `max_chunks` stops after that many chunks
  are run in this call (skipped chunks do not count). `log` gets a `progress_line` per chunk
  and `stop_file` ends the run before the next chunk, as in `_run_chunks`.
  """
  covariates = covariates.select(simrun.COVARIATES)
  target = Path(out_dir) / name
  target.mkdir(parents=True, exist_ok=True)

  job = partial(_phase1_job, covariates, name, k_low, root, settings, fitter)
  _run_chunks(
    reps,
    chunk,
    workers,
    max_chunks,
    partial(_phase1_paths, target),
    job,
    _write_phase1,
    on_chunk=_logger('phase1', name, log),
    stop_file=stop_file,
  )


def _write_phase1(results: list, files: tuple[Path, ...]) -> None:
  part, meta = files
  _write(pl.concat([long for _, long in results]), part)
  _write(pl.DataFrame([m for m, _ in results], schema=PHASE1_META_SCHEMA), meta)


def _bart_rows(s: np.ndarray) -> pl.DataFrame:
  """`sample, row` as `bart_frame` labels them, in the fitter's order (sorted by sample, row)."""
  return pl.DataFrame(
    {
      'sample': pl.Series(np.where(s, 'treated', 'cps'), dtype=pl.String).cast(SAMPLE_DTYPE),
      'row': pl.Series(np.arange(s.size), dtype=pl.UInt32),
    }
  ).sort('sample', 'row')


def load_shares(out_dir: Path, name: str, rep: int) -> tuple[dict, TrimShares, np.ndarray]:
  """The meta, fit 0's `TrimShares` and the stored `s` (in covariate-row order) of `rep`.

  The rep is found in whichever chunk holds it. `rows` is rebuilt from the stored `s` as
  `bart_frame` labels them, so the shares rebuild the region exactly (`region_from_shares`).
  """
  folder = Path(out_dir) / name
  meta = pl.scan_parquet(folder / 'meta-*.parquet').filter(pl.col('rep').eq(rep)).collect()
  if meta.height != 1:
    raise ValueError(f'phase 1 in {folder} holds {meta.height} meta rows for rep {rep}')
  meta_row = meta.row(0, named=True)
  long = (
    pl.scan_parquet(folder / 'part-*.parquet')
    .filter(pl.col('rep').eq(rep) & pl.col('fit').eq(0))
    .collect()
    .sort('row')
  )
  n = long.height
  if not np.array_equal(long.get_column('row').to_numpy(), np.arange(n)):
    raise ValueError(f'phase 1 rows of rep {rep} are not 0..{n - 1} once each')
  s = long.get_column('s').to_numpy().astype(bool)
  rows = _bart_rows(s)
  order = rows.get_column('row').to_numpy()
  shares = TrimShares(
    rows=rows,
    count=long.get_column('count').to_numpy()[order],
    n_draws=meta_row['n_draws'],
    mean=long.get_column('mean').to_numpy()[order],
    seed=meta_row['seed_first'],
  )
  return meta_row, shares, s


# --- Phase 2 --------------------------------------------------------------------------------


def phase2_replication(
  covariates: pl.DataFrame,
  name: str,
  k_low: float,
  qs: Sequence[float],
  root: int,
  n_boot: int,
  phase1_dir: Path,
  rep: int,
) -> list[dict]:
  """Rows of `rep` at every q in `qs`, one per arm: the data redrawn, the region from phase 1.

  Raises `RuntimeError` when the stored scale differs from `scenario_k(name, k_low)` or the
  redrawn `s` differs from the stored `s`.
  """
  meta, shares, stored_s = load_shares(phase1_dir, name, rep)
  k = scenario_k(name, k_low)
  if meta['k'] != k:
    raise RuntimeError(f'rep {rep}: phase 1 stored k = {meta["k"]}, phase 2 runs k = {k}')
  seed = replication_seed(root, rep)
  data = draw_replication(covariates, name, k_low, seed)
  if not np.array_equal(np.asarray(data.s, dtype=bool), stored_s):
    raise RuntimeError(f'rep {rep}: the redrawn s differs from the s stored in phase 1')
  treated = arm_split(data.s, seed)
  boot_seed = simrun._int_seed(seed, BOOT_SLOT)
  rows: list[dict] = []
  for q in qs:
    try:
      region = region_from_shares(shares, C_CPS, q)
    except OverlapError:
      region = None
    meta_q = {'scenario': name, 'k': k, 'rep': rep, 'q': q}
    rows += replication_rows(meta_q, covariates, data, treated, region, n_boot, boot_seed)
  return rows


def run_phase2(
  covariates: pl.DataFrame,
  name: str,
  k_low: float,
  qs: Sequence[float],
  reps: Sequence[int],
  root: int,
  n_boot: int,
  phase1_dir: Path,
  out_dir: Path,
  *,
  chunk: int = 25,
  workers: int = 1,
  max_chunks: int | None = None,
  log: Path | None = None,
  stop_file: Path | None = None,
) -> None:
  """Write `out_dir/<name>/parts/part-<first:04d>.parquet` per chunk: one row per rep x q x arm.

  Columns and dtypes are `PHASE2_SCHEMA`. Chunks already written are skipped; `max_chunks` stops
  after that many chunks are run in this call. `log` and `stop_file` act as in `run_phase1`.
  """
  covariates = covariates.select(simrun.COVARIATES)
  target = Path(out_dir) / name / 'parts'
  target.mkdir(parents=True, exist_ok=True)

  def paths(first: int) -> tuple[Path]:
    return (target / f'part-{first:04d}.parquet',)

  def write(results: list, files: tuple[Path, ...]) -> None:
    rows = [row for rep_rows in results for row in rep_rows]
    _write(simrun._to_frame(rows, PHASE2_SCHEMA).sort('rep', 'q', 'arm'), files[0])

  job = partial(
    phase2_replication, covariates, name, k_low, tuple(qs), root, n_boot, Path(phase1_dir)
  )
  _run_chunks(
    reps,
    chunk,
    workers,
    max_chunks,
    paths,
    job,
    write,
    on_chunk=_logger('phase2', name, log),
    stop_file=stop_file,
  )


# --- The k pilot ----------------------------------------------------------------------------

_PILOT_NAME = {base: name for name, base in SCENARIO_BASE.items() if name in PILOT_SCENARIOS}


def pilot_replication(
  covariates: pl.DataFrame,
  base: str,
  k: float,
  seed: np.random.SeedSequence,
  settings: BartSettings,
  fitter: Callable[..., MembershipFit] = fit_membership_bart,
) -> dict:
  """One k-pilot replication of base scenario `base` ('a' or 'e') with its index scaled by `k`.

  The data are drawn as `a_low` or `e_low` at k_low = `k`. One BART fit (the seed of the first
  BART slot, no stability check) gives the region at q = 0.5. On that region, as phase 2 does:
  `ess` is the Kish ESS of A2's odds weights over the retained comparison men (A2 fitted against
  the retained treated men), `n_treated`, `n_control` and `n_comparison` are the retained counts,
  `tau_r` is the *simulated truth*, and `err_A2`, `err_A6` are each arm's estimate minus `tau_r`.

  A replication fails to trim (spec, "The low-overlap knob") when the region is empty or holds no
  man of some group (`trim.OverlapError`, `simpipe_stat.EmptyGroupError`, both in
  `simpipe_stat.FAILURES`): `failed` is True, `error` gives the reason, and the other fields are
  NaN or None. An arm whose fit raises one of `simrun.ARM_FAILURES` or `LinAlgError` does not
  fail the replication: `fail_<arm>` is True and its error is NaN (and `ess` when the arm is A2),
  as phase 2 gives a failed arm its own row. Any other error propagates.
  """
  covariates = covariates.select(simrun.COVARIATES)
  data = draw_replication(covariates, _PILOT_NAME[base], k, seed)
  nan = math.nan
  out: dict = {'base': base, 'k': k, 'failed': False, 'error': None, 'ess': nan}
  out |= {'n_treated': None, 'n_control': None, 'n_comparison': None, 'tau_r': nan}
  out |= {f'err_{arm}': nan for arm in ARMS6} | {f'fail_{arm}': False for arm in ARMS6}
  try:
    fit = fitter(
      bart_frame(covariates, data.s),
      CONFIG.bart_covariates,
      simrun._int_seed(seed, BART_SLOTS[0]),
      ndpost=settings.ndpost,
      nskip=settings.nskip,
      chains=settings.chains,
    )
    region = retained_region(fit, C_CPS, Q_STABILITY)
    treated = arm_split(data.s, seed)
    frame, y, tau_r = sim_retained_frame(covariates, data, treated, region)
  except FAILURES as error:
    return out | {'failed': True, 'error': f'{type(error).__name__}: {error}'}
  arms = _Arms(frame, y)
  t, c, kept = _unpack(arms.groups)
  out |= {'n_treated': int(t.size), 'n_control': int(c.size), 'n_comparison': int(kept.size)}
  out['tau_r'] = tau_r
  for arm in ARMS6:
    try:
      arm_fit = arms.fit(arm, t, kept)
    except _ARM_FIT_FAILURES:
      out[f'fail_{arm}'] = True
      continue
    if arm == 'A2':
      out['ess'] = kish_ess(arm_fit.weights)
    out[f'err_{arm}'] = att(arms.outcome(arm, t), arm_fit)[0] - tau_r
  return out


_ARM_FIT_FAILURES = (*simrun.ARM_FAILURES, np.linalg.LinAlgError)


def _pilot_job(covariates, base, k, root, settings, fitter, index):
  seed = replication_seed(root, PILOT_FIRST_CHILD + index)
  return pilot_replication(covariates, base, k, seed, settings, fitter) | {
    'rep': PILOT_FIRST_CHILD + index
  }


def _median(values: np.ndarray) -> float:
  return float(np.median(values)) if values.size else math.nan


def _finite(rows: list[dict], key: str) -> np.ndarray:
  values = np.array([row[key] for row in rows], dtype=np.float64)
  return values[np.isfinite(values)]


def _summary(name: str, rows: list[dict]) -> dict:
  """Medians, percentiles and errors over the replications that trimmed (each over its finite
  values: a failed arm has none); the fail shares over all replications."""
  ok = [row for row in rows if not row['failed']]
  ess = _finite(ok, 'ess')
  out = {
    f'{name}_median_ess': _median(ess),
    f'{name}_ess_p10': float(np.percentile(ess, 10)) if ess.size else math.nan,
    f'{name}_ess_p90': float(np.percentile(ess, 90)) if ess.size else math.nan,
  }
  for group in REAL_R_COUNTS:
    out[f'{name}_n_{group}'] = _median(_finite(ok, f'n_{group}'))
  out[f'{name}_fail_share'] = sum(row['failed'] for row in rows) / len(rows)
  for arm in ARMS6:
    out[f'{name}_fail_{arm}_share'] = sum(row[f'fail_{arm}'] for row in rows) / len(rows)
    err = _finite(ok, f'err_{arm}')
    out[f'{name}_err_{arm}'] = float(err.mean()) if err.size else math.nan
    se = err.std(ddof=1) / math.sqrt(err.size) if err.size >= 2 else math.nan
    out[f'{name}_se_err_{arm}'] = float(se)
  return out


def pilot_k(
  covariates: pl.DataFrame,
  k: float,
  settings: BartSettings,
  *,
  reps: int = PILOT_REPS,
  root: int = ROOT_SEED,
  workers: int = 1,
  fitter: Callable[..., MembershipFit] = fit_membership_bart,
) -> dict:
  """The k pilot at one k: `reps` replications of `a_low` and of `e_low`, on the same children.

  Replication i uses child `PILOT_FIRST_CHILD + i` of `root`. Returns one flat row: `k`, `reps`,
  then per scenario (`a_low_...`, `e_low_...`) the median and 10th and 90th percentile ESS, the
  median retained counts, the share that failed to trim, each arm's fit-failure share, and the
  mean error of A2 and A6 (estimate - tau_R) with its Monte Carlo SE. The ESS, counts and errors
  are over the replications that trimmed and, for ESS and errors, whose arm fit. `median_ess` is
  `a_low`'s (the search target). `fail_share` is the larger of the two scenarios' shares that
  failed to trim (Claude's call: a k is rejected when either scenario fails too often). Arm
  failures do not reject a k; their shares are reported beside it.
  """
  covariates = covariates.select(simrun.COVARIATES)
  out: dict = {'k': k, 'reps': reps}
  with _workers(workers) as pool:
    for name in PILOT_SCENARIOS:
      job = partial(_pilot_job, covariates, SCENARIO_BASE[name], k, root, settings, fitter)
      out |= _summary(name, _map(job, list(range(reps)), pool))
  out['median_ess'] = out['a_low_median_ess']
  out['fail_share'] = max(out[f'{name}_fail_share'] for name in PILOT_SCENARIOS)
  return out


def _accepted(row: dict, band: tuple[float, float]) -> bool:
  ess = row['median_ess']
  return math.isfinite(ess) and band[0] <= ess <= band[1] and row['fail_share'] <= PILOT_FAIL_MAX


def search_k(
  evaluate: Callable[[float], dict],
  grid: Sequence[float] = K_GRID,
  band: tuple[float, float] = ESS_BAND,
  target: float = ESS_TARGET,
) -> tuple[float | None, pl.DataFrame]:
  """Search k on `a_low`'s median ESS: the grid first, then bisection on log k.

  `evaluate(k)` returns a row with `median_ess` and `fail_share`. A row is accepted when its
  median ESS is in `band` and its fail share is at most `PILOT_FAIL_MAX`. When no grid row is
  accepted, the search bisects on log k between the first pair of adjacent grid points whose
  median ESS lies on either side of `target` (in either direction), for at most `MAX_BISECT`
  evaluations, and stops at the first accepted row. Returns the accepted k whose median ESS is
  nearest `target`, or None, and every evaluation row in order (`stage` 'grid' or 'bisect').
  """
  rows: list[dict] = []

  def run(k: float, stage: str) -> dict:
    row = dict(evaluate(k)) | {'k': k, 'stage': stage}
    rows.append(row)
    return row

  grid_rows = [run(k, 'grid') for k in grid]
  if not any(_accepted(row, band) for row in grid_rows):
    bracket = next(
      (
        (lo, hi)
        for lo, hi in zip(grid_rows, grid_rows[1:], strict=False)
        if (lo['median_ess'] - target) * (hi['median_ess'] - target) <= 0
      ),
      None,
    )
    if bracket is not None:
      lo, hi = bracket
      for _ in range(MAX_BISECT):
        mid = run(math.exp((math.log(lo['k']) + math.log(hi['k'])) / 2), 'bisect')
        if _accepted(mid, band):
          break
        if (mid['median_ess'] - target) * (lo['median_ess'] - target) > 0:
          lo = mid
        else:
          hi = mid
  accepted = [row for row in rows if _accepted(row, band)]
  best = min(accepted, key=lambda row: abs(row['median_ess'] - target), default=None)
  table = pl.from_dicts(rows, infer_schema_length=None)
  return (None if best is None else best['k']), table


# --- The timing pilot -----------------------------------------------------------------------


def _timed_batch(fn: Callable, jobs: list, pool) -> tuple[float, list]:
  """Wall seconds per job, through the pool, and the results."""
  started = _clock()
  results = _map(fn, jobs, pool)
  return (_clock() - started) / len(jobs), results


def _phase2_job(covariates, name, k_low, qs, root, n_boot, phase1_dir, rep):
  return phase2_replication(covariates, name, k_low, qs, root, n_boot, Path(phase1_dir), rep)


def time_pipeline(
  covariates: pl.DataFrame,
  k_low: float,
  candidates: Sequence[BartSettings],
  n_boot: int,
  workers: int,
  root: int = ROOT_SEED,
  *,
  reps: int | None = None,
  fitter: Callable[..., MembershipFit] = fit_membership_bart,
) -> pl.DataFrame:
  """Time phase 1 and phase 2 of `a_low` at `k_low` for each BART candidate, in one warm pool.

  Per candidate, a warm-up batch of `workers` replications runs first and is not timed (bartz
  compiles for each setting). Then `reps` replications (default `workers`) are timed through the
  pool: phase 1, then phase 2 at q = 0.5 with `n_boot` replicates. `sec_phase1` is wall seconds
  per replication and `sec_phase2` per replication-q, with the workers running together. The
  projected hours of a scenario are `N_REP * (sec_phase1 + n_q * sec_phase2) / 3600`, with n_q
  from `SCENARIO_QS` (1 for `a` and `e_low`, 3 for `a_low`). `fits_budget` is true when every
  scenario fits in `BUDGET_HOURS`. Replications are pilot children (`PILOT_FIRST_CHILD` up).
  *Assumption*: `a_low`'s per-replication cost stands for every scenario's.
  """
  covariates = covariates.select(simrun.COVARIATES)
  name = 'a_low'
  timed = workers if reps is None else reps
  warm_reps = [PILOT_FIRST_CHILD + i for i in range(max(workers, 1))]
  timed_reps = [warm_reps[-1] + 1 + i for i in range(timed)]
  rows = []
  with _workers(workers) as pool, tempfile.TemporaryDirectory(prefix='sim6_timing_') as tmp:
    for settings in candidates:
      phase1_dir = Path(tmp) / f'{settings.ndpost}_{settings.nskip}_{settings.chains}'
      (phase1_dir / name).mkdir(parents=True)
      job1 = partial(_phase1_job, covariates, name, k_low, root, settings, fitter)
      job2 = partial(_phase2_job, covariates, name, k_low, (0.5,), root, n_boot, phase1_dir)
      _write_phase1(_map(job1, warm_reps, pool), _phase1_paths(phase1_dir / name, warm_reps[0]))
      _map(job2, warm_reps, pool)
      sec1, results = _timed_batch(job1, timed_reps, pool)
      _write_phase1(results, _phase1_paths(phase1_dir / name, timed_reps[0]))
      sec2, _ = _timed_batch(job2, timed_reps, pool)
      hours = {
        f'hours_{scenario}': N_REP * (sec1 + len(qs) * sec2) / 3600
        for scenario, qs in SCENARIO_QS.items()
      }
      rows.append(
        {
          'ndpost': settings.ndpost,
          'nskip': settings.nskip,
          'chains': settings.chains,
          'n_boot': n_boot,
          'workers': workers,
          'timed_reps': timed,
          'doubled': sum(meta['doubled'] for meta, _ in results),
          'sec_phase1': sec1,
          'sec_phase2': sec2,
          **hours,
          'fits_budget': max(hours.values()) <= BUDGET_HOURS,
        }
      )
  return pl.DataFrame(rows)


def _phase1_paths(folder: Path, first: int) -> tuple[Path, Path]:
  return folder / f'part-{first:04d}.parquet', folder / f'meta-{first:04d}.parquet'


def verify_phase1(phase1_dir: Path, scenarios: Sequence[str], reps: int) -> list[Path]:
  """Check each scenario's meta and long parts hold the reps 0 to `reps - 1`, once each.

  Returns every part file. Raises `ValueError` naming the scenario, the repeats, the missing
  reps and any unexpected reps. Reads no outcome and writes nothing.
  """
  expected = set(range(reps))
  problems, files = [], []
  for name in scenarios:
    folder = Path(phase1_dir) / name
    for kind, pattern in (('meta', 'meta-*.parquet'), ('long', 'part-*.parquet')):
      try:
        frame = merge_parts(folder, pattern=pattern)
      except (FileNotFoundError, ValueError) as error:
        problems.append(f'{name} {kind}: {error}')
        continue
      found = set(frame.get_column('rep').to_list())
      missing, extra = sorted(expected - found), sorted(found - expected)
      if missing:
        problems.append(f'{name} {kind}: {len(missing)} missing reps {missing[:10]}')
      if extra:
        problems.append(f'{name} {kind}: unexpected reps {extra[:10]}')
      files += sorted(folder.glob(pattern))
  if problems:
    raise ValueError('; '.join(problems))
  return files
