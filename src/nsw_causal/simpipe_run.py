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

Workers are spawned processes (`simrun._pool`). The thread variables of `scripts/nsw_sim.py` are
set while the pool runs, so each worker starts single-threaded. Nothing here turns on
`jax_enable_x64` (bartz refuses it). No outcome is read: the y are drawn from the seed.
"""

import hashlib
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from nsw_causal import simrun
from nsw_causal.nsw import SAMPLE_DTYPE
from nsw_causal.simpipe_stat import READING_KEYS, ROW_COLUMNS, VERDICT_KEYS, replication_rows
from nsw_causal.simpipe_trim import (
  C_CPS,
  BartSettings,
  TrimShares,
  bart_frame,
  fit_and_check,
  region_from_shares,
)
from nsw_causal.simulate_low import (
  BART_SLOTS,
  BOOT_SLOT,
  arm_split,
  draw_replication,
  replication_seed,
  scenario_k,
)
from nsw_causal.trim import MembershipFit, OverlapError, fit_membership_bart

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
) -> None:
  """Run `job` on each chunk whose files are not all present, and write it.

  `max_chunks` counts only the chunks run here, never the chunks skipped.
  """
  done = 0
  with _workers(workers) as pool:
    for block in _chunks(reps, chunk):
      if max_chunks is not None and done >= max_chunks:
        return
      targets = paths(block[0])
      if all(path.exists() for path in targets):
        continue
      write(_map(job, block, pool), targets)
      done += 1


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
) -> None:
  """Write `out_dir/<name>/part-<first:04d>.parquet` and `meta-<first:04d>.parquet` per chunk.

  A chunk is skipped only when both its files exist. `max_chunks` stops after that many chunks
  are run in this call (skipped chunks do not count).
  """
  covariates = covariates.select(simrun.COVARIATES)
  target = Path(out_dir) / name
  target.mkdir(parents=True, exist_ok=True)

  def paths(first: int) -> tuple[Path, Path]:
    return target / f'part-{first:04d}.parquet', target / f'meta-{first:04d}.parquet'

  def write(results: list, files: tuple[Path, ...]) -> None:
    part, meta = files
    _write(pl.concat([long for _, long in results]), part)
    _write(pl.DataFrame([m for m, _ in results], schema=PHASE1_META_SCHEMA), meta)

  job = partial(_phase1_job, covariates, name, k_low, root, settings, fitter)
  _run_chunks(reps, chunk, workers, max_chunks, paths, job, write)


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
) -> None:
  """Write `out_dir/<name>/parts/part-<first:04d>.parquet` per chunk: one row per rep x q x arm.

  Columns and dtypes are `PHASE2_SCHEMA`. Chunks already written are skipped; `max_chunks` stops
  after that many chunks are run in this call.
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
  _run_chunks(reps, chunk, workers, max_chunks, paths, job, write)
