"""Stage 6 command line: the timing pilot, the k pilot, phase 1 (trimming) and phase 2 (pipeline).

Spec `specs/nsw-benchmark-stage6-simulation.md`; plan 8, Tasks 6 and 9 to 11.

Timing pilot, per BART candidate (ndpost/nskip/chains), projected hours per scenario:

  uv run python scripts/nsw_sim_pipeline.py timing --k 1.0 \
    --candidates 250/250/2,500/500/2 --n-boot 999 --workers 8 --out reports/nsw/sim/stage6/timing

k pilot, the grid then bisection on a_low's median Kish ESS:

  uv run python scripts/nsw_sim_pipeline.py pilot-k --settings 500/500/2 --workers 8 \
    --out reports/nsw/sim/stage6/pilot_k

Phase 1 writes `<out>/<scenario>/part-*.parquet` and `meta-*.parquet`, and `<out>.md`:

  uv run python scripts/nsw_sim_pipeline.py phase1 --scenarios a,a_low,e_low --workers 8 \
    --out reports/nsw/sim/stage6/phase1

Phase 1 check, then the manifest that phase 2 verifies first (paths relative to `--phase1/..`):

  uv run python scripts/nsw_sim_pipeline.py phase1-verify --phase1 reports/nsw/sim/stage6/phase1 \
    --out reports/nsw/sim/stage6/phase1_manifest.txt

Phase 2 writes `<out>/<scenario>/parts/`, the merged `<out>/phase2_<scenario>.parquet` and
`<out>/phase2.md`:

  uv run python scripts/nsw_sim_pipeline.py phase2 --scenarios a,a_low,e_low --workers 8 \
    --phase1 reports/nsw/sim/stage6/phase1 --out reports/nsw/sim/stage6

The timing pilot and the k pilot write `<out>.md`. Phase 1 and phase 2 resume: the same command
skips every chunk already written. The covariates come from
`nsw.load_covariates(('treated', 'control', 'cps'))`, which never parses re78. No outcome is read.
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Set before NumPy and JAX load, so each spawned worker runs single-threaded and N workers do not
# fight over cores. Copied from `scripts/nsw_sim.py`.
THREAD_VARIABLES = (
  'OMP_NUM_THREADS',
  'OPENBLAS_NUM_THREADS',
  'MKL_NUM_THREADS',
  'VECLIB_MAXIMUM_THREADS',
)
XLA_SINGLE_THREAD = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
SAMPLES = ('treated', 'control', 'cps')  # the pooled design frame (plan F5)
SCENARIOS = ('a', 'a_low', 'e_low')
FRESH_OUT = 'Use a fresh --out when settings change: a resume would merge chunks of mixed settings.'
PROGRESS = (
  'One line per chunk goes to <out>/progress.log and the screen. Creating the file STOP in '
  '<out> ends the run after the current chunk; rerun the same command to resume. '
  'Remove STOP first.'
)
LABELS = (
  'Units are $1,000s. ESS, retained counts, errors, fail shares and timings are Monte Carlo '
  '*estimate*s; tau_R is *simulated truth*; k, the BART settings and the projections are '
  '*assumption*s. Every result is *exploratory* (after G5; no outcome is loaded, '
  '`ACCESS_LOG.md` gains no line).'
)


def _names(text: str) -> list[str]:
  names = [item.strip() for item in text.split(',') if item.strip()]
  unknown = [name for name in names if name not in SCENARIOS]
  if unknown:
    raise argparse.ArgumentTypeError(f'unknown scenarios {unknown}; expected some of {SCENARIOS}')
  return names


def _settings(text: str) -> tuple[int, int, int]:
  parts = text.strip().split('/')
  if len(parts) != 3:
    raise argparse.ArgumentTypeError(f'expected ndpost/nskip/chains, got {text!r}')
  return tuple(int(part) for part in parts)


def _candidates(text: str) -> list[tuple[int, int, int]]:
  return [_settings(item) for item in text.split(',') if item.strip()]


def _floats(text: str) -> list[float]:
  return [float(item) for item in text.split(',') if item.strip()]


def parse(argv: list[str]) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  commands = parser.add_subparsers(dest='command', required=True)

  def common(sub: argparse.ArgumentParser) -> None:
    sub.add_argument('--workers', type=int, default=1, help='spawned worker processes')
    sub.add_argument('--seed', type=int, help='root seed (default 20261219, ROOT_SEED)')

  timing = commands.add_parser('timing', help='time phase 1 and phase 2 per BART candidate')
  timing.add_argument('--k', type=float, required=True, help='k_low of a_low')
  timing.add_argument(
    '--candidates', type=_candidates, required=True, help='comma-separated ndpost/nskip/chains'
  )
  timing.add_argument('--n-boot', type=int, default=999, help='bootstrap replicates (B)')
  timing.add_argument('--reps', type=int, help='timed replications (default: --workers)')
  timing.add_argument('--out', type=Path, required=True, help='output path without suffix')
  common(timing)

  pilot = commands.add_parser('pilot-k', help='the covariate-only k pilot and its search')
  pilot.add_argument('--settings', type=_settings, required=True, help='ndpost/nskip/chains')
  pilot.add_argument('--reps', type=int, help='replications per k and scenario (default 50)')
  pilot.add_argument('--grid', type=_floats, help='comma-separated k grid (default K_GRID)')
  pilot.add_argument('--out', type=Path, required=True, help='output path without suffix')
  common(pilot)

  phase1 = commands.add_parser(
    'phase1', help=f'trim every replication with BART. {FRESH_OUT}', description=FRESH_OUT
  )
  phase1.add_argument('--scenarios', type=_names, default=list(SCENARIOS))
  phase1.add_argument('--k', type=float, help='k_low (default simulate_low.K_LOW)')
  phase1.add_argument(
    '--settings', type=_settings, help='ndpost/nskip/chains (default simpipe_run.MAIN_SETTINGS)'
  )
  phase1.add_argument('--reps', type=int, help='replications per scenario (default 1000)')
  phase1.add_argument('--chunk', type=int, default=25, help='replications per part file')
  phase1.add_argument(
    '--out',
    type=Path,
    required=True,
    help=f'directory of the parts; <out>.md beside it. {FRESH_OUT} {PROGRESS}',
  )
  common(phase1)

  phase2 = commands.add_parser(
    'phase2', help=f'run the pipeline on every region. {FRESH_OUT}', description=FRESH_OUT
  )
  phase2.add_argument('--scenarios', type=_names, default=list(SCENARIOS))
  phase2.add_argument('--k', type=float, help='k_low (default simulate_low.K_LOW)')
  phase2.add_argument('--phase1', type=Path, required=True, help='the phase 1 directory')
  phase2.add_argument('--n-boot', type=int, help='bootstrap replicates (default N_BOOT, 999)')
  phase2.add_argument('--reps', type=int, help='replications per scenario (default 1000)')
  phase2.add_argument('--chunk', type=int, default=25, help='replications per part file')
  phase2.add_argument(
    '--out',
    type=Path,
    required=True,
    help=f'directory of parts, merged files and phase2.md. {FRESH_OUT} {PROGRESS}',
  )
  common(phase2)

  verify = commands.add_parser(
    'phase1-verify', help='check the phase 1 files are complete and write their SHA-256 manifest'
  )
  verify.add_argument('--scenarios', type=_names, default=list(SCENARIOS))
  verify.add_argument('--reps', type=int, default=1000, help='replications per scenario')
  verify.add_argument('--phase1', type=Path, required=True, help='the phase 1 directory')
  verify.add_argument(
    '--out', type=Path, required=True, help='manifest file; paths are relative to --phase1/..'
  )
  return parser.parse_args(argv)


def _single_thread_workers() -> None:
  for name in THREAD_VARIABLES:
    os.environ.setdefault(name, '1')
  flags = os.environ.get('XLA_FLAGS', '')
  if 'intra_op_parallelism_threads' not in flags:
    os.environ['XLA_FLAGS'] = f'{flags} {XLA_SINGLE_THREAD}'.strip()


def _write_md(path: Path, title: str, header: dict[str, str], sections: list[str]) -> None:
  lines = [f'# {title}', '']
  lines += [f'- **{key}:** {value}' for key, value in header.items()]
  lines += [f'- **Labels:** {LABELS}', '', *sections]
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text('\n'.join(lines) + '\n')
  print(f'wrote {path}')


def _phase1_verify(args: argparse.Namespace) -> int:
  from nsw_causal import simpipe_run

  try:
    files = simpipe_run.verify_phase1(args.phase1, args.scenarios, args.reps)
  except ValueError as error:
    print(f'phase 1 is incomplete: {error}', file=sys.stderr)
    return 1
  root = args.phase1.parent
  args.out.write_text(simpipe_run.manifest(files, root=root))
  print(f'{len(args.scenarios) * args.reps} replications, 0 repeats, 0 missing')
  print(f'wrote {args.out} ({len(files)} files); check: (cd {root} && shasum -a 256 -c ...)')
  return 0


def main(argv: list[str], covariates=None, fitter=None) -> int:
  """Run the subcommand `argv` asks for. `covariates` and `fitter` replace the loader's frame
  and BART (tests only)."""
  args = parse(argv[1:])
  if args.command == 'phase1-verify':
    return _phase1_verify(args)
  if args.workers > 1:
    _single_thread_workers()
  # Imported here, after the thread settings, because they load NumPy and JAX.
  import polars as pl

  from nsw_causal import simpipe_run, simrun, simulate_low
  from nsw_causal.nsw import load_covariates
  from nsw_causal.simpipe_trim import BartSettings

  if covariates is None:
    covariates = load_covariates(SAMPLES)
  fit = {} if fitter is None else {'fitter': fitter}
  root = simulate_low.ROOT_SEED if args.seed is None else args.seed
  header = simrun.provenance(argv, seed=root, workers=args.workers)
  header['Covariate rows'] = f'{covariates.height} (treated + control + CPS-1, plan F5)'
  started = time.perf_counter()

  def wall() -> str:
    return f'{time.perf_counter() - started:.0f} s'

  def table(frame: pl.DataFrame) -> str:
    return simrun.markdown_table(frame)

  pilot_seed = (
    f'{root}: pilot replication i uses child {simulate_low.PILOT_FIRST_CHILD} + i '
    f"(children {simulate_low.PILOT_FIRST_CHILD} and up, apart from the main run's 0 to "
    f'{simulate_low.N_REP - 1})'
  )

  if args.command == 'timing':
    candidates = [BartSettings(*c) for c in args.candidates]
    frame = simpipe_run.time_pipeline(
      covariates, args.k, candidates, args.n_boot, args.workers, root, reps=args.reps, **fit
    )
    header['Seed'] = pilot_seed
    header['Scenario timed'] = f'a_low at k = {args.k}; phase 2 at q = 0.5, B = {args.n_boot}'
    header['Wall time'] = wall()
    budget = simpipe_run.BUDGET_HOURS
    sections = [
      '## Seconds per replication and projected hours per scenario',
      '',
      table(frame),
      '',
      f'Projected hours = {simpipe_run.N_REP} x (sec_phase1 + n_q x sec_phase2) / 3600, with n_q '
      f'1 for a and e_low and 3 for a_low; budget {budget:.0f} hours per scenario. Seconds are '
      'wall time per replication (phase 2: per replication-q) with the workers running together, '
      'after one untimed warm-up batch per candidate (*assumption*: a_low stands for every '
      'scenario).',
    ]
    _write_md(args.out.with_suffix('.md'), 'Stage 6 timing pilot', header, sections)
    return 0

  if args.command == 'pilot-k':
    settings = BartSettings(*args.settings)
    reps = simpipe_run.PILOT_REPS if args.reps is None else args.reps
    grid = simpipe_run.K_GRID if args.grid is None else tuple(args.grid)

    def evaluate(k: float) -> dict:
      row = simpipe_run.pilot_k(
        covariates, k, settings, reps=reps, root=root, workers=args.workers, **fit
      )
      print(f'k = {k:.4f}: a_low median ESS {row["median_ess"]:.1f}, fail {row["fail_share"]:.2f}')
      return row

    chosen, rows = simpipe_run.search_k(evaluate, grid)
    header['Seed'] = pilot_seed
    header['BART'] = (
      f'ndpost={settings.ndpost}, nskip={settings.nskip}, chains={settings.chains}; one fit '
      'per replication (first BART slot), region at c = 0.9, q = 0.5'
    )
    header['Replications'] = f'{reps} per k and scenario (a_low, e_low, the same children)'
    low, high = simpipe_run.ESS_BAND
    header['Target'] = (
      f"a_low's median Kish ESS of A2's odds weights {simpipe_run.ESS_TARGET} "
      f'(band {low:.0f} to {high:.0f}); a k is rejected when its share of replications that '
      f'fail to trim (empty region or empty group) is above {simpipe_run.PILOT_FAIL_MAX}, in '
      'either scenario. Arm fit failures (`fail_A2_share`, `fail_A6_share`) are reported, not '
      'used to reject'
    )
    real = simpipe_run.REAL_R_COUNTS
    header['Real R counts'] = (
      f'treated {real["treated"]}, control {real["control"]}, comparison {real["comparison"]}'
    )
    header['Wall time'] = wall()
    if chosen is None:
      verdict = 'No k reached the band. The pilot stops here; the result goes to Lowell.'
    else:
      verdict = f'Chosen k = {chosen:.6g} (in band, nearest the target).'
    rows = rows.with_row_index('eval', offset=1).sort('k')
    a_cols = [c for c in rows.columns if c.startswith('a_low_')]
    e_cols = [c for c in rows.columns if c.startswith('e_low_')]
    sections = [
      f'**{verdict}**',
      '',
      '## Search (every evaluation, sorted by k; `eval` is the evaluation order)',
      '',
      table(rows.select('k', 'eval', 'stage', 'median_ess', 'fail_share')),
      '',
      '## a_low: ESS distribution, median counts (real R: '
      f'{real["treated"]}, {real["control"]}, {real["comparison"]}), errors',
      '',
      table(rows.select('k', *a_cols)),
      '',
      '## e_low: ESS distribution, median counts, Monte Carlo bias of A2 and A6',
      '',
      table(rows.select('k', *e_cols)),
      '',
    ]
    _write_md(args.out.with_suffix('.md'), 'Stage 6 k pilot', header, sections)
    return 0

  k_low = simulate_low.K_LOW if args.k is None else args.k
  if k_low is None:
    raise SystemExit('--k is required until simulate_low.K_LOW is set (Task 10)')
  reps = range(simulate_low.N_REP if args.reps is None else args.reps)
  header['k_low'] = f'{k_low} (scenario a runs at k = 1)'
  header['Replications'] = f'{len(reps)} per scenario (children 0 to {len(reps) - 1})'

  if args.command == 'phase1':
    settings = simpipe_run.MAIN_SETTINGS if args.settings is None else BartSettings(*args.settings)
    if settings is None:
      raise SystemExit('--settings is required until simpipe_run.MAIN_SETTINGS is set (Task 10)')
    header['BART'] = f'ndpost={settings.ndpost}, nskip={settings.nskip}, chains={settings.chains}'
    summaries = []
    stop = args.out / 'STOP'
    for name in args.scenarios:
      simpipe_run.run_phase1(
        covariates,
        name,
        k_low,
        reps,
        root,
        settings,
        args.out,
        chunk=args.chunk,
        workers=args.workers,
        log=args.out / 'progress.log',
        stop_file=stop,
        **fit,
      )
      if stop.exists():
        print(f'phase 1 stopped: {stop} exists; remove it and rerun the same command to resume')
        return 0
      meta = simpipe_run.merge_parts(args.out / name, pattern='meta-*.parquet')
      summaries.append(
        meta.select(
          pl.lit(name).alias('scenario'),
          pl.len().alias('reps'),
          pl.col('doubled').sum().alias('doubled'),
          pl.col('changed_nsw').is_null().sum().alias('stability_overlap_failures'),
          pl.col('changed_nsw').median().alias('median_changed_nsw'),
        )
      )
      print(f'phase 1 {name}: {meta.height} reps, {wall()} elapsed')
    header['Wall time'] = wall()
    sections = [
      '## Replications per scenario',
      '',
      table(pl.concat(summaries)),
      '',
      '`doubled`: replications whose two seeds disagreed on more than 5 NSW men at q = 0.5, so '
      'ndpost and nskip were doubled once. `stability_overlap_failures`: replications whose '
      'stability check found an empty region.',
    ]
    _write_md(args.out.with_suffix('.md'), 'Stage 6 phase 1: trimming', header, sections)
    return 0

  n_boot = simpipe_run.N_BOOT if args.n_boot is None else args.n_boot
  header['Bootstrap'] = f'B = {n_boot} per replication-q'
  header['Phase 1'] = f'`{args.phase1}`'
  summaries = []
  stop = args.out / 'STOP'
  for name in args.scenarios:
    qs = simpipe_run.SCENARIO_QS[name]
    simpipe_run.run_phase2(
      covariates,
      name,
      k_low,
      qs,
      reps,
      root,
      n_boot,
      args.phase1,
      args.out,
      chunk=args.chunk,
      workers=args.workers,
      log=args.out / 'progress.log',
      stop_file=stop,
    )
    if stop.exists():
      print(f'phase 2 stopped: {stop} exists; remove it and rerun the same command to resume')
      return 0
    rows = simpipe_run.merge_parts(args.out / name / 'parts')
    rows.write_parquet(args.out / f'phase2_{name}.parquet')
    summaries.append(
      rows.group_by('q', 'arm')
      .agg(
        pl.len().alias('rows'),
        pl.col('error').is_not_null().sum().alias('failed'),
      )
      .with_columns(pl.lit(name).alias('scenario'))
      .select('scenario', 'q', 'arm', 'rows', 'failed')
      .sort('q', 'arm')
    )
    print(f'phase 2 {name}: {rows.height} rows, {wall()} elapsed')
  header['Wall time'] = wall()
  sections = ['## Rows per scenario, q and arm', '', table(pl.concat(summaries)), '']
  _write_md(args.out / 'phase2.md', 'Stage 6 phase 2: the pipeline', header, sections)
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
