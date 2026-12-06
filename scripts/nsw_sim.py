"""Simulation command line (plan Task 16): scenario runs, the interval check and the timing.

Scenario runs (Step 5), one row per (scenario, rep, arm):

  uv run python scripts/nsw_sim.py --scenarios a,b,c,e --arms A0,A1,A2,A3,A4 --reps 1000 \
    --seed 20261206 --out reports/nsw/sim/core

A5's two-part model (arm A5B, plan Task 18) on scenario (b), paired with A5's rows by seed:

  uv run python scripts/nsw_sim.py --scenarios b --arms A5B --reps 200 --seed 20261206 \
    --workers 8 --out reports/nsw/sim/a5_two_part_b

Interval check (Step 6), scenario (a), A2 and A3 refit in each bootstrap replicate:

  uv run python scripts/nsw_sim.py --interval-check --reps 200 --n-boot 500 --seed 20261206 \
    --out reports/nsw/sim/interval_check

Timing (Step 5a), one replication step by step, pilot batches and the memo checks:

  uv run python scripts/nsw_sim.py --timing --seed 20261206 --workers 8 --out reports/nsw/sim/timing

Runs write `<out>.parquet` and `<out>.md`; timing writes `<out>.md` only. `--workers N` runs the
replications in N spawned processes and gives the same rows as one process. `--notes FILE` adds
FILE's text to the `.md`. The covariates come from `nsw.load_covariates`, which never parses re78.
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Set before NumPy and JAX load, so each spawned worker runs single-threaded and N workers do not
# fight over cores.
THREAD_VARIABLES = (
  'OMP_NUM_THREADS',
  'OPENBLAS_NUM_THREADS',
  'MKL_NUM_THREADS',
  'VECLIB_MAXIMUM_THREADS',
)
XLA_SINGLE_THREAD = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
SAMPLES = ('treated', 'control', 'cps')  # the pooled design frame (plan F5)


def _names(text: str) -> list[str]:
  return [item.strip() for item in text.split(',') if item.strip()]


def parse(argv: list[str]) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  mode = parser.add_mutually_exclusive_group()
  mode.add_argument('--interval-check', action='store_true', help='Step 6: bootstrap coverage')
  mode.add_argument('--timing', action='store_true', help='Step 5a: timings and memo checks')
  parser.add_argument('--scenarios', type=_names, help='comma-separated, for example a,b,c,e')
  parser.add_argument('--arms', type=_names, help='comma-separated, for example A0,A1,A2')
  parser.add_argument('--reps', type=int, help='replications per scenario')
  parser.add_argument('--n-boot', type=int, default=500, help='bootstrap draws (interval check)')
  parser.add_argument('--seed', type=int, required=True)
  parser.add_argument('--out', type=Path, required=True, help='output path without suffix')
  parser.add_argument('--workers', type=int, default=1)
  parser.add_argument('--notes', type=Path, help='a Markdown file to add to the .md')
  args = parser.parse_args(argv)
  if args.timing:
    return args
  if args.interval_check:
    args.scenarios = args.scenarios or ['a']
    args.arms = args.arms or ['A2', 'A3']
    if args.scenarios != ['a']:
      parser.error('the interval check runs scenario a only')
  if not (args.scenarios and args.arms and args.reps):
    parser.error('--scenarios, --arms and --reps are required for a scenario run')
  return args


def _single_thread_workers() -> None:
  for name in THREAD_VARIABLES:
    os.environ.setdefault(name, '1')
  flags = os.environ.get('XLA_FLAGS', '')
  if 'intra_op_parallelism_threads' not in flags:
    os.environ['XLA_FLAGS'] = f'{flags} {XLA_SINGLE_THREAD}'.strip()


def main(argv: list[str], covariates=None) -> int:
  """Run the mode `argv` asks for. `covariates` replaces the loader's frame (tests only)."""
  args = parse(argv[1:])
  if args.workers > 1:
    _single_thread_workers()
  # Imported here, after the thread settings, because they load NumPy and JAX.
  import polars as pl

  from nsw_causal import simrun
  from nsw_causal.nsw import load_covariates
  from nsw_causal.simulate import memo_checks

  if covariates is None:
    covariates = load_covariates(list(SAMPLES))
  notes = args.notes.read_text() if args.notes else None
  started = time.perf_counter()

  if args.timing:
    header = simrun.provenance(argv, seed=args.seed, workers=args.workers)
    header['Covariate rows'] = str(covariates.height)
    steps = simrun.time_steps(covariates, args.seed)
    pilots = simrun.pilot_throughput(covariates, args.seed, args.workers)
    nsw_rows = covariates.get_column('sample').is_in(['treated', 'control']).to_numpy()
    checks = memo_checks(covariates.select(simrun.COVARIATES), nsw_rows)
    header['Wall time'] = f'{time.perf_counter() - started:.0f} s'
    simrun.write_timing(args.out, steps, checks, pilots, header, 'Simulation timing (Step 5a)')
    print(f'wrote {args.out.with_suffix(".md")}')
    return 0

  a5 = simrun.A5_SETTINGS if set(args.arms) & set(simrun.A5_ARMS) else None
  header = simrun.provenance(argv, seed=args.seed, workers=args.workers, a5_settings=a5)
  header['Covariate rows'] = f'{covariates.height} (treated + control + CPS-1, plan F5)'
  header['Replications'] = f'{args.reps} per scenario'

  if args.interval_check:
    header['Bootstrap draws'] = f'{args.n_boot} per replication'
    df = simrun.interval_check(
      covariates, args.reps, args.n_boot, args.seed, arms=args.arms, workers=args.workers
    )
    header['Wall time'] = f'{time.perf_counter() - started:.0f} s'
    title = 'Interval check (plan F4): scenario (a), bootstrap beside the in-loop interval'
    simrun.write_interval_check(args.out, df, header, title, notes)
    print(f'wrote {args.out.with_suffix(".md")} ({time.perf_counter() - started:.0f} s)')
    return 0

  title = f'Simulation: scenarios {", ".join(args.scenarios)}; arms {", ".join(args.arms)}'
  frames = []
  for name in args.scenarios:
    frames.append(
      simrun.run_scenario(name, covariates, args.reps, args.seed, args.arms, workers=args.workers)
    )
    # Write after each scenario, so a stopped run keeps the scenarios it finished.
    done = ', '.join(args.scenarios[: len(frames)])
    header['Scenarios finished'] = f'{done} of {", ".join(args.scenarios)}'
    header['Wall time'] = f'{time.perf_counter() - started:.0f} s'
    df = pl.concat(frames).sort('scenario', 'arm', 'rep')
    simrun.write_run(args.out, df, header, title, notes)
    print(f'scenario {name}: {args.reps} reps, {time.perf_counter() - started:.0f} s elapsed')
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
