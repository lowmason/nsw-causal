"""Build the Stage 6 table, `reports/nsw/sim/stage6/TABLE.md`, from the phase 2 files.

  uv run python scripts/nsw_sim_pipeline_table.py

Spec `specs/nsw-benchmark-stage6-simulation.md`, "Build" ("Table"); plan 8, Task 7. It reads
`<dir>/phase2_<scenario>.parquet` for scenarios a, a_low and e_low, and the phase 1 meta files
`<phase1>/<scenario>/meta-*.parquet`. It runs no simulation and reads no data file.
"""

import argparse
import sys
from pathlib import Path

import polars as pl

from nsw_causal import simrun
from nsw_causal.simpipe_run import merge_parts
from nsw_causal.simpipe_table import render

STAGE6_DIR = Path(__file__).resolve().parents[1] / 'reports' / 'nsw' / 'sim' / 'stage6'
SCENARIOS = ('a', 'a_low', 'e_low')
RUN_HEADER = 'phase2.md'
REPO_ROOT = Path(__file__).resolve().parents[1]


def shown(path: Path) -> str:
  """The path relative to the repo root when it lies inside it, else as given."""
  resolved = path.resolve()
  return str(resolved.relative_to(REPO_ROOT)) if resolved.is_relative_to(REPO_ROOT) else str(path)


def load(stage6: Path, phase1: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
  """The phase 2 rows of every scenario and the phase 1 meta of every scenario."""
  rows = pl.concat([pl.read_parquet(stage6 / f'phase2_{name}.parquet') for name in SCENARIOS])
  meta = pl.concat([merge_parts(phase1 / name, pattern='meta-*.parquet') for name in SCENARIOS])
  return rows, meta


def read_header(md: str) -> dict[str, str]:
  """The `- **Key:** value` lines above a run file's first `##` section, without Labels."""
  header = {}
  for line in md.splitlines():
    if line.startswith('## '):
      break
    if line.startswith('- **') and ':** ' in line:
      key, value = line.removeprefix('- **').split(':** ', 1)
      if key != 'Labels':
        header[key] = value
  return header


def header(argv: list[str], stage6: Path, phase1: Path) -> dict[str, str]:
  built = simrun.provenance(argv, seed=0, workers=1)
  out = {
    'Built by': f'{built["Command"]}. It runs no simulation and reads no data file.',
    'Git SHA': built['Git SHA'],
    'Packages': built['Packages'],
    'Phase 2 rows': ', '.join(f'`phase2_{name}.parquet`' for name in SCENARIOS),
    'Phase 1 meta': f'`{shown(phase1)}`',
  }
  run = stage6 / RUN_HEADER
  if run.exists():
    out |= {f'Phase 2 run, {key}': value for key, value in read_header(run.read_text()).items()}
  return out


def main(argv: list[str]) -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('--dir', type=Path, default=STAGE6_DIR, help='the stage 6 directory')
  parser.add_argument('--phase1', type=Path, help='the phase 1 directory (default <dir>/phase1)')
  parser.add_argument('--out', type=Path, help='the table (default <dir>/TABLE.md)')
  args = parser.parse_args(argv[1:])
  phase1 = args.dir / 'phase1' if args.phase1 is None else args.phase1
  out = args.dir / 'TABLE.md' if args.out is None else args.out
  rows, meta = load(args.dir, phase1)
  out.write_text(render(rows, meta, header(argv, args.dir, phase1)) + '\n')
  print(f'wrote {out}')
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
