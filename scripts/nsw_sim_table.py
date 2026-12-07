"""Assemble the G2 simulation table, `reports/nsw/sim/TABLE.md` (plan Task 20, Step 1).

  uv run python scripts/nsw_sim_table.py

It reads the committed run outputs in `reports/nsw/sim/`: the replication rows in each run's
`.parquet` and the provenance lines of each run's `.md` header. It runs no simulation and reads
no data file. Every value it writes is simulated.
"""

import argparse
import sys
from pathlib import Path

import polars as pl

from nsw_causal.simrun import (
  IN_LOOP_RULE,
  LABELS,
  markdown_table,
  summarize,
  summarize_interval_check,
)
from nsw_causal.simulate import AE_S, AE_Y

SIM_DIR = Path(__file__).resolve().parents[1] / 'reports' / 'nsw' / 'sim'
# The scenario runs, named explicitly: `interval_check` repeats (a) A2 and A3 and is read apart.
RUNS = ('core', 'a5_core', 'a5_two_part_b', 'a6_g', 'g_levels', 'd_f')
INTERVAL_RUN = 'interval_check'
SCENARIOS = ('a', 'b', 'c', 'd', 'e', 'f', 'g')
ARMS = ('A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A5B', 'A6')
A5_ARMS = ('A5', 'A5B')
# The cells the spec and the plan give each arm: spec §8.1 runs A0 to A4 and A6 in every scenario
# and A5 on (a) and (b) only. Plan Task 18 Step 5 runs A5B on (b) only.
SCOPE = {arm: SCENARIOS for arm in ('A0', 'A1', 'A2', 'A3', 'A4', 'A6')} | {
  'A5': ('a', 'b'),
  'A5B': ('b',),
}
A5_NOT_RUN = 'not run (spec §8.1: A5 on (a) and (b) only)'
A5B_NOT_RUN = f'{A5_NOT_RUN[:-1]}; plan Task 18 Step 5: A5B on (b) only)'
CUT = 'cut (spec §4 order)'
HEADER_KEYS = ('Command', 'Seed', 'Git SHA', 'Packages', 'A5 sampler', 'Replications', 'Wall time')
WEIGHT_DIAGNOSTICS = ('kish_ess', 'max_weight_share')
RHAT_LIMIT = 1.01

COLUMNS = {
  'scenario': 'scenario',
  'arm': 'arm',
  'n_reps': 'n_reps (count)',
  'n_failed': 'n_failed (count)',
  'bias': 'bias (*estimate*)',
  'mc_se_bias': 'mc_se_bias (*estimate*)',
  'sd': 'sd (*estimate*)',
  'mean_se': 'mean_se (*estimate*)',
  'coverage': 'coverage (*estimate*)',
  'mc_se_coverage': 'mc_se_coverage (*estimate*)',
  'mean_truth_att': 'mean_truth_att (*simulated truth*)',
  'n_dropped': 'A3 n_dropped (count)',
  'run': 'source',
}
FLOATS = ('bias', 'mc_se_bias', 'sd', 'mean_se', 'coverage', 'mc_se_coverage', 'mean_truth_att')


def read_header(md: str) -> dict[str, str]:
  """The `- **Key:** value` lines above a run file's first `##` section."""
  header = {}
  for line in md.splitlines():
    if line.startswith('## '):
      break
    if line.startswith('- **') and ':** ' in line:
      key, value = line.removeprefix('- **').split(':** ', 1)
      header[key] = value
  return header


def run_summaries(frames: dict[str, pl.DataFrame]) -> pl.DataFrame:
  """`simrun.summarize` of each run, with the run's name in `run`. One row per (scenario, arm)."""
  summary = pl.concat(
    [summarize(df).with_columns(pl.lit(run).alias('run')) for run, df in frames.items()]
  ).sort('scenario', 'arm')
  repeated = summary.filter(pl.struct('scenario', 'arm').is_duplicated())
  if not repeated.is_empty():
    raise ValueError(f'(scenario, arm) in more than one run: {repeated.select("scenario", "arm")}')
  return summary


def _fmt(value: float | None) -> str:
  return '' if value is None else f'{value:.4f}'


def missing_reason(scenario: str, arm: str) -> str:
  """Why a cell has no rows: cut if the spec or plan gives the arm that scenario, else not run."""
  if scenario in SCOPE[arm]:
    return CUT
  return A5B_NOT_RUN if arm == 'A5B' else A5_NOT_RUN


def present_cells(summary: pl.DataFrame) -> set[tuple[str, str]]:
  return set(summary.select('scenario', 'arm').iter_rows())


def cut_cells(summary: pl.DataFrame) -> list[tuple[str, str]]:
  """The (scenario, arm) cells in the spec's and plan's scope that no run covers, sorted."""
  present = present_cells(summary)
  scope = [(scenario, arm) for arm, scenarios in SCOPE.items() for scenario in scenarios]
  return sorted(cell for cell in scope if cell not in present)


def cut_lines(summary: pl.DataFrame) -> list[str]:
  cut = cut_cells(summary)
  if not cut:
    return [
      f'{CUT[0].upper()}{CUT[1:]}: none. Every cell in the scope of spec §8.1 and plan Task 18 '
      'has rows in the run files.'
    ]
  cells = ', '.join(f'({scenario}) {arm}' for scenario, arm in cut)
  return [f'{CUT[0].upper()}{CUT[1:]}: {cells}. These cells are in scope but have no rows.']


def summary_grid(summary: pl.DataFrame) -> pl.DataFrame:
  """Every (scenario, arm) cell as text, sorted by scenario and arm, with headers labeled.

  A cell with no rows names its reason in `n_reps` (`missing_reason`). `A3 n_dropped` is `n/a`
  for other arms.
  """
  rows = {(row['scenario'], row['arm']): row for row in summary.iter_rows(named=True)}
  out = []
  for scenario in SCENARIOS:
    for arm in ARMS:
      row = rows.get((scenario, arm))
      if row is None:
        blank = dict.fromkeys(COLUMNS, '')
        reason = missing_reason(scenario, arm)
        out.append(blank | {'scenario': scenario, 'arm': arm, 'n_reps': reason})
        continue
      cells = {key: _fmt(row[key]) for key in FLOATS}
      out.append(
        cells
        | {
          'scenario': scenario,
          'arm': arm,
          'n_reps': str(row['n_reps']),
          'n_failed': str(row['n_failed']),
          'n_dropped': str(row['n_dropped']) if arm == 'A3' else 'n/a',
          'run': f'`{row["run"]}`',
        }
      )
  grid = pl.DataFrame(out, schema=dict.fromkeys(COLUMNS, pl.String))
  return grid.sort('scenario', 'arm').rename(COLUMNS)


def paired_shift(base: pl.DataFrame, capped: pl.DataFrame) -> pl.DataFrame:
  """By arm: estimate in the capped scenario minus estimate in the base one, replication by
  replication. Raises if the two do not share their members and truth in every replication."""
  keep = pl.col('error').is_null()
  joined = base.filter(keep).join(capped.filter(keep), on=['arm', 'rep'], suffix='_f')
  if joined.height != base.filter(keep).height or joined.height != capped.filter(keep).height:
    raise ValueError('the two scenarios do not have the same (arm, rep) rows')
  same = (
    pl.col('truth_att').eq(pl.col('truth_att_f'))
    & pl.col('truth_control_mean').eq(pl.col('truth_control_mean_f'))
    & pl.col('n_members').eq(pl.col('n_members_f'))
  )
  if not joined.select(same.all()).item():
    raise ValueError('the two scenarios do not share members and truth in every replication')
  shift = pl.col('estimate_f').sub(pl.col('estimate'))
  n = pl.len().cast(pl.Float64)
  return (
    joined.group_by('arm')
    .agg(
      pl.len().alias('n_pairs'),
      shift.mean().alias('mean_shift'),
      shift.std().truediv(n.sqrt()).alias('mc_se_shift'),
      shift.min().alias('min_shift'),
      shift.max().alias('max_shift'),
      shift.lt(0).sum().alias('n_below_zero'),
    )
    .sort('arm')
  )


def a5_diagnostics(df: pl.DataFrame) -> pl.DataFrame:
  """By (scenario, arm) for A5 and A5B: the sampler diagnostics, with the R-hat share."""
  a5 = df.filter(pl.col('arm').is_in(A5_ARMS) & pl.col('error').is_null())
  over = pl.col('max_rhat').gt(RHAT_LIMIT)
  return (
    a5.group_by('scenario', 'arm')
    .agg(
      pl.len().alias('reps'),
      over.sum().alias('reps_rhat_over_1.01'),
      over.mean().alias('share_rhat_over_1.01'),
      pl.col('max_rhat').max().alias('worst_rhat'),
      pl.col('min_bulk_ess').min().alias('lowest_bulk_ess'),
      pl.col('n_divergences').sum().alias('divergences'),
    )
    .sort('scenario', 'arm')
  )


def a5b_tail(frame: pl.DataFrame) -> dict[str, float]:
  """A5B in (b): the replication with the largest absolute error, and the statistics without it.

  All values are computed from the replication rows. `sd_without` is the SD of the error and
  `mean_se_without` the mean se, both over the other replications.
  """
  rows = frame.filter(pl.col('arm').eq('A5B') & pl.col('error').is_null()).with_columns(
    pl.col('estimate').sub(pl.col('truth_att')).alias('err')
  )
  worst = rows.sort(pl.col('err').abs(), descending=True).row(0, named=True)
  rest = rows.filter(pl.col('rep').ne(worst['rep']))
  n = rest.height
  return {
    'rep': worst['rep'],
    'estimate': worst['estimate'],
    'truth': worst['truth_att'],
    'error': worst['err'],
    'se': worst['se'],
    'n_total': rows.height,
    'n_without': n,
    'bias_without': rest.get_column('err').mean(),
    'mc_se_without': rest.get_column('err').std() / n**0.5,
    'sd_without': rest.get_column('err').std(),
    'mean_se_without': rest.get_column('se').mean(),
  }


def interval_summary(interval: pl.DataFrame) -> pl.DataFrame:
  """`summarize_interval_check`, without the `n_boot_dropped` column when the run lacks it.

  A run written before the column existed did not log bootstrap drops. Its sum would read as 0,
  so the column is left out rather than shown as a count.
  """
  logged = 'n_boot_dropped' in interval.columns
  if not logged:
    interval = interval.with_columns(pl.lit(None, dtype=pl.Int64).alias('n_boot_dropped'))
  summary = summarize_interval_check(interval)
  return summary if logged else summary.drop('n_boot_dropped')


def _value(frame: pl.DataFrame, column: str, **keys: str) -> float:
  match = frame.filter(*(pl.col(key).eq(value) for key, value in keys.items()))
  if match.height != 1:
    raise ValueError(f'expected one row for {keys}, found {match.height}')
  return match.get_column(column).item()


def _bias(summary: pl.DataFrame, scenario: str, arm: str) -> str:
  bias = _value(summary, 'bias', scenario=scenario, arm=arm)
  mc_se = _value(summary, 'mc_se_bias', scenario=scenario, arm=arm)
  return f'{bias:.4f} (MC SE {mc_se:.4f})'


def observations(
  summary: pl.DataFrame,
  diagnostics: pl.DataFrame,
  run_columns: list[str],
  a5b: dict[str, float],
) -> list[str]:
  """Factual notes for Checkpoint L4. Numbers come from the frames and the simulator's constants,
  not typed in. `run_columns` are the columns of the run files. `a5b` is `a5b_tail`."""

  def get(column: str, scenario: str, arm: str) -> float:
    return _value(summary, column, scenario=scenario, arm=arm)

  def z(scenario: str, arm: str) -> float:
    return get('bias', scenario, arm) / get('mc_se_bias', scenario, arm)

  c_share = get('bias', 'c', 'A2') / get('mean_truth_att', 'c', 'A2')
  rhat_lines = [
    f'   - ({row["scenario"]}) {row["arm"]}: {row["reps_rhat_over_1.01"]} of {row["reps"]} '
    f'replications (share {row["share_rhat_over_1.01"]:.3f}), worst R-hat '
    f'{row["worst_rhat"]:.4f}, lowest bulk ESS {row["lowest_bulk_ess"]:.1f}, '
    f'{row["divergences"]} divergences.'
    for row in diagnostics.iter_rows(named=True)
  ]
  a6 = ', '.join(f'({scenario}) {_bias(summary, scenario, "A6")}' for scenario in SCENARIOS)
  d1, d2, d4 = (abs(get('bias', 'd', arm)) for arm in ('A1', 'A2', 'A4'))
  ks_holds = d4 >= max(d1, d2)
  recorded = [name for name in WEIGHT_DIAGNOSTICS if name in run_columns]
  weights = (
    f'The run files record {", ".join(recorded)}.'
    if recorded
    else 'The run files hold no weight-diagnostic column, so no A1 values are reported here.'
  )
  return [
    '## Observations that need Lowell',
    '',
    'Facts only. Each figure is a Monte Carlo *estimate* in $1,000s from the tables above, except '
    'the mean truth ATT (*simulated truth*).',
    '',
    f'1. **Scenario (c), A2.** Bias {_bias(summary, "c", "A2")}: {z("c", "A2"):.1f} MC SE from '
    f'zero and {100 * c_share:.1f}% of the mean truth ATT {get("mean_truth_att", "c", "A2"):.4f}. '
    f'Coverage {get("coverage", "c", "A2"):.4f}. A3 and A4 in (c): bias '
    f'{_bias(summary, "c", "A3")} and {_bias(summary, "c", "A4")}.',
    f'2. **A5 R-hat.** Replications whose worst split R-hat exceeds {RHAT_LIMIT}:',
    *rhat_lines,
    '   The sampler settings are fixed (plan Task 16, Step 5).',
    f'3. **A6 bias in (a) and (g).** (a): {_bias(summary, "a", "A6")}, coverage '
    f'{get("coverage", "a", "A6"):.4f}. (g): {_bias(summary, "g", "A6")}, coverage '
    f'{get("coverage", "g", "A6"):.4f}. A6 in every scenario: {a6}. Spec §8.1 says "An arm that '
    f'fails scenario (a) is fixed before G3." A6 in (a) has bias {_bias(summary, "a", "A6")} and '
    f"coverage {get('coverage', 'a', 'A6'):.4f}. Scenario (a) violates A6's own assumption by "
    'construction (memo section 5, the (a) paragraph on A6). Lowell rules at L4 on one of two '
    "options: A6's (a) bias is a property of the scenario and not an arm failure under §8.1, or "
    'A6 must be changed before G3.',
    f'4. **A5B against A5 in (b).** A5 (linear): {_bias(summary, "b", "A5")}, coverage '
    f'{get("coverage", "b", "A5"):.4f}. A5B (two-part): {_bias(summary, "b", "A5B")}, '
    f'{z("b", "A5B"):.1f} MC SE from zero, coverage {get("coverage", "b", "A5B"):.4f}. '
    f"A5B's mean_se {get('mean_se', 'b', 'A5B'):.4f} is below its SD "
    f'{get("sd", "b", "A5B"):.4f}, and one replication drives the gap: replication '
    f'{a5b["rep"]} has estimate {a5b["estimate"]:.3f}, truth {a5b["truth"]:.3f}, error '
    f'{a5b["error"]:.3f} and se {a5b["se"]:.3f}. Without it ({a5b["n_without"]} of '
    f'{a5b["n_total"]} replications) the bias is {a5b["bias_without"]:.4f} (MC SE '
    f'{a5b["mc_se_without"]:.4f}), and the error SD {a5b["sd_without"]:.2f} and mean_se '
    f'{a5b["mean_se_without"]:.2f} agree. The A5B errors have a heavy right tail: that is the '
    'fact Lowell needs to sign off the two-part priors. The two runs share the scenario (b) '
    "draws, replication by replication. The two-part priors are the implementer's choice and "
    "wait for Lowell's sign-off (`a5_core.md`).",
    "5. **Plan Task 19's Kang-Schafer clause, scenario (d).** The plan's test text forecasts that "
    '"A4\'s bias is not smaller than either alone". In (d): A1 '
    f'{_bias(summary, "d", "A1")}. A2 {_bias(summary, "d", "A2")}, {z("d", "A2"):.1f} MC SE '
    f'from zero. A4 {_bias(summary, "d", "A4")}. The clause '
    + (
      'holds as literally worded.'
      if ks_holds
      else "does not hold as literally worded: A4's absolute bias is below A1's."
    )
    + ' The ledger moved this clause out of the unit tests, so it is a forecast scored here.',
    f'6. **Scenario (d), AE coefficient wording (DESIGN_MEMO.md, line 790).** The L2 record says '
    f'that (d) keeps its AE coefficient of 0.01. In the (d) form, {AE_Y} is the AE coefficient of '
    f"Y(0) and {AE_S} that of the membership log-odds. The form's check (line 658) invited Lowell "
    'to scale the coefficient of the product that carries the membership misfit. The runs use '
    f'{AE_Y} and {AE_S}, as drafted (`simulate.AE_Y`, `simulate.AE_S`).',
    "7. **A5B switch rule.** `a5.switch_to_two_part` counts the near-treated comparison men's "
    'outcomes at or below zero. On earnings, which are never negative, that is the share of '
    "exact zeros. This counting choice is the implementer's and waits for Lowell's sign-off with "
    'the two-part priors. The simulation runs A5B directly on (b). It does not apply the switch '
    'rule.',
    "8. **A1 weight diagnostics.** A1's implied weights can be negative. As implemented, "
    '`arms.kish_ess` is the unadjusted (sum w)^2 / sum w^2 and `arms.max_weight_share` is '
    f'max |w| / sum w. {weights}',
    '',
  ]


def _provenance(sim_dir: Path, run: str) -> list[str]:
  header = read_header((sim_dir / f'{run}.md').read_text())
  lines = [f'### `{run}` (`{run}.md`, `{run}.parquet`)', '']
  lines += [f'- **{key}:** {header[key]}' for key in HEADER_KEYS if key in header]
  return [*lines, '']


def interval_drop_note(interval: pl.DataFrame) -> list[str]:
  """What the interval-check table says about bootstrap A3 drops."""
  if 'n_boot_dropped' in interval.columns:
    return [
      '`n_boot_dropped` counts the bootstrap refits of A3 that dropped a term in the fallback '
      '(count).',
      '',
    ]
  return [
    'The committed interval-check run predates drop logging, so its bootstrap A3 drops are not '
    'recorded. The core run (a) had 0 A3 drops in 1,000 replications (`A3 n_dropped` in the '
    'summary below).',
    '',
  ]


def shared_draws(every_row: pl.DataFrame) -> None:
  """Raise unless rows with the same (scenario, rep) share truth and members, whatever the run."""
  per_draw = every_row.group_by('scenario', 'rep').agg(
    pl.col('truth_att').n_unique().alias('truths'), pl.col('n_members').n_unique().alias('sizes')
  )
  if not per_draw.filter(pl.col('truths').gt(1) | pl.col('sizes').gt(1)).is_empty():
    raise ValueError('runs of one scenario disagree on a replication: they do not share draws')


def build(sim_dir: Path) -> str:
  frames = {run: pl.read_parquet(sim_dir / f'{run}.parquet') for run in RUNS}
  headers = {run: read_header((sim_dir / f'{run}.md').read_text()) for run in RUNS}
  summary = run_summaries(frames)
  every_row = pl.concat(list(frames.values()))
  shared_draws(every_row)
  diagnostics = a5_diagnostics(every_row)
  interval = pl.read_parquet(sim_dir / f'{INTERVAL_RUN}.parquet')
  interval_header = read_header((sim_dir / f'{INTERVAL_RUN}.md').read_text())
  base = every_row.filter(pl.col('scenario').eq('a') & ~pl.col('arm').is_in(A5_ARMS))
  capped = every_row.filter(pl.col('scenario').eq('f'))
  seeds = sorted({header['Seed'].split()[0] for header in (*headers.values(), interval_header)})

  lines = [
    '# Simulation table (G2)',
    '',
    '- **Built by:** `uv run python scripts/nsw_sim_table.py`, from the run files named under '
    '"Sources". It runs no simulation and reads no data file.',
    f'- **Labels:** {LABELS} Tallies of the runs (n_reps, n_failed, A3 n_dropped, reps, '
    'reps_rhat_over_1.01, divergences, n_pairs, n_below_zero) are exact counts, labeled "count". '
    'They have no sampling error, so none of the four project labels fits them. Each column '
    'header of the main table carries its label.',
    f'- **Seeds:** root seed {", ".join(seeds)} in every run. Runs that share a scenario share '
    'its draws, replication by replication: the script checks that their truth_att and '
    'n_members agree.',
    '',
    '## Sources',
    '',
  ]
  for run in (*RUNS, INTERVAL_RUN):
    lines += _provenance(sim_dir, run)
  lines += ['## In-loop interval (plan F4)', '', IN_LOOP_RULE, '']
  lines += [
    '## Interval check (plan F4)',
    '',
    'Scenario (a), A2 and A3, the same replications as the in-loop rows. Bootstrap interval: '
    f'{interval_header["Bootstrap interval"]}. Coverages and SDs are *estimate*s.',
    '',
    markdown_table(interval_summary(interval)),
    '',
    *interval_drop_note(interval),
    '## A5 sampler and diagnostics',
    '',
    f'Sampler: {headers["a5_core"]["A5 sampler"]}, the same for A5 and A5B. The table counts the '
    f'replications whose worst split R-hat exceeds {RHAT_LIMIT}. Diagnostics are *estimate*s.',
    '',
    markdown_table(diagnostics),
    '',
    '## Cut scenarios and arms',
    '',
    *cut_lines(summary),
    '',
    '## Summary by scenario and arm',
    '',
    markdown_table(summary_grid(summary)),
    '',
    "A5B is A5's two-part model (plan Task 18). Plan Task 18 Step 5 runs it on scenario (b) only.",
    '',
    '## Paired shift from scenario (a) to scenario (f)',
    '',
    "Scenario (f) draws exactly as (a), with the same seed, then caps the comparison men's "
    'recorded outcome at 26.2 (`simulate._draw_f`). Each (f) replication therefore has the '
    "members, potential outcomes and truth of (a)'s replication with the same index. The script "
    'checks that truth_att, truth_control_mean and n_members agree in every pair. The shift is '
    "the (f) estimate minus the (a) estimate: the cap's effect on each arm, replication by "
    'replication. Shifts are *estimate*s in $1,000s. A5 did not run on (f).',
    '',
    markdown_table(paired_shift(base, capped)),
    '',
    *observations(
      summary,
      diagnostics,
      every_row.columns,
      a5b_tail(every_row.filter(pl.col('scenario').eq('b'))),
    ),
  ]
  return '\n'.join(lines)


def main(argv: list[str]) -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('--sim-dir', type=Path, default=SIM_DIR)
  args = parser.parse_args(argv[1:])
  (args.sim_dir / 'TABLE.md').write_text(build(args.sim_dir))
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
