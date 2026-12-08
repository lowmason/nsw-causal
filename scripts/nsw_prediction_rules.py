"""Score the 49 simulation predictions under two rules, `reports/nsw/results/prediction_rules.md`.

  uv run python scripts/nsw_prediction_rules.py

Plan 4, Task 6 (requirement 12). It reads the committed run files in `reports/nsw/sim/` through
`simrun.summarize` and applies `nsw_causal.scoring`. It loads no outcome, runs no simulation and
edits neither the memo nor the predictions. Values are in $1,000s. Every number is *exploratory*
and names its simulation scenario.
"""

import importlib.metadata
import subprocess
from pathlib import Path

import polars as pl

from nsw_causal.scoring import BUNDLES, CLAIMS, bound, bundle_verdict, near_bound, score
from nsw_causal.simrun import summarize

ROOT = Path(__file__).resolve().parents[1]
SIM_DIR = ROOT / 'reports' / 'nsw' / 'sim'
OUTPUT = ROOT / 'reports' / 'nsw' / 'results' / 'prediction_rules.md'
# The runs of `scripts/nsw_sim_table.py` RUNS. `interval_check` repeats (a) A2 and A3: not read.
RUNS = ('core', 'a5_core', 'a5_two_part_b', 'a6_g', 'g_levels', 'd_f')
RULES = ('single_005', 'two_tier')
SCENARIOS = ('a', 'b', 'c', 'd', 'e', 'f', 'g')
NOT_SCORED = 'not scored'


def cell_summaries() -> pl.DataFrame:
  """One row per (scenario, arm) with the unrounded bias, MC SE and mean truth ATT."""
  summary = pl.concat([summarize(pl.read_parquet(SIM_DIR / f'{run}.parquet')) for run in RUNS])
  repeated = summary.filter(pl.struct('scenario', 'arm').is_duplicated())
  if not repeated.is_empty():
    raise ValueError(f'(scenario, arm) in more than one run: {repeated.select("scenario", "arm")}')
  return summary.select('scenario', 'arm', 'bias', 'mc_se_bias', 'mean_truth_att')


def _row_scores(kind, b, s, t) -> dict:
  if kind is None:
    return {
      'bound_single': None,
      'bound_two_tier': None,
      'single_005': NOT_SCORED,
      'two_tier': NOT_SCORED,
      'near_single': False,
      'near_two_tier': False,
    }
  return {
    'bound_single': bound(kind, s, t, 'single_005'),
    'bound_two_tier': bound(kind, s, t, 'two_tier'),
    'single_005': score(kind, b, s, t, 'single_005'),
    'two_tier': score(kind, b, s, t, 'two_tier'),
    'near_single': near_bound(kind, b, s, t, 'single_005'),
    'near_two_tier': near_bound(kind, b, s, t, 'two_tier'),
  }


def score_table() -> pl.DataFrame:
  """The 49 claim rows with bias, MC SE, T, the bound and the score under each rule."""
  cells = {(row['scenario'], row['arm']): row for row in cell_summaries().iter_rows(named=True)}
  out = []
  for row, scenario, arm, kind in CLAIMS:
    cell = cells.get((scenario, arm))
    if cell is None:
      if kind is not None:
        raise ValueError(f'row {row}: no simulation rows for ({scenario}) {arm}')
      b = s = t = None
    else:
      b, s, t = cell['bias'], cell['mc_se_bias'], cell['mean_truth_att']
    out.append(
      {
        'row': row,
        'scenario': scenario,
        'arm': arm,
        'kind': kind,
        'bias': b,
        'mc_se': s,
        'truth': t,
      }
      | _row_scores(kind, b, s, t)
    )
  return pl.DataFrame(out, schema_overrides={'kind': pl.String, 'bias': pl.Float64}, strict=False)


def bundle_table(table: pl.DataFrame) -> pl.DataFrame:
  """Memo item 4 under each rule: one row per bundle with its verdicts and scored-row hit counts."""
  out = []
  for label, rows in BUNDLES:
    part = table.filter(pl.col('row').is_in(rows))
    entry = {'bundle': label, 'rows': f'{rows[0]} to {rows[-1]}'}
    for rule in RULES:
      scores = part.get_column(rule).to_list()
      scored = [s for s in scores if s != NOT_SCORED]
      entry[rule] = bundle_verdict(scores)
      entry[f'{rule}_hits'] = f'{scored.count("hit")} of {len(scored)}'
    out.append(entry)
  return pl.DataFrame(out)


def _f(value: float | None, places: int = 4) -> str:
  return '' if value is None else f'{value:.{places}f}'


def _count(table: pl.DataFrame, column: str, label: str) -> int:
  return table.filter(pl.col(column).eq(label)).height


def _md(headers: list[str], rows: list[list[str]]) -> list[str]:
  lines = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
  lines.extend('| ' + ' | '.join(row) + ' |' for row in rows)
  return lines


def _row_lines(table: pl.DataFrame) -> list[str]:
  headers = [
    'Row',
    'Scenario',
    'Arm',
    'Claim',
    'Bias (*exploratory*)',
    'MC SE',
    'T (*simulated truth*)',
    'Bound, first rule',
    'Score, first rule',
    'Bound, two-tier',
    'Score, two-tier',
    'Near the two-tier bound',
  ]
  rows = []
  for r in table.iter_rows(named=True):
    rows.append(
      [
        str(r['row']),
        f'({r["scenario"]})',
        r['arm'],
        r['kind'] or 'arm did not run',
        _f(r['bias']),
        _f(r['mc_se']),
        _f(r['truth']),
        _f(r['bound_single']),
        r['single_005'],
        _f(r['bound_two_tier']),
        r['two_tier'],
        'yes' if r['near_two_tier'] else '',
      ]
    )
  return _md(headers, rows)


def _scenario_lines(table: pl.DataFrame) -> list[str]:
  rows = []
  for scenario in SCENARIOS:
    part = table.filter(pl.col('scenario').eq(scenario))
    cells = [f'({scenario})']
    for rule in RULES:
      cells += [str(_count(part, rule, label)) for label in ('hit', 'miss', NOT_SCORED)]
    rows.append(cells)
  headers = ['Scenario'] + [
    f'{name}, {label}'
    for name in ('first rule', 'two-tier')
    for label in ('hit', 'miss', 'not scored')
  ]
  return _md(headers, rows)


def _bundle_lines(bundles: pl.DataFrame) -> list[str]:
  rows = [
    [
      r['bundle'],
      r['rows'],
      r['single_005_hits'],
      r['single_005'],
      r['two_tier_hits'],
      r['two_tier'],
    ]
    for r in bundles.iter_rows(named=True)
  ]
  headers = [
    'Scenario and bundle (section 5)',
    'Rows',
    'First rule, scored rows that hit',
    'First rule, verdict',
    'Two-tier, scored rows that hit',
    'Two-tier, verdict',
  ]
  return _md(headers, rows)


def _git_head() -> str:
  return subprocess.run(
    ['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=True, capture_output=True, text=True
  ).stdout.strip()


def _versions() -> str:
  names = ('polars', 'numpy')
  return ', '.join(f'{name} {importlib.metadata.version(name)}' for name in names)


COMPARISON_CLAIMS = """\
Comparison claims C1 to C4 (memo "Comparison claims", scored by memo item 6) do not depend on the
bound, so they are reported once, as the memo records them. Figures are *exploratory* and in
\\$1,000s. They come from the memo, not from a new run.

- C1, scenario (d), A3 and A4 limit some of the bias: hit.
- C2, scenario (f), A6 positive total bias, the ceiling adding a nonnegative contribution: hit.
- C3, scenario (f), A0 shifted upward relative to (a), total bias still negative: hit.
- C4, scenario (g), A6 particularly vulnerable, with no fixed relation to the levels arms: hit."""


def render(table: pl.DataFrame, bundles: pl.DataFrame) -> str:
  def total(rule: str) -> str:
    counts = [_count(table, rule, label) for label in ('hit', 'miss', NOT_SCORED)]
    return f'{counts[0]} hits, {counts[1]} misses, {counts[2]} not scored'

  two_tier_misses = table.filter(pl.col('two_tier').eq('miss')).get_column('row').to_list()
  first_misses = table.filter(pl.col('single_005').eq('miss')).get_column('row').to_list()
  flipped = table.filter(pl.col('two_tier').ne(pl.col('single_005'))).get_column('row').to_list()
  near = table.filter(pl.col('near_two_tier')).get_column('row').to_list()
  parts = [
    '# Prediction scoring under two rules (R12, *exploratory*)',
    '',
    'Written by `scripts/nsw_prediction_rules.py`. It is logged in `DEVIATIONS.md` ("After G5").',
    'The memo and the predictions are unchanged. The memo scores stay as recorded.',
    '',
    'The two-tier rule was chosen after the results were seen (critique C35). So its total of',
    "40 hits, 4 misses and 5 not scored is *exploratory*. The first draft's rule (single bound",
    'max(3s, 0.05 T), commit `51f1539`) is set beside it, so that you can see what the choice did.',
    '',
    '- Command: `uv run python scripts/nsw_prediction_rules.py`, run from git HEAD '
    f'`{_git_head()}`.',
    f'- Packages: {_versions()}.',
    '- No outcome load and no model fit. The inputs are the committed run files '
    f'{", ".join(f"`{run}.parquet`" for run in RUNS)} in `reports/nsw/sim/`, read through '
    '`simrun.summarize`. Bias, MC SE and T are the unrounded values.',
    '- Units: \\$1,000s, as in the simulation. The simulation has scenarios (a) to (g), not',
    '  regions. Each row names its scenario. Arm A5 is the Normal model. A5B is not claimed.',
    '- Bounds: first rule B = max(3s, 0.05 T) for every claim. Two-tier rule',
    '  B_U = max(3s, 0.10 T) for "approximately unbiased" and B_B = 3s for "biased"',
    '  (*assumption*s: the factors 3, 0.05, 0.10). An unbiased claim hits when |b| <= B.',
    '  A signed claim hits when |b| > B with that sign. A claim with no firm sign hits when',
    '  |b| > B. Rows 12, 13, 20, 23 to 26, 28 and 40 carry no sign.',
    '',
    '## Totals (49 rows, scenarios (a) to (g), *exploratory*)',
    '',
    f'- Two-tier rule: {total("two_tier")}. Misses at rows {", ".join(map(str, two_tier_misses))}.',
    f'- First rule: {total("single_005")}. Misses at rows {", ".join(map(str, first_misses))}.',
    f'- Rows whose score differs between the rules: {", ".join(map(str, flipped))}.',
    '  Each is a hit under the two-tier rule and a miss under the first rule.',
    '- Near the two-tier bound (|b| between 0.75 and 1.25 times it): '
    f'row {", ".join(map(str, near))}.',
    '  The mark does not change the score.',
    '',
    '## Counts by scenario (*exploratory*)',
    '',
    *_scenario_lines(table),
    '',
    '## The 49 rows (*exploratory*; bias, MC SE, bounds and T in \\$1,000s)',
    '',
    *_row_lines(table),
    '',
    '## Bundles under each rule (memo item 4, *exploratory*)',
    '',
    *_bundle_lines(bundles),
    '',
    'A bundle is a hit when all its scored rows hit, a miss when none hit and partial when only',
    'some hit. Rows not scored do not count either way.',
    '',
    '## Comparison claims',
    '',
    COMPARISON_CLAIMS,
    '',
  ]
  return '\n'.join(parts)


def main() -> None:
  table = score_table()
  OUTPUT.parent.mkdir(parents=True, exist_ok=True)
  OUTPUT.write_text(render(table, bundle_table(table)))
  print(f'wrote {OUTPUT.relative_to(ROOT)}')


if __name__ == '__main__':
  main()
