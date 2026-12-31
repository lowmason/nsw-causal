"""Stage 6 summaries and the text of `reports/nsw/sim/stage6/TABLE.md`, from the phase 2 rows.

Spec `specs/nsw-benchmark-stage6-simulation.md`, "Goals", "What a correct label is", "Verdicts",
"Sensitivity interval coverage" and "Failures"; plan 8, Task 7 (open items 6 to 8, 10 and 13;
decisions D3 and D4).

Failed rows. A row failed when its `error` is not null, and only then: an arm-fit failure keeps
`n_*`, `tau_r`, `bench` and `n_boot`. Failed rows are counted in `n_failed` and left out of every
rate, coverage and bias. An interval that did not form (null or NaN ends, or lo > hi) is counted
in `n_not_formed`: it is neither a miss nor a failure. An interval that formed and did not cover
is a miss. Coverage counts the ends as covered.

Every summary groups by `scenario, q, arm` (and the method, level, margin or Λ) and sorts on its
keys. Outcomes are in $1,000s. Nothing here runs a simulation or reads an outcome file.
"""

import math

import polars as pl

from nsw_causal import readings
from nsw_causal.intervals import LEVELS, METHODS
from nsw_causal.sensitivity import GRID
from nsw_causal.simpipe_stat import MARGINS, WITHHELD, interval_column, lambda_name
from nsw_causal.simrun import markdown_table
from nsw_causal.verdicts import AGREES, DELTA, INCONCLUSIVE, INCONSISTENT

BOTH = ' + '.join((INCONSISTENT, AGREES))  # the order `verdicts.bias_verdict` gives
OUTCOMES = (AGREES, INCONSISTENT, BOTH, INCONCLUSIVE, WITHHELD)
GROUP = ('scenario', 'q', 'arm')
FIXED_MARGINS = {'frozen': DELTA, 'net': readings.DELTA_NET}  # `sign` is each replication's |bench|
READINGS = ('effect_in_ci', 'std_diff_agrees')
OVERLAP = ('ess_a2', 'n_treated', 'n_control', 'n_comparison')
NOMINAL = 0.95
TEST_SCENARIO = 'a_low'
TEST_Q = 0.5  # open item 13: the Λ = 1 test is read at q = 0.5; other q values are descriptive
TEST_LAMBDA = 1.0
LAMBDA_ARM = 'A2'

_OK = pl.col('error').is_null()


def correct_outcome(bias: float, mc_se: float, delta: float) -> str | None:
  """The correct verdict outcome for a Monte Carlo bias at margin `delta` (open item 7, D4).

  The bias counts as zero when it is 0 or |bias| < 2 mc_se: then "agrees within delta" alone is
  correct. A nonzero bias inside the margin (|bias| <= delta, the end included as in
  `verdicts.bias_verdict`) makes both labels correct; a bias outside it makes "inconsistent"
  alone correct. None when any input is missing or not finite.
  """
  if any(value is None or not math.isfinite(value) for value in (bias, mc_se, delta)):
    return None
  size = abs(bias)
  if size == 0.0 or size < 2.0 * mc_se:
    return AGREES
  return BOTH if size <= delta else INCONSISTENT


def _count(expr: pl.Expr) -> pl.Expr:
  return expr.fill_null(False).sum().cast(pl.Int64)


def _rate(hits: pl.Expr, n: pl.Expr, names: tuple[str, str]) -> list[pl.Expr]:
  """hits / n and its Monte Carlo SE sqrt(p (1 - p) / n); null when n is 0."""
  rate = pl.when(n.gt(0)).then(hits.cast(pl.Float64).truediv(n))
  mc_se = rate.mul(pl.lit(1.0).sub(rate)).truediv(n).sqrt()
  return [rate.alias(names[0]), mc_se.alias(names[1])]


def _end(column: str) -> pl.Expr:
  return pl.col(column).cast(pl.Float64).fill_nan(None)


def _coverage_of(long: pl.DataFrame, keys: tuple[str, ...]) -> pl.DataFrame:
  """Coverage of `tau_r` by `[lo, hi]` by `keys`, from a long frame with `ok`, `lo`, `hi`."""
  lo, hi, tau = pl.col('lo'), pl.col('hi'), pl.col('tau_r')
  formed = (lo.is_not_null() & hi.is_not_null() & lo.le(hi)).fill_null(False)
  ok = pl.col('ok')
  covered = ok & formed & lo.le(tau).fill_null(False) & tau.le(hi).fill_null(False)
  return (
    long.group_by(*keys)
    .agg(
      _count(ok.not_()).alias('n_failed'),
      _count(ok & formed).alias('n_ok'),
      _count(ok & formed.not_()).alias('n_not_formed'),
      _count(covered).alias('_hits'),
    )
    .with_columns(_rate(pl.col('_hits'), pl.col('n_ok'), ('coverage', 'mc_se')))
    .drop('_hits')
    .sort(*keys)
  )


def coverage(rows: pl.DataFrame) -> pl.DataFrame:
  """By scenario, q, arm, method, level: coverage of tau_R by the estimate interval, its MC SE,
  `n_ok` (formed), `n_failed` and `n_not_formed`."""
  parts = [
    rows.select(
      *GROUP,
      pl.lit(method).alias('method'),
      pl.lit(level).alias('level'),
      _OK.alias('ok'),
      pl.col('tau_r'),
      _end(interval_column(method, 'est', level, 'lo')).alias('lo'),
      _end(interval_column(method, 'est', level, 'hi')).alias('hi'),
    )
    for method in METHODS
    for level in LEVELS
  ]
  return _coverage_of(pl.concat(parts), (*GROUP, 'method', 'level'))


def mc_bias(rows: pl.DataFrame) -> pl.DataFrame:
  """By scenario, q, arm: the mean of estimate - tau_R over rows with a null `error`, its MC SE
  SD / sqrt(n), `n_ok`, `n_failed` and the mean tau_R (*simulated truth*)."""
  error = pl.col('estimate').sub(pl.col('tau_r')).filter(_OK)
  n_ok = error.count()
  return (
    rows.group_by(*GROUP)
    .agg(
      n_ok.cast(pl.Int64).alias('n_ok'),
      _count(_OK.not_()).alias('n_failed'),
      error.mean().alias('mc_bias'),
      error.std().truediv(n_ok.cast(pl.Float64).sqrt()).alias('mc_se'),
      pl.col('tau_r').filter(_OK).mean().alias('mean_tau_r'),
    )
    .sort(*GROUP)
  )


def _row_margin(margin: str, bench: float | None) -> float | None:
  if margin == 'sign':
    return None if bench is None else abs(bench)
  return FIXED_MARGINS[margin]


def label_rates(rows: pl.DataFrame) -> pl.DataFrame:
  """By scenario, q, arm, method, margin, outcome: the rate of each of `OUTCOMES` and its MC SE.

  The rate is over the rows that did not fail and have a verdict (`n_ok`); a null verdict (the
  interval did not form) is counted in `n_not_formed`. The five rates of a cell sum to 1.
  `correct_share` is the share of those rows for which the outcome is the correct one
  (`correct_outcome` of the cell's `mc_bias` at the margin): 1 or 0 at the fixed margins, and per
  replication at `sign`, whose margin is the replication's own |bench|.
  """
  keys = (*GROUP, 'method', 'margin')
  long = pl.concat(
    [
      rows.select(
        *GROUP,
        pl.lit(method).alias('method'),
        pl.lit(margin).alias('margin'),
        _OK.alias('ok'),
        pl.col('bench'),
        pl.col(f'verdict_{method}_{margin}').alias('verdict'),
      )
      for method in METHODS
      for margin in MARGINS
    ]
  )
  counted = long.filter(pl.col('ok') & pl.col('verdict').is_not_null())
  unknown = counted.filter(pl.col('verdict').is_in(OUTCOMES).not_())
  if unknown.height:
    raise ValueError(f'unknown verdict values {sorted(set(unknown.get_column("verdict")))}')
  bias = mc_bias(rows).select(*GROUP, 'mc_bias', 'mc_se')
  counted = counted.join(bias, on=list(GROUP), how='left')
  correct = [
    correct_outcome(b, s, _row_margin(margin, bench))
    for b, s, margin, bench in counted.select('mc_bias', 'mc_se', 'margin', 'bench').iter_rows()
  ]
  counted = counted.with_columns(pl.Series('correct', correct, dtype=pl.String))
  totals = long.group_by(*keys).agg(
    _count(pl.col('ok').not_()).alias('n_failed'),
    _count(pl.col('ok') & pl.col('verdict').is_not_null()).alias('n_ok'),
    _count(pl.col('ok') & pl.col('verdict').is_null()).alias('n_not_formed'),
  )
  order = pl.DataFrame({'outcome': OUTCOMES, '_order': range(len(OUTCOMES))})
  hits = counted.group_by(*keys, 'verdict').agg(pl.len().alias('_hits'))
  right = counted.group_by(*keys, 'correct').agg(pl.len().alias('_right'))
  return (
    totals.join(order, how='cross')
    .join(hits.rename({'verdict': 'outcome'}), on=[*keys, 'outcome'], how='left')
    .join(right.rename({'correct': 'outcome'}), on=[*keys, 'outcome'], how='left')
    .with_columns(pl.col('_hits', '_right').fill_null(0))
    .with_columns(
      *_rate(pl.col('_hits'), pl.col('n_ok'), ('rate', 'mc_se')),
      pl.when(pl.col('n_ok').gt(0))
      .then(pl.col('_right').truediv(pl.col('n_ok')))
      .alias('correct_share'),
    )
    .sort(*keys, '_order')
    .select(*keys, 'outcome', 'n_ok', 'n_failed', 'n_not_formed', 'rate', 'mc_se', 'correct_share')
  )


def reading_rates(rows: pl.DataFrame) -> pl.DataFrame:
  """By scenario, q, arm, reading: the rate at which each RCT-DUPLICATE reading (`READINGS`)
  holds, with MC SE, over rows that did not fail and could form it (`n_ok`)."""
  keys = (*GROUP, 'reading')
  long = pl.concat(
    [
      rows.select(*GROUP, pl.lit(name).alias('reading'), _OK.alias('ok'), pl.col(name).alias('v'))
      for name in READINGS
    ]
  )
  ok, value = pl.col('ok'), pl.col('v')
  return (
    long.group_by(*keys)
    .agg(
      _count(ok.not_()).alias('n_failed'),
      _count(ok & value.is_not_null()).alias('n_ok'),
      _count(ok & value.is_null()).alias('n_not_formed'),
      _count(ok & value).alias('_hits'),
    )
    .with_columns(_rate(pl.col('_hits'), pl.col('n_ok'), ('rate', 'mc_se')))
    .drop('_hits')
    .sort(*keys)
  )


def lambda_coverage(rows: pl.DataFrame) -> pl.DataFrame:
  """A2, by scenario, q, Λ: coverage of tau_R by `[cil_lo, cil_hi]`, MC SE, `n_ok`, `n_failed`
  and `n_not_formed` (fewer than `sensitivity.MIN_REPLICATES` refits)."""
  a2 = rows.filter(pl.col('arm').eq(LAMBDA_ARM))
  parts = [
    a2.select(
      *GROUP,
      pl.lit(lam).alias('lam'),
      _OK.alias('ok'),
      pl.col('tau_r'),
      _end(f'cil_lo_{lambda_name(lam)}').alias('lo'),
      _end(f'cil_hi_{lambda_name(lam)}').alias('hi'),
    )
    for lam in GRID
  ]
  return _coverage_of(pl.concat(parts), (*GROUP, 'lam'))


def lambda_one_test(rows: pl.DataFrame) -> dict:
  """The Λ = 1 pass rule in `a_low` at q = 0.5 (spec, Lowell): passed when the coverage is at
  least 0.95 - 2 MC SE, over the A2 replications that did not fail."""
  cell = lambda_coverage(rows).filter(
    pl.col('scenario').eq(TEST_SCENARIO), pl.col('q').eq(TEST_Q), pl.col('lam').eq(TEST_LAMBDA)
  )
  if cell.height != 1 or cell.get_column('coverage').item() is None:
    raise ValueError(f'no formed CI_Λ for {TEST_SCENARIO} at q = {TEST_Q}, Λ = {TEST_LAMBDA}')
  out = cell.row(0, named=True)
  threshold = NOMINAL - 2.0 * out['mc_se']
  return {
    'coverage': out['coverage'],
    'mc_se': out['mc_se'],
    'threshold': threshold,
    'passed': bool(out['coverage'] >= threshold),
    'n_ok': out['n_ok'],
    'n_failed': out['n_failed'],
    'n_not_formed': out['n_not_formed'],
  }


def _reasons(rows: pl.DataFrame) -> pl.DataFrame:
  """By scenario, q, arm: 'Reason: n; ...' over the failed replications, reasons sorted."""
  reason = pl.col('error').str.split(':').list.first().str.strip_chars()
  counts = (
    rows.filter(_OK.not_())
    .group_by(*GROUP, reason.alias('reason'))
    .agg(pl.col('rep').n_unique().alias('n'))
    .sort(*GROUP, 'reason')
  )
  joined: dict[tuple, list[str]] = {}
  for scenario, q, arm, name, n in counts.iter_rows():
    joined.setdefault((scenario, q, arm), []).append(f'{name}: {n}')
  return pl.DataFrame(
    [{'scenario': s, 'q': q, 'arm': a, 'reasons': '; '.join(v)} for (s, q, a), v in joined.items()],
    schema={'scenario': pl.String, 'q': pl.Float64, 'arm': pl.String, 'reasons': pl.String},
  )


def failure_summary(rows: pl.DataFrame) -> pl.DataFrame:
  """By scenario, q, arm: replications, failed replications and their reasons (distinct reps),
  and failed bootstrap replicates per replication that did not fail (median, 90th percentile,
  max)."""
  failed = pl.col('n_boot_failed').filter(_OK)
  summary = rows.group_by(*GROUP).agg(
    pl.col('rep').n_unique().cast(pl.Int64).alias('n_reps'),
    _count(_OK.not_()).alias('n_failed'),
    _count(_OK).alias('n_ok'),
    failed.median().alias('replicates_failed_median'),
    failed.quantile(0.9, interpolation='linear').alias('replicates_failed_p90'),
    failed.max().alias('replicates_failed_max'),
  )
  return (
    summary.join(_reasons(rows), on=list(GROUP), how='left')
    .with_columns(pl.col('reasons').fill_null('none'))
    .sort(*GROUP)
    .select(
      *GROUP,
      'n_reps',
      'n_ok',
      'n_failed',
      'reasons',
      'replicates_failed_median',
      'replicates_failed_p90',
      'replicates_failed_max',
    )
  )


def overlap_summary(rows: pl.DataFrame) -> pl.DataFrame:
  """By scenario, q, statistic: the realized ESS of A2's odds weights and the retained counts,
  one value per replication (the arms share them), over replications whose value exists."""
  per_rep = rows.sort(*GROUP, 'rep').unique(subset=['scenario', 'q', 'rep'], keep='first')
  order = pl.DataFrame({'statistic': OVERLAP, '_order': range(len(OVERLAP))})
  long = pl.concat(
    [
      per_rep.select(
        'scenario', 'q', pl.lit(name).alias('statistic'), pl.col(name).cast(pl.Float64).alias('v')
      )
      for name in OVERLAP
    ]
  ).drop_nulls('v')
  value = pl.col('v')
  return (
    long.group_by('scenario', 'q', 'statistic')
    .agg(
      pl.len().cast(pl.Int64).alias('n_reps'),
      value.mean().alias('mean'),
      value.std().truediv(pl.len().cast(pl.Float64).sqrt()).alias('mc_se'),
      value.min().alias('min'),
      value.quantile(0.1, interpolation='linear').alias('p10'),
      value.median().alias('median'),
      value.quantile(0.9, interpolation='linear').alias('p90'),
      value.max().alias('max'),
    )
    .join(order, on='statistic', how='left')
    .sort('scenario', 'q', '_order')
    .drop('_order')
  )


# --- TABLE.md ---------------------------------------------------------------------------------

LABELS = (
  'Units are $1,000s. tau_R is *simulated truth*: the mean of y1 - y0 over the retained members '
  'of each replication. Monte Carlo biases, rates, coverages, realized ESS and retained counts, '
  'and their MC SEs, are Monte Carlo *estimate*s. The scenarios, k, the BART settings, B, '
  'delta = 3.4, the net margin 1.35 and the trimming rule (c = 0.9, q) are *assumption*s. Tallies '
  '(n_reps, n_ok, n_failed, n_not_formed, failed replicates) are exact counts, labeled "count". '
  'Every result is *exploratory* (after G5; no outcome is loaded, `ACCESS_LOG.md` gains no line).'
)
NOT_SHOWN = (
  'The simulation shows how arms A2 and A6 and the verdict rules behave under three chosen '
  'processes (`a`, `a_low`, `e_low`). It cannot show that an arm is right on the real data '
  '(R24, critique C33). The rates hold for these processes and this overlap only. The region is '
  'not redrawn inside each bootstrap replicate, so the intervals treat the trimmed region as '
  'fixed. The placebo verdict, the A6 pre-trend gate and the A0, A1, A3, A4 and A5 verdicts are '
  'not simulated. In `e_low`, U is Normal, so no finite Λ satisfies the sensitivity model '
  'exactly, and its CI_Λ coverage is *descriptive*.'
)
COUNT = '(count)'
EST = '(*estimate*)'


def role(scenario: str, arm: str) -> str:
  """How a cell's rates are read (spec, "What a correct label is")."""
  if scenario == 'e_low':
    return 'hidden confounder U: detection'
  if arm == 'A6':
    return 'biased arm (L4)'
  return 'sound design: "inconsistent" is a false alarm'


def _with_role(frame: pl.DataFrame) -> pl.DataFrame:
  roles = [role(s, a) for s, a in frame.select('scenario', 'arm').iter_rows()]
  index = frame.columns.index('arm') + 1
  return frame.insert_column(index, pl.Series('role', roles, dtype=pl.String))


def _labeled(frame: pl.DataFrame, labels: dict[str, str]) -> pl.DataFrame:
  return frame.rename({column: f'{column} {label}' for column, label in labels.items()})


def _fmt(value: float | None) -> str:
  return 'n/a' if value is None or math.isnan(value) else f'{value:.4f}'


def _mark(share: float | None) -> str:
  if share is None or share == 0.0:
    return ''
  return ' [correct]' if share == 1.0 else f' [correct in {share:.3f}]'


def _rates_grid(rates: pl.DataFrame) -> pl.DataFrame:
  """One row per scenario, q, arm, method, margin; one column per outcome: rate (MC SE)."""
  keys = (*GROUP, 'method', 'margin')
  cells: dict[tuple, dict] = {}
  for row in rates.iter_rows(named=True):
    key = tuple(row[k] for k in keys)
    cell = cells.setdefault(
      key,
      dict(zip(keys, key, strict=True))
      | {f'n_ok {COUNT}': row['n_ok'], f'n_failed {COUNT}': row['n_failed']}
      | {f'n_not_formed {COUNT}': row['n_not_formed']},
    )
    text = f'{_fmt(row["rate"])} ({_fmt(row["mc_se"])}){_mark(row["correct_share"])}'
    cell[f'{row["outcome"]} {EST}'] = text
  frame = pl.DataFrame(list(cells.values()), infer_schema_length=None)
  return _with_role(frame)


def _correct_table(rows: pl.DataFrame) -> pl.DataFrame:
  bias = mc_bias(rows)
  extra = {
    f'correct at {name} ({delta})': [
      correct_outcome(b, s, delta) or 'n/a' for b, s in bias.select('mc_bias', 'mc_se').iter_rows()
    ]
    for name, delta in FIXED_MARGINS.items()
  }
  frame = bias.with_columns(
    *(pl.Series(name, values, dtype=pl.String) for name, values in extra.items()),
    pl.lit('per replication: abs(bench)').alias('correct at sign'),
  )
  frame = _with_role(frame)
  return _labeled(
    frame,
    {
      'n_ok': COUNT,
      'n_failed': COUNT,
      'mc_bias': EST,
      'mc_se': EST,
      'mean_tau_r': '(*simulated truth*)',
    },
  )


def _coverage_labels() -> dict[str, str]:
  return {
    'n_failed': COUNT,
    'n_ok': COUNT,
    'n_not_formed': COUNT,
    'coverage': EST,
    'mc_se': EST,
  }


def _lambda_table(rows: pl.DataFrame) -> pl.DataFrame:
  table = lambda_coverage(rows)
  test = pl.col('scenario').eq(TEST_SCENARIO) & pl.col('q').eq(TEST_Q)
  reading = pl.when(test).then(pl.lit('test (Λ = 1 pass rule)')).otherwise(pl.lit('*descriptive*'))
  table = table.with_columns(reading.alias('reading')).select(
    *GROUP, 'lam', 'reading', *[c for c in table.columns if c not in (*GROUP, 'lam')]
  )
  return _labeled(table, _coverage_labels() | {'lam': '(*assumption*)'})


def _lambda_line(rows: pl.DataFrame) -> str:
  head = f'Λ = 1 test (`{TEST_SCENARIO}`, q = {TEST_Q})'
  try:
    test = lambda_one_test(rows)
  except ValueError:
    return f'{head}: not available (no formed CI_Λ at Λ = 1).'
  verdict = 'passed' if test['passed'] else 'not passed'
  return (
    f'{head}: coverage {test["coverage"]:.4f} (MC SE {test["mc_se"]:.4f}) *estimate*, threshold '
    f'0.95 - 2 x MC SE = {test["threshold"]:.4f}, over {test["n_ok"]} replications that did not '
    f'fail ({test["n_failed"]} failed, {test["n_not_formed"]} not formed): **{verdict}**.'
  )


def _phase1_table(phase1_meta: pl.DataFrame) -> pl.DataFrame:
  out = []
  for (name,), meta in sorted(phase1_meta.group_by('name'), key=lambda item: item[0]):
    settings = sorted(set(meta.select('ndpost', 'nskip', 'chains').iter_rows()))
    out.append(
      {
        'scenario': name,
        'k (*assumption*)': ', '.join(f'{k:g}' for k in sorted(set(meta.get_column('k')))),
        'BART ndpost/nskip/chains (*assumption*)': ', '.join(
          '/'.join(map(str, s)) for s in settings
        ),
        f'reps {COUNT}': meta.height,
        f'doubled {COUNT}': int(meta.get_column('doubled').sum()),
        f'stability check on an empty region {COUNT}': meta.get_column('changed_nsw').null_count(),
      }
    )
  return pl.DataFrame(out)


def render(rows: pl.DataFrame, phase1_meta: pl.DataFrame, header: dict[str, str]) -> str:
  """The text of `TABLE.md`: the header with labels, then every Goal's section in order."""
  coverage_table = _labeled(coverage(rows), _coverage_labels())
  grid_rows = rows.filter(pl.col('scenario').eq(TEST_SCENARIO))
  overlap = _labeled(
    overlap_summary(rows),
    {k: EST for k in ('mean', 'mc_se', 'min', 'p10', 'median', 'p90', 'max')} | {'n_reps': COUNT},
  )
  failures = _labeled(
    failure_summary(rows),
    {
      'n_reps': COUNT,
      'n_ok': COUNT,
      'n_failed': COUNT,
      'reasons': COUNT,
      'replicates_failed_median': COUNT,
      'replicates_failed_p90': COUNT,
      'replicates_failed_max': COUNT,
    },
  )
  readings_table = _labeled(
    _with_role(reading_rates(rows)),
    {'n_failed': COUNT, 'n_ok': COUNT, 'n_not_formed': COUNT, 'rate': EST, 'mc_se': EST},
  )
  lines = ['# Stage 6 simulation table', '']
  lines += [f'- **{key}:** {value}' for key, value in header.items()]
  lines += [f'- **Labels:** {LABELS}', '']
  lines += [
    '## Failures',
    '',
    'A replication failed when its row has an `error` (an empty region, an empty group, or an '
    'arm fit that failed on the full groups). It is not redrawn, and it is left out of every '
    'rate and coverage below, with its count beside them. A replication that formed an interval '
    'and did not cover counts as a miss, never as a failure. Reasons count failed replications. '
    'The `replicates_failed_*` columns count failed bootstrap replicates per replication that '
    'did not fail, of B.',
    '',
    markdown_table(failures),
    '',
    '## Monte Carlo bias and the correct outcome',
    '',
    'The Monte Carlo bias is the mean of estimate - tau_R over the replications that did not '
    'fail. It counts as zero when its size is below twice its MC SE (D4). Zero: "agrees within '
    'delta" alone is correct. Nonzero and inside the margin: "inconsistent + agrees within '
    'delta" is correct. Outside the margin: "inconsistent" alone is correct. At the '
    "sign-preserving margin the margin is each replication's own |bench|. A6 is biased by design "
    "in scenario (a) (Lowell's ruling at L4), so in `a` and `a_low` it is a biased arm, and its "
    'rates are not read as false alarms. For a sound design whose bias counts as nonzero under '
    'D4, "inconsistent + agrees within delta" is marked correct, but the headline reading is '
    "the role column: that outcome is read as a false alarm (Lowell's ruling, 2026-12-31).",
    '',
    markdown_table(_correct_table(rows)),
    '',
    '## Verdict outcome rates',
    '',
    'Each cell is the rate (MC SE) of the outcome over the replications that did not fail and '
    'formed the interval (`n_ok`). "[correct]" marks the correct outcome; at the sign margin '
    '"[correct in s]" gives the share s of replications for which it is correct. The verdicts '
    'of the frozen rule use the percentile interval (`pct`); the studentized (`stud`) and BCa '
    f'(`bca`) rates are beside them. Margins: frozen {DELTA}, net {readings.DELTA_NET}, sign '
    f'|bench| (*assumption*s). "{WITHHELD}": more than 1% of the replicates failed (D3).',
    '',
    markdown_table(_rates_grid(label_rates(rows))),
    '',
    "The RCT-DUPLICATE readings (R6): `effect_in_ci` (the estimate lies in the benchmark's 95% "
    'interval) and `std_diff_agrees`.',
    '',
    markdown_table(readings_table),
    '',
    '## Coverage of τ_R',
    '',
    'Coverage of tau_R (*simulated truth*) by the estimate interval, nominal 0.90 and 0.95. An '
    'interval that did not form is counted in `n_not_formed`, neither a miss nor a failure.',
    '',
    markdown_table(coverage_table),
    '',
    '## CI_Λ coverage',
    '',
    "Coverage of tau_R by A2's sensitivity interval CI_Λ at each Λ of the frozen grid. The test "
    f'is `{TEST_SCENARIO}` at q = {TEST_Q}; every other row is *descriptive* (`e_low`: U is '
    'Normal, so no finite Λ satisfies the model; the other q values and scenario `a`: open item '
    '13).',
    '',
    markdown_table(_lambda_table(rows)),
    '',
    _lambda_line(rows),
    '',
    '## The q grid (`a_low`)',
    '',
    f'Coverage of tau_R and the Monte Carlo bias in `{TEST_SCENARIO}` at each posterior share q.',
    '',
    markdown_table(_labeled(coverage(grid_rows), _coverage_labels())),
    '',
    markdown_table(_correct_table(grid_rows)),
    '',
    '## Realized overlap',
    '',
    "The Kish ESS of A2's odds weights over the retained comparison men and the retained counts, "
    "one value per replication (every replication's values are in `phase2_<scenario>.parquet`, "
    'columns `ess_a2`, `n_treated`, `n_control`, `n_comparison`). Phase 1: k, the BART settings '
    'and the doubled fits.',
    '',
    markdown_table(overlap),
    '',
    markdown_table(_phase1_table(phase1_meta)),
    '',
    '## What this cannot show',
    '',
    NOT_SHOWN,
  ]
  return '\n'.join(lines)
