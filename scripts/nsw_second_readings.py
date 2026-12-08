"""Second readings of the stored bootstrap replicates, `reports/nsw/results/second_readings.md`.

  uv run python scripts/nsw_second_readings.py

Plan 4, Task 3. It reads the stored replicates in `reports/nsw/results/` and the point values that
the results files print, and applies the rules of `nsw_causal.readings`. It loads no outcome and
fits no model. Replicates and rules work in $1,000s. The tables print dollars. Every reading is
*exploratory*, and each uses the bias, benchmark and estimate of one region (plan 4, R2).
"""

import hashlib
import importlib.metadata
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from nsw_causal import readings
from nsw_causal.realdata import summarize_boot
from nsw_causal.verdicts import DELTA, bias_verdict, placebo_verdict

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / 'reports' / 'nsw' / 'results'
OUTPUT = RESULTS_DIR / 'second_readings.md'
PLACEBO_FILE = 'placebo_boot.parquet'
ARMS = ('A2', 'A6')
REPLICATES = 2000
G10_LIMIT = 20
PSID_PLACEBO_WITHHELD = 'withheld (G10); second reading not applied'
PSID_PLACEBO_FROZEN = 'withheld (G10)'
A2_CONDITIONING = {
  'R': 'A2 conditions on 1974 and 1975 earnings and the demographic terms',
  'R_psid': 'A2 conditions on 1974 and 1975 earnings and the demographic terms',
  'R_L': 'A2 conditions on re75 and the demographic terms only',
  'R_N': 'A2 conditions on re75 and the demographic terms only',
}
PLACEBO_REGIONS = {'R': 'R_P', 'R_psid': 'R_P,psid'}


@dataclass(frozen=True)
class Points:
  """Point values of one region in $1,000s, transcribed from the results files."""

  bench: float
  att_a2: float
  att_a6: float
  b_a2: float
  b_a6: float


POINTS: dict[str, Points] = {
  # benchmark.md:27,48,51,124,127
  'R': Points(bench=2.0373, att_a2=1.92543, att_a6=2.23017, b_a2=-0.111874, b_a6=0.192875),
  # psid.md:186,197,200,210,213
  'R_psid': Points(bench=0.128368, att_a2=-0.847711, att_a6=0.394861, b_a2=-0.97608, b_a6=0.266493),
  # lalonde.md:75-79
  'R_L': Points(bench=1.00361, att_a2=-0.420914, att_a6=0.565647, b_a2=-1.42452, b_a6=-0.437961),
  # dw_no74.md:69-73
  'R_N': Points(bench=2.07317, att_a2=1.56608, att_a6=2.85774, b_a2=-0.507088, b_a6=0.784572),
}

BOOT_FILES: dict[str, str] = {
  'R': 'boot_r_cps_step6.parquet',
  'R_psid': 'boot_r_psid.parquet',
  'R_L': 'boot_r_lalonde.parquet',
  'R_N': 'boot_r_dw_no74.parquet',
}

# The frozen verdict of each (region, arm) as the results files print it.
FROZEN: dict[tuple[str, str], str] = {
  ('R', 'A2'): 'agrees within delta',  # benchmark.md:59
  ('R', 'A6'): 'agrees within delta',  # benchmark.md:60
  ('R_psid', 'A2'): 'agrees within delta',  # psid.md:221
  ('R_psid', 'A6'): 'agrees within delta',  # psid.md:222
  ('R_L', 'A2'): 'inconsistent, agrees within delta',  # lalonde.md:85
  ('R_L', 'A6'): 'agrees within delta',  # lalonde.md:86
  ('R_N', 'A2'): 'agrees within delta',  # dw_no74.md:79
  ('R_N', 'A6'): 'agrees within delta',  # dw_no74.md:80
}

# The 90% interval of the A2-weighted RE75 - RE74 contrast ($1,000s) and its failed replicates.
PRETREND: dict[str, tuple[tuple[float, float], int] | None] = {
  'R': ((-1.07417, 0.159327), 0),  # pretrend.md:20, on R_P
  'R_psid': ((-3.22795, -0.818625), 44),  # psid.md:176, on R_P,psid
  'R_L': None,  # no 1974 earnings
  'R_N': None,  # no pre-trend run (plan 3, D2)
}


def load_draws(region: str) -> pl.DataFrame:
  return pl.read_parquet(RESULTS_DIR / BOOT_FILES[region])


def load_placebo_draws() -> pl.DataFrame:
  return pl.read_parquet(RESULTS_DIR / PLACEBO_FILE)


def placebo_ci90(draws: pl.DataFrame) -> tuple[float, float]:
  """The 90% percentile interval of the non-NaN `delta_p` draws, in $1,000s."""
  summary = summarize_boot({'delta_p': math.nan}, draws, ['delta_p'])
  return summary.item(0, 'lo90'), summary.item(0, 'hi90')


def _join(verdict: tuple[str, ...]) -> str:
  return ', '.join(verdict)


def _intervals(
  point: dict[str, float], draws: pl.DataFrame, column: str
) -> tuple[tuple[float, float], tuple[float, float]]:
  row = summarize_boot(point, draws, [column]).row(0, named=True)
  return (row['lo95'], row['hi95']), (row['lo90'], row['hi90'])


def pretrend_text(region: str) -> tuple[str, int | None]:
  """The A6 pre-trend gate with the failed count beside it, and the count (None without one)."""
  record = PRETREND[region]
  if record is None:
    return readings.pretrend_gate(None), None
  ci90, failed = record
  gate = readings.pretrend_gate(ci90)
  if failed > G10_LIMIT:
    gate = f'{gate} ({failed} of {REPLICATES:,} failed; G10 limit {G10_LIMIT})'
  return gate, failed


def region_readings(region: str, points: Points, draws: pl.DataFrame) -> pl.DataFrame:
  """One row per arm (A2, A6) with the frozen verdict and every second reading, in $1,000s."""
  bench_ci95, _ = _intervals({'bench': points.bench}, draws, 'bench')
  delta_sign = readings.sign_preserving_delta(points.bench)
  rows = []
  for arm in ARMS:
    key = arm.lower()
    column = f'b_{arm}'
    b_point = getattr(points, f'b_{key}')
    att = getattr(points, f'att_{key}')
    ci95, ci90 = _intervals({column: b_point}, draws, column)
    frozen = bias_verdict(ci95, ci90, DELTA)
    z, n_used = readings.standardized_difference(b_point, draws.get_column(column).to_numpy())
    gate, failed = pretrend_text(region) if arm == 'A6' else (None, None)
    rows.append(
      {
        'arm': arm,
        'frozen': _join(frozen),
        'correspondence': readings.correspondence(frozen),
        'verdict_net': _join(bias_verdict(ci95, ci90, readings.DELTA_NET)),
        'delta_sign': delta_sign,
        'verdict_sign': _join(bias_verdict(ci95, ci90, delta_sign)),
        'effect_in_ci': readings.effect_in_ci(att, bench_ci95),
        'std_diff': z,
        'n_used': n_used,
        'std_diff_agrees': readings.std_diff_agrees(z),
        'pretrend': gate,
        'pretrend_failed': failed,
      }
    )
  return pl.DataFrame(rows)


def bracketing_rows() -> pl.DataFrame:
  return pl.DataFrame(
    [
      {
        'region': region,
        'bench': p.bench,
        'att_a2': p.att_a2,
        'att_a6': p.att_a6,
        'brackets': readings.brackets(p.bench, p.att_a2, p.att_a6),
      }
      for region, p in POINTS.items()
    ]
  )


def placebo_rows(cps_draws: pl.DataFrame) -> pl.DataFrame:
  """R_P: the frozen label and the second reading. R_P,psid stays withheld (plan 4, D4)."""
  ci90 = placebo_ci90(cps_draws)
  return pl.DataFrame(
    [
      {
        'region': PLACEBO_REGIONS['R'],
        'frozen': placebo_verdict(ci90),
        'second': readings.placebo_second_reading(ci90),
      },
      {
        'region': PLACEBO_REGIONS['R_psid'],
        'frozen': PSID_PLACEBO_FROZEN,
        'second': PSID_PLACEBO_WITHHELD,
      },
    ]
  )


def _dollars(value: float | None) -> str:
  if value is None or not math.isfinite(value):
    return 'n/a'
  return f'{value * 1000:,.0f}'


def _yes_no(flag: bool) -> str:
  return 'yes' if flag else 'no'


def _table(header: list[str], rows: list[list[str]]) -> str:
  lines = [
    '| ' + ' | '.join(header) + ' |',
    '|' + '|'.join('---' for _ in header) + '|',
    *('| ' + ' | '.join(row) + ' |' for row in rows),
  ]
  return '\n'.join(lines)


def _sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
  return subprocess.run(
    ['git', *args], cwd=ROOT, check=True, capture_output=True, text=True
  ).stdout.strip()


def _header(parquets: list[str]) -> str:
  packages = ', '.join(
    f'{name} {importlib.metadata.version(name)}' for name in ('numpy', 'polars', 'scipy')
  )
  head = _git('rev-parse', 'HEAD')
  digests = '\n'.join(f'  - `{name}` `{_sha256(RESULTS_DIR / name)}`' for name in parquets)
  return f"""# Second readings of the stored replicates (after G5, *exploratory*)

Written by `scripts/nsw_second_readings.py`. Every number and label here is *exploratory*. It is
logged in `DEVIATIONS.md` ("After G5") and changes no frozen verdict, region or result file.

- Command: `uv run python scripts/nsw_second_readings.py`, run from git HEAD `{head}`.
- Packages: {packages}.
- No outcome load and no model fit. The readings use the stored replicates and the point values
  printed in `benchmark.md`, `psid.md`, `lalonde.md`, `dw_no74.md` and `pretrend.md`. The
  replicates are 2,000 stratified draws with seed 20261209. The intervals are percentile intervals.
  Units: the rules work in \\$1,000s and the tables print dollars (1982).
- Parquet digests (SHA-256, *closed form*):
{digests}
- Each reading uses the bias, benchmark and estimate of one region. The regions are set side by
  side and never combined. The frozen verdict stays as recorded beside every second reading.
- The net-of-transfer margin of \\$1,350 is half of LaLonde's \\$2,700 cost with wages treated as a
  transfer. It is *confirm* against LaLonde (1986).
- The sign-preserving margin is the size of the benchmark point estimate on the same region.
- The standardized difference is the bias point over the standard deviation of its joint
  replicates (ddof 1, finite draws only). It adapts the RCT-DUPLICATE measure of Wang et al. (2023),
  who divide the difference of two independent estimates by the root of their summed variances
  and call it in agreement below 1.96. Here the estimate and the benchmark share the treated men,
  so the measure is an adaptation, not the authors' test. The effect-in-interval measure
  (estimate inside the other study's 95% interval) is named in Wang et al. (2023) and Franklin
  et al. (2021).
- The correspondence labels name Steiner and Wong's outcomes (*confirm*: Steiner and Wong (2018) was
  not read in full, so it is named here only as the source of the labels and is not support).
- The bracketing reading is suggestive. Ding and Li (2019) give the bracketing result for
  difference-in-differences and lagged-dependent-variable adjustment. On R and R_psid, A2 also
  conditions on 1974 earnings, so their conditions do not hold exactly. On R_L and R_N, A2
  conditions on re75 and the demographic terms only, and their conditions still do not hold
  exactly. The intervals overlap widely.
"""


def _region_tables(frames: dict[str, pl.DataFrame]) -> tuple[list[str], list[list[str]]]:
  correspondence_rows, margin_rows, gate_rows = [], [], []
  for region, frame in frames.items():
    for row in frame.iter_rows(named=True):
      correspondence_rows.append([region, row['arm'], row['frozen'], row['correspondence']])
      margin_rows.append(
        [
          region,
          row['arm'],
          row['frozen'],
          row['verdict_net'],
          _dollars(row['delta_sign']),
          row['verdict_sign'],
          _yes_no(row['effect_in_ci']),
          f'{row["std_diff"]:.2f}',
          f'{row["n_used"]:,}',
          _yes_no(row['std_diff_agrees']),
        ]
      )
      if row['arm'] == 'A6':
        gate_rows.append([region, row['frozen'], row['pretrend']])
  parts = [
    '## R5: correspondence labels (*exploratory*)\n',
    'The label follows the frozen verdict: "agrees within delta" is equivalence, "inconsistent" '
    'is difference, "inconsistent, agrees within delta" is trivial difference, and '
    '"inconclusive" is indeterminacy.\n',
    _table(['region', 'arm', 'frozen verdict', 'correspondence'], correspondence_rows),
    '\n## R6: margins and RCT-DUPLICATE measures (*exploratory*)\n',
    'Margins: the frozen \\$3,400, the net-of-transfer \\$1,350 (*confirm*) and the '
    'sign-preserving margin shown in dollars. `effect in 95% CI` asks whether the effect '
    "estimate lies in the benchmark's 95% interval. `std diff` is the adapted standardized "
    'difference, with `n used` finite replicates, and `below 1.96` asks whether it is below '
    '1.96 in size.\n',
    _table(
      [
        'region',
        'arm',
        'frozen (\\$3,400)',
        'at \\$1,350',
        'sign margin (\\$)',
        'at sign margin',
        'effect in 95% CI',
        'std diff',
        'n used',
        'below 1.96',
      ],
      margin_rows,
    ),
  ]
  return parts, gate_rows


def _bracketing_table() -> str:
  rows = [
    [
      row['region'],
      _dollars(row['bench']),
      _dollars(row['att_a2']),
      _dollars(row['att_a6']),
      _yes_no(row['brackets']),
      A2_CONDITIONING[row['region']],
    ]
    for row in bracketing_rows().iter_rows(named=True)
  ]
  return _table(
    ['region', 'benchmark (\\$)', 'A2 (\\$)', 'A6 (\\$)', 'benchmark between', 'A2 conditioning'],
    rows,
  )


def main() -> None:
  cps_placebo = load_placebo_draws()
  frames = {
    region: region_readings(region, POINTS[region], load_draws(region)) for region in POINTS
  }
  parts, gate_rows = _region_tables(frames)
  lo, hi = placebo_ci90(cps_placebo)
  placebo = placebo_rows(cps_placebo)
  placebo_table = _table(
    ['region', 'frozen label', 'second reading'],
    [[row['region'], row['frozen'], row['second']] for row in placebo.iter_rows(named=True)],
  )
  parquets = [*BOOT_FILES.values(), PLACEBO_FILE]
  text = '\n\n'.join(
    [
      _header(parquets),
      '\n\n'.join(part.strip('\n') for part in parts),
      '## R7: the placebo read a second time (*exploratory*)\n\n'
      f'The R_P 90% interval is [{_dollars(lo)}, {_dollars(hi)}] dollars (*estimate*). '
      'A 90% interval that excludes zero and is not inside plus or minus \\$1,000 is a detected '
      'difference. The frozen label stays in the record. The PSID-1 placebo verdict is '
      'withheld (G10, `DEVIATIONS.md` row of 2026-12-07), so no second reading is applied.\n\n'
      + placebo_table,
      '## R10: bracketing (*exploratory*)\n\nSuggestive only, as the header says. Estimates and '
      'benchmark are *estimate*s on one region each.\n\n' + _bracketing_table(),
      '## R11: the pre-trend gate on A6 (*exploratory*)\n\n'
      'The gate marks an A6 verdict when the 90% interval of the pre-trend contrast excludes '
      'zero. R_L has no 1974 earnings and R_N has no pre-trend run. A count of failed replicates '
      f'above {G10_LIMIT} prints beside the gate.\n\n'
      + _table(['region', 'A6 frozen verdict', 'pre-trend gate'], gate_rows),
    ]
  )
  OUTPUT.write_text(text.rstrip() + '\n')
  print(f'wrote {OUTPUT}')


if __name__ == '__main__':
  main()
