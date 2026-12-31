"""The De Bartolomeis lower bound on confounding strength on R and R_psid (R8).

  uv run python scripts/nsw_lower_bound.py
  uv run python scripts/nsw_lower_bound.py --dry-run

Plan 4, Task 5 (D2, D3, D6). Writes `reports/nsw/results/lower_bound.md`. For CPS-SSA-1 on R and
PSID-1 on R_psid, in that order:

1. Check the raw-file digests against `data/raw/nsw/SHA256SUMS` and load the region by its digest.
2. Run the overlap check `lower_bound.support_inclusion` on covariates only (D6). It is a
   diagnostic: a failure does not stop the run.
3. Load the treated and comparison outcomes (one `ACCESS_LOG.md` row) and repeat the frozen A2
   refit in each of the 2,000 stratified replicates, seed 20261209 (D3).
4. Test H0(Lambda) on `sensitivity.GRID` and find the bound (`lower_bound.lower_bound`, D2).

The control mean of each replicate is the `ybar_c` column of the stored step file, and the point
control mean is the value the results files print, so no control outcome is loaded. The seven
asserts of Task 5 Step 2 run before anything is written. `--dry-run` uses made-up outcomes, calls
no loader, prints a failed assert that needs real outcomes instead of raising, and writes to
`.sdd/4-nsw-benchmark/`. Computation is in $1,000s. The file prints dollars. Every number is
*exploratory*.
"""

import hashlib
import importlib.metadata
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import scipy.stats

from nsw_causal.design import CONFIG
from nsw_causal.lower_bound import (
  BINARY,
  BoundTest,
  bound_test,
  kept_reps,
  lower_bound,
  support_inclusion,
)
from nsw_causal.nsw import ACCESS_LOG, FILES, RAW_DIR, REPO_ROOT, load_covariates
from nsw_causal.readings import standardized_difference
from nsw_causal.realdata import (
  EARNINGS_SCALE,
  bootstrap_groups,
  load_region,
  outcome_vector,
  outcomes_thousands,
  retained_frame,
)
from nsw_causal.sensitivity import (
  GRID,
  MsmReplicates,
  _a2_odds_on,
  collect_replicates,
  msm_bounds,
)

ROOT = REPO_ROOT
PROCESSED = ROOT / 'data' / 'processed' / 'nsw'
RESULTS_DIR = ROOT / 'reports' / 'nsw' / 'results'
DRY_RUN = '--dry-run' in sys.argv[1:]
OUTPUT = (
  ROOT / '.sdd' / '4-nsw-benchmark' / 'dry_run_lower_bound.md'
  if DRY_RUN
  else RESULTS_DIR / 'lower_bound.md'
)
COMMAND = 'uv run python scripts/nsw_lower_bound.py'
SEED = 20261209
N_BOOT = 2000
ALPHA = 0.05
TOL = 1e-3  # bisection tolerance, plan G7
CAP = 96.0  # plan G7
REPLICATE_TOL = 1e-10  # assert 2, $1,000s
T_TOL = 1e-9  # assert 4
SIGNIFICANT = 6  # the results files print `.6g`
DRY_SEED = 0
Z_LOW = float(scipy.stats.norm.ppf(ALPHA / 2.0))


@dataclass(frozen=True)
class Printed:
  """A value as a results file prints it (6 significant figures), and the line it is on."""

  text: str
  source: str

  @property
  def value(self) -> float:
    return float(self.text)

  @property
  def half_unit(self) -> float:
    """Half a unit in the last printed place: the largest rounding error of the printed value."""
    return 0.5 * 10.0 ** (math.floor(math.log10(abs(self.value))) - (SIGNIFICANT - 1))


@dataclass(frozen=True)
class Sample:
  """One comparison sample, its region and the point values the results files print (dollars)."""

  name: str
  label: str
  region: str
  region_file: str
  region_sha256: str
  sizes: dict[str, int]
  step_file: str
  ybar_c: Printed  # retained control mean
  bench: Printed  # treated mean minus control mean
  cm_a2: Printed  # A2 point control mean at Lambda = 1
  b_a2: Printed  # A2 point bias
  lambda_star: Printed
  lambda_b: Printed

  @property
  def purpose(self) -> str:
    return f'After G5 R8 lower bound {self.name}'


SAMPLES = (
  Sample(
    name='cps',
    label='CPS-SSA-1',
    region='R',
    region_file='region_cps.parquet',
    region_sha256='ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8',
    sizes={'treated': 154, 'control': 204, 'comparison': 3979},
    step_file='boot_r_cps_step6.parquet',
    ybar_c=Printed('4871.65', 'benchmark.md:26'),
    bench=Printed('2037.3', 'benchmark.md:27'),
    cm_a2=Printed('4983.53', 'sensitivity.md:90'),
    b_a2=Printed('-111.874', 'benchmark.md:48'),
    lambda_star=Printed('1.0752', 'sensitivity.md:35'),
    lambda_b=Printed('1.0225', 'sensitivity.md:91'),
  ),
  Sample(
    name='psid',
    label='PSID-1',
    region='R_psid',
    region_file='region_psid.parquet',
    region_sha256='cfb70c1b6f93af014ce5698d50413c26ffc8c69beda360761eeef00f58f086be',
    sizes={'treated': 64, 'control': 69, 'comparison': 857},
    step_file='boot_r_psid.parquet',
    ybar_c=Printed('5866.21', 'psid.md:185'),
    bench=Printed('128.368', 'psid.md:186'),
    cm_a2=Printed('6842.29', 'psid.md:306'),
    b_a2=Printed('-976.08', 'psid.md:210'),
    lambda_star=Printed('1.0000', 'psid.md:300'),
    lambda_b=Printed('1.1738', 'psid.md:302'),
  ),
)


@dataclass(frozen=True)
class Overlap:
  """The D6 diagnostic: `support_inclusion` and the treated men outside comparison support."""

  table: pl.DataFrame
  n_treated: int
  n_outside: int
  n_empty_pattern: int
  outside_by_range: dict[str, int]


@dataclass(frozen=True)
class Run:
  """Everything the file reports for one sample."""

  sample: Sample
  raw: dict[str, str]
  sizes: dict[str, int]
  overlap: Overlap
  n_kept: int
  n_failed: int
  tests: list[BoundTest]
  bound: float | None
  checks: dict[int, str]
  log_row: str
  seconds: float


def sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def head_sha() -> str:
  return subprocess.run(
    ['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'],
    check=True,
    capture_output=True,
    text=True,
  ).stdout.strip()


def processed_digests() -> dict[str, str]:
  return {path.name: sha256(path) for path in sorted(PROCESSED.glob('*.parquet'))}


def check(number: int, passed: bool, detail: str, *, needs_outcomes: bool = True) -> str:
  """Assert `number` of Task 5 Step 2: raise unless it passes. In a dry run the outcomes are
  made up, so a check that needs real outcomes prints its failure and the run goes on."""
  print(f'  assert {number}: {"pass" if passed else "FAIL"}: {detail}')
  if not passed and not (DRY_RUN and needs_outcomes):
    raise AssertionError(f'assert {number} failed: {detail}')
  return detail


def raw_digests(sample: Sample) -> dict[str, str]:
  """SHA-256 of the three raw files this sample reads, checked against `SHA256SUMS`."""
  sums = {
    name: digest
    for digest, name in (
      line.split() for line in (ROOT / RAW_DIR / 'SHA256SUMS').read_text().splitlines()
    )
  }
  digests = {}
  for key in ('treated', 'control', sample.name):
    name = FILES[key]
    actual = sha256(ROOT / RAW_DIR / name)
    if actual != sums[name]:
      raise ValueError(f'{name}: SHA-256 {actual} is not the recorded {sums[name]}')
    digests[name] = actual
  return digests


def retained(sample: Sample) -> tuple[pl.DataFrame, dict[str, int]]:
  """The retained men of the region, with covariates only, and the group sizes."""
  region = load_region(PROCESSED / sample.region_file, sample.region_sha256)
  frame = retained_frame(load_covariates(('treated', 'control', sample.name)), region)
  sizes = {key: int(rows.size) for key, rows in bootstrap_groups(frame).items()}
  if sizes != sample.sizes:
    raise ValueError(f'{sample.region}: group sizes {sizes}, expected {sample.sizes}')
  return frame, sizes


def overlap(frame: pl.DataFrame) -> Overlap:
  """D6 on covariates only: the treated men in a binary pattern with no comparison man, or
  outside a comparison range of a continuous covariate."""
  table = support_inclusion(frame)
  ranges = table.filter(pl.col('covariate').is_not_null())
  empty = (
    table.filter(pl.col('covariate').is_null(), pl.col('n_comparison').eq(0))
    .select(BINARY)
    .with_columns(pl.lit(True).alias('empty_pattern'))
  )
  outside = {
    row['covariate']: pl.col(row['covariate'])
    .lt(row['comparison_min'])
    .or_(pl.col(row['covariate']).gt(row['comparison_max']))
    .alias(f'out_{row["covariate"]}')
    for row in ranges.iter_rows(named=True)
  }
  flags = (
    frame.filter(pl.col('group').cast(pl.String).eq('treated'))
    .join(empty, on=list(BINARY), how='left')
    .select(pl.col('empty_pattern').fill_null(False), *outside.values())
  )
  return Overlap(
    table=table,
    n_treated=flags.height,
    n_outside=int(flags.select(pl.any_horizontal(pl.all()).sum()).item()),
    n_empty_pattern=int(flags.get_column('empty_pattern').sum()),
    outside_by_range={name: int(flags.get_column(f'out_{name}').sum()) for name in outside},
  )


def outcomes(frame: pl.DataFrame, sample: Sample) -> np.ndarray:
  """y in $1,000s aligned to `frame`, NaN for the control men, whose outcomes are not loaded.

  The real run makes the one outcome load of this sample. The dry run makes up outcomes."""
  if DRY_RUN:
    rng = np.random.default_rng(DRY_SEED)
    y = np.where(rng.random(frame.height) < 0.3, 0.0, rng.gamma(2.0, 3.0, frame.height))
    y[bootstrap_groups(frame)['control']] = math.nan
    return y
  return outcome_vector(frame, outcomes_thousands(('treated', sample.name), sample.purpose))


def step_draws(sample: Sample) -> pl.DataFrame:
  """The stored replicates of the sample, sorted by `rep`, which must be 0 to 1,999."""
  draws = pl.read_parquet(RESULTS_DIR / sample.step_file).sort('rep')
  if not np.array_equal(draws.get_column('rep').to_numpy(), np.arange(N_BOOT)):
    raise ValueError(f'{sample.step_file}: rep is not 0 to {N_BOOT - 1}')
  return draws


def log_rows_added(before: bytes, after: bytes) -> list[str] | None:
  """The rows appended to the access log, or None when an existing byte changed."""
  if not after.startswith(before):
    return None
  return after[len(before) :].decode().splitlines()


def cells(row: str) -> list[str]:
  return [cell.strip() for cell in row.strip().strip('|').split('|')]


def money(thousands: float) -> str:
  """Dollars at the 6 significant figures the results files print."""
  return f'{thousands * EARNINGS_SCALE:.6g}'


def grid_table(tests: list[BoundTest]) -> pl.DataFrame:
  return pl.DataFrame(
    {
      'lambda': [t.lam for t in tests],
      'b_minus': [t.b_minus * EARNINGS_SCALE for t in tests],
      'b_plus': [t.b_plus * EARNINGS_SCALE for t in tests],
      'sd_minus': [t.sd_minus * EARNINGS_SCALE for t in tests],
      'sd_plus': [t.sd_plus * EARNINGS_SCALE for t in tests],
      't_minus': [t.t_minus for t in tests],
      't_plus': [t.t_plus for t in tests],
      'reject': [t.reject for t in tests],
    }
  )


def run(sample: Sample, head: str) -> Run:
  print(f'\n== {sample.label} on {sample.region}')
  raw = raw_digests(sample)
  frame, sizes = retained(sample)
  groups = bootstrap_groups(frame)
  diagnostic = overlap(frame)  # D6: covariates only, before the outcome load
  print(
    f'  overlap (D6, diagnostic): {diagnostic.n_outside} of {diagnostic.n_treated} treated men '
    f'outside comparison support; {diagnostic.n_empty_pattern} in an empty pattern; '
    f'by range {diagnostic.outside_by_range}'
  )
  odds = _a2_odds_on(frame, CONFIG.phi_terms)  # covariates only
  step = step_draws(sample)
  log_path = ROOT / ACCESS_LOG
  log_before = log_path.read_bytes()
  y = outcomes(frame, sample)
  log_after = log_path.read_bytes()
  for key in ('treated', 'comparison'):
    if not np.isfinite(y[groups[key]]).all():
      raise ValueError(f'{sample.region}: an outcome is missing for a {key} man')
  if not np.isnan(y[groups['control']]).all():
    raise ValueError(f'{sample.region}: a control outcome is present')
  started = time.perf_counter()
  reps: MsmReplicates = collect_replicates(frame, y, SEED, N_BOOT)
  seconds = time.perf_counter() - started
  kept = step.filter(pl.col('fail_A2').eq(0))
  checks: dict[int, str] = {}

  # 1. The kept replicates are those of the step file.
  index = kept_reps(reps)
  stored = kept.get_column('rep').to_numpy()
  checks[1] = check(
    1,
    np.array_equal(index, stored),
    f'{index.size:,} kept replicates and {reps.n_failed} failed A2 refits; the step file keeps '
    f'{stored.size:,} (`fail_A2` = 0), same indices: {np.array_equal(index, stored)}',
    needs_outcomes=False,
  )

  # 2. The refits reproduce the stored treated mean and Lambda = 1 control mean.
  ybar_t_gap = float(np.max(np.abs(reps.ybar_t - kept.get_column('ybar_t').to_numpy())))
  cm_reps = np.array(
    [msm_bounds(o, y_k, 1.0)[0] for o, y_k in zip(reps.odds, reps.y, strict=True)],
    dtype=np.float64,
  )
  cm_gap = float(np.max(np.abs(cm_reps - kept.get_column('cm_A2').to_numpy())))
  checks[2] = check(
    2,
    ybar_t_gap <= REPLICATE_TOL and cm_gap <= REPLICATE_TOL,
    f'largest gap from the step file, in thousands of dollars: `ybar_t` {ybar_t_gap:.3g}, '
    f'`cm_A2` {cm_gap:.3g} (limit {REPLICATE_TOL:g})',
  )

  # 3. The point values match the printed ones at printed precision.
  y_c = y[groups['comparison']]
  cm_point = msm_bounds(odds, y_c, 1.0)[0]
  ybar_t_point = float(y[groups['treated']].mean())
  ybar_c = sample.ybar_c.value / EARNINGS_SCALE
  b_point = ybar_c - cm_point
  gaps = {
    'A2 control mean': (
      abs(cm_point * EARNINGS_SCALE - sample.cm_a2.value),
      sample.cm_a2.half_unit,
      sample.cm_a2,
    ),
    'control mean (treated mean minus printed benchmark)': (
      abs(ybar_t_point * EARNINGS_SCALE - sample.bench.value - sample.ybar_c.value),
      sample.bench.half_unit + sample.ybar_c.half_unit,
      sample.ybar_c,
    ),
    'b̂ at Λ = 1': (
      abs(b_point * EARNINGS_SCALE - sample.b_a2.value),
      sample.ybar_c.half_unit + sample.b_a2.half_unit,
      sample.b_a2,
    ),
  }
  checks[3] = check(
    3,
    all(gap <= limit for gap, limit, _ in gaps.values()),
    '; '.join(
      f'{name} printed {printed.text} (`{printed.source}`), gap {gap:.2g} ≤ {limit:g}'
      for name, (gap, limit, printed) in gaps.items()
    )
    + ' (dollars)',
  )

  # The test on the grid.
  ybar_c_reps = kept.get_column('ybar_c').to_numpy()
  tests = [bound_test(odds, y_c, ybar_c, reps, ybar_c_reps, lam, ALPHA) for lam in GRID]
  with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=160):
    print(grid_table(tests))

  # 4. T+ at Lambda = 1 is the R6 standardized difference of the same b.
  z, n_used = standardized_difference(b_point, step.get_column('b_A2').to_numpy())
  t_gap = abs(tests[0].t_plus - z)
  checks[4] = check(
    4,
    t_gap <= T_TOL and n_used == index.size,
    f'T⁺ at Λ = 1 is {tests[0].t_plus:.6f}; the standardized difference over the {n_used:,} '
    f'finite `b_A2` draws is {z:.6f}; gap {t_gap:.2g} (limit {T_TOL:g})',
  )

  # 5. Rejection never returns along the grid, and the bound is the first acceptance.
  rejects = [t.reject for t in tests]
  returns = [GRID[i + 1] for i in range(len(GRID) - 1) if not rejects[i] and rejects[i + 1]]
  bound = lower_bound(odds, y_c, ybar_c, reps, ybar_c_reps, ALPHA, TOL, CAP)
  first = next((i for i, reject in enumerate(rejects) if not reject), None)
  if first is None:
    first_ok = bound is None or bound > GRID[-1]
  elif first == 0:
    first_ok = bound == GRID[0]
  else:
    first_ok = bound is not None and GRID[first - 1] < bound <= GRID[first] + TOL
  checks[5] = check(
    5,
    not returns and first_ok,
    f'reject along the grid {GRID}: {rejects}; turns back to True at {returns or "none"}; '
    f'bound {lam_text(bound)}, first acceptance on the grid '
    f'{"none" if first is None else GRID[first]}',
  )

  # 6. One granted row for this load, and no existing byte changed.
  added = log_rows_added(log_before, log_after)
  if DRY_RUN:
    checks[6] = check(
      6, added == [], 'dry run: no loader call, ACCESS_LOG.md unchanged', needs_outcomes=False
    )
    log_row = ''
  else:
    expected = [', '.join(('treated', sample.name)), sample.purpose, 'granted', head]
    passed = added is not None and len(added) == 1 and cells(added[0])[1:] == expected
    log_row = added[0] if added else ''
    checks[6] = check(
      6,
      passed,
      f'old log is a byte prefix of the new one: {added is not None}; rows added: '
      f'{len(added) if added is not None else "n/a"}; cells {cells(log_row)[1:]}',
      needs_outcomes=False,
    )
  print(f'  lower bound on {sample.region}: {bound}')
  return Run(
    sample=sample,
    raw=raw,
    sizes=sizes,
    overlap=diagnostic,
    n_kept=int(index.size),
    n_failed=reps.n_failed,
    tests=tests,
    bound=bound,
    checks=checks,
    log_row=log_row,
    seconds=seconds,
  )


def md_table(header: list[str], rows: list[list[str]]) -> str:
  return '\n'.join(
    [
      '| ' + ' | '.join(cell.replace('|', '\\|') for cell in header) + ' |',
      '|' + '|'.join('---' for _ in header) + '|',
      *('| ' + ' | '.join(cell.replace('|', '\\|') for cell in row) + ' |' for row in rows),
    ]
  )


def men(n: int, kind: str) -> str:
  return f'{n:,} {kind} {"man" if n == 1 else "men"}'


def lam_text(lam: float | None) -> str:
  return f'> {CAP:g}' if lam is None else f'{lam:.4f}'


def covariate_text(name: str, value: float) -> str:
  return f'\\${value:,.2f}' if name in ('re74', 're75') else f'{value:g}'


def header(runs: list[Run], head: str, packages: str, seconds: float) -> str:
  regions = '\n'.join(
    f'  - {r.sample.region} ({r.sample.label}): `{r.sample.region_file}` `{r.sample.region_sha256}`'
    f', with {r.sizes["treated"]:,} treated, {r.sizes["control"]:,} control and '
    f'{r.sizes["comparison"]:,} comparison men.'
    for r in runs
  )
  steps = '\n'.join(
    f'  - {r.sample.region}: `{r.sample.step_file}` `{sha256(RESULTS_DIR / r.sample.step_file)}`'
    for r in runs
  )
  raw: dict[str, str] = {}
  for r in runs:
    raw |= r.raw
  raw_text = '\n'.join(f'  - `{name}` `{digest}`' for name, digest in raw.items())
  kept = ' and '.join(
    f'{r.n_kept:,} on {r.sample.region} ({r.n_failed} failed A2 refits)' for r in runs
  )
  loads = ' and '.join(f'`treated, {r.sample.name}`, purpose `{r.sample.purpose}`' for r in runs)
  timing = ' and '.join(f'{r.seconds:.0f} s on {r.sample.region}' for r in runs)
  return f"""# Lower bound on confounding strength, on R and R_psid (after G5, *exploratory*)

Written by `scripts/nsw_lower_bound.py` on {date.today().isoformat()}. This analysis ran after
Lowell signed off G5. It is logged in `DEVIATIONS.md` ("After G5"), and every number in it is
*exploratory*. It changes no frozen verdict, region file or results file. It is requirement 8 of
`specs/completed/nsw-benchmark.md`: the lower bound of De Bartolomeis, Abad, Donhauser and Yang
(2024), PMLR version, for arm A2, beside Λ\\* and Λ_b.

- Command: `{COMMAND}`, run from git HEAD `{head}` (the script and this file are committed on top
  of it).
- Outcome loads: {loads}. Each added one `granted` row to `reports/nsw/ACCESS_LOG.md`. The script
  checked both rows before it wrote this file.
- No control outcome was loaded. The control mean of each replicate is the `ybar_c` column of the
  stored step file. The point control mean is the value that `benchmark.md` and `psid.md` print.
- Regions (SHA-256, *closed form*):
{regions}
- Step files (SHA-256, *closed form*):
{steps}
- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`):
{raw_text}
- Replicates: {N_BOOT:,} stratified replicates, seed {SEED}, groups `treated`, `control` and
  `comparison` (freeze §6.2). A2 is refitted on phi in each (`sensitivity.collect_replicates`,
  plan 4 D3). The controls are drawn but their outcomes are not read. Kept: {kept}, the same
  replicates as the step files.
- Test: α = {ALPHA}, so z_α/2 = {Z_LOW:.2f}. Bracketing rule of plan G7: 1 if Λ = 1 is accepted,
  otherwise an upper bracket from 3 that doubles up to {CAP:g}, then bisection to {TOL:g}.
- Packages: {packages}.
- Run time: {timing} for the A2 refits, {seconds:.0f} s in all.
- Units: the computation is in \\$1,000s. The tables print 1982 dollars of RE78.

Labels: b̂, the bias bounds, the SDs, the statistics T, the lower bound and the overlap counts are
*estimate*s, and *exploratory*. α, the seed, the replicate count and the bracketing rule are
*assumption*s. Λ\\* and Λ_b are copied from the record, where they are *estimate*s. Digests and
group sizes are *closed form*. Every number names its region: R for CPS-SSA-1 and R_psid for
PSID-1. The two regions are set side by side, never combined.
"""


# Added by hand after the one real run (fix round 1). The gaps are those of assert 3 in that run.
B_HAT_ROUNDING = (
  'ȳ_c enters as the record prints it, to the cent, so b̂ can differ from the recorded b_A2 '
  '(-111.874 dollars on R, -976.08 dollars on R_psid) by up to 0.0055 dollars. Here it differs '
  'by 0.002 dollars on R and 0.0018 dollars on R_psid.'
)


def result_section(runs: list[Run]) -> str:
  lines = ['## Result (*exploratory*)', '']
  for r in runs:
    s, t1 = r.sample, r.tests[0]
    size = abs(t1.t_plus)
    detectable = -Z_LOW * t1.sd_plus
    if r.bound == 1.0:
      lines.append(
        f'- {s.region} ({s.label}): the lower bound is 1. **At this sample size the trial cannot '
        f'detect confounding on {s.region}.** The test accepts Λ = 1, which is no confounding. '
        f'At Λ = 1 it rejects only when |b̂| / sd exceeds {-Z_LOW:.2f}, that is, for a bias '
        f'larger than about \\${detectable * EARNINGS_SCALE:,.0f} on {s.region}. Here '
        f'|b̂| / sd = {size:.4f}. A bound of 1 does not show that A2 is unconfounded.'
      )
    else:
      lines.append(
        f'- {s.region} ({s.label}): the lower bound is {lam_text(r.bound)}. The test rejects '
        f'H0(Λ) for every Λ below it. Under the conditions of the paper check below, '
        f'Proposition 3.2 makes the true confounding strength at least this large with '
        f'probability at least {1 - ALPHA:.2f}, asymptotically.'
      )
  rows = [
    [
      r.sample.region,
      r.sample.label,
      money(r.tests[0].b_plus),
      money(r.tests[0].sd_plus),
      f'{abs(r.tests[0].t_plus):.4f}',
      lam_text(r.bound),
      f'{r.sample.lambda_star.text} (`{r.sample.lambda_star.source}`)',
      f'{r.sample.lambda_b.text} (`{r.sample.lambda_b.source}`)',
    ]
    for r in runs
  ]
  below_b = [
    r.sample.region for r in runs if r.bound is not None and r.bound < r.sample.lambda_b.value
  ]
  flagged = [
    r.sample.region for r in runs if r.bound is None or r.bound > r.sample.lambda_star.value
  ]
  lines += [
    '',
    md_table(
      [
        'region',
        'sample',
        'b̂ at Λ = 1, dollars',
        'sd at Λ = 1, dollars',
        '|b̂| / sd',
        'lower bound',
        'Λ\\* on record',
        'Λ_b on record',
      ],
      rows,
    ),
    '',
    'b̂ is the A2 bias on the region, the ATT minus the benchmark. At Λ = 1 it is the retained '
    'control mean minus the A2 control mean (memo D3). sd is its joint-replicate SD (D2). '
    + B_HAT_ROUNDING,
    '',
    'Λ\\* and Λ_b are copied from the record, not recomputed. Λ_b uses point bounds with no '
    'sampling error. The lower bound adds the sampling error of b̂, so it can lie below Λ_b. '
    + (f'It does on {" and ".join(below_b)}.' if below_b else 'It does not on either region.'),
    '',
    'The paper flags a study as confounded when the bound exceeds Γ̂_CT, the smallest Γ at which '
    'the sensitivity interval contains zero (Section 5, equation (5) in PMLR). Λ\\* is the '
    'analogue here. '
    + (
      f'The flag is on for {" and ".join(flagged)}.'
      if flagged
      else 'The bound does not exceed Λ\\* on either region, so the flag is off on both.'
    ),
  ]
  return '\n'.join(lines)


def test_section() -> str:
  return f"""## The test (plan 4, D2)

The bias is b = ATT − benchmark. The treated mean cancels, so b = ȳ_c − ν, the retained control
mean minus the A2 control mean (memo D3). At Λ the bias bounds are b⁻ = ȳ_c − ν⁺(Λ) and
b⁺ = ȳ_c − ν⁻(Λ). Here ν⁻ and ν⁺ are the MSM bounds on the A2 control mean from the full-group A2
odds on phi (`sensitivity.msm_bounds`). In each kept replicate, b⁻_b = ȳ_c,b − ν⁺_b and
b⁺_b = ȳ_c,b − ν⁻_b, with ȳ_c,b from the step file. sd⁻ and sd⁺ are their SDs (ddof 1).
T⁺ = b⁺ / sd⁺ and T⁻ = −b⁻ / sd⁻. The test rejects H0(Λ) when min(T⁺, T⁻) < z_α/2 = {Z_LOW:.2f}
(Algorithm 1, step 5, PMLR). The bound is the smallest Λ that the test does not reject (equation
(3) in PMLR). At Λ = 1, T⁺ = −T⁻ = b̂ / sd, so the bound is 1 exactly when |b̂| / sd ≤ 1.96: the
standardized difference of R6 (`second_readings.md`).

The paper searches a grid upward from Γ = 1 with the bootstrap bags fixed across Γ (footnote 3
in PMLR). Here the replicates are fixed across Λ too. The bracketing rule finds the first
acceptance when the test is monotone in Λ, and assert 5 checks that on the grid.
"""


def grid_section(runs: list[Run]) -> str:
  parts = [
    '## Bias bounds and the test by Λ (*exploratory*)',
    '',
    '*estimate*s, in dollars of RE78. `reject` says whether the test rejects H0(Λ) at α = '
    f'{ALPHA}.',
  ]
  for r in runs:
    rows = [
      [
        f'{t.lam:g}',
        money(t.b_minus),
        money(t.b_plus),
        money(t.sd_minus),
        money(t.sd_plus),
        f'{t.t_minus:.4f}',
        f'{t.t_plus:.4f}',
        'yes' if t.reject else 'no',
      ]
      for t in r.tests
    ]
    parts += [
      '',
      f'### {r.sample.region} ({r.sample.label})',
      '',
      md_table(
        [
          'Λ',
          'b⁻, dollars',
          'b⁺, dollars',
          'sd⁻, dollars',
          'sd⁺, dollars',
          'T⁻',
          'T⁺',
          'reject',
        ],
        rows,
      ),
    ]
  return '\n'.join(parts)


def checks_section(runs: list[Run], whole_log: str, digests: str) -> str:
  what = {
    1: 'The kept replicates are the step-file replicates with `fail_A2` = 0.',
    2: 'The refits give the stored `ybar_t` and Λ = 1 control mean `cm_A2` within 1e-10.',
    3: 'The point A2 control mean, the control mean and b̂ match the printed values within half '
    'a unit of each printed last digit.',
    4: 'T⁺ at Λ = 1 equals the R6 standardized difference within 1e-9.',
    5: '`reject` never turns from no back to yes along the grid. The bound is the first '
    'acceptance.',
    6: 'The old access log is a byte prefix of the new one, with one `granted` row per load.',
  }
  rows = [[str(n), what[n], *(r.checks[n] for r in runs)] for n in range(1, 7)]
  rows.append(['6', 'Whole run.', whole_log, whole_log])
  rows.append(
    [
      '7',
      'Every `data/processed/nsw/*.parquet` has the same SHA-256 after the run.',
      digests,
      digests,
    ]
  )
  return '\n'.join(
    [
      '## Checks before writing (plan 4, Task 5 Step 2)',
      '',
      'DRY RUN: the asserts that need real outcomes were printed, not enforced.'
      if DRY_RUN
      else 'All seven asserts passed before this file was written. A failure would have stopped '
      'the run.',
      '',
      md_table(['assert', 'what', *(r.sample.region for r in runs)], rows),
    ]
  )


def overlap_section(runs: list[Run]) -> str:
  summary = [
    [
      r.sample.region,
      f'{r.overlap.n_treated:,}',
      f'{r.overlap.n_outside:,}',
      f'{r.overlap.n_empty_pattern:,}',
      ', '.join(f'`{c}` {n}' for c, n in r.overlap.outside_by_range.items() if n) or 'none',
    ]
    for r in runs
  ]
  parts = [
    '## Overlap of the treated men by comparison men (plan 4, D6; diagnostic, *estimate*)',
    '',
    'The MSM bounds are finite without extrapolation only where comparison men cover the '
    "treated men's covariates (memo D1, condition (P)). `lower_bound.support_inclusion` checks "
    'this on covariates only, before the outcome load. It is a diagnostic and does not stop the '
    'run. A sample minimum, maximum or empty pattern is an *estimate* of a population support. '
    'The counts below are treated men in a binary pattern with no comparison man, or outside a '
    'comparison range of a continuous covariate.',
    '',
    md_table(
      [
        'region',
        'treated men',
        'outside comparison support',
        'in a pattern with no comparison man',
        'outside a comparison range',
      ],
      summary,
    ),
  ]
  for r in runs:
    table = r.overlap.table
    patterns = table.filter(pl.col('covariate').is_null())
    ranges = table.filter(pl.col('covariate').is_not_null())
    failing = []
    for row in patterns.filter(~pl.col('inside')).iter_rows(named=True):
      key = ', '.join(str(row[c]) for c in BINARY)
      failing.append(
        f'- Pattern ({key}) of ({", ".join(BINARY)}): {men(row["n_treated"], "treated")}, '
        'no comparison man.'
      )
    for row in ranges.filter(~pl.col('inside')).iter_rows(named=True):
      c = row['covariate']
      failing.append(
        f'- `{c}`: {men(r.overlap.outside_by_range[c], "treated")} outside the comparison range '
        f'[{covariate_text(c, row["comparison_min"])}, '
        f'{covariate_text(c, row["comparison_max"])}]. The treated range is '
        f'[{covariate_text(c, row["treated_min"])}, {covariate_text(c, row["treated_max"])}].'
      )
    pattern_rows = [
      [
        *(str(row[c]) for c in BINARY),
        str(row['n_treated']),
        str(row['n_comparison']),
        'yes' if row['inside'] else 'no',
      ]
      for row in patterns.iter_rows(named=True)
    ]
    range_rows = [
      [
        f'`{row["covariate"]}`',
        covariate_text(row['covariate'], row['treated_min']),
        covariate_text(row['covariate'], row['treated_max']),
        covariate_text(row['covariate'], row['comparison_min']),
        covariate_text(row['covariate'], row['comparison_max']),
        'yes' if row['inside'] else 'no',
      ]
      for row in ranges.iter_rows(named=True)
    ]
    parts += [
      '',
      f'### {r.sample.region} ({r.sample.label})',
      '',
      *(failing or ['- No failure.']),
      '',
      'Binary patterns of the treated men (`support_inclusion`, *estimate*):',
      '',
      md_table(
        [*BINARY, 'treated men', 'comparison men', 'covered'],
        pattern_rows,
      ),
      '',
      'Ranges of the continuous covariates (dollars for `re74` and `re75`, *estimate*):',
      '',
      md_table(
        [
          'covariate',
          'treated min',
          'treated max',
          'comparison min',
          'comparison max',
          'inside',
        ],
        range_rows,
      ),
    ]
  return '\n'.join(parts)


def paper_section(runs: list[Run]) -> str:
  def each(text) -> str:
    return ' and '.join(text(r) for r in runs)

  def n_rct(r: Run) -> int:
    return r.sizes['treated'] + r.sizes['control']

  pi = each(
    lambda r: (
      f'{r.sizes["treated"]} / {n_rct(r)} = {r.sizes["treated"] / n_rct(r):.3f} '
      f'on {r.sample.region}'
    )
  )
  ratio = each(
    lambda r: (
      f'{n_rct(r):,} / {r.sizes["comparison"]:,} = '
      f'{n_rct(r) / r.sizes["comparison"]:.3f} on {r.sample.region}'
    )
  )
  outside = each(
    lambda r: f'{r.overlap.n_outside} of {r.overlap.n_treated} treated men on {r.sample.region}'
  )
  return f"""## Paper check: Propositions 3.1 and 3.2 (PMLR version, arXiv v4 where it differs)

One line per condition, from the definitions recorded in `specs/nsw-refrences.md` ("Second
readings", De Bartolomeis et al.). Spec requirement 8 asks for this check before the bound is
reported.

- **Setting (Section 2), the marginal sensitivity model.** The paper bounds the odds of treatment
  given (X, U) over the odds given X by Γ. Here Λ bounds how far each comparison man's A2 odds
  weight may move (memo, "Sensitivity model for odds weights"). The A2 odds come from a logistic
  model on phi, so Λ also absorbs misspecification of that model (`paper_check.md`, point 3).
  *assumption*.
- **Assumption 2.1, transportability.** The paper needs E[Y(1) − Y(0) | X] to be equal in the
  trial and the observational study, because each study estimates an effect on its own
  population. Here both contrasts target one parameter on one set of men: the ATT of the
  retained treated men on the region (memo D2, spec §6.3). The trial reaches their untreated mean
  through the controls. The observational study bounds it through the comparison men. The
  treated mean cancels in b̂ (memo D3). So no effect is carried from one population to another,
  and the condition holds by construction in this ATT adaptation, given (RA) and (BR) of memo D2
  (*assumption*s). The effect on comparison men is never needed (memo D1), so the paper's literal
  condition for them is neither needed nor checked. A gap in untreated earnings between NSW men
  and comparison men with the same X is confounding here, which Λ measures. The paper notes that
  a failure of transportability can show up as confounding (Section 6).
- **Assumption 2.2, internal validity.** The trial needs treatment independent of (X, U), with
  P(T = 1) = π in (0, 1). The lottery makes assignment independent of the potential outcomes and
  of every pre-assignment variable among the 445 NSW men (memo D2, (RA), *assumption*). R and
  R_psid are sets of covariate values fit on the NSW men without arm labels (memo D2, (BR)
  for R, and the same `trim.fit_membership_bart` fit with S as the response for R_psid, `psid.md`,
  "Regions"). The independence survives restriction to such a
  set (*closed form*, memo D2, spec §6.3). The treated share is {pi} (*estimate*).
- **Assumption 2.3, support inclusion.** The paper needs supp(P^rct_X) ⊆ supp(P^os_X). Here the
  trial's covariate law is that of the NSW men in the region. Under (RA) and (BR) the treated men
  have the same law, and they are part of the observational sample. So the trial's support lies
  inside the observational support by construction (*closed form*, given (RA) and (BR)). This
  does not give the overlap that the MSM bounds need, which is the next line.
- **Overlap of the treated men by comparison men (D6).** Finite MSM bounds without
  extrapolation need comparison men wherever treated men have covariates (memo D1, condition
  (P)). The check fails in the sample on both regions: {outside} lie in a binary pattern with no
  comparison man or outside a comparison range (*estimate*, section above). The logistic A2 model
  gives these men finite odds by extrapolation, so the bound can be computed. For them the
  paper's own warning applies: outside the common support the confounding could be arbitrarily
  high, and the authors call the bound "optimistic" (Section 6 and Appendix A.3).
- **Proposition 3.1 (i), the trial-population test.** The test here targets the trial
  population, the retained NSW men, whose ATE on the region is the ATT (memo D2). PMLR asks for
  bound estimators with L2(P^rct) error o_P(n_rct^−1/2), which the authors expect only when
  n_os ≫ n_rct. arXiv v4 asks for n_rct / n_os → 0 and error O_P(n_os^−1/2). The ratio of trial
  men to comparison men is {ratio} (*closed form* counts). It is finite here, and the condition
  is a limit, so it holds at best as an approximation (*assumption*). The parametric bounds
  estimate the bounds of the best logistic fit. They are the paper's bounds only if the logistic
  model is correct (*assumption*).
- **Proposition 3.1 (ii), the other test.** It targets the observational population restricted
  to the trial's support (Lemma 3.2). It is not used here. Its added conditions in arXiv v4,
  n_rct / (n_rct + n_os) → ρ in (0, 1) and E[w(X)²] < ∞, are not checked.
- **Proposition 3.2, the bound.** P(Γ̂_LB ≤ Γ\\*) ≥ 1 − α − o(1), where Γ\\* is the true
  confounding strength. PMLR states it under Assumptions 2.1–2.3 and the setting of Section 2.
  arXiv v4 states it under the conditions of Proposition 3.1. The proof uses only the validity of
  the test at Γ\\*, so the bound here rests on every line above and on the adaptations below. The
  guarantee is one-sided. A bound of 1 always satisfies it and is no evidence against
  confounding.

## Adaptations of the paper (`src/nsw_causal/lower_bound.py`)

- The estimand is the ATT on the region, where the paper has an ATE over the trial population.
  On the region the two are one parameter (memo D2).
- The bounds are the parametric MSM bounds from the A2 odds (`sensitivity.msm_bounds`), where the
  paper uses B-Learner, DVDS or QB.
- The SD is the joint-replicate SD (plan 4, D2): the control mean and the bounds come from the
  same stratified replicate. The paper uses the independent-sample formula. Here the trial and
  the observational contrast share the treated men, and the treated mean cancels in b̂.
"""


def document(runs: list[Run], head: str, whole_log: str, digests: str, seconds: float) -> str:
  packages = ', '.join(
    f'{name} {importlib.metadata.version(name)}' for name in ('numpy', 'polars', 'scipy')
  )
  parts = [
    header(runs, head, packages, seconds),
    result_section(runs),
    test_section(),
    grid_section(runs),
    overlap_section(runs),
    paper_section(runs),
    checks_section(runs, whole_log, digests),
  ]
  if DRY_RUN:
    parts.insert(0, '**DRY RUN: made-up outcomes, no outcome load. Nothing here is a result.**')
  return '\n\n'.join(part.strip('\n') for part in parts) + '\n'


def main() -> None:
  started = time.perf_counter()
  head = head_sha()
  digests_before = processed_digests()
  log_path = ROOT / ACCESS_LOG
  log_at_start = log_path.read_bytes()
  runs = [run(sample, head) for sample in SAMPLES]

  print('\n== whole run')
  added = log_rows_added(log_at_start, log_path.read_bytes())
  expected = 0 if DRY_RUN else len(SAMPLES)
  whole_log = check(
    6,
    added is not None
    and len(added) == expected
    and all(cells(row)[3] == 'granted' for row in added),
    f'{len(added) if added is not None else "n/a"} rows added in all, expected {expected}, all '
    '`granted`; the log before the run is a byte prefix of the log after it',
    needs_outcomes=False,
  )
  digests_after = processed_digests()
  changed = sorted(
    name
    for name in digests_before.keys() | digests_after.keys()
    if digests_before.get(name) != digests_after.get(name)
  )
  digests = check(
    7,
    not changed,
    f'{len(digests_before)} parquet files, changed: {", ".join(changed) or "none"}',
    needs_outcomes=False,
  )
  text = document(runs, head, whole_log, digests, time.perf_counter() - started)
  OUTPUT.parent.mkdir(parents=True, exist_ok=True)
  OUTPUT.write_text(text)
  print(f'wrote {OUTPUT}')


if __name__ == '__main__':
  main()
