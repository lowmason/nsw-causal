"""A5 under both outcome models, and the retransformation check (spec R17), `a5_both.md`.

  uv run python scripts/nsw_a5_both.py

Plan 5, Task 5. After G5 every outcome is open, and each load is logged: the `DEVIATIONS.md` row
for R17 was committed before the loads. A5 runs with no switch rule. On R and R_psid, the Normal
baseline and the two-part model are both fitted, with the frozen priors and seeds. On R only, the
two-part model with unequal log-scale variance (`a5_het`, plan D3) is fitted as well.

b̂ is the retained control mean on record, held fixed, minus each control-mean draw, as the
frozen A5 line does. No control outcome is loaded.

Five checks run before the results file is written:

1. The R two-part control-mean row reproduces `a5.md:24` at six significant digits.
2. The R Normal diagnostics reproduce `a5.md:33`.
3. The R_psid Normal control-mean row reproduces `psid.md:251` at six significant digits.
4. The access log keeps its old bytes and gains exactly the two pinned `granted` rows.
5. Every `data/processed/nsw/*.parquet` keeps its SHA-256.

Estimators work in $1,000s. The results file prints dollars.
"""

import hashlib
import importlib.metadata
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import jax
import numpy as np
import polars as pl

from nsw_causal import nsw
from nsw_causal.a5 import a5_control_mean, fit_a5, two_part_priors
from nsw_causal.a5_het import (
  FROZEN_SIGMA_MEDIAN,
  LOG_SIGMA_BETA_SCALE,
  LOG_SIGMA_INTERCEPT_SCALE,
  fit_a5_het,
)
from nsw_causal.basis import phi
from nsw_causal.design import A5_PRIORS
from nsw_causal.realdata import (
  EARNINGS_SCALE,
  bootstrap_groups,
  outcome_vector,
  outcomes_thousands,
)
from nsw_causal.region_frames import REGIONS, covariate_frame

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / 'reports' / 'nsw' / 'results'
PROCESSED_DIR = ROOT / 'data' / 'processed' / 'nsw'
OUTPUT = RESULTS_DIR / 'a5_both.md'
COMMAND = 'uv run python scripts/nsw_a5_both.py'
PURPOSE = 'post-G5 exploratory A5 both models (R17)'
LOADS = (('treated', 'cps'), ('treated', 'psid'))
REGION_NAMES = ('R', 'R_psid')

NUM_WARMUP = 1000  # freeze §3.2
NUM_SAMPLES = 1000
NUM_CHAINS = 4
# (fit seed, control-mean seed) of each model: freeze §6.2 for the first two, plan 5 for the third.
SEEDS = {
  'linear': (20261210, 20261211),
  'two_part': (20261213, 20261214),
  'two_part_het': (20261215, 20261216),
}
MODELS = {'R': ('linear', 'two_part', 'two_part_het'), 'R_psid': ('linear', 'two_part')}
MODEL_NAMES = {
  'linear': 'Normal baseline',
  'two_part': 'two-part model',
  'two_part_het': 'two-part model, unequal log-scale variance',
}

# The retained control mean on record, held fixed, in $1,000s.
RETAINED_CONTROL_MEAN = {
  'R': 4.87165,  # benchmark.md:26, $4,871.65
  'R_psid': 5.86621,  # psid.md:185, $5,866.21
}
LEVELS = (0.90, 0.95)
SUMMARY_KEYS = ('mean', 'median', 'sd', 'lo90', 'hi90', 'lo95', 'hi95')
DIAGNOSTIC_KEYS = ('max_rhat', 'min_bulk_ess', 'n_divergences')


@dataclass(frozen=True)
class Record:
  """One table row of an earlier results file, as printed, with the cells after its label."""

  path: str  # relative to RESULTS_DIR
  line: int
  label: str
  cells: tuple[str, ...]


CM_LABEL = 'control mean, E[Y(0) given S = 1]'
RECORD_R_TWO_PART_CM = Record(
  'a5.md',
  24,
  CM_LABEL,
  ('6359.69', '6344.65', '439.704', '5666.79', '7105.03', '5541.81', '7272.71'),
)
RECORD_R_NORMAL_DIAGNOSTICS = Record(
  'a5.md', 33, 'Normal baseline', ('20261210', '1.00202', '2093.26', '0', 'False')
)
RECORD_PSID_NORMAL_CM = Record(
  'psid.md',
  251,
  CM_LABEL,
  ('7577.13', '7572.79', '802.383', '6233.15', '8898.77', '6015.58', '9153.05', 'estimate'),
)
# Shown beside the run, not asserted (the plan asserts the three rows above).
RECORD_R_TWO_PART_DIAGNOSTICS = Record(
  'a5.md', 34, 'two-part model', ('20261213', '1.00274', '2700.61', '0', 'True')
)
RECORD_PSID_NORMAL_DIAGNOSTICS = Record(
  'psid.md', 261, 'Normal baseline', ('20261210', '1.00228', '2556.91', '0', 'True')
)
RECORD_R_TWO_PART_B = Record(
  'benchmark.md',
  68,
  'b̂ of A5: ybar_c minus the control-mean draw',
  ('-1488.04', '-1473', '439.704', '-2233.38', '-795.142', '-2401.05', '-670.157'),
)
RECORD_PSID_NORMAL_B = Record(
  'psid.md',
  253,
  'b: retained control mean minus control-mean draw',
  (
    '-1710.92',
    '-1706.58',
    '802.383',
    '-3032.56',
    '-366.937',
    '-3286.84',
    '-149.364',
    'estimate, no verdict',
  ),
)


# Reading the records.


def record_cells(record: Record, root: Path = ROOT) -> tuple[str, ...]:
  """The cells after the label on line `record.line` of the results file.

  Raises `AssertionError` when that line is not the row named `record.label`.
  """
  lines = (root / 'reports' / 'nsw' / 'results' / record.path).read_text().splitlines()
  row = lines[record.line - 1]
  cells = tuple(cell.strip() for cell in row.strip().strip('|').split('|'))
  if cells[0] != record.label:
    raise AssertionError(f'{record.path}:{record.line} is {row!r}, not the row {record.label!r}')
  return cells[1:]


def six(value: float) -> str:
  """A number as the notebooks printed it: six significant digits."""
  return f'{value:.6g}'


def summarize(draws_thousands: np.ndarray) -> dict[str, float]:
  """Posterior mean, median, SD (ddof 1) and central 90% and 95% intervals, in dollars."""
  values = np.asarray(draws_thousands, dtype=np.float64) * EARNINGS_SCALE
  row = {
    'mean': float(values.mean()),
    'median': float(np.median(values)),
    'sd': float(values.std(ddof=1)),
  }
  for level in LEVELS:
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(values, [tail, 1.0 - tail])
    pct = round(level * 100)
    row |= {f'lo{pct}': float(lo), f'hi{pct}': float(hi)}
  return row


def row_mismatches(name: str, summary: Mapping[str, float], recorded: Sequence[str]) -> list[str]:
  """The statistics of `summary` whose six-digit print differs from `recorded`, in order."""
  return [
    f'{name}: {key} is {six(summary[key])}, the record has {cell}'
    for key, cell in zip(SUMMARY_KEYS, recorded, strict=False)
    if six(summary[key]) != cell
  ]


def diagnostics_mismatches(
  name: str, seed: int, diagnostics: Mapping[str, float], recorded: Sequence[str]
) -> list[str]:
  """Seed, max R-hat and min bulk ESS at six digits, and the divergence count, against a record."""
  got = (
    str(seed),
    six(diagnostics['max_rhat']),
    six(diagnostics['min_bulk_ess']),
    str(int(diagnostics['n_divergences'])),
  )
  labels = ('seed', *DIAGNOSTIC_KEYS)
  return [
    f'{name}: {label} is {value}, the record has {cell}'
    for label, value, cell in zip(labels, got, recorded, strict=False)
    if value != cell
  ]


# The access log and the digests.


def check_access_log(
  before: bytes, after: bytes, loads: Sequence[Sequence[str]] = LOADS, purpose: str = PURPOSE
) -> list[str]:
  """Check 4: `before` is a byte prefix of `after`, and the new rows are exactly `loads`, in
  order, each `granted` with `purpose`. Returns the new rows."""
  if not after.startswith(before):
    raise AssertionError('ACCESS_LOG.md: an existing byte changed')
  rows = after[len(before) :].decode().splitlines()
  if len(rows) != len(loads):
    raise AssertionError(f'ACCESS_LOG.md gained {len(rows)} rows, not {len(loads)}: {rows}')
  for row, samples in zip(rows, loads, strict=True):
    cells = [cell.strip() for cell in row.strip().strip('|').split('|')]
    expected = [', '.join(samples), purpose, 'granted']
    if len(cells) != 5 or cells[1:4] != expected:
      raise AssertionError(f'ACCESS_LOG.md row {row!r} is not {expected}')
  return rows


def _sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def parquet_digests(folder: Path) -> dict[str, str]:
  return {path.name: _sha256(path) for path in sorted(folder.glob('*.parquet'))}


def changed_digests(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
  """Check 5: the file names whose digest changed, appeared or disappeared."""
  return sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))


# The regions and the fits.


@dataclass(frozen=True)
class RegionData:
  """A region's retained men, with no outcome: the frame, its groups and the A5 bases."""

  name: str
  frame: pl.DataFrame
  groups: dict[str, np.ndarray]
  phi_t: np.ndarray
  phi_c: np.ndarray


def region_data(name: str, root: Path = ROOT) -> RegionData:
  spec = REGIONS[name]
  frame = covariate_frame(spec, root)
  groups = bootstrap_groups(frame)
  sizes = {key: int(value.size) for key, value in groups.items()}
  if sizes != spec.sizes:
    raise AssertionError(f'{name}: group sizes {sizes}, not {spec.sizes}')
  basis = phi(frame, spec.phi_terms)
  return RegionData(name, frame, groups, basis[groups['treated']], basis[groups['comparison']])


def load_outcomes() -> dict[str, pl.DataFrame]:
  """The two loads, in order, through `realdata.outcomes_thousands`: keyed `cps` and `psid`."""
  return {samples[1]: outcomes_thousands(samples, PURPOSE) for samples in LOADS}


def comparison_outcomes(data: RegionData, outcomes: pl.DataFrame) -> np.ndarray:
  """The comparison men's RE78 in $1,000s. Checks that no control outcome is present and that
  every treated and comparison outcome is finite and non-negative."""
  y = outcome_vector(data.frame, outcomes)
  if not np.isnan(y[data.groups['control']]).all():
    raise AssertionError(f'{data.name}: a control outcome is present')
  for key in ('treated', 'comparison'):
    values = y[data.groups[key]]
    if not (np.isfinite(values).all() and (values >= 0.0).all()):
      raise AssertionError(f'{data.name}: a {key} outcome is missing, negative or not finite')
  return y[data.groups['comparison']]


@dataclass(frozen=True)
class ModelRun:
  """One model's fit on one region: its seeds, diagnostics, control-mean draws ($1,000s) and
  run time."""

  region: str
  model: str
  fit_seed: int
  cm_seed: int
  diagnostics: dict
  cm_draws: np.ndarray
  seconds: float

  @property
  def b_draws(self) -> np.ndarray:
    """b̂ draws: the retained control mean on record, held fixed, minus each control-mean draw."""
    return RETAINED_CONTROL_MEAN[self.region] - self.cm_draws


@dataclass(frozen=True)
class Settings:
  num_warmup: int = NUM_WARMUP
  num_samples: int = NUM_SAMPLES
  num_chains: int = NUM_CHAINS


def _fit(model: str, data: RegionData, y_c: np.ndarray, seed: int, settings: Settings):
  options = {
    'num_warmup': settings.num_warmup,
    'num_samples': settings.num_samples,
    'num_chains': settings.num_chains,
  }
  if model == 'two_part_het':
    return fit_a5_het(data.phi_t, data.phi_c, y_c, A5_PRIORS, seed=seed, **options)
  return fit_a5(data.phi_t, data.phi_c, y_c, A5_PRIORS, seed=seed, model=model, **options)


def fit_models(
  data: RegionData, y_c: np.ndarray, settings: Settings = Settings()
) -> dict[str, ModelRun]:
  """Every model of `MODELS[data.name]`, each with its `SEEDS`, in order."""
  runs = {}
  n_t = int(data.phi_t.shape[0])
  for model in MODELS[data.name]:
    fit_seed, cm_seed = SEEDS[model]
    start = time.perf_counter()
    fit = _fit(model, data, y_c, fit_seed, settings)
    if fit.model != model:
      raise AssertionError(f'{data.name}: asked for {model}, the fit is {fit.model}')
    cm_draws = a5_control_mean(fit, n_t, cm_seed)
    runs[model] = ModelRun(
      data.name,
      model,
      fit_seed,
      cm_seed,
      dict(fit.diagnostics),
      cm_draws,
      time.perf_counter() - start,
    )
  return runs


def reproduction_errors(runs: Mapping[str, Mapping[str, ModelRun]], root: Path = ROOT) -> list[str]:
  """Checks 1 to 3: the three recorded rows against this run."""
  r_two_part, r_normal = runs['R']['two_part'], runs['R']['linear']
  psid_normal = runs['R_psid']['linear']
  return [
    *row_mismatches(
      'R two-part control mean (a5.md:24)',
      summarize(r_two_part.cm_draws),
      record_cells(RECORD_R_TWO_PART_CM, root),
    ),
    *diagnostics_mismatches(
      'R Normal diagnostics (a5.md:33)',
      r_normal.fit_seed,
      r_normal.diagnostics,
      record_cells(RECORD_R_NORMAL_DIAGNOSTICS, root),
    ),
    *row_mismatches(
      'R_psid Normal control mean (psid.md:251)',
      summarize(psid_normal.cm_draws),
      record_cells(RECORD_PSID_NORMAL_CM, root),
    ),
  ]


# The results file.


def money(value: float) -> str:
  """Dollars rounded to the dollar, as -\\$1,488 or \\$488, escaped for Markdown."""
  sign = '−' if round(value) < 0 else ''
  return f'{sign}\\${abs(value):,.0f}'


def retransformation_reading(b_two_part: float, b_het: float) -> str:
  """The change in b̂ on R from the two-part model to the unequal-variance model, in dollars,
  read plainly with no threshold. Both are posterior means in dollars."""
  change = b_het - b_two_part
  text = (
    f'On R, b̂ is {money(b_two_part)} under the two-part model and {money(b_het)} under the '
    f'two-part model with unequal log-scale variance. The change is {money(change)}.'
  )
  if b_het == b_two_part:
    return text + ' Allowing unequal variance leaves b̂ where it was.'
  if b_het != 0.0 and np.sign(b_het) != np.sign(b_two_part):
    return text + (
      ' Allowing unequal variance moves b̂ past zero, to the other sign. Under this check the '
      f'constant-variance retransformation accounts for more than the whole {money(b_two_part)}.'
    )
  if abs(b_het) < abs(b_two_part):
    share = 100.0 * (1.0 - b_het / b_two_part)
    return text + (
      f' Allowing unequal variance moves b̂ {money(abs(change))} toward zero. So the '
      f'constant-variance retransformation accounts for {money(abs(change))} of the '
      f'{money(b_two_part)}, {share:.0f}% of it, and {money(b_het)} remains.'
    )
  return text + (
    f' Allowing unequal variance moves b̂ {money(abs(change))} away from zero. So the '
    f'constant-variance retransformation accounts for none of the {money(b_two_part)}: '
    'with unequal variance, b̂ is larger in size.'
  )


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
  return '\n'.join(
    [
      '| ' + ' | '.join(header) + ' |',
      '|' + '|'.join('---' for _ in header) + '|',
      *('| ' + ' | '.join(row) + ' |' for row in rows),
    ]
  )


def _git(*args: str) -> str:
  return subprocess.run(
    ['git', *args], cwd=ROOT, check=True, capture_output=True, text=True
  ).stdout.strip()


def _raw_digests(root: Path = ROOT) -> list[str]:
  folder = root / nsw.RAW_DIR
  sums = dict(
    reversed(line.split()) for line in (folder / 'SHA256SUMS').read_text().splitlines() if line
  )
  lines = []
  for name in sorted(sums):
    actual = _sha256(folder / name)
    if actual != sums[name]:
      raise AssertionError(f'{folder / name} has SHA-256 {actual}, not {sums[name]}')
    lines.append(f'  - `{nsw.RAW_DIR / name}` `{actual}`')
  return lines


SUMMARY_HEADER = (
  'quantity',
  'model',
  'mean (\\$)',
  'median (\\$)',
  'sd (\\$)',
  'lo90 (\\$)',
  'hi90 (\\$)',
  'lo95 (\\$)',
  'hi95 (\\$)',
)


def _summary_rows(region_runs: Mapping[str, ModelRun]) -> list[list[str]]:
  rows = []
  for quantity, attribute in (('control mean', 'cm_draws'), ('b̂', 'b_draws')):
    for model, run in region_runs.items():
      summary = summarize(getattr(run, attribute))
      rows.append([quantity, MODEL_NAMES[model], *(six(summary[key]) for key in SUMMARY_KEYS)])
  return rows


def _diagnostic_rows(runs: Mapping[str, Mapping[str, ModelRun]]) -> list[list[str]]:
  return [
    [
      region,
      MODEL_NAMES[model],
      str(run.fit_seed),
      str(run.cm_seed),
      six(run.diagnostics['max_rhat']),
      six(run.diagnostics['min_bulk_ess']),
      str(int(run.diagnostics['n_divergences'])),
      f'{run.seconds:.0f}',
    ]
    for region, region_runs in runs.items()
    for model, run in region_runs.items()
  ]


def _check_rows(runs: Mapping[str, Mapping[str, ModelRun]], root: Path) -> list[list[str]]:
  """Each recorded row beside this run, the asserted three first."""

  def summary_cells(run: ModelRun, attribute: str) -> tuple[str, ...]:
    summary = summarize(getattr(run, attribute))
    return tuple(six(summary[key]) for key in SUMMARY_KEYS)

  def diagnostic_cells(run: ModelRun) -> tuple[str, ...]:
    d = run.diagnostics
    return (
      str(run.fit_seed),
      six(d['max_rhat']),
      six(d['min_bulk_ess']),
      str(int(d['n_divergences'])),
    )

  items: list[tuple[str, Record, tuple[str, ...], int]] = [
    ('yes', RECORD_R_TWO_PART_CM, summary_cells(runs['R']['two_part'], 'cm_draws'), 7),
    ('yes', RECORD_R_NORMAL_DIAGNOSTICS, diagnostic_cells(runs['R']['linear']), 4),
    ('yes', RECORD_PSID_NORMAL_CM, summary_cells(runs['R_psid']['linear'], 'cm_draws'), 7),
    ('no', RECORD_R_TWO_PART_DIAGNOSTICS, diagnostic_cells(runs['R']['two_part']), 4),
    ('no', RECORD_PSID_NORMAL_DIAGNOSTICS, diagnostic_cells(runs['R_psid']['linear']), 4),
    ('no', RECORD_R_TWO_PART_B, summary_cells(runs['R']['two_part'], 'b_draws'), 7),
    ('no', RECORD_PSID_NORMAL_B, summary_cells(runs['R_psid']['linear'], 'b_draws'), 7),
  ]
  rows = []
  for asserted, record, got, width in items:
    recorded = record_cells(record, root)[:width]
    rows.append(
      [
        f'`{record.path}:{record.line}`',
        record.label,
        asserted,
        ', '.join(recorded),
        ', '.join(got),
        'yes' if tuple(recorded) == got else 'no',
      ]
    )
  return rows


def render(
  runs: Mapping[str, Mapping[str, ModelRun]],
  head: str,
  log_rows: Sequence[str],
  settings: Settings = Settings(),
  root: Path = ROOT,
  written: str | None = None,
) -> str:
  """The text of `a5_both.md`."""
  written = written or date.today().isoformat()
  packages = ', '.join(
    f'{name} {importlib.metadata.version(name)}'
    for name in ('numpyro', 'jax', 'arviz', 'numpy', 'polars', 'scipy')
  )
  logged = '\n'.join(f'  - `{row.strip()}`' for row in log_rows)
  raw = '\n'.join(_raw_digests(root))
  regions = '\n'.join(
    f'  - {name}: `{REGIONS[name].region_file}` `{REGIONS[name].region_sha256}`'
    for name in REGION_NAMES
  )
  tp = two_part_priors(A5_PRIORS)
  n_draws = settings.num_samples * settings.num_chains
  b_two_part = summarize(runs['R']['two_part'].b_draws)['mean']
  b_het = summarize(runs['R']['two_part_het'].b_draws)['mean']
  parts = [
    f"""# A5 under both outcome models, and the retransformation check (after G5, *exploratory*)

Written by `scripts/nsw_a5_both.py` (plan 5, Task 5) on {written}. Every number and label here is
*exploratory*: the analysis ran after G5 and is logged in `DEVIATIONS.md` ("After G5", the row
dated 2026-12-08 for requirement 17), which was committed before the loads. A5 gets **no
verdict** (spec §8.2): its posterior interval is not on the footing of the stratified bootstrap.
No frozen value, verdict, region file or earlier results file changes. Every number names its
region: R (CPS-SSA-1) or R_psid (PSID-1).

- Command: `{COMMAND}`, run from git HEAD `{head}`. The script and these results are committed on
  top of it.
- Packages: {packages}.
- Outcome loads, purpose `{PURPOSE}`, through `realdata.outcomes_thousands`, in this order:
  `treated, cps` (R) and `treated, psid` (R_psid). Each wrote one `granted` row in
  `ACCESS_LOG.md`:
{logged}
- No control outcome was loaded. b̂ is the retained control mean on record, held fixed, minus each
  posterior draw of the control mean, as the frozen A5 lines do: \\$4,871.65 on R
  (`benchmark.md:26`) and \\$5,866.21 on R_psid (`psid.md:185`). b̂ has the sign of every arm's
  b̂: positive means the estimate overstates the effect. Its interval leaves out the controls'
  sampling variance.
- Raw files (SHA-256, *closed form*, checked against `SHA256SUMS`):
{raw}
- Region files (SHA-256, *closed form*, checked against the pinned digests):
{regions}
- No switch rule. The frozen rule (freeze §3.3) chose the two-part model on R (`a5.md`) and the
  Normal baseline on R_psid (`psid.md`). Here both models are reported on both regions, and
  neither is selected.
- Sampler: NUTS, {settings.num_warmup} warmup and {settings.num_samples} samples in each of
  {settings.num_chains} chains, run one after another (freeze §3.2). Seeds (fit, control mean):
  Normal {SEEDS['linear'][0]}, {SEEDS['linear'][1]}; two-part {SEEDS['two_part'][0]},
  {SEEDS['two_part'][1]} (freeze §6.2); unequal variance {SEEDS['two_part_het'][0]},
  {SEEDS['two_part_het'][1]} (plan 5). Seeds and settings are *assumption*s.
- Labels: every point, interval and diagnostic is an *estimate*, and *exploratory*. Priors,
  seeds and sampler settings are *assumption*s. Digests are *closed form*.
""",
    '## Models and priors (*assumption*)\n\n'
    '- Normal baseline (`a5.a5_linear_model`, freeze §3.1, P1b): Y ~ Normal(phi @ coef, sigma), '
    f'Y in \\$1,000s. Intercept Normal({A5_PRIORS.intercept_loc}, {A5_PRIORS.intercept_scale}) at '
    f"the comparison men's mean of phi, each coefficient Normal(0, {A5_PRIORS.beta_scale}) per SD "
    f'of its basis term, sigma HalfNormal({A5_PRIORS.sigma_scale}).\n'
    '- Two-part model (`a5.a5_two_part_model`, freeze §3.4): P(Y > 0 | X) = expit(phi @ '
    'logit_coef), and log Y given Y > 0 ~ Normal(phi @ amount_coef, sigma). Logit intercept '
    f'Normal({tp.logit_intercept_loc}, {tp.logit_intercept_scale}), logit coefficients Normal(0, '
    f'{tp.logit_beta_scale}); amount intercept Normal({tp.amount_intercept_loc:.4f}, '
    f'{tp.amount_intercept_scale:.4f}), amount coefficients Normal(0, {tp.amount_beta_scale:.4f}), '
    f"sigma HalfNormal({tp.amount_sigma_scale:.4f}). Each man's mean is expit(eta) * exp(mu + "
    'sigma^2 / 2).\n'
    '- Two-part model with unequal log-scale variance (`a5_het.a5_two_part_het_model`, R only, '
    'plan 5 D3): as the two-part model, with log sigma_i = s0 + z_i @ s on the same standardized '
    f'basis. s0 ~ Normal(log {FROZEN_SIGMA_MEDIAN:.4f}, {LOG_SIGMA_INTERCEPT_SCALE}), centered at '
    f'the median of the frozen HalfNormal({tp.amount_sigma_scale:.4f}), '
    f'{tp.amount_sigma_scale:.4f} × 0.6745; each slope ~ Normal(0, {LOG_SIGMA_BETA_SCALE}) per SD '
    "of its basis term. The logit and amount parts keep the two-part priors. Each man's mean is "
    'expit(eta_i) * exp(mu_i + sigma_i^2 / 2). Lowell set this prior on 2026-12-08 after a prior '
    'predictive check on the covariates of R (1,000 draws, seed 20261206): its tail is no heavier '
    "than the frozen two-part prior's. The 99th percentile of earnings is \\$79,900 in the median "
    'draw against \\$81,300, and \\$413,000 in the 95th-percentile draw against \\$564,000 '
    '(*estimate*, [`a5_het_prior.md`](a5_het_prior.md)).\n'
    '- Estimand: the control mean E[Y(0) | treated, in the region], over the population of treated '
    "men like the region's retained treated men, RE78 in 1982 dollars. Each posterior draw carries "
    'its own Dirichlet(1, ..., 1) weights over the treated men (`a5.a5_control_mean`).\n'
    "- The intervals include the posterior uncertainty of the outcome model's parameters and the "
    "Bayesian bootstrap over the treated men's covariates. They leave out the controls' sampling "
    'variance, the uncertainty of the region, the choice of basis and any failure of the causal '
    'assumptions (no unmeasured confounding, overlap, consistency).',
  ]
  for region in REGION_NAMES:
    parts.append(
      f'## {region}: control mean and b̂ (dollars of RE78), no verdict (*exploratory*)\n\n'
      f'{n_draws:,} posterior draws per model (*estimate*). `mean` is the point estimate; '
      '`lo90`/`hi90` and `lo95`/`hi95` are central posterior intervals (equal-tailed quantiles). '
      f'b̂ = \\${RETAINED_CONTROL_MEAN[region] * EARNINGS_SCALE:,.2f} (held fixed) minus the '
      'control-mean draw. **No verdict.**\n\n' + _table(SUMMARY_HEADER, _summary_rows(runs[region]))
    )
  parts.append(
    '## The retransformation check on R (*exploratory*)\n\n'
    + retransformation_reading(b_two_part, b_het)
    + ' The change is the difference of the two posterior means. The fits are independent, so '
    'no draw-by-draw difference is taken. It is a reading with no threshold and no verdict.'
  )
  parts.append(
    '## Sampler diagnostics (*exploratory*)\n\n'
    'Over the model parameters, with ArviZ 1.x `rhat` and bulk `ess` (`a5._diagnostics`): Normal '
    '`intercept`, `beta`, `sigma`; two-part `logit_*`, `amount_*`, `amount_sigma`; unequal '
    'variance `logit_*`, `amount_*`, `log_sigma_*`. `n_divergences` counts divergent transitions '
    'after warmup over all chains. Reported as found, not tuned. They check the computation, not '
    'identification (spec §4).\n\n'
    + _table(
      (
        'region',
        'model',
        'fit seed',
        'control-mean seed',
        'max_rhat',
        'min_bulk_ess',
        'n_divergences',
        'seconds',
      ),
      _diagnostic_rows(runs),
    )
  )
  parts.append(
    '## Checks before the file was written (*exploratory*)\n\n'
    'The first three rows were asserted before any file was written (`asserted`: yes), each at '
    'six significant digits as printed: the R two-part control mean, the R Normal diagnostics '
    '(seed, max_rhat, min_bulk_ess, n_divergences) and the R_psid Normal control mean (mean, '
    'median, sd, lo90, hi90, lo95, hi95). Also asserted: the access log kept its old bytes and '
    'gained exactly the two rows of the header, and every `data/processed/nsw/*.parquet` kept its '
    'SHA-256. The other rows are shown, not asserted. The b̂ rows can differ in the cents, because '
    'the held-fixed control means are the printed values, rounded to the cent.\n\n'
    + _table(
      ('record', 'row', 'asserted', 'recorded', 'this run', 'equal'), _check_rows(runs, root)
    )
  )
  return '\n\n'.join(part.strip('\n') for part in parts) + '\n'


def _print_runs(runs: Mapping[str, Mapping[str, ModelRun]]) -> None:
  for region, region_runs in runs.items():
    for model, run in region_runs.items():
      cm, b = summarize(run.cm_draws), summarize(run.b_draws)
      print(
        f'{region} {model} ({run.seconds:.0f} s): control mean {cm["mean"]:,.2f}, '
        f'b̂ {b["mean"]:,.2f} [{b["lo95"]:,.2f}, {b["hi95"]:,.2f}] dollars | {run.diagnostics}'
      )


def main(settings: Settings = Settings()) -> None:
  if jax.config.jax_enable_x64:
    raise AssertionError('jax_enable_x64 is on; A5 runs with it off (spec §4)')
  if 'control' in PURPOSE.lower():
    raise AssertionError(f'the purpose {PURPOSE!r} names the controls')
  _raw_digests()
  data = {name: region_data(name) for name in REGION_NAMES}
  log_path = ROOT / nsw.ACCESS_LOG
  log_before = log_path.read_bytes()
  digests_before = parquet_digests(PROCESSED_DIR)

  outcomes = load_outcomes()
  log_rows = check_access_log(log_before, log_path.read_bytes())  # check 4
  print('access log: two granted rows added')

  runs = {}
  for name in REGION_NAMES:
    source = REGIONS[name].comparison
    y_c = comparison_outcomes(data[name], outcomes[source])
    runs[name] = fit_models(data[name], y_c, settings)
  _print_runs(runs)
  errors = reproduction_errors(runs)  # checks 1 to 3
  if errors:
    raise AssertionError('checks failed before any write:\n' + '\n'.join(errors))

  text = render(runs, _git('rev-parse', 'HEAD'), log_rows, settings)
  changed = changed_digests(digests_before, parquet_digests(PROCESSED_DIR))  # check 5
  if changed:
    raise AssertionError(f'processed parquets changed: {changed}')
  print('all five checks passed; writing')
  OUTPUT.write_text(text)
  print(f'wrote {OUTPUT}')


if __name__ == '__main__':
  main()
