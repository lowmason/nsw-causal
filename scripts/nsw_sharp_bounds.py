"""The sharp bounds of Dorn and Guo beside the frozen ones, on R and R_psid (R19).

  uv run python scripts/nsw_sharp_bounds.py

Plan 6, Task 6 (D2, D6). Writes `reports/nsw/results/sharp_bounds.md`. Before any load it checks
that the R19 row of `reports/nsw/DEVIATIONS.md` is committed at HEAD, and it reads the covariates
and step files of both regions. Then, for CPS-SSA-1 on R and PSID-1 on R_psid, in that order:

1. Load the treated and comparison outcomes (one `ACCESS_LOG.md` row, purpose `PURPOSE`).
2. Repeat the frozen A2 refit in each of the 2,000 stratified replicates, seed 20261209, with each
   replicate's drawn comparison men (`sharp.collect_sharp_replicates`, D2).
3. Compute the frozen and the sharp point bounds and CI_Lambda on the grid, the two R8 tests at
   Lambda = 1, the two R8 bounds, the sharp Lambda* (bracket of D6) and the sharp Lambda_b.

The samples, regions, digests, sizes, step files and printed values come from `SAMPLES` of
`scripts/nsw_lower_bound.py`, loaded read-only. The control mean of each replicate is the `ybar_c`
column of the stored step file, and the point control mean is the printed `ybar_c`, so no control
outcome is loaded. The asserts of Task 6 Step 4 run before anything is written, and any failure
stops the run. Computation is in $1,000s. The file prints dollars. Every number is *exploratory*.
"""

import importlib.metadata
import importlib.util
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from nsw_causal import nsw
from nsw_causal.basis import phi
from nsw_causal.design import CONFIG
from nsw_causal.lower_bound import BoundTest, bound_test, kept_reps, lower_bound
from nsw_causal.realdata import (
  EARNINGS_SCALE,
  bootstrap_groups,
  outcome_vector,
  outcomes_thousands,
)
from nsw_causal.sensitivity import (
  FIRST_BRACKET,
  GRID,
  MsmReplicates,
  _a2_odds_on,
  ci_lambda,
  lambda_b,
  lambda_star,
  msm_bounds,
)
from nsw_causal.sharp import (
  SharpReplicates,
  collect_sharp_replicates,
  sharp_bound_test,
  sharp_ci_lambda,
  sharp_lambda_b,
  sharp_lambda_star,
  sharp_lower_bound,
  sharp_point_bounds,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
  """A script of `scripts/` as a module, registered in `sys.modules` for its dataclasses."""
  spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
  module = importlib.util.module_from_spec(spec)
  sys.modules[name] = module
  spec.loader.exec_module(module)
  return module


lb = _load_script('nsw_lower_bound')

RESULTS_DIR = ROOT / 'reports' / 'nsw' / 'results'
PROCESSED_DIR = ROOT / 'data' / 'processed' / 'nsw'
OUTPUT = RESULTS_DIR / 'sharp_bounds.md'
DEVIATIONS = Path('reports/nsw/DEVIATIONS.md')
COMMAND = 'uv run python scripts/nsw_sharp_bounds.py'
PURPOSE = 'post-G5 exploratory sharp bounds (R19)'
SAMPLES = lb.SAMPLES
SAMPLE_OF = {sample.region: sample for sample in SAMPLES}
LOADS = tuple(('treated', sample.name) for sample in SAMPLES)
SEED = 20261209
N_BOOT = 2000
ALPHA = 0.05
TOL = 1e-3  # bisection tolerance, plan G7
CAP = 96.0  # plan G7
REPLICATE_TOL = 1e-10  # assert 1, $1,000s
N_CHECK = 10  # assert 5: evenly spaced Lambda below each sharp value
FAILED = {'R': 0, 'R_psid': 3}  # failed A2 refits in the step files

Printed = lb.Printed
sha256 = lb.sha256
cells = lb.cells
md_table = lb.md_table
lam_text = lb.lam_text
new_log_rows = lb.log_rows_added


def _printed_rows(source: str, first_line: int, ends: tuple[tuple[str, str], ...]) -> dict:
  """CI_Lambda as a results file prints it, one line per grid Lambda from `first_line` on."""
  return {
    lam: (Printed(lo, f'{source}:{first_line + i}'), Printed(hi, f'{source}:{first_line + i}'))
    for i, (lam, (lo, hi)) in enumerate(zip(GRID, ends, strict=True))
  }


# Assert 2: the frozen CI_Lambda on record, transcribed from the cited lines (dollars).
PRINTED_CI: dict[str, dict[float, tuple[Printed, Printed]]] = {
  'R': _printed_rows(
    'sensitivity.md',
    25,
    (
      ('370.923', '3552.7'),
      ('-813.12', '4591.19'),
      ('-1873', '5302.97'),
      ('-3647.49', '6231.83'),
      ('-6208.87', '7132.78'),
    ),
  ),
  'R_psid': _printed_rows(
    'psid.md',
    288,
    (
      ('-3248.31', '1390.55'),
      ('-4972.42', '2467.5'),
      ('-6520.62', '3293.32'),
      ('-8962.62', '4438.94'),
      ('-13137.6', '5721.01'),
    ),
  ),
}


@dataclass(frozen=True)
class Bounds:
  """At one Lambda: the point bounds on the A2 control mean and CI_Lambda on the A2 ATT ($1,000s
  in the computation, dollars when read back from the file)."""

  nu_minus: float
  nu_plus: float
  ci_lo: float
  ci_hi: float


@dataclass(frozen=True)
class GridRow:
  frozen: Bounds
  sharp: Bounds


@dataclass(frozen=True)
class SharpResult:
  """The values of one region under the frozen and the sharp bounds. None means "> 96"."""

  lambda_star: float | None
  sharp_lambda_star: float | None
  lambda_b: float | None
  sharp_lambda_b: float | None
  bound: float | None
  sharp_bound: float | None


@dataclass(frozen=True)
class Prepared:
  """What one region needs before its outcome load: covariates, digests and the step file."""

  sample: lb.Sample
  raw: dict[str, str]
  frame: pl.DataFrame
  sizes: dict[str, int]
  step: pl.DataFrame
  step_sha256: str
  odds: np.ndarray  # full-group A2 odds of the comparison men
  basis_k: np.ndarray  # their phi rows


@dataclass(frozen=True)
class Frozen:
  grid: dict[float, Bounds]
  lambda_star: float | None
  lambda_b: float | None


@dataclass(frozen=True)
class Bound:
  """The R8 test at Lambda = 1 and the R8 bound, under the frozen and the sharp bounds."""

  frozen_test: BoundTest
  sharp_test: BoundTest
  frozen_bound: float | None
  sharp_bound: float | None


@dataclass(frozen=True)
class Search:
  """The sharp Lambda* with the upper end of its bracket (None when the frozen Lambda* already
  holds 0), the sharp Lambda_b, and the checked Lambda below each with whether it accepts."""

  sharp_lambda_star: float | None
  high: float | None
  star_points: tuple[tuple[float, bool], ...]
  sharp_lambda_b: float | None
  b_points: tuple[tuple[float, bool], ...]


@dataclass(frozen=True)
class RegionRun:
  prep: Prepared
  n_kept: int
  n_failed: int
  rows: dict[float, GridRow]
  frozen: Frozen
  bound: Bound
  found: Search
  checks: dict[int, str]
  seconds: float


# Small pure helpers.


def _git(*args: str) -> str:
  return subprocess.run(
    ['git', '-C', str(ROOT), *args], check=True, capture_output=True, text=True
  ).stdout


def utc_today() -> str:
  return datetime.now(UTC).date().isoformat()


def parquet_digests(directory: Path) -> dict[str, str]:
  return {path.name: sha256(path) for path in sorted(directory.glob('*.parquet'))}


def changed_digests(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
  return sorted(
    name for name in before.keys() | after.keys() if before.get(name) != after.get(name)
  )


def money(thousands: float) -> str:
  """Dollars to the cent, with thousands separators."""
  return f'{thousands * EARNINGS_SCALE:,.2f}'


def parse_money(text: str) -> float:
  return float(text.replace(',', ''))


def parse_lam(text: str) -> float | None:
  return None if text == lam_text(None) else float(text)


def _check(label: str, errors: list[str], detail: str) -> str:
  """Print the check. Raise `AssertionError` with every error unless it passes."""
  print(f'  {label}: {"FAIL" if errors else "pass"}: {detail}')
  for error in errors:
    print(f'    {error}')
  if errors:
    raise AssertionError('\n'.join(errors))
  return detail


# The DEVIATIONS row (R1), the access log and the processed parquets (assert 6).


def deviation_rows(text: str) -> list[str]:
  """The table rows below the "After G5" heading that name `PURPOSE` in backticks."""
  lines = text.splitlines()
  starts = [i for i, line in enumerate(lines) if line.startswith('## After G5')]
  if not starts:
    return []
  tag = f'`{PURPOSE}`'
  return [line for line in lines[starts[0] + 1 :] if line.startswith('|') and tag in line]


def deviation_errors(head_text: str, work_text: str, today: str) -> list[str]:
  """The R19 row must be committed: one row at HEAD, the working file equal to HEAD, and a date
  on or before the run's UTC date."""
  if work_text != head_text:
    return [f'{DEVIATIONS} differs from HEAD: commit its R19 row before any outcome load']
  rows = deviation_rows(head_text)
  if len(rows) != 1:
    return [f'{DEVIATIONS} at HEAD has {len(rows)} "After G5" rows naming `{PURPOSE}`, not 1']
  date = cells(rows[0])[0]
  if not (re.fullmatch(r'\d{4}-\d{2}-\d{2}', date) and date <= today):
    return [f'the R19 row of {DEVIATIONS} is dated {date!r}, not on or before {today} (UTC)']
  return []


def deviations_texts() -> tuple[str, str]:
  """`DEVIATIONS.md` at HEAD and in the working tree."""
  return _git('show', f'HEAD:{DEVIATIONS.as_posix()}'), (ROOT / DEVIATIONS).read_text()


def access_log_errors(before: bytes, after: bytes, head_short: str) -> list[str]:
  """The run's rows: exactly one `granted` row per load, in `LOADS` order, at `head_short`, and
  the old log a byte prefix of the new one."""
  rows = new_log_rows(before, after)
  if rows is None:
    return ['ACCESS_LOG.md: an existing byte changed during the run']
  if len(rows) != len(LOADS):
    return [f'ACCESS_LOG.md gained {len(rows)} rows during the run, not {len(LOADS)}']
  errors = []
  for i, (row, samples) in enumerate(zip(rows, LOADS, strict=True), start=1):
    expected = [', '.join(samples), PURPOSE, 'granted', head_short]
    if cells(row)[1:] != expected:
      errors.append(
        f'ACCESS_LOG.md row {i} of the run is not {expected}: it reads {cells(row)[1:]}'
      )
  return errors


# The outcomes and the replicates (assert 1).


def load_outcomes(sample: lb.Sample, frame: pl.DataFrame) -> np.ndarray:
  """The one outcome load of the sample: y in $1,000s aligned to `frame`, NaN for the controls,
  whose outcomes are not loaded."""
  return outcome_vector(frame, outcomes_thousands(('treated', sample.name), PURPOSE))


def outcome_errors(region: str, y: np.ndarray, groups: Mapping[str, np.ndarray]) -> list[str]:
  errors = [
    f'{region}: an outcome is missing for a {key} man'
    for key in ('treated', 'comparison')
    if not np.isfinite(y[groups[key]]).all()
  ]
  if not np.isnan(y[groups['control']]).all():
    errors.append(f'{region}: a control outcome is present')
  return errors


def collect(frame: pl.DataFrame, y: np.ndarray) -> SharpReplicates:
  return collect_sharp_replicates(frame, y, SEED, N_BOOT)


def replicate_att(reps: MsmReplicates) -> np.ndarray:
  """The A2 ATT of each kept replicate: its treated mean minus its A2 control mean."""
  cm = np.array(
    [msm_bounds(o, y, 1.0)[0] for o, y in zip(reps.odds, reps.y, strict=True)], dtype=np.float64
  )
  return np.asarray(reps.ybar_t, dtype=np.float64) - cm


def replicate_errors(
  region: str, kept: np.ndarray, att: np.ndarray, n_failed: int, step: pl.DataFrame
) -> tuple[list[str], str]:
  """Assert 1: the kept replicates and their A2 ATT are those of the step file, within
  `REPLICATE_TOL`, and both have `FAILED[region]` failed refits."""
  stored = step.filter(pl.col('fail_A2').eq(0))
  stored_reps = stored.get_column('rep').to_numpy()
  stored_att = stored.get_column('att_A2').to_numpy()
  step_failed = step.height - stored.height
  att = np.asarray(att, dtype=np.float64)
  gap = float(np.max(np.abs(att - stored_att))) if att.shape == stored_att.shape else np.inf
  errors = []
  if not np.array_equal(kept, stored_reps):
    errors.append("the kept replicates are not the step file's replicates with `fail_A2` = 0")
  if not gap <= REPLICATE_TOL:
    errors.append(
      f'`att_A2` differs from the step file by {gap:.0e} (thousands of dollars), more than '
      f'{REPLICATE_TOL:g}'
    )
  expected = FAILED[region]
  if not n_failed == step_failed == expected:
    errors.append(
      f'{n_failed} failed A2 refits here and {step_failed} in the step file, expected {expected}'
    )
  detail = (
    f'{kept.size:,} kept and {n_failed} failed, the replicates of the step file with `fail_A2` = '
    f'0; largest gap from the stored `att_A2` {gap:.2g} thousands of dollars (limit '
    f'{REPLICATE_TOL:g})'
  )
  return [f'{region} (assert 1): {e}' for e in errors], detail


# The frozen values (assert 2) and the sharp grid (assert 3).


def frozen_values(prep: Prepared, y_c: np.ndarray, ybar_c: float, reps: MsmReplicates) -> Frozen:
  grid = {
    lam: Bounds(*msm_bounds(prep.odds, y_c, lam), *ci_lambda(reps, lam, ALPHA)) for lam in GRID
  }
  return Frozen(
    grid=grid,
    lambda_star=lambda_star(reps, ALPHA, TOL, CAP),
    lambda_b=lambda_b(prep.odds, y_c, ybar_c, TOL, CAP),
  )


def printed_errors(region: str, frozen: Frozen) -> tuple[list[str], str]:
  """Assert 2: the frozen CI_Lambda within half a unit of each printed last digit, and Lambda*
  and Lambda_b equal to the printed text at its 4 decimals."""
  sample = SAMPLE_OF[region]
  errors = []
  largest = 0.0
  for lam, ends in PRINTED_CI[region].items():
    got = frozen.grid[lam]
    for name, value, printed in (('low', got.ci_lo, ends[0]), ('high', got.ci_hi, ends[1])):
      gap = abs(value * EARNINGS_SCALE - printed.value)
      largest = max(largest, gap)
      if not gap <= printed.half_unit:
        errors.append(
          f'the frozen CI_Λ {name} end at Λ = {lam:g} is {value * EARNINGS_SCALE:.6g} dollars, '
          f'printed {printed.text} ({printed.source})'
        )
  for name, value, printed in (
    ('Λ*', frozen.lambda_star, sample.lambda_star),
    ('Λ_b', frozen.lambda_b, sample.lambda_b),
  ):
    if lam_text(value) != printed.text:
      errors.append(
        f'the frozen {name} is {lam_text(value)}, printed {printed.text} ({printed.source})'
      )
  first, last = PRINTED_CI[region][GRID[0]][0], PRINTED_CI[region][GRID[-1]][0]
  detail = (
    f'CI_Λ at the {len(GRID)} grid Λ as printed (`{first.source}` to `{last.source}`), largest '
    f'gap {largest:.2g} dollars; Λ* {lam_text(frozen.lambda_star)} '
    f'(`{sample.lambda_star.source}`); Λ_b {lam_text(frozen.lambda_b)} '
    f'(`{sample.lambda_b.source}`)'
  )
  return [f'{region} (assert 2): {e}' for e in errors], detail


def sharp_grid(
  prep: Prepared, y_c: np.ndarray, sreps: SharpReplicates, workers: int
) -> dict[float, Bounds]:
  return {
    lam: Bounds(
      *sharp_point_bounds(prep.odds, prep.basis_k, y_c, lam),
      *sharp_ci_lambda(sreps, lam, ALPHA, workers=workers),
    )
    for lam in GRID
  }


def nesting_errors(region: str, rows: Mapping[float, GridRow]) -> tuple[list[str], str]:
  """Assert 3: at Lambda = 1 the sharp values equal the frozen ones exactly, and at each larger
  grid Lambda the sharp point bounds and CI_Lambda lie inside the frozen ones."""
  if tuple(rows) != GRID:
    return [f'{region} (assert 3): the grid is {tuple(rows)}, not {GRID}'], ''
  errors = []
  for lam, row in rows.items():
    f, s = row.frozen, row.sharp
    if lam == 1.0:
      if s != f:
        errors.append('at Λ = 1 the sharp point bounds or CI_Λ differ from the frozen ones')
      continue
    if not f.nu_minus <= s.nu_minus <= s.nu_plus <= f.nu_plus:
      errors.append(f'the sharp point bounds at Λ = {lam:g} are not inside the frozen ones')
    if not f.ci_lo <= s.ci_lo <= s.ci_hi <= f.ci_hi:
      errors.append(f'the sharp CI_Λ at Λ = {lam:g} is not inside the frozen one')
  larger = ', '.join(f'{lam:g}' for lam in GRID[1:])
  detail = (
    'at Λ = 1 the sharp point bounds and CI_Λ equal the frozen ones exactly; at Λ = '
    f'{larger} they lie inside the frozen ones'
  )
  return [f'{region} (assert 3): {e}' for e in errors], detail


# The R8 bound under both (assert 4).


def bound_values(
  prep: Prepared,
  y_c: np.ndarray,
  ybar_c: float,
  sreps: SharpReplicates,
  ybar_c_reps: np.ndarray,
) -> Bound:
  reps = sreps.reps
  return Bound(
    frozen_test=bound_test(prep.odds, y_c, ybar_c, reps, ybar_c_reps, 1.0, ALPHA),
    sharp_test=sharp_bound_test(
      prep.odds, prep.basis_k, y_c, ybar_c, sreps, ybar_c_reps, 1.0, ALPHA
    ),
    frozen_bound=lower_bound(prep.odds, y_c, ybar_c, reps, ybar_c_reps, ALPHA, TOL, CAP),
    sharp_bound=sharp_lower_bound(
      prep.odds, prep.basis_k, y_c, ybar_c, sreps, ybar_c_reps, ALPHA, TOL, CAP
    ),
  )


def bound_errors(region: str, bound: Bound) -> tuple[list[str], str]:
  """Assert 4: at Lambda = 1 the sharp test is the frozen test and accepts, and the R8 bound is 1
  under both (D6)."""
  errors = []
  if bound.sharp_test != bound.frozen_test:
    errors.append('at Λ = 1 the sharp test differs from the frozen test')
  if bound.frozen_test.reject or bound.sharp_test.reject:
    errors.append('the test rejects Λ = 1, so the R8 bound is not 1 (D6)')
  if bound.frozen_bound != 1.0:
    errors.append(f'the frozen R8 bound is {lam_text(bound.frozen_bound)}, not 1')
  if bound.sharp_bound != 1.0:
    errors.append(
      f'D6 fixes the sharp R8 bound at 1, but it is {lam_text(bound.sharp_bound)}. Stop and '
      'report: at Λ = 1 the sharp test is the frozen one, so its first-acceptance search must '
      'return 1'
    )
  t = bound.frozen_test
  detail = (
    f'at Λ = 1 the sharp test equals the frozen one: T⁻ = {t.t_minus:.4f}, T⁺ = '
    f'{t.t_plus:.4f}, so it {"rejects" if t.reject else "accepts"}; the R8 bound is '
    f'{lam_text(bound.frozen_bound)} frozen and {lam_text(bound.sharp_bound)} sharp'
  )
  return [f'{region} (assert 4): {e}' for e in errors], detail


# The sharp Lambda* and Lambda_b (assert 5).


def bracket_high(
  holds: Callable[[float], bool],
  low: float,
  grid: tuple[float, ...] = GRID,
  cap: float = CAP,
) -> float | None:
  """D6: the first grid Lambda above `low` where `holds`; past the grid, a Lambda that doubles
  from `FIRST_BRACKET` (3) up to `cap`. None when it fails at `cap` too."""
  for lam in grid:
    if lam > low and holds(lam):
      return lam
  high = FIRST_BRACKET
  while high < cap:
    high = min(2.0 * high, cap)
    if high > low and holds(high):
      return high
  return None


def sharp_star(
  low: float,
  holds: Callable[[float], bool],
  bisect: Callable[[float, float], float],
) -> tuple[float | None, float | None]:
  """(sharp Lambda*, upper end of its bracket). `low` itself when it holds 0, with no bracket;
  otherwise bisection between `low` and `bracket_high`; (None, None) means "> 96"."""
  if holds(low):
    return low, None
  high = bracket_high(holds, low)
  if high is None:
    return None, None
  return bisect(low, high), high


def check_points(
  low: float, value: float | None, tol: float = TOL, cap: float = CAP, n: int = N_CHECK
) -> list[float]:
  """`n` evenly spaced Lambda in [low, value - tol], or up to `cap` for "> 96". None when no
  Lambda lies there."""
  end = cap if value is None else value - tol
  if end < low:
    return []
  return np.linspace(low, end, n).tolist()


def search(
  prep: Prepared,
  y_c: np.ndarray,
  ybar_c: float,
  sreps: SharpReplicates,
  frozen: Frozen,
  sharp_rows: Mapping[float, Bounds],
  workers: int,
) -> Search:
  """The sharp Lambda* from the frozen Lambda* (D6) and the sharp Lambda_b, with their checks.

  The sharp CI_Lambda of the grid is reused, so only Lambda off the grid needs a new interval."""
  memo = {lam: b.ci_lo <= 0.0 <= b.ci_hi for lam, b in sharp_rows.items()}

  def holds(lam: float) -> bool:
    if lam not in memo:
      lo, hi = sharp_ci_lambda(sreps, lam, ALPHA, workers=workers)
      memo[lam] = lo <= 0.0 <= hi
    return memo[lam]

  def bisect(low: float, high: float) -> float:
    return sharp_lambda_star(sreps, low, high, ALPHA, TOL, workers=workers)

  def brackets(lam: float) -> bool:
    lo, hi = sharp_point_bounds(prep.odds, prep.basis_k, y_c, lam)
    return lo <= ybar_c <= hi

  star, high = sharp_star(frozen.lambda_star, holds, bisect)
  star_points = tuple((lam, holds(lam)) for lam in check_points(frozen.lambda_star, star))
  b = sharp_lambda_b(prep.odds, prep.basis_k, y_c, ybar_c, TOL, CAP)
  b_points = tuple((lam, brackets(lam)) for lam in check_points(1.0, b))
  return Search(star, high, star_points, b, b_points)


def _span(points: tuple[tuple[float, bool], ...]) -> str:
  if not points:
    return 'no Λ lies below it by more than the tolerance, so none was checked'
  return f'{len(points)} Λ from {points[0][0]:.4f} to {points[-1][0]:.4f} checked'


def search_errors(region: str, frozen: Frozen, found: Search) -> tuple[list[str], str]:
  """Assert 5: no checked Lambda below the sharp Lambda* holds 0, and none below the sharp
  Lambda_b brackets the control mean. Where the frozen Lambda* is 1, D6 fixes the sharp one at 1."""
  errors = []
  if frozen.lambda_star == 1.0 and found.sharp_lambda_star != 1.0:
    errors.append(
      'D6 fixes the sharp Λ* at 1, as the frozen Λ* is, but it is '
      f'{lam_text(found.sharp_lambda_star)}'
    )
  held = next((lam for lam, ok in found.star_points if ok), None)
  if held is not None:
    errors.append(
      f'the sharp CI_Λ holds 0 at Λ = {held:.4f}, below the sharp Λ* '
      f'{lam_text(found.sharp_lambda_star)} (Review Focus 5)'
    )
  held = next((lam for lam, ok in found.b_points if ok), None)
  if held is not None:
    errors.append(
      f'the sharp point bounds hold ȳ_c at Λ = {held:.4f}, below the sharp Λ_b '
      f'{lam_text(found.sharp_lambda_b)}'
    )
  upper = 'none, as the frozen Λ* holds 0' if found.high is None else lam_text(found.high)
  detail = (
    f'sharp Λ* {lam_text(found.sharp_lambda_star)} from the frozen Λ* '
    f'{lam_text(frozen.lambda_star)}, bracket upper end {upper}; {_span(found.star_points)}, '
    f'none holds 0. sharp Λ_b {lam_text(found.sharp_lambda_b)}; {_span(found.b_points)}, none '
    'brackets ȳ_c'
  )
  return [f'{region} (assert 5): {e}' for e in errors], detail


# One region.


def prepare(sample: lb.Sample) -> Prepared:
  """Digests, covariates, A2 odds and phi rows of the comparison men, and the step file. No
  outcome is read."""
  raw = lb.raw_digests(sample)
  frame, sizes = lb.retained(sample)
  groups = bootstrap_groups(frame)
  return Prepared(
    sample=sample,
    raw=raw,
    frame=frame,
    sizes=sizes,
    step=lb.step_draws(sample),
    step_sha256=sha256(RESULTS_DIR / sample.step_file),
    odds=_a2_odds_on(frame, CONFIG.phi_terms),
    basis_k=phi(frame, CONFIG.phi_terms)[groups['comparison']],
  )


def run_region(prep: Prepared, workers: int) -> RegionRun:
  sample, region = prep.sample, prep.sample.region
  print(f'\n== {sample.label} on {region}')
  groups = bootstrap_groups(prep.frame)
  y = load_outcomes(sample, prep.frame)
  _check(
    f'{region} outcomes',
    outcome_errors(region, y, groups),
    'present for the treated and comparison men, absent for the controls',
  )
  started = time.perf_counter()
  sreps = collect(prep.frame, y)
  reps = sreps.reps
  kept = kept_reps(reps)
  checks = {
    1: _check(
      f'{region} assert 1',
      *replicate_errors(region, kept, replicate_att(reps), reps.n_failed, prep.step),
    )
  }
  y_c = y[groups['comparison']]
  ybar_c = sample.ybar_c.value / EARNINGS_SCALE
  frozen = frozen_values(prep, y_c, ybar_c, reps)
  checks[2] = _check(f'{region} assert 2', *printed_errors(region, frozen))
  sharp_rows = sharp_grid(prep, y_c, sreps, workers)
  rows = {lam: GridRow(frozen.grid[lam], sharp_rows[lam]) for lam in GRID}
  checks[3] = _check(f'{region} assert 3', *nesting_errors(region, rows))
  # The step file's control means of the kept replicates, which assert 1 matched to `reps`.
  ybar_c_reps = prep.step.filter(pl.col('fail_A2').eq(0)).get_column('ybar_c').to_numpy()
  bound = bound_values(prep, y_c, ybar_c, sreps, ybar_c_reps)
  checks[4] = _check(f'{region} assert 4', *bound_errors(region, bound))
  found = search(prep, y_c, ybar_c, sreps, frozen, sharp_rows, workers)
  checks[5] = _check(f'{region} assert 5', *search_errors(region, frozen, found))
  return RegionRun(
    prep=prep,
    n_kept=int(kept.size),
    n_failed=reps.n_failed,
    rows=rows,
    frozen=frozen,
    bound=bound,
    found=found,
    checks=checks,
    seconds=time.perf_counter() - started,
  )


# The results file and its parsers.

GRID_HEADER = (
  'Λ',
  'ν⁻ frozen',
  'ν⁻ sharp',
  'ν⁺ frozen',
  'ν⁺ sharp',
  'CI_Λ low frozen',
  'CI_Λ low sharp',
  'CI_Λ high frozen',
  'CI_Λ high sharp',
  '0 in CI_Λ frozen',
  '0 in CI_Λ sharp',
)
SUMMARY_HEADER = (
  'region',
  'sample',
  'Λ\\* frozen',
  'Λ\\* sharp',
  'Λ_b frozen',
  'Λ_b sharp',
  'R8 bound frozen',
  'R8 bound sharp',
)


def _holds_zero(b: Bounds) -> str:
  return 'yes' if b.ci_lo <= 0.0 <= b.ci_hi else 'no'


def grid_table(rows: Mapping[float, GridRow]) -> str:
  body = [
    [
      f'{lam:g}',
      money(r.frozen.nu_minus),
      money(r.sharp.nu_minus),
      money(r.frozen.nu_plus),
      money(r.sharp.nu_plus),
      money(r.frozen.ci_lo),
      money(r.sharp.ci_lo),
      money(r.frozen.ci_hi),
      money(r.sharp.ci_hi),
      _holds_zero(r.frozen),
      _holds_zero(r.sharp),
    ]
    for lam, r in rows.items()
  ]
  return md_table(list(GRID_HEADER), body)


def summary_table(results: Mapping[str, SharpResult]) -> str:
  body = [
    [
      region,
      SAMPLE_OF[region].label,
      lam_text(r.lambda_star),
      lam_text(r.sharp_lambda_star),
      lam_text(r.lambda_b),
      lam_text(r.sharp_lambda_b),
      lam_text(r.bound),
      lam_text(r.sharp_bound),
    ]
    for region, r in results.items()
  ]
  return md_table(list(SUMMARY_HEADER), body)


def _table_after(lines: list[str], start: int) -> list[str]:
  """The first table below line `start`, before the next heading."""
  table: list[str] = []
  for line in lines[start + 1 :]:
    if line.startswith('|'):
      table.append(line)
    elif table or line.startswith('#'):
      break
  if len(table) < 2:
    raise ValueError(f'no table below line {start + 1}')
  return table


def grid_rows(region: str, text: str | None = None) -> dict[float, GridRow]:
  """The grid table of `region` in the results file (dollars)."""
  lines = (OUTPUT.read_text() if text is None else text).splitlines()
  starts = [i for i, line in enumerate(lines) if line.startswith(f'### {region} (')]
  if len(starts) != 1:
    raise ValueError(f'{len(starts)} sections start with "### {region} (", not 1')
  table = _table_after(lines, starts[0])
  if cells(table[0]) != list(GRID_HEADER):
    raise ValueError(f'the {region} grid table has the header {cells(table[0])}')
  rows = {}
  for line in table[2:]:
    c = cells(line)
    v = [parse_money(x) for x in c[1:9]]
    rows[float(c[0])] = GridRow(Bounds(v[0], v[2], v[4], v[6]), Bounds(v[1], v[3], v[5], v[7]))
  return rows


def result(region: str, text: str | None = None) -> SharpResult:
  """The row of `region` in the table under "## Result"."""
  lines = (OUTPUT.read_text() if text is None else text).splitlines()
  starts = [i for i, line in enumerate(lines) if line.startswith('## Result')]
  if len(starts) != 1:
    raise ValueError(f'{len(starts)} "## Result" sections, not 1')
  table = _table_after(lines, starts[0])
  if cells(table[0]) != list(SUMMARY_HEADER):
    raise ValueError(f'the result table has the header {cells(table[0])}')
  for line in table[2:]:
    c = cells(line)
    if c[0] == region:
      return SharpResult(*(parse_lam(x) for x in c[2:]))
  raise ValueError(f'no {region} row in the result table')


def d6_statement(results: Mapping[str, SharpResult]) -> str:
  """The values fixed by Lambda = 1 (D6), stated plainly. Raises `ValueError` on values that D6
  does not allow."""
  for region, r in results.items():
    if r.bound != 1.0 or r.sharp_bound != 1.0:
      raise ValueError(
        f'D6 fixes the R8 bound on {region} at 1 under both, but it is {lam_text(r.bound)} '
        f'frozen and {lam_text(r.sharp_bound)} sharp'
      )
    if r.lambda_star == 1.0 and r.sharp_lambda_star != 1.0:
      raise ValueError(
        f'D6 fixes the sharp Λ* on {region} at 1, but it is {lam_text(r.sharp_lambda_star)}'
      )
  ones = [region for region, r in results.items() if r.lambda_star == 1.0]
  text = (
    f'The R8 bound is 1 on {" and on ".join(results)} under both the frozen and the sharp bounds '
    '(*exploratory*, D6). The R8 bound is the smallest Λ that the test of De Bartolomeis et al. '
    'does not reject (`lower_bound.md`). At Λ = 1 every weight factor is 1, so the sharp point '
    'bounds and the sharp test are the frozen ones, and the test accepts Λ = 1 on each region. '
    'So the trial cannot detect confounding at this sample size, on '
    f'{" or on ".join(results)}. A bound of 1 is no evidence that A2 is unconfounded.'
  )
  if ones:
    text += (
      f' The sharp Λ\\* on {" and on ".join(ones)} is 1, as the frozen Λ\\* is. Its sharp '
      'interval at Λ = 1 is the same under both and holds 0 (D6).'
    )
  return text


def notes_section() -> str:
  bullets = (
    "Dorn and Guo's sharpness and coverage results, their Theorems 3 and 4, need their "
    'Condition 2: a bounded conditional density of the outcome that is positive near both '
    'quantiles (`specs/nsw-refrences.md`, the Dorn and Guo entry, part (c)). RE78 has a point '
    'mass at zero, which breaks it. So here only the Λ = 1 equality and the nesting inside the '
    'frozen bounds are guaranteed. Both are algebraic: at Λ = 1 every weight factor is 1, and the '
    'sharp linear programs only add constraints to the frozen box. That the sharp bounds are '
    'sharp for RE78, and that the sharp CI_Λ covers the identified set, is not shown '
    '(*assumption*).',
    'The sharp CI_Λ need not be monotone in Λ. The quantile models are refit at a new τ for each '
    'Λ, in each replicate (D2), so the balance constraints change with Λ. So the sharp Λ\\* comes '
    f'from a bracket whose upper end holds 0 (D6), and the script checked {N_CHECK} evenly spaced '
    'Λ below each sharp Λ\\* and Λ_b (plan 6, Review Focus 5). A checked Λ that accepted would '
    'have stopped the run.',
    'Their correction, "Correction", *Journal of the American Statistical Association* '
    '119(548), 3188 (entry part (d)), was read on 2026-12-31. It changes only the description of '
    'two simulation designs on page 2653, not the estimator, the quantile model or the tie rule. '
    'So nothing here changes.',
  )
  return '\n'.join(['## What the sharp bounds guarantee here', '', *(f'- {b}' for b in bullets)])


def _escape(text: str) -> str:
  """A check detail as Markdown: no emphasis from Λ* and no math from a dollar sign."""
  return text.replace('*', '\\*').replace('$', '\\$')


def search_text(run: RegionRun) -> str:
  s, f, found = run.prep.sample, run.frozen, run.found
  star, b = lam_text(found.sharp_lambda_star), lam_text(found.sharp_lambda_b)
  if found.high is not None:
    how = (
      f'Bisection ran between the frozen Λ\\* and {lam_text(found.high)}, the first Λ of the D6 '
      'bracket whose sharp CI_Λ holds 0.'
    )
  elif found.sharp_lambda_star is None:
    how = f'No Λ of the D6 bracket up to {CAP:g} has a sharp CI_Λ that holds 0.'
  else:
    how = 'The sharp CI_Λ at the frozen Λ\\* holds 0.'
  return (
    f'- {s.region} ({s.label}): the sharp Λ\\* is {star}, and the frozen Λ\\* is '
    f'{lam_text(f.lambda_star)}. {how} The sharp Λ_b is {b}, and the frozen Λ_b is '
    f'{lam_text(f.lambda_b)} (*exploratory*).'
  )


def result_section(runs: list[RegionRun]) -> str:
  results = {run.prep.sample.region: run_result(run) for run in runs}
  return '\n'.join(
    [
      '## Result (*exploratory*)',
      '',
      summary_table(results),
      '',
      'Λ\\* is the smallest Λ at which CI_Λ, the 95% sensitivity interval on the A2 ATT, holds 0. '
      'Λ_b is the smallest Λ at which the point bounds on the A2 control mean hold ȳ_c, the '
      'retained control mean. "> 96" means that no Λ up to 96 does. Λ\\* and Λ_b are bisected '
      f'to {TOL:g}. The sharp bounds lie inside the frozen ones at each Λ, so each sharp value '
      'is at least the frozen one, up to that tolerance.',
      '',
      d6_statement(results),
      '',
      *(search_text(run) for run in runs),
    ]
  )


def run_result(run: RegionRun) -> SharpResult:
  return SharpResult(
    lambda_star=run.frozen.lambda_star,
    sharp_lambda_star=run.found.sharp_lambda_star,
    lambda_b=run.frozen.lambda_b,
    sharp_lambda_b=run.found.sharp_lambda_b,
    bound=run.bound.frozen_bound,
    sharp_bound=run.bound.sharp_bound,
  )


def grid_section(runs: list[RegionRun]) -> str:
  parts = [
    '## CI_Λ and the point bounds by Λ, frozen and sharp (*exploratory*)',
    '',
    '*estimate*s, in dollars of RE78. ν⁻ and ν⁺ are the point bounds on the A2 control mean, from '
    'the full-group A2 odds of the comparison men. CI_Λ is the 95% interval on the A2 ATT over '
    'the kept replicates. "0 in CI_Λ" says whether CI_Λ holds 0. The frozen columns come from '
    '`sensitivity.msm_bounds` and `sensitivity.ci_lambda`, the sharp columns from '
    '`sharp.sharp_point_bounds` and `sharp.sharp_ci_lambda`.',
  ]
  for run in runs:
    s = run.prep.sample
    parts += ['', f'### {s.region} ({s.label}, *exploratory*)', '', grid_table(run.rows)]
  return '\n'.join(parts)


def checks_section(runs: list[RegionRun], row_date: str, whole: str) -> str:
  what = {
    1: 'The replicates reproduce the stored `att_A2` within 1e-10 (\\$1,000s), with the same '
    f'failed replicates ({FAILED["R"]} on R, {FAILED["R_psid"]} on R_psid).',
    2: 'The recomputed frozen CI_Λ, Λ\\* and Λ_b equal the printed values at their printed digits.',
    3: 'At Λ = 1 the sharp point bounds and CI_Λ equal the frozen ones exactly. At each larger '
    'grid Λ they lie inside the frozen ones.',
    4: 'At Λ = 1 the sharp test equals the frozen test, which accepts, so the R8 bound is 1 '
    'under both (D6).',
    5: 'The sharp Λ\\* is 1 where the frozen Λ\\* is 1 (D6). The sharp CI_Λ excludes 0 at '
    f'{N_CHECK} evenly spaced Λ below the sharp Λ\\*, and the sharp point bounds exclude ȳ_c at '
    f'{N_CHECK} below the sharp Λ_b.',
    6: 'The access log gained exactly the two `granted` rows of the run, in load order, and no '
    'existing byte changed. Every processed parquet has the same SHA-256 after the run.',
  }
  rows = [[str(n), what[n], *(_escape(run.checks[n]) for run in runs)] for n in range(1, 6)]
  rows.append(['6', what[6], *(_escape(whole) for _ in runs)])
  return '\n'.join(
    [
      '## Checks before writing (plan 6, Task 6 Step 4)',
      '',
      'All six asserts passed before this file was written. A failure would have stopped the run '
      'before any write. Before the first load, the script also checked that the R19 row of '
      f'`reports/nsw/DEVIATIONS.md`, dated {row_date}, is committed at HEAD. After each load it '
      'checked that the outcomes are present for the treated and comparison men and absent for '
      'the controls.',
      '',
      md_table(['assert', 'what', *(run.prep.sample.region for run in runs)], rows),
    ]
  )


def header(
  runs: list[RegionRun],
  *,
  today: str,
  head: str,
  row_date: str,
  log_rows: list[str],
  workers: int,
  seconds: float,
) -> str:
  packages = ', '.join(
    f'{name} {importlib.metadata.version(name)}' for name in ('numpy', 'polars', 'scipy')
  )
  regions = '\n'.join(
    f'  - {r.prep.sample.region} ({r.prep.sample.label}): `{r.prep.sample.region_file}` '
    f'`{r.prep.sample.region_sha256}`, with {r.prep.sizes["treated"]:,} treated, '
    f'{r.prep.sizes["control"]:,} control and {r.prep.sizes["comparison"]:,} comparison men.'
    for r in runs
  )
  steps = '\n'.join(
    f'  - {r.prep.sample.region}: `{r.prep.sample.step_file}` `{r.prep.step_sha256}`' for r in runs
  )
  raw: dict[str, str] = {}
  for r in runs:
    raw |= r.prep.raw
  raw_text = '\n'.join(f'  - `{name}` `{digest}`' for name, digest in raw.items())
  kept = ' and '.join(
    f'{r.n_kept:,} kept and {r.n_failed} failed on {r.prep.sample.region}' for r in runs
  )
  points = ' and '.join(
    f'\\${r.prep.sample.ybar_c.value:,.2f} on {r.prep.sample.region} '
    f'(`{r.prep.sample.ybar_c.source}`)'
    for r in runs
  )
  loads = ' and '.join(f'`{", ".join(s)}` ({SAMPLES[i].region})' for i, s in enumerate(LOADS))
  timing = ' and '.join(f'{r.seconds:.0f} s on {r.prep.sample.region}' for r in runs)
  log_table = '\n'.join(
    ['| time | samples | purpose | status | head |', '|---|---|---|---|---|', *log_rows]
  )
  return f"""# Sharp bounds beside the frozen ones, on R and R_psid (after G5, *exploratory*)

Written by `scripts/nsw_sharp_bounds.py` on {today} (UTC). This analysis ran after Lowell signed
off G5. It is logged in `reports/nsw/DEVIATIONS.md` ("After G5"), the row dated {row_date}, which
was committed before the two outcome loads. Every number in it is *exploratory*. It changes no
frozen value, verdict, region file or earlier results file, and no number here gets a verdict. It
is requirement 19 of `specs/completed/nsw-benchmark.md`.

- Method: the sharp bounds of Dorn and Guo (2023), *Journal of the American Statistical
  Association* 118(544), 2645–2657, read in full as arXiv v3 (`specs/nsw-refrences.md`, the Dorn
  and Guo entry, parts (a) to (c)). At each Λ, each comparison man's A2 odds weight moves by a
  factor in [1/Λ, Λ], as in the frozen bounds. The sharp bounds add the two balance moments of
  their eq. (33): the total odds weight and the odds-weighted fitted quantile of RE78
  (`sharp.sharp_bounds`). The quantile model is an unweighted linear quantile regression of RE78
  on phi among the comparison men, at τ = 1/(1 + Λ) for ν⁻ and at τ = Λ/(1 + Λ) for ν⁺.
- Correction: their "Correction", *JASA* 119(548), 3188 (entry part (d)), read on 2026-12-31.
- Solver: HiGHS solves both the quantile LP and the sharp-bound LP with presolve off. When that
  first solve is not optimal, `sharp._highs` solves the LP once more with presolve on, and the
  run stops if that solve is not optimal either.
  Results are unchanged where the first solve is optimal.
  The run did not record whether any LP needed the retry.
- Replicates (D2): the frozen stratified replicates, unchanged: `bootstrap.stratified_bootstrap`,
  seed {SEED}, {N_BOOT:,} replicates, groups from `realdata.bootstrap_groups`. In each replicate
  the A2 model and both quantile models are refit on the drawn men. Replicates: {kept}, the same
  as the step files.
- Search: α = {ALPHA}, bisection to {TOL:g}, cap {CAP:g}. The sharp Λ\\* starts from the frozen
  Λ\\*. The upper end of its bracket is the first grid Λ whose sharp CI_Λ holds 0, and past the
  grid a Λ that doubles from 3 up to {CAP:g}. This bracket departs from plan G7, whose search
  starts at Λ = 1 (D6). The sharp Λ_b and both R8 bounds use the bracket of plan G7.
- Command: `{COMMAND}`, run from git HEAD `{head}` (the script and this file are committed on top
  of it), with {workers} worker processes for the sharp intervals.
- Packages: {packages}.
- Outcome loads: {loads}, purpose `{PURPOSE}`. Each added one `granted` row to
  `reports/nsw/ACCESS_LOG.md`, shown below. The script checked both rows before it wrote this
  file.
- No control outcome was loaded. The control mean of each replicate is the `ybar_c` column of the
  stored step file. The point control mean ȳ_c is the value on record: {points}.
- Regions (SHA-256, *closed form*):
{regions}
- Step files (SHA-256, *closed form*):
{steps}
- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`):
{raw_text}
- Run time: {timing} from the outcome load on, {seconds:.0f} s in all.
- Units: the computation is in \\$1,000s. The tables print 1982 dollars of RE78.

{log_table}

Labels: ν⁻, ν⁺, CI_Λ, Λ\\*, Λ_b and the R8 bound are *estimate*s, and *exploratory*. α, the seed,
the replicate count, the grid and the search rules are *assumption*s. Digests and group sizes are
*closed form*. Every number names its region: R for CPS-SSA-1 and R_psid for PSID-1. The two
regions are set side by side, never combined.
"""


def render(
  runs: list[RegionRun],
  *,
  today: str,
  head: str,
  row_date: str,
  log_rows: list[str],
  whole: str,
  workers: int,
  seconds: float,
) -> str:
  parts = [
    header(
      runs,
      today=today,
      head=head,
      row_date=row_date,
      log_rows=log_rows,
      workers=workers,
      seconds=seconds,
    ),
    result_section(runs),
    notes_section(),
    grid_section(runs),
    checks_section(runs, row_date, whole),
  ]
  return '\n\n'.join(part.strip('\n') for part in parts) + '\n'


def main() -> None:
  started = time.perf_counter()
  workers = os.cpu_count() or 1
  log_path = ROOT / nsw.ACCESS_LOG
  log_before = log_path.read_bytes()
  digests_before = parquet_digests(PROCESSED_DIR)
  head = _git('rev-parse', 'HEAD').strip()
  head_short = _git('rev-parse', '--short', 'HEAD').strip()
  today = utc_today()

  # R1: the DEVIATIONS row is committed before any outcome load.
  head_text, work_text = deviations_texts()
  _check('DEVIATIONS.md', deviation_errors(head_text, work_text, today), 'R19 row committed')
  row_date = cells(deviation_rows(head_text)[0])[0]

  preps = [prepare(sample) for sample in SAMPLES]  # covariates only, before any load
  runs = [run_region(prep, workers) for prep in preps]

  print('\n== whole run')
  log_after = log_path.read_bytes()
  log_detail = _check(
    'assert 6, access log',
    access_log_errors(log_before, log_after, head_short),
    f'{len(LOADS)} `granted` rows added, in load order; the old log is a byte prefix of the new',
  )
  changed = changed_digests(digests_before, parquet_digests(PROCESSED_DIR))
  digest_detail = _check(
    'assert 6, processed parquets',
    [f'processed parquets changed during the run: {", ".join(changed)}'] if changed else [],
    f'all {len(digests_before)} parquet files in `data/processed/nsw/` have the same SHA-256 '
    'after the run',
  )
  text = render(
    runs,
    today=today,
    head=head,
    row_date=row_date,
    log_rows=new_log_rows(log_before, log_after),
    whole=f'{log_detail}. {digest_detail}.',
    workers=workers,
    seconds=time.perf_counter() - started,
  )
  OUTPUT.parent.mkdir(parents=True, exist_ok=True)
  OUTPUT.write_text(text)
  print(f'wrote {OUTPUT}')


if __name__ == '__main__':
  main()
