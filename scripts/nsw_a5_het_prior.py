"""The prior predictive gate of the unequal-variance prior (R17, plan 5 D3), `a5_het_prior.md`.

  uv run python scripts/nsw_a5_het_prior.py

Plan 5, Task 5, Step 3. Covariates only: earnings are drawn from each prior on the comparison men
of R, and no outcome is read, so no `ACCESS_LOG.md` row is written. The gate of D3 reads: no
heavier predictive tail than the frozen two-part prior. Each prior draw gives earnings for every
comparison man; its tail is the 99th percentile of those earnings. The unequal-variance prior
passes at a seed when its tail is no higher than the frozen two-part prior's at the median draw
and at the 95th-percentile draw.

Estimators work in $1,000s. The results file prints dollars.
"""

import importlib.metadata
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import jax
import numpy as np
from numpyro.infer import Predictive

from nsw_causal import nsw
from nsw_causal.a5 import a5_two_part_model, two_part_priors
from nsw_causal.a5_het import (
  FROZEN_SIGMA_MEDIAN,
  LOG_SIGMA_BETA_SCALE,
  LOG_SIGMA_INTERCEPT_SCALE,
  LOG_SIGMA_LOC,
  a5_two_part_het_model,
)
from nsw_causal.basis import phi
from nsw_causal.design import A5_PRIORS, CONFIG
from nsw_causal.realdata import EARNINGS_SCALE, bootstrap_groups
from nsw_causal.region_frames import REGIONS, covariate_frame

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'reports' / 'nsw' / 'results' / 'a5_het_prior.md'
COMMAND = 'uv run python scripts/nsw_a5_het_prior.py'
REGION = 'R'
# The seed of the memo's A5 prior candidates check (DESIGN_MEMO.md, "A5 prior candidates").
PINNED_SEED = 20261206
SEEDS = (PINNED_SEED, 1, 2, 3, 4)
N_DRAWS = 1000
# A float32 amount that overflows to inf is above any finite one. This stand-in, in $1,000s,
# keeps the quantiles finite and the order intact.
OVERFLOW = 1e12
GATE = 'no heavier predictive tail than the frozen two-part prior'


def comparison_basis(root: Path = ROOT) -> np.ndarray:
  """phi on the comparison men of R, from the covariates alone."""
  frame = covariate_frame(REGIONS[REGION], root)
  if 're78' in frame.columns:
    raise AssertionError('the covariate frame holds re78; the gate reads no outcome')
  return phi(frame, CONFIG.phi_terms)[bootstrap_groups(frame)['comparison']]


def earnings(positive: np.ndarray, amount: np.ndarray) -> np.ndarray:
  """(draws, men) earnings in $1,000s: the amount where the draw is positive, else zero."""
  y = np.where(np.asarray(positive, np.float64) > 0.0, np.asarray(amount, np.float64), 0.0)
  return np.where(np.isfinite(y), y, OVERFLOW)


def prior_earnings(model: Callable, phi_c: np.ndarray, seed: int) -> np.ndarray:
  draws = Predictive(model, num_samples=N_DRAWS, return_sites=['positive', 'amount'])(
    jax.random.key(seed), phi_c, None, A5_PRIORS
  )
  return earnings(draws['positive'], draws['amount'])


@dataclass(frozen=True)
class Tail:
  """The 99th percentile of each draw's earnings, at the median and the 95th-percentile draw."""

  median: float
  p95: float


def tail(y: np.ndarray) -> Tail:
  q99 = np.quantile(y, 0.99, axis=1)
  return Tail(float(np.percentile(q99, 50)), float(np.percentile(q99, 95)))


def passes(frozen: Tail, het: Tail) -> bool:
  """The gate: the unequal-variance tail is no higher than the frozen one at both draws."""
  return het.median <= frozen.median and het.p95 <= frozen.p95


@dataclass(frozen=True)
class SeedRow:
  seed: int
  frozen: Tail
  het: Tail


def gate_rows(phi_c: np.ndarray, seeds: Sequence[int] = SEEDS) -> list[SeedRow]:
  return [
    SeedRow(
      seed,
      tail(prior_earnings(a5_two_part_model, phi_c, seed)),
      tail(prior_earnings(a5_two_part_het_model, phi_c, seed)),
    )
    for seed in seeds
  ]


def dollars(thousands: float) -> str:
  """Dollars at three significant figures, escaped for Markdown: 79.92 gives \\$79,900."""
  return f'\\${float(f"{thousands * EARNINGS_SCALE:.3g}"):,.0f}'


def gap(frozen: float, het: float) -> str:
  """het minus frozen in dollars, to the nearest \\$100, as \\$300 or −\\$1,300."""
  value = round((het - frozen) * EARNINGS_SCALE, -2)
  sign = '−' if value < 0 else ''
  return f'{sign}\\${abs(value):,.0f}'


TABLE_HEADER = (
  'seed',
  'frozen, median draw',
  'unequal variance, median draw',
  'gap, median draw',
  'frozen, 95th-percentile draw',
  'unequal variance, 95th-percentile draw',
  'gap, 95th-percentile draw',
  'gate',
)


def table_rows(rows: Sequence[SeedRow]) -> list[str]:
  lines = []
  for row in rows:
    cells = (
      f'{row.seed}' + (' (pinned)' if row.seed == PINNED_SEED else ''),
      dollars(row.frozen.median),
      dollars(row.het.median),
      gap(row.frozen.median, row.het.median),
      dollars(row.frozen.p95),
      dollars(row.het.p95),
      gap(row.frozen.p95, row.het.p95),
      'passes' if passes(row.frozen, row.het) else 'fails',
    )
    lines.append('| ' + ' | '.join(cells) + ' |')
  return lines


def _seeds(seeds: Sequence[int]) -> str:
  names = [str(seed) for seed in seeds]
  return names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1]


def reading(rows: Sequence[SeedRow]) -> str:
  """The gate at the pinned seed, then the other seeds that pass, then each miss in dollars."""
  pinned = next(row for row in rows if row.seed == PINNED_SEED)
  others = [row.seed for row in rows if row is not pinned and passes(row.frozen, row.het)]
  failed = [row for row in rows if not passes(row.frozen, row.het)]
  text = (
    f'On R, the gate {"passes" if passes(pinned.frozen, pinned.het) else "fails"} at the pinned '
    f'seed {PINNED_SEED}.'
  )
  if others:
    text += f' It passes at seed{"s" if len(others) > 1 else ""} {_seeds(others)}.'
  for row in failed:
    misses = []
    if row.het.median > row.frozen.median:
      misses.append(f'{gap(row.frozen.median, row.het.median)} in the median draw')
    if row.het.p95 > row.frozen.p95:
      misses.append(f'{gap(row.frozen.p95, row.het.p95)} in the 95th-percentile draw')
    text += (
      f' At seed {row.seed} it fails: the unequal-variance tail is higher by '
      f'{" and ".join(misses)}.'
    )
  return text + ' (*estimate*s, *exploratory*.)'


def _git(*args: str) -> str:
  return subprocess.run(
    ['git', *args], cwd=ROOT, check=True, capture_output=True, text=True
  ).stdout.strip()


def render(
  rows: Sequence[SeedRow], head: str, n_comparison: int, written: str | None = None
) -> str:
  """The text of `a5_het_prior.md`."""
  written = written or date.today().isoformat()
  packages = ', '.join(
    f'{name} {importlib.metadata.version(name)}'
    for name in ('numpyro', 'jax', 'numpy', 'polars', 'scipy')
  )
  spec = REGIONS[REGION]
  tp = two_part_priors(A5_PRIORS)
  table = '\n'.join(
    [
      '| ' + ' | '.join(TABLE_HEADER) + ' |',
      '|' + '---|' * len(TABLE_HEADER),
      *table_rows(rows),
    ]
  )
  title = 'The prior predictive gate for the unequal-variance prior of R17'
  return f"""# {title} (after G5, *exploratory*)

Written by `scripts/nsw_a5_het_prior.py` (plan 5, Task 5, Step 3) on {written}. This is the check
behind the prior of plan 5, D3, which `a5_both.md` uses for its third fit on R. Every number here
is *exploratory*: the check ran after G5. No outcome is read: earnings are drawn from each prior
on the covariates of R alone, so the check writes no `ACCESS_LOG.md` row. No frozen value,
verdict, region file or earlier results file changes.

- Command: `{COMMAND}`.
- Run from git HEAD `{head}`. The script and these results are committed on top of it.
- Packages: {packages}.
- Region: R (CPS-SSA-1), its {n_comparison:,} retained comparison men, through
  `region_frames.covariate_frame`, which holds no `re78`. Basis `CONFIG.phi_terms`.
  - `{spec.region_file}` `{spec.region_sha256}` (*closed form*)
- Gate (plan 5, D3):
  "{GATE}".
  - Each prior draw gives earnings for every comparison man on R. The draw's tail is the 99th
    percentile of those earnings.
  - The gate compares that tail at the median draw and at the 95th-percentile draw. The
    unequal-variance prior passes at a seed when its tail is no higher than the frozen two-part
    prior's at both. Pass or fail uses the unrounded values.
- Frozen two-part prior (`a5.a5_two_part_model`, freeze §3.4):
  - logit intercept Normal({tp.logit_intercept_loc}, {tp.logit_intercept_scale}), logit
    coefficients Normal(0, {tp.logit_beta_scale});
  - amount intercept Normal({tp.amount_intercept_loc:.4f}, {tp.amount_intercept_scale:.4f}),
    amount coefficients Normal(0, {tp.amount_beta_scale:.4f});
  - sigma HalfNormal({tp.amount_sigma_scale:.4f}).
- Unequal-variance prior (`a5_het.a5_two_part_het_model`, plan 5, D3): the two-part prior, with
  log sigma_i = s0 + z_i @ s on the same standardized basis.
  - s0 ~ Normal(log {FROZEN_SIGMA_MEDIAN:.4f}, {LOG_SIGMA_INTERCEPT_SCALE}), that is
    Normal({LOG_SIGMA_LOC:.4f}, {LOG_SIGMA_INTERCEPT_SCALE}), centered at the median of the frozen
    HalfNormal({tp.amount_sigma_scale:.4f});
  - each slope ~ Normal(0, {LOG_SIGMA_BETA_SCALE}) per SD of its basis term.
- Draws: {N_DRAWS:,} prior predictive draws for each prior and seed, through
  `numpyro.infer.Predictive` with `jax.random.key(seed)`, x64 off.
  - Seeds: {_seeds(SEEDS)}. {PINNED_SEED} is the pinned seed of the memo's A5 prior
    candidates check.
  - A float32 amount that overflows to infinity is kept above every finite amount (10^12 in
    \\$1,000s).
- Labels: priors and seeds are *assumption*s. Tails and gaps are *estimate*s, and *exploratory*.

## The 99th percentile of earnings on R, in dollars (*estimate*s, *exploratory*)

Tails are at three significant figures. A gap is the unequal-variance tail minus the frozen one,
to the nearest \\$100.

{table}

{reading(rows)}
"""


def main() -> None:
  if jax.config.jax_enable_x64:
    raise AssertionError('jax_enable_x64 is on; A5 runs with it off (spec §4)')
  log = ROOT / nsw.ACCESS_LOG
  log_before = log.read_bytes()
  phi_c = comparison_basis()
  rows = gate_rows(phi_c)
  if log.read_bytes() != log_before:
    raise AssertionError(f'{log} changed; the gate reads no outcome')
  text = render(rows, _git('rev-parse', 'HEAD'), phi_c.shape[0])
  OUTPUT.write_text(text)
  print(text)


if __name__ == '__main__':
  main()
