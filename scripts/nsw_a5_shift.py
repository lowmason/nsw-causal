"""Exploratory A5 shift on R, plan 10. Run once, after review and the deviation entry.

The only outcome load is CPS. Keep the two recorded bootstrap averages separate from the
equal-weight means used throughout the decomposition. Convert thousands to dollars once
for each comparison, before applying dollar tolerances.
"""

from datetime import date
from importlib.metadata import version

import jax
import nsw_a5_both as both
import numpy as np
import polars as pl
from scipy.special import expit

from nsw_causal import a5, arms
from nsw_causal import a5_shift as shift

OUTPUT = both.RESULTS_DIR / 'a5_shift.md'
COMMAND = 'uv run python scripts/nsw_a5_shift.py'
PURPOSE = 'post-G5 exploratory A5 shift on R'
LOADS = (('cps',),)
RECORD = {'two_part': '6359.69', 'two_part_het': '7837.81'}
MEDIAN_RECORD = {'two_part': '6344.65', 'two_part_het': '7826.61'}  # a5_both.md, lines 57–58
A2_MEAN_RECORD = '4983.53'
A2_SD_RECORD = '466.369'  # estimates.md, line 49
TOP_MEN = 15
MODELS = {'two_part': 'Frozen', 'two_part_het': 'Unequal'}
PART_NAMES = {
  'participation': 'who works',
  'amount': 'typical earnings',
  'variance': 'the spread of earnings',
}
SCALE = both.EARNINGS_SCALE
DEFAULT_SETTINGS = both.Settings()


def comparison_outcomes(data: both.RegionData, outcomes: pl.DataFrame) -> np.ndarray:
  """Align by sample and row, then keep the retained CPS men in basis order."""
  if not outcomes.get_column('sample').eq('cps').fill_null(False).all():
    raise AssertionError('R requires CPS outcomes alone')
  y_c = both.outcome_vector(data.frame, outcomes)[data.groups['comparison']]
  if not (np.isfinite(y_c).all() and (y_c >= 0).all()):
    raise AssertionError('R has missing, nonfinite or negative CPS earnings')
  return y_c


def _check_record(fits, observed: float) -> None:
  errors = []
  for model, fit in fits.items():
    draws = a5.a5_control_mean(fit, 154, both.SEEDS[model][1])
    mean = both.six(both.summarize(draws)['mean'])
    if mean != RECORD[model]:
      errors.append(f'{model} control mean {mean}, expected {RECORD[model]}')
  if f'{observed:.2f}' != A2_MEAN_RECORD:
    errors.append(f'A2 mean {observed:.2f}, expected {A2_MEAN_RECORD}')
  if errors:
    raise AssertionError('R failed to reproduce the record\n' + '\n'.join(errors))


def _check_cents(label: str, difference) -> None:
  error = np.max(np.abs(difference))
  if not np.isfinite(error) or error > 0.01:
    raise AssertionError(f'{label} maximum discrepancy ${error:.8g}, tolerance $0.01')


def _split(fits, draws, phi_t):
  """Verify both endpoints and addition for every draw and man. Return dollars."""
  cells = shift.swap_cells(draws['two_part'], draws['two_part_het'], phi_t)
  for model in MODELS:
    endpoint = cells[(model == 'two_part_het',) * 3]
    expected = fits[model].mu_t_draws
    if endpoint.shape != expected.shape:
      raise AssertionError(f'{model} endpoint shape {endpoint.shape}, expected {expected.shape}')
    if not np.allclose(endpoint, expected, rtol=1e-10, atol=0):
      with np.errstate(divide='ignore', invalid='ignore'):
        error = np.max(np.abs(endpoint / expected - 1))
      raise AssertionError(f'{model} endpoint relative error {error:.8g}, tolerance 1e-10')

  parts = {name: values * SCALE for name, values in shift.split(cells).items()}
  total = (fits['two_part_het'].mu_t_draws - fits['two_part'].mu_t_draws) * SCALE
  _check_cents('split', sum(parts.values()) - total)
  return parts, total


def _contrasts(fits, calibration, observed: float, rise: float) -> dict[str, np.ndarray]:
  """Total distance to A2, covariate difference and CPS prediction gap, in dollars."""
  rows = {}
  for model, label in MODELS.items():
    treated = fits[model].mu_t_draws.mean() * SCALE
    predicted = calibration[model][-1].predicted * SCALE
    rows[label] = np.array([treated - observed, treated - predicted, predicted - observed])
  rows['Change'] = rows['Unequal'] - rows['Frozen']
  for label, (total, covariates, gap) in rows.items():
    _check_cents(f'{label} bracket sum', covariates + gap - total)
  _check_cents('change versus split', rows['Change'][0] - rise)
  return rows


def _share(value: float | None) -> str:
  if value is None:
    return 'undefined'
  text = f'{value:z.1%}'
  if text == '50.0%' and value != 0.5:
    return ('>' if value > 0.5 else '<') + text
  return text


def reading(parts: dict[str, float], frozen_gap: float, het_gap: float, *, rise: float) -> str:
  """Use signed changes for attribution and absolute gaps for closeness, all in dollars."""
  cause = shift.cause_reading(parts, rise=rise)
  if shift.zero_at_cents(rise):
    first = 'No single part is named because the change rounds to zero cents.'
  elif cause is None:
    if any(value / rise > 0.5 for value in parts.values()):
      first = 'Two parts tie for the largest share above half. No single part is named.'
    else:
      first = 'No single part accounts for more than half of the change.'
  else:
    first = (
      f'The change in {PART_NAMES[cause]} accounts for {_share(parts[cause] / rise)} of the change.'
    )
  if abs(het_gap) < abs(frozen_gap):
    comparison = 'closer to'
  elif abs(het_gap) > abs(frozen_gap):
    comparison = 'further from'
  else:
    comparison = 'equally far from'
  cps_change = het_gap - frozen_gap
  return (
    f'{first} The unequal-variance prediction is {comparison} the observed CPS mean '
    f'(absolute gaps of {_dollars(abs(het_gap))} for unequal variance and '
    f'{_dollars(abs(frozen_gap))} for frozen variance). The observed mean has a bootstrap SD '
    f'of \\${A2_SD_RECORD}, so neither gap is exact.\n\n'
    f'The weighted CPS predictions change by {_dollars(cps_change)}. When we subtract '
    'the signed gaps, the observed CPS mean cancels. This difference gives no independent '
    'confirmation of the shift.\n\n'
    f'The remainder of {_dollars(rise - cps_change)} measures how much the prediction '
    'change differs between the two covariate distributions (treated minus weighted CPS). '
    'The weighted aggregate alone cannot assess this remainder. A nonzero remainder '
    'need not indicate a lack of overlap.'
  )


def _dollars(value: float) -> str:
  sign = '−' if round(float(value), 2) < 0 else ''
  return f'{sign}\\${abs(value):,.2f}'


def _header(settings: both.Settings, log_row: str, raw: list[str], region_digest: str) -> str:
  packages = ', '.join(
    f'{name} {version(name)}' for name in ('numpyro', 'jax', 'arviz', 'numpy', 'polars', 'scipy')
  )
  seeds = ' and '.join(
    f'{name} ({both.SEEDS[model][0]}, {both.SEEDS[model][1]})' for model, name in MODELS.items()
  )
  return '\n'.join(
    [
      '# The change in A5 predictions on R (after G5, *exploratory*)',
      '',
      f'Written by `scripts/nsw_a5_shift.py` (plan 10) on {date.today().isoformat()}. '
      'Every number is *exploratory* and refers to R (CPS-SSA-1). The analysis follows the '
      'entry in `DEVIATIONS.md` committed before the load. A5 gets **no verdict** (spec §8.2).',
      '',
      'Each fitted value, contrast, share and interval is an *estimate*. Settings and the '
      'ceiling are *assumption*s. Digests, counts and arithmetic checks are *closed form*.',
      '',
      'Under Unequal, predicted dollar earnings have infinite posterior expectation '
      '(*closed form*, Plan 10, D12). This applies to the treated mean and both CPS earnings '
      'rows, for workers and for all men. Each draw gives a finite prediction. The '
      'dollar averages, contrasts, component shares and empirical dispersion summarize '
      f'{settings.num_chains * settings.num_samples:,} retained draws per model, conditional '
      'on the recorded seeds and draw pairing. The recorded bias also describes this run. '
      'None of these summaries gives a finite posterior mean for Unequal dollar earnings. '
      'Posterior medians and other quantiles remain meaningful.',
      '',
      'Under Frozen, predicted dollar earnings have a finite posterior mean and '
      'an infinite posterior variance (*closed form*, Plan 10, D18). This holds for '
      'the treated mean and both CPS earnings rows. The recorded Frozen SD in '
      '`a5_both.md` describes the retained draws. It does not estimate a finite posterior SD.',
      '',
      f'- Command `{COMMAND}` at git HEAD `{both._git("rev-parse", "HEAD")}`.',
      f'- Packages used were {packages}.',
      '- One CPS load through `realdata.outcomes_thousands` added this row to `ACCESS_LOG.md`.',
      f'  - `{log_row}`',
      '- Raw SHA-256 digests match `SHA256SUMS`.',
      *raw,
      f'- R uses `{both.REGIONS["R"].region_file}` with pinned SHA-256 `{region_digest}`.',
      f'- NUTS ran {settings.num_chains} sequential chains per model with '
      f'{settings.num_warmup:,} warmup draws and {settings.num_samples:,} retained draws each. '
      'JAX x64 was off.',
      f'- The fit and control-mean seeds were {seeds}, as in `a5_both.md`. '
      'Frozen uses a common variance of log earnings. Unequal lets it vary with covariates.',
    ]
  )


def _record_comparison(rise: float) -> str:
  """Compare the two printed bootstrap summaries with the equal-weight split."""
  frozen, unequal = float(RECORD['two_part']), float(RECORD['two_part_het'])
  frozen_median = float(MEDIAN_RECORD['two_part'])
  unequal_median = float(MEDIAN_RECORD['two_part_het'])
  bootstrap_change = unequal - frozen
  return '\n\n'.join(
    [
      'The recorded predictions in `a5_both.md` (lines 57–58) use new Bayesian bootstrap '
      'weights on the treated men at each draw. The difference of the two medians is a '
      'separate comparison of distribution centers.',
      both._table(
        ['Recorded summary', 'Frozen', 'Unequal', 'Change'],
        [
          [
            'Retained-draw average',
            _dollars(frozen),
            _dollars(unequal),
            _dollars(bootstrap_change),
          ],
          [
            'Posterior median',
            _dollars(frozen_median),
            _dollars(unequal_median),
            _dollars(unequal_median - frozen_median),
          ],
        ],
      ),
      f'The printed bootstrap change minus the equal-weight change is '
      f'{_dollars(bootstrap_change - rise)}. This difference reflects the weights and '
      'rounding of the printed averages.',
    ]
  )


def _split_tables(data, draws, parts, total, settings, *, rise: float) -> str:
  rows = []
  for name, values in {**parts, 'Total': total}.items():
    by_chain = values.reshape(settings.num_chains, settings.num_samples, -1).mean(axis=(1, 2))
    share = _share(None if shift.zero_at_cents(rise) else values.mean() / rise)
    rows.append(
      [name, _dollars(values.mean()), share, _dollars(by_chain.min()), _dollars(by_chain.max())]
    )

  per_man = total.mean(axis=0)
  largest = _share(shift.largest_men_share(per_man, TOP_MEN, rise=rise))
  no_earnings = (
    data.frame.select(pl.col('re74').eq(0).and_(pl.col('re75').eq(0)))
    .to_series()
    .to_numpy()[data.groups['treated']]
  )
  groups = []
  for label, mask in [('Neither year', no_earnings), ('At least one year', ~no_earnings)]:
    means = [_dollars(parts[name][:, mask].mean()) for name in shift.PARTS]
    groups.append([label, str(mask.sum()), *means, _dollars(per_man[mask].mean())])

  averages = []
  for model, label in MODELS.items():
    d = draws[model]
    probability = expit(d.logit @ data.phi_t.T).mean()
    mu = (d.amount @ data.phi_t.T).mean()
    variance = np.exp(2 * (d.log_sigma @ data.phi_t.T)).mean()
    averages.append([label, f'{probability:.3f}', f'{mu:.3f}', f'{variance:.3f}'])

  return '\n\n'.join(
    [
      '## The split of the rise on R',
      f'We split only the change of {_dollars(rise)} in average predictions with equal '
      f'weights on the {len(per_man)} treated men.',
      _record_comparison(rise),
      'Each prediction multiplies the probability of working, typical earnings for a worker '
      '(exp μ), and the adjustment for spread (exp(σ² / 2)). We pair draws in chain order '
      'and average each part’s contribution over all six orders of switching from Frozen '
      'to Unequal (Shapley split).',
      'The lowest and highest chain averages describe the range across retained chains. '
      'Signed shares can be negative or exceed 100% when parts offset one another. '
      'We name the largest share only if it exceeds half and has no tie.',
      both._table(['Part', 'Change', 'Share', 'Lowest chain mean', 'Highest chain mean'], rows),
      both._table(['Treated men', 'Share of total'], [[f'{TOP_MEN} largest rises', largest]]),
      'The next table groups the treated men by earnings in 1974 and 1975. '
      'Each change is an average within the group.',
      both._table(['Years with earnings', 'Men', *shift.PARTS, 'Total'], groups),
      'These averages cover all treated men and all draws. μ and σ² refer to the mean and '
      'variance of log earnings in thousands of dollars conditional on working.',
      both._table(['Model', 'P(works)', 'μ', 'σ²'], averages),
    ]
  )


def _calibration_tables(calibration, contrasts) -> str:
  rows = []
  for model, label in MODELS.items():
    for row in calibration[model]:
      values = (row.observed, row.predicted, row.lo90, row.hi90)
      if row.name in ('mean earnings, workers', 'mean earnings, all'):
        formatted = [_dollars(value * SCALE) for value in values]
      else:
        formatted = [f'{value:.3f}' for value in values]
      rows.append([label, row.name, *formatted])
  comparisons = [[label, *map(_dollars, values)] for label, values in contrasts.items()]
  return '\n\n'.join(
    [
      "## Each model beside the CPS men's earnings",
      'We use A2 odds weights on the same CPS men used to fit the models. '
      'Worker rows restrict both sides '
      'to men with positive earnings and rescale their weights to sum to one. Log earnings '
      'use thousands of dollars. The observed variance row averages squared residuals '
      'around each draw’s fitted log mean. The bounds give the central 90% interval for '
      'the weighted prediction across draws. They omit sampling variation in the observed '
      'CPS quantities.',
      f'The ceiling is {both.money(shift.CEILING * SCALE)}, just below the recorded maximum '
      'so that men at the maximum count (`re78_audit.md`, line 30). A ceiling gap can reflect '
      'sampling variation. On its own it cannot establish misfit or explain the shift.',
      both._table(['Model', 'Quantity', 'Observed', 'Predicted', '5%', '95%'], rows),
      'The equal-weight treated prediction minus the observed CPS mean equals the sum in '
      'brackets. The first compares predictions at different covariates. The second is the '
      'prediction gap on the weighted CPS men. Change subtracts Frozen from Unequal. '
      f'The observed CPS mean has a bootstrap SD of \\${A2_SD_RECORD} (`estimates.md`, line 49).',
      both._table(
        [
          'Model',
          'Total',
          '[Treated prediction − CPS prediction]',
          '[CPS prediction − observed CPS mean]',
        ],
        comparisons,
      ),
    ]
  )


def _checks() -> str:
  return both._table(
    ['Check on R', 'Result'],
    [
      [
        'Recorded bootstrap averages at six significant digits',
        f'Frozen {RECORD["two_part"]} and Unequal {RECORD["two_part_het"]} match `a5_both.md`.',
      ],
      ['A2 mean to the cent', f'{A2_MEAN_RECORD} matches `sharp_bounds.md`.'],
      [
        'Endpoints',
        'Both reproduce the fitted means for every draw and man within 1e-10 relative.',
      ],
      [
        'Addition',
        'The parts and each pair of bracketed terms sum to their totals within \\$0.01.',
      ],
      ['Files', 'The access log gained one granted CPS row. All processed parquet digests match.'],
    ],
  )


def main(settings: both.Settings = DEFAULT_SETTINGS) -> None:
  if jax.config.jax_enable_x64:
    raise AssertionError('A5 requires jax_enable_x64 off')
  log = both.ROOT / both.nsw.ACCESS_LOG
  before = log.read_bytes()
  # A failed fit can leave a grant without a results file.
  for row in before.decode().splitlines():
    cells = [cell.strip() for cell in row.strip().strip('|').split('|')]
    if cells[2:4] == [PURPOSE, 'granted']:
      raise AssertionError(f'ACCESS_LOG.md already granted {PURPOSE}. Stop before loading.')

  raw = both._raw_digests()
  data = both.region_data('R')
  digests = both.parquet_digests(both.PROCESSED_DIR)

  outcomes = both.outcomes_thousands(LOADS[0], PURPOSE)
  [log_row] = both.check_access_log(before, log.read_bytes(), LOADS, PURPOSE)
  y_c = comparison_outcomes(data, outcomes)
  fits = {model: both._fit(model, data, y_c, both.SEEDS[model][0], settings) for model in MODELS}
  weights = arms.a2_odds(data.phi_t, data.phi_c, y_c).weights
  observed = float(weights @ y_c) * SCALE
  _check_record(fits, observed)

  draws = {model: shift.part_draws(fit) for model, fit in fits.items()}
  parts, total = _split(fits, draws, data.phi_t)
  rise = float(total.mean())
  means = {name: float(values.mean()) for name, values in parts.items()}
  calibration = {
    model: shift.calibration(d, data.phi_c, y_c, weights) for model, d in draws.items()
  }
  contrasts = _contrasts(fits, calibration, observed, rise)

  text = '\n\n'.join(
    [
      _header(settings, log_row, raw, digests[both.REGIONS['R'].region_file]),
      _split_tables(data, draws, parts, total, settings, rise=rise),
      _calibration_tables(calibration, contrasts),
      '## Reading',
      reading(means, contrasts['Frozen'][2], contrasts['Unequal'][2], rise=rise),
      'The split describes how two fitted models differ. It measures no causal effect. '
      'Calibration cannot assess unmeasured confounding.',
      'Both models use the same participation likelihood and prior. We therefore use the '
      'participation contribution as a finite-run diagnostic. Its size depends on the '
      'retained draws and their pairing. The shared model gives no guarantee that this '
      'dollar contribution has a finite posterior mean.',
      '## Checks before the file was written',
      _checks(),
    ]
  )
  changed = both.changed_digests(digests, both.parquet_digests(both.PROCESSED_DIR))
  if changed:
    raise AssertionError(f'processed parquets changed: {changed}')
  if both.check_access_log(before, log.read_bytes(), LOADS, PURPOSE) != [log_row]:
    raise AssertionError('ACCESS_LOG.md changed during fitting')
  OUTPUT.write_text(text + '\n')
  print(f'All five checks passed. Wrote {OUTPUT}')


if __name__ == '__main__':
  main()
