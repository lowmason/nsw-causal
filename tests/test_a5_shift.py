"""Plan 10 on R. Every outcome here is synthetic."""

import warnings
from dataclasses import astuple, replace
from pathlib import Path
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from scipy.special import expit

from nsw_causal import nsw
from nsw_causal.a5 import A5Fit, fit_a5
from nsw_causal.a5_het import fit_a5_het, het_mean
from nsw_causal.a5_shift import (
  CEILING,
  PARTS,
  PartDraws,
  calibration,
  cause_reading,
  largest_men_share,
  part_draws,
  split,
  swap_cells,
)
from nsw_causal.design import A5_PRIORS


@pytest.fixture(autouse=True)
def no_outcome_access(monkeypatch):
  def forbidden(*args, **kwargs):
    pytest.fail('no outcome access in the A5 shift tests')

  monkeypatch.setattr(nsw, 'load_outcomes', forbidden)
  monkeypatch.setattr(nsw, 'log_access', forbidden)


def _draws(seed, *, frozen=False):
  rng = np.random.default_rng(seed)
  logit = rng.normal(0.0, 0.5, (40, 4))
  amount = rng.normal(0.0, 0.3, (40, 4))
  amount[:, 0] += 2.0
  log_sigma = rng.normal(0.0, 0.08, (40, 4))
  log_sigma[:, 0] = np.log(rng.uniform(0.3, 1.2, 40))
  if frozen:
    log_sigma[:, 1:] = 0.0
  return PartDraws(logit, amount, log_sigma)


@pytest.fixture
def pair():
  phi_t = np.column_stack([np.ones(25), np.random.default_rng(41).normal(size=(25, 3))])
  return _draws(1, frozen=True), _draws(2), phi_t


def _frozen_fit():
  draws = _draws(1, frozen=True)
  s = np.exp(draws.log_sigma[:, 0])
  mu = het_mean(*astuple(draws), np.eye(4)[:1])
  return A5Fit(mu.mean(axis=1), None, {}, draws.amount, s, mu, 1, 'two_part', draws.logit)


def test_part_draws_of_the_frozen_fit_have_zero_variance_slopes():
  fit = _frozen_fit()
  s = fit.sigma_draws
  parts = part_draws(fit)
  np.testing.assert_allclose(parts.log_sigma[:, 0], np.log(s), rtol=1e-12)
  assert np.all(parts.log_sigma[:, 1:] == 0.0)


def test_part_draws_refuses_the_normal_model():
  linear_fit = replace(_frozen_fit(), model='linear', logit_coef_draws=None)
  with pytest.raises(ValueError, match='two-part'):
    part_draws(linear_fit)


def test_endpoint_cells_equal_each_fit(pair):
  frozen, het, phi_t = pair
  cells = swap_cells(frozen, het, phi_t)
  assert len(cells) == 8
  np.testing.assert_allclose(cells[(False,) * 3], het_mean(*astuple(frozen), phi_t), rtol=1e-10)
  np.testing.assert_allclose(cells[(True,) * 3], het_mean(*astuple(het), phi_t), rtol=1e-10)


def test_swap_cells_rejects_a_single_broadcast_draw(pair):
  frozen, het, phi_t = pair
  with pytest.raises(ValueError, match='draws'):
    swap_cells(frozen, PartDraws(*(coef[:1] for coef in astuple(het))), phi_t)


def _het_data(n_c: int, n_t: int, seed: int = 41):
  """Two-part data on a basis [1, x], x ~ N(0, 1), with log sigma = -0.5 + 0.6 x.

  P(Y > 0) = expit(0.3 + 0.5 x); log Y | Y > 0 ~ Normal(1.5 + 0.4 x, sigma(x)), in $1,000s.
  The treated men's x is centered at 0.5.
  """
  rng = np.random.default_rng(seed)
  x_c = rng.normal(size=n_c)
  x_t = rng.normal(0.5, 1.0, n_t)
  works = rng.random(n_c) < expit(0.3 + 0.5 * x_c)
  sigma = np.exp(-0.5 + 0.6 * x_c)
  y_c = np.where(works, np.exp(rng.normal(1.5 + 0.4 * x_c, sigma)), 0.0)
  phi_c = np.column_stack([np.ones(n_c), x_c])
  phi_t = np.column_stack([np.ones(n_t), x_t])
  return phi_c, phi_t, y_c


def _flat(posterior, site: str) -> np.ndarray:
  values = np.asarray(posterior[site].values, dtype=np.float64)
  return values.reshape(-1, *values.shape[2:])


def test_endpoint_cells_equal_real_fits():
  phi_c, phi_t, y_c = _het_data(300, 40)
  options = dict(seed=11, num_warmup=150, num_samples=100, num_chains=2)
  frozen_fit = fit_a5(phi_t, phi_c, y_c, A5_PRIORS, model='two_part', **options)
  het_fit = fit_a5_het(phi_t, phi_c, y_c, A5_PRIORS, **options)
  log_sigma = part_draws(het_fit).log_sigma
  assert log_sigma.dtype == np.float64
  np.testing.assert_array_equal(log_sigma, _flat(het_fit.idata['posterior'], 'log_sigma_coef'))
  cells = swap_cells(part_draws(frozen_fit), part_draws(het_fit), phi_t)
  np.testing.assert_allclose(cells[(False,) * 3], frozen_fit.mu_t_draws, rtol=1e-10)
  np.testing.assert_allclose(cells[(True,) * 3], het_fit.mu_t_draws, rtol=1e-10)


def test_split_adds_up_for_each_man(pair):
  cells = swap_cells(*pair)
  parts = split(cells)
  total = cells[(True,) * 3] - cells[(False,) * 3]
  np.testing.assert_allclose(sum(parts.values()), total, atol=1e-10)


@pytest.mark.parametrize('changed', PARTS)
def test_split_gives_everything_to_the_only_changed_part(pair, changed):
  frozen, het, phi_t = pair
  field = {'participation': 'logit', 'amount': 'amount', 'variance': 'log_sigma'}[changed]
  one_changed = replace(frozen, **{field: getattr(het, field)})
  parts = split(swap_cells(frozen, one_changed, phi_t))
  for name in PARTS:
    if name != changed:
      np.testing.assert_allclose(parts[name], 0.0, atol=1e-10)
  assert np.abs(parts[changed]).max() > 0.01


def test_split_matches_a_hand_computed_product():
  # Participation 0.5 in both models. Amount gets 0.5 * (12 - 10) * (1.1 + 1.3) / 2.
  # Variance gets 0.5 * (1.3 - 1.1) * (10 + 12) / 2.
  def draw(amount, multiplier):
    return PartDraws(np.zeros((1, 1)), np.log([[amount]]), np.log(2 * np.log([[multiplier]])) / 2)

  parts = split(swap_cells(draw(10, 1.1), draw(12, 1.3), np.ones((1, 1))))
  assert float(parts['participation'][0, 0]) == pytest.approx(0.0, abs=1e-12)
  assert float(parts['amount'][0, 0]) == pytest.approx(1.2)
  assert float(parts['variance'][0, 0]) == pytest.approx(1.1)


def test_split_shares_a_three_way_interaction_equally():
  # The change appears only when the last part switches. Each part is last twice.
  from itertools import product

  cells = {key: np.array([[float(all(key))]]) for key in product((False, True), repeat=3)}
  for value in split(cells).values():
    assert value.item() == pytest.approx(1 / 3)


def test_reading_names_a_cause_only_above_half():
  assert (
    cause_reading({'participation': 0.0, 'amount': 0.4, 'variance': 0.6}, rise=1.0) == 'variance'
  )
  assert cause_reading({'participation': 0.0, 'amount': 0.5, 'variance': 0.5}, rise=1.0) is None
  assert cause_reading({'participation': 0.0, 'amount': 0.0, 'variance': 0.0}, rise=0.0) is None
  assert (
    cause_reading({'participation': 0.0, 'amount': -0.2, 'variance': 1.2}, rise=1.0) == 'variance'
  )
  assert (
    cause_reading({'participation': 0.0, 'amount': -0.8, 'variance': -0.2}, rise=-1.0) == 'amount'
  )


@pytest.mark.parametrize('sign', [1, -1])
def test_reading_names_the_larger_of_two_parts_above_half(sign):
  # A part against the change lets the other two both exceed half: 50.4% and 52.3% here.
  parts = {'participation': -40.0 * sign, 'amount': 745.0 * sign, 'variance': 773.0 * sign}
  assert cause_reading(parts, rise=1478.0 * sign) == 'variance'
  assert cause_reading(dict(reversed(parts.items())), rise=1478.0 * sign) == 'variance'


@pytest.mark.parametrize('sign', [1, -1])
def test_equal_largest_shares_above_half_are_unnamed(script, sign):
  parts = {'participation': -40.0 * sign, 'amount': 759.0 * sign, 'variance': 759.0 * sign}
  assert cause_reading(parts, rise=1478.0 * sign) is None
  assert cause_reading(dict(reversed(parts.items())), rise=1478.0 * sign) is None
  text = script.reading(parts, 0.0, 0.0, rise=1478.0 * sign)
  assert 'tie' in text and 'above half' in text and 'No single part' in text
  assert 'accounts for' not in text


def test_largest_men_share():
  assert largest_men_share(np.array([4.0, 3.0, 2.0, 1.0]), 1, rise=2.5) == pytest.approx(0.4)
  assert largest_men_share(np.array([2.0, -1.0, 4.0, 1.0]), 2, rise=1.5) == pytest.approx(1.0)
  assert largest_men_share(np.array([1.0, -0.992]), 1, rise=0.004) is None
  assert largest_men_share(np.array([1.0, -0.988]), 1, rise=0.006) == pytest.approx(1 / 0.012)


def test_calibration_matches_the_truth_it_was_drawn_from():
  rng = np.random.default_rng(20261231)
  n = 200_000
  x = rng.normal(size=n)
  phi_c = np.column_stack([np.ones(n), x])
  works = rng.random(n) < expit(0.3 + 0.5 * x)
  y_c = np.where(works, np.exp(rng.normal(1.5 + 0.4 * x, np.exp(-0.5 + 0.2 * x))), 0.0)
  w = np.full(n, 1 / n)
  draws = PartDraws(*(np.tile(v, (5, 1)) for v in ([0.3, 0.5], [1.5, 0.4], [-0.5, 0.2])))
  rows = {r.name: r for r in calibration(draws, phi_c, y_c, w)}
  assert list(rows) == [
    'share with earnings',
    'mean log earnings, workers',
    'variance of log earnings, workers',
    'mean earnings, workers',
    'share at or above the ceiling, workers',
    'mean earnings, all',
  ]
  for r in rows.values():
    assert r.predicted == pytest.approx(r.observed, rel=0.03, abs=0.005)


def test_calibration_weights_all_six_predictions():
  # One draw. The identity basis gives work probabilities 1/5, 1/2 and 4/5.
  draws = PartDraws(
    np.log([[0.25, 1.0, 4.0]]), np.array([[0.0, 1.0, 3.0]]), np.log([[0.25, 0.5, 1.0]])
  )
  y = np.array([0.0, 2.0, 10.0])
  rows = calibration(draws, np.eye(3), y, np.array([0.1, 0.3, 0.6]), ceiling=np.exp(2))

  # Worker weights are 1/3 and 2/3. The log ceiling is 2 SDs above the first
  # worker's log mean and 1 SD below the second's.
  first, second, third = np.exp([1 / 32, 1 + 1 / 8, 3 + 1 / 2])
  normal = NormalDist()
  expected = [
    0.65,
    (1 + 2 * 3) / 3,
    (0.25 + 2 * 1) / 3,
    (second + 2 * third) / 3,
    (normal.cdf(-2) + 2 * normal.cdf(1)) / 3,
    0.02 * first + 0.15 * second + 0.48 * third,
  ]
  assert [row.predicted for row in rows] == pytest.approx(expected)


def test_calibration_handles_zero_earners(pair):
  _, draws, phi_c = pair
  y_c = np.tile([0.0, 1.0, 0.0, 25.564, 30.0], 5)
  w = np.tile([0.1, 0.1, 0.1, 0.5, 0.2], 5) / 5
  with warnings.catch_warnings():
    warnings.simplefilter('error')
    rows = calibration(draws, phi_c, y_c, w)
  assert all(np.isfinite([r.observed, r.predicted, r.lo90, r.hi90]).all() for r in rows)
  assert rows[-1].observed == pytest.approx(w @ y_c)
  assert rows[0].observed == pytest.approx(0.8)
  assert CEILING == 25.564
  assert rows[4].observed == pytest.approx(0.7 / 0.8)


def test_calibration_uses_all_blocks_and_each_draws_residuals():
  # 201 equally spaced intercepts include the first draw of a second block.
  mu = np.linspace(0, 2, 201)[:, None]
  draws = PartDraws(np.zeros_like(mu), mu, np.zeros_like(mu))
  rows = calibration(
    draws, np.ones((2, 1)), np.array([1.0, 0.0]), np.array([0.4, 0.6]), ceiling=np.e
  )
  assert (rows[1].lo90, rows[1].predicted, rows[1].hi90) == pytest.approx((0.1, 1.0, 1.9))
  assert rows[2].observed == pytest.approx(1.0 + 202 / 600)
  assert rows[2].predicted == pytest.approx(1.0)
  assert rows[4].predicted == pytest.approx(0.5)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'reports' / 'nsw' / 'results'


@pytest.fixture
def script(monkeypatch):
  monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
  import nsw_a5_shift

  return nsw_a5_shift


def test_records_are_the_printed_values(script):
  text = (RESULTS / 'a5_both.md').read_text()
  assert '| control mean | two-part model | 6359.69 | 6344.65 |' in text
  assert '| control mean | two-part model, unequal log-scale variance | 7837.81 | 7826.61 |' in text
  assert '4,983.53' in (RESULTS / 'sharp_bounds.md').read_text()
  assert script.PURPOSE == 'post-G5 exploratory A5 shift on R'
  assert script.LOADS == (('cps',),)
  assert script.RECORD == {'two_part': '6359.69', 'two_part_het': '7837.81'}
  assert script.MEDIAN_RECORD == {'two_part': '6344.65', 'two_part_het': '7826.61'}
  assert script.A2_MEAN_RECORD == '4983.53'
  assert script.TOP_MEN == 15
  a2_row = (RESULTS / 'estimates.md').read_text().splitlines()[48]
  assert a2_row.startswith('| A2 |') and f'| {script.A2_SD_RECORD} |' in a2_row
  assert script.OUTPUT == RESULTS / 'a5_shift.md'


def _region(both, n):
  # Half the treated men have the indicator. One of three CPS men has it.
  # The A2 weights on the CPS men are therefore 1/4, 1/4, 1/2.
  frame = pl.DataFrame(
    {
      'sample': ['control'] + ['treated'] * n + ['cps'] * 3,
      'row': [0, *range(n), 0, 1, 2],
      're74': [0] + [0, 1] * (n // 2) + [0] * 3,
      're75': [0, 1] + [0] * (n + 2),
    }
  )
  groups = {
    'control': np.array([0]),
    'treated': np.arange(1, n + 1),
    'comparison': np.arange(n + 1, n + 4),
  }
  phi_t = np.column_stack([np.ones(n), [0, 1] * (n // 2)])
  return both.RegionData('R', frame, groups, phi_t, np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0]]))


def _outcomes():
  return pl.DataFrame({'sample': ['cps'] * 3, 'row': [2, 0, 1], 'y': [8.46706, 0.0, 3.0]})


def test_comparison_outcomes_need_only_the_cps_men(script):
  data, outcomes = _region(script.both, 2), _outcomes()
  assert script.comparison_outcomes(data, outcomes).shape == (3,)
  np.testing.assert_array_equal(script.comparison_outcomes(data, outcomes), [0.0, 3.0, 8.46706])
  for sample in ('treated', 'control', 'psid'):
    extra = pl.DataFrame({'sample': [sample], 'row': [0], 'y': [0.0]})
    with pytest.raises(AssertionError):
      script.comparison_outcomes(data, outcomes.vstack(extra))
  with pytest.raises(AssertionError):
    script.comparison_outcomes(data, outcomes.head(2))
  for bad in (-0.01, float('inf'), float('nan')):
    with pytest.raises(AssertionError):
      script.comparison_outcomes(data, outcomes.with_columns(pl.lit(bad).alias('y')))


@pytest.fixture
def main_setup(script, monkeypatch, tmp_path):
  both = script.both
  data = _region(both, 154)
  log = tmp_path / nsw.ACCESS_LOG
  log.parent.mkdir(parents=True)
  log.write_text(nsw.LOG_HEADER)
  row = f'| 2026-12-31T12:00:00+00:00 | cps | {script.PURPOSE} | granted | abc1234 |'
  region = tmp_path / both.REGIONS['R'].region_file
  region.write_bytes(b'region R')
  setup = SimpleNamespace(
    calls=[],
    row=row,
    log=log,
    region=region,
    outcomes=_outcomes(),
    means={'two_part': 6.35969, 'two_part_het': 7.83781},
    spread=0.0,
  )

  def load(samples, purpose):
    setup.calls.append(('load', samples, purpose))
    with log.open('a') as handle:
      handle.write(setup.row + '\n')
    return setup.outcomes

  def fit(model, region_data, y_c, seed, settings):
    assert region_data is data
    setup.calls.append((model, seed, settings))
    # Constant within a chain. Only the unequal model varies between chains.
    shape = settings.num_chains, settings.num_samples, 2
    posterior = {'log_sigma_coef': SimpleNamespace(values=np.zeros(shape))}
    means = np.full(shape[:2], setup.means[model])
    if model == 'two_part_het':
      means += np.array([-0.3, -0.1, 0.1, 0.3])[:, None]
    # The two groups have the same size, so spread changes only the bootstrap average.
    mu_t = means.reshape(-1, 1) + setup.spread * np.tile([-1.0, 1.0], 77)
    amount = np.empty((means.size, 2))
    amount[:, 0] = np.log(2 * mu_t[:, 0]) - 0.5
    amount[:, 1] = np.log(mu_t[:, 1] / mu_t[:, 0])
    return A5Fit(
      means.ravel(),
      {'posterior': posterior},
      {},
      amount,
      np.ones(means.size),
      mu_t,
      seed,
      model,
      np.zeros_like(amount),
    )

  control_mean = script.a5.a5_control_mean

  def bootstrap(fit, n_t, seed):
    setup.calls.append(('bootstrap', fit.model, n_t, seed))
    return control_mean(fit, n_t, seed)

  monkeypatch.setattr(both, 'ROOT', tmp_path)
  monkeypatch.setattr(both, 'PROCESSED_DIR', tmp_path)
  monkeypatch.setattr(script, 'OUTPUT', tmp_path / 'a5_shift.md')
  monkeypatch.setattr(both, '_git', lambda *args: 'abc1234')
  monkeypatch.setattr(both, '_raw_digests', lambda: ['  - synthetic raw digest'])
  monkeypatch.setattr(both, 'region_data', lambda name: {'R': data}[name])
  monkeypatch.setattr(both, 'outcomes_thousands', load)
  monkeypatch.setattr(both, '_fit', fit)
  monkeypatch.setattr(script.a5, 'a5_control_mean', bootstrap)
  return setup


def test_main_writes_after_every_check(script, main_setup):
  script.main()
  settings = script.both.Settings(1000, 1000, 4)
  assert main_setup.calls == [
    ('load', ('cps',), script.PURPOSE),
    ('two_part', 20261213, settings),
    ('two_part_het', 20261215, settings),
    ('bootstrap', 'two_part', 154, 20261214),
    ('bootstrap', 'two_part_het', 154, 20261216),
  ]
  text = script.OUTPUT.read_text()
  for heading in (
    '## The split of the rise on R',
    "## Each model beside the CPS men's earnings",
    '## Reading',
    '## Checks before the file was written',
  ):
    assert heading in text
  assert '*exploratory*' in text and '**no verdict**' in text
  for value in (
    main_setup.row,
    'synthetic raw digest',
    'abc1234',
    'region_cps.parquet',
    '20261213',
    '20261214',
    '20261215',
    '20261216',
    r'\$466.369',
    r'\$25,564',
  ):
    assert value in text
  assert r'| amount | \$1,478.12 | 100.0% | \$1,178.12 | \$1,778.12 |' in text
  assert r'| 15 largest rises | 9.7% |' in text
  assert '| Neither year | 76 |' in text and '| At least one year | 78 |' in text
  assert r'| Frozen | mean earnings, all | \$4,983.53 | \$6,359.69 |' in text
  assert r'| Unequal | mean earnings, workers | \$6,644.71 | \$15,675.62 |' in text
  assert r'| Unequal | share with earnings | 0.750 | 0.500 | 0.500 | 0.500 |' in text
  assert text.count('| share at or above the ceiling, workers |') == 2
  assert r'| Frozen | \$1,376.16 | \$0.00 | \$1,376.16 |' in text
  assert r'| Unequal | \$2,854.28 | \$0.00 | \$2,854.28 |' in text
  assert r'| Change | \$1,478.12 | \$0.00 | \$1,478.12 |' in text
  assert 'typical earnings' in text


def test_report_qualifies_the_unequal_dollar_summaries(script, main_setup):
  script.main()
  text = script.OUTPUT.read_text()
  intro = text.split('| Part |')[0]
  assert '4,000 retained draws per model' in intro
  assert 'recorded seeds and draw pairing' in intro
  assert 'dollar averages, contrasts, component shares and empirical dispersion' in intro
  assert 'infinite posterior expectation' in intro and '*closed form*' in intro
  assert 'treated mean' in intro and 'both CPS earnings rows' in intro
  assert 'recorded bias' in intro
  assert 'gauge Monte Carlo error' not in text
  assert 'median of paired changes' not in text


def test_report_qualifies_the_frozen_dollar_predictions_and_sd(script, main_setup):
  script.main()
  intro = script.OUTPUT.read_text().split('## The split')[0]
  assert 'Under Frozen, predicted dollar earnings have a finite posterior mean' in intro
  assert 'an infinite posterior variance (*closed form*, Plan 10, D18)' in intro
  assert 'This holds for the treated mean and both CPS earnings rows.' in intro
  assert 'The recorded Frozen SD in `a5_both.md` describes the retained draws.' in intro
  assert 'It does not estimate a finite posterior SD.' in intro


def test_main_splits_only_the_equal_weight_change(script, main_setup):
  # With alternating ±$3,000, the two recorded Dirichlet seeds shift the averages
  # by −$0.118726 and +$1.945756. Both match the printed record at six digits.
  main_setup.spread = 3.0
  main_setup.means = {'two_part': 6.35981, 'two_part_het': 7.83586}
  script.main()
  text = script.OUTPUT.read_text()
  assert r'| Retained-draw average | \$6,359.69 | \$7,837.81 | \$1,478.12 |' in text
  assert r'| Posterior median | \$6,344.65 | \$7,826.61 | \$1,481.96 |' in text
  assert 'difference of the two medians' in text and 'separate comparison' in text
  assert r'printed bootstrap change minus the equal-weight change is \$2.07' in text
  assert 'rounding' in text
  assert r'| amount | \$1,476.05 | 100.0% |' in text
  assert r'| Total | \$1,476.05 | 100.0% |' in text
  assert r'| Change | \$1,476.05 |' in text


@pytest.fixture
def main_setup_with_wrong_mean(main_setup):
  main_setup.means = {'two_part': 6.3, 'two_part_het': 7.8}
  main_setup.outcomes = main_setup.outcomes.with_columns(pl.col('y').add(1))
  return main_setup


def test_main_writes_nothing_when_the_record_differs(script, main_setup_with_wrong_mean):
  with pytest.raises(AssertionError, match='6359.69') as exc:
    script.main()
  for number in ('6300', '7800', '7837.81', '5983.53', '4983.53'):
    assert number in str(exc.value)
  assert not script.OUTPUT.exists()


def test_prior_grant_blocks_a_second_load_without_a_result(script, main_setup_with_wrong_mean):
  setup = main_setup_with_wrong_mean
  with pytest.raises(AssertionError, match='failed to reproduce'):
    script.main()
  assert not script.OUTPUT.exists()
  calls = setup.calls.copy()
  before = setup.log.read_bytes()
  with pytest.raises(AssertionError, match='already granted'):
    script.main()
  assert setup.calls == calls
  assert setup.log.read_bytes() == before
  assert not script.OUTPUT.exists()


def test_main_distinguishes_a_different_purpose(script, main_setup):
  other = main_setup.row.replace(script.PURPOSE, script.PURPOSE + ' pilot')
  main_setup.log.write_text(nsw.LOG_HEADER + other + '\n')
  script.main()
  assert main_setup.log.read_text() == nsw.LOG_HEADER + other + '\n' + main_setup.row + '\n'
  assert sum(call[0] == 'load' for call in main_setup.calls) == 1


def test_main_checks_the_log_before_fitting(script, main_setup):
  main_setup.row += '\n' + main_setup.row
  with pytest.raises(AssertionError, match='ACCESS_LOG'):
    script.main()
  assert main_setup.calls == [('load', ('cps',), script.PURPOSE)]
  assert not script.OUTPUT.exists()


@pytest.mark.parametrize(
  ('fault', 'message'),
  [
    ('append', r'ACCESS_LOG\.md gained 2 rows'),
    ('head', r'ACCESS_LOG\.md changed during fitting'),
  ],
)
def test_main_rechecks_the_log_after_fitting(script, main_setup, monkeypatch, fault, message):
  fit = script.both._fit

  def change(model, *args):
    result = fit(model, *args)
    if model == 'two_part_het':
      log = main_setup.log
      if fault == 'append':
        with log.open('a') as handle:
          handle.write(main_setup.row + '\n')
      else:
        log.write_text(log.read_text().replace('abc1234', 'def5678'))
    return result

  monkeypatch.setattr(script.both, '_fit', change)
  with pytest.raises(AssertionError, match=message):
    script.main()
  assert not script.OUTPUT.exists()


def test_main_rejects_a_changed_parquet(script, main_setup, monkeypatch):
  fit = script.both._fit

  def change(*args):
    main_setup.region.write_bytes(b'changed')
    return fit(*args)

  monkeypatch.setattr(script.both, '_fit', change)
  with pytest.raises(AssertionError, match='region_cps.parquet'):
    script.main()
  assert not script.OUTPUT.exists()


@pytest.mark.parametrize('fault', ['frozen', 'unequal', 'split'])
def test_main_checks_each_draw_and_man(script, main_setup, monkeypatch, fault):
  name = 'split' if fault == 'split' else 'swap_cells'
  original = getattr(script.shift, name)
  key = {'frozen': (False,) * 3, 'unequal': (True,) * 3, 'split': 'variance'}[fault]

  def corrupt(*args):
    result = original(*args)
    # Averages still match. Endpoint error is smaller than the split's cent tolerance.
    delta = 0.00002 if fault == 'split' else 1e-8
    result[key][0, 0] += delta
    result[key][0, 1] -= delta
    return result

  monkeypatch.setattr(script.shift, name, corrupt)
  with pytest.raises(AssertionError, match='split' if fault == 'split' else 'endpoint'):
    script.main()
  assert not script.OUTPUT.exists()


def test_reading_text(script):
  text = script.reading(
    {'participation': 1.0, 'amount': 577.0, 'variance': 900.0},
    frozen_gap=1400.0,
    het_gap=2000.0,
    rise=1478.0,
  )
  assert 'the spread of earnings' in text and '60.9% of the change' in text
  assert 'further from' in text
  assert r'\$600' in text and r'\$878' in text
  text = script.reading(
    {'participation': 0.0, 'amount': 739.0, 'variance': 739.0},
    frozen_gap=-1400.0,
    het_gap=100.0,
    rise=1478.0,
  )
  assert 'No single part' in text and 'closer to' in text
  assert r'predictions change by \$1,500.00' in text and r'remainder of −\$22.00' in text
  assert 'observed CPS mean cancels' in text
  assert 'no independent confirmation' in text
  text = script.reading({'participation': 0.0, 'amount': 0.0, 'variance': 0.0}, 3.0, -3.0, rise=0.0)
  assert 'No single part' in text and 'equally far' in text and '%' not in text
  assert r'−\$6' in text and r'\$6' in text


@pytest.mark.parametrize(
  ('value', 'expected'),
  [
    (-0.0003, '0.0%'),
    (0.0003, '0.0%'),
    (-0.002, '-0.2%'),
    (None, 'undefined'),
    (0.49999, '<50.0%'),
    (0.5, '50.0%'),
    (0.50001, '>50.0%'),
  ],
)
def test_share_formats_zero_and_marks_the_half_boundary(script, value, expected):
  assert script._share(value) == expected


def test_reading_shows_a_share_just_above_half(script):
  text = script.reading(
    {'participation': 0.0, 'amount': 499.0, 'variance': 501.0}, 5.0, 6.0, rise=1000.0
  )
  assert 'the spread of earnings accounts for 50.1% of the change' in text


def test_reading_uses_the_endpoint_change_before_rounding(script):
  # Summing the parts gives 99.996, which would put variance just above half.
  parts = {'participation': 0.0, 'amount': 49.996, 'variance': 50.0}
  assert cause_reading(parts, rise=100.0) is None
  assert 'No single part' in script.reading(parts, 0.0, 0.0, rise=100.0)
  text = script.reading(parts, 0.0, 0.0, rise=99.996)
  assert 'the spread of earnings accounts for >50.0%' in text


def test_reading_gives_the_sd_beside_the_gaps(script):
  text = script.reading(
    {'participation': 0.0, 'amount': -13.0, 'variance': 25.0}, 165.0, 162.0, rise=12.0
  )
  gaps = text.split('\n\n')[0]
  assert 'closer to' in gaps
  assert r'bootstrap SD of \$466.369' in gaps and 'neither gap is exact' in gaps


def test_main_keeps_the_two_terms_separate(script, main_setup, monkeypatch):
  predictions = iter([5.35969, 5.95969])

  def different_cps_predictions(*args):
    rows = calibration(*args)
    rows[-1] = replace(rows[-1], predicted=next(predictions))
    return rows

  monkeypatch.setattr(script.shift, 'calibration', different_cps_predictions)
  script.main()
  text = script.OUTPUT.read_text()
  assert r'| Frozen | \$1,376.16 | \$1,000.00 | \$376.16 |' in text
  assert r'| Unequal | \$2,854.28 | \$1,878.12 | \$976.16 |' in text
  assert r'| Change | \$1,478.12 | \$878.12 | \$600.00 |' in text
  reading = text.split('## Reading')[1].split('## Checks')[0]
  assert r'predictions change by \$600.00' in reading and r'remainder of \$878.12' in reading
  assert 'two covariate distributions' in reading
  assert 'weighted aggregate alone cannot assess' in reading
  assert 'lack of overlap' in reading


def test_report_limits_in_sample_calibration_and_participation(script, main_setup):
  script.main()
  text = script.OUTPUT.read_text()
  calibration = text.split("## Each model beside the CPS men's earnings")[1].split('## Reading')[0]
  assert 'same CPS men used to fit' in calibration
  assert 'omit sampling variation in the observed' in calibration
  assert 'ceiling gap can reflect sampling variation' in calibration
  assert 'cannot establish misfit' in calibration
  reading = text.split('## Reading')[1].split('## Checks')[0]
  assert 'unmeasured confounding' in reading
  assert 'same participation likelihood and prior' in reading
  assert 'finite-run diagnostic' in reading
  assert 'should be near zero' not in reading
  assert 'gauges Monte Carlo error' not in reading


def test_x64_stops_before_the_load(script, main_setup, monkeypatch):
  monkeypatch.setattr(script, 'jax', SimpleNamespace(config=SimpleNamespace(jax_enable_x64=True)))
  with pytest.raises(AssertionError, match='jax_enable_x64'):
    script.main()
  assert not main_setup.calls and not script.OUTPUT.exists()


@pytest.mark.parametrize('rise', [0.0, 0.004, -0.004])
def test_zero_rise_and_treated_averages(script, rise):
  data = _region(script.both, 154)
  # The two equally sized groups have P(work) = 1/2 and 3/4, variance = 1 and 4.
  d = PartDraws(
    np.tile([0.0, np.log(3.0)], (8, 1)),
    np.tile([1.0, 2.0], (8, 1)),
    np.tile([0.0, np.log(2.0)], (8, 1)),
  )
  total = np.full((8, 154), rise)
  offset = np.full_like(total, 15.0)
  parts = {'participation': total, 'amount': offset, 'variance': -offset}
  with np.errstate(divide='raise', invalid='raise'):
    text = script._split_tables(
      data,
      dict.fromkeys(script.MODELS, d),
      parts,
      total,
      script.both.Settings(1, 2, 4),
      rise=rise,
    )
  assert text.count('undefined') == 5
  assert r'| amount | \$15.00 | undefined |' in text
  assert r'| variance | −\$15.00 | undefined |' in text
  assert r'| Total | \$0.00 | undefined |' in text
  for model in ('Frozen', 'Unequal'):
    assert f'| {model} | 0.625 | 2.000 | 2.500 |' in text


def test_main_suppresses_attribution_when_only_the_parts_round_to_a_cent(
  script, main_setup, monkeypatch
):
  # Endpoint change $0.004. A discrepancy of $0.003 is inside the addition tolerance.
  main_setup.means = {'two_part': 6.0, 'two_part_het': 6.000004}
  monkeypatch.setattr(script, 'RECORD', dict.fromkeys(script.MODELS, '6000'))

  def slightly_off(cells):
    parts = split(cells)
    parts['variance'] += 0.000003  # thousands
    return parts

  monkeypatch.setattr(script.shift, 'split', slightly_off)
  script.main()
  text = script.OUTPUT.read_text()
  assert text.count('undefined') == 5
  reading = text.split('## Reading')[1].split('## Checks')[0]
  assert 'rounds to zero' in reading and '%' not in reading
  assert 'accounts for' not in reading


def test_reading_of_a_fall_in_participation(script):
  text = script.reading(
    {'participation': -80.0, 'amount': -20.0, 'variance': 0.0}, 5.0, -65.0, rise=-100.0
  )
  assert 'who works' in text and '80.0% of the change' in text and 'further from' in text
  assert r'−\$70' in text and r'−\$30' in text


def test_cent_tolerance_and_invalid_bracket(script, main_setup, monkeypatch):
  script._check_cents('split', np.array([-0.01, 0.01]))
  with pytest.raises(AssertionError, match='split'):
    script._check_cents('split', np.array([0.0, -0.010001]))

  def nonfinite_prediction(*args):
    rows = calibration(*args)
    rows[-1] = replace(rows[-1], predicted=float('nan'))
    return rows

  monkeypatch.setattr(script.shift, 'calibration', nonfinite_prediction)
  with pytest.raises(AssertionError, match='bracket'):
    script.main()
  assert not script.OUTPUT.exists()


def test_report_cites_the_split():
  report = (ROOT / 'reports/nsw/REPORT.md').read_text()
  assert 'the cause was not examined' not in report
  assert '[`a5_shift.md`](results/a5_shift.md)' in report
  a5 = report.split('## Arm A5 under the Bayesian reporting rule', 1)[1].split('\n## ', 1)[0]
  assert '| Region | Quantity | Model | Average of retained draws |' in a5
  assert 'The change is the difference of the two posterior means.' not in a5
  assert 'The change is the difference between the two averages of retained draws.' in a5
  for name in ('reports/nsw/BRIEF.md', 'reports/nsw/REPORT.md'):
    text = (ROOT / name).read_text()
    assert 'implemented with Claude Code' in text
    assert 'The A5 shift analysis (plan 10) was implemented with OpenAI Codex.' in text
  log = (ROOT / 'reports/nsw/ACCESS_LOG.md').read_text()
  assert '| cps | post-G5 exploratory A5 shift on R | granted |' in log
