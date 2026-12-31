"""Plan 10 on R. Every outcome here is synthetic."""

import warnings
from dataclasses import astuple, replace

import numpy as np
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
  assert cause_reading({'participation': 0.0, 'amount': 0.4, 'variance': 0.6}) == 'variance'
  assert cause_reading({'participation': 0.0, 'amount': 0.5, 'variance': 0.5}) is None
  assert cause_reading({'participation': 0.0, 'amount': 0.0, 'variance': 0.0}) is None
  assert cause_reading({'participation': 0.0, 'amount': -0.2, 'variance': 1.2}) == 'variance'
  assert cause_reading({'participation': 0.0, 'amount': -0.8, 'variance': -0.2}) == 'amount'


def test_largest_men_share():
  assert largest_men_share(np.array([4.0, 3.0, 2.0, 1.0]), 1) == pytest.approx(0.4)
  assert largest_men_share(np.array([2.0, -1.0, 4.0, 1.0]), 2) == pytest.approx(1.0)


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
