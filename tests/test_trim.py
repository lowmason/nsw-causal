"""Tests for the trimming membership model, on synthetic frames only."""

from importlib.metadata import version
from types import SimpleNamespace

import jax
import numpy as np
import polars as pl
import pytest
from scipy.special import expit
from scipy.stats import norm, spearmanr

from nsw_causal import trim
from nsw_causal.basis import phi
from nsw_causal.design import PHI_TERMS
from nsw_causal.nsw import SAMPLE_DTYPE
from nsw_causal.trim import (
  BART_COVARIATES,
  MembershipFit,
  OverlapError,
  Region,
  fit_membership_bart,
  fit_membership_logistic,
  logistic_region,
  region_stability,
  retained_region,
)

# The placebo set of spec §7.2: re75 and u75 removed. It starts with age, as the fake needs.
PLACEBO_COVARIATES = ('age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 'u74')


def membership_frame(n: int = 2000, seed: int = 0) -> pl.DataFrame:
  """Synthetic rows in the shared schema, sorted by `sample, row`.

  P(s = 1) is a known probit in age and re74, kept in the extra column `truth`. NSW rows
  (s = 1) split into treated and control at random. Comparison rows are `cps` with a = 0.
  """
  rng = np.random.default_rng(seed)
  age = rng.integers(17, 56, n).astype(float)
  re74 = np.where(rng.random(n) < 0.4, 0.0, rng.gamma(2.0, 6000.0, n))
  re75 = np.where(rng.random(n) < 0.4, 0.0, rng.gamma(2.0, 6000.0, n))
  truth = norm.cdf(1.0 - 0.06 * (age - 17) - 0.12 * re74 / 1000)
  s = rng.binomial(1, truth)
  a = s * rng.binomial(1, 0.5, n)
  return (
    pl.DataFrame(
      {
        'sample': np.where(s == 0, 'cps', np.where(a == 1, 'treated', 'control')),
        's': s,
        'a': a,
        'age': age,
        'educ': rng.integers(3, 17, n).astype(float),
        'black': rng.binomial(1, 0.5, n),
        'hisp': rng.binomial(1, 0.1, n),
        'married': rng.binomial(1, 0.3, n),
        'nodegree': rng.binomial(1, 0.6, n),
        're74': re74,
        're75': re75,
        'truth': truth,
      }
    )
    .with_columns(
      pl.col('sample').cast(SAMPLE_DTYPE),
      pl.col('s', 'a', 'black', 'hisp', 'married', 'nodegree').cast(pl.Int8),
      pl.col('re74').eq(0).cast(pl.Int8).alias('u74'),
      pl.col('re75').eq(0).cast(pl.Int8).alias('u75'),
    )
    .with_columns(pl.int_range(pl.len(), dtype=pl.UInt32).over('sample').alias('row'))
    .sort('sample', 'row')
  )


@pytest.fixture(scope='module')
def real_fit():
  """One real bartz fit on 2,000 rows, with short chains to keep the file fast."""
  frame = membership_frame()
  return frame, fit_membership_bart(frame, BART_COVARIATES, seed=7, ndpost=200, nskip=200, chains=2)


@pytest.fixture
def fake_bart(monkeypatch):
  """Replace `mc_gbart` with a fake that records each call. Every draw is age / 100."""
  calls = []

  def fake(x_train, y_train, **kwargs):
    calls.append({'x_train': x_train, 'y_train': y_train, **kwargs})
    first = np.asarray(x_train, dtype=np.float32)[:, 0]
    draws = np.tile(first / 100, (kwargs['ndpost'], 1))
    return SimpleNamespace(prob_train=draws, prob_train_mean=draws.mean(axis=0))

  monkeypatch.setattr(trim, 'mc_gbart', fake)
  return calls


def test_fit_membership_bart_recovers_ordering(real_fit):
  frame, fit = real_fit
  # The frame is already sorted by sample, row, so mean lines up with truth.
  assert spearmanr(fit.mean, frame['truth'].to_numpy()).statistic > 0.8
  assert fit.draws.shape[1] == 2000


def test_fit_keeps_ndpost_draws_from_each_chain(real_fit):
  _, fit = real_fit
  assert fit.draws.shape == (200 * 2, 2000)
  assert fit.mean.shape == (2000,)
  np.testing.assert_allclose(fit.mean, fit.draws.mean(axis=0), rtol=1e-6)


def test_bart_covariates_are_the_ten_raw_covariates():
  assert BART_COVARIATES == (
    'age',
    'educ',
    'black',
    'hisp',
    'married',
    'nodegree',
    're74',
    're75',
    'u74',
    'u75',
  )


def test_fit_passes_s_named_covariates_and_sampler_settings(fake_bart):
  frame = membership_frame(n=300).sample(fraction=1.0, shuffle=True, seed=1)
  fit_membership_bart(frame, PLACEBO_COVARIATES, seed=11, ndpost=7, nskip=13, chains=3)
  (call,) = fake_bart
  ordered = frame.sort('sample', 'row')
  y = np.asarray(call['y_train'])
  assert y.dtype == np.float32
  np.testing.assert_array_equal(y, ordered['s'].to_numpy().astype(np.float32))
  x = np.asarray(call['x_train'], dtype=np.float32)
  assert x.shape == (300, len(PLACEBO_COVARIATES))
  np.testing.assert_array_equal(x, ordered.select(PLACEBO_COVARIATES).to_numpy().astype(np.float32))
  assert call['type'] == 'pbart'
  assert call['seed'] == 11
  assert call['nskip'] == 13
  assert call['mc_cores'] == 3
  assert call['ndpost'] == 7 * 3


def test_fit_defaults_keep_1000_draws_from_each_of_4_chains(fake_bart):
  fit = fit_membership_bart(membership_frame(n=50), BART_COVARIATES, seed=3)
  (call,) = fake_bart
  assert (call['ndpost'], call['nskip'], call['mc_cores']) == (4000, 1000, 4)
  assert fit.draws.shape == (4000, 50)


def test_fit_rows_follow_the_sorted_frame(fake_bart):
  frame = membership_frame(n=300)
  shuffled = frame.sample(fraction=1.0, shuffle=True, seed=2)
  fit = fit_membership_bart(shuffled, BART_COVARIATES, seed=0, ndpost=2, nskip=1, chains=1)
  assert fit.draws.shape == (2, 300)
  assert fit.rows.columns == ['sample', 'row']
  assert fit.rows.equals(frame.select('sample', 'row'))
  # The fake's draws are age / 100, so each mean must sit beside its own man's age.
  np.testing.assert_allclose(fit.mean, frame['age'].to_numpy() / 100, rtol=1e-6)


def test_fit_records_seed_and_sampler_settings(fake_bart):
  fit = fit_membership_bart(
    membership_frame(n=60), PLACEBO_COVARIATES, seed=20261205, ndpost=5, nskip=6, chains=2
  )
  (call,) = fake_bart
  assert fit.settings == {
    'library': f'bartz {version("bartz")}',
    'type': 'pbart',
    'covariates': PLACEBO_COVARIATES,
    'seed': 20261205,
    'ndpost': 5,
    'nskip': 6,
    'chains': 2,
    'ntree': call['ntree'],
    'keepevery': call['keepevery'],
  }
  assert (call['ntree'], call['keepevery']) == (50, 10)


@pytest.mark.parametrize(
  ('covariates', 'message'),
  [
    ('age', 'sequence of names'),
    (('age', 's'), r"\['s'\]"),
    (('a', 'age'), r"\['a'\]"),
  ],
)
def test_fit_rejects_a_string_the_response_or_the_arm_label(fake_bart, covariates, message):
  with pytest.raises(ValueError, match=message):
    fit_membership_bart(membership_frame(n=50), covariates, seed=0)
  assert not fake_bart


@pytest.mark.parametrize('kept', [0, 1])
def test_fit_needs_nsw_and_comparison_rows(fake_bart, kept):
  frame = membership_frame(n=100).filter(pl.col('s').eq(kept))
  with pytest.raises(ValueError, match='both'):
    fit_membership_bart(frame, BART_COVARIATES, seed=0)
  assert not fake_bart


def test_fit_leaves_x64_off(real_fit):
  assert not jax.config.jax_enable_x64


def hand_fit(draws: np.ndarray, samples: list[str], seed: int = 5) -> MembershipFit:
  """A MembershipFit built by hand: column j of `draws` belongs to man j."""
  draws = np.asarray(draws, dtype=float)
  rows = pl.DataFrame({'sample': samples, 'row': list(range(len(samples)))}).with_columns(
    pl.col('sample').cast(SAMPLE_DTYPE)
  )
  return MembershipFit(draws=draws, mean=draws.mean(axis=0), rows=rows, settings={'seed': seed})


def kept_flags(region: Region) -> list[bool]:
  return region.keep.sort('sample', 'row').get_column('kept').to_list()


def share_fit() -> MembershipFit:
  """Man 0 (NSW) has 60% of 10 draws at or above 0.9. Man 1 (NSW) has none. Men 2-3 are cps."""
  high = np.array([0.95] * 6 + [0.3] * 4)
  low = np.full(10, 0.4)
  cps_hi = np.full(10, 0.5)
  cps_lo = np.full(10, 0.1)
  draws = np.column_stack([high, low, cps_hi, cps_lo])
  return hand_fit(draws, ['treated', 'control', 'cps', 'cps'])


def test_trim_drops_by_posterior_share():
  fit = share_fit()
  # 60% of man 0's draws are >= c = 0.9.
  assert kept_flags(retained_region(fit, c=0.9, q=0.5))[0] is False
  assert kept_flags(retained_region(fit, c=0.9, q=0.7))[0] is True


def test_trim_counts_a_draw_exactly_at_c():
  # Every draw of man 0 equals c, so each counts toward the share: the share is 1 and he goes.
  at_c = np.full(10, 0.5)
  draws = np.column_stack([at_c, np.full(10, 0.4), np.full(10, 0.45), np.full(10, 0.1)])
  fit = hand_fit(draws, ['treated', 'control', 'cps', 'cps'])
  assert kept_flags(retained_region(fit, c=0.5, q=1.0))[:2] == [False, True]


def test_trim_drops_a_share_exactly_at_q():
  # Exactly half of man 0's draws are >= c, and q = 0.5, so he goes.
  half = np.array([0.95] * 5 + [0.3] * 5)
  draws = np.column_stack([half, np.full(10, 0.4), np.full(10, 0.5), np.full(10, 0.1)])
  fit = hand_fit(draws, ['treated', 'control', 'cps', 'cps'])
  assert kept_flags(retained_region(fit, c=0.9, q=0.5))[:2] == [False, True]


def test_trim_drops_comparison_below_min_retained():
  region = retained_region(share_fit(), c=0.9, q=0.5)
  # Man 0 is dropped, so the smallest retained NSW mean is 0.4: man 3 (0.1) goes, man 2 stays.
  assert kept_flags(region) == [False, True, True, False]
  reasons = region.keep.sort('sample', 'row').get_column('reason').to_list()
  assert reasons[0] != reasons[3]
  assert reasons[1] == reasons[2]
  assert (region.c, region.q, region.seed) == (0.9, 0.5, 5)
  assert region.keep.columns == ['sample', 'row', 'kept', 'reason']
  assert region.keep.schema['kept'] == pl.Boolean


def test_trim_raises_on_empty_region():
  fit = share_fit()
  # Every NSW man has all draws >= 0: 2 NSW and 2 comparison men, 2 dropped at step 2.
  with pytest.raises(
    OverlapError,
    match=r'no NSW man is retained \(NSW 2, comparison 2; step 2 dropped 2 NSW men, '
    r'step 3 dropped 0 comparison men; c=0\.0, q=0\.5\)',
  ):
    retained_region(fit, c=0.0, q=0.5)
  all_nsw_only = hand_fit(np.full((4, 2), 0.5), ['treated', 'control'])
  with pytest.raises(
    OverlapError,
    match=r'no comparison man is retained \(NSW 2, comparison 0; step 2 dropped 0 NSW men, '
    r'step 3 dropped 0 comparison men; c=0\.9, q=0\.5\)',
  ):
    retained_region(all_nsw_only, c=0.9, q=0.5)  # no comparison man to retain
  below = hand_fit(np.column_stack([np.full(4, 0.8), np.full(4, 0.1)]), ['treated', 'cps'])
  with pytest.raises(
    OverlapError,
    match=r'no comparison man is retained \(NSW 1, comparison 1; step 2 dropped 0 NSW men, '
    r'step 3 dropped 1 comparison men; c=0\.9, q=0\.5\)',
  ):
    retained_region(below, c=0.9, q=0.5)  # the only comparison man sits below the NSW minimum


def test_trim_blind_to_arm_labels():
  rng = np.random.default_rng(3)
  n = 60
  samples = ['treated'] * 10 + ['control'] * 10 + ['cps'] * 40
  fit = hand_fit(rng.uniform(0, 1, (30, n)), samples)
  base = retained_region(fit, c=0.8, q=0.5)
  # Permuting the arm among NSW rows changes `sample` labels only within the NSW men.
  perm = rng.permutation(20)
  relabeled = np.array(samples[:20])[perm].tolist() + samples[20:]
  other = retained_region(hand_fit(fit.draws, relabeled), c=0.8, q=0.5)
  assert kept_flags(other) == kept_flags(base)
  assert other.keep.get_column('reason').to_list() == base.keep.get_column('reason').to_list()


def test_region_stability_counts():
  fit = share_fit()
  a = retained_region(fit, c=0.9, q=0.5)
  b = retained_region(fit, c=0.9, q=0.7)
  assert region_stability(a, a) == 0
  assert region_stability(a, b) == 1
  assert region_stability(b, a) == 1


def test_region_stability_rejects_different_men():
  a = retained_region(share_fit(), c=0.9, q=0.5)
  other = hand_fit(np.full((3, 3), 0.5), ['treated', 'cps', 'cps'])
  with pytest.raises(ValueError, match='same men'):
    region_stability(a, retained_region(other, c=0.9, q=0.5))


def test_logistic_fit_matches_known_coefficients():
  rng = np.random.default_rng(11)
  n = 10_000
  # Binary terms keep the standard errors near 0.05, so a 0.1 tolerance is not a coin flip.
  frame = pl.DataFrame(
    {
      'black': rng.binomial(1, 0.5, n),
      'married': rng.binomial(1, 0.4, n),
      'nodegree': rng.binomial(1, 0.5, n),
    }
  )
  truth = np.array([-0.5, 0.8, -0.6, 0.4])
  x = np.column_stack([np.ones(n), frame.to_numpy()])
  frame = frame.with_columns(pl.Series('s', rng.binomial(1, expit(x @ truth)), dtype=pl.Int8))
  p = fit_membership_logistic(frame, ['black', 'married', 'nodegree'])
  assert p.shape == (n,)
  # The fitted logit is linear in the basis, so least squares on it returns the MLE coefficients.
  coef, *_ = np.linalg.lstsq(x, np.log(p / (1 - p)), rcond=None)
  np.testing.assert_allclose(coef, truth, atol=0.1)
  assert not jax.config.jax_enable_x64


def _dollar_scale_frame(rng, n):
  """CPS-like covariates in dollars: phi's squared terms reach the thousands."""
  age = rng.integers(16, 56, n).astype(float)
  educ = rng.integers(0, 19, n).astype(float)
  zero74 = rng.uniform(size=n) < 0.15
  zero75 = rng.uniform(size=n) < 0.15
  re74 = np.where(zero74, 0.0, np.minimum(rng.lognormal(np.log(12_000), 0.7, n), 35_000))
  re75 = np.where(zero75, 0.0, np.minimum(rng.lognormal(np.log(12_000), 0.7, n), 25_000))
  return pl.DataFrame(
    {
      'age': age,
      'educ': educ,
      'black': rng.binomial(1, 0.15, n),
      'hisp': rng.binomial(1, 0.07, n),
      'married': rng.binomial(1, 0.65, n),
      'nodegree': (educ < 12).astype(np.int64),
      're74': re74,
      're75': re75,
      'u74': zero74.astype(np.int64),
      'u75': zero75.astype(np.int64),
    }
  )


# Intercept, then PHI_TERMS order: membership falls with age, schooling and earnings.
DOLLAR_SCALE_GAMMA = np.array(
  [-1.0, -0.05, 0, -0.15, 0, 2.5, 1.0, -1.0, 0.5, -0.10, -0.10, 0, 0, 0.5, 0.5]
)


@pytest.mark.parametrize('seed', [1, 3, 4, 5, 6, 7])
def test_logistic_fit_converges_with_squared_dollar_terms(seed):
  # BFGS alone stops on "precision loss" here, short of its gradient tolerance, though it sits
  # at the optimum. The fit must finish the solve and return the MLE, not raise.
  rng = np.random.default_rng(seed)
  x = phi(_dollar_scale_frame(rng, 16_000), PHI_TERMS)
  s = rng.binomial(1, expit(x @ DOLLAR_SCALE_GAMMA))
  beta = trim.fit_logistic(x, s)
  p = expit(x @ beta)
  # The MLE's score is zero. Scaled by each column's total size, it is at rounding level.
  score = x.T @ (s - p)
  assert np.max(np.abs(score) / np.abs(x).sum(axis=0)) < 1e-10
  # One more Newton step moves no fitted log-odds by more than 1e-8.
  hessian = (x * (p * (1 - p))[:, None]).T @ x
  assert np.max(np.abs(x @ np.linalg.solve(hessian, score))) < 1e-8


def test_logistic_fit_raises_a_named_error_without_an_mle():
  # Perfect separation: the likelihood rises forever, so no finite MLE exists.
  x = np.column_stack([np.ones(200), np.linspace(-1.0, 1.0, 200)])
  s = (x[:, 1] > 0).astype(float)
  with pytest.raises(trim.LogisticConvergenceError):
    trim.fit_logistic(x, s)
  assert issubclass(trim.LogisticConvergenceError, RuntimeError)


def test_logistic_region_applies_the_same_rules():
  frame = pl.DataFrame(
    {'sample': ['treated', 'control', 'cps', 'cps'], 'row': [0, 0, 0, 1], 's': [1, 1, 0, 0]}
  ).with_columns(pl.col('sample').cast(SAMPLE_DTYPE), pl.col('s').cast(pl.Int8))
  p = np.array([0.95, 0.4, 0.5, 0.1])
  region = logistic_region(p, frame, c=0.9)
  assert kept_flags(region) == [False, True, True, False]  # sorted: treated, control, cps0, cps1
  assert region.c == 0.9
  with pytest.raises(OverlapError):
    logistic_region(np.array([0.95, 0.95, 0.5, 0.1]), frame, c=0.9)
