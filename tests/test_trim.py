"""Tests for the trimming membership model, on synthetic frames only."""

from importlib.metadata import version
from types import SimpleNamespace

import jax
import numpy as np
import polars as pl
import pytest
from scipy.stats import norm, spearmanr

from nsw_causal import trim
from nsw_causal.nsw import SAMPLE_DTYPE
from nsw_causal.trim import BART_COVARIATES, fit_membership_bart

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
