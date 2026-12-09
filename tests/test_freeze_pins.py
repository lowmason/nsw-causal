"""Pins of the design freeze (`reports/nsw/DESIGN_FREEZE.md`, tag `nsw-design-freeze-v1`).

Each expected value is typed out from the freeze text, with its section in a comment. Nothing is
imported from a freeze-derived constant, so a change to the code that disagrees with the freeze
fails here instead of passing against itself. No data file is read and no outcome is loaded.
"""

import hashlib
import inspect
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import pytest

from nsw_causal.a5 import (
  A5_SWITCH_RULE,
  A5Fit,
  A5Priors,
  SwitchRule,
  fit_a5,
  predictive_check,
  two_part_priors,
)
from nsw_causal.calibrate import FALLBACK_ORDER
from nsw_causal.design import A5_PRIORS, CONFIG, Q2_DECISION, DesignConfig
from nsw_causal.trim import KEEPEVERY, NTREE


def test_config_matches_freeze():
  # Freeze §1: Q2 case `default` and the `DesignConfig` table.
  expected = {
    'phi_terms': (
      'age',
      'age2',
      'educ',
      'educ2',
      'black',
      'hisp',
      'married',
      'nodegree',
      're74',
      're75',
      're74_2',
      're75_2',
      'u74',
      'u75',
    ),
    'phi_d_terms': (
      'age',
      'age2',
      'educ',
      'educ2',
      'black',
      'hisp',
      'married',
      'nodegree',
      're74',
      're74_2',
      'u74',
    ),
    'bart_covariates': (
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
    ),
    'placebo_outcome': 're75',
    'placebo_bart_covariates': (
      'age',
      'educ',
      'black',
      'hisp',
      'married',
      'nodegree',
      're74',
      'u74',
    ),
    'a6_enabled': True,
    'scenario_g_enabled': True,
    'sensitivity_calibration_terms': ('re75', 're75_2', 'u75'),
  }
  assert Q2_DECISION == 'default'
  assert {field.name for field in fields(DesignConfig)} == set(expected)
  assert asdict(CONFIG) == expected


def test_a5_priors_match_freeze():
  # Freeze §3.1: set P1b, in $1,000s.
  expected = A5Priors(beta_scale=2.5, intercept_loc=13.65, intercept_scale=9.0, sigma_scale=10.0)
  assert A5_PRIORS == expected


def test_two_part_priors_match_freeze():
  # Freeze §3.4: the printed values of `two_part_priors(A5_PRIORS)`.
  expected = {
    'logit_intercept_loc': 0.0,
    'logit_intercept_scale': 2.5,
    'logit_beta_scale': 1.0,
    'amount_intercept_loc': 2.613739521630969,
    'amount_intercept_scale': 0.6593406593406593,
    'amount_beta_scale': 0.18315018315018314,
    'amount_sigma_scale': 0.7326007326007326,
  }
  actual = asdict(two_part_priors(A5_PRIORS))
  assert set(actual) == set(expected)
  for name, value in expected.items():
    assert actual[name] == pytest.approx(value, rel=0, abs=1e-12), name


def test_switch_rule_matches_freeze():
  # Freeze §3.3: the 0.9 level and the statistic, in the rule's default and in `A5_SWITCH_RULE`.
  expected = SwitchRule(level=0.9, statistic='share of zeros among near-treated comparison men')
  assert SwitchRule() == expected
  assert A5_SWITCH_RULE == expected


def test_fallback_order_matches_freeze():
  # Freeze §6.1: RE75 squared, RE74 squared, education squared, age squared.
  assert FALLBACK_ORDER == ('re75_2', 're74_2', 'educ2', 'age2')


def test_bart_constants_match_freeze():
  # Freeze §5.1: `ntree` and `keepevery` of every BART fit.
  assert NTREE == 50
  assert KEEPEVERY == 10


def test_fit_a5_defaults_match_freeze():
  # Freeze §3.2: `num_warmup`, `num_samples` and `num_chains` of `fit_a5`.
  parameters = inspect.signature(fit_a5).parameters
  assert parameters['num_warmup'].default == 1000
  assert parameters['num_samples'].default == 1000
  assert parameters['num_chains'].default == 4


def _tiny_fit() -> A5Fit:
  """A hand-made linear fit with 3 draws and 2 basis columns, so the call needs no sampler."""
  return A5Fit(
    control_mean_draws=np.zeros(3),
    idata=None,
    diagnostics={},
    coef_draws=np.zeros((3, 2)),
    sigma_draws=np.ones(3),
    mu_t_draws=np.zeros((3, 1)),
    seed=0,
  )


def test_predictive_check_requires_seed():
  # Freeze §6.2 pins 20261212 for the check, so the code has no default seed to fall back on.
  fit, phi_near, y_near = _tiny_fit(), np.ones((4, 2)), np.ones(4)
  with pytest.raises(TypeError, match='seed'):
    predictive_check(fit, phi_near, y_near)


def test_predictive_check_seed_is_keyword_only():
  # Three arguments come before the seed, so a bare number in fourth place hides a mix-up.
  fit, phi_near, y_near = _tiny_fit(), np.ones((4, 2)), np.ones(4)
  with pytest.raises(TypeError, match='positional'):
    predictive_check(fit, phi_near, y_near, 20261212)
  assert predictive_check(fit, phi_near, y_near, seed=20261212)['seed'] == 20261212


FROZEN_PROCESSED = {
  # Plan 7 Global Constraints R1: the eight files that exist at the plan's commit.
  'near_treated_cps.parquet': '6ca7ea4c22fcddd3c0ed93a3fa50eed499c2d316c9350fab2f82d666d6cdac12',
  'near_treated_psid.parquet': '9f6b685702b45204a6cde75b09262d22d1ed3dfc15f5a12f5faf5a588b73b42b',
  'region_cps.parquet': 'ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8',
  'region_dw_no74_cps.parquet': 'f1b9b9b23101a4cf098ec48ca6d115e6f54d9d8f2ce7e014f9a48cf6bec38e58',
  'region_lalonde_cps.parquet': '1db7de9ecd52c8963a84cfd1e00b87a83c2e4b77f30ed60348f1a8f53f095911',
  'region_placebo_cps.parquet': '481b4b574d786c77e30b35e164ee7a34abc208db02e7df64af1ddeb96044f2d1',
  'region_placebo_psid.parquet': 'dc2b6cc92aa8f7991317b02c4d8f9ca53ae33bfe60449d8a2fe1802de80270d2',
  'region_psid.parquet': 'cfb70c1b6f93af014ce5698d50413c26ffc8c69beda360761eeef00f58f086be',
}


def test_frozen_processed_digests_unchanged():
  folder = Path(__file__).resolve().parents[1] / 'data' / 'processed' / 'nsw'
  actual = {
    name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in FROZEN_PROCESSED
  }
  assert actual == FROZEN_PROCESSED
