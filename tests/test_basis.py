"""Tests for the Q2 branch config and the basis builder, on synthetic frames only."""

import numpy as np
import polars as pl
import pytest

from nsw_causal.basis import phi
from nsw_causal.design import Q2_DECISION, config_for

ALL_TERMS = (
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
)
RE75_TERMS = ('re75', 're75_2', 'u75')
RE74_TERMS = ('re74', 're74_2', 'u74')
BART_TEN = (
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


def without(terms: tuple[str, ...], drop: tuple[str, ...]) -> tuple[str, ...]:
  return tuple(t for t in terms if t not in drop)


def synthetic_frame() -> pl.DataFrame:
  return pl.DataFrame(
    {
      'age': [25.0, 30.0, 41.0],
      'educ': [10.0, 12.0, 8.0],
      'black': [1, 0, 1],
      'hisp': [0, 0, 1],
      'married': [0, 1, 0],
      'nodegree': [1, 0, 1],
      're74': [2000.0, 0.0, 5000.0],
      're75': [0.0, 3000.0, 1000.0],
      'u74': [0, 1, 0],
      'u75': [1, 0, 0],
    }
  )


def test_phi_shape_and_intercept():
  x = phi(synthetic_frame(), ALL_TERMS)
  assert x.shape == (3, 1 + len(ALL_TERMS))
  assert x.dtype == np.float64
  assert np.all(x[:, 0] == 1.0)
  assert np.all(phi(synthetic_frame(), ('age',))[:, 1] == [25.0, 30.0, 41.0])


def test_phi_earnings_in_thousands():
  x = phi(synthetic_frame(), ('re74', 're74_2', 'age2', 'u74'))
  assert x[0, 1] == 2.0
  assert x[0, 2] == 4.0
  assert x[2, 2] == 25.0
  assert x[0, 3] == 625.0
  assert x[1, 4] == 1.0


def test_config_cases_match_table():
  default = config_for('default')
  assert default.phi_terms == ALL_TERMS
  assert default.phi_d_terms == without(ALL_TERMS, RE75_TERMS)
  assert default.bart_covariates == BART_TEN
  assert default.placebo_outcome == 're75'
  assert default.placebo_bart_covariates == without(BART_TEN, ('re75', 'u75'))
  assert default.a6_enabled is True
  assert default.scenario_g_enabled is True
  assert default.sensitivity_calibration_terms == RE75_TERMS

  for case in ('re75_post', 're74_post'):
    cfg = config_for(case)
    assert cfg.phi_terms == without(ALL_TERMS, RE75_TERMS)
    assert cfg.phi_d_terms is None
    assert cfg.bart_covariates == without(BART_TEN, ('re75', 'u75'))
    assert cfg.a6_enabled is False
    assert cfg.scenario_g_enabled is False
    assert cfg.sensitivity_calibration_terms == RE74_TERMS

  re75_post = config_for('re75_post')
  assert re75_post.placebo_outcome == 're74'
  assert re75_post.placebo_bart_covariates == without(BART_TEN, ('re74', 're75', 'u74', 'u75'))
  re74_post = config_for('re74_post')
  assert re74_post.placebo_outcome is None
  assert re74_post.placebo_bart_covariates is None
  assert 're74' in re74_post.phi_terms


def test_config_default_phi_d_excludes_re75():
  cfg = config_for('default')
  assert cfg.phi_d_terms is not None
  assert not set(RE75_TERMS) & set(cfg.phi_d_terms)
  assert Q2_DECISION == 'default'


def test_phi_with_no_terms_is_the_intercept_only():
  x = phi(synthetic_frame(), [])
  assert x.shape == (3, 1)
  assert np.all(x == 1.0)


def test_config_for_rejects_an_unknown_case():
  with pytest.raises(ValueError, match="unknown Q2 case: 'nope'"):
    config_for('nope')  # type: ignore[arg-type]
