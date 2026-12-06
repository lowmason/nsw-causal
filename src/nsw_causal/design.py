"""Q2 branch config (spec §6.4 checkpoint, §7.2, §7.4, §9).

`Q2_DECISION` is copied by hand from Checkpoint L1's line in the audit; nothing parses it.
"""

from dataclasses import dataclass
from typing import Literal

from nsw_causal.a5 import A5Priors

Q2Case = Literal['default', 're75_post', 're74_post']

# Q2 decision (Lowell, 2026-12-6): default
Q2_DECISION: Q2Case = 'default'

PHI_TERMS: tuple[str, ...] = (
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
BART_COVARIATES: tuple[str, ...] = (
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
RE74_TERMS: tuple[str, ...] = ('re74', 're74_2', 'u74')
RE75_TERMS: tuple[str, ...] = ('re75', 're75_2', 'u75')


def _drop(terms: tuple[str, ...], dropped: tuple[str, ...]) -> tuple[str, ...]:
  return tuple(t for t in terms if t not in dropped)


@dataclass(frozen=True)
class DesignConfig:
  phi_terms: tuple[str, ...]
  phi_d_terms: tuple[str, ...] | None
  bart_covariates: tuple[str, ...]
  placebo_outcome: str | None
  placebo_bart_covariates: tuple[str, ...] | None
  a6_enabled: bool
  scenario_g_enabled: bool
  sensitivity_calibration_terms: tuple[str, ...]


def config_for(case: Q2Case) -> DesignConfig:
  """Return the design config for one Q2 case. `re74_post` keeps RE74 in phi (spec §6.4)."""
  no_re75 = _drop(PHI_TERMS, RE75_TERMS)
  bart_no_re75 = _drop(BART_COVARIATES, ('re75', 'u75'))
  if case == 'default':
    return DesignConfig(
      phi_terms=PHI_TERMS,
      phi_d_terms=no_re75,
      bart_covariates=BART_COVARIATES,
      placebo_outcome='re75',
      placebo_bart_covariates=bart_no_re75,
      a6_enabled=True,
      scenario_g_enabled=True,
      sensitivity_calibration_terms=RE75_TERMS,
    )
  if case == 're75_post':
    placebo_outcome = 're74'
    placebo_bart = _drop(BART_COVARIATES, ('re74', 're75', 'u74', 'u75'))
  elif case == 're74_post':
    placebo_outcome = None
    placebo_bart = None
  else:
    raise ValueError(f'unknown Q2 case: {case!r}')
  return DesignConfig(
    phi_terms=no_re75,
    phi_d_terms=None,
    bart_covariates=bart_no_re75,
    placebo_outcome=placebo_outcome,
    placebo_bart_covariates=placebo_bart,
    a6_enabled=False,
    scenario_g_enabled=False,
    sensitivity_calibration_terms=RE74_TERMS,
  )


CONFIG = config_for(Q2_DECISION)

# A5 priors (Lowell, Checkpoint L2, 2026-12-06): memo section 4, set P1b, in $1,000s.
A5_PRIORS = A5Priors(beta_scale=2.5, intercept_loc=13.65, intercept_scale=9.0, sigma_scale=10.0)
