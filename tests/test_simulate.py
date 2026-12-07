"""Tests for the simulator and harness, on synthetic covariate frames only (no outcomes read).

The memo's coefficients are typed again here, not imported, so a typo in the module fails a test.
"""

import importlib.util
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.special import expit
from scipy.stats import norm

import nsw_causal.simrun as simrun
import nsw_causal.simulate as simulate
from nsw_causal.arms import ArmFit, a2_odds, a6_cdid, att, att_a6
from nsw_causal.basis import phi
from nsw_causal.calibrate import CalibrationError
from nsw_causal.design import CONFIG, PHI_TERMS
from nsw_causal.nsw import SAMPLE_DTYPE
from nsw_causal.simrun import (
  A5Settings,
  analyst_frame,
  interval_check,
  run_scenario,
  summarize,
  summarize_interval_check,
  write_run,
)
from nsw_causal.simulate import SCENARIOS, SimData, memo_checks, solve_intercept, tau
from nsw_causal.trim import fit_logistic

SEED = 20261206
SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
CORE = ('a', 'b', 'c', 'e')

# Memo, scenario (a): intercept first, then PHI_TERMS order. Earnings in $1,000s.
MEMO_BETA = np.array(
  [1.0, 0.15, -0.002, 0.25, 0.0, -1.0, -0.5, 1.0, -0.5, 0.30, 0.50, 0.0, 0.0, 0.0, 0.0]
)
MEMO_GAMMA_NO_INTERCEPT = np.array(
  [-0.05, 0.0, -0.15, 0.0, 2.5, 1.0, -1.0, 0.5, -0.10, -0.10, 0.0, 0.0, 0.5, 0.5]
)
# Memo, scenario (b): psi = (1, age, educ, black, hisp, married, nodegree, sqrt RE74, sqrt RE75,
# u74, u75), earnings in $1,000s.
MEMO_THETA = np.array([-0.3, 0.01, 0.05, -0.2, 0.0, 0.2, -0.1, 0.10, 0.20, -0.2, -0.3])
MEMO_OMEGA = np.array([0.5, 0.01, 0.04, -0.1, -0.05, 0.1, -0.05, 0.10, 0.20, 0.0, 0.0])


def synthetic_covariates(n: int, seed: int = 7) -> pl.DataFrame:
  """A loader-schema frame: about 15% NSW-like rows, the rest CPS-like. Earnings in dollars.

  `sample`, `s`, `a` and `row` are filled as the loader fills them. The simulator must ignore them.
  """
  rng = np.random.default_rng(seed)
  nsw = rng.uniform(size=n) < 0.15
  age = np.where(nsw, rng.integers(17, 41, n), rng.integers(16, 56, n)).astype(float)
  educ = np.where(nsw, rng.integers(5, 13, n), rng.integers(0, 19, n)).astype(float)
  zero74 = rng.uniform(size=n) < np.where(nsw, 0.7, 0.12)
  zero75 = rng.uniform(size=n) < np.where(nsw, 0.6, 0.10)
  earn74 = np.where(nsw, rng.lognormal(np.log(4000), 0.8, n), rng.lognormal(np.log(14_000), 0.6, n))
  earn75 = np.where(nsw, rng.lognormal(np.log(3000), 0.8, n), rng.lognormal(np.log(13_600), 0.6, n))
  re74 = np.where(zero74, 0.0, np.minimum(earn74, 25_862.0))
  re75 = np.where(zero75, 0.0, np.minimum(earn75, 25_244.0))
  sample = np.where(nsw, 'treated', 'cps')
  return pl.DataFrame(
    {
      'sample': sample,
      's': nsw.astype(np.int8),
      'a': nsw.astype(np.int8),
      'age': age,
      'educ': educ,
      'black': (rng.uniform(size=n) < np.where(nsw, 0.8, 0.07)).astype(np.int8),
      'hisp': (rng.uniform(size=n) < np.where(nsw, 0.1, 0.07)).astype(np.int8),
      'married': (rng.uniform(size=n) < np.where(nsw, 0.15, 0.7)).astype(np.int8),
      'nodegree': (educ < 12).astype(np.int8),
      're74': re74,
      're75': re75,
      'u74': zero74.astype(np.int8),
      'u75': zero75.astype(np.int8),
      'row': np.arange(n, dtype=np.uint32),
    }
  ).with_columns(pl.col('sample').cast(SAMPLE_DTYPE))


@pytest.fixture(scope='module')
def frame3000() -> pl.DataFrame:
  return synthetic_covariates(3000)


def _rng(seed: int) -> np.random.Generator:
  return np.random.default_rng(seed)


def _phi(frame: pl.DataFrame) -> np.ndarray:
  return phi(frame, PHI_TERMS)


# --- Scenario draws -------------------------------------------------------------------------


def test_intercept_rule_solves_445():
  eta = _rng(1).normal(0.0, 2.0, 5000)
  alpha = solve_intercept(eta)
  assert expit(alpha + eta).sum() == pytest.approx(445.0, abs=1e-6)
  # The sum rises with alpha, so shifting every index by c shifts the root by -c.
  assert solve_intercept(eta + 1.5) == pytest.approx(alpha - 1.5, abs=1e-8)


@pytest.mark.parametrize('name', CORE)
def test_member_count_near_445(frame3000, name):
  counts = [int(SCENARIOS[name].draw(frame3000, _rng(seed)).s.sum()) for seed in range(50)]
  assert abs(np.mean(counts) - 445) < 30
  assert len(set(counts)) > 1  # membership is drawn, not fixed


def test_att_differs_from_pooled_ate(frame3000):
  data = SCENARIOS['a'].draw(frame3000, _rng(3))
  s = data.s
  effect = data.y1 - data.y0
  assert data.truth['att'] == pytest.approx(effect[s].mean())
  assert data.truth['ate_pooled'] == pytest.approx(effect.mean())
  assert data.truth['control_mean'] == pytest.approx(data.y0[s].mean())
  # Members are mostly Black men without a degree and low RE74, so their effect is larger.
  assert data.truth['att'] - data.truth['ate_pooled'] > 0.5


@pytest.mark.parametrize('name', CORE)
def test_effect_is_tau_in_every_scenario(frame3000, name):
  data = SCENARIOS[name].draw(frame3000, _rng(4))
  x = frame3000.select(pl.col('nodegree', 'black', 're74').cast(pl.Float64)).to_numpy()
  expected = 1.0 + 1.0 * x[:, 0] + 0.5 * x[:, 1] - 0.03 * x[:, 2] / 1000.0
  np.testing.assert_allclose(data.y1 - data.y0, expected, atol=1e-12)
  np.testing.assert_allclose(tau(frame3000), expected, atol=1e-12)
  assert data.y_obs_c.shape == ((~data.s).sum(),)
  np.testing.assert_array_equal(data.y_obs_c, data.y0[~data.s])  # no ceiling in (a)-(e)
  assert data.re75_obs is None
  assert set(data.truth) == {'att', 'ate_pooled', 'control_mean'}


def test_simulation_ignores_loader_membership_columns(frame3000):
  scrambled = frame3000.with_columns(
    pl.col('s').reverse(),
    pl.col('a').reverse(),
    pl.col('sample').reverse(),
    pl.col('row').reverse(),
  )
  for name in CORE:
    one = SCENARIOS[name].draw(frame3000, _rng(5))
    two = SCENARIOS[name].draw(scrambled, _rng(5))
    np.testing.assert_array_equal(one.s, two.s)
    np.testing.assert_array_equal(one.y0, two.y0)


def _pooled_draws(frame: pl.DataFrame, name: str, n_draws: int):
  draws = [SCENARIOS[name].draw(frame, _rng(100 + k)) for k in range(n_draws)]
  return np.concatenate([d.s for d in draws]), np.concatenate([d.y0 for d in draws])


def test_scenario_a_outcome_and_membership_match_memo(frame3000):
  x = _phi(frame3000)
  s, y0 = _pooled_draws(frame3000, 'a', 20)
  xs = np.tile(x, (20, 1))
  residual = y0 - xs @ MEMO_BETA
  assert abs(residual.mean()) < 0.05
  assert residual.std() == pytest.approx(5.0, abs=0.05)
  coef = fit_logistic(xs, s)
  # The binary terms and the earnings slopes are well identified at this size.
  for index, value in [(5, 2.5), (6, 1.0), (7, -1.0), (8, 0.5), (13, 0.5), (14, 0.5)]:
    assert coef[index] == pytest.approx(value, abs=0.25)
  for index in (9, 10):  # re74, re75: -0.10 per $1,000
    assert coef[index] == pytest.approx(-0.10, abs=0.05)


def test_scenario_c_membership_adds_the_two_interactions(frame3000):
  s, _ = _pooled_draws(frame3000, 'c', 20)
  f = frame3000.select(pl.col('age', 'black', 're74', 'u75').cast(pl.Float64)).to_numpy()
  extra = np.column_stack([f[:, 1] * f[:, 2] / 1000.0, f[:, 0] * f[:, 3]])
  xs = np.tile(np.column_stack([_phi(frame3000), extra]), (20, 1))
  coef = fit_logistic(xs, s)
  assert coef[-2] == pytest.approx(0.10, abs=0.05)  # black x RE74, $1,000s
  assert coef[-1] == pytest.approx(-0.05, abs=0.025)  # age x u75
  assert coef[14] == pytest.approx(0.5 + 25 * 0.05, abs=0.5)  # u75 absorbs +25 x 0.05


def test_scenario_b_hurdle_matches_memo(frame3000):
  f = frame3000.select(
    pl.lit(1.0),
    pl.col('age', 'educ', 'black', 'hisp', 'married', 'nodegree').cast(pl.Float64),
    pl.col('re74').truediv(1000.0).sqrt(),
    pl.col('re75').truediv(1000.0).sqrt(),
    pl.col('u74', 'u75').cast(pl.Float64),
  ).to_numpy()
  n_draws = 20
  _, y0 = _pooled_draws(frame3000, 'b', n_draws)
  psi = np.tile(f, (n_draws, 1))
  assert np.all(y0 >= 0.0)
  zero = y0 == 0.0
  assert zero.mean() == pytest.approx(np.mean(1.0 - norm.cdf(psi @ MEMO_THETA)), abs=0.01)
  log_residual = np.log(y0[~zero]) - psi[~zero] @ MEMO_OMEGA
  assert abs(log_residual.mean()) < 0.02
  assert log_residual.std() == pytest.approx(0.8, abs=0.02)


def test_scenario_e_members_have_higher_untreated_residuals(frame3000):
  s, y0 = _pooled_draws(frame3000, 'e', 20)
  residual = y0 - np.tile(_phi(frame3000), (20, 1)) @ MEMO_BETA
  assert residual.std() == pytest.approx(np.sqrt(5.0**2 + 2.0**2), abs=0.06)
  # U raises both membership and Y(0), so members' residuals sit above comparison men's. The
  # expected gap follows from the memo's form: 2.0 x (E[U | S = 1] - E[U | S = 0]), with
  # logit P(S = 1 | X, U) = alpha + gamma'phi + 1.0 U, weighting each man by p or 1 - p.
  eta = _phi(frame3000)[:, 1:] @ MEMO_GAMMA_NO_INTERCEPT
  rng = _rng(500)
  expected = []
  for _ in range(20):
    u = rng.standard_normal(eta.size)
    p = expit(solve_intercept(eta + 1.0 * u) + eta + 1.0 * u)
    expected.append(2.0 * (p @ u / p.sum() - (1 - p) @ u / (1 - p).sum()))
  gap = residual[s].mean() - residual[~s].mean()
  # About 0.81 expected and 0.74 drawn. The drawn gap's SE is near 0.062, so 0.25 is 4 SEs. A
  # membership strength of 1.5 gives a gap near 1.19, and 0.5 a gap near 0.33.
  assert abs(gap - np.mean(expected)) < 0.25
  # In (a) there is no gap.
  s_a, y0_a = _pooled_draws(frame3000, 'a', 20)
  residual_a = y0_a - np.tile(_phi(frame3000), (20, 1)) @ MEMO_BETA
  assert abs(residual_a[s_a].mean() - residual_a[~s_a].mean()) < 0.2


def test_scenario_e_solves_alpha_after_the_latent_draw(frame3000):
  counts = [int(SCENARIOS['e'].draw(frame3000, _rng(k)).s.sum()) for k in range(30)]
  assert abs(np.mean(counts) - 445) < 15


# --- Harness ------------------------------------------------------------------------------


def test_scenario_a_arms_unbiased(frame3000):
  df = run_scenario('a', frame3000, 200, SEED, ['A1', 'A2', 'A3', 'A4'])
  summary = summarize(df)
  assert summary.get_column('n_failed').sum() == 0
  for row in summary.iter_rows(named=True):
    assert abs(row['bias']) < 3 * row['mc_se_bias'], row['arm']


def test_scenario_e_biases_all_arms(frame3000):
  df = run_scenario('e', frame3000, 100, SEED, ['A1', 'A2', 'A3', 'A4'])
  for row in summarize(df).iter_rows(named=True):
    # Comparison men have lower U given X, so the control mean is too low and the ATT too high.
    assert row['bias'] > 3 * row['mc_se_bias'], row['arm']


def test_run_scenario_deterministic(frame3000):
  arms = ['A0', 'A1', 'A2', 'A3', 'A4']
  one = run_scenario('c', frame3000, 4, SEED, arms)
  two = run_scenario('c', frame3000, 4, SEED, arms)
  other = run_scenario('c', frame3000, 4, SEED + 1, arms)
  assert one.equals(two)
  assert not one.get_column('estimate').equals(other.get_column('estimate'))
  assert one.height == 4 * len(arms)
  assert one.select('arm', 'rep').equals(one.select('arm', 'rep').sort('arm', 'rep'))
  assert set(one.get_column('scenario')) == {'c'}
  expected = {
    'scenario',
    'rep',
    'arm',
    'estimate',
    'se',
    'truth_att',
    'covered',
    'dropped',
    'error',
  }
  assert expected <= set(one.columns)
  ok = one.filter(pl.col('error').is_null())
  half_width = ok.get_column('se') * norm.ppf(0.975)
  inside = (ok.get_column('estimate') - ok.get_column('truth_att')).abs() <= half_width
  assert inside.equals(ok.get_column('covered').alias(inside.name))


def test_rep_data_independent_of_arms_and_n_rep(frame3000):
  short = run_scenario('a', frame3000, 3, SEED, ['A0', 'A1'])
  long = run_scenario('a', frame3000, 5, SEED, ['A1', 'A3'])
  a1_short = short.filter(pl.col('arm').eq('A1'))
  a1_long = long.filter(pl.col('arm').eq('A1') & pl.col('rep').lt(3))
  assert a1_short.equals(a1_long)


def test_summary_sorted_by_arm():
  df = pl.DataFrame(
    {
      'scenario': ['a'] * 6,
      'rep': [0, 1, 2, 0, 1, 2],
      'arm': ['A3', 'A3', 'A3', 'A0', 'A0', 'A0'],
      'estimate': [2.0, 3.0, 4.0, 1.0, None, 3.0],
      'se': [1.0, 1.0, 1.0, 0.5, None, 0.5],
      'truth_att': [2.5, 2.5, 2.5, 2.0, 2.0, 2.0],
      'covered': [True, True, False, False, None, True],
      'dropped': ['', 're75_2', '', None, None, None],
      'error': [None, None, None, None, 'CalibrationError: none', None],
    }
  )
  out = summarize(df)
  assert out.get_column('arm').to_list() == ['A0', 'A3']
  a0, a3 = out.row(0, named=True), out.row(1, named=True)
  assert (a0['n_reps'], a0['n_failed']) == (3, 1)
  assert a0['bias'] == pytest.approx(0.0)  # errors -1 and +1; the failed rep is left out
  assert a0['mc_se_bias'] == pytest.approx(np.std([-1.0, 1.0], ddof=1) / np.sqrt(2))
  assert a0['coverage'] == pytest.approx(0.5)
  assert a0['mc_se_coverage'] == pytest.approx(np.sqrt(0.25 / 2))
  assert a3['bias'] == pytest.approx(0.5)  # errors -0.5, 0.5, 1.5
  assert a3['sd'] == pytest.approx(1.0)
  assert a3['mean_se'] == pytest.approx(1.0)
  assert a3['coverage'] == pytest.approx(2 / 3)
  assert a3['n_dropped'] == 1


def test_harness_records_a3_drops(frame3000, monkeypatch):
  real = simrun.a3_calibration

  def dropping(frame_t, frame_c, y_c, terms):
    fit = real(frame_t, frame_c, y_c, terms)
    return ArmFit('A3', fit.control_mean, fit.weights, fit.se_if, {'dropped': ['re75_2', 're74_2']})

  monkeypatch.setattr(simrun, 'a3_calibration', dropping)
  df = run_scenario('a', frame3000, 2, SEED, ['A2', 'A3'])
  assert df.filter(pl.col('arm').eq('A3')).get_column('dropped').to_list() == ['re75_2,re74_2'] * 2
  assert df.filter(pl.col('arm').eq('A2')).get_column('dropped').null_count() == 2


def test_harness_records_an_arm_failure_and_continues(frame3000, monkeypatch):
  def failing(*args, **kwargs):
    raise CalibrationError('no calibration weights after dropping everything')

  monkeypatch.setattr(simrun, 'a3_calibration', failing)
  df = run_scenario('a', frame3000, 2, SEED, ['A1', 'A3'])
  a3 = df.filter(pl.col('arm').eq('A3'))
  assert a3.get_column('estimate').null_count() == 2
  assert all(e.startswith('CalibrationError') for e in a3.get_column('error'))
  assert df.filter(pl.col('arm').eq('A1')).get_column('error').null_count() == 2
  summary = summarize(df)
  assert summary.filter(pl.col('arm').eq('A3')).get_column('n_failed').item() == 2


def test_unknown_scenario_or_arm_raises(frame3000):
  with pytest.raises(KeyError, match='scenario'):
    run_scenario('z', frame3000, 1, SEED, ['A0'])
  with pytest.raises(KeyError, match='arm'):
    run_scenario('a', frame3000, 1, SEED, ['A9'])


def test_analyst_frame_rebuilds_re75_from_a_shock(frame3000):
  n = frame3000.height
  shocked = frame3000.get_column('re75').to_numpy() - 2000.0
  data = SimData(
    s=np.zeros(n, dtype=bool),
    y0=np.zeros(n),
    y1=np.zeros(n),
    y_obs_c=np.zeros(n),
    re75_obs=shocked,
    truth={'att': 0.0, 'ate_pooled': 0.0, 'control_mean': 0.0},
  )
  seen = analyst_frame(frame3000, data)
  re75 = seen.get_column('re75').to_numpy()
  np.testing.assert_allclose(re75, np.maximum(shocked, 0.0))
  np.testing.assert_array_equal(seen.get_column('u75').to_numpy(), (re75 == 0).astype(int))
  assert seen.get_column('u75').sum() > frame3000.get_column('u75').sum()
  assert seen.drop('re75', 'u75').equals(frame3000.select(seen.drop('re75', 'u75').columns))
  # Without a shock the analyst sees the covariates unchanged.
  plain = SCENARIOS['a'].draw(frame3000, _rng(0))
  assert analyst_frame(frame3000, plain).equals(frame3000.select(simrun.COVARIATES))


def test_a5_interval_comes_from_paired_att_draws(monkeypatch):
  """A5's ATT draws pair the members' outcomes and their model means under one set of Dirichlet
  weights, so the members' covariate variation cancels within each draw, as it does in the error
  against the ATT. `att`'s s_t^2 / n_t on top of the control-mean spread would count it twice."""
  frame = synthetic_covariates(1200, seed=11)
  captured = {}
  real_control_mean = simrun.a5_control_mean

  def spy_control_mean(fit, n_t, seed):
    draws = real_control_mean(fit, n_t, seed)
    captured.update(draws=draws, fit=fit, n_t=n_t, seed=seed)
    return draws

  monkeypatch.setattr(simrun, 'a5_control_mean', spy_control_mean)
  settings = A5Settings(num_warmup=100, num_samples=100, num_chains=1)
  df = run_scenario('a', frame, 1, SEED, ['A0', 'A5'], a5_settings=settings)
  a5 = df.filter(pl.col('arm').eq('A5')).row(0, named=True)
  _, replicate = simrun.draw_replicate('a', frame, np.random.SeedSequence(SEED).spawn(1)[0])
  y_t, draws, fit = replicate.y_t, captured['draws'], captured['fit']
  assert captured['n_t'] == y_t.size
  assert draws.shape == (100,)
  # The weights `a5_control_mean` used, regenerated from its seed.
  weights = np.random.default_rng(captured['seed']).dirichlet(np.ones(y_t.size), size=draws.size)
  np.testing.assert_allclose(np.einsum('dn,dn->d', weights, fit.mu_t_draws), draws)
  att_draws = weights @ y_t - draws
  assert a5['estimate'] == pytest.approx(y_t.mean() - draws.mean())
  assert a5['se'] == pytest.approx(att_draws.std(ddof=1))
  assert a5['se'] < np.sqrt(y_t.var(ddof=1) / y_t.size + draws.var(ddof=1))
  # The Bayesian-bootstrap draws, not the equal-weight posterior draws, give the spread.
  assert draws.std(ddof=1) != pytest.approx(fit.control_mean_draws.std(ddof=1))
  assert a5['max_rhat'] is not None and a5['n_divergences'] is not None
  assert df.filter(pl.col('arm').eq('A0')).get_column('max_rhat').null_count() == 1


def test_a5b_runs_the_two_part_model_paired_with_a5(monkeypatch, tmp_path):
  """A5B is A5 with the two-part model: same sampler settings, same fit and bootstrap seeds."""
  frame = synthetic_covariates(1200, seed=11)
  calls = []
  real_fit = simrun.fit_a5

  def spy_fit(*args, **kwargs):
    calls.append(kwargs)
    return real_fit(*args, **kwargs)

  monkeypatch.setattr(simrun, 'fit_a5', spy_fit)
  settings = A5Settings(num_warmup=100, num_samples=100, num_chains=1)
  df = run_scenario('b', frame, 1, SEED, ['A5', 'A5B'], a5_settings=settings)
  assert [call['model'] for call in calls] == ['linear', 'two_part']
  assert calls[0]['seed'] == calls[1]['seed']
  for key in ('num_warmup', 'num_samples', 'num_chains'):
    assert calls[0][key] == calls[1][key] == getattr(settings, key)
  assert df.get_column('arm').to_list() == ['A5', 'A5B']
  a5b = df.filter(pl.col('arm').eq('A5B')).row(0, named=True)
  assert a5b['error'] is None
  assert np.isfinite(a5b['estimate']) and a5b['se'] > 0.0
  assert a5b['max_rhat'] is not None and a5b['n_divergences'] is not None
  # Both arms reach the A5 diagnostics table of the written run.
  out = tmp_path / 'a5b'
  write_run(out, df, simrun.provenance(['x'], seed=SEED, workers=1), title='A5B test')
  section = out.with_suffix('.md').read_text().split('## A5 sampler diagnostics')[1]
  assert '| b | A5 |' in section and '| b | A5B |' in section


def test_interval_check_pairs_bootstrap_with_in_loop(frame3000):
  out = interval_check(frame3000, 2, 6, SEED)
  in_loop = run_scenario('a', frame3000, 2, SEED, ['A2', 'A3'])
  assert out.get_column('arm').to_list() == ['A2', 'A2', 'A3', 'A3']
  key = ['arm', 'rep', 'estimate', 'se', 'truth_att', 'covered']
  assert out.select(key).equals(in_loop.select(key))
  assert (out.get_column('boot_lo') <= out.get_column('boot_hi')).all()
  assert out.get_column('n_boot').to_list() == [6] * 4
  expected = (out.get_column('boot_lo') <= out.get_column('truth_att')) & (
    out.get_column('truth_att') <= out.get_column('boot_hi')
  )
  assert expected.equals(out.get_column('covered_boot').alias(expected.name))
  summary = summarize_interval_check(out)
  assert summary.get_column('arm').to_list() == ['A2', 'A3']
  assert {'coverage_in_loop', 'coverage_boot', 'mc_se_in_loop', 'mc_se_boot'} <= set(
    summary.columns
  )


def test_interval_check_records_bootstrap_a3_drops(frame3000, monkeypatch):
  clean = interval_check(frame3000, 2, 4, SEED)
  assert clean.filter(pl.col('arm').eq('A3')).get_column('n_boot_dropped').to_list() == [0, 0]
  assert clean.filter(pl.col('arm').eq('A2')).get_column('n_boot_dropped').null_count() == 2
  real = simrun.a3_calibration

  def dropping(frame_t, frame_c, y_c, terms):
    fit = real(frame_t, frame_c, y_c, terms)
    return ArmFit('A3', fit.control_mean, fit.weights, fit.se_if, {'dropped': ['re75_2']})

  monkeypatch.setattr(simrun, 'a3_calibration', dropping)
  out = interval_check(frame3000, 2, 4, SEED)
  a3 = out.filter(pl.col('arm').eq('A3'))
  assert a3.get_column('n_boot_dropped').to_list() == [4, 4]  # every bootstrap refit dropped
  assert a3.get_column('n_boot_failed').to_list() == [0, 0]
  summary = summarize_interval_check(out)
  assert summary.filter(pl.col('arm').eq('A3')).get_column('n_boot_dropped').item() == 8


def test_workers_give_identical_output(frame3000):
  serial = run_scenario('b', frame3000, 4, SEED, ['A0', 'A2'], workers=1)
  parallel = run_scenario('b', frame3000, 4, SEED, ['A0', 'A2'], workers=2)
  assert serial.equals(parallel)


def test_write_run_records_provenance(frame3000, tmp_path):
  df = run_scenario('a', frame3000, 2, SEED, ['A0', 'A3'])
  out = tmp_path / 'sim' / 'core'
  header = simrun.provenance(['scripts/nsw_sim.py', '--seed', str(SEED)], seed=SEED, workers=1)
  write_run(out, df, header, title='core test')
  assert pl.read_parquet(out.with_suffix('.parquet')).equals(df)
  text = out.with_suffix('.md').read_text()
  for needle in ('scripts/nsw_sim.py --seed', str(SEED), 'numpy', 'polars', 'scipy', 'Git SHA'):
    assert needle in text
  assert '| a | A3 |' in text
  assert 'A3 fallback drops' in text
  assert 'num_warmup' not in text  # A5 settings appear only when A5 runs


def test_memo_checks_recompute_the_memo_figures(frame3000):
  nsw = frame3000.get_column('sample').eq('treated').to_numpy()
  checks = memo_checks(frame3000.select(simrun.COVARIATES), nsw)
  assert checks.columns == ['figure', 'simulator', 'memo']
  values = dict(zip(checks.get_column('figure'), checks.get_column('simulator'), strict=True))
  x = _phi(frame3000)
  eta = x[:, 1:] @ MEMO_GAMMA_NO_INTERCEPT
  p = expit(values['alpha of the (a) law'] + eta)
  assert p.sum() == pytest.approx(445.0, abs=1e-6)
  assert values['expected ATT under the (a) law'] == pytest.approx(p @ tau(frame3000) / 445.0)
  assert values['smallest tau'] <= values['mean tau over all rows'] <= values['largest tau']


def _cli():
  spec = importlib.util.spec_from_file_location('nsw_sim', SCRIPTS / 'nsw_sim.py')
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def test_cli_run_and_interval_check_at_tiny_scale(frame3000, tmp_path):
  cli = _cli()
  out = tmp_path / 'core'
  argv = ['scripts/nsw_sim.py', '--scenarios', 'e,a', '--arms', 'A3,A0', '--reps', '2']
  assert cli.main([*argv, '--seed', str(SEED), '--out', str(out)], covariates=frame3000) == 0
  df = pl.read_parquet(out.with_suffix('.parquet'))
  assert df.select('scenario', 'arm').unique().height == 4
  assert df.equals(df.sort('scenario', 'arm', 'rep'))
  text = out.with_suffix('.md').read_text()
  assert f'--seed {SEED}' in text and 'Scenarios finished:** e, a of e, a' in text

  check = tmp_path / 'interval_check'
  argv = ['scripts/nsw_sim.py', '--interval-check', '--reps', '2', '--n-boot', '4']
  assert cli.main([*argv, '--seed', str(SEED), '--out', str(check)], covariates=frame3000) == 0
  rows = pl.read_parquet(check.with_suffix('.parquet'))
  assert rows.get_column('arm').unique().sort().to_list() == ['A2', 'A3']
  assert 'coverage_boot' in check.with_suffix('.md').read_text()

  with pytest.raises(SystemExit):
    cli.main(['scripts/nsw_sim.py', '--interval-check', '--scenarios', 'b', '--reps', '2',
              '--seed', '1', '--out', str(check)], covariates=frame3000)  # fmt: skip


def test_write_run_nests_note_headings_under_notes(frame3000, tmp_path):
  df = run_scenario('a', frame3000, 1, SEED, ['A0'])
  header = simrun.provenance(['scripts/nsw_sim.py'], seed=SEED, workers=1)
  notes = '# Simulation timing (Step 5a)\n\n- a line\n\n## One replication\n'
  write_run(tmp_path / 'core', df, header, title='core', notes=notes)
  lines = (tmp_path / 'core.md').read_text().splitlines()
  assert [line for line in lines if line.startswith('# ')] == ['# core']
  assert '## Notes' in lines
  assert '### Simulation timing (Step 5a)' in lines and '#### One replication' in lines
  assert '- a line' in lines


def test_provenance_flags_uncommitted_source(fake_root, monkeypatch):
  monkeypatch.setattr(simrun, 'REPO_ROOT', fake_root)
  clean = simrun.provenance(['scripts/nsw_sim.py'], seed=1, workers=1)['Git SHA']
  assert len(clean) == 40 and 'uncommitted' not in clean
  (fake_root / 'notes.txt').write_text('outside src and scripts\n')
  assert simrun.provenance(['x'], seed=1, workers=1)['Git SHA'] == clean
  (fake_root / 'src').mkdir()
  (fake_root / 'src' / 'module.py').write_text('x = 1\n')
  dirty = simrun.provenance(['x'], seed=1, workers=1)['Git SHA']
  assert dirty.startswith(clean) and 'uncommitted' in dirty


def test_pilot_projection_scales_time_per_unit(frame3000):
  settings = A5Settings(num_warmup=50, num_samples=50, num_chains=1)
  table = simrun.pilot_throughput(frame3000, SEED, 1, a5_settings=settings, check_boot=100)
  assert table.height == 3
  assert table.get_column('startup_s').max() < 0.01  # one process: no pool to start
  assert (table.get_column('seconds_per_unit') > 0).all()
  for row in table.iter_rows(named=True):
    assert row['seconds_per_unit'] == pytest.approx(row['pilot_wall_seconds'] / row['pilot_units'])
    expected = (row['startup_s'] + row['seconds_per_unit'] * row['planned_units']) / 3600
    assert row['projected_hours'] == pytest.approx(expected)
  assert table.get_column('planned_units').to_list() == [4000, 400, 200 * 100]


# --- A6 and scenario (g) ------------------------------------------------------------------


def _phi_d(frame: pl.DataFrame) -> np.ndarray:
  return phi(frame, CONFIG.phi_d_terms)


def test_a6_cdid_shapes_and_se_match_att(frame3000):
  s = SCENARIOS['a'].draw(frame3000, _rng(1)).s
  basis = _phi_d(frame3000)
  dy = _rng(2).normal(size=frame3000.height)
  fit = a6_cdid(basis[s], basis[~s], dy[~s])
  odds = a2_odds(basis[s], basis[~s], dy[~s])
  assert fit.arm == 'A6'
  assert fit.weights.shape == (int((~s).sum()),)
  assert fit.weights.sum() == pytest.approx(1.0)
  np.testing.assert_allclose(fit.weights, odds.weights)
  assert fit.control_mean == pytest.approx(fit.weights @ dy[~s])
  estimate, se = att_a6(dy[s], fit)
  assert (estimate, se) == att(dy[s], fit)
  assert estimate == pytest.approx(dy[s].mean() - fit.control_mean)
  assert se > 0


def test_a6_unbiased_under_parallel_trends(frame3000):
  # Members sit 4 ($1,000s) above comparison men in both years: a stable level gap that no
  # covariate explains. DeltaY(0) does not depend on S, so A6 differences it out. A2 weights on
  # the same phi_D and keeps the gap.
  basis = _phi_d(frame3000)
  effect = tau(frame3000)
  a6_errors, a2_errors = [], []
  for k in range(100):
    rng = _rng(k)
    s = SCENARIOS['a'].draw(frame3000, rng).s
    re75 = basis @ np.r_[1.0, np.zeros(basis.shape[1] - 1)] + 4.0 * s + rng.normal(0, 2, s.size)
    y0 = re75 + 0.5 * basis[:, 1] / 10 + rng.normal(0, 3, s.size)
    y = y0 + effect * s
    truth = effect[s].mean()
    fit = a6_cdid(basis[s], basis[~s], (y - re75)[~s])
    a6_errors.append(att_a6((y - re75)[s], fit)[0] - truth)
    a2_errors.append(att(y[s], a2_odds(basis[s], basis[~s], y[~s]))[0] - truth)
  a6_errors, a2_errors = np.array(a6_errors), np.array(a2_errors)
  assert abs(a6_errors.mean()) < 3 * a6_errors.std(ddof=1) / np.sqrt(a6_errors.size)
  assert a2_errors.mean() > 3.0


def test_scenario_g_biases_a6_upward(frame3000):
  df = run_scenario('g', frame3000, 200, SEED, ['A6'])
  row = summarize(df).row(0, named=True)
  assert row['n_failed'] == 0
  assert row['bias'] > 0
  assert row['bias'] > 3 * row['mc_se_bias']


def test_scenario_g_form_matches_memo(frame3000):
  re75 = frame3000.get_column('re75').to_numpy()
  data = SCENARIOS['g'].draw(frame3000, _rng(11))
  assert data.re75_obs is not None
  drop = (re75 - data.re75_obs) / 1000
  assert (data.re75_obs >= 0).all()
  assert (drop >= -1e-9).all()
  assert (drop <= re75 / 1000 + 1e-9).all()
  assert (drop[re75 == 0] == 0).all()
  # d = min(xi, RE75), xi ~ Exponential(mean 2.0): E[d] = 2 (1 - exp(-RE75 / 2)) per row
  # before membership. Membership tilts only a small share of rows, so the pooled mean matches.
  expected = 2.0 * (1.0 - np.exp(-re75 / 1000 / 2.0))
  drops = np.mean(
    [(re75 - SCENARIOS['g'].draw(frame3000, _rng(k)).re75_obs) / 1000 for k in range(40)], axis=0
  )
  assert drops.mean() == pytest.approx(expected.mean(), rel=0.03)
  # Membership: log-odds rise 0.5 per $1,000 of drop, given phi on the unshocked covariates.
  x, ds, members = [], [], []
  for k in range(30):
    draw = SCENARIOS['g'].draw(frame3000, _rng(100 + k))
    x.append(_phi(frame3000))
    ds.append((re75 - draw.re75_obs) / 1000)
    members.append(draw.s)
  design = np.column_stack([np.vstack(x), np.concatenate(ds)])
  beta = fit_logistic(design, np.concatenate(members).astype(float))
  assert beta[-1] == pytest.approx(0.5, abs=0.1)
  # The shock is absent from 1978: Y(0) is (a)'s linear form on the unshocked covariates.
  s_pool, y0_pool = _pooled_draws(frame3000, 'g', 20)
  residual = y0_pool - np.tile(_phi(frame3000), (20, 1)) @ MEMO_BETA
  assert abs(residual.mean()) < 0.1
  assert residual.std() == pytest.approx(5.0, abs=0.1)
  counts = [int(SCENARIOS['g'].draw(frame3000, _rng(k)).s.sum()) for k in range(30)]
  assert abs(np.mean(counts) - 445) < 15


def test_scenario_g_analyst_sees_the_shocked_record(frame3000):
  data = SCENARIOS['g'].draw(frame3000, _rng(3))
  seen = analyst_frame(frame3000, data)
  np.testing.assert_allclose(seen.get_column('re75').to_numpy(), data.re75_obs)
  # The truth is the ATT, tau on the unshocked rows; other scenarios carry no shock.
  assert data.truth['att'] == pytest.approx(tau(frame3000)[data.s].mean())
  assert SCENARIOS['a'].draw(frame3000, _rng(3)).re75_obs is None


def test_a6_runner_uses_dy_from_the_analysts_re75(frame3000):
  seed = np.random.SeedSequence(5)
  data, rep = simrun.draw_replicate('g', frame3000, seed)
  result = simrun.ARMS['A6'](rep, A5Settings())
  re75_t = rep.frame_t.get_column('re75').to_numpy() / 1000
  re75_c = rep.frame_c.get_column('re75').to_numpy() / 1000
  basis = _phi_d(rep.frame_t), _phi_d(rep.frame_c)
  fit = a6_cdid(basis[0], basis[1], rep.y_c - re75_c)
  assert (result.estimate, result.se) == att_a6(rep.y_t - re75_t, fit)
  assert data.truth['att'] > 0


# --- Scenarios (d) and (f) ------------------------------------------------------------------

D_TERMS = ('age', 'age2', 'educ', 'black', 'hisp', 'married', 'nodegree')


def _d_extras(frame: pl.DataFrame) -> np.ndarray:
  """log(1 + RE74), log(1 + RE75) in $1,000s, and AE = (age - 30)(educ - 11)."""
  f = frame.select(pl.col('age', 'educ', 're74', 're75').cast(pl.Float64)).to_numpy()
  return np.column_stack(
    [np.log1p(f[:, 2] / 1000.0), np.log1p(f[:, 3] / 1000.0), (f[:, 0] - 30.0) * (f[:, 1] - 11.0)]
  )


def test_scenario_d_form_matches_memo(frame3000):
  d = phi(frame3000, D_TERMS)
  extras = _d_extras(frame3000)
  u = frame3000.select(pl.col('u74', 'u75').cast(pl.Float64)).to_numpy()
  s, y0 = _pooled_draws(frame3000, 'd', 20)
  # Y(0): beta_D' D + 1.5 log(1 + RE74) + 2.5 log(1 + RE75) + 0.01 AE + N(0, 5^2)
  beta_d = np.array([1.0, 0.15, -0.002, 0.25, -1.0, -0.5, 1.0, -0.5])
  residual = y0 - np.tile(d @ beta_d + extras @ np.array([1.5, 2.5, 0.01]), 20)
  assert abs(residual.mean()) < 0.05
  assert residual.std() == pytest.approx(5.0, abs=0.05)
  # Membership: gamma_D, 0.5 u74, 0.5 u75, -0.4 log(1 + RE74), -0.4 log(1 + RE75), 0.02 AE.
  design = np.tile(np.column_stack([d, u, extras]), (20, 1))
  coef = fit_logistic(design, s)
  for index, value in [(4, 2.5), (5, 1.0), (6, -1.0), (7, 0.5)]:  # black, hisp, married, nodegree
    assert coef[index] == pytest.approx(value, abs=0.3)
  assert coef[8] == pytest.approx(0.5, abs=0.3)  # u74
  assert coef[9] == pytest.approx(0.5, abs=0.3)  # u75
  assert coef[10] == pytest.approx(-0.4, abs=0.15)  # log(1 + RE74)
  assert coef[11] == pytest.approx(-0.4, abs=0.15)  # log(1 + RE75)
  assert coef[12] == pytest.approx(0.02, abs=0.01)  # AE
  counts = [int(SCENARIOS['d'].draw(frame3000, _rng(k)).s.sum()) for k in range(30)]
  assert abs(np.mean(counts) - 445) < 15


def test_scenario_d_both_models_misspecified(frame3000):
  df = run_scenario('d', frame3000, 150, SEED, ['A1', 'A2'])
  rows = {r['arm']: r for r in summarize(df).iter_rows(named=True)}
  for arm in ('A1', 'A2'):  # each nuisance model alone is biased
    assert abs(rows[arm]['bias']) > 3 * rows[arm]['mc_se_bias'], arm


def test_scenario_f_ceiling_applied_to_comparison_only(frame3000, monkeypatch):
  assert simulate.CEILING_C78 == 26.2
  monkeypatch.setattr(simulate, 'CEILING_C78', 5.0)  # low, so that the cap binds in the fixture
  data = SCENARIOS['f'].draw(frame3000, _rng(21))
  same = SCENARIOS['a'].draw(frame3000, _rng(21))  # (f) is (a) with a ceiling on the record
  np.testing.assert_array_equal(data.s, same.s)
  np.testing.assert_allclose(data.y0, same.y0)
  np.testing.assert_allclose(data.y1, same.y1)
  assert (data.y0[~data.s] > 5.0).any()
  np.testing.assert_allclose(data.y_obs_c, np.minimum(data.y0[~data.s], 5.0))
  assert data.y_obs_c.max() <= 5.0
  # Members are not capped: the recorded treated outcomes are y1, and some exceed the ceiling.
  _, replicate = simrun.draw_replicate('f', frame3000, np.random.SeedSequence(3))
  assert replicate.y_c.max() <= 5.0
  assert replicate.y_t.max() > 5.0
  # The truth is still the ATT of the uncapped effect over members.
  assert data.truth['att'] == pytest.approx(tau(frame3000)[data.s].mean())
  assert data.truth == same.truth
