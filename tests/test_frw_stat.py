"""Tests for `frw_stat`, on a synthetic frame in the `retained_frame` schema. No real file is read.

The weighted statistics must reduce to the frozen ones: at unit weights, and at count weights (the
bincount of one stratified draw, with zeros for the men not drawn). Weights are given per group,
aligned with `bootstrap_groups(frame)`.
"""

import math

import numpy as np
import polars as pl
import pytest

from nsw_causal import realdata, sampledef, weighted_arms
from nsw_causal.arms import ArmFit
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.calibrate import CalibrationError
from nsw_causal.design import CONFIG
from nsw_causal.frw import count_weights, frw_weights
from nsw_causal.frw_stat import (
  frw_a2_a6_stat,
  frw_arm_stat,
  frw_placebo_stat,
  frw_pretrend_stat,
)
from nsw_causal.realdata import ARMS_BOOT, bootstrap_groups, retained_frame
from nsw_causal.trim import LogisticConvergenceError
from tests.test_realdata import make_covariates, make_region, make_y

SEED = 20261208
SIZES = {'treated': 40, 'control': 50, 'cps': 300}
ERRORS = {
  'calibration': CalibrationError('synthetic'),
  'logistic': LogisticConvergenceError('synthetic'),
  'linalg': np.linalg.LinAlgError('synthetic'),
}
ARM_FIT = {'A0': 'a0_w', 'A1': 'a1_w', 'A2': 'a2_w', 'A3': 'a3_w', 'A4': 'a4_w', 'A6': 'a6_w'}


@pytest.fixture(scope='module')
def frame() -> pl.DataFrame:
  covariates = make_covariates(SIZES, SEED)
  return retained_frame(covariates, make_region(covariates, {}))


@pytest.fixture(scope='module')
def y(frame) -> np.ndarray:
  return make_y(frame)


@pytest.fixture(scope='module')
def groups(frame) -> dict[str, np.ndarray]:
  return bootstrap_groups(frame)


@pytest.fixture(scope='module')
def ones(groups) -> dict[str, np.ndarray]:
  return {key: np.ones(positions.size) for key, positions in groups.items()}


@pytest.fixture(scope='module')
def re75(frame) -> np.ndarray:
  return frame.get_column('re75').to_numpy().astype(np.float64) / realdata.EARNINGS_SCALE


@pytest.fixture(scope='module')
def basis(frame) -> np.ndarray:
  return phi(frame, CONFIG.phi_terms)


@pytest.fixture(scope='module')
def basis_d(frame) -> np.ndarray:
  return phi(frame, CONFIG.phi_d_terms)


def first_draw(groups: dict[str, np.ndarray], seed: int) -> dict[str, np.ndarray]:
  """The draw `stratified_bootstrap` makes for replicate 0, read from the frozen resampler."""
  seen = []

  def record(draw):
    seen.append(draw)
    return {'x': 0.0}

  stratified_bootstrap(groups, record, 1, seed=seed)
  return seen[0]


@pytest.fixture(scope='module')
def draw(groups) -> dict[str, np.ndarray]:
  return first_draw(groups, seed=20261209)


@pytest.fixture(scope='module')
def old_on(frame, y):
  """The frozen benchmark statistic, run once per draw however often a test asks."""
  stat = realdata.arm_stat(frame, y, with_benchmark=True)
  cache: dict[int, dict[str, float]] = {}

  def old_on(draw):
    if id(draw) not in cache:
      cache[id(draw)] = stat(draw)
    return cache[id(draw)]

  return old_on


@pytest.fixture(scope='module')
def singular_frame(frame) -> pl.DataFrame:
  """No comparison man is Hispanic: a zero column in the comparison design, where A1's normal
  matrix has an exact zero pivot."""
  comparison = pl.col('group').cast(pl.String).eq('comparison')
  return frame.with_columns(
    pl.when(comparison).then(0).otherwise(pl.col('hisp')).cast(pl.Int8).alias('hisp')
  )


@pytest.fixture(scope='module')
def base(frame, y, ones) -> dict[str, float]:
  """The benchmark statistic at unit weights, with no failure."""
  return frw_arm_stat(frame, y, with_benchmark=True)(ones)


@pytest.fixture(params=['placebo', 'pretrend', 'a2_a6'])
def pair(request, frame, y, basis, basis_d, re75):
  """A weighted statistic and its frozen version, for the three statistics beside `arm_stat`."""
  match request.param:
    case 'placebo':
      return frw_placebo_stat(frame), realdata.placebo_stat(frame)
    case 'pretrend':
      return frw_pretrend_stat(frame), realdata.pretrend_stat(frame)
    case 'a2_a6':
      return (
        frw_a2_a6_stat(frame, basis, basis_d, y, re75),
        sampledef.a2_a6_stat(basis, basis_d, y, re75),
      )


def fail_first_call(monkeypatch, name: str, error: Exception) -> None:
  """Make the first call of `weighted_arms.<name>` raise `error`, and later calls run as usual."""
  real = getattr(weighted_arms, name)
  calls = []

  def first_fails(*args, **kwargs):
    calls.append(1)
    if len(calls) == 1:
      raise error
    return real(*args, **kwargs)

  monkeypatch.setattr(weighted_arms, name, first_fails)


# --- frw_arm_stat: the plan's tests ---------------------------------------------------------


def test_unit_weights_reproduce_arm_stat(frame, y, groups, ones):
  new = frw_arm_stat(frame, y, with_benchmark=True)(ones)
  old = realdata.arm_stat(frame, y, with_benchmark=True)(groups)
  assert all(new[k] == pytest.approx(old[k], abs=1e-10) for k in old if k != 'fingerprint')


def test_count_weights_reproduce_one_stratified_replicate(frame, y, groups, old_on):
  draw = first_draw(groups, seed=20261209)  # the draw stratified_bootstrap makes for rep 0
  new = frw_arm_stat(frame, y, with_benchmark=True)(count_weights(groups, draw))
  assert all(
    new[k] == pytest.approx(old_on(draw)[k], abs=1e-8) for k in new if not k.startswith('linalg')
  )


def test_stat_counts_a_singular_a1_fit(singular_frame, y, ones):
  # a comparison-only constant column makes A1's normal matrix singular
  out = frw_arm_stat(singular_frame, y)(ones)
  assert (
    out['fail_A1'] == 1.0
    and out['linalg_A1'] == 1.0
    and math.isnan(out['att_A1'])
    and out['fail_A0'] == 0.0
  )


# --- frw_arm_stat: more ---------------------------------------------------------------------


def test_the_singular_frame_has_a_real_zero_pivot(singular_frame):
  comparison = singular_frame.filter(pl.col('group').cast(pl.String).eq('comparison'))
  design = phi(comparison, CONFIG.phi_terms)
  with pytest.raises(np.linalg.LinAlgError):
    np.linalg.solve(design.T @ design, np.ones(design.shape[1]))


def test_real_failures_on_the_singular_frame_are_flagged_by_their_kind(singular_frame, y, ones):
  # A1 and A4 hit the zero pivot. No comparison man is Hispanic, so the logit of A2 and A6 has no
  # maximum and A3's balance has no solution: failed replicates, not LinAlgErrors.
  out = frw_arm_stat(singular_frame, y, with_benchmark=True)(ones)
  for arm, linalg in (('A1', 1.0), ('A4', 1.0), ('A2', 0.0), ('A3', 0.0), ('A6', 0.0)):
    assert out[f'fail_{arm}'] == 1.0 and out[f'linalg_{arm}'] == linalg, arm
    assert math.isnan(out[f'cm_{arm}']) and math.isnan(out[f'b_{arm}']), arm
  assert out['fail_A0'] == 0.0 and out['linalg_A0'] == 0.0 and math.isfinite(out['b_A0'])
  assert math.isnan(out['a3_dropped'])
  assert all(math.isfinite(out[key]) for key in ('ybar_t', 'ybar_c', 'bench', 'bench_adj'))


@pytest.mark.parametrize('with_benchmark', [False, True])
def test_arm_stat_keys_are_the_frozen_keys_without_the_fingerprint_plus_linalg(
  frame, y, groups, ones, with_benchmark
):
  old = realdata.arm_stat(frame, y, with_benchmark=with_benchmark)(groups)
  new = frw_arm_stat(frame, y, with_benchmark=with_benchmark)(ones)
  assert set(new) == (set(old) - {'fingerprint'}) | {f'linalg_{arm}' for arm in ARMS_BOOT}
  assert all(new[f'linalg_{arm}'] == 0.0 and new[f'fail_{arm}'] == 0.0 for arm in ARMS_BOOT)


def test_arm_stat_subset_of_arms(frame, y, ones):
  out = frw_arm_stat(frame, y, arms=('A0', 'A2'))(ones)
  assert set(out) == {
    'ybar_t',
    'ybar_t_dy',
    'cm_A0',
    'att_A0',
    'fail_A0',
    'linalg_A0',
    'cm_A2',
    'att_A2',
    'fail_A2',
    'linalg_A2',
  }


def test_arm_stat_subset_of_arms_with_the_benchmark(frame, y, ones):
  out = frw_arm_stat(frame, y, arms=('A1', 'A6'), with_benchmark=True)(ones)
  assert set(out) == {
    *('ybar_t', 'ybar_t_dy', 'ybar_c', 'bench', 'bench_adj'),
    *(f'{kind}_{arm}' for kind in ('cm', 'att', 'b', 'fail', 'linalg') for arm in ('A1', 'A6')),
  }


def test_arm_stat_counts_the_terms_a3_drops(frame, y, ones, monkeypatch):
  def dropping(*args, **kwargs):
    return ArmFit('A3', 0.0, None, math.nan, {'dropped': ['re75_2', 're74_2']})

  monkeypatch.setattr(weighted_arms, 'a3_w', dropping)
  assert frw_arm_stat(frame, y, arms=('A3',))(ones)['a3_dropped'] == 2.0


def test_arm_stat_with_fractional_weights_calls_each_weighted_arm_with_its_own_weights(
  frame, y, groups, basis, basis_d, re75
):
  sizes = {key: positions.size for key, positions in groups.items()}
  w = frw_weights(sizes, np.random.default_rng(11))
  out = frw_arm_stat(frame, y, with_benchmark=True)(w)
  t, c, k = groups['treated'], groups['control'], groups['comparison']
  u_t, u_c, u_k = w['treated'], w['control'], w['comparison']
  dy = y - re75
  ybar_t = np.average(y[t], weights=u_t)
  ybar_t_dy = np.average(dy[t], weights=u_t)
  bench = ybar_t - np.average(y[c], weights=u_c)
  rows = np.concatenate([t, c])
  design = np.column_stack([basis[rows], frame.get_column('a').to_numpy()[rows]])
  expected = {
    'ybar_t': ybar_t,
    'ybar_t_dy': ybar_t_dy,
    'ybar_c': np.average(y[c], weights=u_c),
    'bench': bench,
    'bench_adj': weighted_arms.weighted_lstsq(design, y[rows], np.concatenate([u_t, u_c]))[-1],
  }
  fits = {
    'A0': weighted_arms.a0_w(y[k], u_k),
    'A1': weighted_arms.a1_w(basis[t], basis[k], y[k], u_t, u_k),
    'A2': weighted_arms.a2_w(basis[t], basis[k], y[k], u_t, u_k),
    'A3': weighted_arms.a3_w(frame[t], frame[k], y[k], CONFIG.phi_terms, u_t, u_k),
    'A4': weighted_arms.a4_w(basis[t], basis[k], y[k], u_t, u_k),
    'A6': weighted_arms.a6_w(basis_d[t], basis_d[k], dy[k], u_t, u_k),
  }
  for arm, fit in fits.items():
    att = (ybar_t_dy if arm == 'A6' else ybar_t) - fit.control_mean
    expected |= {f'cm_{arm}': fit.control_mean, f'att_{arm}': att, f'b_{arm}': att - bench}
  expected['a3_dropped'] = float(len(fits['A3'].info['dropped']))
  for key, value in expected.items():
    assert out[key] == pytest.approx(value, abs=1e-12), key


def test_arm_stat_ignores_control_outcomes_without_the_benchmark(frame, y, ones):
  is_control = frame.get_column('group').eq('control').to_numpy()
  y_nan, y_big = y.copy(), y.copy()
  y_nan[is_control] = np.nan
  y_big[is_control] = 1e9
  out = frw_arm_stat(frame, y_nan)(ones)
  assert all(np.isfinite(v) for v in out.values()), out
  assert out == frw_arm_stat(frame, y_big)(ones)


def test_arm_stat_rejects_bad_inputs(frame, y):
  is_control = frame.get_column('group').eq('control').to_numpy()
  is_comparison = frame.get_column('group').eq('comparison').to_numpy()
  is_treated = frame.get_column('group').eq('treated').to_numpy()
  with pytest.raises(ValueError, match='A5'):
    frw_arm_stat(frame, y, arms=('A0', 'A5'))
  with pytest.raises(ValueError, match='shape'):
    frw_arm_stat(frame, y[:-1])
  for mask, group in ((is_treated, 'treated'), (is_comparison, 'comparison')):
    bad = y.copy()
    bad[np.flatnonzero(mask)[3]] = np.nan
    with pytest.raises(ValueError, match=group):
      frw_arm_stat(frame, bad)
  bad = y.copy()
  bad[np.flatnonzero(is_control)[3]] = np.inf
  frw_arm_stat(frame, bad)
  with pytest.raises(ValueError, match='control'):
    frw_arm_stat(frame, bad, with_benchmark=True)


@pytest.mark.parametrize('error', list(ERRORS))
@pytest.mark.parametrize('arm', ARMS_BOOT)
def test_a_failed_arm_gives_nan_and_a_flag_and_leaves_the_other_arms(
  frame, y, ones, base, monkeypatch, arm, error
):
  fail_first_call(monkeypatch, ARM_FIT[arm], ERRORS[error])
  out = frw_arm_stat(frame, y, with_benchmark=True)(ones)
  assert out.keys() == base.keys()
  own = {f'cm_{arm}', f'att_{arm}', f'b_{arm}'} | ({'a3_dropped'} if arm == 'A3' else set())
  for key, value in out.items():
    if key in own:
      assert math.isnan(value), key
    elif key == f'fail_{arm}':
      assert value == 1.0
    elif key == f'linalg_{arm}':
      assert value == (1.0 if error == 'linalg' else 0.0)
    else:
      assert value == base[key], key


@pytest.mark.parametrize('arm', ARMS_BOOT)
def test_an_error_outside_the_failures_stops_the_run(frame, y, ones, monkeypatch, arm):
  fail_first_call(monkeypatch, ARM_FIT[arm], ValueError('not a failed replicate'))
  with pytest.raises(ValueError, match='not a failed replicate'):
    frw_arm_stat(frame, y)(ones)


# --- the other three statistics: unit weights and count weights -----------------------------


def test_unit_weights_reproduce_the_frozen_statistic(pair, groups, ones):
  new_stat, old_stat = pair
  new, old = new_stat(ones), old_stat(groups)
  assert set(new) - set(old) and all(k.startswith('linalg_') for k in set(new) - set(old))
  assert all(new[k] == pytest.approx(old[k], abs=1e-10) for k in old)


def test_count_weights_reproduce_one_stratified_replicate_for_the_other_statistics(
  pair, groups, draw
):
  new_stat, old_stat = pair
  new, old = new_stat(count_weights(groups, draw)), old_stat(draw)
  assert all(new[k] == pytest.approx(old[k], abs=1e-8) for k in new if not k.startswith('linalg'))


def test_the_other_statistics_have_the_frozen_keys_plus_linalg(
  frame, y, basis, basis_d, re75, ones
):
  assert set(frw_placebo_stat(frame)(ones)) == {'delta_p', 'exp_p', 'fail_A2', 'linalg_A2'}
  assert set(frw_pretrend_stat(frame)(ones)) == {'pretrend', 'fail_pretrend', 'linalg_pretrend'}
  assert set(frw_a2_a6_stat(frame, basis, basis_d, y, re75)(ones)) == {
    *('ybar_t', 'ybar_c', 'bench'),
    *(f'{kind}_{arm}' for kind in ('cm', 'att', 'b', 'fail', 'linalg') for arm in ('A2', 'A6')),
  }


def test_placebo_and_pretrend_with_fractional_weights_call_a2_with_their_own_weights(
  frame, groups, re75
):
  sizes = {key: positions.size for key, positions in groups.items()}
  w = frw_weights(sizes, np.random.default_rng(12))
  t, c, k = groups['treated'], groups['control'], groups['comparison']
  u_t, u_c, u_k = w['treated'], w['control'], w['comparison']
  basis_d = phi(frame, CONFIG.phi_d_terms)
  fit = weighted_arms.a2_w(basis_d[t], basis_d[k], re75[k], u_t, u_k)
  placebo = frw_placebo_stat(frame)(w)
  assert placebo['delta_p'] == pytest.approx(np.average(re75[t], weights=u_t) - fit.control_mean)
  assert placebo['exp_p'] == pytest.approx(
    np.average(re75[t], weights=u_t) - np.average(re75[c], weights=u_c), abs=1e-12
  )
  change = (frame.get_column('re75') - frame.get_column('re74')).to_numpy() / 1000
  basis_p = phi(frame, realdata.PRETREND_TERMS)
  fit = weighted_arms.a2_w(basis_p[t], basis_p[k], change[k], u_t, u_k)
  pretrend = frw_pretrend_stat(frame)(w)
  assert pretrend['pretrend'] == pytest.approx(
    np.average(change[t], weights=u_t) - fit.control_mean, abs=1e-12
  )


def test_a2_a6_with_fractional_weights_calls_each_arm_with_its_own_weights(
  frame, y, groups, basis, basis_d, re75
):
  sizes = {key: positions.size for key, positions in groups.items()}
  w = frw_weights(sizes, np.random.default_rng(13))
  out = frw_a2_a6_stat(frame, basis, basis_d, y, re75)(w)
  t, c, k = groups['treated'], groups['control'], groups['comparison']
  u_t, u_c, u_k = w['treated'], w['control'], w['comparison']
  ybar_t = np.average(y[t], weights=u_t)
  ybar_t_dy = np.average(y[t] - re75[t], weights=u_t)
  bench = ybar_t - np.average(y[c], weights=u_c)
  a2 = weighted_arms.a2_w(basis[t], basis[k], y[k], u_t, u_k).control_mean
  a6 = weighted_arms.a6_w(basis_d[t], basis_d[k], y[k] - re75[k], u_t, u_k).control_mean
  expected = {
    'ybar_t': ybar_t,
    'ybar_c': np.average(y[c], weights=u_c),
    'bench': bench,
    'cm_A2': a2,
    'att_A2': ybar_t - a2,
    'b_A2': ybar_t - a2 - bench,
    'cm_A6': a6,
    'att_A6': ybar_t_dy - a6,
    'b_A6': ybar_t_dy - a6 - bench,
  }
  for key, value in expected.items():
    assert out[key] == pytest.approx(value, abs=1e-12), key


# --- the other three statistics: failures ---------------------------------------------------


@pytest.mark.parametrize('error', list(ERRORS))
def test_a_failed_placebo_fit_gives_nan_and_a_flag_and_keeps_exp_p(frame, ones, monkeypatch, error):
  base = frw_placebo_stat(frame)(ones)
  fail_first_call(monkeypatch, 'a2_w', ERRORS[error])
  out = frw_placebo_stat(frame)(ones)
  assert math.isnan(out['delta_p']) and out['fail_A2'] == 1.0
  assert out['linalg_A2'] == (1.0 if error == 'linalg' else 0.0)
  assert out['exp_p'] == base['exp_p'] and math.isfinite(out['exp_p'])


@pytest.mark.parametrize('error', list(ERRORS))
def test_a_failed_pretrend_fit_gives_nan_and_a_flag(frame, ones, monkeypatch, error):
  fail_first_call(monkeypatch, 'a2_w', ERRORS[error])
  out = frw_pretrend_stat(frame)(ones)
  assert math.isnan(out['pretrend']) and out['fail_pretrend'] == 1.0
  assert out['linalg_pretrend'] == (1.0 if error == 'linalg' else 0.0)


@pytest.mark.parametrize('error', list(ERRORS))
@pytest.mark.parametrize('arm', ['A2', 'A6'])
def test_a_failed_a2_a6_fit_leaves_the_other_arm(
  frame, y, basis, basis_d, re75, ones, monkeypatch, arm, error
):
  stat = frw_a2_a6_stat(frame, basis, basis_d, y, re75)
  base = stat(ones)
  fail_first_call(monkeypatch, 'a2_w' if arm == 'A2' else 'a6_w', ERRORS[error])
  out = stat(ones)
  assert out.keys() == base.keys()
  own = {f'cm_{arm}', f'att_{arm}', f'b_{arm}'}
  for key, value in out.items():
    if key in own:
      assert math.isnan(value), key
    elif key == f'fail_{arm}':
      assert value == 1.0
    elif key == f'linalg_{arm}':
      assert value == (1.0 if error == 'linalg' else 0.0)
    else:
      assert value == base[key], key


def test_an_error_outside_the_failures_stops_the_other_statistics(pair, ones, monkeypatch):
  new_stat, _ = pair
  fail_first_call(monkeypatch, 'a2_w', ValueError('not a failed replicate'))
  with pytest.raises(ValueError, match='not a failed replicate'):
    new_stat(ones)


def test_a_separated_placebo_fit_is_a_failed_replicate_not_a_linalg_one(frame, ones):
  # every treated man is Hispanic and no comparison man is: the logit has no maximum likelihood
  comparison = pl.col('group').cast(pl.String).eq('comparison')
  treated = pl.col('group').cast(pl.String).eq('treated')
  separated = frame.with_columns(
    pl.when(comparison).then(0).when(treated).then(1).otherwise(pl.col('hisp')).alias('hisp')
  )
  out = frw_placebo_stat(separated)(ones)
  assert math.isnan(out['delta_p']) and out['fail_A2'] == 1.0 and out['linalg_A2'] == 0.0
  assert math.isfinite(out['exp_p'])


def test_every_statistic_rejects_a_group_with_no_man(frame, y, basis, basis_d, re75):
  no_control = frame.filter(pl.col('group').cast(pl.String).ne('control'))
  n = no_control.height
  builders = (
    lambda: frw_arm_stat(no_control, y[:n]),
    lambda: frw_placebo_stat(no_control),
    lambda: frw_pretrend_stat(no_control),
    lambda: frw_a2_a6_stat(no_control, basis[:n], basis_d[:n], y[:n], re75[:n]),
  )
  for build in builders:
    with pytest.raises(ValueError, match='control'):
      build()


def test_a2_a6_rejects_a_y_that_is_not_finite(frame, y, basis, basis_d, re75):
  for group in ('treated', 'control', 'comparison'):
    bad = y.copy()
    bad[np.flatnonzero(frame.get_column('group').eq(group).to_numpy())[3]] = np.nan
    with pytest.raises(ValueError, match=group):
      frw_a2_a6_stat(frame, basis, basis_d, bad, re75)


def test_a2_a6_rejects_arrays_that_do_not_match_the_frame(frame, y, basis, basis_d, re75):
  with pytest.raises(ValueError, match='y'):
    frw_a2_a6_stat(frame, basis, basis_d, y[:-1], re75)
  with pytest.raises(ValueError, match='re75'):
    frw_a2_a6_stat(frame, basis, basis_d, y, re75[:-1])
  with pytest.raises(ValueError, match='basis_d'):
    frw_a2_a6_stat(frame, basis, basis_d[:-1], y, re75)
  with pytest.raises(ValueError, match='basis'):
    frw_a2_a6_stat(frame, basis[:-1], basis_d, y, re75)
