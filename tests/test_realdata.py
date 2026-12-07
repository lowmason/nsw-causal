"""Tests for `realdata`, on synthetic frames in the shared schema. No real file is read."""

import hashlib
import zlib
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from nsw_causal import arms, nsw
from nsw_causal.arms import ArmFit
from nsw_causal.basis import phi
from nsw_causal.bootstrap import percentile_ci, stratified_bootstrap
from nsw_causal.calibrate import CalibrationError
from nsw_causal.design import CONFIG
from nsw_causal.realdata import (
  ARMS_BOOT,
  PRETREND_TERMS,
  REGION_DIGESTS,
  RegionDigestError,
  arm_stat,
  bootstrap_groups,
  load_region,
  near_treated,
  outcome_vector,
  outcomes_thousands,
  placebo_stat,
  pretrend_stat,
  retained_frame,
  summarize_boot,
)
from nsw_causal.trim import LogisticConvergenceError, MembershipFit, Region
from tests.conftest import RE78

SEED = 20261206
SIZES = {'treated': 32, 'control': 12, 'cps': 156}
DROPPED = {'treated': (0, 5), 'control': (3, 7), 'cps': (1, 2, 40, 41, 100, 155)}
KEPT = {sample: n - len(DROPPED[sample]) for sample, n in SIZES.items()}  # 30, 10, 150
GROUP_OF = {'treated': 'treated', 'control': 'control', 'cps': 'comparison', 'psid': 'comparison'}
KEYS = ('comparison', 'control', 'treated')


def make_covariates(sizes: dict[str, int], seed: int) -> pl.DataFrame:
  """Covariates in the shared schema of `nsw.load_covariates`; one distribution for every sample."""
  rng = np.random.default_rng(seed)
  frames = []
  for sample, n in sizes.items():
    re74 = np.where(rng.uniform(size=n) < 0.5, 0.0, rng.gamma(2.0, 3000.0, size=n))
    re75 = np.where(rng.uniform(size=n) < 0.5, 0.0, rng.gamma(2.0, 3000.0, size=n))
    frames.append(
      pl.DataFrame(
        {
          'sample': pl.Series([sample] * n, dtype=nsw.SAMPLE_DTYPE),
          's': pl.Series([int(sample in nsw.NSW_SAMPLES)] * n, dtype=pl.Int8),
          'a': pl.Series([int(sample == 'treated')] * n, dtype=pl.Int8),
          'age': rng.integers(18, 50, n).astype(np.float64),
          'educ': rng.integers(6, 16, n).astype(np.float64),
          'black': pl.Series(rng.integers(0, 2, n), dtype=pl.Int8),
          'hisp': pl.Series(rng.integers(0, 2, n), dtype=pl.Int8),
          'married': pl.Series(rng.integers(0, 2, n), dtype=pl.Int8),
          'nodegree': pl.Series(rng.integers(0, 2, n), dtype=pl.Int8),
          're74': re74,
          're75': re75,
          'u74': pl.Series(re74 == 0, dtype=pl.Int8),
          'u75': pl.Series(re75 == 0, dtype=pl.Int8),
          'row': pl.Series(np.arange(n), dtype=pl.UInt32),
        }
      )
    )
  return pl.concat(frames)


def make_region(covariates: pl.DataFrame, dropped: dict[str, tuple[int, ...]]) -> pl.DataFrame:
  rows = covariates.select('sample', 'row').to_dicts()
  kept = [r['row'] not in dropped.get(r['sample'], ()) for r in rows]
  return covariates.select('sample', 'row').with_columns(
    pl.Series('kept', kept, dtype=pl.Boolean),
    pl.Series('reason', ['retained' if k else 'dropped' for k in kept], dtype=pl.String),
  )


@pytest.fixture(scope='module')
def frame() -> pl.DataFrame:
  covariates = make_covariates(SIZES, SEED)
  return retained_frame(covariates, make_region(covariates, DROPPED))


def make_y(frame: pl.DataFrame, seed: int = 7) -> np.ndarray:
  """Outcomes in $1,000s for every retained man, controls included."""
  rng = np.random.default_rng(seed)
  return 1.0 + 0.3 * phi(frame, ('educ', 're74')).sum(axis=1) + rng.gamma(2.0, 2.0, frame.height)


def a_draw(frame: pl.DataFrame, seed: int) -> dict[str, np.ndarray]:
  """One stratified draw, built in a key order other than the sorted one."""
  rng = np.random.default_rng(seed)
  groups = bootstrap_groups(frame)
  return {
    k: rng.choice(groups[k], size=groups[k].size) for k in ('treated', 'control', 'comparison')
  }


def test_pins():
  # Freeze §5.4, typed out from the freeze text.
  assert REGION_DIGESTS == {
    'region_cps.parquet': 'ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8',
    'region_placebo_cps.parquet': (
      '481b4b574d786c77e30b35e164ee7a34abc208db02e7df64af1ddeb96044f2d1'
    ),
  }
  assert ARMS_BOOT == ('A0', 'A1', 'A2', 'A3', 'A4', 'A6')
  assert PRETREND_TERMS == (
    'age',
    'age2',
    'educ',
    'educ2',
    'black',
    'hisp',
    'married',
    'nodegree',
  )


# --- Region loading -------------------------------------------------------------------------


def _write_region(tmp_path: Path) -> tuple[Path, str, pl.DataFrame]:
  covariates = make_covariates({'treated': 3, 'control': 2, 'cps': 4}, 1)
  region = make_region(covariates, {'cps': (0,)})
  path = tmp_path / 'region.parquet'
  region.write_parquet(path)
  return path, hashlib.sha256(path.read_bytes()).hexdigest(), region


def test_load_region_rejects_digest_mismatch(tmp_path):
  path, digest, _ = _write_region(tmp_path)
  wrong = '0' * 64
  with pytest.raises(RegionDigestError) as error:
    load_region(path, wrong)
  assert digest in str(error.value)
  assert wrong in str(error.value)


def test_load_region_returns_region_columns(tmp_path):
  path, digest, region = _write_region(tmp_path)
  loaded = load_region(path, digest)
  assert loaded.columns == ['sample', 'row', 'kept', 'reason']
  assert loaded.equals(region)


# --- Retained frame and groups --------------------------------------------------------------


def test_retained_frame_keeps_sorts_and_groups():
  covariates = make_covariates(SIZES, SEED)
  region = make_region(covariates, DROPPED)
  shuffled = retained_frame(covariates.sample(fraction=1.0, shuffle=True, seed=3), region.reverse())
  assert shuffled.height == sum(KEPT.values())
  assert shuffled.equals(shuffled.sort('sample', 'row'))
  assert shuffled.get_column('group').dtype == pl.Enum(['treated', 'control', 'comparison'])
  for sample, rows in DROPPED.items():
    kept_rows = shuffled.filter(pl.col('sample').eq(sample)).get_column('row').to_list()
    assert not set(rows).intersection(kept_rows)
    assert len(kept_rows) == KEPT[sample]
  expected = [GROUP_OF[s] for s in shuffled.get_column('sample').cast(pl.String)]
  assert shuffled.get_column('group').cast(pl.String).to_list() == expected
  # The covariates come through unchanged.
  joined = covariates.join(shuffled.select('sample', 'row'), on=('sample', 'row')).sort(
    'sample', 'row'
  )
  assert shuffled.drop('group').equals(joined)


def test_retained_frame_maps_psid_to_comparison():
  covariates = make_covariates({'treated': 2, 'control': 2, 'psid': 3}, 2)
  out = retained_frame(covariates, make_region(covariates, {'psid': (1,)}))
  assert out.filter(pl.col('sample').eq('psid')).get_column('group').to_list() == ['comparison'] * 2


def test_retained_frame_rejects_kept_men_without_covariates():
  covariates = make_covariates({'treated': 2, 'control': 2, 'cps': 3}, 2)
  region = make_region(covariates, {})
  with pytest.raises(ValueError, match='covariate rows'):
    retained_frame(covariates.filter(pl.col('row').ne(2)), region)


def test_bootstrap_groups_keys_and_order(frame):
  groups = bootstrap_groups(frame)
  assert set(groups) == {'treated', 'control', 'comparison'}
  for key, positions in groups.items():
    assert np.all(np.diff(positions) > 0)
    assert frame[positions].get_column('group').eq(key).all()
  everything = np.concatenate(list(groups.values()))
  assert everything.size == frame.height
  assert np.array_equal(np.sort(everything), np.arange(frame.height))
  assert {k: v.size for k, v in groups.items()} == {
    'treated': KEPT['treated'],
    'control': KEPT['control'],
    'comparison': KEPT['cps'],
  }


def test_bootstrap_groups_rejects_an_empty_group(frame):
  with pytest.raises(ValueError, match='control'):
    bootstrap_groups(frame.filter(pl.col('group').ne('control')))


# --- Outcomes -------------------------------------------------------------------------------


def _log_rows(root: Path) -> list[str]:
  path = root / nsw.ACCESS_LOG
  if not path.exists():
    return []
  return [line for line in path.read_text().splitlines()[2:] if line.strip()]


@pytest.mark.parametrize('samples', [('treated', 'control'), ('control',), 'control'])
def test_outcomes_helper_refuses_control(fake_root, samples):
  (fake_root / nsw.FREEZE_FILE).write_text('frozen\n')
  with pytest.raises(ValueError, match='control'):
    outcomes_thousands(samples, 'step 3 estimates', root=fake_root)
  assert _log_rows(fake_root) == []


def test_outcomes_helper_refuses_a_purpose_naming_the_controls(fake_root):
  (fake_root / nsw.FREEZE_FILE).write_text('frozen\n')
  with pytest.raises(ValueError, match='purpose'):
    outcomes_thousands(['treated'], 'A5 Control mean', root=fake_root)
  assert _log_rows(fake_root) == []


def test_outcomes_in_thousands(fake_root):
  (fake_root / nsw.FREEZE_FILE).write_text('frozen\n')
  out = outcomes_thousands(['cps', 'treated'], 'step 3 estimates', root=fake_root)
  assert out.columns == ['sample', 'row', 'y']
  expected = [v / 1000 for v in RE78['treated'] + RE78['cps']]
  np.testing.assert_allclose(out.get_column('y').to_numpy(), expected, rtol=0, atol=1e-12)
  assert out.get_column('sample').cast(pl.String).to_list() == ['treated'] * 3 + ['cps'] * 3
  assert len(_log_rows(fake_root)) == 1


def test_outcomes_helper_lets_control_through_when_allowed(fake_root, monkeypatch):
  calls = []

  def fake_load(samples, purpose, root):
    calls.append((tuple(samples), purpose, root))
    return pl.DataFrame(
      {'sample': pl.Series(['control'], dtype=nsw.SAMPLE_DTYPE), 'row': [0], 're78': [2500.0]},
      schema_overrides={'row': pl.UInt32},
    )

  monkeypatch.setattr(nsw, 'load_outcomes', fake_load)
  out = outcomes_thousands(['control'], 'step 6 benchmark', allow_control=True, root=fake_root)
  assert calls == [(('control',), 'step 6 benchmark', fake_root)]
  assert out.get_column('y').to_list() == [2.5]


def test_outcome_vector_nan_for_missing(frame):
  y = make_y(frame)
  outcomes = (
    frame.select('sample', 'row')
    .with_columns(pl.Series('y', y))
    .filter(pl.col('sample').ne('control'))
    .sample(fraction=1.0, shuffle=True, seed=11)
  )
  out = outcome_vector(frame, outcomes)
  is_control = frame.get_column('group').eq('control').to_numpy()
  assert np.isnan(out[is_control]).all()
  np.testing.assert_array_equal(out[~is_control], y[~is_control])


def test_outcome_vector_rejects_duplicate_rows(frame):
  outcomes = frame.select('sample', 'row').with_columns(pl.lit(1.0).alias('y'))
  with pytest.raises(ValueError, match='once'):
    outcome_vector(frame, pl.concat([outcomes, outcomes.head(1)]))
  # The same man twice with two different outcomes is a duplicate too.
  conflicting = outcomes.head(1).with_columns(pl.lit(2.0).alias('y'))
  with pytest.raises(ValueError, match='once'):
    outcome_vector(frame, pl.concat([outcomes, conflicting]))


# --- The step-3 and step-6 statistic --------------------------------------------------------


def _assert_same(a: dict[str, float], b: dict[str, float]) -> None:
  assert a.keys() == b.keys()
  for key in a:
    np.testing.assert_equal(a[key], b[key], err_msg=key)


def test_arm_stat_ignores_control_outcomes(frame):
  y = make_y(frame)
  is_control = frame.get_column('group').eq('control').to_numpy()
  y_nan, y_big = y.copy(), y.copy()
  y_nan[is_control] = np.nan
  y_big[is_control] = 1e9
  stat_nan, stat_big = arm_stat(frame, y_nan), arm_stat(frame, y_big)
  for draw in (bootstrap_groups(frame), a_draw(frame, 1), a_draw(frame, 2)):
    out = stat_nan(draw)
    assert all(np.isfinite(v) for v in out.values()), out
    _assert_same(out, stat_big(draw))


def test_arm_stat_benchmark_identity(frame):
  y = make_y(frame)
  stat = arm_stat(frame, y, with_benchmark=True)
  for draw in (bootstrap_groups(frame), a_draw(frame, 3)):
    out = stat(draw)
    assert abs(out['b_A2'] - (out['ybar_c'] - out['cm_A2'])) <= 1e-12


def test_arm_stat_benchmark_columns(frame):
  y = make_y(frame)
  draw = a_draw(frame, 4)
  out = arm_stat(frame, y, with_benchmark=True)(draw)
  ybar_c = y[draw['control']].mean()
  assert out['ybar_c'] == pytest.approx(ybar_c, abs=1e-12)
  assert out['bench'] == pytest.approx(out['ybar_t'] - ybar_c, abs=1e-12)
  for arm in ARMS_BOOT:
    assert out[f'b_{arm}'] == pytest.approx(out[f'att_{arm}'] - out['bench'], abs=1e-12)
  plain = arm_stat(frame, y)(draw)
  assert not {'ybar_c', 'bench', 'bench_adj'}.intersection(plain)
  assert not [k for k in plain if k.startswith('b_')]


def test_arm_stat_matches_direct_arm_calls(frame):
  y = make_y(frame)
  draw = a_draw(frame, 5)
  out = arm_stat(frame, y)(draw)
  t, k = draw['treated'], draw['comparison']
  frame_t, frame_k = frame[t], frame[k]
  phi_t, phi_k = phi(frame_t, CONFIG.phi_terms), phi(frame_k, CONFIG.phi_terms)
  dy = y - frame.get_column('re75').to_numpy() / 1000
  expected = {
    'A0': arms.a0_unweighted(y[k]),
    'A1': arms.a1_linear(phi_t, phi_k, y[k]),
    'A2': arms.a2_odds(phi_t, phi_k, y[k]),
    'A3': arms.a3_calibration(frame_t, frame_k, y[k], CONFIG.phi_terms),
    'A4': arms.a4_augmented(phi_t, phi_k, y[k]),
    'A6': arms.a6_cdid(phi(frame_t, CONFIG.phi_d_terms), phi(frame_k, CONFIG.phi_d_terms), dy[k]),
  }
  assert out['ybar_t'] == pytest.approx(y[t].mean(), abs=1e-12)
  assert out['ybar_t_dy'] == pytest.approx(dy[t].mean(), abs=1e-12)
  for arm, fit in expected.items():
    assert out[f'cm_{arm}'] == pytest.approx(fit.control_mean, abs=A2_ATOL), arm
    level = out['ybar_t_dy'] if arm == 'A6' else out['ybar_t']
    assert out[f'att_{arm}'] == pytest.approx(level - fit.control_mean, abs=A2_ATOL), arm
    assert out[f'fail_{arm}'] == 0.0
  assert out['a3_dropped'] == 0.0


def test_arm_stat_subset_of_arms(frame):
  out = arm_stat(frame, make_y(frame), arms=('A0', 'A2'))(bootstrap_groups(frame))
  arm_keys = {k for k in out if k.split('_', 1)[0] in ('cm', 'att', 'fail')}
  assert arm_keys == {'cm_A0', 'att_A0', 'fail_A0', 'cm_A2', 'att_A2', 'fail_A2'}
  assert 'a3_dropped' not in out


def test_arm_stat_fingerprint(frame):
  draw = a_draw(frame, 6)
  out = arm_stat(frame, make_y(frame), arms=('A0',))(draw)
  joined = np.concatenate([draw[key] for key in KEYS]).astype(np.int64)
  assert out['fingerprint'] == float(zlib.crc32(joined.tobytes()))
  swapped = dict(draw, control=draw['control'][::-1])
  assert arm_stat(frame, make_y(frame), arms=('A0',))(swapped)['fingerprint'] != out['fingerprint']


def test_arm_stat_bench_adj_is_the_regression_coefficient(frame):
  tau = 1.75
  basis = phi(frame, CONFIG.phi_terms)
  beta = np.linspace(-0.5, 0.5, basis.shape[1])
  y = basis @ beta + tau * frame.get_column('a').to_numpy()
  stat = arm_stat(frame, y, arms=('A0',), with_benchmark=True)
  for draw in (bootstrap_groups(frame), a_draw(frame, 8)):
    assert stat(draw)['bench_adj'] == pytest.approx(tau, abs=1e-8)
  # With noise, it is the least-squares coefficient on A among the NSW men only.
  y = y + np.random.default_rng(9).normal(size=y.size)
  draw = a_draw(frame, 10)
  nsw_rows = np.concatenate([draw['treated'], draw['control']])
  design = np.column_stack([frame.get_column('a').to_numpy()[nsw_rows], basis[nsw_rows]])
  coef = np.linalg.lstsq(design, y[nsw_rows], rcond=None)[0][0]
  out = arm_stat(frame, y, arms=('A0',), with_benchmark=True)(draw)
  assert out['bench_adj'] == pytest.approx(coef, abs=1e-8)


def test_arm_stat_rejects_missing_outcomes_outside_control(frame):
  y = make_y(frame)
  y[bootstrap_groups(frame)['comparison'][3]] = np.nan
  with pytest.raises(ValueError, match='comparison'):
    arm_stat(frame, y)
  y = make_y(frame)
  y[bootstrap_groups(frame)['control'][0]] = np.nan
  arm_stat(frame, y)
  with pytest.raises(ValueError, match='control'):
    arm_stat(frame, y, with_benchmark=True)


def test_failed_arm_counted_not_dropped(frame, monkeypatch):
  y = make_y(frame)
  stat = arm_stat(frame, y)
  point = stat(bootstrap_groups(frame))
  real = arms.a3_calibration
  calls = []

  def every_second(*args, **kwargs):
    calls.append(1)
    if len(calls) % 2 == 0:
      raise CalibrationError('synthetic failure')
    return real(*args, **kwargs)

  monkeypatch.setattr(arms, 'a3_calibration', every_second)
  draws = stratified_bootstrap(bootstrap_groups(frame), stat, 10, seed=20261209)
  att_a3 = draws.get_column('att_A3').to_numpy()
  assert np.isnan(att_a3[1::2]).all()
  assert np.isfinite(att_a3[0::2]).all()
  assert draws.get_column('fail_A3').to_list() == [0.0, 1.0] * 5
  assert np.isnan(draws.get_column('cm_A3').to_numpy()[1::2]).all()
  assert not draws.get_column('att_A2').is_nan().any()
  summary = summarize_boot(point, draws, ['att_A3', 'att_A2'])
  assert summary.get_column('n_failed').to_list() == [5, 0]


def test_arm_stat_reports_a3_drops(frame, monkeypatch):
  def dropping(frame_t, frame_c, y_c, terms):
    return ArmFit('A3', 0.0, None, 0.0, {'dropped': ['re75_2', 're74_2']})

  monkeypatch.setattr(arms, 'a3_calibration', dropping)
  out = arm_stat(frame, make_y(frame), arms=('A3',))(bootstrap_groups(frame))
  assert out['a3_dropped'] == 2.0


def test_arm_stat_logistic_failure_hits_one_arm(frame, monkeypatch):
  def fails(*args, **kwargs):
    raise LogisticConvergenceError('synthetic separation')

  monkeypatch.setattr(arms, 'a6_cdid', fails)
  out = arm_stat(frame, make_y(frame))(bootstrap_groups(frame))
  assert np.isnan(out['cm_A6']) and np.isnan(out['att_A6']) and out['fail_A6'] == 1.0
  assert all(np.isfinite(out[f'att_{arm}']) for arm in ARMS_BOOT if arm != 'A6')


# --- Placebo and pre-trend ------------------------------------------------------------------


# The logistic solver stops at a log-odds tolerance of 1e-8 (`trim.LOGIT_ATOL`), and slicing the
# basis before or after `phi` changes the floating-point path, so A2 values agree to about 1e-9.
A2_ATOL = 1e-7


def _weighted_contrast(frame, draw, outcome, terms):
  t, k = draw['treated'], draw['comparison']
  fit = arms.a2_odds(phi(frame[t], terms), phi(frame[k], terms), outcome[k])
  return outcome[t].mean() - fit.control_mean


def test_placebo_stat_matches_direct_calls(frame):
  draw = a_draw(frame, 12)
  out = placebo_stat(frame)(draw)
  re75 = frame.get_column('re75').to_numpy() / 1000
  expected = _weighted_contrast(frame, draw, re75, CONFIG.phi_d_terms)
  assert out['delta_p'] == pytest.approx(expected, abs=A2_ATOL)
  exp_p = re75[draw['treated']].mean() - re75[draw['control']].mean()
  assert out['exp_p'] == pytest.approx(exp_p, abs=1e-12)
  assert out['fail_A2'] == 0.0


def test_pretrend_stat_matches_direct_calls(frame):
  draw = a_draw(frame, 13)
  out = pretrend_stat(frame)(draw)
  change = (frame.get_column('re75').to_numpy() - frame.get_column('re74').to_numpy()) / 1000
  expected = _weighted_contrast(frame, draw, change, PRETREND_TERMS)
  assert out['pretrend'] == pytest.approx(expected, abs=A2_ATOL)
  assert out['fail_pretrend'] == 0.0


def test_placebo_and_pretrend_failures_give_nan(frame, monkeypatch):
  def fails(*args, **kwargs):
    raise LogisticConvergenceError('synthetic separation')

  monkeypatch.setattr(arms, 'a2_odds', fails)
  groups = bootstrap_groups(frame)
  placebo = placebo_stat(frame)(groups)
  assert np.isnan(placebo['delta_p']) and placebo['fail_A2'] == 1.0
  assert np.isfinite(placebo['exp_p'])
  pretrend = pretrend_stat(frame)(groups)
  assert np.isnan(pretrend['pretrend']) and pretrend['fail_pretrend'] == 1.0


# --- Summaries ------------------------------------------------------------------------------


def test_summarize_boot():
  values = np.array([3.0, 1.0, np.nan, 4.0, 1.5, 9.0, 2.6, np.nan, 5.0, 3.5])
  draws = pl.DataFrame({'rep': np.arange(10), 'x': values, 'z': np.full(10, np.nan)})
  out = summarize_boot({'x': 2.5, 'z': 0.0}, draws, ['z', 'x'])
  assert out.columns == ['column', 'point', 'lo90', 'hi90', 'lo95', 'hi95', 'n_failed', 'boot_sd']
  assert out.get_column('column').to_list() == ['z', 'x']
  x = out.row(1, named=True)
  finite = values[np.isfinite(values)]
  assert x['point'] == 2.5
  assert (x['lo90'], x['hi90']) == percentile_ci(finite, 0.90)
  assert (x['lo95'], x['hi95']) == percentile_ci(finite, 0.95)
  assert x['n_failed'] == 2
  assert x['boot_sd'] == pytest.approx(finite.std(ddof=1))
  z = out.row(0, named=True)
  assert z['n_failed'] == 10
  assert all(np.isnan(z[k]) for k in ('lo90', 'hi90', 'lo95', 'hi95', 'boot_sd'))


# --- Near-treated comparison men (freeze §3.5) ----------------------------------------------


def test_near_treated_uses_linear_quantile():
  # Retained NSW scores 0.125, 0.25, 0.375, 0.5: the linear 25th percentile is 0.21875, the
  # nearest 0.25. The dropped NSW man (0.0625) must not enter the cut: with him it is 0.125.
  men = [
    ('treated', 0, 0.125, True),
    ('treated', 1, 0.375, True),
    ('treated', 2, 0.0625, False),
    ('control', 0, 0.25, True),
    ('control', 1, 0.5, True),
    ('cps', 0, 0.22, True),  # in with 'linear', out with 'nearest'
    ('cps', 1, 0.6, True),
    ('cps', 2, 0.9, False),  # not retained
    ('cps', 3, 0.15, True),  # below the linear cut, above the cut with the dropped man
    ('cps', 4, 0.21875, True),  # exactly at the cut: in
    ('psid', 0, 0.7, True),  # another comparison sample
  ]
  order = [4, 9, 0, 7, 2, 10, 5, 1, 8, 3, 6]  # fit rows in another order than the region's
  rows = pl.DataFrame(
    {
      'sample': pl.Series([men[i][0] for i in order], dtype=nsw.SAMPLE_DTYPE),
      'row': pl.Series([men[i][1] for i in order], dtype=pl.UInt32),
    }
  )
  mean = np.array([men[i][2] for i in order])
  fit = MembershipFit(draws=mean[None, :], mean=mean, rows=rows, settings={})
  keep = pl.DataFrame(
    {
      'sample': pl.Series([m[0] for m in men], dtype=nsw.SAMPLE_DTYPE),
      'row': pl.Series([m[1] for m in men], dtype=pl.UInt32),
      'kept': [m[3] for m in men],
      'reason': ['x'] * len(men),
    }
  )
  region = Region(keep=keep, c=0.9, q=0.5, seed=1)
  out = near_treated(fit, region, 'cps')
  assert out.columns == ['sample', 'row']
  assert out.get_column('sample').cast(pl.String).to_list() == ['cps'] * 3
  assert out.get_column('row').to_list() == [0, 1, 4]
  assert near_treated(fit, region, 'psid').get_column('row').to_list() == [0]
  assert near_treated(fit, region, 'cps', quantile=0.75).get_column('row').to_list() == [1]


def test_arm_stat_rejects_bad_inputs(frame):
  y = make_y(frame)
  with pytest.raises(ValueError, match='A5'):
    arm_stat(frame, y, arms=('A0', 'A5'))
  with pytest.raises(ValueError, match='shape'):
    arm_stat(frame, y[:-1])


def test_near_treated_rejects_bad_inputs():
  rows = pl.DataFrame(
    {
      'sample': pl.Series(['treated', 'control', 'cps'], dtype=nsw.SAMPLE_DTYPE),
      'row': pl.Series([0, 0, 0], dtype=pl.UInt32),
    }
  )
  mean = np.array([0.5, 0.5, 0.5])
  fit = MembershipFit(draws=mean[None, :], mean=mean, rows=rows, settings={})
  keep = rows.with_columns(pl.lit(True).alias('kept'), pl.lit('x').alias('reason'))
  with pytest.raises(ValueError, match='comparison'):
    near_treated(fit, Region(keep=keep, c=0.9, q=0.5, seed=1), 'control')
  other = Region(keep=keep.with_columns(pl.col('row').add(1)), c=0.9, q=0.5, seed=1)
  with pytest.raises(ValueError, match='same men'):
    near_treated(fit, other, 'cps')
