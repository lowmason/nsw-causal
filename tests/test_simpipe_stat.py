"""Phase 2 of Stage 6: the pipeline statistic and one replication's rows (synthetic frames only).

The region is built by hand with `trim._build_region` (no BART). The draws come from
`simulate_low.draw_scaled` on the synthetic `frame3000`, so no outcome file is read.
"""

import dataclasses
import math

import numpy as np
import polars as pl
import pytest

import nsw_causal.arms as arms
from nsw_causal import realdata, sensitivity, trim
from nsw_causal.basis import phi
from nsw_causal.bootstrap import percentile_ci, stratified_bootstrap
from nsw_causal.design import CONFIG
from nsw_causal.intervals import LEVELS, METHODS, acceleration, bca_ci, studentized_ci
from nsw_causal.realdata import bootstrap_groups
from nsw_causal.simpipe_stat import (
  ARMS6,
  FAILURES,
  G10_SHARE,
  MARGINS,
  ROW_COLUMNS,
  WITHHELD,
  EmptyGroupError,
  influence_terms,
  make_stat,
  replication_rows,
  sim_retained_frame,
  verdict_columns,
)
from nsw_causal.simpipe_trim import bart_frame
from nsw_causal.simrun import ARM_FAILURES, COVARIATES
from nsw_causal.simulate import SimData
from nsw_causal.simulate_low import arm_split, draw_scaled
from nsw_causal.verdicts import DELTA

N_BOOT = 20
META = {'scenario': 'a_low', 'k': 1.5, 'rep': 3, 'q': 0.5}


def _region(covariates: pl.DataFrame, s: np.ndarray, seed: int = 1) -> trim.Region:
  """No NSW drops; comparison men with a uniform mean below 0.5 fall under the NSW floor."""
  rows = bart_frame(covariates, s).select('sample', 'row')
  mean = np.where(s, 0.5, np.random.default_rng(seed).uniform(size=s.size))
  return trim._build_region(rows, np.zeros(s.size, dtype=bool), mean, 0.9, 0.5, seed)


@pytest.fixture(scope='module')
def sim_inputs(frame3000):
  covariates = frame3000.select(COVARIATES)
  data = draw_scaled(covariates, np.random.default_rng(11), 'a', 1.0)
  treated = arm_split(data.s, np.random.SeedSequence(12))
  return covariates, data, treated, _region(covariates, data.s)


@pytest.fixture(scope='module')
def sim_frame(sim_inputs):
  frame, y, _ = sim_retained_frame(*sim_inputs)
  return frame, y


def first_draw(frame: pl.DataFrame, seed: int) -> dict[str, np.ndarray]:
  """The draw `stratified_bootstrap` gives replicate 0, captured from the resampler itself."""
  seen = []

  def capture(draw):
    seen.append(draw)
    return {}

  stratified_bootstrap(bootstrap_groups(frame), capture, 1, seed=seed)
  return seen[0]


def _full(frame: pl.DataFrame) -> dict[str, np.ndarray]:
  return bootstrap_groups(frame)


def _a2_only_failing(monkeypatch, fail_on: set[int]):
  """Patch `arms.a2_odds` so that A2's n-th call (1-based; A6's calls not counted) raises."""
  real = arms.a2_odds
  width = len(CONFIG.phi_terms) + 1
  calls = {'n': 0}

  def fake(phi_t, phi_c, y_c):
    if phi_t.shape[1] == width:
      calls['n'] += 1
      if calls['n'] in fail_on:
        raise trim.LogisticConvergenceError('forced')
    return real(phi_t, phi_c, y_c)

  monkeypatch.setattr(arms, 'a2_odds', fake)


# --- plan tests ---------------------------------------------------------------------------------


def test_stat_matches_arm_stat(sim_frame):  # fixture: a small sim_retained_frame and y
  frame, y = sim_frame
  stat, _ = make_stat(frame, y)
  ref = realdata.arm_stat(frame, y, ('A2', 'A6'), with_benchmark=True)
  draw = first_draw(frame, seed=5)  # the draw stratified_bootstrap gives replicate 0
  got, want = stat(draw), ref(draw)
  for key in ('bench', 'att_A2', 'att_A6', 'b_A2', 'b_A6'):
    assert got[key] == pytest.approx(want[key], abs=1e-12)


def test_msm_matches_collect_replicates(sim_frame):
  frame, y = sim_frame
  stat, finish = make_stat(frame, y)
  stratified_bootstrap(bootstrap_groups(frame), stat, 20, seed=5)
  got, want = finish(), sensitivity.collect_replicates(frame, y, seed=5, n_boot=20)
  assert got.failed == want.failed and np.array_equal(got.ybar_t, want.ybar_t)
  assert all(np.array_equal(a, b) for a, b in zip(got.odds, want.odds, strict=True))


def test_se_matches_arms_att(sim_frame):
  frame, y = sim_frame
  stat, _ = make_stat(frame, y)
  g = _full(frame)
  out = stat(g)
  t, k = g['treated'], g['comparison']
  basis = phi(frame, CONFIG.phi_terms)
  basis_d = phi(frame, CONFIG.phi_d_terms)
  re75 = frame.get_column('re75').to_numpy() / 1000.0
  fit2 = arms.a2_odds(basis[t], basis[k], y[k])
  assert out['se_A2'] == pytest.approx(arms.att(y[t], fit2)[1], rel=1e-12)
  fit6 = arms.a6_cdid(basis_d[t], basis_d[k], y[k] - re75[k])
  assert out['se_A6'] == pytest.approx(arms.att(y[t] - re75[t], fit6)[1], rel=1e-12)
  assert out['att_A6'] == pytest.approx(arms.att(y[t] - re75[t], fit6)[0], rel=1e-12)
  assert out['fail_A2'] == 0.0 and out['fail_A6'] == 0.0


def test_bias_se_formula(sim_frame):
  frame, y = sim_frame
  stat, _ = make_stat(frame, y)
  g = _full(frame)
  out = stat(g)
  t, c, k = g['treated'], g['control'], g['comparison']
  basis = phi(frame, CONFIG.phi_terms)
  basis_d = phi(frame, CONFIG.phi_d_terms)
  re75 = frame.get_column('re75').to_numpy() / 1000.0
  se_if2 = arms.a2_odds(basis[t], basis[k], y[k]).se_if
  se_if6 = arms.a6_cdid(basis_d[t], basis_d[k], y[k] - re75[k]).se_if
  var_c = y[c].var(ddof=1) / c.size
  var_r = re75[t].var(ddof=1) / t.size
  assert out['se_b_A2'] == pytest.approx(math.sqrt(var_c + se_if2**2), rel=1e-12)
  assert out['se_b_A6'] == pytest.approx(math.sqrt(var_c + var_r + se_if6**2), rel=1e-12)


def test_influence_terms_bias_a2(sim_frame):
  frame, y = sim_frame
  g = _full(frame)
  t, c, k = g['treated'], g['control'], g['comparison']
  d = influence_terms(frame, y, 'A2', 'bias')
  assert d.shape == (frame.height,)
  assert d[c].sum() == pytest.approx(0.0, abs=1e-12)
  assert np.allclose(d[c], (y[c] - y[c].mean()) / c.size, rtol=0, atol=1e-15)
  fit = arms.a2_odds(phi(frame, CONFIG.phi_terms)[t], phi(frame, CONFIG.phi_terms)[k], y[k])
  assert np.allclose(d[k], -fit.weights * (y[k] - fit.control_mean), rtol=0, atol=1e-15)
  assert np.all(d[t] == 0.0)


def test_failed_refit_is_nan_not_a_stop(sim_frame, monkeypatch):
  frame, y = sim_frame
  _a2_only_failing(monkeypatch, {3})
  stat, finish = make_stat(frame, y)
  draws = stratified_bootstrap(bootstrap_groups(frame), stat, 5, seed=5)
  row = draws.row(2, named=True)
  assert row['fail_A2'] == 1.0 and math.isnan(row['att_A2'])
  assert math.isnan(row['b_A2']) and math.isnan(row['se_A2']) and math.isnan(row['se_b_A2'])
  assert row['fail_A6'] == 0.0 and math.isfinite(row['att_A6'])
  assert draws.get_column('fail_A2').to_list() == [0.0, 0.0, 1.0, 0.0, 0.0]
  assert finish().failed == (2,)
  assert len(finish().odds) == 4


def _cases(pct95, pct90, others=None):
  others = others or {95: pct95, 90: pct90}
  b_ci = {'pct': {0.95: pct95, 0.90: pct90}}
  for method in ('stud', 'bca'):
    b_ci[method] = {0.95: others[95], 0.90: others[90]}
  return b_ci


def _vc(b_ci, *, bench=1.0, bench_ci=(0.0, 2.0), est=1.5, b_draws=None, n_failed=0, n_boot=999):
  b_draws = np.linspace(-1.0, 1.0, 50) if b_draws is None else b_draws
  return verdict_columns(1.0, b_ci, bench, bench_ci, est, b_draws, n_failed, n_boot)


def test_verdict_columns_match_frozen_cases():
  out = _vc(_cases((0.1, 2.0), (0.5, 1.5)))
  assert out['verdict_pct_frozen'] == 'inconsistent + agrees within delta'
  assert out['verdict_pct_net'] == 'inconsistent'
  assert out['verdict_pct_sign'] == 'inconsistent'
  wide = _vc(_cases((-5.0, 5.0), (-3.4, 3.4)))
  assert wide['verdict_pct_frozen'] == 'agrees within delta'
  assert wide['verdict_pct_net'] == 'inconclusive'


def test_verdict_columns_unformed_readings():
  b_ci = _cases((0.1, 2.0), (0.5, 1.5))
  out = _vc(b_ci, bench=math.nan)
  for method in METHODS:
    assert out[f'verdict_{method}_sign'] is None
    assert out[f'verdict_{method}_frozen'] == 'inconsistent + agrees within delta'
  one = _vc(b_ci, b_draws=np.array([1.0, math.nan, math.nan]))
  assert one['std_diff'] is None and one['std_diff_agrees'] is None
  flat = _vc(b_ci, b_draws=np.full(10, 0.7))
  assert flat['std_diff'] is None and flat['std_diff_agrees'] is None


def test_ci_lambda_at_one_is_percentile(sim_frame):
  frame, y = sim_frame
  stat, finish = make_stat(frame, y)
  draws = stratified_bootstrap(bootstrap_groups(frame), stat, N_BOOT, seed=5)
  att = draws.get_column('att_A2').to_numpy()
  want = percentile_ci(att[np.isfinite(att)], 0.95)
  assert sensitivity.ci_lambda(finish(), 1.0) == pytest.approx(want, abs=1e-12)


def test_verdict_columns_g10():
  b_ci = _cases((0.1, 2.0), (0.5, 1.5))
  out = _vc(b_ci, n_failed=10, n_boot=999)
  verdicts = {key: value for key, value in out.items() if key.startswith('verdict_')}
  assert len(verdicts) == len(METHODS) * len(MARGINS)
  assert all(value == WITHHELD for value in verdicts.values())
  ok = _vc(b_ci, n_failed=9, n_boot=999)
  assert all(v != WITHHELD for k, v in ok.items() if k.startswith('verdict_'))


def test_empty_control_group_is_a_failure(frame3000):
  covariates = frame3000.select(COVARIATES)
  data = draw_scaled(covariates, np.random.default_rng(11), 'a', 1.0)
  treated = data.s.copy()  # every member treated: no experimental control left
  rows = replication_rows(META, covariates, data, treated, _region(covariates, data.s), 5, 1)
  assert [row['arm'] for row in rows] == list(ARMS6)
  for row in rows:
    assert row['error'].startswith('EmptyGroupError: ')
    assert row['estimate'] is None and row['bench'] is None


def test_overlap_failure_rows(frame3000):
  covariates = frame3000.select(COVARIATES)
  data = draw_scaled(covariates, np.random.default_rng(11), 'a', 1.0)
  treated = arm_split(data.s, np.random.SeedSequence(12))
  rows = replication_rows(META, covariates, data, treated, None, 5, 1)
  assert len(rows) == 2 and [row['arm'] for row in rows] == list(ARMS6)
  for row in rows:
    assert tuple(row) == ROW_COLUMNS
    assert row['error'].startswith('OverlapError')
    assert row['estimate'] is None and row['tau_r'] is None
    assert {key: row[key] for key in META} == META


def test_replication_rows_columns(sim_inputs):
  rows = replication_rows(META, *sim_inputs, N_BOOT, 7)
  assert [row['arm'] for row in rows] == list(ARMS6)
  for row in rows:
    assert tuple(row) == ROW_COLUMNS
    assert row['error'] is None
  a2, a6 = rows
  for lam in sensitivity.GRID:
    assert a6[f'cil_lo_{lam}'] is None and a6[f'cil_hi_{lam}'] is None
    assert math.isfinite(a2[f'cil_lo_{lam}']) and math.isfinite(a2[f'cil_hi_{lam}'])


# --- added tests --------------------------------------------------------------------------------


def test_constants():
  assert ARMS6 == ('A2', 'A6')
  assert G10_SHARE == 0.01
  assert WITHHELD == 'withheld (G10)'
  assert MARGINS == ('frozen', 'net', 'sign')
  assert FAILURES == (*ARM_FAILURES, trim.OverlapError, np.linalg.LinAlgError, EmptyGroupError)
  assert issubclass(EmptyGroupError, ValueError)


def test_row_columns_order():
  head = (
    'scenario', 'k', 'rep', 'q', 'arm', 'error', 'n_treated', 'n_control', 'n_comparison',
    'ess_a2', 'tau_r', 'bench', 'estimate', 'se', 'bias', 'se_bias', 'n_boot', 'n_boot_failed',
  )  # fmt: skip
  intervals = tuple(
    f'{m}_{t}_{lv}_{end}'
    for m in METHODS
    for t in ('est', 'bias')
    for lv in (90, 95)
    for end in ('lo', 'hi')
  )
  verdicts = tuple(f'verdict_{m}_{g}' for m in METHODS for g in MARGINS)
  readings = ('effect_in_ci', 'std_diff', 'std_diff_agrees')
  cil = tuple(f'cil_{end}_{lam}' for lam in sensitivity.GRID for end in ('lo', 'hi'))
  assert ROW_COLUMNS == head + intervals + verdicts + readings + cil
  assert len(set(ROW_COLUMNS)) == len(ROW_COLUMNS)


def test_sim_retained_frame_labels_and_outcomes(sim_inputs):
  covariates, data, treated, region = sim_inputs
  frame, y, tau_r = sim_retained_frame(covariates, data, treated, region)
  kept = region.keep.filter(pl.col('kept')).get_column('row').to_numpy()
  assert frame.height == kept.size
  assert frame.get_column('row').dtype == pl.UInt32
  assert frame.get_column('sample').dtype == realdata.nsw.SAMPLE_DTYPE
  assert frame.get_column('group').dtype == realdata.GROUP_DTYPE
  assert frame.equals(frame.sort('sample', 'row'))
  assert set(COVARIATES) <= set(frame.columns)
  rows = frame.get_column('row').to_numpy().astype(np.int64)
  sample = frame.get_column('sample').cast(pl.String).to_numpy()
  want = np.where(treated[rows], 'treated', np.where(data.s[rows], 'control', 'cps'))
  assert np.array_equal(sample, want)
  a = frame.get_column('a').to_numpy()
  assert np.array_equal(a, treated[rows].astype(a.dtype))
  # y: treated y1, control y0, comparison the recorded outcome.
  recorded = np.array(data.y1)
  recorded[~data.s] = data.y_obs_c
  recorded[data.s & ~treated] = data.y0[data.s & ~treated]
  assert np.array_equal(y, recorded[rows])
  members = data.s[rows]
  assert tau_r == pytest.approx(float((data.y1 - data.y0)[rows[members]].mean()), rel=1e-12)
  # The covariates follow the row.
  for col in COVARIATES:
    assert np.array_equal(
      frame.get_column(col).to_numpy(), covariates.get_column(col).to_numpy()[rows]
    )


def test_sim_retained_frame_y_obs_c_is_read(sim_inputs):
  """A comparison outcome that differs from y0 (a recorded shock) reaches y."""
  covariates, data, treated, region = sim_inputs
  shocked = SimData(
    s=data.s, y0=data.y0, y1=data.y1, y_obs_c=data.y_obs_c + 100.0, re75_obs=None, truth={}
  )
  frame, y, _ = sim_retained_frame(covariates, shocked, treated, region)
  base_frame, base_y, _ = sim_retained_frame(covariates, data, treated, region)
  k = bootstrap_groups(frame)['comparison']
  assert np.allclose(y[k], base_y[k] + 100.0)
  nsw = np.setdiff1d(np.arange(frame.height), k)
  assert np.array_equal(y[nsw], base_y[nsw])


def test_sim_retained_frame_uses_shocked_re75(sim_inputs):
  covariates, data, treated, region = sim_inputs
  re75 = covariates.get_column('re75').to_numpy() + 500.0
  shocked = SimData(s=data.s, y0=data.y0, y1=data.y1, y_obs_c=data.y_obs_c, re75_obs=re75, truth={})
  frame, _, _ = sim_retained_frame(covariates, shocked, treated, region)
  rows = frame.get_column('row').to_numpy().astype(np.int64)
  assert np.allclose(frame.get_column('re75').to_numpy(), re75[rows])


@pytest.mark.parametrize('empty', ['treated', 'control'])
def test_sim_retained_frame_empty_group(sim_inputs, empty):
  covariates, data, treated, region = sim_inputs
  mask = np.zeros_like(treated) if empty == 'treated' else data.s.copy()
  with pytest.raises(EmptyGroupError, match=empty):
    sim_retained_frame(covariates, data, mask, region)


def test_sim_retained_frame_empty_comparison(sim_inputs):
  covariates, data, treated, region = sim_inputs
  keep = region.keep.with_columns(
    pl.when(pl.col('sample').cast(pl.String).eq('cps')).then(False).otherwise(pl.col('kept'))
    .alias('kept')
  )  # fmt: skip
  bare = trim.Region(keep=keep, c=region.c, q=region.q, seed=region.seed)
  with pytest.raises(EmptyGroupError, match='comparison'):
    sim_retained_frame(covariates, data, treated, bare)


def test_influence_terms_est_a2(sim_frame):
  frame, y = sim_frame
  g = _full(frame)
  t, c, k = g['treated'], g['control'], g['comparison']
  d = influence_terms(frame, y, 'A2', 'est')
  basis = phi(frame, CONFIG.phi_terms)
  fit = arms.a2_odds(basis[t], basis[k], y[k])
  assert np.allclose(d[t], (y[t] - y[t].mean()) / t.size, rtol=0, atol=1e-15)
  assert np.allclose(d[k], -fit.weights * (y[k] - fit.control_mean), rtol=0, atol=1e-15)
  assert np.all(d[c] == 0.0)


def test_influence_terms_a6(sim_frame):
  frame, y = sim_frame
  g = _full(frame)
  t, c, k = g['treated'], g['control'], g['comparison']
  re75 = frame.get_column('re75').to_numpy() / 1000.0
  dy = y - re75
  basis_d = phi(frame, CONFIG.phi_d_terms)
  fit = arms.a6_cdid(basis_d[t], basis_d[k], dy[k])
  comparison = -fit.weights * (dy[k] - fit.control_mean)
  est = influence_terms(frame, y, 'A6', 'est')
  assert np.allclose(est[t], (dy[t] - dy[t].mean()) / t.size, rtol=0, atol=1e-15)
  assert np.allclose(est[k], comparison, rtol=0, atol=1e-15)
  assert np.all(est[c] == 0.0)
  bias = influence_terms(frame, y, 'A6', 'bias')
  assert np.allclose(bias[c], (y[c] - y[c].mean()) / c.size, rtol=0, atol=1e-15)
  assert np.allclose(bias[k], comparison, rtol=0, atol=1e-15)
  assert np.allclose(bias[t], -(re75[t] - re75[t].mean()) / t.size, rtol=0, atol=1e-15)


def test_influence_terms_rejects_unknown(sim_frame):
  frame, y = sim_frame
  with pytest.raises(ValueError):
    influence_terms(frame, y, 'A3', 'est')
  with pytest.raises(ValueError):
    influence_terms(frame, y, 'A2', 'other')


def test_verdict_columns_methods_and_margins_are_separate():
  b_ci = {
    'pct': {0.95: (0.1, 2.0), 0.90: (0.5, 1.5)},
    'stud': {0.95: (-5.0, 5.0), 0.90: (-3.4, 3.4)},
    'bca': {0.95: (math.nan, math.nan), 0.90: (0.5, 1.5)},
  }
  out = _vc(b_ci, bench=-2.0)
  assert out['verdict_pct_frozen'] == 'inconsistent + agrees within delta'
  assert out['verdict_pct_net'] == 'inconsistent'
  assert out['verdict_pct_sign'] == 'inconsistent + agrees within delta'  # |bench| = 2
  assert out['verdict_stud_frozen'] == 'agrees within delta'
  assert out['verdict_stud_net'] == 'inconclusive'
  assert out['verdict_stud_sign'] == 'inconclusive'
  for margin in MARGINS:
    assert out[f'verdict_bca_{margin}'] is None
  assert tuple(out) == (
    *(f'verdict_{m}_{g}' for m in METHODS for g in MARGINS),
    'effect_in_ci',
    'std_diff',
    'std_diff_agrees',
  )


def test_verdict_columns_net_margin_boundary():
  out = _vc(_cases((0.1, 2.0), (-1.35, 1.35)))
  assert out['verdict_pct_net'] == 'inconsistent + agrees within delta'
  assert out['verdict_pct_frozen'] == 'inconsistent + agrees within delta'
  past = _vc(_cases((0.1, 2.0), (-1.36, 1.35)))
  assert past['verdict_pct_net'] == 'inconsistent'
  assert DELTA == 3.4


def test_verdict_columns_g10_overrides_unformed():
  b_ci = _cases((math.nan, math.nan), (0.5, 1.5))
  out = _vc(b_ci, bench=math.nan, n_failed=11, n_boot=1000)
  assert all(out[f'verdict_{m}_{g}'] == WITHHELD for m in METHODS for g in MARGINS)
  ok = _vc(b_ci, bench=math.nan, n_failed=10, n_boot=1000)
  assert all(ok[f'verdict_{m}_{g}'] is None for m in METHODS for g in MARGINS)


def test_verdict_columns_readings():
  draws = np.array([0.5, 1.0, 1.5, math.nan, 2.0])
  out = verdict_columns(1.0, _cases((0.1, 2.0), (0.5, 1.5)), 1.0, (0.0, 2.0), 2.0, draws, 0, 999)
  sd = float(np.std([0.5, 1.0, 1.5, 2.0], ddof=1))
  assert out['std_diff'] == pytest.approx(1.0 / sd)
  assert out['std_diff_agrees'] is True
  assert out['effect_in_ci'] is True
  far = verdict_columns(9.0, _cases((0.1, 2.0), (0.5, 1.5)), 1.0, (0.0, 2.0), 2.01, draws, 0, 999)
  assert far['effect_in_ci'] is False
  assert far['std_diff'] == pytest.approx(9.0 / sd)
  assert far['std_diff_agrees'] is False
  nan_ci = verdict_columns(
    1.0, _cases((0.1, 2.0), (0.5, 1.5)), 1.0, (math.nan, 2.0), 1.0, draws, 0, 9
  )
  assert nan_ci['effect_in_ci'] is None


def _reference(frame, y, n_boot, seed):
  """The row values recomputed from the frozen pieces, for one arm at a time."""
  point_stat, _ = make_stat(frame, y)
  point = point_stat(_full(frame))
  stat, finish = make_stat(frame, y)
  draws = stratified_bootstrap(bootstrap_groups(frame), stat, n_boot, seed=seed)
  return point, draws, finish()


def test_replication_rows_values(sim_inputs):
  covariates, data, treated, region = sim_inputs
  frame, y, tau_r = sim_retained_frame(covariates, data, treated, region)
  point, draws, reps = _reference(frame, y, N_BOOT, 7)
  rows = replication_rows(META, covariates, data, treated, region, N_BOOT, 7)
  g = _full(frame)
  basis = phi(frame, CONFIG.phi_terms)
  ess = arms.kish_ess(
    arms.a2_odds(basis[g['treated']], basis[g['comparison']], y[g['comparison']]).weights
  )
  bench = draws.get_column('bench').to_numpy()
  for row in rows:
    arm = row['arm']
    assert {key: row[key] for key in META} == META
    assert (row['n_treated'], row['n_control'], row['n_comparison']) == tuple(
      g[key].size for key in ('treated', 'control', 'comparison')
    )
    assert row['ess_a2'] == pytest.approx(ess, rel=1e-12)
    assert row['tau_r'] == tau_r
    assert row['bench'] == point['bench']
    assert row['estimate'] == point[f'att_{arm}']
    assert row['se'] == point[f'se_{arm}']
    assert row['bias'] == point[f'b_{arm}']
    assert row['se_bias'] == point[f'se_b_{arm}']
    assert (row['n_boot'], row['n_boot_failed']) == (N_BOOT, 0)
    b_ci = {}
    for target, key, se_key in (('est', 'att', 'se'), ('bias', 'b', 'se_b')):
      d = draws.get_column(f'{key}_{arm}').to_numpy()
      s = draws.get_column(f'{se_key}_{arm}').to_numpy()
      p, se = point[f'{key}_{arm}'], point[f'{se_key}_{arm}']
      accel = acceleration(influence_terms(frame, y, arm, target))
      for level in LEVELS:
        lv = round(level * 100)
        want = {
          'pct': percentile_ci(d, level),
          'stud': studentized_ci(p, se, d, s, level),
          'bca': bca_ci(p, d, accel, level),
        }
        for method in METHODS:
          lo, hi = want[method]
          assert row[f'{method}_{target}_{lv}_lo'] == pytest.approx(lo, rel=1e-12)
          assert row[f'{method}_{target}_{lv}_hi'] == pytest.approx(hi, rel=1e-12)
          if target == 'bias':
            b_ci.setdefault(method, {})[level] = want[method]
    want_v = verdict_columns(
      point[f'b_{arm}'], b_ci, point['bench'], percentile_ci(bench, 0.95), point[f'att_{arm}'],
      draws.get_column(f'b_{arm}').to_numpy(), 0, N_BOOT,
    )  # fmt: skip
    assert {key: row[key] for key in want_v} == want_v
  for lam in sensitivity.GRID:
    lo, hi = sensitivity.ci_lambda(reps, lam)
    assert rows[0][f'cil_lo_{lam}'] == pytest.approx(lo, rel=1e-12)
    assert rows[0][f'cil_hi_{lam}'] == pytest.approx(hi, rel=1e-12)
  assert (
    rows[0]['cil_lo_3.0'] < rows[0]['cil_lo_1.0'] < rows[0]['cil_hi_1.0'] < rows[0]['cil_hi_3.0']
  )


def test_replication_rows_point_arm_failure(sim_inputs, monkeypatch):
  """A2 failing on the full groups gives an A2 error row; A6 still gets its row."""
  _a2_only_failing(monkeypatch, set(range(1, 10_000)))
  rows = replication_rows(META, *sim_inputs, 5, 7)
  a2, a6 = rows
  assert a2['error'] == 'LogisticConvergenceError: forced'
  assert a2['estimate'] is None and a2['ess_a2'] is None and a2['cil_lo_1.0'] is None
  assert tuple(a2) == ROW_COLUMNS
  assert a6['error'] is None and math.isfinite(a6['estimate'])
  assert a6['ess_a2'] is None


def test_replication_rows_counts_failed_replicates(sim_inputs, monkeypatch):
  """A2's 2nd call fails: the full-group point runs first, so that is replicate 0 of 5."""
  _a2_only_failing(monkeypatch, {2})
  rows = replication_rows(META, *sim_inputs, 5, 7)
  a2, a6 = rows
  assert a2['error'] is None
  assert (a2['n_boot'], a2['n_boot_failed']) == (5, 1)
  assert (a6['n_boot'], a6['n_boot_failed']) == (5, 0)
  assert all(a2[f'verdict_{m}_{g}'] == WITHHELD for m in METHODS for g in MARGINS)
  assert all(a6[f'verdict_{m}_{g}'] != WITHHELD for m in METHODS for g in MARGINS)
  assert math.isfinite(a2['cil_lo_1.0'])  # 4 kept replicates still form CI_Lambda
  assert math.isfinite(a2['pct_est_95_lo']) and math.isfinite(a2['pct_bias_90_hi'])
  assert math.isfinite(a2['stud_est_95_lo']) and math.isfinite(a2['bca_bias_95_hi'])


@pytest.mark.filterwarnings('error')
def test_replication_rows_zero_outcomes_do_not_raise(sim_inputs):
  """y all 0: A2's influence terms are all 0, so the BCa acceleration is NaN; BCa is null."""
  covariates, data, treated, region = sim_inputs
  zero = np.zeros_like(data.y0)
  flat = SimData(s=data.s, y0=zero, y1=zero, y_obs_c=zero[~data.s], re75_obs=None, truth={})
  rows = replication_rows(META, covariates, flat, treated, region, N_BOOT, 7)
  a2 = rows[0]
  assert a2['error'] is None and a2['estimate'] == 0.0
  for target in ('est', 'bias'):
    for lv in (90, 95):
      assert a2[f'bca_{target}_{lv}_lo'] is None and a2[f'bca_{target}_{lv}_hi'] is None
      assert a2[f'stud_{target}_{lv}_lo'] is None
      assert a2[f'pct_{target}_{lv}_lo'] == 0.0
  for margin in MARGINS:
    assert a2[f'verdict_bca_{margin}'] is None
    assert a2[f'verdict_stud_{margin}'] is None
  assert a2['verdict_pct_frozen'] == 'agrees within delta'
  assert a2['verdict_pct_sign'] is not None  # bench 0 is finite: sign margin 0
  assert a2['std_diff'] is None and a2['std_diff_agrees'] is None
  assert rows[1]['error'] is None and rows[1]['bca_est_95_lo'] is not None


def test_replication_rows_too_few_replicates_gives_null_intervals(sim_inputs, monkeypatch):
  """Every bootstrap A2 refit fails: no interval, no CI_Lambda, no raise."""
  covariates, data, treated, region = sim_inputs
  _a2_only_failing(monkeypatch, {2, 3, 4})  # call 1 is the full-group point; 2-4 the replicates
  rows = replication_rows(META, covariates, data, treated, region, 3, 7)
  a2 = rows[0]
  assert a2['error'] is None and a2['n_boot_failed'] == 3
  for method in METHODS:
    assert a2[f'{method}_est_95_lo'] is None and a2[f'{method}_bias_90_hi'] is None
  for lam in sensitivity.GRID:
    assert a2[f'cil_lo_{lam}'] is None and a2[f'cil_hi_{lam}'] is None
  assert a2['std_diff'] is None


def test_replication_rows_does_not_read_outcome_files(sim_inputs, monkeypatch):
  def boom(*args, **kwargs):
    raise AssertionError('an outcome was loaded')

  monkeypatch.setattr(realdata.nsw, 'load_outcomes', boom)
  rows = replication_rows(META, *sim_inputs, 3, 7)
  assert all(row['error'] is None for row in rows)


def test_other_errors_stop_the_run(sim_inputs, monkeypatch):
  def broken(*args, **kwargs):
    raise RuntimeError('a bug')

  monkeypatch.setattr(arms, 'a6_cdid', broken)
  with pytest.raises(RuntimeError, match='a bug'):
    replication_rows(META, *sim_inputs, 3, 7)


def test_linalg_error_is_a_failed_replication(sim_inputs, monkeypatch):
  def singular(*args, **kwargs):
    raise np.linalg.LinAlgError('singular')

  monkeypatch.setattr(arms, 'a6_cdid', singular)
  rows = replication_rows(META, *sim_inputs, 3, 7)
  assert all(row['error'] == 'LinAlgError: singular' for row in rows)


def test_verdict_columns_effect_uses_the_estimate():
  """effect_in_ci reads the arm's effect estimate, not its bias."""
  b_ci = _cases((0.1, 2.0), (0.5, 1.5))
  draws = np.linspace(-1.0, 1.0, 50)
  out = verdict_columns(1.0, b_ci, 1.0, (0.0, 2.0), 2.5, draws, 0, 999)
  assert out['effect_in_ci'] is False
  inside = verdict_columns(5.0, b_ci, 1.0, (0.0, 2.0), 0.5, draws, 0, 999)
  assert inside['effect_in_ci'] is True


def test_verdict_columns_two_finite_draws_form_std_diff():
  b_ci = _cases((0.1, 2.0), (0.5, 1.5))
  out = verdict_columns(1.0, b_ci, 1.0, (0.0, 2.0), 1.0, np.array([0.0, math.nan, 2.0]), 0, 999)
  assert out['std_diff'] == pytest.approx(1.0 / math.sqrt(2.0))
  assert out['std_diff_agrees'] is True


def test_replication_rows_passes_the_benchmark_interval(sim_inputs, monkeypatch):
  """verdict_columns gets the 95% percentile interval of the finite bench draws."""
  from nsw_causal import simpipe_stat

  seen = []
  real = simpipe_stat.verdict_columns

  def spy(*args):
    seen.append(args)
    return real(*args)

  monkeypatch.setattr(simpipe_stat, 'verdict_columns', spy)
  covariates, data, treated, region = sim_inputs
  replication_rows(META, covariates, data, treated, region, N_BOOT, 7)
  frame, y, _ = sim_retained_frame(covariates, data, treated, region)
  _, draws, _ = _reference(frame, y, N_BOOT, 7)
  want = percentile_ci(draws.get_column('bench').to_numpy(), 0.95)
  assert len(seen) == 2
  for args in seen:
    assert args[3] == pytest.approx(want, rel=1e-12)
    assert args[6:] == (0, N_BOOT)


def test_sim_retained_frame_rejects_bad_inputs(sim_inputs):
  covariates, data, treated, region = sim_inputs
  outsider = treated | ~data.s  # a non-member marked treated
  with pytest.raises(ValueError, match='member'):
    sim_retained_frame(covariates, data, outsider, region)
  with pytest.raises(ValueError, match='entries'):
    sim_retained_frame(covariates, data, treated[:-1], region)
  flipped = SimData(
    s=~data.s, y0=data.y0, y1=data.y1, y_obs_c=data.y_obs_c, re75_obs=None, truth={}
  )
  with pytest.raises(ValueError, match='labels'):
    sim_retained_frame(covariates, flipped, np.zeros_like(treated), region)


def test_make_stat_rejects_bad_outcomes(sim_frame):
  frame, y = sim_frame
  with pytest.raises(ValueError, match='shape'):
    make_stat(frame, y[:-1])
  bad = y.copy()
  bad[bootstrap_groups(frame)['control'][0]] = math.nan
  with pytest.raises(ValueError, match='control'):
    make_stat(frame, bad)


def test_two_failed_refits_keep_their_draw_indices(sim_frame, monkeypatch):
  """A2 fails in replicates 1 and 3: the indices count every replicate, failed ones included."""
  frame, y = sim_frame
  _a2_only_failing(monkeypatch, {2, 4})
  stat, finish = make_stat(frame, y)
  draws = stratified_bootstrap(bootstrap_groups(frame), stat, 5, seed=5)
  assert draws.get_column('fail_A2').to_list() == [0.0, 1.0, 0.0, 1.0, 0.0]
  reps = finish()
  assert reps.failed == (1, 3) and reps.n_boot == 5
  att = draws.get_column('att_A2').to_numpy()
  cm = np.array([float(o @ v / o.sum()) for o, v in zip(reps.odds, reps.y, strict=True)])
  assert np.allclose(reps.ybar_t - cm, att[np.isfinite(att)], rtol=0, atol=1e-12)


def test_a_plain_value_error_stops_the_run(sim_inputs, monkeypatch):
  """A ValueError that is not EmptyGroupError is not a failed replication."""

  def broken(*args, **kwargs):
    raise ValueError('a bug')

  monkeypatch.setattr(arms, 'a6_cdid', broken)
  with pytest.raises(ValueError, match='a bug'):
    replication_rows(META, *sim_inputs, 3, 7)


def test_verdicts_use_each_methods_own_bias_interval(sim_inputs, monkeypatch):
  """Spec line 117: the pct verdicts read the percentile bias interval; stud and bca their own."""
  from nsw_causal import simpipe_stat

  seen = []
  real = simpipe_stat.verdict_columns

  def spy(*args):
    seen.append(args)
    return real(*args)

  monkeypatch.setattr(simpipe_stat, 'verdict_columns', spy)
  rows = replication_rows(META, *sim_inputs, N_BOOT, 7)
  assert len(seen) == len(rows) == 2
  for args, row in zip(seen, rows, strict=True):
    b_ci = args[1]
    for method in METHODS:
      for level in LEVELS:
        lv = round(level * 100)
        want = (row[f'{method}_bias_{lv}_lo'], row[f'{method}_bias_{lv}_hi'])
        assert b_ci[method][level] == want


# --- the odds floor (Task 9a) -------------------------------------------------------------------


def _a2_with_beta(monkeypatch, beta_of):
  """Patch `arms.a2_odds` so A2's fit reports `info['beta'] = beta_of(width)`; weights stay real."""
  real = arms.a2_odds
  width = len(CONFIG.phi_terms) + 1

  def fake(phi_t, phi_c, y_c):
    fit = real(phi_t, phi_c, y_c)
    if phi_t.shape[1] != width:
      return fit
    return dataclasses.replace(fit, info={**fit.info, 'beta': beta_of(width)})

  monkeypatch.setattr(arms, 'a2_odds', fake)


def _intercept(value: float):
  def beta_of(width: int) -> np.ndarray:
    beta = np.zeros(width)
    beta[0] = value
    return beta

  return beta_of


def test_odds_that_underflow_are_floored(sim_frame, monkeypatch):
  """exp(-800) is exactly 0.0; the recorded odds are floored so `msm_bounds` accepts them."""
  frame, y = sim_frame
  _a2_with_beta(monkeypatch, _intercept(-800.0))
  stat, finish = make_stat(frame, y)
  draws = stratified_bootstrap(bootstrap_groups(frame), stat, 4, seed=5)
  reps = finish()
  floor = np.finfo(np.float64).tiny
  assert len(reps.odds) == 4 and reps.failed == ()
  assert all(np.isfinite(o).all() and (o > 0).all() for o in reps.odds)
  assert min(o.min() for o in reps.odds) == floor
  for lam in (1.0, 2.0):
    assert all(math.isfinite(v) for v in sensitivity.ci_lambda(reps, lam))
  assert np.isfinite(draws.get_column('att_A2').to_numpy()).all()  # A2's own draws are untouched


def test_normal_odds_are_not_changed_by_the_floor(sim_frame, monkeypatch):
  """Odds above the floor, large ones included, equal exp(basis[k] @ beta) bit for bit."""
  frame, y = sim_frame
  beta = np.linspace(-0.3, 0.3, len(CONFIG.phi_terms) + 1)
  beta[0] = 5.0
  _a2_with_beta(monkeypatch, lambda width: beta)
  basis = phi(frame, CONFIG.phi_terms)
  stat, finish = make_stat(frame, y)
  g = _full(frame)
  stat(g)
  (got,) = finish().odds
  want = np.exp(basis[g['comparison']] @ beta)
  assert np.array_equal(got, want) and got.max() > 1.0  # an upper clip at 1 would change these


@pytest.mark.filterwarnings('ignore:overflow encountered in exp:RuntimeWarning')
def test_infinite_odds_still_reach_msm_bounds(sim_frame, monkeypatch):
  """exp(+800) is inf; the floor does not mask it, so `ci_lambda` still raises."""
  frame, y = sim_frame
  _a2_with_beta(monkeypatch, _intercept(800.0))
  stat, finish = make_stat(frame, y)
  stratified_bootstrap(bootstrap_groups(frame), stat, 4, seed=5)
  reps = finish()
  assert all(np.isinf(o).all() for o in reps.odds)
  with pytest.raises(ValueError, match='positive and finite'):
    sensitivity.ci_lambda(reps, 1.0)


def test_nan_odds_still_reach_msm_bounds(sim_frame, monkeypatch):
  """A NaN log-odds stays NaN through the floor (`np.maximum` propagates it) and still raises."""
  frame, y = sim_frame
  _a2_with_beta(monkeypatch, _intercept(math.nan))
  stat, finish = make_stat(frame, y)
  stratified_bootstrap(bootstrap_groups(frame), stat, 4, seed=5)
  reps = finish()
  assert all(np.isnan(o).all() for o in reps.odds)
  with pytest.raises(ValueError, match='positive and finite'):
    sensitivity.ci_lambda(reps, 1.0)
