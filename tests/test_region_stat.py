"""Tests for the region replicate statistic (spec R13-R16), on synthetic data only."""

import math

import numpy as np
import pytest

from nsw_causal import arms, benchmarks, dr, realdata, sampledef
from nsw_causal.benchmarks import adjusted_benchmark, pseudo_treated_mean
from nsw_causal.dr import a6_dr
from nsw_causal.region_stat import region_stat

SIZES = dict(zip(realdata.GROUPS, (40, 50, 300), strict=True))
NEW_KEYS = (
  'ybar_t_dy',
  'cm_pt',
  'b_pt',
  'gap_pt',
  'fail_pt',
  'bench_or',
  'b_or_A2',
  'b_or_A6',
  'fail_or',
  'cm_A6DR',
  'att_A6DR',
  'b_A6DR',
  'fail_A6DR',
)


def synthetic(
  sizes: dict[str, int] = SIZES, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
  """The plan's fixture: `(basis, re75, y, groups)`.

  `x` is standard normal with 2 columns, `basis = [1, x]`, `re75` is uniform(0, 5) and
  `y = 2 + x @ (1, -1) + noise`. `groups` holds the positions under `realdata.GROUPS`' keys.
  """
  rng = np.random.default_rng(seed)
  n = sum(sizes.values())
  x = rng.normal(size=(n, 2))
  basis = np.column_stack([np.ones(n), x])
  re75 = rng.uniform(0, 5, size=n)
  y = 2 + x @ np.array([1.0, -1.0]) + rng.normal(size=n)
  bounds = np.cumsum([0, *sizes.values()])
  groups = {g: np.arange(lo, hi) for g, lo, hi in zip(sizes, bounds[:-1], bounds[1:], strict=True)}
  return basis, re75, y, groups


@pytest.fixture
def data():
  return synthetic()


def test_stat_reproduces_a2_a6_stat(data):
  basis, re75, y, groups = data
  new = region_stat(basis, basis, y, re75)(groups)
  old = sampledef.a2_a6_stat(basis, basis, y, re75)(groups)
  assert all(new[k] == old[k] or (math.isnan(new[k]) and math.isnan(old[k])) for k in old)


def test_stat_identities(data):
  basis, re75, y, groups = data
  out = region_stat(basis, basis, y, re75)(groups)
  assert out['b_A2'] == pytest.approx(out['b_pt'] + out['gap_pt'], abs=1e-12)
  assert out['b_or_A2'] - out['b_A2'] == pytest.approx(out['bench'] - out['bench_or'], abs=1e-12)


def test_stat_counts_a_singular_control_fit(data):
  # every drawn control has the same x: the controls' regression is singular
  basis, re75, y, groups = data
  t, c, k = groups['treated'], groups['control'], groups['comparison']
  out = region_stat(basis, basis, y, re75)(
    {'treated': t, 'control': np.repeat(c[:1], 50), 'comparison': k}
  )
  assert out['fail_or'] == 1.0 and math.isnan(out['bench_or']) and out['fail_A2'] == 0.0


def test_stat_reproduces_a2_a6_stat_with_a_narrower_phi_d_on_a_resampled_draw(data):
  # a bootstrap draw repeats men, and phi_D differs from phi in the real regions
  basis, re75, y, groups = data
  basis_d = basis[:, :2]
  rng = np.random.default_rng(1)
  draw = {g: rng.choice(rows, size=rows.size, replace=True) for g, rows in groups.items()}
  new = region_stat(basis, basis_d, y, re75)(draw)
  old = sampledef.a2_a6_stat(basis, basis_d, y, re75)(draw)
  assert {k: new[k] for k in old} == old


def test_a_failed_a2_fit_leaves_the_new_fits_untouched(monkeypatch, data):
  # only the frozen A2 call, on the treated rows of the full basis, fails
  basis, re75, y, groups = data
  basis_d = basis[:, :2]
  n_t = groups['treated'].size
  real_a2_odds = arms.a2_odds

  def fail_on_a2(phi_t, phi_c, y_c):
    if phi_t.shape == (n_t, basis.shape[1]):
      raise np.linalg.LinAlgError('singular')
    return real_a2_odds(phi_t, phi_c, y_c)

  before = region_stat(basis, basis_d, y, re75)(groups)
  monkeypatch.setattr(arms, 'a2_odds', fail_on_a2)
  out = region_stat(basis, basis_d, y, re75)(groups)
  assert out['fail_A2'] == 1.0
  assert all(math.isnan(out[key]) for key in ('cm_A2', 'gap_pt', 'b_or_A2'))
  untouched = ('cm_pt', 'b_pt', 'fail_pt', 'bench_or', 'b_or_A6', 'fail_or', 'cm_A6DR', 'b_A6DR')
  assert {key: out[key] for key in untouched} == {key: before[key] for key in untouched}
  assert out['fail_pt'] == out['fail_or'] == out['fail_A6DR'] == 0.0


def test_stat_gap_reads_no_treated_outcome(data):
  # the two fits weight comparison outcomes only, so the gap stays the same, bit for bit, when
  # the treated men's outcomes move. A gap taken from the two biases carries the treated mean
  # through its rounding.
  basis, re75, y, groups = data
  shifted = y.copy()
  shifted[groups['treated']] += 1e8
  out = region_stat(basis, basis, y, re75)(groups)
  moved = region_stat(basis, basis, shifted, re75)(groups)
  assert moved['ybar_t'] != out['ybar_t']
  assert moved['gap_pt'] == out['gap_pt'] == out['cm_pt'] - out['cm_A2']


def test_stat_keys_are_the_old_keys_plus_the_new(data):
  basis, re75, y, groups = data
  new = region_stat(basis, basis, y, re75)(groups)
  old = sampledef.a2_a6_stat(basis, basis, y, re75)(groups)
  assert list(new) == [*old, *NEW_KEYS]


def test_stat_new_keys_come_from_their_fits(data):
  # basis_d is narrower than basis, so a swap of the two bases shows
  basis, re75, y, groups = data
  basis_d = basis[:, :2]
  t, c, k = groups['treated'], groups['control'], groups['comparison']
  out = region_stat(basis, basis_d, y, re75)(groups)
  dy = y - re75
  cm_pt = pseudo_treated_mean(basis[c], basis[k], y[k])
  bench_or = adjusted_benchmark(basis[t], basis[c], y[t], y[c])
  cm_dr = a6_dr(basis_d[t], basis_d[k], dy[k]).control_mean
  ybar_t_dy = dy[t].mean()
  bench = y[t].mean() - y[c].mean()
  expected = {
    'ybar_t_dy': ybar_t_dy,
    'cm_pt': cm_pt,
    'b_pt': y[c].mean() - cm_pt,
    'gap_pt': cm_pt - out['cm_A2'],
    'bench_or': bench_or,
    'b_or_A2': out['att_A2'] - bench_or,
    'b_or_A6': out['att_A6'] - bench_or,
    'cm_A6DR': cm_dr,
    'att_A6DR': ybar_t_dy - cm_dr,
    'b_A6DR': ybar_t_dy - cm_dr - bench,
  }
  assert {key: out[key] for key in expected} == pytest.approx(expected, abs=1e-12)
  assert out['gap_pt'] == out['cm_pt'] - out['cm_A2']  # from the two fits, bit for bit
  assert out['fail_pt'] == out['fail_or'] == out['fail_A6DR'] == 0.0
  assert abs(bench_or - out['bench']) > 1e-6  # the two benchmarks differ on this draw


FIT_KEYS = {
  'pt': ('cm_pt', 'b_pt', 'gap_pt'),
  'or': ('bench_or', 'b_or_A2', 'b_or_A6'),
  'A6DR': ('cm_A6DR', 'att_A6DR', 'b_A6DR'),
}
FIT_TARGETS = {
  'pt': (benchmarks, 'pseudo_treated_mean'),
  'or': (benchmarks, 'adjusted_benchmark'),
  'A6DR': (dr, 'a6_dr'),
}


@pytest.mark.parametrize('failure', sampledef.FAILURES)
@pytest.mark.parametrize('name', FIT_KEYS)
def test_a_failed_fit_leaves_the_others_untouched(monkeypatch, data, name, failure):
  basis, re75, y, groups = data
  before = region_stat(basis, basis, y, re75)(groups)

  def fail(*args, **kwargs):
    raise failure('synthetic failure')

  monkeypatch.setattr(*FIT_TARGETS[name], fail)
  out = region_stat(basis, basis, y, re75)(groups)
  assert out[f'fail_{name}'] == 1.0
  assert all(math.isnan(out[key]) for key in FIT_KEYS[name])
  untouched = [key for key in before if key not in (*FIT_KEYS[name], f'fail_{name}')]
  assert {key: out[key] for key in untouched} == {key: before[key] for key in untouched}


@pytest.mark.parametrize('name', FIT_KEYS)
def test_an_unexpected_error_propagates(monkeypatch, data, name):
  basis, re75, y, groups = data

  def fail(*args, **kwargs):
    raise ValueError('not a fit failure')

  monkeypatch.setattr(*FIT_TARGETS[name], fail)
  with pytest.raises(ValueError, match='not a fit failure'):
    region_stat(basis, basis, y, re75)(groups)
