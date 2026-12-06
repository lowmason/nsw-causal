import numpy as np
import pytest

from nsw_causal.bootstrap import percentile_ci, stratified_bootstrap


def _groups():
  return {
    'treated': np.arange(0, 12),
    'control': np.arange(12, 31),
    'comparison': np.arange(31, 80),
  }


def test_bootstrap_group_sizes_preserved():
  groups = _groups()
  seen = []

  def stat(draw):
    seen.append({k: v.copy() for k, v in draw.items()})
    return {'x': 0.0}

  out = stratified_bootstrap(groups, stat, n_boot=25, seed=1)
  assert out.height == 25
  assert len(seen) == 25
  for draw in seen:
    assert set(draw) == set(groups)
    for name, idx in draw.items():
      assert idx.size == groups[name].size
      # indices stay inside their own group (no cross-group leakage)
      assert np.isin(idx, groups[name]).all()
  # resampling is with replacement: some replicate repeats an index
  assert any(np.unique(d['comparison']).size < d['comparison'].size for d in seen)


def test_bootstrap_reproducible_same_seed():
  y = np.random.default_rng(0).normal(size=80)
  groups = _groups()

  def stat(draw):
    return {'diff': float(y[draw['treated']].mean() - y[draw['control']].mean())}

  a = stratified_bootstrap(groups, stat, n_boot=30, seed=7)
  b = stratified_bootstrap(groups, stat, n_boot=30, seed=7)
  c = stratified_bootstrap(groups, stat, n_boot=30, seed=8)
  assert a.equals(b)
  assert not a.equals(c)
  assert a.get_column('rep').to_list() == list(range(30))
  # a replicate's draw does not depend on n_boot (children are spawned per replicate)
  d = stratified_bootstrap(groups, stat, n_boot=10, seed=7)
  assert d.equals(a.head(10))


def test_bootstrap_joint_replicates():
  y = np.random.default_rng(1).normal(size=80)
  groups = _groups()

  def stat(draw):
    x = float(y[draw['treated']].mean())
    return {'x': x, 'y': x + 1.0}

  out = stratified_bootstrap(groups, stat, n_boot=40, seed=3)
  assert out.columns == ['rep', 'x', 'y']
  assert out.get_column('x').n_unique() > 1
  np.testing.assert_allclose(out.get_column('y').to_numpy(), out.get_column('x').to_numpy() + 1.0)


def test_percentile_ci_known_normal():
  draws = np.random.default_rng(5).normal(size=200_000)
  lo, hi = percentile_ci(draws, 0.95)
  assert lo == pytest.approx(-1.959964, abs=0.02)
  assert hi == pytest.approx(1.959964, abs=0.02)
  with pytest.raises(ValueError):
    percentile_ci(draws, 1.5)
