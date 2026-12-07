"""Tests for the sample-definition module (spec requirements 22 and 23).

No real outcome is read: the A2/A6 statistic runs on seeded synthetic groups.
"""

import math

import numpy as np
import polars as pl
import pytest

from nsw_causal import arms, nsw
from nsw_causal.calibrate import CalibrationError
from nsw_causal.sampledef import (
  DW_SIZES,
  EARLY_RA,
  FAILURES,
  NO74_BART,
  NO74_PHI,
  NO74_PHI_D,
  a2_a6_stat,
  early_assignment_counts,
  require_consistent,
)
from nsw_causal.trim import LogisticConvergenceError

N_GROUPS = {'treated': 40, 'control': 40, 'comparison': 200}
# The columns of `reports/nsw/results/boot_r_lalonde.parquet` after `rep`, in order.
STAT_KEYS = (
  'ybar_t',
  'ybar_c',
  'bench',
  'cm_A2',
  'att_A2',
  'b_A2',
  'fail_A2',
  'cm_A6',
  'att_A6',
  'b_A6',
  'fail_A6',
)


@pytest.fixture
def synthetic():
  """Seeded groups from one distribution, so the odds fits converge.

  Returns `(basis, basis_d, y, re75, groups, draw)`. `basis` has 4 columns and `basis_d` 3, so
  a fake arm can tell the A2 call from the A6 call by width. `draw` repeats indices.
  """
  rng = np.random.default_rng(20261207)
  n = sum(N_GROUPS.values())
  x = rng.normal(size=(n, 3))
  basis = np.column_stack([np.ones(n), x])
  basis_d = basis[:, :3]
  re75 = rng.gamma(2.0, 2.0, size=n)
  y = 1.0 + x @ np.array([0.5, -0.3, 0.2]) + 0.4 * re75 + rng.normal(size=n)
  bounds = np.cumsum([0, *N_GROUPS.values()])
  groups = {
    g: np.arange(lo, hi) for g, lo, hi in zip(N_GROUPS, bounds[:-1], bounds[1:], strict=True)
  }
  draw = {g: rng.choice(idx, size=idx.size, replace=True) for g, idx in groups.items()}
  return basis, basis_d, y, re75, groups, draw


def make_frame(treated_pos: int, control_pos: int, n_treated: int = 185, n_control: int = 260):
  """A frame with `sample` and `u74` only. `*_pos` men per group have RE74 > 0 (u74 = 0)."""
  sizes = {'treated': (n_treated, treated_pos), 'control': (n_control, control_pos)}
  return pl.concat(
    [
      pl.DataFrame({'sample': [group] * n, 'u74': [0] * pos + [1] * (n - pos)}).with_columns(
        pl.col('sample').cast(nsw.SAMPLE_DTYPE), pl.col('u74').cast(pl.Int8)
      )
      for group, (n, pos) in sizes.items()
    ]
  )


def test_counts_on_a_hand_made_frame():
  # 185 treated with 100 RE74 > 0; 260 controls with 142 RE74 > 0
  frame = make_frame(treated_pos=100, control_pos=142)
  t, c = early_assignment_counts(frame)
  assert (t.n_re74_positive, t.n_early_zero, t.n_late, t.identified) == (100, 8, 77, False)
  assert (c.n_re74_positive, c.n_early_zero, c.n_late, c.identified) == (142, 0, 118, True)


def test_inconsistent_when_more_positive_than_early():
  (t, _) = early_assignment_counts(make_frame(treated_pos=109, control_pos=0))
  assert not t.consistent


def test_check_reads_no_outcome():
  with pytest.raises(ValueError):
    early_assignment_counts(make_frame(10, 10).with_columns(pl.lit(0.0).alias('re78')))


def test_rejects_wrong_group_sizes():
  with pytest.raises(ValueError):
    early_assignment_counts(make_frame(10, 10, n_treated=184))


def test_require_consistent_passes_a_consistent_count():
  counts = early_assignment_counts(make_frame(treated_pos=108, control_pos=0))
  assert require_consistent(counts) is None


def test_require_consistent_raises_on_an_inconsistent_count():
  counts = early_assignment_counts(make_frame(treated_pos=0, control_pos=143))
  with pytest.raises(RuntimeError, match='control'):
    require_consistent(counts)


def test_constants_match_smith_and_todd():
  assert EARLY_RA == {'treated': 108, 'control': 142}
  assert DW_SIZES == {'treated': 185, 'control': 260}


def test_rejects_wrong_control_size_and_oversize_groups():
  with pytest.raises(ValueError, match='control'):
    early_assignment_counts(make_frame(10, 10, n_control=259))
  with pytest.raises(ValueError, match='treated'):
    early_assignment_counts(make_frame(10, 10, n_treated=186))


def test_other_samples_are_ignored():
  extra = pl.DataFrame({'sample': ['cps'] * 50, 'u74': [1] * 50}).with_columns(
    pl.col('sample').cast(nsw.SAMPLE_DTYPE), pl.col('u74').cast(pl.Int8)
  )
  t, c = early_assignment_counts(pl.concat([make_frame(54, 65), extra]))
  assert (t.n_re74_positive, c.n_re74_positive, t.n_dw, c.n_dw) == (54, 65, 185, 260)


def test_boundary_cases():
  t, c = early_assignment_counts(make_frame(treated_pos=108, control_pos=141))
  assert (t.consistent, t.identified, t.n_early_zero) == (True, True, 0)
  assert (c.consistent, c.identified, c.n_early_zero) == (True, False, 1)
  assert not early_assignment_counts(make_frame(0, 143))[1].consistent


def test_no_re74_terms():
  for terms in (NO74_PHI, NO74_PHI_D, NO74_BART):
    assert not {'re74', 're74_2', 'u74'} & set(terms)
  assert NO74_BART == ('age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're75', 'u75')


def test_stat_identities(synthetic):  # small synthetic groups, seeded
  basis, basis_d, y, re75, _, draw = synthetic
  out = a2_a6_stat(basis, basis_d, y, re75)(draw)
  assert out['bench'] == pytest.approx(out['ybar_t'] - out['ybar_c'])
  for arm in ('A2', 'A6'):
    assert out[f'b_{arm}'] == pytest.approx(out[f'att_{arm}'] - out['bench'])
    assert out[f'fail_{arm}'] == 0.0


def test_failed_fit_gives_nan(monkeypatch, synthetic):
  # monkeypatch arms.a2_odds to raise np.linalg.LinAlgError. arms.a6_cdid calls arms.a2_odds
  # too, so the fake raises only on the A2 call (the wider basis) and passes A6 through.
  basis, basis_d, y, re75, _, draw = synthetic
  real_a2_odds = arms.a2_odds

  def singular_on_a2(phi_t, phi_c, y_c):
    if phi_t.shape[1] == basis.shape[1]:
      raise np.linalg.LinAlgError('singular')
    return real_a2_odds(phi_t, phi_c, y_c)

  monkeypatch.setattr(arms, 'a2_odds', singular_on_a2)
  out = a2_a6_stat(basis, basis_d, y, re75)(draw)
  assert math.isnan(out['b_A2']) and out['fail_A2'] == 1.0 and not math.isnan(out['b_A6'])


def test_no74_terms_keep_everything_else():
  assert NO74_PHI == (
    'age',
    'age2',
    'educ',
    'educ2',
    'black',
    'hisp',
    'married',
    'nodegree',
    're75',
    're75_2',
    'u75',
  )
  assert NO74_PHI_D == ('age', 'age2', 'educ', 'educ2', 'black', 'hisp', 'married', 'nodegree')


def test_failures_are_the_arm_failures_and_linalg():
  assert FAILURES == (CalibrationError, LogisticConvergenceError, np.linalg.LinAlgError)


def test_keys_in_the_order_of_the_lalonde_replicates(synthetic):
  basis, basis_d, y, re75, _, draw = synthetic
  out = a2_a6_stat(basis, basis_d, y, re75)(draw)
  assert tuple(out) == STAT_KEYS
  assert all(type(value) is float for value in out.values())


def test_stat_matches_direct_arm_fits(synthetic):
  """Each value against the arms called directly on the draw, which repeats indices."""
  basis, basis_d, y, re75, groups, draw = synthetic
  dt, dc, dk = draw['treated'], draw['control'], draw['comparison']
  out = a2_a6_stat(basis, basis_d, y, re75)(draw)
  cm_a2 = arms.a2_odds(basis[dt], basis[dk], y[dk]).control_mean
  cm_a6 = arms.a6_cdid(basis_d[dt], basis_d[dk], y[dk] - re75[dk]).control_mean
  expected = {
    'ybar_t': y[dt].mean(),
    'ybar_c': y[dc].mean(),
    'bench': y[dt].mean() - y[dc].mean(),
    'cm_A2': cm_a2,
    'att_A2': y[dt].mean() - cm_a2,
    'b_A2': y[dt].mean() - cm_a2 - (y[dt].mean() - y[dc].mean()),
    'cm_A6': cm_a6,
    'att_A6': (y[dt] - re75[dt]).mean() - cm_a6,
    'b_A6': (y[dt] - re75[dt]).mean() - cm_a6 - (y[dt].mean() - y[dc].mean()),
  }
  for key, value in expected.items():
    assert out[key] == pytest.approx(value, rel=1e-12, abs=1e-12), key
  assert out != a2_a6_stat(basis, basis_d, y, re75)(groups)


def raise_on(width: int, error: type[BaseException], monkeypatch) -> None:
  """Make `arms.a2_odds` raise `error` when its basis has `width` columns, else run it."""
  real_a2_odds = arms.a2_odds

  def fake(phi_t, phi_c, y_c):
    if phi_t.shape[1] == width:
      raise error('fit failed')
    return real_a2_odds(phi_t, phi_c, y_c)

  monkeypatch.setattr(arms, 'a2_odds', fake)


@pytest.mark.parametrize(
  'error', [CalibrationError, LogisticConvergenceError, np.linalg.LinAlgError]
)
@pytest.mark.parametrize(('failing', 'other'), [('A2', 'A6'), ('A6', 'A2')])
def test_each_failure_blanks_only_its_arm(monkeypatch, synthetic, error, failing, other):
  basis, basis_d, y, re75, _, draw = synthetic
  clean = a2_a6_stat(basis, basis_d, y, re75)(draw)
  width = basis.shape[1] if failing == 'A2' else basis_d.shape[1]
  raise_on(width, error, monkeypatch)
  out = a2_a6_stat(basis, basis_d, y, re75)(draw)
  assert tuple(out) == STAT_KEYS
  assert all(math.isnan(out[f'{k}_{failing}']) for k in ('cm', 'att', 'b'))
  assert out[f'fail_{failing}'] == 1.0
  for key in ('ybar_t', 'ybar_c', 'bench', *(f'{k}_{other}' for k in ('cm', 'att', 'b', 'fail'))):
    assert out[key] == clean[key], key


def test_other_errors_propagate(monkeypatch, synthetic):
  basis, basis_d, y, re75, _, draw = synthetic
  raise_on(basis.shape[1], ValueError, monkeypatch)
  with pytest.raises(ValueError, match='fit failed'):
    a2_a6_stat(basis, basis_d, y, re75)(draw)
