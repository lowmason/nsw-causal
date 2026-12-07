"""Tests for the early-assignment count check (spec requirement 23). No outcome is read."""

import polars as pl
import pytest

from nsw_causal import nsw
from nsw_causal.sampledef import DW_SIZES, EARLY_RA, early_assignment_counts, require_consistent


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
