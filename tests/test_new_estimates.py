"""Tests for `scripts/nsw_new_estimates.py` on the committed replicates. No outcome loads.

The script's `main` loads outcomes and is never called here. An autouse fixture makes every
outcome route and the access-log writer raise, so a wrong call fails instead of loading.
"""

import importlib.util
import math
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nsw_causal import nsw, readings, region_frames
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.design import CONFIG
from nsw_causal.realdata import arm_stat, summarize_boot
from nsw_causal.region_frames import REGIONS as ALL_REGIONS

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'nsw_new_estimates.py'
STORED = ('bench', 'ybar_c', 'cm_A2', 'att_A2', 'b_A2', 'cm_A6', 'att_A6', 'b_A6')
WITHHELD_21 = 'withheld: 21 failed replicates (G10)'
STORED_G = ('treated', 'control', 'comparison')


def _load_script():
  spec = importlib.util.spec_from_file_location('nsw_new_estimates', SCRIPT)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


script = _load_script()

# The script's own scope: the five regions of plan 5. The R21 regions (plan 7) have their own
# outcome script and stored bootstraps (Task 5).
REGIONS = {n: ALL_REGIONS[n] for n in script.PLAN5_REGIONS}


@pytest.fixture(autouse=True)
def _no_outcome_route(monkeypatch):
  def refuse(*args, **kwargs):
    raise RuntimeError('a test tried to load outcomes or write the access log')

  monkeypatch.setattr(nsw, 'load_outcomes', refuse)
  monkeypatch.setattr(nsw, 'log_access', refuse)
  monkeypatch.setattr(region_frames, 'read_lalonde_outcomes', refuse)


# Plan tests (plan 5, Task 4 Step 1). The `...` of the last one is filled with the summary that
# `load_summary` rebuilds from the parquet and its stored point values.


def test_new_parquets_reproduce_stored_columns():
  for name, spec in REGIONS.items():  # noqa: B007 (the plan's loop, kept as written)
    if name == 'R_P':
      continue
    new, old = script.load_new(name), script.load_stored(name)
    for col in ('bench', 'ybar_c', 'cm_A2', 'att_A2', 'b_A2', 'cm_A6', 'att_A6', 'b_A6'):
      assert_frame_equal(new.select(col), old.select(col), abs_tol=1e-10)


def test_r_p_draws_are_the_placebo_draws():
  assert_frame_equal(
    script.load_new('R_P').select('delta_p'),
    script.load_stored('R_P').select('delta_p'),
    abs_tol=1e-10,
  )


def test_identity_on_every_replicate():
  for name in REGIONS:
    d = script.load_new(name).drop_nans(['b_A2', 'b_pt'])
    assert (d['b_A2'] - d['b_pt'] - d['gap_pt']).abs().max() < 1e-10


def test_dr_readings_r_psid_not_supported():
  summary, draws = script.load_summary('R_psid'), script.load_new('R_psid')
  assert script.dr_readings('R_psid', summary, draws)['pretrend'] == readings.NOT_SUPPORTED


# Stronger tests on the committed files.


def _same(new: np.ndarray, old: np.ndarray) -> bool:
  """Same length, same NaN rows, and the finite values within 1e-10, with no relative slack."""
  if new.shape != old.shape or not np.array_equal(np.isnan(new), np.isnan(old)):
    return False
  finite = ~np.isnan(new)
  return bool(np.all(np.abs(new[finite] - old[finite]) <= 1e-10))


def test_stored_columns_reproduce_with_no_relative_tolerance():
  for name in ('R', 'R_psid', 'R_L', 'R_N'):
    new, old = script.load_new(name), script.load_stored(name)
    assert new.get_column('rep').to_list() == old.get_column('rep').to_list()
    for col in (*STORED, 'ybar_t', 'fail_A2', 'fail_A6'):
      assert _same(new.get_column(col).to_numpy(), old.get_column(col).to_numpy()), (name, col)


def test_the_draws_are_the_stored_draws():
  # The stored R and R_psid replicates carry a crc32 of the drawn row positions.
  for name in ('R', 'R_psid'):
    new, old = script.load_new(name), script.load_stored(name)
    assert new.get_column('fingerprint').to_list() == old.get_column('fingerprint').to_list()


def test_r_p_keeps_both_failure_flags():
  new, old = script.load_new('R_P'), script.load_stored('R_P')
  assert new.get_column('rep').to_list() == old.get_column('rep').to_list()
  for new_col, old_col in (('delta_p', 'delta_p'), ('exp_p', 'exp_p'), ('fail_delta_p', 'fail_A2')):
    assert _same(new.get_column(new_col).to_numpy(), old.get_column(old_col).to_numpy())
  # fail_A2 on R_P is region_stat's flag for A2 on RE78: it is NaN-aligned with b_A2.
  assert new.get_column('fail_A2').eq(1.0).to_list() == new.get_column('b_A2').is_nan().to_list()


def test_every_parquet_holds_every_replicate_and_column():
  for name in REGIONS:
    draws = script.load_new(name)
    assert draws.get_column('rep').to_list() == list(range(2000))
    for col in (*STORED, 'b_pt', 'gap_pt', 'bench_or', 'b_or_A2', 'b_or_A6', 'b_A6DR'):
      assert col in draws.columns, (name, col)
    assert ('delta_p' in draws.columns) is (name == 'R_P')


# Point values in $1,000s as the results files print them: second_readings.POINTS, with its
# sources (benchmark.md, psid.md, lalonde.md, dw_no74.md).
RECORDED = {
  'R': {'bench': 2.0373, 'att_A2': 1.92543, 'att_A6': 2.23017, 'b_A2': -0.111874, 'b_A6': 0.192875},
  'R_psid': {
    'bench': 0.128368,
    'att_A2': -0.847711,
    'att_A6': 0.394861,
    'b_A2': -0.97608,
    'b_A6': 0.266493,
  },
  'R_L': {
    'bench': 1.00361,
    'att_A2': -0.420914,
    'att_A6': 0.565647,
    'b_A2': -1.42452,
    'b_A6': -0.437961,
  },
  'R_N': {
    'bench': 2.07317,
    'att_A2': 1.56608,
    'att_A6': 2.85774,
    'b_A2': -0.507088,
    'b_A6': 0.784572,
  },
}


def test_stored_points_match_the_records():
  for name, record in RECORDED.items():
    point = script.load_point(name)
    for key, value in record.items():
      assert point[key] == pytest.approx(value, abs=1e-5), (name, key)


def test_identity_at_the_point():
  for name in REGIONS:
    point = script.load_point(name)
    assert abs(point['b_A2'] - point['b_pt'] - point['gap_pt']) < 1e-10


def test_summary_counts_the_failed_replicates():
  for name in REGIONS:
    summary, draws = script.load_summary(name), script.load_new(name)
    for row in summary.iter_rows(named=True):
      assert row['n_failed'] == draws.get_column(row['column']).is_nan().sum()


def test_dr_readings_on_every_region_use_the_dr_draws():
  for name in REGIONS:
    summary, draws = script.load_summary(name), script.load_new(name)
    out = script.dr_readings(name, summary, draws)
    finite = int(draws.get_column('b_A6DR').is_finite().sum())
    assert out['n_failed'] == 2000 - finite
    assert out['n_used'] == finite
    point = script.load_point(name)
    sd = float(np.std(draws.get_column('b_A6DR').drop_nans().to_numpy(), ddof=1))
    assert out['std_diff'] == pytest.approx(point['b_A6DR'] / sd, rel=1e-12)
    assert out['delta_sign'] == pytest.approx(abs(point['bench']), rel=1e-12)


def test_dr_readings_r_psid_failed_pretrend_count():
  out = script.dr_readings('R_psid', script.load_summary('R_psid'), script.load_new('R_psid'))
  assert out['pretrend_failed'] == 44


# The transcription of the pre-trend records.


def test_pretrend_transcription():
  assert script.PRETREND == {
    'R': ((-1.07417, 0.159327), 0),
    'R_P': ((-1.07417, 0.159327), 0),
    'R_psid': ((-3.22795, -0.818625), 44),
    'R_L': None,
    'R_N': None,
  }


# dr_readings on synthetic draws ($1,000s).


def _synthetic(
  n_failed: int = 0,
  b_center: float = 0.0,
  att_point: float | None = None,
  bench_point: float = 2.0,
):
  """2,000 draws: bench ~ N(2, 0.5), b_A6DR ~ N(b_center, 0.3), and b_A6 far away at 10."""
  rng = np.random.default_rng(7)
  bench = rng.normal(2.0, 0.5, 2000)
  b_dr = rng.normal(b_center, 0.3, 2000)
  b_dr[:n_failed] = math.nan
  b_a6 = rng.normal(10.0, 0.3, 2000)
  draws = pl.DataFrame(
    {
      'rep': np.arange(2000),
      'bench': bench,
      'att_A6DR': bench + b_dr,
      'b_A6DR': b_dr,
      'att_A6': bench + b_a6,
      'b_A6': b_a6,
    }
  )
  point = {
    'bench': bench_point,
    'att_A6DR': 2.0 + b_center if att_point is None else att_point,
    'b_A6DR': b_center,
    'att_A6': 12.0,
    'b_A6': 10.0,
  }
  return summarize_boot(point, draws, list(point)), draws


def test_dr_readings_g10_boundary():
  summary, draws = _synthetic(n_failed=20)
  out = script.dr_readings('R', summary, draws)
  assert out['verdict'] == 'agrees within delta'
  assert out['n_failed'] == 20
  summary, draws = _synthetic(n_failed=21)
  out = script.dr_readings('R', summary, draws)
  assert out['n_failed'] == 21
  for key in script.READING_KEYS:
    assert out[key] == WITHHELD_21, key


def test_dr_readings_g10_withholds_the_pretrend_gate():
  summary, draws = _synthetic(n_failed=21)
  assert script.dr_readings('R_psid', summary, draws)['pretrend'] == WITHHELD_21


def test_dr_readings_read_the_doubly_robust_columns():
  summary, draws = _synthetic(b_center=0.0)
  out = script.dr_readings('R', summary, draws)
  assert out['verdict'] == 'agrees within delta'
  assert out['correspondence'] == 'equivalence'
  assert out['verdict_net'] == 'agrees within delta'
  assert out['delta_sign'] == pytest.approx(2.0)
  assert out['std_diff'] == pytest.approx(0.0)
  assert out['std_diff_agrees'] is True
  assert out['n_used'] == 2000


def test_dr_readings_margins():
  # b_A6DR ~ N(1.6, 0.3): its 90% interval is about [1.1, 2.1], inside 3.4 and outside 1.35.
  summary, draws = _synthetic(b_center=1.6)
  out = script.dr_readings('R', summary, draws)
  assert out['verdict'] == 'inconsistent, agrees within delta'
  assert out['correspondence'] == 'trivial difference'
  assert out['verdict_net'] == 'inconsistent'
  # The sign margin is the benchmark point, 2.0: the interval's upper end passes it.
  assert out['verdict_sign'] == 'inconsistent'
  assert out['std_diff_agrees'] is False


def test_dr_readings_sign_margin_is_the_benchmark_point():
  # b_A6DR ~ N(3, 0.3): its 90% interval, about [2.5, 3.5], is inside 5 but not inside 3.4,
  # 1.35 or the b_A6DR point 3. So only a margin of 5, the benchmark point, gives "agrees".
  summary, draws = _synthetic(b_center=3.0, bench_point=-5.0)
  out = script.dr_readings('R', summary, draws)
  assert out['delta_sign'] == pytest.approx(5.0)
  assert out['verdict'] == 'inconsistent'
  assert out['verdict_net'] == 'inconsistent'
  assert out['verdict_sign'] == 'inconsistent, agrees within delta'


def test_dr_readings_effect_in_ci_uses_the_benchmark_95_interval():
  _, draws = _synthetic()
  bench = summarize_boot({'bench': 2.0}, draws, ['bench']).row(0, named=True)
  inside = (bench['lo95'] + bench['lo90']) / 2
  for att, expected in ((inside, True), (bench['lo95'] - 1e-6, False), (bench['hi95'], True)):
    summary, draws = _synthetic(att_point=att)
    assert script.dr_readings('R', summary, draws)['effect_in_ci'] is expected


def test_dr_readings_pretrend_by_region():
  summary, draws = _synthetic()
  expected = {
    'R': (readings.SUPPORTED, 0),
    'R_P': (readings.SUPPORTED, 0),
    'R_psid': (readings.NOT_SUPPORTED, 44),
    'R_L': (readings.NO_PRETREND, None),
    'R_N': (readings.NO_PRETREND, None),
  }
  for region, (gate, failed) in expected.items():
    out = script.dr_readings(region, summary, draws)
    assert (out['pretrend'], out['pretrend_failed']) == (gate, failed), region


# The script's checks, on synthetic inputs.


def test_reproduction_errors_accepts_equal_draws_with_nans():
  old = pl.DataFrame({'rep': [0, 1, 2], 'x': [1.0, math.nan, 3.0], 'f': [0.0, 1.0, 0.0]})
  new = old.with_columns(pl.col('x').add(5e-11), pl.col('f').alias('g'))
  assert script.reproduction_errors(new, old, {'rep': 'rep', 'x': 'x', 'g': 'f'}) == []


def test_reproduction_errors_flags_each_difference():
  old = pl.DataFrame({'rep': [0, 1, 2], 'x': [1.0, math.nan, 3.0]})
  cases = {
    'tolerance': old.with_columns(pl.col('x').add(2e-10)),
    'nan pattern': old.with_columns(pl.Series('x', [1.0, 2.0, 3.0])),
    'nan in the new column only': old.with_columns(pl.Series('x', [math.nan, math.nan, 3.0])),
    'rows': old.head(2),
    'order': old.with_columns(pl.Series('rep', [0, 2, 1])),
  }
  for case, new in cases.items():
    assert script.reproduction_errors(new, old, {'rep': 'rep', 'x': 'x'}), case


HEADER = '| time | samples | purpose | status | head |\n|---|---|---|---|---|\n'
OLD_ROW = '| 2026-12-07T01:00:00+00:00 | treated, cps | earlier | granted | abc1234 |\n'


def _log_rows(rows: list[tuple[str, str, str]]) -> bytes:
  lines = ''.join(
    f'| 2026-12-08T01:00:0{i}+00:00 | {samples} | {purpose} | {status} | def5678 |\n'
    for i, (samples, purpose, status) in enumerate(rows)
  )
  return lines.encode()


def _expected_rows() -> list[tuple[str, str, str]]:
  return [(', '.join(samples), script.PURPOSE, 'granted') for samples in script.LOADS]


def test_check_access_log_accepts_the_three_rows():
  before = (HEADER + OLD_ROW).encode()
  script.check_access_log(before, before + _log_rows(_expected_rows()))


def test_check_access_log_refuses_each_wrong_log():
  before = (HEADER + OLD_ROW).encode()
  good = _expected_rows()
  cases = {
    'two rows': before + _log_rows(good[:2]),
    'four rows': before + _log_rows([*good, good[0]]),
    'refused': before + _log_rows([*good[:2], (good[2][0], script.PURPOSE, 'refused')]),
    'purpose': before + _log_rows([(good[0][0], 'other', 'granted'), *good[1:]]),
    'order': before + _log_rows([good[1], good[0], good[2]]),
    'old row changed': (HEADER + OLD_ROW.replace('earlier', 'later')).encode() + _log_rows(good),
    # Same length, so only the byte-prefix check can see it.
    'old byte changed': (HEADER + OLD_ROW.replace('earlier', 'earlies')).encode() + _log_rows(good),
  }
  for case, after in cases.items():
    try:
      script.check_access_log(before, after)
    except AssertionError:
      continue
    pytest.fail(f'check_access_log accepted a log with this fault: {case}')


def test_bootstrap_settings_are_the_frozen_ones():
  assert script.SEED == 20261209 and script.N_BOOT == 2000
  assert script.G10_LIMIT == 20


def test_loads_are_pinned():
  assert script.PURPOSE == 'post-G5 exploratory new estimators (R13-R16)'
  assert script.LOADS == (
    ('treated', 'control', 'cps'),
    ('treated', 'control', 'psid'),
    ('lalonde treated', 'lalonde control'),
  )


def test_printed_identity_holds_on_the_printed_strings():
  point = {'b_A2': -0.1118744, 'b_pt': 0.2345678, 'gap_pt': -0.1118744 - 0.2345678}
  printed, residual = script.printed_identity(point)
  assert printed == ('-111.87', '234.57', '-346.44')
  assert abs(residual) <= Decimal('0.01')


def _identity_line(region: str, printed: tuple[str, str, str]) -> str:
  return '| ' + ' | '.join((region, *printed)) + ' | '


def test_check_printed_identity_accepts_the_printed_row():
  point = {'b_A2': -0.1118744, 'b_pt': 0.2345678, 'gap_pt': -0.1118744 - 0.2345678}
  printed, _ = script.printed_identity(point)
  script.check_printed_identity({'R': point}, _identity_line('R', printed) + '0.00 |')


def test_check_printed_identity_flags_a_gap_from_other_numbers():
  point = {'b_A2': -0.1118744, 'b_pt': 0.2345678, 'gap_pt': -0.1118744 - 0.2345678 + 0.00003}
  printed, residual = script.printed_identity(point)
  assert abs(residual) > Decimal('0.01')
  with pytest.raises(AssertionError, match='identity'):
    script.check_printed_identity({'R': point}, _identity_line('R', printed) + '0.03 |')


def test_check_printed_identity_flags_a_row_not_printed():
  point = {'b_A2': -0.1118744, 'b_pt': 0.2345678, 'gap_pt': -0.1118744 - 0.2345678}
  with pytest.raises(AssertionError, match='not printed'):
    script.check_printed_identity({'R': point}, '| R | -111.87 | 234.57 | -346.45 | ')


def test_changed_digests():
  before = {'a.parquet': '00', 'b.parquet': '11'}
  assert script.changed_digests(before, dict(before)) == []
  assert script.changed_digests(before, {'a.parquet': '00', 'b.parquet': '12'}) == ['b.parquet']
  assert script.changed_digests(before, {'a.parquet': '00'}) == ['b.parquet']
  assert script.changed_digests(before, {**before, 'c.parquet': '22'}) == ['c.parquet']


def test_identity_errors():
  draws = pl.DataFrame(
    {'b_A2': [1.0, math.nan, 3.0], 'b_pt': [0.5, 2.0, 1.0], 'gap_pt': [0.5, math.nan, 2.0]}
  )
  point = {'b_A2': 1.0, 'b_pt': 0.25, 'gap_pt': 0.75}
  assert script.identity_errors(draws, point) == []
  off = draws.with_columns(pl.Series('gap_pt', [0.5, math.nan, 2.0 + 2e-10]))
  assert script.identity_errors(off, point)
  hole = draws.with_columns(pl.Series('gap_pt', [0.5, 9.0, 2.0]))  # finite where b_A2 is NaN
  assert script.identity_errors(hole, point)
  assert script.identity_errors(draws, point | {'gap_pt': 0.75 + 2e-10})


def test_load_stored_reads_the_frozen_files():
  frozen = {
    'R': 'boot_r_cps_step6.parquet',
    'R_psid': 'boot_r_psid.parquet',
    'R_L': 'boot_r_lalonde.parquet',
    'R_N': 'boot_r_dw_no74.parquet',
    'R_P': 'placebo_boot.parquet',
  }
  for name, file in frozen.items():
    assert_frame_equal(script.load_stored(name), pl.read_parquet(script.RESULTS_DIR / file))


def test_stored_pairs():
  assert script.stored_pairs('R_P') == {
    'rep': 'rep',
    'delta_p': 'delta_p',
    'exp_p': 'exp_p',
    'fail_delta_p': 'fail_A2',
  }
  for name in ('R', 'R_psid', 'R_L', 'R_N'):
    pairs = script.stored_pairs(name)
    assert all(pairs[col] == col for col in (*STORED, 'rep', 'fail_A2', 'fail_A6'))
    assert ('fingerprint' in pairs) is (name in ('R', 'R_psid'))


def test_outcome_source():
  expected = {'R': 'cps', 'R_psid': 'psid', 'R_L': 'lalonde', 'R_N': 'cps', 'R_P': 'cps'}
  assert {name: script.outcome_source(name) for name in REGIONS} == expected


def test_lalonde_outcomes_keep_only_the_cps_rows_of_the_dw_load():
  dw = pl.DataFrame(
    {
      'sample': pl.Series(['treated', 'control', 'cps', 'cps'], dtype=nsw.SAMPLE_DTYPE),
      'row': pl.Series([0, 0, 0, 1], dtype=pl.UInt32),
      'y': [90.0, 91.0, 1.5, 2.5],
    }
  )
  values = {'treated': np.array([3.0, 4.0]), 'control': np.array([5.0])}
  out = script._lalonde_outcomes(values, dw).sort('sample', 'row')
  assert out.rows() == [
    ('treated', 0, 3.0),
    ('treated', 1, 4.0),
    ('control', 0, 5.0),
    ('cps', 0, 1.5),
    ('cps', 1, 2.5),
  ]


def _synthetic_frame(seed: int = 3) -> tuple[pl.DataFrame, np.ndarray]:
  """A retained frame with every phi column: 40 treated, 50 control, 300 comparison men."""
  rng = np.random.default_rng(seed)
  sizes = {'treated': 40, 'control': 50, 'comparison': 300}
  n = sum(sizes.values())
  re74 = rng.gamma(1.0, 3000.0, n) * rng.integers(0, 2, n)
  re75 = rng.gamma(1.0, 3000.0, n) * rng.integers(0, 2, n)
  frame = pl.DataFrame(
    {
      'group': pl.Series(
        [g for g, k in sizes.items() for _ in range(k)],
        dtype=pl.Enum(('treated', 'control', 'comparison')),
      ),
      'age': rng.integers(18, 55, n).astype(float),
      'educ': rng.integers(6, 16, n).astype(float),
      'black': rng.integers(0, 2, n),
      'hisp': rng.integers(0, 2, n),
      'married': rng.integers(0, 2, n),
      'nodegree': rng.integers(0, 2, n),
      're74': re74,
      're75': re75,
      'u74': (re74 == 0).astype(int),
      'u75': (re75 == 0).astype(int),
      'a': np.repeat([1, 0, 0], list(sizes.values())),
    }
  )
  return frame, rng.gamma(1.0, 5.0, n)


def test_make_stat_on_r_p_keeps_both_failure_flags():
  frame, y = _synthetic_frame()
  groups = {g: np.flatnonzero(frame['group'].cast(pl.String).eq(g).to_numpy()) for g in STORED_G}
  out = script.make_stat('R_P', frame, y)(groups)
  placebo = script.placebo_stat(frame)(groups)
  assert out['delta_p'] == placebo['delta_p'] and out['exp_p'] == placebo['exp_p']
  assert out['fail_delta_p'] == placebo['fail_A2']
  assert 'fail_A2' in out and 'b_A6DR' in out and 'fingerprint' in out
  assert 'delta_p' not in script.make_stat('R', frame, y)(groups)


def _groups(frame: pl.DataFrame) -> dict[str, np.ndarray]:
  return {g: np.flatnonzero(frame['group'].cast(pl.String).eq(g).to_numpy()) for g in STORED_G}


def test_bench_adj_point_is_the_pooled_coefficient_on_a():
  frame, y = _synthetic_frame()
  groups = _groups(frame)
  nsw_rows = np.concatenate([groups['treated'], groups['control']])
  design = np.column_stack(
    [phi(frame, CONFIG.phi_terms)[nsw_rows], frame['a'].to_numpy()[nsw_rows].astype(float)]
  )
  expected = np.linalg.lstsq(design, y[nsw_rows], rcond=None)[0][-1]
  assert script.bench_adj_point(frame, y) == pytest.approx(expected, rel=1e-10)
  bench = y[groups['treated']].mean() - y[groups['control']].mean()
  assert abs(script.bench_adj_point(frame, y) - bench) > 1e-6


def test_check_region_flags_bench_or_equal_to_bench_adj(monkeypatch):
  # Assert 4 on a synthetic frame: the stored replicates are the new ones plus `bench_adj` from
  # `realdata.arm_stat` on the same draws, so assert 1 passes and only assert 4 can fail.
  frame, y = _synthetic_frame()
  groups = _groups(frame)
  stat = script.make_stat('R', frame, y)
  point = stat(groups)
  draws = stratified_bootstrap(groups, stat, 20, seed=5)
  adj_draws = stratified_bootstrap(groups, arm_stat(frame, y, (), with_benchmark=True), 20, seed=5)
  stored = draws.with_columns(adj_draws.get_column('bench_adj'))
  monkeypatch.setattr(script, 'load_stored', lambda region: stored)
  errors, values = script.check_region('R', frame, y, point, draws)
  assert errors == []
  assert values['bench_adj'] == script.bench_adj_point(frame, y)
  errors, _ = script.check_region('R', frame, y, point | {'bench_or': values['bench_adj']}, draws)
  assert errors == [f'bench_or equals bench_adj at the point ({values["bench_adj"]!r})']
  same = draws.with_columns(stored.get_column('bench_adj').alias('bench_or'))
  errors, _ = script.check_region('R', frame, y, point, same)
  assert errors == ['bench_or equals the stored bench_adj in every finite replicate']


def test_dr_zero_gap_is_zero_on_a_synthetic_frame():
  frame, y = _synthetic_frame()
  groups = {g: np.flatnonzero(frame['group'].cast(pl.String).eq(g).to_numpy()) for g in STORED_G}
  point = script.make_stat('R', frame, y)(groups)
  assert script.dr_zero_gap('R', frame, y, point) <= 1e-12
  assert script.dr_zero_gap('R', frame, y, point | {'b_A6': point['b_A6'] + 1e-9}) > 1e-12


def _section(text: str, start: str, stop: str | None) -> str:
  body = text.split(start, 1)[1]
  return body if stop is None else body.split(stop, 1)[0]


def test_render_reproduces_the_committed_sections():
  # The sections R13 to R16 are rendered again from the parquets, with the bench_adj points of
  # the records, and compared with the file. The header and headings carry the labels.
  runs = {
    name: script.Run(script.load_point(name), script.load_new(name), 0.0, 0.0, 0.0, 0.0)
    for name in REGIONS
  }
  for name, adj in RECORDED_BENCH_ADJ.items():
    runs[name].bench_adj = adj
    runs[name].bench_adj_summary = summarize_boot(
      {'bench_adj': adj}, script.load_stored(name), ['bench_adj']
    )
  text = script.render(runs, 'HEAD', ['| row |'] * 3)
  committed = _results_text()
  marks = ('## R13', '## R14', '## R15', '## R16', None)
  for start, stop in zip(marks[:-1], marks[1:], strict=True):
    assert _section(text, start, stop) == _section(committed, start, stop), start
  # The header from the bootstrap bullet on depends only on N_BOOT, SEED and G10_LIMIT.
  header = _section(text, '- Bootstrap:', '## Checks')
  assert header == _section(committed, '- Bootstrap:', '## Checks')
  script.check_printed_identity({n: runs[n].point for n in script.R13_REGIONS}, text)
  _check_labels(text)


# The bench_adj points in $1,000s as the results files print them: benchmark.md:28 (1991.3) and
# psid.md:187 (11.9254).
RECORDED_BENCH_ADJ = {'R': 1.9913, 'R_psid': 0.0119254}


def _check_labels(text: str) -> None:
  headings = [line for line in text.splitlines() if line.startswith('#')]
  assert len(headings) >= 5
  assert all('*exploratory*' in line for line in headings), headings
  flat = ' '.join(text.split())
  assert '`bench_or` is not `bench_adj`' in flat
  assert "Sant'Anna and Zhao (2020)" in flat
  r14 = text.split('## R14')[1].split('## R15')[0]
  assert "Sant'Anna" not in r14
  for samples in script.LOADS:
    assert f'`{", ".join(samples)}`' in flat


# The committed results file.


def _results_text() -> str:
  return script.OUTPUT.read_text()


def test_results_file_prints_the_identity_from_the_stored_points():
  text = _results_text()
  for name in ('R', 'R_psid', 'R_L', 'R_N'):
    printed, residual = script.printed_identity(script.load_point(name))
    assert abs(residual) <= Decimal('0.01')
    assert _identity_line(name, printed) in text, name


def test_results_file_labels_and_citations():
  _check_labels(_results_text())


def test_plan5_scope_is_the_five_regions():
  assert script.PLAN5_REGIONS == ('R', 'R_psid', 'R_L', 'R_N', 'R_P')


def test_region_digests_name_exactly_the_plan5_regions():
  named = [line.split(':')[0].strip(' -') for line in script._region_digests()]
  assert named == list(script.PLAN5_REGIONS)


def test_frames_are_built_for_exactly_the_plan5_regions(monkeypatch):
  seen = []
  monkeypatch.setattr(script, 'covariate_frame', lambda spec, root: seen.append(spec.name))
  frames = script.plan5_frames()
  assert list(frames) == list(script.PLAN5_REGIONS)
  assert seen == list(script.PLAN5_REGIONS)
