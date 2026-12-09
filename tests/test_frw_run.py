"""Tests for `scripts/nsw_frw.py` (plan 6, Task 4). No outcome loads.

The plan's five tests read the committed outputs of the one real run. The other tests check the
script's helpers on synthetic inputs, and the committed files against what those helpers give, so
a wrong helper fails here even though `main` never runs in a test. `main` loads outcomes and is
never called. An autouse fixture makes every outcome route and the access-log writer raise, so a
wrong call fails instead of loading.
"""

import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from nsw_causal import arms, nsw, realdata, region_frames, sampledef, weighted_arms
from nsw_causal.arms import ArmFit
from nsw_causal.basis import phi
from nsw_causal.bootstrap import stratified_bootstrap
from nsw_causal.calibrate import CalibrationError
from nsw_causal.design import CONFIG
from nsw_causal.frw import Agreement, count_weights, frw_bootstrap, frw_weights
from nsw_causal.frw_stat import (
  frw_a2_a6_stat,
  frw_arm_stat,
  frw_placebo_stat,
  frw_pretrend_stat,
)
from nsw_causal.realdata import (
  ARMS_BOOT,
  bootstrap_groups,
  placebo_stat,
  pretrend_stat,
  retained_frame,
  summarize_boot,
)
from nsw_causal.region_frames import REGIONS, covariate_frame
from nsw_causal.sampledef import NO74_PHI, NO74_PHI_D
from tests.test_realdata import make_covariates, make_region, make_y

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'reports' / 'nsw' / 'results'
LABELS = ('pass', 'inconclusive', 'material discrepancy', 'detected difference')


def _load(name: str):
  spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


script = _load('nsw_frw')
lower_bound_script = _load('nsw_lower_bound')


@pytest.fixture(autouse=True)
def _no_outcome_route(monkeypatch):
  def refuse(*args, **kwargs):
    raise RuntimeError('a test tried to load outcomes or write the access log')

  monkeypatch.setattr(nsw, 'load_outcomes', refuse)
  monkeypatch.setattr(nsw, 'log_access', refuse)
  monkeypatch.setattr(region_frames, 'read_lalonde_outcomes', refuse)


REAL_RAW = {
  nsw.REPO_ROOT / 'data/raw/nsw': 9,  # column index of re78
  nsw.REPO_ROOT / 'data/raw/nsw_lalonde': 8,
}
_REAL_LOADTXT = np.loadtxt


def _guarded_loadtxt(fname, *args, **kwargs):
  """Refuse a real raw file unless `usecols` is given and leaves out its re78 column."""
  if isinstance(fname, str | os.PathLike):
    path = Path(fname).resolve()
    for folder, outcome in REAL_RAW.items():
      if path.is_relative_to(folder):
        usecols = kwargs.get('usecols')
        if usecols is None or outcome in np.atleast_1d(list(usecols)) or -1 in list(usecols):
          raise RuntimeError(f'a test tried to read the outcome column of {path.name}')
  return _REAL_LOADTXT(fname, *args, **kwargs)


@pytest.fixture(autouse=True)
def _block_real_raw_files(monkeypatch):
  """Replace the conftest guard, which refuses every read of data/raw/nsw, as
  `tests/test_region_frames.py` does: a real raw file is read only through `usecols` that
  leave out re78, so the covariate frames can be built and no outcome is read."""
  monkeypatch.setattr(np, 'loadtxt', _guarded_loadtxt)


# Reading the results file.


def read(name: str) -> str:
  return (RESULTS / name).read_text()


def sections(text: str) -> dict[str, str]:
  """The `## ` sections of `text`, keyed by their heading line without `## `."""
  out = {}
  for part in re.split(r'^## ', text, flags=re.MULTILINE)[1:]:
    heading, _, body = part.partition('\n')
    out[heading] = body
  return out


@dataclasses.dataclass(frozen=True)
class Section:
  region: str
  text: str

  def row(self, column: str) -> str:
    rows = [line for line in self.text.splitlines() if line.startswith(f'| `{column}`')]
    assert len(rows) == 1, (self.region, column, rows)
    return rows[0]

  @property
  def placebo_row(self) -> str:
    return self.row('delta_p')

  @property
  def pretrend_row(self) -> str:
    return self.row('pretrend')


def section(text: str, region: str) -> Section:
  found = [body for heading, body in sections(text).items() if heading.startswith(f'{region}: ')]
  assert len(found) == 1, (region, len(found))
  return Section(region, found[0])


def cells(line: str) -> list[str]:
  return [cell.strip() for cell in line.strip().strip('|').split('|')]


def agreement_lines(text: str) -> list[list[str]]:
  """The data rows of the agreement table, as cells."""
  found = [body for heading, body in sections(text).items() if heading.startswith('Agreement')]
  assert len(found) == 1
  rows = [cells(line) for line in found[0].splitlines() if line.startswith('| ')]
  return [row for row in rows if row[1].startswith('`')]


def agreement_rows(text: str) -> list[tuple[str, float, bool]]:
  """(column, level, ok) of each row of the printed agreement table, in order."""
  return [
    (row[1].strip('`'), int(row[2].rstrip('%')) / 100, row[-1] == 'yes')
    for row in agreement_lines(text)
  ]


# Plan tests (plan 6, Task 4 Step 1).


def test_r_p_psid_placebo_has_no_verdict():
  row = section(read('frw.md'), 'R_P,psid').placebo_row
  assert 'withheld (R4)' in row
  assert not any(
    label in row
    for label in ('pass', 'inconclusive', 'material discrepancy', 'detected difference')
  )


def test_agreement_table_matches_the_rule():
  # the printed table is what D4 gives on the committed draws; pass or fail is a finding (D7)
  assert agreement_rows(read('frw.md')) == [(a.column, a.level, a.ok) for a in script.agreements()]


def test_frw_points_are_the_frozen_points():
  for region in script.RUNS:
    point, frozen = script.load_points(region)
    assert point == pytest.approx(frozen, abs=1e-10)


def test_frozen_points_match_the_record():
  # bench and b_A2 on R and R_psid against `nsw_lower_bound.SAMPLES`, within half a printed unit
  for sample in lower_bound_script.SAMPLES:
    _, frozen = script.load_points(sample.region)
    assert abs(1000 * frozen['bench'] - sample.bench.value) <= sample.bench.half_unit
    assert abs(1000 * frozen['b_A2'] - sample.b_a2.value) <= sample.b_a2.half_unit


def test_r_p_psid_sizes():
  sizes = {k: v.size for k, v in bootstrap_groups(covariate_frame(script.R_P_PSID)).items()}
  assert sizes == script.R_P_PSID.sizes


# Synthetic inputs.

SIZES = {'treated': 40, 'control': 50, 'cps': 300}


@pytest.fixture(scope='module')
def synthetic():
  covariates = make_covariates(SIZES, 20261208)
  frame = retained_frame(covariates, make_region(covariates, {}))
  return frame, make_y(frame), bootstrap_groups(frame)


def _re75(frame: pl.DataFrame) -> np.ndarray:
  return frame.get_column('re75').to_numpy().astype(np.float64) / 1000.0


def _draws(n: int, columns: dict[str, list[float]]) -> pl.DataFrame:
  return pl.DataFrame({'rep': list(range(n)), **columns})


# The settings and the runs.


def test_settings_are_the_pinned_ones():
  assert script.N_BOOT == 2000
  assert script.FRW_SEED == 20261217
  assert script.FROZEN_SEED == 20261209
  assert script.MC_SEED == 20261218
  assert script.K == 3.0
  assert script.LEVELS == (0.90, 0.95)
  assert script.POINT_TOL == 1e-10
  assert script.COUNT_TOL == 1e-8
  assert script.A3_TOL == 1e-6  # D8
  assert script.COUNT_TOLS == {'att_A3': 1e-6, 'b_A3': 1e-6, 'a3_dropped': 0.0}
  assert script.N_COUNT_CHECK == 10
  assert script.G10_LIMIT == 20
  assert script.PURPOSE == 'post-G5 exploratory fractional-random-weight bootstrap (R18)'
  assert script.LOADS == (
    ('treated', 'control', 'cps'),
    ('treated', 'control', 'psid'),
    ('lalonde treated', 'lalonde control'),
  )
  assert script.WITHHELD_TEXT == 'withheld (R4)'


def test_r_p_psid_spec_is_r_psid_with_the_placebo_region():
  assert script.R_P_PSID == dataclasses.replace(
    REGIONS['R_psid'],
    name='R_P,psid',
    region_file='region_placebo_psid.parquet',
    region_sha256='dc2b6cc92aa8f7991317b02c4d8f9ca53ae33bfe60449d8a2fe1802de80270d2',
    stored_boot='',
    sizes={'treated': 71, 'control': 79, 'comparison': 1051},
  )


def test_runs_are_the_five_regions_of_the_brief():
  assert list(script.RUNS) == ['R', 'R_psid', 'R_L', 'R_P', 'R_P,psid']
  specs = {region: run.spec for region, run in script.RUNS.items()}
  assert specs == {
    'R': REGIONS['R'],
    'R_psid': REGIONS['R_psid'],
    'R_L': REGIONS['R_L'],
    'R_P': REGIONS['R_P'],
    'R_P,psid': script.R_P_PSID,
  }
  kinds = {region: run.statistic for region, run in script.RUNS.items()}
  assert kinds == {
    'R': 'arms',
    'R_psid': 'arms',
    'R_L': 'a2_a6',
    'R_P': 'placebo',
    'R_P,psid': 'placebo',
  }
  sources = {region: run.outcomes for region, run in script.RUNS.items()}
  assert sources == {'R': 'cps', 'R_psid': 'psid', 'R_L': 'lalonde', 'R_P': None, 'R_P,psid': None}
  regenerated = {region: run.regenerated for region, run in script.RUNS.items()}
  assert regenerated == {
    'R': (),
    'R_psid': (),
    'R_L': (),
    'R_P': ('pretrend',),
    'R_P,psid': ('placebo', 'pretrend'),
  }


def test_columns_are_the_22_of_d7_on_cps_and_every_arm_on_r_psid():
  arms = ('bench', 'bench_adj', *(f'{p}_{arm}' for arm in ARMS_BOOT for p in ('att', 'b')))
  assert script.RUNS['R'].columns == arms
  assert script.RUNS['R_psid'].columns == arms
  assert script.RUNS['R_L'].columns == ('bench', 'att_A2', 'b_A2', 'att_A6', 'b_A6')
  assert script.RUNS['R_P'].columns == ('delta_p', 'exp_p', 'pretrend')
  assert script.RUNS['R_P,psid'].columns == ('delta_p', 'exp_p', 'pretrend')
  assert script.AGREEMENT_REGIONS == ('R', 'R_P', 'R_L')
  counts = [len(script.RUNS[region].columns) for region in script.AGREEMENT_REGIONS]
  assert counts == [14, 3, 5]
  plan = script.agreement_plan()
  assert len(plan) * 2 == 88
  assert plan[:3] == [('R', 'bench', 0.90), ('R', 'bench', 0.95), ('R', 'bench_adj', 0.90)]
  assert plan[-1] == ('R_L', 'b_A6', 0.95)
  assert [r for r, _, _ in plan] == ['R'] * 28 + ['R_P'] * 6 + ['R_L'] * 10


def test_file_names():
  assert script.frw_path('R').name == 'boot_frw_R.parquet'
  assert script.frw_path('R_P,psid').name == 'boot_frw_R_P_psid.parquet'
  assert script.frozen_path('R_P').name == 'boot_frozen_R_P.parquet'
  assert script.frozen_path('R_P,psid').name == 'boot_frozen_R_P_psid.parquet'
  assert script.frw_path('R_L').parent == RESULTS
  assert script.OUTPUT == RESULTS / 'frw.md'


# The statistics of each run.


def test_frozen_stat_is_the_frozen_statistic_of_each_kind(synthetic):
  frame, y, groups = synthetic
  arms = realdata.arm_stat(frame, y, with_benchmark=True)(groups)
  assert script.frozen_stat('R', frame, y)(groups) == arms
  assert script.frozen_stat('R_psid', frame, y)(groups) == arms
  no74 = sampledef.a2_a6_stat(phi(frame, NO74_PHI), phi(frame, NO74_PHI_D), y, _re75(frame))
  assert script.frozen_stat('R_L', frame, y)(groups) == no74(groups)
  placebo = placebo_stat(frame)(groups) | pretrend_stat(frame)(groups)
  assert script.frozen_stat('R_P', frame)(groups) == placebo
  assert script.frozen_stat('R_P,psid', frame)(groups) == placebo


def test_frw_stat_is_the_weighted_statistic_of_each_kind(synthetic):
  frame, y, groups = synthetic
  w = frw_weights({k: v.size for k, v in groups.items()}, np.random.default_rng(5))
  arms = frw_arm_stat(frame, y, with_benchmark=True)(w)
  assert script.frw_stat('R', frame, y)(w) == arms
  assert script.frw_stat('R_psid', frame, y)(w) == arms
  assert set(ARMS_BOOT) <= {key.removeprefix('att_') for key in arms if key.startswith('att_')}
  no74 = frw_a2_a6_stat(frame, phi(frame, NO74_PHI), phi(frame, NO74_PHI_D), y, _re75(frame))
  assert script.frw_stat('R_L', frame, y)(w) == no74(w)
  placebo = frw_placebo_stat(frame)(w) | frw_pretrend_stat(frame)(w)
  assert script.frw_stat('R_P', frame)(w) == placebo
  assert script.frw_stat('R_P,psid', frame)(w) == placebo


@pytest.mark.parametrize('region', ['R', 'R_psid', 'R_L', 'R_P', 'R_P,psid'])
def test_frw_stat_at_unit_weights_is_the_frozen_stat(synthetic, region):
  frame, y, groups = synthetic
  new = script.frw_stat(region, frame, y)(script.unit_weights(groups))
  old = script.frozen_stat(region, frame, y)(groups)
  assert script.point_errors(new, old) == []
  assert script.comparable(new).keys() == script.comparable(old).keys()


def test_regenerated_stat(synthetic):
  frame, _, groups = synthetic
  assert script.regenerated_stat('R_P', frame)(groups) == pretrend_stat(frame)(groups)
  both = placebo_stat(frame)(groups) | pretrend_stat(frame)(groups)
  assert script.regenerated_stat('R_P,psid', frame)(groups) == both
  for region in ('R', 'R_psid', 'R_L'):
    with pytest.raises(ValueError, match='no frozen statistic'):
      script.regenerated_stat(region, frame)


def test_merged_joins_the_keys_and_refuses_a_clash():
  def a(w):
    return {'x': 1.0, 'fail_x': 0.0}

  def b(w):
    return {'y': 2.0}

  assert script.merged(a, b)({}) == {'x': 1.0, 'fail_x': 0.0, 'y': 2.0}
  with pytest.raises(ValueError, match='fail_x'):
    script.merged(a, a)({})


def test_unit_weights():
  weights = script.unit_weights({'treated': np.array([3, 5]), 'control': np.array([0, 1, 2])})
  assert {k: v.tolist() for k, v in weights.items()} == {
    'treated': [1.0, 1.0],
    'control': [1.0, 1.0, 1.0],
  }


# Assert 1: the points.


def test_comparable_drops_the_fingerprint_and_the_linalg_flags():
  point = {'fingerprint': 9.0, 'att_A1': 1.0, 'fail_A1': 0.0, 'linalg_A1': 0.0, 'bench': 2.0}
  assert script.comparable(point) == {'att_A1': 1.0, 'fail_A1': 0.0, 'bench': 2.0}


def test_point_errors():
  frozen = {'fingerprint': 9.0, 'att_A1': 1.0, 'fail_A1': 0.0, 'bench': 2.0}
  frw = {'att_A1': 1.0 + 5e-11, 'fail_A1': 0.0, 'linalg_A1': 0.0, 'bench': 2.0}
  assert script.point_errors(frw, frozen) == []
  assert script.point_errors(frw | {'bench': 2.0 + 2e-10}, frozen) == [
    'bench: the FRW point differs from the frozen point by 2e-10'
  ]
  assert script.point_errors(frw | {'linalg_A1': 1.0}, frozen) == [
    'linalg_A1: a LinAlgError at unit weights'
  ]
  missing = {k: v for k, v in frw.items() if k != 'bench'}
  assert script.point_errors(missing, frozen) == [
    "the keys differ: FRW only [], frozen only ['bench']"
  ]
  nan = frw | {'att_A1': math.nan}
  assert script.point_errors(nan, frozen) == ['att_A1: NaN in one point and not in the other']
  both_nan = script.point_errors(nan, frozen | {'att_A1': math.nan})
  assert both_nan == []


def test_largest_point_gap():
  frozen = {'fingerprint': 9.0, 'a': 1.0, 'b': math.nan}
  frw = {'a': 1.0 + 3e-12, 'b': math.nan, 'linalg_a': 0.0}
  assert script.largest_point_gap(frw, frozen) == pytest.approx(3e-12, rel=1e-3)
  two = script.largest_point_gap(frw | {'c': 2.0 - 5e-12}, frozen | {'c': 2.0})
  assert two == pytest.approx(5e-12, rel=1e-3)
  assert script.largest_point_gap({'a': 1.0}, {'a': 1.0}) == 0.0


# Assert 2: replicates 0 to 9 of the frozen scheme at count weights.


def test_frozen_draws_of_are_the_stratified_draws(synthetic):
  _, _, groups = synthetic
  seen = []

  def record(draw):
    seen.append(draw)
    return {'x': 0.0}

  stratified_bootstrap(groups, record, 4, seed=20261209)
  draws = script.frozen_draws_of(groups, 3)
  assert len(draws) == 3
  for new, old in zip(draws, seen[:3], strict=True):
    assert {k: v.tolist() for k, v in new.items()} == {k: v.tolist() for k, v in old.items()}


def test_count_weight_frame_reproduces_the_frozen_statistic_on_each_draw(synthetic):
  frame, y, groups = synthetic
  draws = script.frozen_draws_of(groups, 3)
  new = script.count_weight_frame(groups, draws, script.frw_stat('R', frame, y))
  old = stratified_bootstrap(groups, script.frozen_stat('R', frame, y), 3, seed=20261209)
  assert new.get_column('rep').to_list() == [0, 1, 2]
  assert new.get_column('fingerprint').to_list() == old.get_column('fingerprint').to_list()
  gaps = script.count_weight_gaps(new, old, script.COUNT_CHECK['R'])
  assert set(gaps) == set(script.COUNT_CHECK['R'])
  assert max(gaps.values()) <= 1e-8


def test_count_check_columns():
  assert script.COUNT_CHECK == {
    'R': ('fingerprint', *script.RUNS['R'].columns, 'a3_dropped'),
    'R_P': ('delta_p', 'exp_p'),
  }


def test_count_weight_gaps():
  old = _draws(3, {'x': [1.0, 2.0, math.nan], 'fingerprint': [5.0, 6.0, 7.0]})
  new = _draws(2, {'x': [1.0, 2.0 + 3e-9], 'fingerprint': [5.0, 6.0]})
  assert script.count_weight_gaps(new, old, ('x', 'fingerprint')) == pytest.approx(
    {'x': 3e-9, 'fingerprint': 0.0}, rel=1e-6
  )
  nan_moved = _draws(3, {'x': [1.0, math.nan, 3.0], 'fingerprint': [5.0, 6.0, 7.0]})
  assert script.count_weight_gaps(nan_moved, old, ('x',)) == {'x': math.inf}
  shuffled = old.sort('rep', descending=True)
  assert script.count_weight_gaps(new, shuffled, ('x',))['x'] == pytest.approx(3e-9, rel=1e-6)
  with pytest.raises(ValueError, match='rep'):
    script.count_weight_gaps(new.with_columns(pl.col('rep').add(1)), old, ('x',))


def test_count_errors():
  assert script.count_errors({'fingerprint': 0.0, 'att_A3': 1e-8, 'bench': 0.0}) == []
  assert script.count_errors({'fingerprint': 1.0, 'att_A3': 2e-6, 'bench': math.inf}) == [
    'fingerprint: the regenerated draw is not the stored draw',
    'att_A3: differs from the stored value by 2e-06 (limit 1e-06)',
    'bench: differs from the stored value by inf (limit 1e-08)',
  ]


def test_count_errors_give_a3_1e_6_and_every_other_column_1e_8():
  # D8: only att_A3 and b_A3 are loosened. The stored count of A3's dropped terms must match.
  inside = {'att_A3': 9.9e-7, 'b_A3': 1e-6, 'att_A2': 1e-8, 'b_A6': 1e-8, 'a3_dropped': 0.0}
  assert script.count_errors(inside) == []
  outside = {
    'b_A3': 1.1e-6,
    'att_A2': 2e-8,
    'b_A4': 2e-8,
    'att_A6': 2e-8,
    'bench_adj': 2e-8,
    'a3_dropped': 1.0,
  }
  assert script.count_errors(outside) == [
    'b_A3: differs from the stored value by 1.1e-06 (limit 1e-06)',
    'att_A2: differs from the stored value by 2e-08 (limit 1e-08)',
    'b_A4: differs from the stored value by 2e-08 (limit 1e-08)',
    'att_A6: differs from the stored value by 2e-08 (limit 1e-08)',
    'bench_adj: differs from the stored value by 2e-08 (limit 1e-08)',
    'a3_dropped: differs from the stored value by 1 (limit 0)',
  ]


def test_dropped_errors_compare_each_draw():
  same = [[], ['re74_2']]
  assert script.dropped_errors(same, [[], ['re74_2']]) == []
  assert script.dropped_errors(same, [[], []]) == [
    "replicate 1: A3 dropped ['re74_2'] in the frozen fit and [] at count weights"
  ]
  assert script.dropped_errors([None, []], [[], []]) == [
    'replicate 0: A3 dropped None in the frozen fit and [] at count weights'
  ]
  with pytest.raises(ValueError):
    script.dropped_errors([[]], [[], []])


def test_a3_dropped_lists_fit_both_arms_on_each_draw(synthetic, monkeypatch):
  frame, _, groups = synthetic
  draws = script.frozen_draws_of(groups, 2)
  seen = []

  def rows(part):
    return part.get_column('sample').cast(pl.String).to_list(), part.get_column('row').to_list()

  def frozen(frame_t, frame_c, y_c, terms):
    seen.append(('frozen', rows(frame_t), rows(frame_c), tuple(terms)))
    if len(seen) == 3:
      raise CalibrationError('synthetic')
    return ArmFit('A3', 0.0, np.zeros(frame_c.height), 0.0, {'dropped': ['u75'], 'terms': []})

  def weighted(frame_t, frame_c, y_c, terms, u_t, u_c):
    seen.append(('frw', rows(frame_t), rows(frame_c), tuple(terms), u_t.tolist(), u_c.tolist()))
    return ArmFit('A3', 0.0, np.zeros(frame_c.height), 0.0, {'dropped': [], 'terms': []})

  monkeypatch.setattr(arms, 'a3_calibration', frozen)
  monkeypatch.setattr(weighted_arms, 'a3_w', weighted)
  old, new = script.a3_dropped_lists(frame, groups, draws)
  assert old == [['u75'], None] and new == [[], []]
  terms = tuple(CONFIG.phi_terms)
  t, k = groups['treated'], groups['comparison']
  for i, draw in enumerate(draws):
    # The frozen arm fits the drawn rows, the weighted arm every man at the draw's counts.
    assert seen[2 * i] == (
      'frozen',
      rows(frame[draw['treated']]),
      rows(frame[draw['comparison']]),
      terms,
    )
    counts = count_weights(groups, draw)
    assert seen[2 * i + 1] == (
      'frw',
      rows(frame[t]),
      rows(frame[k]),
      terms,
      counts['treated'].tolist(),
      counts['comparison'].tolist(),
    )


def test_a3_dropped_lists_are_the_frozen_arm_on_the_drawn_rows(synthetic):
  frame, y, groups = synthetic
  draws = script.frozen_draws_of(groups, 3)
  old, new = script.a3_dropped_lists(frame, groups, draws)
  for draw, dropped in zip(draws, old, strict=True):
    fit = arms.a3_calibration(
      frame[draw['treated']], frame[draw['comparison']], y[draw['comparison']], CONFIG.phi_terms
    )
    assert dropped == fit.info['dropped']
  assert new == old


def test_a3_drops_the_same_terms_on_the_first_ten_draws_of_r(r_frame):
  # Covariates only: A3's weights and its dropped terms never read y.
  groups = bootstrap_groups(r_frame)
  old, new = script.a3_dropped_lists(r_frame, groups, script.frozen_draws_of(groups, 10))
  assert script.dropped_errors(old, new) == []
  stored = script.stored_frame('R').head(10).get_column('a3_dropped').to_list()
  assert [len(d) for d in old] == stored


def test_gaps_by_arm():
  gaps = {'fingerprint': 0.0, 'att_A1': 1e-9, 'b_A1': 3e-9, 'bench': 0.0, 'delta_p': 2e-12}
  assert script.gaps_by_arm(gaps) == {'A1': 3e-9, 'bench': 0.0, 'A2': 2e-12}


def test_arm_of():
  assert script.arm_of('att_A3') == 'A3'
  assert script.arm_of('b_A6') == 'A6'
  assert script.arm_of('delta_p') == 'A2'
  assert script.arm_of('pretrend') == 'pretrend'
  for column in ('bench', 'bench_adj', 'exp_p', 'fingerprint'):
    assert script.arm_of(column) is None


@pytest.fixture(scope='module')
def r_frame():
  return covariate_frame(REGIONS['R'])


@pytest.fixture(scope='module')
def r_p_frame():
  return covariate_frame(REGIONS['R_P'])


@pytest.fixture(scope='module')
def r_p_psid_frame():
  return covariate_frame(script.R_P_PSID)


def test_the_first_ten_draws_on_r_are_the_stored_draws(r_frame):
  # Covariates only: the fingerprint is a crc32 of the drawn positions.
  draws = script.frozen_draws_of(bootstrap_groups(r_frame), 10)
  stored = pl.read_parquet(RESULTS / 'boot_r_cps_step6.parquet').sort('rep').head(10)
  assert [realdata._fingerprint(d) for d in draws] == stored.get_column('fingerprint').to_list()


def test_count_weights_on_r_p_reproduce_the_placebo_replicates(r_p_frame):
  # Assert 2 on R_P reads no outcome, so it runs here on the first three draws.
  groups = bootstrap_groups(r_p_frame)
  draws = script.frozen_draws_of(groups, 3)
  new = script.count_weight_frame(groups, draws, script.frw_stat('R_P', r_p_frame))
  gaps = script.count_weight_gaps(new, script.stored_frame('R_P'), script.COUNT_CHECK['R_P'])
  assert script.count_errors(gaps) == []


def test_stored_frame_reads_the_frozen_files():
  assert_frame_equal(
    script.stored_frame('R'), pl.read_parquet(RESULTS / 'boot_r_cps_step6.parquet').sort('rep')
  )
  assert_frame_equal(
    script.stored_frame('R_P'), pl.read_parquet(RESULTS / 'placebo_boot.parquet').sort('rep')
  )
  assert script.stored_frame('R_P,psid') is None


# Assert 3: the four hand-checked rows.


def _cited_row(source: str) -> dict[str, str]:
  """The cited table row, keyed by the header of its table."""
  name, number = source.split(':')
  lines = (RESULTS / name).read_text().splitlines()
  index = int(number) - 1
  start = index
  while not lines[start - 1].startswith('|---'):
    start -= 1
  header = cells(lines[start - 2])
  return dict(zip(header, cells(lines[index]), strict=True))


def test_records_transcribe_the_cited_lines():
  sources = []
  for region, records in script.RECORDS.items():
    for record in records:
      cited = _cited_row(record.source)
      assert {key: cited[key] for key in record.printed} == record.printed, (region, record)
      sources.append(record.source)
  assert sources == ['pretrend.md:20', 'psid.md:155', 'psid.md:156', 'psid.md:176']
  assert [r.column for r in script.RECORDS['R_P,psid']] == ['delta_p', 'exp_p', 'pretrend']
  assert [r.column for r in script.RECORDS['R_P']] == ['pretrend']
  for records in script.RECORDS.values():
    for record in records:
      assert set(record.printed) == {
        'point',
        'lo90',
        'hi90',
        'lo95',
        'hi95',
        'boot_sd',
        'n_failed',
      }


def _summary(**values: float) -> pl.DataFrame:
  row = {'column': 'x', 'n_failed': 3} | values
  return pl.DataFrame([row], schema=realdata.SUMMARY_SCHEMA)


def test_record_errors_accept_half_a_printed_unit_and_flag_more():
  record = script.Record(
    'x',
    'f.md:1',
    {
      'point': '-464.583',
      'lo90': '-1074.17',
      'hi90': '159.327',
      'lo95': '-1184.03',
      'hi95': '260.779',
      'boot_sd': '375.912',
      'n_failed': '3',
    },
  )
  close = _summary(
    point=-0.4645834,
    lo90=-1.0741749,
    hi90=0.1593274,
    lo95=-1.1840251,
    hi95=0.2607794,
    boot_sd=0.3759116,
  )
  assert script.record_errors(close, [record]) == []
  off = close.with_columns(
    pl.lit(-1.07418).alias('lo90'), pl.lit(4).cast(pl.Int64).alias('n_failed')
  )
  errors = script.record_errors(off, [record])
  assert len(errors) == 2
  assert errors[0].startswith('x lo90: -1074.18 dollars against -1074.17 printed at f.md:1')
  assert errors[1] == 'x n_failed: 4 against 3 printed at f.md:1'


def test_half_unit():
  assert script.half_unit('-1074.17') == pytest.approx(0.005)
  assert script.half_unit('-1431.2') == pytest.approx(0.005)
  assert script.half_unit('159.327') == pytest.approx(0.0005)
  assert script.half_unit('695.74') == pytest.approx(0.0005)


# Assert 4 and 5: the access log and the processed parquets.

LOG = (
  b'| time | samples | purpose | status | head |\n|---|---|---|---|---|\n'
  b'| t | a | p | granted | x |\n'
)


def _log_rows(samples_list, purpose=None, status='granted') -> bytes:
  purpose = script.PURPOSE if purpose is None else purpose
  return b''.join(
    f'| 2026-12-08T00:00:00+00:00 | {", ".join(s)} | {purpose} | {status} | abc1234 |\n'.encode()
    for s in samples_list
  )


def test_check_access_log_accepts_the_three_rows():
  rows = script.check_access_log(LOG, LOG + _log_rows(script.LOADS))
  assert len(rows) == 3


@pytest.mark.parametrize(
  'after',
  [
    LOG.replace(b'| t |', b'| T |') + _log_rows(script.LOADS),
    LOG + _log_rows(script.LOADS[:2]),
    LOG + _log_rows((script.LOADS[1], script.LOADS[0], script.LOADS[2])),
    LOG + _log_rows(script.LOADS, purpose='another purpose'),
    LOG + _log_rows(script.LOADS, status='refused'),
    LOG + _log_rows((*script.LOADS, script.LOADS[0])),
  ],
)
def test_check_access_log_refuses_each_wrong_log(after):
  with pytest.raises(AssertionError):
    script.check_access_log(LOG, after)


def test_changed_digests():
  assert script.changed_digests({'a': '1', 'b': '2'}, {'a': '1', 'b': '2'}) == []
  assert script.changed_digests({'a': '1', 'b': '2'}, {'a': '1', 'b': '3', 'c': '4'}) == ['b', 'c']
  assert script.changed_digests({'a': '1'}, {}) == ['a']


def test_parquet_digests_cover_every_processed_parquet():
  digests = script.parquet_digests(script.PROCESSED_DIR)
  assert sorted(digests) == sorted(p.name for p in script.PROCESSED_DIR.glob('*.parquet'))
  assert digests['region_placebo_psid.parquet'] == script.R_P_PSID.region_sha256


# The outcome loads.


def test_loads_run_in_order_and_a_failed_r_check_stops_them(monkeypatch):
  calls = []

  def load(samples, purpose, root=None):
    calls.append(('load', tuple(samples), purpose))
    rows = [(s, r, 1000.0 * (10 * i + r)) for i, s in enumerate(samples) for r in range(2)]
    return pl.DataFrame(
      {
        'sample': pl.Series([s for s, _, _ in rows], dtype=nsw.SAMPLE_DTYPE),
        'row': pl.Series([r for _, r, _ in rows], dtype=pl.UInt32),
        're78': [v for _, _, v in rows],
      }
    )

  def log(root, samples, purpose, status):
    calls.append(('log', tuple(samples), purpose, status))

  def lalonde(root=None):
    calls.append(('lalonde',))
    return {'treated': np.array([1.5, 2.5]), 'control': np.array([3.5])}

  monkeypatch.setattr(nsw, 'load_outcomes', load)
  monkeypatch.setattr(nsw, 'log_access', log)
  monkeypatch.setattr(region_frames, 'read_lalonde_outcomes', lalonde)

  out = script.load_all_outcomes(lambda cps: calls.append(('check', cps.height)))
  assert calls == [
    ('load', ('treated', 'control', 'cps'), script.PURPOSE),
    ('check', 6),
    ('load', ('treated', 'control', 'psid'), script.PURPOSE),
    ('log', ('lalonde treated', 'lalonde control'), script.PURPOSE, 'granted'),
    ('lalonde',),
  ]
  assert sorted(out) == ['cps', 'lalonde', 'psid']
  assert out['cps'].get_column('y').to_list() == [0.0, 1.0, 10.0, 11.0, 20.0, 21.0]
  assert out['psid'].filter(pl.col('sample').eq('psid')).get_column('y').to_list() == [20.0, 21.0]

  calls.clear()

  def failed(cps):
    raise AssertionError('R check failed')

  with pytest.raises(AssertionError, match='R check failed'):
    script.load_all_outcomes(failed)
  assert calls == [('load', ('treated', 'control', 'cps'), script.PURPOSE)]


def test_lalonde_outcomes_are_the_lalonde_men_and_the_cps_rows_of_the_dw_load():
  cps = pl.DataFrame(
    {
      'sample': pl.Series(['treated', 'control', 'cps', 'cps'], dtype=nsw.SAMPLE_DTYPE),
      'row': pl.Series([0, 0, 0, 1], dtype=pl.UInt32),
      'y': [-1.0, -2.0, 7.0, 8.0],
    }
  )
  values = {'treated': np.array([1000.0, 1001.0]), 'control': np.array([2000.0])}
  out = script.lalonde_outcomes(values, cps).sort('sample', 'row')
  assert out.get_column('sample').cast(pl.String).to_list() == [
    'treated',
    'treated',
    'control',
    'cps',
    'cps',
  ]
  assert out.get_column('row').to_list() == [0, 1, 0, 0, 1]
  assert out.get_column('y').to_list() == [1000.0, 1001.0, 2000.0, 7.0, 8.0]
  assert out.schema['sample'] == nsw.SAMPLE_DTYPE
  assert out.schema['row'] == pl.UInt32


# The runs of 2,000 replicates.


def test_run_frw_and_run_frozen_use_the_pinned_seeds(monkeypatch):
  calls = []

  def frw(groups, stat, n_boot=2000, *, seed):
    calls.append(('frw', n_boot, seed))
    return 'frw draws'

  def frozen(groups, stat, n_boot=2000, *, seed):
    calls.append(('frozen', n_boot, seed))
    return 'frozen draws'

  monkeypatch.setattr(script, 'frw_bootstrap', frw)
  monkeypatch.setattr(script, 'stratified_bootstrap', frozen)
  assert script.run_frw({}, None) == 'frw draws'
  assert script.run_frozen({}, None) == 'frozen draws'
  assert calls == [('frw', 2000, 20261217), ('frozen', 2000, 20261209)]


# The frozen draws.


def test_combine_frozen_joins_by_rep_and_sorts():
  stored = _draws(3, {'delta_p': [1.0, 2.0, 3.0]}).sort('rep', descending=True)
  extra = _draws(3, {'pretrend': [4.0, 5.0, 6.0]}).sample(fraction=1.0, shuffle=True, seed=1)
  out = script.combine_frozen(stored, extra)
  assert out.columns == ['rep', 'delta_p', 'pretrend']
  assert out.get_column('rep').to_list() == [0, 1, 2]
  assert out.get_column('pretrend').to_list() == [4.0, 5.0, 6.0]
  assert_frame_equal(script.combine_frozen(stored, None), stored.sort('rep'))
  assert_frame_equal(script.combine_frozen(None, extra), extra.sort('rep'))


def test_combine_frozen_refuses_a_clash_or_other_replicates():
  stored = _draws(3, {'x': [1.0, 2.0, 3.0]})
  with pytest.raises(ValueError, match='x'):
    script.combine_frozen(stored, stored)
  with pytest.raises(ValueError, match='rep'):
    script.combine_frozen(stored, _draws(2, {'y': [1.0, 2.0]}))
  shifted = _draws(3, {'y': [1.0, 2.0, 3.0]}).with_columns(pl.col('rep').add(1))
  with pytest.raises(ValueError, match='rep'):
    script.combine_frozen(stored, shifted)
  with pytest.raises(ValueError, match='no frozen replicates'):
    script.combine_frozen(None, None)


# D4: the agreement rule.


def test_agreements_for_calls_the_d4_rule_per_column_and_level(monkeypatch):
  calls = []

  def fake(column, frozen, frw, level, *, k=3.0, seed):
    calls.append((column, frozen.tolist(), frw.tolist(), level, k, seed))
    return Agreement(column, level, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)

  monkeypatch.setattr(script, 'agreement', fake)
  frozen = _draws(2, {'a': [1.0, 2.0], 'b': [3.0, math.nan]})
  frw = _draws(2, {'a': [5.0, 6.0], 'b': [7.0, 8.0]}).sort('rep', descending=True)
  found = script.agreements_for(frozen, frw, ('b', 'a'))
  assert [(a.column, a.level) for a in found] == [('b', 0.9), ('b', 0.95), ('a', 0.9), ('a', 0.95)]
  assert [c[0] for c in calls] == ['b', 'b', 'a', 'a']
  np.testing.assert_array_equal(calls[0][1], [3.0, math.nan])  # NaN is passed on to the rule
  assert calls[0][2] == [7.0, 8.0]  # in `rep` order
  assert calls[2][1:3] == ([1.0, 2.0], [5.0, 6.0])
  assert {(c[4], c[5]) for c in calls} == {(3.0, 20261218)}
  assert [c[3] for c in calls] == [0.90, 0.95, 0.90, 0.95]


def test_agreements_reads_the_three_cps_regions_in_order(monkeypatch):
  read_regions = []

  def frozen_draws(region):
    read_regions.append(('frozen', region))
    return pl.DataFrame({'rep': [0], **dict.fromkeys(script.RUNS[region].columns, [1.0])})

  def load_frw(region):
    read_regions.append(('frw', region))
    return pl.DataFrame({'rep': [0], **dict.fromkeys(script.RUNS[region].columns, [1.0])})

  def fake(column, frozen, frw, level, *, k=3.0, seed):
    return Agreement(column, level, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)

  monkeypatch.setattr(script, 'frozen_draws', frozen_draws)
  monkeypatch.setattr(script, 'load_frw', load_frw)
  monkeypatch.setattr(script, 'agreement', fake)
  found = script.agreements()
  assert sorted(set(read_regions)) == sorted(
    {(kind, r) for kind in ('frozen', 'frw') for r in ('R', 'R_P', 'R_L')}
  )
  assert [(a.column, a.level) for a in found] == [(c, lvl) for _, c, lvl in script.agreement_plan()]


def _agreement(column='x', level=0.9, *, ok=True) -> Agreement:
  # Both endpoints inside their tolerances: |-1.1 - -1.0| <= 0.2 and |2.2 - 2.0| <= 0.25.
  return Agreement(column, level, -1.0, 2.0, -1.1, 2.2, 0.2, 0.25, ok)


def test_agreement_table_rows_print_dollars_and_mark_a_finding():
  rows = script.agreement_table_rows(
    ['R', 'R_L'], [_agreement(), _agreement('b_A2', 0.95, ok=False)]
  )
  assert rows[0] == [
    'R',
    '`x`',
    '90%',
    '-1,000.00 to 2,000.00',
    '-1,100.00 to 2,200.00',
    '100.00',
    '200.00',
    '200.00',
    '250.00',
    'yes',
  ]
  assert rows[1][:3] == ['R_L', '`b_A2`', '95%']
  assert rows[1][-1] == script.NOT_OK
  assert script.NOT_OK.startswith('no')
  with pytest.raises(ValueError):
    script.agreement_table_rows(['R'], [_agreement(), _agreement()])


def test_endpoint_counts():
  inside = Agreement('x', 0.9, 0.0, 1.0, 0.1, 1.0, 0.2, 0.0, True)
  one_out = Agreement('x', 0.9, 0.0, 1.0, 0.5, 1.0, 0.2, 0.0, False)
  both_out = Agreement('x', 0.9, 0.0, 1.0, 0.5, 2.0, 0.2, 0.1, False)
  assert script.endpoint_counts([inside, one_out, both_out]) == (3, 6)


def test_agreement_section_states_the_count_and_lists_failed_rows(monkeypatch):
  plan = [('R', 'x', 0.9), ('R_L', 'y', 0.95)]
  monkeypatch.setattr(script, 'agreement_plan', lambda: plan)
  good = script.agreement_section([_agreement('x', 0.9), _agreement('y', 0.95)])
  assert '4 of 4 endpoint checks hold' in good
  assert 'No row fails' in good
  bad = Agreement('y', 0.95, 0.0, 1.0, 0.5, 1.0, 0.2, 0.0, False)
  text = script.agreement_section([_agreement('x', 0.9), bad])
  assert '3 of 4 endpoint checks hold' in text
  assert '1 of 2 rows fails' in text
  assert 'R_L `y` at 95%' in text
  assert agreement_rows(text) == [('x', 0.9, True), ('y', 0.95, False)]
  with pytest.raises(ValueError):
    script.agreement_section([_agreement('y', 0.9), _agreement('x', 0.95)])


# The region tables.


def test_dollars_and_interval():
  assert script.dollars(1.23456) == '1,234.56'
  assert script.dollars(-0.0005) == '-0.50'
  assert script.dollars(math.nan) == 'n/a'
  assert script.interval(-1.07417, 0.159327) == '-1,074.17 to 159.33'
  assert script.interval(math.nan, 1.0) == 'n/a'


def _placebo_draws(n_nan: int = 0, n_linalg: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
  rng = np.random.default_rng(3)
  n = 50
  delta = rng.normal(-1.0, 0.3, n)
  delta[:n_nan] = math.nan
  frozen = pl.DataFrame(
    {
      'rep': list(range(n)),
      'delta_p': delta,
      'exp_p': rng.normal(0.0, 0.3, n),
      'fail_A2': np.isnan(delta).astype(float),
      'pretrend': rng.normal(-2.0, 0.3, n),
      'fail_pretrend': np.zeros(n),
    }
  )
  linalg = np.zeros(n)
  linalg[:n_linalg] = 1.0
  frw = frozen.with_columns(
    pl.col('delta_p').fill_nan(-1.0).add(0.01),
    pl.lit(0.0).alias('fail_A2'),
    pl.Series('linalg_A2', linalg),
    pl.Series('linalg_pretrend', np.zeros(n)),
  )
  return frozen, frw


POINT = {'delta_p': -1.0, 'exp_p': -0.1, 'pretrend': -2.0}


def test_region_rows_print_the_frozen_and_frw_summaries():
  frozen, frw = _placebo_draws(n_nan=2, n_linalg=1)
  rows = script.region_rows('R_P', POINT, frozen, frw)
  assert [row[0] for row in rows] == [
    f'`{c}`, {script.LABELS[c]}' for c in ('delta_p', 'exp_p', 'pretrend')
  ]
  old = summarize_boot(POINT, frozen, ['delta_p']).row(0, named=True)
  new = summarize_boot(POINT, frw, ['delta_p']).row(0, named=True)
  assert rows[0][1:] == [
    '-1,000.00',
    script.interval(old['lo90'], old['hi90']),
    script.interval(old['lo95'], old['hi95']),
    '2',
    script.interval(new['lo90'], new['hi90']),
    script.interval(new['lo95'], new['hi95']),
    '0',
    '1',
  ]
  assert rows[1][-1] == 'n/a'  # exp_p is not a fit: no LinAlgError count
  assert rows[2][-1] == '0'
  assert len(rows[0]) == len(script.table_header('R_P'))


def test_only_the_r_p_psid_table_has_a_verdict_column_and_it_is_withheld():
  frozen, frw = _placebo_draws()
  assert 'verdict' not in script.table_header('R_P')
  assert script.table_header('R_P,psid')[-1] == 'verdict'
  rows = script.region_rows('R_P,psid', POINT, frozen, frw)
  by_column = {row[0].split('`')[1]: row for row in rows}
  assert by_column['delta_p'][-1] == 'withheld (R4)'
  assert by_column['pretrend'][-1] == 'withheld (R4)'
  assert by_column['exp_p'][-1] == 'n/a'
  text = script.region_section('R_P,psid', POINT, frozen, frw)
  placebo = Section('R_P,psid', text).placebo_row
  assert 'withheld (R4)' in placebo
  assert not any(label in placebo for label in LABELS)
  assert 'withheld (R4)' in Section('R_P,psid', text).pretrend_row
  assert script.R4_TEXT in text and 'R4: the PSID-1 placebo verdict stays withheld' in text
  assert script.R4_TEXT not in script.region_section('R_P', POINT, frozen, frw)
  for region in ('R', 'R_psid', 'R_L', 'R_P'):
    assert 'withheld (R4)' not in ' '.join(script.table_header(region))


def test_region_section_heading_names_the_region_and_exploratory():
  frozen, frw = _placebo_draws()
  for region in ('R_P', 'R_P,psid'):
    text = script.region_section(region, POINT, frozen, frw)
    assert text.startswith(f'## {region}: ')
    assert '*exploratory*' in text.splitlines()[0]
    found = section(text, region)
    assert found.placebo_row.startswith('| `delta_p`')


def test_g10_line_names_each_column_with_more_than_20_failed_replicates():
  frozen, frw = _placebo_draws(n_nan=21)
  line = script.g10_line('R_P,psid', frozen, frw)
  assert '`delta_p`' in line and '21' in line and 'frozen' in line and 'R_P,psid' in line
  assert '`pretrend`' not in line
  frozen, frw = _placebo_draws(n_nan=20)
  assert script.g10_line('R_P,psid', frozen, frw) == ''
  frw_failed = frw.with_columns(pl.lit(math.nan).alias('pretrend'))
  line = script.g10_line('R_P', frozen, frw_failed)
  assert '`pretrend`' in line and 'FRW' in line and '50' in line


def test_a3_line():
  frozen = pl.DataFrame({'rep': [0, 1, 2], 'a3_dropped': [0.0, 1.0, 2.0]})
  frw = pl.DataFrame({'rep': [0, 1, 2], 'a3_dropped': [0.0, 0.0, math.nan]})
  line = script.a3_line('R', frozen, frw)
  assert 'frozen 1.000' in line and 'FRW 0.000' in line and 'R' in line


def test_only_the_sections_of_r_and_r_psid_give_the_a3_line():
  # A section without its A3 line is still a substring of the file, so the render test cannot
  # see a missing line. Check it on each region's committed draws.
  for region in script.RUNS:
    point = script.load_points(region)[1]
    frozen, frw = script.frozen_draws(region), script.load_frw(region)
    text = script.region_section(region, point, frozen, frw)
    if region in ('R', 'R_psid'):
      assert script.a3_line(region, frozen, frw) in text, region
    else:
      assert 'A3 dropped terms' not in text, region


def test_a1_linalg_line():
  frw = {r: pl.DataFrame({'linalg_A1': np.zeros(2000)}) for r in ('R', 'R_psid')}
  frozen = {r: pl.DataFrame({'rep': list(range(2000)), 'fail_A1': 0.0}) for r in ('R', 'R_psid')}
  line = script.a1_linalg_line(frw, frozen)
  assert 'under the FRW scheme no A1 fit raised `LinAlgError`' in line
  assert 'Under the frozen scheme no A1 fit raised it either' in line
  assert '`simrun.ARM_FAILURES`' in line and 'unchanged' in line
  linalg = np.zeros(2000)
  linalg[:2] = 1.0
  frw['R_psid'] = pl.DataFrame({'linalg_A1': linalg})
  line = script.a1_linalg_line(frw, frozen)
  assert 'in 0 of 2,000 replicates on R and in 2 of 2,000 on R_psid' in line
  assert 'Under the frozen scheme no A1 fit raised it' in line
  frozen['R'] = frozen['R'].head(1999)
  with pytest.raises(ValueError, match='R'):
    script.a1_linalg_line(frw, frozen)


def test_header_states_the_scheme_the_rule_and_the_citation():
  text = script.header('abc1234', ['| 2026 | treated, control, cps | p | granted | x |'])
  assert text.startswith('# ') and '*exploratory*' in text.splitlines()[0]
  for snippet in (
    'git HEAD `abc1234`',
    '`| 2026 | treated, control, cps | p | granted | x |`',
    'SeedSequence(20261217)',
    'seed 20261209',
    '20261218',
    'Xu, Gotwalt, Hong, King and Meeker (2020)',
    'which the paper does not discuss',
    '(D5)',
    '(D4, with D7)',
    '88 checks',
    'withheld (R4)',
    '`sampledef.FAILURES`',
    '`simrun.ARM_FAILURES` and the frozen statistics are unchanged',
    script.PURPOSE,
  ):
    assert snippet in text, snippet
  for region, run in script.RUNS.items():
    assert f'{region}: `{run.spec.region_file}` `{run.spec.region_sha256}`' in text


def test_header_refuses_a_region_file_with_another_digest(monkeypatch):
  run = script.RUNS['R_P']
  wrong = dataclasses.replace(run, spec=dataclasses.replace(run.spec, region_sha256='0' * 64))
  monkeypatch.setitem(script.RUNS, 'R_P', wrong)
  with pytest.raises(AssertionError, match=run.spec.region_file):
    script.header('abc1234', [])


def test_raw_digests_are_checked_against_their_sums(tmp_path, monkeypatch):
  # Two synthetic files under a temporary root: only their digests are read and printed.
  digests = {}
  for folder, body in ((nsw.RAW_DIR, b'a\n'), (region_frames.RAW_LALONDE, b'b\n')):
    (tmp_path / folder).mkdir(parents=True)
    (tmp_path / folder / 'x.txt').write_bytes(body)
    digests[folder] = hashlib.sha256(body).hexdigest()
    (tmp_path / folder / 'SHA256SUMS').write_text(f'{digests[folder]}  x.txt\n')
  monkeypatch.setattr(script, 'ROOT', tmp_path)
  assert script._raw_digests() == [
    f'  - `{folder / "x.txt"}` `{digest}`' for folder, digest in digests.items()
  ]
  (tmp_path / region_frames.RAW_LALONDE / 'x.txt').write_bytes(b'c\n')
  with pytest.raises(AssertionError, match='x.txt'):
    script._raw_digests()


def test_importing_the_script_prints_and_logs_nothing(capsys):
  log = ROOT / 'reports' / 'nsw' / 'ACCESS_LOG.md'
  before = log.read_bytes()
  spec = importlib.util.spec_from_file_location('nsw_frw_again', ROOT / 'scripts' / 'nsw_frw.py')
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  assert tuple(capsys.readouterr()) == ('', '')
  assert log.read_bytes() == before
  assert callable(module.main)


def test_checks_section_reports_the_five_asserts():
  checks = script.Checks(
    point_gaps={'R': 1e-12, 'R_P': 0.0},
    count_gaps={'R': {'A3': 3e-9, 'bench': 0.0}, 'R_P': {'A2': 1e-12}},
    fingerprints=10,
    dropped=10,
    records=('pretrend.md:20', 'psid.md:155'),
    n_digests=8,
    seconds={'R': 21.0, 'R_P': 30.0},
  )
  text = script.checks_section(checks)
  assert text.startswith('## Checks before any file was written')
  for snippet in ('3e-09', '1e-12', 'pretrend.md:20', 'psid.md:155', '8', '10 of 10'):
    assert snippet in text
  assert '`att_A3` and `b_A3` within 1e-06 (D8)' in text
  assert "A3's dropped terms are the frozen arm's on 10 of 10 draws" in text


# The committed outputs of the run.


@pytest.fixture(scope='module')
def committed_agreements():
  return script.agreements()


def test_load_points_reads_the_metadata():
  point, frozen = script.load_points('R_P')
  meta = pl.read_parquet_metadata(RESULTS / 'boot_frw_R_P.parquet')
  assert point == json.loads(meta['point'])
  assert frozen == json.loads(meta['frozen_point'])
  assert set(point) == {'delta_p', 'exp_p', 'fail_A2', 'pretrend', 'fail_pretrend'}


def test_frw_parquets_hold_2000_replicates_and_every_flag():
  for region, run in script.RUNS.items():
    draws = script.load_frw(region)
    assert draws.height == 2000
    assert draws.get_column('rep').to_list() == list(range(2000))
    for column in run.columns:
      assert column in draws.columns
      arm = script.arm_of(column)
      if arm is not None:
        assert f'fail_{arm}' in draws.columns and f'linalg_{arm}' in draws.columns
    for key in script.load_points(region)[0]:
      assert key in draws.columns


def test_frozen_parquets_hold_the_regenerated_statistics():
  assert pl.read_parquet(script.frozen_path('R_P')).columns == ['rep', 'pretrend', 'fail_pretrend']
  assert pl.read_parquet(script.frozen_path('R_P,psid')).columns == [
    'rep',
    'delta_p',
    'exp_p',
    'fail_A2',
    'pretrend',
    'fail_pretrend',
  ]
  for region in ('R_P', 'R_P,psid'):
    assert script.frozen_draws(region).get_column('rep').to_list() == list(range(2000))


def test_frozen_draws_are_the_stored_and_regenerated_files():
  assert_frame_equal(
    script.frozen_draws('R'), pl.read_parquet(RESULTS / 'boot_r_cps_step6.parquet').sort('rep')
  )
  assert_frame_equal(
    script.frozen_draws('R_psid'), pl.read_parquet(RESULTS / 'boot_r_psid.parquet').sort('rep')
  )
  assert_frame_equal(
    script.frozen_draws('R_L'), pl.read_parquet(RESULTS / 'boot_r_lalonde.parquet').sort('rep')
  )
  r_p = script.frozen_draws('R_P')
  placebo = pl.read_parquet(RESULTS / 'placebo_boot.parquet').sort('rep')
  assert_frame_equal(r_p.select(placebo.columns), placebo)
  assert_frame_equal(
    r_p.select('rep', 'pretrend', 'fail_pretrend'), pl.read_parquet(script.frozen_path('R_P'))
  )
  assert_frame_equal(
    script.frozen_draws('R_P,psid'), pl.read_parquet(script.frozen_path('R_P,psid'))
  )


def test_committed_frozen_draws_reproduce_the_records():
  for region, records in script.RECORDS.items():
    _, frozen_point = script.load_points(region)
    columns = [record.column for record in records]
    summary = summarize_boot(frozen_point, script.frozen_draws(region), columns)
    assert script.record_errors(summary, records) == [], region


def test_committed_frw_replicates_are_the_frw_scheme(r_p_psid_frame):
  # Covariates only: recompute the first three FRW replicates on R_P,psid.
  groups = bootstrap_groups(r_p_psid_frame)
  stat = script.frw_stat('R_P,psid', r_p_psid_frame)
  again = frw_bootstrap(groups, stat, 3, seed=20261217)
  committed = script.load_frw('R_P,psid').head(3).select(again.columns)
  assert_frame_equal(again, committed, abs_tol=1e-12, check_dtypes=False)


def test_committed_regenerated_frozen_replicates_are_the_frozen_scheme(r_p_psid_frame):
  groups = bootstrap_groups(r_p_psid_frame)
  stat = script.regenerated_stat('R_P,psid', r_p_psid_frame)
  again = stratified_bootstrap(groups, stat, 3, seed=20261209)
  committed = pl.read_parquet(script.frozen_path('R_P,psid')).head(3)
  assert_frame_equal(again, committed, abs_tol=1e-12, check_dtypes=False)


def test_frozen_points_match_stage_3():
  # The frozen points of R, R_psid and R_L rest on the loaded outcomes. Stage 3 recorded the
  # same statistics on the same men (`boot_new_<region>.parquet`, key `point`).
  for region in ('R', 'R_psid', 'R_L', 'R_P'):
    _, frozen = script.load_points(region)
    meta = pl.read_parquet_metadata(RESULTS / f'boot_new_{region}.parquet')
    stage3 = json.loads(meta['point'])
    shared = sorted(k for k in set(frozen) & set(stage3) if not k.startswith('fail_'))
    assert len(shared) >= 2, region
    for key in shared:
      assert frozen[key] == pytest.approx(stage3[key], abs=1e-10), (region, key)
  r_l = script.load_points('R_L')[1]
  assert {'bench', 'att_A2', 'b_A2', 'att_A6', 'b_A6', 'ybar_c'} <= set(r_l)


def test_render_reproduces_the_committed_sections(committed_agreements):
  text = read('frw.md')
  for region in script.RUNS:
    _, frozen_point = script.load_points(region)
    part = script.region_section(
      region, frozen_point, script.frozen_draws(region), script.load_frw(region)
    )
    assert part in text, region
  assert script.agreement_section(committed_agreements) in text
  frw = {r: script.load_frw(r) for r in ('R', 'R_psid')}
  frozen = {r: script.frozen_draws(r) for r in ('R', 'R_psid')}
  assert script.a1_linalg_line(frw, frozen) in text


def test_printed_agreement_values_are_the_rule_on_the_committed_draws(committed_agreements):
  rows = agreement_lines(read('frw.md'))
  regions = [region for region, _, _ in script.agreement_plan()]
  assert rows == script.agreement_table_rows(regions, committed_agreements)
  assert len(rows) == 44


def test_results_file_header():
  text = read('frw.md')
  head = text.split('\n## ', 1)[0]
  for snippet in (
    '*exploratory*',
    'uv run python scripts/nsw_frw.py',
    'SeedSequence(20261217)',
    '20261218',
    '20261209',
    'Xu, Gotwalt, Hong, King and Meeker (2020)',
    'which the paper does not discuss',
    'D4',
    'D5',
    'withheld (R4)',
    'R_P,psid',
    script.R_P_PSID.region_sha256,
  ):
    assert snippet in head, snippet
  for spec in (run.spec for run in script.RUNS.values()):
    assert spec.region_sha256 in head
  access_log = (ROOT / 'reports' / 'nsw' / 'ACCESS_LOG.md').read_text()
  logged = [line for line in access_log.splitlines() if f'| {script.PURPOSE} |' in line]
  assert len(logged) == 3
  assert [cells(line)[1] for line in logged] == [', '.join(load) for load in script.LOADS]
  assert all(cells(line)[3] == 'granted' for line in logged)
  for line in logged:
    assert line.strip() in head


def test_results_file_names_every_region_in_its_own_section():
  found = sections(read('frw.md'))
  for region in script.RUNS:
    headings = [h for h in found if h.startswith(f'{region}: ')]
    assert len(headings) == 1, region
    assert '*exploratory*' in headings[0]
  assert any(h.startswith('Checks before any file was written') for h in found)
  assert any(h.startswith('Agreement') for h in found)


# The steps of `main`, on synthetic inputs.


def test_prepare_runs_asserts_1_and_2_with_the_d8_rules(synthetic, monkeypatch):
  frame, y, groups = synthetic
  stored = stratified_bootstrap(groups, script.frozen_stat('R', frame, y), 10, seed=20261209)
  monkeypatch.setattr(script, 'stored_frame', lambda region: stored)
  prepared = script.prepare('R', frame, y)
  assert prepared.faults == []
  assert set(prepared.count_gaps) == set(script.COUNT_CHECK['R'])
  assert prepared.dropped_equal == 10
  assert prepared.point == script.comparable(
    script.frw_stat('R', frame, y)(script.unit_weights(groups))
  )
  assert prepared.frozen_point == script.comparable(script.frozen_stat('R', frame, y)(groups))
  shifted = stored.with_columns(
    pl.when(pl.col('rep').eq(4)).then(pl.col('att_A3').add(2e-6)).otherwise(pl.col('att_A3'))
  )
  monkeypatch.setattr(script, 'stored_frame', lambda region: shifted)
  faults = script.prepare('R', frame, y).faults
  assert len(faults) == 1 and faults[0].startswith('R (assert 2): att_A3: differs')
  monkeypatch.setattr(script, 'a3_dropped_lists', lambda f, g, d: ([[]] * 10, [[]] * 9 + [['u75']]))
  monkeypatch.setattr(script, 'stored_frame', lambda region: stored)
  prepared = script.prepare('R', frame, y)
  assert prepared.faults == [
    "R (assert 2): replicate 9: A3 dropped [] in the frozen fit and ['u75'] at count weights"
  ]
  assert prepared.dropped_equal == 9


def test_prepare_runs_assert_2_on_r_p(r_p_frame):
  # Assert 2 on R_P reads no outcome: `delta_p` and `exp_p` at the count weights of
  # replicates 0 to 9, against `placebo_boot.parquet`.
  prepared = script.prepare('R_P', r_p_frame, None)
  assert prepared.faults == []
  assert set(prepared.count_gaps) == {'delta_p', 'exp_p'}
  assert max(prepared.count_gaps.values()) <= 1e-8
  assert prepared.dropped_equal is None


def test_prepare_on_a_region_without_a_count_check(synthetic):
  frame, y, _ = synthetic
  prepared = script.prepare('R_L', frame, y)
  assert prepared.faults == [] and prepared.count_gaps == {} and prepared.dropped_equal is None


def test_bootstrap_regenerates_only_the_statistics_with_no_stored_replicates(
  synthetic, monkeypatch
):
  frame, y, groups = synthetic
  calls = []

  def frw(groups_, stat):
    calls.append(('frw', sorted(stat(script.unit_weights(groups_)))))
    return 'frw draws'

  def frozen(groups_, stat):
    calls.append(('frozen', sorted(stat(groups_))))
    return 'frozen draws'

  monkeypatch.setattr(script, 'run_frw', frw)
  monkeypatch.setattr(script, 'run_frozen', frozen)
  result = script.bootstrap('R_P', frame, None)
  assert (result.frw, result.regenerated) == ('frw draws', 'frozen draws')
  assert calls[1] == ('frozen', ['fail_pretrend', 'pretrend'])
  assert 'delta_p' in calls[0][1] and 'pretrend' in calls[0][1]
  calls.clear()
  result = script.bootstrap('R', frame, y)
  assert result.regenerated is None and [c[0] for c in calls] == ['frw']
  assert 'bench_adj' in calls[0][1]


# `main` on stubs: no covariate, outcome or results file is read or written for real.

N_FAKE = 30


def _fake_draws(region: str, seed: int, *, frozen: bool) -> pl.DataFrame:
  """N_FAKE replicates with every column of `region` and the flags that `main` reads."""
  rng = np.random.default_rng(seed)
  columns = list(script.RUNS[region].columns)
  arms_ = sorted({a for a in map(script.arm_of, columns) if a is not None})
  out = {'rep': list(range(N_FAKE)), **{c: rng.normal(1.0, 0.5, N_FAKE) for c in columns}}
  out |= {f'fail_{a}': np.zeros(N_FAKE) for a in arms_}
  if not frozen:
    out |= {f'linalg_{a}': np.zeros(N_FAKE) for a in arms_}
  if script.RUNS[region].statistic == 'arms':
    out['a3_dropped'] = np.zeros(N_FAKE)
  return pl.DataFrame(out)


# `failing` -> (the region whose `prepare` reports a fault, the fault, as `prepare` words it).
PREPARE_FAULTS = {
  'assert 1': (
    'R_L',
    'R_L (assert 1): bench: the FRW point differs from the frozen point by 2e-10',
  ),
  'assert 2': ('R', 'R (assert 2): att_A2: differs from the stored value by 2e-08 (limit 1e-08)'),
  'assert 1 on R_P': (
    'R_P',
    'R_P (assert 1): delta_p: the FRW point differs from the frozen point by 2e-10',
  ),
  'assert 2 on R_P': (
    'R_P',
    'R_P (assert 2): delta_p: differs from the stored value by 2e-08 (limit 1e-08)',
  ),
  'assert 1 on R_P,psid': (
    'R_P,psid',
    'R_P,psid (assert 1): pretrend: the FRW point differs from the frozen point by 2e-10',
  ),
}


class FakeMain:
  """`main` with its covariates, statistics, outcome routes and files replaced.

  `failing` names the check to break: 'sizes', a key of `PREPARE_FAULTS` (assert 1 or 2 in
  `prepare`), 'assert 3' (R_P,psid), 'assert 4' (a refused row) or 'assert 5' (a processed
  parquet changes).
  """

  def __init__(self, tmp_path, monkeypatch, failing=None):
    self.failing = failing
    self.results = tmp_path / 'results'
    self.processed = tmp_path / 'processed'
    self.log = tmp_path / 'ACCESS_LOG.md'
    self.results.mkdir()
    self.processed.mkdir()
    (self.processed / 'region_x.parquet').write_bytes(b'x')
    self.log.write_bytes(LOG)
    self.prepared = {}
    self.bootstraps = {}
    for setting, value in (
      ('RESULTS_DIR', self.results),
      ('OUTPUT', self.results / 'frw.md'),
      ('PROCESSED_DIR', self.processed),
      ('N_BOOT', N_FAKE),
      ('covariate_frame', lambda spec, root=None: spec),
      ('bootstrap_groups', self.groups),
      ('outcome_vector', lambda frame, outcomes: np.zeros(1)),
      ('prepare', self.prepare),
      ('bootstrap', self.bootstrap),
      ('record_check', self.record_check),
      ('stored_frame', self.stored_frame),
      ('header', lambda head, log_rows: '# header\n'),
    ):
      monkeypatch.setattr(script, setting, value)
    monkeypatch.setattr(nsw, 'ACCESS_LOG', self.log)  # absolute: `ROOT / ACCESS_LOG` is this file
    monkeypatch.setattr(nsw, 'load_outcomes', self.load)
    monkeypatch.setattr(nsw, 'log_access', self.log_access)
    monkeypatch.setattr(region_frames, 'read_lalonde_outcomes', self.lalonde)

  def _append(self, samples, status='granted'):
    with self.log.open('ab') as log:
      log.write(_log_rows([samples], status=status))

  def load(self, samples, purpose, root=None):
    refused = self.failing == 'assert 4' and 'psid' in samples
    self._append(samples, 'refused' if refused else 'granted')
    rows = [(s, r) for s in samples for r in range(2)]
    return pl.DataFrame(
      {
        'sample': pl.Series([s for s, _ in rows], dtype=nsw.SAMPLE_DTYPE),
        'row': pl.Series([r for _, r in rows], dtype=pl.UInt32),
        're78': [1000.0] * len(rows),
      }
    )

  def log_access(self, root, samples, purpose, status):
    self._append(samples, status)

  def lalonde(self, root=None):
    return {'treated': np.array([1.0]), 'control': np.array([2.0])}

  def groups(self, spec):
    sizes = dict(spec.sizes)
    if self.failing == 'sizes' and spec.name == 'R_L':
      sizes['comparison'] -= 1
    return {key: np.arange(n) for key, n in sizes.items()}

  def prepare(self, region, frame, y):
    broken, fault = PREPARE_FAULTS.get(self.failing, (None, None))
    faults = [fault] if region == broken else []
    columns = script.RUNS[region].columns
    gaps = {'R': {'fingerprint': 0.0, 'att_A3': 1e-9}, 'R_P': {'delta_p': 1e-9}}
    self.prepared[region] = script.Prepared(
      {c: 0.5 for c in columns},
      {c: 0.25 for c in columns},
      1e-12,
      gaps.get(region, {}),
      faults,
      10 if region == 'R' else None,
    )
    return self.prepared[region]

  def bootstrap(self, region, frame, y):
    if self.failing == 'assert 5' and region == 'R':
      (self.processed / 'region_x.parquet').write_bytes(b'changed')
    regenerated = None
    if script.RUNS[region].regenerated:
      whole = _fake_draws(region, 7, frozen=True)
      keep = {'R_P': ['rep', 'pretrend', 'fail_pretrend']}.get(region, whole.columns)
      regenerated = whole.select(keep)
    self.bootstraps[region] = script.Result(_fake_draws(region, 5, frozen=False), regenerated, 1.0)
    return self.bootstraps[region]

  def record_check(self, region, frozen_point, regenerated):
    return (
      [f'{region} (assert 3): fake'] if self.failing == 'assert 3' and region == 'R_P,psid' else []
    )

  def stored_frame(self, region):
    if not script.RUNS[region].spec.stored_boot:
      return None
    stored = _fake_draws(region, 3, frozen=True)
    return stored.select('rep', 'delta_p', 'exp_p', 'fail_A2') if region == 'R_P' else stored

  def new_rows(self) -> int:
    return self.log.read_bytes()[len(LOG) :].decode().count('\n')


@pytest.mark.parametrize(
  ('failing', 'message', 'rows'),
  [
    ('sizes', 'R_L: group sizes', 0),
    # A placebo region fails assert 1 or 2 before the first load. R_P,psid has no assert 2:
    # it has no stored replicates, so `prepare` runs assert 2 on R and R_P only.
    ('assert 1 on R_P', r'R_P \(assert 1\)', 0),
    ('assert 2 on R_P', r'R_P \(assert 2\): delta_p', 0),
    ('assert 1 on R_P,psid', r'R_P,psid \(assert 1\)', 0),
    ('assert 3', r'R_P,psid \(assert 3\)', 0),
    ('assert 2', r'R \(assert 2\)', 1),
    ('assert 1', r'R_L \(assert 1\)', 3),
    ('assert 4', 'ACCESS_LOG.md row', 3),
    ('assert 5', 'processed parquets changed', 3),
  ],
)
def test_main_stops_at_a_failed_check_before_any_write(
  tmp_path, monkeypatch, failing, message, rows
):
  real_log = (ROOT / 'reports' / 'nsw' / 'ACCESS_LOG.md').read_bytes()
  fake = FakeMain(tmp_path, monkeypatch, failing)
  with pytest.raises(AssertionError, match=message):
    script.main()
  assert sorted(p.name for p in fake.results.iterdir()) == []
  # The placebo regions run before any load, and R's checks between the first and the second.
  assert fake.new_rows() == rows
  assert (ROOT / 'reports' / 'nsw' / 'ACCESS_LOG.md').read_bytes() == real_log


def test_main_writes_the_files_once_the_five_checks_pass(tmp_path, monkeypatch):
  real_log = (ROOT / 'reports' / 'nsw' / 'ACCESS_LOG.md').read_bytes()
  fake = FakeMain(tmp_path, monkeypatch)
  script.main()
  assert fake.new_rows() == 3
  assert sorted(p.name for p in fake.results.iterdir()) == [
    'boot_frozen_R_P.parquet',
    'boot_frozen_R_P_psid.parquet',
    'boot_frw_R.parquet',
    'boot_frw_R_L.parquet',
    'boot_frw_R_P.parquet',
    'boot_frw_R_P_psid.parquet',
    'boot_frw_R_psid.parquet',
    'frw.md',
  ]
  for region in script.RUNS:
    assert_frame_equal(script.load_frw(region), fake.bootstraps[region].frw)
    point, frozen = script.load_points(region)
    assert point == fake.prepared[region].point
    assert frozen == fake.prepared[region].frozen_point
  for region in ('R_P', 'R_P,psid'):
    written = pl.read_parquet(script.frozen_path(region))
    assert_frame_equal(written, fake.bootstraps[region].regenerated)
  text = (fake.results / 'frw.md').read_text()
  assert text.startswith('# header\n')
  assert '10 of 10 fingerprints' in text
  assert "A3's dropped terms are the frozen arm's on 10 of 10 draws" in text
  for region in script.RUNS:
    assert f'\n## {region}: ' in text
  printed = [(column, level) for column, level, _ in agreement_rows(text)]
  assert printed == [(column, level) for _, column, level in script.agreement_plan()]
  assert (ROOT / 'reports' / 'nsw' / 'ACCESS_LOG.md').read_bytes() == real_log


def test_record_check_on_the_committed_regenerated_replicates():
  for region in ('R_P', 'R_P,psid'):
    regenerated = pl.read_parquet(script.frozen_path(region))
    assert script.record_check(region, script.load_points(region)[1], regenerated) == []
  bad = pl.read_parquet(script.frozen_path('R_P')).with_columns(pl.col('pretrend').mul(1.01))
  faults = script.record_check('R_P', script.load_points('R_P')[1], bad)
  assert faults and all(f.startswith('R_P (assert 3): pretrend') for f in faults)
