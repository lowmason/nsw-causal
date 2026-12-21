# ruff: noqa: E731 (the plan's test of `search_k` assigns a lambda)
"""The Stage 6 runner: resumable phase 1 and phase 2 on the synthetic `frame3000`. No BART runs.

The fake fitter mirrors `trim.fit_membership_bart`'s output: rows sorted by `sample, row`, float32
draws, the seed in `settings`. Its draws are the logistic comparator's fitted probabilities plus
seeded noise, so a seed gives the same fit every time and two seeds give different fits.
"""

import ast
import hashlib
import importlib.util
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import nsw_causal.arms as arms
from nsw_causal import nsw, simpipe_run, simpipe_stat, trim
from nsw_causal.basis import phi
from nsw_causal.design import CONFIG
from nsw_causal.simpipe_run import (
  ESS_BAND,
  ESS_TARGET,
  K_GRID,
  MAX_BISECT,
  PHASE1_META_SCHEMA,
  PHASE2_SCHEMA,
  PILOT_FAIL_MAX,
  PILOT_REPS,
  REAL_R_COUNTS,
  SCENARIO_QS,
  load_shares,
  manifest,
  merge_parts,
  phase1_replication,
  pilot_k,
  pilot_replication,
  run_phase1,
  run_phase2,
  search_k,
  time_pipeline,
)
from nsw_causal.simpipe_stat import ARMS6, ROW_COLUMNS, replication_rows, sim_retained_frame
from nsw_causal.simpipe_trim import C_CPS, BartSettings, bart_frame, region_from_shares
from nsw_causal.simrun import COVARIATES, _int_seed, _to_frame
from nsw_causal.simulate_low import (
  BART_SLOTS,
  BOOT_SLOT,
  PILOT_FIRST_CHILD,
  ROOT_SEED,
  arm_split,
  draw_replication,
  replication_seed,
)

REPO = Path(__file__).resolve().parents[1]
S = BartSettings(10, 10, 2)
NOISE = 0.05
ROOT = 11


def _fit(frame, seed, ndpost, chains, noise, nsw_at_one=False) -> trim.MembershipFit:
  ordered = frame.sort('sample', 'row')
  p = trim.fit_membership_logistic(ordered, CONFIG.phi_terms)
  rng = np.random.default_rng(seed)
  draws = np.clip(p + noise * rng.standard_normal((ndpost * chains, p.size)), 0.0, 1.0)
  draws = draws.astype(np.float32)
  if nsw_at_one:
    draws[:, ordered.get_column('s').to_numpy() == 1] = 1.0
  return trim.MembershipFit(
    draws=draws,
    mean=draws.mean(axis=0),
    rows=ordered.select('sample', 'row'),
    settings={'seed': seed, 'ndpost': ndpost, 'nskip': 0, 'chains': chains},
  )


def fake(frame, covariates, seed, ndpost, nskip, chains):
  return _fit(frame, seed, ndpost, chains, NOISE)


def fake_stable(frame, covariates, seed, ndpost, nskip, chains):
  """No noise: both seeds give the same fit, so the stability rule never doubles."""
  return _fit(frame, seed, ndpost, chains, 0.0)


def fake_unstable(frame, covariates, seed, ndpost, nskip, chains):
  """Noise wide enough that the two seeds disagree on more than 5 NSW men at q = 0.5."""
  return _fit(frame, seed, ndpost, chains, 0.3)


def fake_no_overlap(frame, covariates, seed, ndpost, nskip, chains):
  """Every NSW draw is 1.0, so every NSW man is dropped at any q and the region is empty."""
  return _fit(frame, seed, ndpost, chains, NOISE, nsw_at_one=True)


@pytest.fixture(scope='module')
def phase1_dir(tmp_path_factory, frame3000) -> Path:
  """Phase 1 of `a_low` at k 1.5, reps 0 to 3, in chunks of 2."""
  out = tmp_path_factory.mktemp('phase1')
  run_phase1(frame3000, 'a_low', 1.5, range(4), ROOT, S, out, chunk=2, fitter=fake)
  return out


def _copy(src: Path, tmp_path: Path) -> Path:
  dst = tmp_path / 'phase1'
  shutil.copytree(src, dst)
  return dst


# --- Phase 1 --------------------------------------------------------------------------------


def test_phase1_resume_matches_one_run(tmp_path, frame3000):
  run_phase1(frame3000, 'a_low', 1.5, range(6), 11, S, tmp_path / 'x', chunk=2, fitter=fake)
  run_phase1(
    frame3000, 'a_low', 1.5, range(6), 11, S, tmp_path / 'y', chunk=2, fitter=fake, max_chunks=1
  )
  run_phase1(frame3000, 'a_low', 1.5, range(6), 11, S, tmp_path / 'y', chunk=2, fitter=fake)
  assert merge_parts(tmp_path / 'x' / 'a_low').equals(merge_parts(tmp_path / 'y' / 'a_low'))


def test_phase1_meta_resume_matches_one_run(tmp_path, frame3000):
  run_phase1(frame3000, 'a_low', 1.5, range(4), ROOT, S, tmp_path / 'x', chunk=2, fitter=fake)
  run_phase1(frame3000, 'a_low', 1.5, range(4), ROOT, S, tmp_path / 'y', chunk=2, fitter=fake,
             max_chunks=1)  # fmt: skip
  assert sorted(p.name for p in (tmp_path / 'y' / 'a_low').iterdir()) == [
    'meta-0000.parquet',
    'part-0000.parquet',
  ]
  run_phase1(frame3000, 'a_low', 1.5, range(4), ROOT, S, tmp_path / 'y', chunk=2, fitter=fake)
  x = merge_parts(tmp_path / 'x' / 'a_low', pattern='meta-*.parquet')
  y = merge_parts(tmp_path / 'y' / 'a_low', pattern='meta-*.parquet')
  assert x.equals(y)
  assert x.get_column('rep').to_list() == [0, 1, 2, 3]


def _seeds_of(reps) -> set[int]:
  return {_int_seed(replication_seed(ROOT, rep), slot) for rep in reps for slot in BART_SLOTS}


def test_phase1_resume_skips_written_chunks(tmp_path, frame3000):
  out = tmp_path / 'y'
  run_phase1(frame3000, 'a_low', 1.5, range(6), ROOT, S, out, chunk=2, fitter=fake, max_chunks=1)
  seen: list[int] = []

  def counting(frame, covariates, seed, ndpost, nskip, chains):
    seen.append(seed)
    return fake(frame, covariates, seed, ndpost, nskip, chains)

  run_phase1(frame3000, 'a_low', 1.5, range(6), ROOT, S, out, chunk=2, fitter=counting,
             max_chunks=1)  # fmt: skip
  assert set(seen) == _seeds_of([2, 3])
  seen.clear()
  run_phase1(frame3000, 'a_low', 1.5, range(6), ROOT, S, out, chunk=2, fitter=counting)
  assert set(seen) == _seeds_of([4, 5])
  seen.clear()
  run_phase1(frame3000, 'a_low', 1.5, range(6), ROOT, S, out, chunk=2, fitter=counting)
  assert seen == []


def test_phase1_redoes_a_chunk_missing_its_meta(tmp_path, frame3000):
  out = tmp_path / 'y'
  run_phase1(frame3000, 'a_low', 1.5, range(2), ROOT, S, out, chunk=2, fitter=fake)
  (out / 'a_low' / 'meta-0000.parquet').unlink()
  run_phase1(frame3000, 'a_low', 1.5, range(2), ROOT, S, out, chunk=2, fitter=fake)
  assert merge_parts(out / 'a_low', pattern='meta-*.parquet').get_column('rep').to_list() == [0, 1]


def test_phase1_meta_seeds_and_settings(frame3000):
  calls: list[tuple] = []

  def recording(frame, covariates, seed, ndpost, nskip, chains):
    calls.append((seed, tuple(covariates), ndpost, nskip, chains))
    return fake_stable(frame, covariates, seed, ndpost, nskip, chains)

  meta, _ = phase1_replication(frame3000, 'a_low', 1.5, 3, ROOT, S, fitter=recording)
  seed = replication_seed(ROOT, 3)
  first, second = (_int_seed(seed, slot) for slot in BART_SLOTS)
  assert BART_SLOTS == (2, 3)
  assert tuple(meta) == tuple(PHASE1_META_SCHEMA)
  assert meta['rep'] == 3 and meta['name'] == 'a_low' and meta['k'] == 1.5
  assert (meta['seed_first'], meta['seed_second']) == (first, second)
  assert [call[0] for call in calls] == [first, second]
  assert all(call[1:] == (CONFIG.bart_covariates, 10, 10, 2) for call in calls)
  assert meta['doubled'] is False and meta['changed_nsw'] == 0
  assert (meta['ndpost'], meta['nskip'], meta['chains'], meta['n_draws']) == (10, 10, 2, 20)


def test_phase1_meta_records_a_doubling(frame3000):
  meta, long = phase1_replication(frame3000, 'a_low', 1.5, 0, ROOT, S, fitter=fake_unstable)
  assert meta['doubled'] is True and meta['changed_nsw'] > 5
  assert (meta['ndpost'], meta['nskip'], meta['chains'], meta['n_draws']) == (20, 20, 2, 40)
  assert long.get_column('count').max() <= 40


def _refit(frame, s, meta, seed) -> trim.MembershipFit:
  """The fake fit phase 1 kept, at the settings its meta records (doubled or not)."""
  ndpost, nskip, chains = meta['ndpost'], meta['nskip'], meta['chains']
  return fake(bart_frame(frame, s), CONFIG.bart_covariates, seed, ndpost, nskip, chains)


def test_phase1_long_frame(frame3000):
  meta, long = phase1_replication(frame3000, 'a_low', 1.5, 2, ROOT, S, fitter=fake)
  n = frame3000.height
  assert long.columns == ['rep', 'fit', 'row', 's', 'count', 'mean']
  assert long.schema['mean'] == pl.Float32
  assert long.schema['count'] == pl.Int32 and long.schema['row'] == pl.UInt32
  assert long.height == 2 * n
  data = draw_replication(frame3000, 'a_low', 1.5, replication_seed(ROOT, 2))
  for fit_id, seed in ((0, meta['seed_first']), (1, meta['seed_second'])):
    part = long.filter(pl.col('fit').eq(fit_id)).sort('row')
    assert part.get_column('row').to_list() == list(range(n))
    assert np.array_equal(part.get_column('s').to_numpy(), np.asarray(data.s, dtype=bool))
    fit = _refit(frame3000, data.s, meta, seed)
    order = fit.rows.get_column('row').to_numpy()
    count = np.empty(n, dtype=np.int64)
    count[order] = (fit.draws >= C_CPS).sum(axis=0)
    mean = np.empty(n, dtype=np.float32)
    mean[order] = fit.mean
    assert np.array_equal(part.get_column('count').to_numpy(), count)
    assert np.array_equal(part.get_column('mean').to_numpy(), mean)
  assert long.get_column('rep').unique().to_list() == [2]


@pytest.mark.parametrize('q', [0.25, 0.5, 0.75])
def test_region_through_disk_equals_retained_region(tmp_path, frame3000, q):
  run_phase1(frame3000, 'a_low', 1.5, range(2), ROOT, S, tmp_path, chunk=2, fitter=fake)
  for rep in (0, 1):
    meta, shares, s = load_shares(tmp_path, 'a_low', rep)
    data = draw_replication(frame3000, 'a_low', 1.5, replication_seed(ROOT, rep))
    assert np.array_equal(s, np.asarray(data.s, dtype=bool))
    fit = _refit(frame3000, s, meta, meta['seed_first'])
    rebuilt = region_from_shares(shares, C_CPS, q)
    frozen = trim.retained_region(fit, C_CPS, q)
    assert rebuilt.keep.equals(frozen.keep)
    assert (rebuilt.c, rebuilt.q, rebuilt.seed) == (frozen.c, frozen.q, frozen.seed)
    assert shares.rows.equals(fit.rows)
    assert shares.mean.dtype == fit.mean.dtype
    stored = pl.read_parquet(tmp_path / 'a_low' / 'part-0000.parquet')
    assert stored.schema['mean'] == pl.Float32


def test_load_shares_reads_any_chunking(tmp_path, frame3000):
  run_phase1(frame3000, 'a_low', 1.5, range(3), ROOT, S, tmp_path, chunk=1, fitter=fake)
  meta, shares, _ = load_shares(tmp_path, 'a_low', 2)
  assert meta['rep'] == 2 and shares.seed == meta['seed_first']
  assert shares.n_draws == meta['n_draws'] == meta['ndpost'] * meta['chains']


def test_load_shares_refuses_a_missing_rep(phase1_dir):
  with pytest.raises(ValueError, match='rep 9'):
    load_shares(phase1_dir, 'a_low', 9)


# --- Phase 2 --------------------------------------------------------------------------------


def _phase2(frame, phase1, out, **kw):
  defaults = {'qs': (0.25, 0.5), 'reps': range(4), 'n_boot': 20, 'chunk': 2}
  args = defaults | kw
  run_phase2(frame, args.pop('name', 'a_low'), args.pop('k', 1.5), args.pop('qs'),
             args.pop('reps'), ROOT, args.pop('n_boot'), phase1, out, **args)  # fmt: skip
  return merge_parts(out / kw.get('name', 'a_low') / 'parts')


def test_phase2_refuses_mismatched_k_or_s(tmp_path, frame3000, phase1_dir):
  with pytest.raises(RuntimeError):
    run_phase2(frame3000, 'a_low', 2.0, (0.5,), range(2), ROOT, 5, phase1_dir, tmp_path)


def _rewrite(path: Path, frame: pl.DataFrame) -> None:
  path.unlink()
  frame.write_parquet(path)


def test_phase2_refuses_a_stored_k_alone(tmp_path, frame3000, phase1_dir):
  phase1 = _copy(phase1_dir, tmp_path)
  meta_path = phase1 / 'a_low' / 'meta-0000.parquet'
  meta = pl.read_parquet(meta_path)
  _rewrite(meta_path, meta.with_columns(pl.col('k').add(0.25)))
  with pytest.raises(RuntimeError, match='k'):
    run_phase2(frame3000, 'a_low', 1.5, (0.5,), range(2), ROOT, 5, phase1, tmp_path / 'out')


def test_phase2_refuses_a_stored_s_alone(tmp_path, frame3000, phase1_dir):
  phase1 = _copy(phase1_dir, tmp_path)
  part_path = phase1 / 'a_low' / 'part-0000.parquet'
  part = pl.read_parquet(part_path)
  flip = pl.col('rep').eq(1) & pl.col('row').eq(7)
  _rewrite(part_path, part.with_columns(pl.when(flip).then(~pl.col('s')).otherwise('s').alias('s')))
  with pytest.raises(RuntimeError, match='s'):
    run_phase2(frame3000, 'a_low', 1.5, (0.5,), range(2), ROOT, 5, phase1, tmp_path / 'out')


def test_phase2_scenario_a_ignores_k_low(tmp_path, frame3000):
  """Scenario a has scale 1 whatever k_low is: its meta and rows record k = 1."""
  run_phase1(frame3000, 'a', 1.5, range(1), ROOT, S, tmp_path / 'p1', fitter=fake)
  meta, _, _ = load_shares(tmp_path / 'p1', 'a', 0)
  assert meta['k'] == 1.0
  rows = _phase2(frame3000, tmp_path / 'p1', tmp_path / 'p2', name='a', k=2.0, qs=(0.5,),
                 reps=range(1), n_boot=5)  # fmt: skip
  assert rows.get_column('k').unique().to_list() == [1.0]


def test_phase2_resume_matches_one_run(tmp_path, frame3000, phase1_dir):
  one = _phase2(frame3000, phase1_dir, tmp_path / 'x')
  _phase2(frame3000, phase1_dir, tmp_path / 'y', max_chunks=1)
  assert [p.name for p in (tmp_path / 'y' / 'a_low' / 'parts').iterdir()] == ['part-0000.parquet']
  resumed = _phase2(frame3000, phase1_dir, tmp_path / 'y')
  assert one.equals(resumed)


def test_phase2_resume_skips_written_chunks(tmp_path, frame3000, phase1_dir, monkeypatch):
  _phase2(frame3000, phase1_dir, tmp_path, qs=(0.5,), n_boot=5, max_chunks=1)
  seen: list[int] = []
  real = simpipe_run.replication_rows

  def counting(meta, *args):
    seen.append(meta['rep'])
    return real(meta, *args)

  monkeypatch.setattr(simpipe_run, 'replication_rows', counting)
  _phase2(frame3000, phase1_dir, tmp_path, qs=(0.5,), n_boot=5)
  assert seen == [2, 3]
  seen.clear()
  _phase2(frame3000, phase1_dir, tmp_path, qs=(0.5,), n_boot=5)
  assert seen == []


def test_phase2_rows_shape_and_schema(tmp_path, frame3000, phase1_dir):
  rows = _phase2(frame3000, phase1_dir, tmp_path, n_boot=7)
  assert rows.columns == list(ROW_COLUMNS)
  assert rows.schema == pl.Schema(PHASE2_SCHEMA)
  assert rows.height == 4 * 2 * len(ARMS6)
  keys = rows.select('rep', 'q', 'arm').rows()
  assert keys == [(r, q, a) for r in range(4) for q in (0.25, 0.5) for a in ARMS6]
  assert rows.get_column('scenario').unique().to_list() == ['a_low']
  assert rows.get_column('k').unique().to_list() == [1.5]
  ok = rows.filter(pl.col('error').is_null())
  assert ok.height > 0 and ok.get_column('n_boot').unique().to_list() == [7]


def test_phase2_rows_equal_the_direct_pipeline(tmp_path, frame3000, phase1_dir):
  rows = _phase2(frame3000, phase1_dir, tmp_path, qs=(0.25,), reps=range(2), n_boot=6)
  covariates = frame3000.select(COVARIATES)
  for rep in (0, 1):
    seed = replication_seed(ROOT, rep)
    data = draw_replication(covariates, 'a_low', 1.5, seed)
    treated = arm_split(data.s, seed)
    _, shares, _ = load_shares(phase1_dir, 'a_low', rep)
    region = region_from_shares(shares, C_CPS, 0.25)
    meta = {'scenario': 'a_low', 'k': 1.5, 'rep': rep, 'q': 0.25}
    direct = replication_rows(
      meta, covariates, data, treated, region, 6, _int_seed(seed, BOOT_SLOT)
    )
    expected = _to_frame(direct, PHASE2_SCHEMA).sort('rep', 'q', 'arm')
    assert rows.filter(pl.col('rep').eq(rep)).equals(expected)


def test_phase2_overlap_error_is_a_failed_replication(tmp_path, frame3000):
  run_phase1(frame3000, 'a_low', 1.5, range(3), ROOT, S, tmp_path / 'p1', fitter=fake_no_overlap)
  rows = _phase2(frame3000, tmp_path / 'p1', tmp_path / 'p2', reps=range(3), n_boot=5)
  assert rows.height == 3 * 2 * len(ARMS6)
  assert rows.get_column('rep').unique().sort().to_list() == [0, 1, 2]
  assert rows.get_column('error').str.starts_with('OverlapError').all()
  assert rows.get_column('estimate').is_null().all()


def test_phase2_overlap_at_one_q_only(tmp_path, frame3000, phase1_dir, monkeypatch):
  """An empty region at one q fails that q only; the other q of the same rep runs."""
  real = simpipe_run.region_from_shares

  def empty_at_quarter(shares, c, q):
    if q == 0.25:
      raise trim.OverlapError('no NSW man is retained')
    return real(shares, c, q)

  monkeypatch.setattr(simpipe_run, 'region_from_shares', empty_at_quarter)
  rows = _phase2(frame3000, phase1_dir, tmp_path, reps=range(2), n_boot=5)
  failed = rows.filter(pl.col('q').eq(0.25))
  assert failed.height == 2 * len(ARMS6)
  assert failed.get_column('error').str.starts_with('OverlapError').all()
  assert rows.filter(pl.col('q').eq(0.5) & pl.col('error').is_null()).height > 0


def test_phase2_other_errors_stop_the_run(tmp_path, frame3000, phase1_dir, monkeypatch):
  def broken(shares, c, q):
    raise ValueError('not an overlap failure')

  monkeypatch.setattr(simpipe_run, 'region_from_shares', broken)
  with pytest.raises(ValueError, match='not an overlap failure'):
    _phase2(frame3000, phase1_dir, tmp_path, reps=range(2), n_boot=5)
  assert not list((tmp_path / 'a_low' / 'parts').glob('*.parquet'))


@pytest.mark.slow
def test_phase2_workers_match_one_process(tmp_path, frame3000, phase1_dir):
  one = _phase2(frame3000, phase1_dir, tmp_path / 'x', qs=(0.5,), reps=range(2), n_boot=5)
  two = _phase2(frame3000, phase1_dir, tmp_path / 'y', qs=(0.5,), reps=range(2), n_boot=5,
                workers=2)  # fmt: skip
  assert one.equals(two)


@pytest.mark.slow
def test_phase1_workers_match_one_process(tmp_path, frame3000):
  run_phase1(frame3000, 'a_low', 1.5, range(2), ROOT, S, tmp_path / 'x', fitter=fake)
  run_phase1(frame3000, 'a_low', 1.5, range(2), ROOT, S, tmp_path / 'y', fitter=fake, workers=2)
  for pattern in ('part-*.parquet', 'meta-*.parquet'):
    one = merge_parts(tmp_path / 'x' / 'a_low', pattern=pattern)
    assert one.equals(merge_parts(tmp_path / 'y' / 'a_low', pattern=pattern))


def test_a_leftover_temporary_file_is_neither_merged_nor_taken_as_done(tmp_path, frame3000):
  folder = tmp_path / 'a_low'
  folder.mkdir()
  stale = pl.DataFrame({'rep': [0], 'fit': [0], 'row': [0]})
  stale.write_parquet(folder / '.part-0000.parquet.tmp')
  run_phase1(frame3000, 'a_low', 1.5, range(2), ROOT, S, tmp_path, chunk=2, fitter=fake)
  merged = merge_parts(folder)
  assert merged.height == 2 * 2 * frame3000.height
  assert sorted(p.name for p in folder.glob('*.parquet')) == [
    'meta-0000.parquet',
    'part-0000.parquet',
  ]


# --- Parts, manifest, environment -----------------------------------------------------------


def test_merge_parts_rejects_repeats(tmp_path):
  pl.DataFrame({'rep': [0, 1], 'q': [0.5, 0.5], 'arm': ['A2', 'A2']}).write_parquet(
    tmp_path / 'part-0000.parquet'
  )
  pl.DataFrame({'rep': [1], 'q': [0.5], 'arm': ['A2']}).write_parquet(
    tmp_path / 'part-0001.parquet'
  )
  with pytest.raises(ValueError, match='repeat'):
    merge_parts(tmp_path)


def test_merge_parts_sorts_and_reads_only_its_pattern(tmp_path):
  pl.DataFrame({'rep': [3, 2], 'q': [0.5, 0.25], 'arm': ['A6', 'A2']}).write_parquet(
    tmp_path / 'part-0002.parquet'
  )
  pl.DataFrame({'rep': [2, 0], 'q': [0.25, 0.5], 'arm': ['A6', 'A2']}).write_parquet(
    tmp_path / 'part-0000.parquet'
  )
  pl.DataFrame({'rep': [0]}).write_parquet(tmp_path / 'meta-0000.parquet')
  merged = merge_parts(tmp_path)
  assert merged.rows() == [(0, 0.5, 'A2'), (2, 0.25, 'A2'), (2, 0.25, 'A6'), (3, 0.5, 'A6')]
  assert merge_parts(tmp_path, pattern='meta-*.parquet').rows() == [(0,)]


def test_merge_parts_same_rep_different_q_or_arm_is_not_a_repeat(tmp_path):
  pl.DataFrame({'rep': [0, 0, 0], 'q': [0.5, 0.5, 0.25], 'arm': ['A2', 'A6', 'A2']}).write_parquet(
    tmp_path / 'part-0000.parquet'
  )
  assert merge_parts(tmp_path).height == 3


def test_merge_parts_rejects_a_repeat_inside_one_part(tmp_path):
  pl.DataFrame({'rep': [0, 0], 'q': [0.5, 0.5], 'arm': ['A2', 'A2']}).write_parquet(
    tmp_path / 'part-0000.parquet'
  )
  with pytest.raises(ValueError, match='repeat'):
    merge_parts(tmp_path)


def test_merge_parts_phase1_key_is_rep_fit_row(tmp_path):
  frame = pl.DataFrame({'rep': [1, 1, 0, 0], 'fit': [1, 0, 0, 0], 'row': [0, 0, 1, 0]})
  frame.write_parquet(tmp_path / 'part-0000.parquet')
  assert merge_parts(tmp_path).rows() == [(0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 1, 0)]
  repeat = pl.DataFrame({'rep': [0], 'fit': [0], 'row': [1]})
  repeat.write_parquet(tmp_path / 'part-0001.parquet')
  with pytest.raises(ValueError, match='repeat'):
    merge_parts(tmp_path)


def test_manifest_lines_check_with_shasum(tmp_path):
  root = tmp_path / 'stage6'
  (root / 'phase1' / 'a').mkdir(parents=True)
  (root / 'phase1' / 'a' / 'part-0025.parquet').write_bytes(b'second')
  (root / 'phase1' / 'a' / 'part-0000.parquet').write_bytes(b'first')
  paths = sorted((root / 'phase1').rglob('*.parquet'), reverse=True)
  text = manifest(paths, root=root)
  lines = text.splitlines()
  assert [line.split('  ')[1] for line in lines] == [
    'phase1/a/part-0000.parquet',
    'phase1/a/part-0025.parquet',
  ]
  assert lines[0].split('  ')[0] == (
    'a7937b64b8caa58f03721bb6bacf5c78cb235febe0e70b1b84cd99541461a08e'
  )
  (root / 'manifest.txt').write_text(text)
  done = subprocess.run(
    ['shasum', '-a', '256', '-c', 'manifest.txt'], cwd=root, capture_output=True
  )
  assert done.returncode == 0, done.stdout


def test_pool_workers_start_single_threaded(monkeypatch):
  for name in (*simpipe_run.THREAD_VARIABLES, 'XLA_FLAGS'):
    monkeypatch.delenv(name, raising=False)
  with simpipe_run._workers(1) as pool:
    assert pool is None and 'OMP_NUM_THREADS' not in os.environ
  with simpipe_run._workers(2) as pool:
    assert pool is not None
    assert all(os.environ[name] == '1' for name in simpipe_run.THREAD_VARIABLES)
    assert simpipe_run.XLA_SINGLE_THREAD in os.environ['XLA_FLAGS']
  assert 'OMP_NUM_THREADS' not in os.environ


def test_part_files_are_named_by_their_first_rep(tmp_path, frame3000):
  run_phase1(frame3000, 'a_low', 1.5, range(5), ROOT, S, tmp_path, chunk=2, fitter=fake)
  names = sorted(p.name for p in (tmp_path / 'a_low').glob('part-*.parquet'))
  assert names == ['part-0000.parquet', 'part-0002.parquet', 'part-0004.parquet']
  assert pl.read_parquet(tmp_path / 'a_low' / 'meta-0002.parquet').get_column('rep').to_list() == [
    2,
    3,
  ]


def test_an_interrupted_write_leaves_no_part_file(tmp_path, frame3000, monkeypatch):
  real = pl.DataFrame.write_parquet

  def write_then_crash(self, file, *args, **kwargs):
    real(self, file, *args, **kwargs)
    raise KeyboardInterrupt

  monkeypatch.setattr(pl.DataFrame, 'write_parquet', write_then_crash)
  with pytest.raises(KeyboardInterrupt):
    run_phase1(frame3000, 'a_low', 1.5, range(2), ROOT, S, tmp_path, chunk=2, fitter=fake)
  assert not list((tmp_path / 'a_low').glob('*.parquet'))
  monkeypatch.setattr(pl.DataFrame, 'write_parquet', real)
  run_phase1(frame3000, 'a_low', 1.5, range(2), ROOT, S, tmp_path, chunk=2, fitter=fake)
  assert merge_parts(tmp_path / 'a_low').height == 2 * 2 * frame3000.height


def test_worker_env_matches_the_sim_script_and_is_restored(monkeypatch):
  spec = importlib.util.spec_from_file_location('nsw_sim_vars', REPO / 'scripts' / 'nsw_sim.py')
  script = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(script)
  assert simpipe_run.THREAD_VARIABLES == script.THREAD_VARIABLES
  assert simpipe_run.XLA_SINGLE_THREAD == script.XLA_SINGLE_THREAD
  for name in (*script.THREAD_VARIABLES, 'XLA_FLAGS'):
    monkeypatch.delenv(name, raising=False)
  with simpipe_run._single_thread_env():
    assert all(os.environ[name] == '1' for name in script.THREAD_VARIABLES)
    assert script.XLA_SINGLE_THREAD in os.environ['XLA_FLAGS']
  assert not any(name in os.environ for name in (*script.THREAD_VARIABLES, 'XLA_FLAGS'))


def test_gitignore_keeps_phase1_and_parts_out_of_git():
  paths = [
    'reports/nsw/sim/stage6/phase1/a/part-0000.parquet',
    'reports/nsw/sim/stage6/a_low/parts/part-0000.parquet',
  ]
  done = subprocess.run(['git', 'check-ignore', *paths], cwd=REPO, capture_output=True, text=True)
  assert done.stdout.split() == paths
  kept = 'reports/nsw/sim/stage6/phase2_a.parquet'
  assert subprocess.run(['git', 'check-ignore', kept], cwd=REPO).returncode == 1


def test_runner_import_leaves_x64_off():
  code = 'import nsw_causal.simpipe_run, jax; assert not jax.config.jax_enable_x64'
  assert subprocess.run([sys.executable, '-c', code]).returncode == 0


def test_runner_never_reads_outcomes(tmp_path, frame3000, monkeypatch):
  def boom(*args, **kwargs):
    raise AssertionError('the runner read outcomes')

  monkeypatch.setattr(nsw, 'load_outcomes', boom)
  monkeypatch.setattr(nsw, '_read_outcomes', boom)
  run_phase1(frame3000, 'a_low', 1.5, range(2), ROOT, S, tmp_path / 'p1', fitter=fake)
  rows = _phase2(frame3000, tmp_path / 'p1', tmp_path / 'p2', reps=range(2), n_boot=5)
  assert rows.height == 2 * 2 * len(ARMS6)


def test_merge_parts_ignores_a_temporary_file_left_after_a_run(tmp_path, frame3000):
  run_phase1(frame3000, 'a_low', 1.5, range(2), ROOT, S, tmp_path, chunk=2, fitter=fake)
  folder = tmp_path / 'a_low'
  pl.DataFrame({'rep': [9], 'fit': [0], 'row': [0]}).write_parquet(
    folder / '.part-0002.parquet.tmp'
  )
  pl.DataFrame({'rep': [9]}).write_parquet(folder / '.meta-0002.parquet.tmp')
  assert merge_parts(folder).get_column('rep').unique().to_list() == [0, 1]
  assert merge_parts(folder, pattern='meta-*.parquet').get_column('rep').to_list() == [0, 1]


# --- The k pilot, the timing pilot and the command line (Task 6) ----------------------------


def test_search_k_finds_band_by_bisection():
  evaluate = lambda k: {'k': k, 'median_ess': 400.0 / k, 'fail_share': 0.0}  # 156.2 at k ~ 2.56
  k, rows = search_k(evaluate)
  assert 140.0 <= 400.0 / k <= 175.0 and rows.height <= len(K_GRID) + MAX_BISECT


def test_search_k_rejects_failing_k():
  """480 / k is in band at grid point 3.0 (160), but that point fails 6% of its replications."""

  def evaluate(k):
    return {'k': k, 'median_ess': 480.0 / k, 'fail_share': 0.06 if k == 3.0 else 0.0}

  k, rows = search_k(evaluate)
  assert k is not None and k != 3.0
  assert 140.0 <= 480.0 / k <= 175.0
  assert 3.0 in rows.get_column('k').to_list()
  assert rows.filter(pl.col('k').eq(k)).get_column('fail_share').item() <= PILOT_FAIL_MAX


def test_search_k_returns_none_out_of_band():
  def evaluate(k):
    return {'k': k, 'median_ess': 900.0 - k, 'fail_share': 0.0}

  k, rows = search_k(evaluate)
  assert k is None
  assert rows.get_column('k').to_list() == list(K_GRID)


def test_search_k_constants():
  assert ESS_TARGET == 156.2 and ESS_BAND == (140.0, 175.0) and PILOT_FAIL_MAX == 0.05
  assert K_GRID == (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
  assert PILOT_REPS == 50 and MAX_BISECT == 6
  assert REAL_R_COUNTS == {'treated': 154, 'control': 204, 'comparison': 3979}


def test_search_k_bisects_on_log_k_and_stops_in_band():
  """400 / k brackets the target between grid points 2 and 3; the first midpoint is sqrt(6)."""
  seen: list[float] = []

  def evaluate(k):
    seen.append(k)
    return {'k': k, 'median_ess': 400.0 / k, 'fail_share': 0.0}

  k, rows = search_k(evaluate)
  assert seen[: len(K_GRID)] == list(K_GRID)
  assert seen[len(K_GRID)] == pytest.approx(math.sqrt(6.0))
  assert k == pytest.approx(math.sqrt(6.0)) and rows.height == len(K_GRID) + 1


def test_search_k_handles_ess_rising_with_k():
  def evaluate(k):  # 156.2 at k ~ 2.6
    return {'k': k, 'median_ess': 60.0 * k, 'fail_share': 0.0}

  k, _ = search_k(evaluate)
  assert k is not None and 140.0 <= 60.0 * k <= 175.0


def test_search_k_keeps_the_in_band_k_nearest_the_target():
  """Two grid points in band: 1.5 (150) and 2.0 (170). 1.5 is nearer 156.2; no bisection runs."""
  table = {0.5: 400.0, 0.75: 300.0, 1.0: 200.0, 1.5: 150.0, 2.0: 170.0, 3.0: 100.0, 4.0: 90.0}
  k, rows = search_k(lambda k: {'k': k, 'median_ess': table[k], 'fail_share': 0.0})
  assert k == 1.5 and rows.height == len(K_GRID)


def test_search_k_stops_after_max_bisect():
  """A jump over the band between grid points: bisection never lands in band and stops."""

  def evaluate(k):
    return {'k': k, 'median_ess': 300.0 if k < 2.5 else 100.0, 'fail_share': 0.0}

  k, rows = search_k(evaluate)
  assert k is None and rows.height == len(K_GRID) + MAX_BISECT


def test_search_k_rejects_a_fail_share_above_the_limit_only():
  """A fail share of exactly 5% is allowed; the rule rejects more than 5%."""
  table = {0.5: 400.0, 0.75: 300.0, 1.0: 200.0, 1.5: 150.0, 2.0: 120.0, 3.0: 100.0, 4.0: 90.0}
  k, _ = search_k(lambda k: {'k': k, 'median_ess': table[k], 'fail_share': 0.05})
  assert k == 1.5


def _pilot_direct(frame, base, k, seed):
  """The A2 and A6 numbers of one pilot replication, through the phase 2 row builder."""
  name = {'a': 'a_low', 'e': 'e_low'}[base]
  covariates = frame.select(COVARIATES)
  data = draw_replication(covariates, name, k, seed)
  fit = fake(bart_frame(covariates, data.s), CONFIG.bart_covariates,
             _int_seed(seed, BART_SLOTS[0]), S.ndpost, S.nskip, S.chains)  # fmt: skip
  region = trim.retained_region(fit, C_CPS, 0.5)
  treated = arm_split(data.s, seed)
  meta = {'scenario': name, 'k': k, 'rep': 0, 'q': 0.5}
  rows = replication_rows(meta, covariates, data, treated, region, 2, 1)
  return {row['arm']: row for row in rows}


@pytest.mark.parametrize('base', ['a', 'e'])
def test_pilot_replication_fields(frame3000, base):
  seed = replication_seed(ROOT, 1003)
  out = pilot_replication(frame3000, base, 1.5, seed, S, fitter=fake)
  for key in ('ess', 'n_treated', 'n_control', 'n_comparison', 'failed', 'err_A2', 'err_A6'):
    assert key in out
  assert out['failed'] is False and out['error'] is None
  direct = _pilot_direct(frame3000, base, 1.5, seed)
  a2, a6 = direct['A2'], direct['A6']
  assert out['ess'] == pytest.approx(a2['ess_a2'], rel=1e-12)
  assert (out['n_treated'], out['n_control'], out['n_comparison']) == (
    a2['n_treated'],
    a2['n_control'],
    a2['n_comparison'],
  )
  assert out['tau_r'] == pytest.approx(a2['tau_r'], rel=1e-12)
  assert out['err_A2'] == pytest.approx(a2['estimate'] - a2['tau_r'], rel=1e-9, abs=1e-12)
  assert out['err_A6'] == pytest.approx(a6['estimate'] - a6['tau_r'], rel=1e-9, abs=1e-12)
  assert out['base'] == base and out['k'] == 1.5


def test_pilot_replication_ess_is_kish_of_a2_weights(frame3000):
  seed = replication_seed(ROOT, 1000)
  out = pilot_replication(frame3000, 'a', 1.5, seed, S, fitter=fake)
  covariates = frame3000.select(COVARIATES)
  data = draw_replication(covariates, 'a_low', 1.5, seed)
  fit = fake(bart_frame(covariates, data.s), CONFIG.bart_covariates,
             _int_seed(seed, BART_SLOTS[0]), S.ndpost, S.nskip, S.chains)  # fmt: skip
  region = trim.retained_region(fit, C_CPS, 0.5)
  frame, y, _ = sim_retained_frame(covariates, data, arm_split(data.s, seed), region)
  t = frame.get_column('group').cast(pl.String).eq('treated').to_numpy()
  k = frame.get_column('group').cast(pl.String).eq('comparison').to_numpy()
  basis = phi(frame, CONFIG.phi_terms)
  a2 = arms.a2_odds(basis[t], basis[k], y[k])
  assert out['ess'] == pytest.approx(arms.kish_ess(a2.weights), rel=1e-12)


def test_pilot_replication_scales_by_k(frame3000):
  """k changes the draw: base a at k = 3 is not base a at k = 1."""
  seed = replication_seed(ROOT, 1000)
  low = pilot_replication(frame3000, 'a', 3.0, seed, S, fitter=fake)
  one = pilot_replication(frame3000, 'a', 1.0, seed, S, fitter=fake)
  assert low['n_treated'] + low['n_control'] != one['n_treated'] + one['n_control'] or (
    low['ess'] != one['ess']
  )


def test_pilot_replication_overlap_error_is_a_failure(frame3000):
  seed = replication_seed(ROOT, 1000)
  out = pilot_replication(frame3000, 'a', 1.5, seed, S, fitter=fake_no_overlap)
  assert out['failed'] is True and out['error'].startswith('OverlapError')
  assert math.isnan(out['ess']) and math.isnan(out['err_A2']) and math.isnan(out['err_A6'])


def test_pilot_replication_other_errors_stop(frame3000):
  def broken(frame, covariates, seed, ndpost, nskip, chains):
    raise RuntimeError('not a pilot failure')

  with pytest.raises(RuntimeError, match='not a pilot failure'):
    pilot_replication(frame3000, 'a', 1.5, replication_seed(ROOT, 1000), S, fitter=broken)


def test_pilot_replication_one_fit_on_the_first_bart_slot(frame3000):
  calls: list[tuple] = []

  def recording(frame, covariates, seed, ndpost, nskip, chains):
    calls.append((seed, tuple(covariates), ndpost, nskip, chains))
    return fake(frame, covariates, seed, ndpost, nskip, chains)

  seed = replication_seed(ROOT, 1002)
  pilot_replication(frame3000, 'e', 1.5, seed, S, fitter=recording)
  assert calls == [(_int_seed(seed, BART_SLOTS[0]), CONFIG.bart_covariates, 10, 10, 2)]


def test_pilot_uses_children_from_1000(frame3000):
  seen: list[int] = []

  def recording(frame, covariates, seed, ndpost, nskip, chains):
    seen.append(seed)
    return fake(frame, covariates, seed, ndpost, nskip, chains)

  pilot_k(frame3000, 1.5, S, reps=3, root=ROOT_SEED, fitter=recording)
  expected = [_int_seed(replication_seed(ROOT_SEED, PILOT_FIRST_CHILD + i), 2) for i in range(3)]
  assert PILOT_FIRST_CHILD == 1000
  assert seen == expected + expected  # a_low, then e_low, on the same children


def test_pilot_k_summary(frame3000):
  """On frame3000, a_low's child 1001 trims but A2 does not converge: an arm failure, not a
  failure to trim. Its ESS and A2 error are left out; its counts and A6 error are kept."""
  out = pilot_k(frame3000, 1.5, S, reps=4, root=ROOT, fitter=fake)
  assert out['k'] == 1.5 and out['reps'] == 4
  for name, base in (('a_low', 'a'), ('e_low', 'e')):
    reps = [
      pilot_replication(frame3000, base, 1.5, replication_seed(ROOT, 1000 + i), S, fitter=fake)
      for i in range(4)
    ]
    assert not any(r['failed'] for r in reps)
    ess = np.array([r['ess'] for r in reps])
    ess = ess[np.isfinite(ess)]
    assert out[f'{name}_median_ess'] == pytest.approx(np.median(ess))
    assert out[f'{name}_ess_p10'] == pytest.approx(np.percentile(ess, 10))
    assert out[f'{name}_ess_p90'] == pytest.approx(np.percentile(ess, 90))
    for group in ('treated', 'control', 'comparison'):
      counts = [r[f'n_{group}'] for r in reps]
      assert out[f'{name}_n_{group}'] == pytest.approx(np.median(counts))
    assert out[f'{name}_fail_share'] == 0.0
    for arm in ARMS6:
      err = np.array([r[f'err_{arm}'] for r in reps])
      err = err[np.isfinite(err)]
      assert out[f'{name}_err_{arm}'] == pytest.approx(err.mean())
      assert out[f'{name}_se_err_{arm}'] == pytest.approx(err.std(ddof=1) / math.sqrt(err.size))
      assert out[f'{name}_fail_{arm}_share'] == sum(r[f'fail_{arm}'] for r in reps) / 4
  assert out['a_low_fail_A2_share'] == 0.25 and out['e_low_fail_A2_share'] == 0.0
  assert out['median_ess'] == out['a_low_median_ess'] and out['fail_share'] == 0.0


def test_pilot_replication_arm_failure_is_not_a_trim_failure(frame3000, monkeypatch):
  """A6 fails to fit: the replication still trimmed, and A2's ESS and error are kept."""
  seed = replication_seed(ROOT, 1000)
  before = pilot_replication(frame3000, 'a', 1.5, seed, S, fitter=fake)
  real = simpipe_stat._Arms.fit

  def a6_fails(self, arm, t, k):
    if arm == 'A6':
      raise trim.LogisticConvergenceError('A6 did not converge')
    return real(self, arm, t, k)

  monkeypatch.setattr(simpipe_stat._Arms, 'fit', a6_fails)
  after = pilot_replication(frame3000, 'a', 1.5, seed, S, fitter=fake)
  assert after['failed'] is False and after['error'] is None
  assert after['fail_A6'] is True and after['fail_A2'] is False and math.isnan(after['err_A6'])
  assert after['ess'] == before['ess'] and after['err_A2'] == before['err_A2']
  assert after['n_comparison'] == before['n_comparison']
  out = pilot_k(frame3000, 1.5, S, reps=2, root=ROOT, fitter=fake)
  assert out['a_low_fail_share'] == 0.0 and out['fail_share'] == 0.0
  assert out['a_low_fail_A6_share'] == 1.0 and math.isfinite(out['a_low_median_ess'])


def test_pilot_k_fail_share_counts_failures_and_skips_them(frame3000, monkeypatch):
  real = simpipe_run.pilot_replication

  def some_fail(covariates, base, k, seed, settings, fitter):
    out = real(covariates, base, k, seed, settings, fitter)
    if base == 'e' and seed.spawn_key[0] in (1002, 1003):
      nan = float('nan')
      out |= {'failed': True, 'error': 'OverlapError: x', 'ess': nan, 'err_A2': nan}
      out |= {'err_A6': nan, 'n_treated': None, 'n_control': None, 'n_comparison': None}
    return out

  monkeypatch.setattr(simpipe_run, 'pilot_replication', some_fail)
  out = pilot_k(frame3000, 1.5, S, reps=4, root=ROOT, fitter=fake)
  assert out['a_low_fail_share'] == 0.0 and out['e_low_fail_share'] == 0.5
  assert out['fail_share'] == 0.5  # the larger of the two
  assert math.isfinite(out['e_low_median_ess']) and math.isfinite(out['e_low_err_A2'])


def test_time_pipeline_rows_and_projection(frame3000):
  calls: list[tuple] = []

  def recording(frame, covariates, seed, ndpost, nskip, chains):
    calls.append((seed, ndpost, nskip, chains))
    return fake_stable(frame, covariates, seed, ndpost, nskip, chains)

  candidates = [BartSettings(10, 10, 2), BartSettings(12, 8, 1)]
  table = time_pipeline(frame3000, 1.5, candidates, 3, 1, root=ROOT, fitter=recording)
  assert table.height == 2
  assert table.select('ndpost', 'nskip', 'chains').rows() == [(10, 10, 2), (12, 8, 1)]
  assert {(c[1], c[2], c[3]) for c in calls} == {(10, 10, 2), (12, 8, 1)}
  pilot_seeds = {
    _int_seed(replication_seed(ROOT, PILOT_FIRST_CHILD + i), slot)
    for i in range(4)
    for slot in BART_SLOTS
  }
  assert {c[0] for c in calls} <= pilot_seeds
  for row in table.iter_rows(named=True):
    p1, p2 = row['sec_phase1'], row['sec_phase2']
    assert p1 > 0 and p2 > 0 and row['n_boot'] == 3 and row['workers'] == 1
    assert row['hours_a'] == pytest.approx(1000 * (p1 + p2) / 3600)
    assert row['hours_a_low'] == pytest.approx(1000 * (p1 + 3 * p2) / 3600)
    assert row['hours_e_low'] == pytest.approx(1000 * (p1 + p2) / 3600)
    hours = (row['hours_a'], row['hours_a_low'], row['hours_e_low'])
    assert row['fits_budget'] == (max(hours) <= 24.0)


def test_time_pipeline_budget_flag(frame3000, monkeypatch):
  """Slow phases (mocked clock) project past 24 hours and fail the budget."""
  ticks = iter(range(0, 10_000_000, 1000))
  monkeypatch.setattr(simpipe_run, '_clock', lambda: float(next(ticks)))
  table = time_pipeline(frame3000, 1.5, [S], 3, 1, root=ROOT, fitter=fake)
  assert table.get_column('fits_budget').to_list() == [False]
  assert SCENARIO_QS == {'a': (0.5,), 'a_low': (0.25, 0.5, 0.75), 'e_low': (0.5,)}


# The script --------------------------------------------------------------------------------

SCRIPT = REPO / 'scripts' / 'nsw_sim_pipeline.py'


def _script():
  spec = importlib.util.spec_from_file_location('nsw_sim_pipeline', SCRIPT)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def _is_heavy(node) -> bool:
  names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '']
  return any(n.split('.')[0] in {'numpy', 'polars', 'jax', 'nsw_causal', 'bartz'} for n in names)


def test_script_sets_threads_before_imports():
  tree = ast.parse(SCRIPT.read_text())
  top = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)]
  assert top and not any(_is_heavy(n) for n in top)
  main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
  calls = [
    n.lineno
    for n in ast.walk(main)
    if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == '_single_thread_workers'
  ]
  heavy = [n.lineno for n in ast.walk(main) if isinstance(n, ast.Import | ast.ImportFrom)]
  assert calls and heavy and min(calls) < min(heavy)
  assert any(_is_heavy(n) for n in ast.walk(main) if isinstance(n, ast.Import | ast.ImportFrom))
  script = _script()
  assert script.THREAD_VARIABLES == simpipe_run.THREAD_VARIABLES
  assert script.XLA_SINGLE_THREAD == simpipe_run.XLA_SINGLE_THREAD


def test_script_single_thread_workers_sets_the_variables(monkeypatch):
  script = _script()
  for name in (*script.THREAD_VARIABLES, 'XLA_FLAGS'):
    monkeypatch.delenv(name, raising=False)
  script._single_thread_workers()
  assert all(os.environ[name] == '1' for name in script.THREAD_VARIABLES)
  assert script.XLA_SINGLE_THREAD in os.environ['XLA_FLAGS']


def test_script_help_says_fresh_out_for_phases():
  for command in ('phase1', 'phase2'):
    done = subprocess.run([sys.executable, str(SCRIPT), command, '--help'], capture_output=True,
                          text=True)  # fmt: skip
    assert done.returncode == 0
    assert 'fresh --out' in ' '.join(done.stdout.split())


def test_script_parses_settings_and_candidates():
  script = _script()
  args = script.parse(['timing', '--k', '1.0', '--candidates', '20/20/2,30/40/4', '--n-boot',
                       '5', '--out', '/tmp/x'])  # fmt: skip
  assert args.candidates == [(20, 20, 2), (30, 40, 4)] and args.n_boot == 5 and args.workers == 1
  with pytest.raises(SystemExit):
    script.parse(['pilot-k', '--out', '/tmp/x'])  # --settings is required


def test_script_timing_writes_markdown(tmp_path, frame3000):
  script = _script()
  out = tmp_path / 'timing'
  argv = ['nsw_sim_pipeline.py', 'timing', '--k', '1.5', '--candidates', '10/10/2', '--n-boot',
          '3', '--out', str(out)]  # fmt: skip
  assert script.main(argv, covariates=frame3000, fitter=fake) == 0
  text = out.with_suffix('.md').read_text()
  assert '- **Command:**' in text and '- **Git SHA:**' in text
  assert 'hours_a_low' in text and '| 10 | 10 | 2 |' in text
  assert 'k = 1.5' in text and '24' in text


def test_script_pilot_k_writes_markdown(tmp_path, frame3000):
  script = _script()
  out = tmp_path / 'pilot'
  argv = ['nsw_sim_pipeline.py', 'pilot-k', '--settings', '10/10/2', '--reps', '2', '--grid',
          '1.0,2.0', '--out', str(out)]  # fmt: skip
  assert script.main(argv, covariates=frame3000, fitter=fake) == 0
  text = out.with_suffix('.md').read_text()
  assert '- **Command:**' in text and 'children 1000' in text
  assert 'a_low_median_ess' in text and 'e_low_err_A2' in text
  assert '154' in text and '204' in text and '3979' in text
  assert ('Chosen k' in text) or ('No k reached the band' in text)


def test_script_phase1_then_phase2(tmp_path, frame3000):
  script = _script()
  p1 = tmp_path / 'phase1'
  argv = ['nsw_sim_pipeline.py', 'phase1', '--scenarios', 'a,a_low', '--k', '1.5', '--settings',
          '10/10/2', '--reps', '2', '--chunk', '1', '--out', str(p1)]  # fmt: skip
  assert script.main(argv, covariates=frame3000, fitter=fake) == 0
  assert (p1 / 'a' / 'part-0000.parquet').exists() and (p1 / 'a_low' / 'meta-0001.parquet').exists()
  text = p1.with_suffix('.md').read_text()
  assert '- **Command:**' in text and 'doubled' in text
  argv = ['nsw_sim_pipeline.py', 'phase2', '--scenarios', 'a,a_low', '--k', '1.5', '--phase1',
          str(p1), '--n-boot', '3', '--reps', '2', '--out', str(tmp_path)]  # fmt: skip
  assert script.main(argv, covariates=frame3000) == 0
  a_low = pl.read_parquet(tmp_path / 'phase2_a_low.parquet')
  assert a_low.select('rep', 'q').unique().height == 2 * 3
  a = pl.read_parquet(tmp_path / 'phase2_a.parquet')
  assert a.get_column('q').unique().to_list() == [0.5]
  assert a.get_column('k').unique().to_list() == [1.0]
  assert '- **Command:**' in (tmp_path / 'phase2.md').read_text()


def test_search_k_nearest_is_neither_first_nor_last_in_band():
  table = {0.5: 400.0, 0.75: 300.0, 1.0: 170.0, 1.5: 157.0, 2.0: 141.0, 3.0: 100.0, 4.0: 90.0}
  k, rows = search_k(lambda k: {'k': k, 'median_ess': table[k], 'fail_share': 0.0})
  assert k == 1.5 and rows.height == len(K_GRID)
  assert rows.get_column('stage').to_list() == ['grid'] * len(K_GRID)


def test_time_pipeline_budget_is_per_scenario(frame3000, monkeypatch):
  """Phase 1 10 s, phase 2 40 s per replication(-q): a and e_low 13.9 h, a_low 36.1 h."""
  ticks = iter([0.0, 10.0, 100.0, 140.0])
  monkeypatch.setattr(simpipe_run, '_clock', lambda: next(ticks))
  table = time_pipeline(frame3000, 1.5, [S], 3, 1, root=ROOT, fitter=fake_stable)
  row = table.row(0, named=True)
  assert (row['sec_phase1'], row['sec_phase2']) == (10.0, 40.0)
  assert row['hours_a'] == pytest.approx(50_000 / 3600)
  assert row['hours_e_low'] == pytest.approx(50_000 / 3600)
  assert row['hours_a_low'] == pytest.approx(130_000 / 3600)
  assert row['fits_budget'] is False


def test_time_pipeline_warms_up_then_times_other_children(frame3000):
  """One worker: rep 1000 warms up, rep 1001 is timed; both seeds of each, per candidate."""
  calls: list[tuple] = []

  def recording(frame, covariates, seed, ndpost, nskip, chains):
    calls.append((ndpost, seed))
    return fake_stable(frame, covariates, seed, ndpost, nskip, chains)

  table = time_pipeline(frame3000, 1.5, [S, BartSettings(12, 8, 1)], 3, 1, root=ROOT,
                        fitter=recording)  # fmt: skip

  def seeds(rep):
    return [_int_seed(replication_seed(ROOT, rep), slot) for slot in BART_SLOTS]

  expected = [(n, seed) for n in (10, 12) for seed in seeds(1000) + seeds(1001)]
  assert calls == expected
  assert table.get_column('timed_reps').to_list() == [1, 1]


def test_script_phase1_uses_the_given_settings_and_k(tmp_path, frame3000):
  script = _script()
  p1 = tmp_path / 'phase1'
  argv = ['nsw_sim_pipeline.py', 'phase1', '--scenarios', 'a_low', '--k', '1.5', '--settings',
          '12/8/1', '--reps', '1', '--out', str(p1)]  # fmt: skip
  assert script.main(argv, covariates=frame3000, fitter=fake_stable) == 0
  meta = merge_parts(p1 / 'a_low', pattern='meta-*.parquet')
  assert meta.select('k', 'ndpost', 'nskip', 'chains').rows() == [(1.5, 12, 8, 1)]
  assert 'ndpost=12, nskip=8, chains=1' in p1.with_suffix('.md').read_text()


def test_script_command_list_says_fresh_out_for_both_phases():
  done = subprocess.run([sys.executable, str(SCRIPT), '--help'], capture_output=True, text=True)
  text = ' '.join(done.stdout.split())
  assert done.returncode == 0 and text.count('fresh --out') == 2
  for command in ('phase1', 'phase2'):
    shown = subprocess.run([sys.executable, str(SCRIPT), command, '--help'], capture_output=True,
                           text=True)  # fmt: skip
    usage, _, options = ' '.join(shown.stdout.split()).partition('options:')
    assert 'fresh --out' in usage  # the subcommand's description, above its options


@pytest.mark.parametrize('edge', [140.0, 175.0])
def test_search_k_band_edges_are_in_band(edge):
  """A median ESS exactly on an edge of the band is in band (spec: 'a median from 140 to 175')."""
  table = {0.5: 400.0, 0.75: 300.0, 1.0: 200.0, 1.5: edge, 2.0: 120.0, 3.0: 100.0, 4.0: 90.0}
  if edge == 140.0:
    table[1.5] = 180.0
    table[2.0] = edge
  k, rows = search_k(lambda k: {'k': k, 'median_ess': table.get(k, 100.0), 'fail_share': 0.0})
  assert k == (2.0 if edge == 140.0 else 1.5) and rows.height == len(K_GRID)


# --- Progress log and STOP file ---------------------------------------------------------------


def _meta(doubled=False, changed_nsw=3):
  return {'doubled': doubled, 'changed_nsw': changed_nsw}


def _fields(line: str) -> dict[str, str]:
  return dict(item.split('=', 1) for item in line.split() if '=' in item)


def test_progress_line_phase1_counts_and_eta():
  results = [
    (_meta(True, 9), None),
    (_meta(False, None), None),
    (_meta(True, 4), None),
    (_meta(False, 2), None),
  ]
  line = simpipe_run.progress_line('phase1', 'a_low', [20, 21, 22, 23], results, 61.234, 2, 5, 360)
  assert '\n' not in line
  fields = _fields(line)
  assert line.split()[:2] == ['phase1', 'a_low']
  assert fields['reps'] == '20-23'
  assert fields['chunk'] == '2/5' and fields['sec'] == '61.2'
  assert fields['elapsed_h'] == '0.10' and fields['eta_h'] == '0.15'
  assert fields['doubled'] == '2' and fields['empty_region'] == '1'


def test_progress_line_eta_is_zero_on_the_last_chunk():
  line = simpipe_run.progress_line('phase1', 'a', [0], [(_meta(), None)], 5.0, 3, 3, 3600)
  assert _fields(line)['eta_h'] == '0.00' and _fields(line)['elapsed_h'] == '1.00'


def _row(error=None, n_boot_failed=0):
  return {'error': error, 'n_boot_failed': n_boot_failed}


def test_progress_line_phase2_failures_and_bootstrap_counts():
  results = [
    [_row(), _row(n_boot_failed=9), _row(n_boot_failed=10)],
    [_row('boom', None), _row(n_boot_failed=40), _row(n_boot_failed=1), _row(n_boot_failed=2)],
  ]
  line = simpipe_run.progress_line('phase2', 'e_low', [4, 5], results, 3.0, 1, 2, 3.0)
  fields = _fields(line)
  assert line.split()[:2] == ['phase2', 'e_low']
  assert fields['failed'] == '1' and fields['fail_share'] == f'{1 / 7:.3f}'
  assert fields['boot_failed_max'] == '40' and fields['boot_failed_over9'] == '2'
  assert 'doubled' not in fields and 'empty_region' not in fields


def test_progress_line_phase2_all_failures_has_no_max():
  line = simpipe_run.progress_line('phase2', 'a', [0], [[_row('x', None)]], 1.0, 1, 1, 1.0)
  fields = _fields(line)
  assert fields['failed'] == '1' and fields['boot_failed_max'] == '0'
  assert fields['boot_failed_over9'] == '0'


def _tmp_chunks(tmp_path, reps=range(6), chunk=2, **kw):
  """Run `_run_chunks` with a job that returns its rep and a write that makes the files."""
  ran: list[int] = []

  def paths(first):
    return (tmp_path / f'part-{first:04d}.txt',)

  def job(rep):
    ran.append(rep)
    return rep

  def write(results, files):
    files[0].write_text(','.join(map(str, results)))

  simpipe_run._run_chunks(reps, chunk, 1, None, paths, job, write, **kw)
  return ran


def test_run_chunks_stop_file_present_runs_nothing(tmp_path):
  stop = tmp_path / 'STOP'
  stop.touch()
  assert _tmp_chunks(tmp_path, stop_file=stop) == []
  assert sorted(p.name for p in tmp_path.iterdir()) == ['STOP']


def test_run_chunks_stop_file_created_after_a_chunk_stops_before_the_next(tmp_path):
  stop = tmp_path / 'STOP'
  ran = _tmp_chunks(tmp_path, stop_file=stop, on_chunk=lambda *a: stop.touch())
  assert ran == [0, 1]
  assert sorted(p.name for p in tmp_path.iterdir()) == ['STOP', 'part-0000.txt']
  stop.unlink()
  assert _tmp_chunks(tmp_path, stop_file=stop) == [2, 3, 4, 5]
  assert (tmp_path / 'part-0004.txt').read_text() == '4,5'


def test_run_chunks_on_chunk_counts_exclude_skipped_chunks(tmp_path):
  (tmp_path / 'part-0000.txt').write_text('0,1')
  calls = []
  _tmp_chunks(tmp_path, on_chunk=lambda *a: calls.append(a))
  assert [(a[0], a[1], a[3], a[4]) for a in calls] == [
    ([2, 3], [2, 3], 1, 2),
    ([4, 5], [4, 5], 2, 2),
  ]
  assert all(isinstance(a[2], float) and a[2] >= 0 for a in calls)
  assert all((tmp_path / f'part-{a[0][0]:04d}.txt').exists() for a in calls)


def test_run_chunks_on_chunk_runs_after_the_write(tmp_path):
  seen = []
  _tmp_chunks(
    tmp_path,
    on_chunk=lambda block, *a: seen.append((tmp_path / f'part-{block[0]:04d}.txt').exists()),
  )
  assert seen == [True, True, True]


def test_run_phase1_log_has_a_line_per_chunk_and_appends_on_resume(tmp_path, frame3000, capsys):
  log = tmp_path / 'progress.log'
  out = tmp_path / 'p1'
  run_phase1(frame3000, 'a_low', 1.5, range(4), ROOT, S, out, chunk=2, fitter=fake,
             max_chunks=1, log=log)  # fmt: skip
  first = log.read_text().splitlines()
  assert len(first) == 1 and capsys.readouterr().out.splitlines() == first
  run_phase1(frame3000, 'a_low', 1.5, range(4), ROOT, S, out, chunk=2, fitter=fake, log=log)
  lines = log.read_text().splitlines()
  assert len(lines) == 2 and lines[0] == first[0]
  assert capsys.readouterr().out.splitlines() == lines[1:]
  fields = _fields(lines[1])
  assert fields['chunk'] == '1/1' and lines[1].startswith('phase1 a_low ')
  assert {'sec', 'elapsed_h', 'eta_h', 'doubled', 'empty_region'} <= fields.keys()


def test_run_phase1_log_is_flushed_to_disk_per_chunk(tmp_path, frame3000, monkeypatch):
  synced = []
  real = os.fsync
  monkeypatch.setattr(os, 'fsync', lambda fd: (synced.append(fd), real(fd))[1])
  log = tmp_path / 'progress.log'
  run_phase1(frame3000, 'a_low', 1.5, range(4), ROOT, S, tmp_path / 'p1', chunk=2, fitter=fake,
             log=log)  # fmt: skip
  assert len(synced) == 2


def test_run_phase1_without_log_prints_nothing(tmp_path, frame3000, capsys):
  run_phase1(frame3000, 'a_low', 1.5, range(2), ROOT, S, tmp_path / 'p1', chunk=2, fitter=fake)
  assert capsys.readouterr().out == ''


def test_run_phase2_log_has_a_line_per_chunk(tmp_path, frame3000, phase1_dir):
  log = tmp_path / 'progress.log'
  _phase2(frame3000, phase1_dir, tmp_path / 'p2', log=log)
  lines = log.read_text().splitlines()
  assert len(lines) == 2 and all(line.startswith('phase2 a_low ') for line in lines)
  fields = _fields(lines[0])
  assert fields['chunk'] == '1/2' and {'failed', 'fail_share', 'boot_failed_max'} <= fields.keys()
  assert fields['failed'] == '0' and fields['boot_failed_over9'] == '0'


def test_run_phase1_stop_file_ends_the_run_cleanly(tmp_path, frame3000):
  stop = tmp_path / 'STOP'
  stop.touch()
  out = tmp_path / 'p1'
  run_phase1(frame3000, 'a_low', 1.5, range(4), ROOT, S, out, chunk=2, fitter=fake,
             stop_file=stop)  # fmt: skip
  assert list((out / 'a_low').iterdir()) == []


def test_script_phase1_writes_progress_log_and_stops_on_stop_file(tmp_path, frame3000, capsys):
  script = _script()
  p1 = tmp_path / 'phase1'
  argv = ['nsw_sim_pipeline.py', 'phase1', '--scenarios', 'a_low', '--k', '1.5', '--settings',
          '10/10/2', '--reps', '2', '--chunk', '1', '--out', str(p1)]  # fmt: skip
  p1.mkdir()
  (p1 / 'STOP').touch()
  assert script.main(argv, covariates=frame3000, fitter=fake) == 0
  assert list((p1 / 'a_low').glob('*.parquet')) == []
  assert 'STOP' in capsys.readouterr().out and (p1 / 'STOP').exists()
  (p1 / 'STOP').unlink()
  assert script.main(argv, covariates=frame3000, fitter=fake) == 0
  assert len((p1 / 'progress.log').read_text().splitlines()) == 2
  assert (p1 / 'a_low' / 'part-0001.parquet').exists()


def test_script_phase2_writes_progress_log(tmp_path, frame3000, phase1_dir):
  script = _script()
  argv = ['nsw_sim_pipeline.py', 'phase2', '--scenarios', 'a_low', '--k', '1.5', '--phase1',
          str(phase1_dir), '--n-boot', '3', '--reps', '2', '--chunk', '1', '--seed', str(ROOT),
          '--out', str(tmp_path)]  # fmt: skip
  assert script.main(argv, covariates=frame3000) == 0
  lines = (tmp_path / 'progress.log').read_text().splitlines()
  assert len(lines) == 2 and lines[0].startswith('phase2 a_low ')


def test_script_help_explains_the_stop_file():
  for command in ('phase1', 'phase2'):
    done = subprocess.run([sys.executable, str(SCRIPT), command, '--help'], capture_output=True,
                          text=True)  # fmt: skip
    text = ' '.join(done.stdout.split())
    assert 'STOP' in text and 'progress.log' in text


def test_progress_line_phase2_skips_rows_without_the_n_boot_failed_key():
  results = [[{'error': None}, _row(n_boot_failed=12), {'error': 'x'}]]
  fields = _fields(simpipe_run.progress_line('phase2', 'a', [0], results, 1.0, 1, 1, 1.0))
  assert fields['failed'] == '1' and fields['boot_failed_max'] == '12'
  assert fields['boot_failed_over9'] == '1'


def test_main_settings_are_the_freeze_setting():
  assert simpipe_run.MAIN_SETTINGS == BartSettings(2000, 2000, 4)
  assert simpipe_run.N_BOOT == 999


# --- phase1-verify --------------------------------------------------------------------------


def _verify_argv(p1: Path, out: Path, *extra: str) -> list[str]:
  return ['nsw_sim_pipeline.py', 'phase1-verify', '--phase1', str(p1), '--out', str(out),
          '--scenarios', 'a_low', '--reps', '4', *extra]  # fmt: skip


def _tree(folder: Path) -> dict[str, bytes]:
  return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob('*.parquet'))}


def test_phase1_verify_passes_and_writes_a_checkable_manifest(tmp_path, phase1_dir, capsys):
  p1 = _copy(phase1_dir, tmp_path / 'stage6')
  before = _tree(p1)
  out = p1.parent / 'phase1_manifest.txt'
  assert _script().main(_verify_argv(p1, out)) == 0
  assert '4 replications, 0 repeats, 0 missing' in capsys.readouterr().out
  lines = out.read_text().splitlines()
  assert len(lines) == 4 and all('  phase1/a_low/' in line for line in lines)
  for line in lines:
    digest, name = line.split('  ')
    assert hashlib.sha256((p1.parent / name).read_bytes()).hexdigest() == digest
  assert _tree(p1) == before


def test_phase1_verify_fails_on_a_missing_rep_and_names_it(tmp_path, phase1_dir, capsys):
  p1 = _copy(phase1_dir, tmp_path / 'stage6')
  (p1 / 'a_low' / 'meta-0002.parquet').unlink()
  out = p1.parent / 'phase1_manifest.txt'
  assert _script().main(_verify_argv(p1, out)) != 0
  text = capsys.readouterr().err
  assert 'a_low' in text and 'missing' in text and '[2, 3]' in text
  assert not out.exists()


def test_phase1_verify_fails_when_the_long_parts_miss_a_rep(tmp_path, phase1_dir, capsys):
  p1 = _copy(phase1_dir, tmp_path / 'stage6')
  (p1 / 'a_low' / 'part-0002.parquet').unlink()
  assert _script().main(_verify_argv(p1, p1.parent / 'm.txt')) != 0
  text = capsys.readouterr().err
  assert 'a_low' in text and 'long' in text and '[2, 3]' in text


def test_phase1_verify_fails_on_a_repeated_rep(tmp_path, phase1_dir, capsys):
  p1 = _copy(phase1_dir, tmp_path / 'stage6')
  shutil.copy(p1 / 'a_low' / 'meta-0000.parquet', p1 / 'a_low' / 'meta-0001.parquet')
  assert _script().main(_verify_argv(p1, p1.parent / 'm.txt')) != 0
  text = capsys.readouterr().err
  assert 'a_low' in text and 'repeat' in text


def test_phase1_verify_reports_a_repeat_together_with_other_problems(tmp_path, phase1_dir, capsys):
  p1 = _copy(phase1_dir, tmp_path / 'stage6')
  shutil.copy(p1 / 'a_low' / 'meta-0000.parquet', p1 / 'a_low' / 'meta-0001.parquet')
  (p1 / 'a_low' / 'part-0002.parquet').unlink()
  assert _script().main(_verify_argv(p1, p1.parent / 'm.txt')) != 0
  text = capsys.readouterr().err
  assert 'a_low meta' in text and 'repeat' in text
  assert 'a_low long' in text and '[2, 3]' in text


def test_phase1_verify_fails_on_an_extra_rep(tmp_path, phase1_dir, capsys):
  p1 = _copy(phase1_dir, tmp_path / 'stage6')
  assert _script().main(_verify_argv(p1, p1.parent / 'm.txt', '--reps', '3')) != 0
  assert 'unexpected' in capsys.readouterr().err


def test_phase1_verify_counts_replications_over_all_scenarios(tmp_path, phase1_dir, capsys):
  p1 = _copy(phase1_dir, tmp_path / 'stage6')
  shutil.copytree(p1 / 'a_low', p1 / 'e_low')
  out = p1.parent / 'm.txt'
  argv = _verify_argv(p1, out)
  argv[argv.index('a_low')] = 'a_low,e_low'
  assert _script().main(argv) == 0
  assert '8 replications, 0 repeats, 0 missing' in capsys.readouterr().out
  assert len(out.read_text().splitlines()) == 8
