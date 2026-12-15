"""The Stage 6 runner: resumable phase 1 and phase 2 on the synthetic `frame3000`. No BART runs.

The fake fitter mirrors `trim.fit_membership_bart`'s output: rows sorted by `sample, row`, float32
draws, the seed in `settings`. Its draws are the logistic comparator's fitted probabilities plus
seeded noise, so a seed gives the same fit every time and two seeds give different fits.
"""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from nsw_causal import nsw, simpipe_run, trim
from nsw_causal.design import CONFIG
from nsw_causal.simpipe_run import (
  PHASE1_META_SCHEMA,
  PHASE2_SCHEMA,
  load_shares,
  manifest,
  merge_parts,
  phase1_replication,
  run_phase1,
  run_phase2,
)
from nsw_causal.simpipe_stat import ARMS6, ROW_COLUMNS, replication_rows
from nsw_causal.simpipe_trim import C_CPS, BartSettings, bart_frame, region_from_shares
from nsw_causal.simrun import COVARIATES, _int_seed, _to_frame
from nsw_causal.simulate_low import (
  BART_SLOTS,
  BOOT_SLOT,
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
