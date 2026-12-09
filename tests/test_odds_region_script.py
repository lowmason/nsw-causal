"""Tests for `scripts/nsw_odds_region.py` mode `candidates` (plan 7, Task 2).

The fits are hand-made and the fitter is a stub: no BART runs here, and no test loads an
outcome. The repo layout is the `fake_root` fixture, so the real files stay untouched.
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from nsw_causal.design import CONFIG
from nsw_causal.nsw import SAMPLE_DTYPE
from nsw_causal.odds_region import (
  CANDIDATE_COLUMNS,
  CANDIDATE_RATIOS,
  FROZEN_CUT,
  PickNotLoggedError,
  Q,
  candidate_summary,
)
from nsw_causal.trim import MembershipFit, Region, retained_region

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'nsw_odds_region.py'
RESULTS = Path('reports/nsw/results/odds_region_candidates.md')
LOG = Path('reports/nsw/ACCESS_LOG.md')
PROCESSED = Path('data/processed/nsw')
KINDS = ('main', 'placebo')
SAMPLES = ('cps', 'psid')
SIZES = {'treated': 30, 'control': 20, 'cps': 100, 'psid': 100}
N_T, N_C = SIZES['treated'], SIZES['control']


def _load_script():
  spec = importlib.util.spec_from_file_location('nsw_odds_region', SCRIPT)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


script = _load_script()


def _rows(comparison: str) -> pl.DataFrame:
  names = ['treated', 'control', comparison]
  sample = [s for s in names for _ in range(SIZES[s])]
  row = [i for s in names for i in range(SIZES[s])]
  return pl.DataFrame(
    {'sample': pl.Series(sample, dtype=SAMPLE_DTYPE), 'row': pl.Series(row, dtype=pl.UInt32)}
  )


def _fit(rows: pl.DataFrame, dropped=(), low=(), seed=7, ndpost=1000) -> MembershipFit:
  """NSW men sit at 0.3 in every draw. `dropped` positions sit at 0.99 (an NSW man there is
  dropped at c = 0.9). `low` positions sit at 0.1 (a comparison man there is dropped)."""
  mean = np.full(rows.height, 0.3)
  mean[list(low)] = 0.1
  draws = np.tile(mean, (4, 1))
  draws[:, list(dropped)] = 0.99
  settings = {'seed': seed, 'ndpost': ndpost, 'nskip': ndpost}
  return MembershipFit(draws=draws, mean=draws.mean(axis=0), rows=rows, settings=settings)


def _covariates(samples, root=None) -> pl.DataFrame:
  """Synthetic covariates in the loader's schema, with the sizes of `SIZES`."""
  rng = np.random.default_rng(0)
  frames = []
  for sample in samples:
    n = SIZES[sample]
    frames.append(
      pl.DataFrame(
        {
          'sample': pl.Series([sample] * n, dtype=SAMPLE_DTYPE),
          's': pl.Series([int(sample in ('treated', 'control'))] * n, dtype=pl.Int8),
          'row': pl.Series(range(n), dtype=pl.UInt32),
          'age': rng.normal(30, 5, n),
          'educ': rng.normal(11, 2, n),
          're74': rng.normal(5, 2, n),
          're75': rng.normal(5, 2, n),
          **{c: pl.Series(rng.integers(0, 2, n), dtype=pl.Int8) for c in _BINARY},
        }
      )
    )
  return pl.concat(frames).sort('sample', 'row')


_BINARY = ('black', 'hisp', 'married', 'nodegree', 'u74', 'u75')


@pytest.fixture(autouse=True)
def _synthetic_covariates(monkeypatch):
  monkeypatch.setattr(script, 'load_covariates', _covariates)


def test_stability_doubles_threshold_is_more_than_five_nsw_men():
  rows = _rows('cps')
  base = _fit(rows)
  c = FROZEN_CUT['cps']
  assert script.stability_doubles(base, _fit(rows, dropped=range(5)), c) is False
  assert script.stability_doubles(base, _fit(rows, dropped=range(6)), c) is True
  assert script.stability_doubles(base, base, c) is False


def test_stability_doubles_ignores_comparison_men_and_counts_controls():
  rows = _rows('cps')
  base = _fit(rows)
  # Comparison men start at position N_T + N_C. Five of them change status in the refit.
  refit = _fit(rows, dropped=range(5), low=range(N_T + N_C, N_T + N_C + 5))
  assert script.stability_doubles(base, refit, FROZEN_CUT['cps']) is False
  # Positions N_T.. are control men: they count as NSW men.
  assert script.stability_doubles(base, _fit(rows, dropped=range(N_T - 3, N_T + 3)), 0.9) is True
  assert script.stability_doubles(base, _fit(rows, dropped=range(N_T, N_T + 6)), 0.9) is True
  assert script.stability_doubles(base, _fit(rows, dropped=range(N_T, N_T + 5)), 0.9) is False


class _Stub:
  """A fitter that records its calls. The seed-20261208 fit drops 6 NSW men, always."""

  def __init__(self, unstable=True, level=0.99):
    self.calls = []
    self.frames = []
    self.unstable = unstable
    self.level = level

  def __call__(self, frame, covariates, seed, ndpost=1000, nskip=1000, chains=4):
    self.calls.append((tuple(covariates), seed, ndpost, nskip, chains))
    self.frames.append(set(frame.get_column('sample').cast(pl.String)))
    rows = frame.sort('sample', 'row').select('sample', 'row')
    dropped = range(6) if (seed == 20261208 and self.unstable) else ()
    fit = _fit(rows, dropped=dropped, seed=seed, ndpost=ndpost)
    fit.draws[:, list(dropped)] = self.level
    return fit


def test_fit_all_refits_once_when_doubled():
  stub = _Stub()
  fits = script.fit_all(FROZEN_CUT, samples=('cps',), kinds=('main',), fitter=stub)
  assert set(fits) == {('cps', 'main')}
  fit, refit, doubled = fits[('cps', 'main')]
  assert doubled is True
  assert [(c[1], c[2], c[3], c[4]) for c in stub.calls] == [
    (20261207, 2000, 2000, 4),
    (20261208, 2000, 2000, 4),
    (20261207, 4000, 4000, 4),
    (20261208, 4000, 4000, 4),
  ]  # still unstable after doubling: no second doubling
  assert fit.settings['ndpost'] == 4000 and refit.settings['seed'] == 20261208


def test_fit_all_does_not_double_when_stable():
  stub = _Stub(unstable=False)
  fits = script.fit_all(FROZEN_CUT, samples=('psid',), kinds=('placebo',), fitter=stub)
  assert fits[('psid', 'placebo')][2] is False
  assert [c[2] for c in stub.calls] == [2000, 2000]


def test_fit_all_covariates_and_defaults():
  stub = _Stub()
  fits = script.fit_all(FROZEN_CUT, fitter=stub)
  assert set(fits) == {(s, k) for s in SAMPLES for k in KINDS}
  assert {c[0] for c in stub.calls} == {
    tuple(CONFIG.bart_covariates),
    tuple(CONFIG.placebo_bart_covariates),
  }
  assert len(stub.calls) == 16  # four pairs, each doubled once


def test_fit_all_applies_rule_at_each_samples_cut():
  # The refit's six NSW men sit at 0.7: dropped at a cut of 0.5, kept at a cut of 0.9.
  stub = _Stub(level=0.7)
  fits = script.fit_all({'cps': 0.9, 'psid': 0.5}, fitter=stub)
  assert fits[('cps', 'main')][2] is False and fits[('cps', 'placebo')][2] is False
  assert fits[('psid', 'main')][2] is True and fits[('psid', 'placebo')][2] is True


def test_fit_all_frame_is_nsw_plus_one_comparison():
  stub = _Stub()
  script.fit_all(FROZEN_CUT, samples=('psid',), kinds=('main',), fitter=stub)
  assert stub.frames and all(f == {'treated', 'control', 'psid'} for f in stub.frames)
  stub = _Stub()
  script.fit_all(FROZEN_CUT, samples=('cps',), kinds=('main',), fitter=stub)
  assert all(f == {'treated', 'control', 'cps'} for f in stub.frames)


@pytest.mark.parametrize(
  'kind, names', [('main', CONFIG.bart_covariates), ('placebo', CONFIG.placebo_bart_covariates)]
)
def test_fit_all_kind_selects_its_own_covariates(kind, names):
  stub = _Stub()
  script.fit_all(FROZEN_CUT, samples=('cps',), kinds=(kind,), fitter=stub)
  assert {c[0] for c in stub.calls} == {tuple(names)}


def _stub_fits(doubled=False):
  return {
    (s, k): (_fit(_rows(s), seed=20261207), _fit(_rows(s), seed=20261208), doubled)
    for s in SAMPLES
    for k in KINDS
  }


def _write_frozen(root: Path, monkeypatch, fits, flip=None, drop_row=None, cut=None, q=Q) -> dict:
  """Write the four frozen files (the retained region of each stub fit) and pin their digests."""
  (root / PROCESSED).mkdir(parents=True, exist_ok=True)
  pinned = {}
  for (sample, kind), (fit, _refit, _d) in fits.items():
    keep = retained_region(fit, (cut or FROZEN_CUT)[sample], q).keep
    if drop_row == (sample, kind):
      keep = keep.slice(1)
    if flip == (sample, kind):
      keep = keep.with_columns(pl.int_range(pl.len()).ne(0).and_(pl.col('kept')).alias('kept'))
    name = f'frozen_{sample}_{kind}.parquet'
    keep.write_parquet(root / PROCESSED / name)
    pinned[(sample, kind)] = (
      name,
      hashlib.sha256((root / PROCESSED / name).read_bytes()).hexdigest(),
    )
  monkeypatch.setattr(script, 'FROZEN_FILES', pinned)
  return pinned


@pytest.fixture
def root(fake_root):
  (fake_root / LOG).write_text('| time |\n|---|\n| existing |\n')
  return fake_root


def _table_rows(text: str) -> list[str]:
  lines = text.splitlines()
  start = lines.index('| ' + ' | '.join(CANDIDATE_COLUMNS) + ' |')
  rows = []
  for line in lines[start + 2 :]:
    if not line.startswith('|'):
      break
    rows.append(line)
  return rows


def test_candidates_mode_writes_no_region_and_no_log(root, monkeypatch):
  fits = _stub_fits()
  _write_frozen(root, monkeypatch, fits)
  log_before = (root / LOG).read_bytes()
  files_before = sorted(p.name for p in (root / PROCESSED).iterdir())

  code = script.main(['candidates'], fit=lambda cuts: fits, root=root)

  assert code == 0
  assert (root / LOG).read_bytes() == log_before
  assert sorted(p.name for p in (root / PROCESSED).iterdir()) == files_before
  text = (root / RESULTS).read_text()
  assert len(_table_rows(text)) == 20
  for word in ('re78', 'bias', 'att'):
    assert word not in text
  for label in ('exploratory', 'closed form', 'estimate'):
    assert label in text
  assert 'r* = 22.38' in text and 'r* = 323.43' in text


def test_candidates_mode_stamps_header(root, monkeypatch):
  fits = _stub_fits()
  pinned = _write_frozen(root, monkeypatch, fits)
  script.main(['candidates'], fit=lambda cuts: fits, root=root)
  text = (root / RESULTS).read_text()
  sha = script._git(root, 'rev-parse', 'HEAD')
  assert sha and sha in text
  assert 'uv run python scripts/nsw_odds_region.py candidates' in text
  assert '20261207' in text and '20261208' in text
  assert 'bartz' in text
  for _name, digest in pinned.values():
    assert digest in text
  for name in ('nswre74_treated.txt', 'psid_controls.txt'):
    assert hashlib.sha256((root / 'data/raw/nsw' / name).read_bytes()).hexdigest() in text


def test_extra_ratio_adds_rows(root, monkeypatch):
  fits = _stub_fits()
  _write_frozen(root, monkeypatch, fits)
  script.main(
    ['candidates', '--extra-ratio', '50', '--extra-ratio', '60'], fit=lambda c: fits, root=root
  )
  text = (root / RESULTS).read_text()
  assert len(_table_rows(text)) == 28
  assert '--extra-ratio 50.0' in text and '--extra-ratio 60.0' in text


def test_reproduction_failure_exits_nonzero_and_writes_nothing(root, monkeypatch, capsys):
  fits = _stub_fits()
  _write_frozen(root, monkeypatch, fits, flip=('psid', 'placebo'))
  code = script.main(['candidates'], fit=lambda cuts: fits, root=root)
  assert code != 0
  assert not (root / RESULTS).exists()
  out = capsys.readouterr().out
  assert 'region_stability' in out and 'psid' in out and 'placebo' in out


def test_reproduction_checks_report_each_pair(root, monkeypatch):
  fits = _stub_fits()
  _write_frozen(root, monkeypatch, fits, flip=('cps', 'main'))
  checks = script.reproduction_checks(fits, root=root)
  assert len(checks) == 4
  by = {(c['sample'], c['kind']): c for c in checks}
  assert by[('cps', 'main')]['reproduced'] is False
  assert by[('cps', 'main')]['differing'] == 1
  assert all(by[k]['reproduced'] and by[k]['differing'] == 0 for k in by if k != ('cps', 'main'))


def test_candidate_table_shape_and_order():
  table = script.candidate_table(
    _stub_fits(), CANDIDATE_RATIOS, _covariates(('treated', 'control', *SAMPLES))
  )
  assert table.columns == list(CANDIDATE_COLUMNS)
  assert table.height == 20
  assert table.equals(table.sort('ratio', 'sample', 'kind'))
  assert set(table.get_column('kind')) == set(KINDS)
  assert table.filter(pl.col('overlap').eq('yes')).height > 0


def test_candidate_table_uses_phi_d_terms_for_placebo():
  fits = _stub_fits()
  cov = _covariates(('treated', 'control', *SAMPLES))
  table = script.candidate_table(fits, CANDIDATE_RATIOS[:2], cov)
  for row in table.iter_rows(named=True):
    fit, refit, _ = fits[(row['sample'], row['kind'])]
    terms = CONFIG.phi_terms if row['kind'] == 'main' else CONFIG.phi_d_terms
    expected = candidate_summary(fit, refit, cov, row['sample'], row['kind'], row['ratio'], terms)
    assert row['kish_ess'] == pytest.approx(expected['kish_ess'])
  main = table.filter(pl.col('kind').eq('main')).get_column('kish_ess')
  placebo = table.filter(pl.col('kind').eq('placebo')).get_column('kish_ess')
  assert not np.allclose(main.to_numpy(), placebo.to_numpy())


def test_unknown_mode_is_refused(root):
  with pytest.raises(SystemExit):
    script.main(['nonsense'], fit=lambda cuts: {}, root=root)


def _between_fits(share_draws=None):
  """Men 0..1 sit at 0.85 in every draw: between the frozen cuts 0.8 (PSID) and 0.9 (CPS).
  Man 2 is above 0.9 in 3 of 4 draws (share 0.75). Man 3 is in 1 of 4 (share 0.25)."""
  fits = {}
  for sample in SAMPLES:
    rows = _rows(sample)
    mean = np.full(rows.height, 0.3)
    draws = np.tile(mean, (4, 1))
    draws[:, [0, 1]] = 0.85
    draws[:3, 2] = 0.99
    draws[:1, 3] = 0.99
    for kind in KINDS:
      fit = MembershipFit(
        draws=draws.copy(), mean=draws.mean(axis=0), rows=rows, settings={'seed': 7}
      )
      fits[(sample, kind)] = (fit, fit, False)
  return fits


def test_reproduction_uses_each_samples_frozen_cut(root, monkeypatch):
  fits = _between_fits()
  # The true cut per sample: 0.8 drops the two 0.85 men for PSID, 0.9 keeps them for CPS.
  _write_frozen(root, monkeypatch, fits)
  checks = script.reproduction_checks(fits, root=root)
  assert all(c['reproduced'] for c in checks)
  psid = fits[('psid', 'main')][0]
  assert retained_region(psid, 0.8, Q).keep.get_column('kept').sum() != (
    retained_region(psid, 0.9, Q).keep.get_column('kept').sum()
  )
  # Files built at the other sample's cut are not reproduced.
  _write_frozen(root, monkeypatch, fits, cut={'cps': 0.8, 'psid': 0.9})
  assert not any(c['reproduced'] for c in script.reproduction_checks(fits, root=root))


def test_reproduction_uses_q_of_one_half(root, monkeypatch):
  fits = _between_fits()
  _write_frozen(root, monkeypatch, fits)
  assert all(c['reproduced'] for c in script.reproduction_checks(fits, root=root))
  for wrong_q in (0.2, 0.8):
    _write_frozen(root, monkeypatch, fits, q=wrong_q)
    assert not any(c['reproduced'] for c in script.reproduction_checks(fits, root=root))


def test_frozen_file_with_other_men_fails_with_a_clear_message(root, monkeypatch, capsys):
  fits = _stub_fits()
  _write_frozen(root, monkeypatch, fits, drop_row=('cps', 'placebo'))
  checks = script.reproduction_checks(fits, root=root)
  bad = next(c for c in checks if (c['sample'], c['kind']) == ('cps', 'placebo'))
  assert bad['reproduced'] is False and bad['differing'] is None
  code = script.main(['candidates'], fit=lambda cuts: fits, root=root)
  assert code != 0 and not (root / RESULTS).exists()
  out = capsys.readouterr().out
  assert 'None men' not in out
  assert 'covers other men' in out and 'cps placebo' in out


# ---- mode `build` (Task 4) ----

BUILD_RESULTS = Path('reports/nsw/results/odds_region_build.md')
BUILT = {
  ('cps', 'main'): 'region_odds_cps.parquet',
  ('psid', 'main'): 'region_odds_psid.parquet',
  ('cps', 'placebo'): 'region_odds_placebo_cps.parquet',
  ('psid', 'placebo'): 'region_odds_placebo_psid.parquet',
}
PICK_ROW = f'| 2026-12-09 | R21 cut: density ratio {script.PICKED_RATIO:.5g}, picked | x |\n'


def _logged(monkeypatch, text=PICK_ROW):
  monkeypatch.setattr(script, 'committed_deviations', lambda root: '## After G5\n\n' + text)


def _small_region() -> Region:
  keep = pl.DataFrame(
    {
      'sample': pl.Series(['treated', 'treated', 'cps'], dtype=SAMPLE_DTYPE),
      'row': pl.Series([1, 0, 0], dtype=pl.UInt32),
      'kept': [True, False, True],
      'reason': ['retained', 'nsw: membership share at or above c reaches q', 'retained'],
    }
  )
  return Region(keep, 0.7, Q, 1)


def test_write_region_refuses_existing_path(tmp_path):
  path = tmp_path / 'region.parquet'
  path.write_bytes(b'frozen bytes')
  with pytest.raises(FileExistsError):
    script.write_region(_small_region(), path)
  assert path.read_bytes() == b'frozen bytes'


def test_write_region_sorts_and_returns_the_digest(tmp_path):
  path = tmp_path / 'region.parquet'
  digest = script.write_region(_small_region(), path)
  assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
  written = pl.read_parquet(path)
  assert written.columns == ['sample', 'row', 'kept', 'reason']
  assert written.select('sample', 'row').equals(
    written.select('sample', 'row').sort('sample', 'row')
  )
  assert written.height == 3


def test_build_refuses_without_committed_pick(root, monkeypatch):
  _logged(monkeypatch, '| 2026-12-09 | R21 cut: density ratio 43.64, picked | x |\n')

  def fit(cuts):
    raise AssertionError('no fit may run before the pick is committed')

  with pytest.raises(PickNotLoggedError):
    script.main(['build'], fit=fit, root=root)
  assert not any((root / PROCESSED / name).exists() for name in BUILT.values())
  assert not (root / BUILD_RESULTS).exists()


def test_build_reads_the_committed_file_not_the_working_copy(root):
  # The fixture repo commits no DEVIATIONS.md, so the committed pick is absent.
  (root / 'reports/nsw/DEVIATIONS.md').write_text('## After G5\n\n' + PICK_ROW)
  with pytest.raises(Exception, match='DEVIATIONS'):
    script.committed_deviations(root)


def test_build_writes_four_regions_and_a_results_file(root, monkeypatch):
  _logged(monkeypatch)
  fits = _stub_fits()
  _write_frozen(root, monkeypatch, fits)
  seen = {}

  def fit(cuts):
    seen.update(cuts)
    return fits

  code = script.main(['build'], fit=fit, root=root)

  assert code == 0
  assert seen == script.picked_cuts()
  for (sample, kind), name in BUILT.items():
    written = pl.read_parquet(root / PROCESSED / name)
    expected = retained_region(fits[(sample, kind)][0], script.picked_cuts()[sample], Q).keep
    assert written.equals(expected.sort('sample', 'row'))
  text = (root / BUILD_RESULTS).read_text()
  for word in ('re78', 'bias', 'att'):
    assert word not in text
  for name in BUILT.values():
    assert hashlib.sha256((root / PROCESSED / name).read_bytes()).hexdigest() in text
  for label in ('exploratory', 'same_as_frozen', 'changed_nsw', 'doubled', 'Branch commit'):
    assert label in text
  assert f'{script.picked_cuts()["cps"]:.6g}' in text


def test_build_reports_same_as_frozen_as_it_is(root, monkeypatch):
  # Frozen files built at the picked cut equal the new regions; at the frozen cut they differ.
  _logged(monkeypatch)
  fits = _stub_fits()
  _write_frozen(root, monkeypatch, fits, flip=('cps', 'main'))
  script.main(['build'], fit=lambda cuts: fits, root=root)
  text = (root / BUILD_RESULTS).read_text()
  rows = [ln for ln in text.splitlines() if ln.startswith('| cps | main')]
  assert rows and 'False' in rows[0]
  rows = [ln for ln in text.splitlines() if ln.startswith('| psid | placebo')]
  assert rows and 'True' in rows[0]


def test_build_flags_a_doubled_stability_rule(root, monkeypatch):
  _logged(monkeypatch)
  fits = {
    key: (fit, refit, key == ('psid', 'main')) for key, (fit, refit, _d) in _stub_fits().items()
  }
  _write_frozen(root, monkeypatch, fits)
  script.main(['build'], fit=lambda cuts: fits, root=root)
  lines = (root / BUILD_RESULTS).read_text().splitlines()
  header = next(ln for ln in lines if ln.startswith('| sample | kind | region'))
  col = [c.strip() for c in header.strip('|').split('|')].index('doubled')
  doubled = {}
  for ln in lines:
    cells = [c.strip() for c in ln.strip('|').split('|')]
    if (
      ln.startswith('| ')
      and len(cells) == len(header.strip('|').split('|'))
      and cells[0]
      in (
        'cps',
        'psid',
      )
    ):
      doubled[(cells[0], cells[1])] = cells[col]
  assert doubled[('psid', 'main')] == 'true' or doubled[('psid', 'main')] == 'True'
  assert {v for k, v in doubled.items() if k != ('psid', 'main')} <= {'false', 'False'}


def test_build_refuses_an_existing_region_before_fitting(root, monkeypatch):
  _logged(monkeypatch)
  (root / PROCESSED).mkdir(parents=True, exist_ok=True)
  existing = root / PROCESSED / BUILT[('psid', 'placebo')]
  existing.write_bytes(b'already here')

  def fit(cuts):
    raise AssertionError('no fit may run when a target exists')

  with pytest.raises(FileExistsError):
    script.main(['build'], fit=fit, root=root)
  assert existing.read_bytes() == b'already here'
  assert not (root / PROCESSED / BUILT[('cps', 'main')]).exists()


def test_build_applies_q_at_the_picked_cut_and_counts_changed_nsw(root, monkeypatch):
  # Man 0 of `treated` is above the picked cut in 2 of 4 draws (share 0.5, so dropped at q = 0.5)
  # in the seed-1 fit, and in no draw of the seed-2 fit: one NSW man changes status.
  _logged(monkeypatch)
  fits = _stub_fits()
  fit, refit, doubled = fits[('cps', 'main')]
  draws = fit.draws.copy()
  draws[:2, 0] = 0.99
  fits[('cps', 'main')] = (
    MembershipFit(draws=draws, mean=draws.mean(axis=0), rows=fit.rows, settings=fit.settings),
    refit,
    doubled,
  )
  _write_frozen(root, monkeypatch, fits)
  script.main(['build'], fit=lambda cuts: fits, root=root)
  written = pl.read_parquet(root / PROCESSED / BUILT[('cps', 'main')])
  man = written.filter(pl.col('sample').eq('treated') & pl.col('row').eq(0))
  assert man.get_column('kept').to_list() == [False]
  lines = (root / BUILD_RESULTS).read_text().splitlines()
  header = next(ln for ln in lines if ln.startswith('| sample | kind | region'))
  names = [c.strip() for c in header.strip('|').split('|')]
  cells = {}
  for ln in lines:
    row = [c.strip() for c in ln.strip('|').split('|')]
    if len(row) == len(names) and row[0] in SAMPLES:
      cells[(row[0], row[1])] = dict(zip(names, row, strict=True))
  assert cells[('cps', 'main')]['changed_nsw'] == '1'
  assert cells[('psid', 'main')]['changed_nsw'] == '0'
