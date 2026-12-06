"""Tests for the outcome-withholding loader. Synthetic fixtures only (`conftest.fake_root`)."""

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from nsw_causal.nsw import (
  REPO_ROOT,
  SAMPLES,
  BlindingError,
  control_lock_open,
  freeze_lock_open,
  load_covariates,
  load_outcomes,
  log_access,
)
from tests.conftest import RE78, SENTINELS, git

LOG_ROW = re.compile(r'^\| \d{4}-\d{2}-\d{2}T')


def log_rows(root):
  text = (root / 'reports/nsw/ACCESS_LOG.md').read_text()
  return [line for line in text.splitlines() if LOG_ROW.match(line)]


def cells(row):
  return [cell.strip() for cell in row.strip().strip('|').split('|')]


def test_loader_parses_irregular_whitespace(fake_root):
  f = load_covariates(['cps'], root=fake_root)
  assert f.height == 3 and f['re75'][0] == 12000.0


def test_covariates_never_contain_re78(fake_root):
  f = load_covariates(list(SAMPLES), root=fake_root)
  assert 're78' not in f.columns
  numeric = f.select(pl.selectors.numeric()).to_numpy().ravel()
  assert not np.isin(numeric, SENTINELS).any()  # SENTINELS from conftest


def test_derived_unemployment_flags(fake_root):
  f = load_covariates(list(SAMPLES), root=fake_root)
  assert f['u74'].to_list() == f['re74'].eq(0).cast(pl.Int8).to_list()
  assert f['u75'].to_list() == f['re75'].eq(0).cast(pl.Int8).to_list()
  assert f['u74'].to_list() == [1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1]
  assert f['u75'].to_list() == [1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0]
  assert f['u74'].dtype == pl.Int8 and f['u75'].dtype == pl.Int8


def test_outcome_lock_before_freeze(fake_root):
  with pytest.raises(BlindingError):
    load_outcomes(['cps'], purpose='t', root=fake_root)


def test_outcome_after_freeze_excludes_controls(fake_root):
  (fake_root / 'reports/nsw/DESIGN_FREEZE.md').write_text('x')
  assert load_outcomes(['cps'], purpose='t', root=fake_root).height == 3
  with pytest.raises(BlindingError):
    load_outcomes(['control'], purpose='t', root=fake_root)


def test_control_outcome_lock_requires_file_on_main(fake_root):
  (fake_root / 'reports/nsw/DESIGN_FREEZE.md').write_text('x')
  statement = 'reports/nsw/BLINDED_STATEMENT.md'
  (fake_root / statement).write_text('blinded statement')
  with pytest.raises(BlindingError):  # written, not committed
    load_outcomes(['control'], purpose='t', root=fake_root)

  git(fake_root, 'switch', '--quiet', '-c', 'feature')
  git(fake_root, 'add', statement)
  git(fake_root, 'commit', '--quiet', '-m', 'blinded statement on feature')
  with pytest.raises(BlindingError):  # committed on 'feature' only
    load_outcomes(['control'], purpose='t', root=fake_root)

  git(fake_root, 'switch', '--quiet', 'main')
  git(fake_root, 'merge', '--quiet', '--squash', 'feature')
  git(fake_root, 'commit', '--quiet', '-m', 'blinded statement on main')
  f = load_outcomes(['control'], purpose='t', root=fake_root)
  assert f.height == 3 and f.columns == ['sample', 'row', 're78']


def test_access_log_records_refusals_and_grants(fake_root):
  with pytest.raises(BlindingError):
    load_outcomes(['cps'], purpose='probe one', root=fake_root)
  (fake_root / 'reports/nsw/DESIGN_FREEZE.md').write_text('x')
  load_outcomes(['cps'], purpose='probe two', root=fake_root)

  text = (fake_root / 'reports/nsw/ACCESS_LOG.md').read_text()
  assert text.count('| time |') == 1  # one header row
  rows = log_rows(fake_root)
  assert len(rows) == 2
  head = git(fake_root, 'rev-parse', '--short', 'HEAD')
  expected = [('probe one', 'refused'), ('probe two', 'granted')]
  for row, (purpose, status) in zip(rows, expected, strict=True):
    time, samples, logged_purpose, logged_status, sha = cells(row)
    assert datetime.fromisoformat(time).tzinfo is not None
    assert (samples, logged_purpose, logged_status, sha) == ('cps', purpose, status, head)


# Input shapes for the stated rules (mutant step 2). The plan tests above stay as written.

STATEMENT = 'reports/nsw/BLINDED_STATEMENT.md'


def freeze(root):
  (root / 'reports/nsw/DESIGN_FREEZE.md').write_text('x')


def commit_statement_on_main(root):
  (root / STATEMENT).write_text('blinded statement')
  git(root, 'add', STATEMENT)
  git(root, 'commit', '--quiet', '-m', 'blinded statement')


def test_covariates_never_parse_column_10(fake_root):
  path = fake_root / 'data/raw/nsw/psid_controls.txt'
  lines = path.read_text().splitlines()
  path.write_text(''.join(' '.join(line.split()[:9]) + ' withheld\n' for line in lines))
  assert load_covariates(['psid'], root=fake_root).height == 3


def test_irregular_row_parses_every_column(fake_root):
  f = load_covariates(['cps'], root=fake_root)
  first = f.row(0, named=True)
  assert first == {
    'sample': 'cps',
    's': 0,
    'a': 0,
    'age': 25.0,
    'educ': 12.0,
    'black': 1,
    'hisp': 0,
    'married': 0,
    'nodegree': 1,
    're74': 0.0,
    're75': 12000.0,
    'u74': 1,
    'u75': 0,
    'row': 0,
  }
  assert f['age'].to_list() == [25.0, 26.0, 27.0]  # the second row has leading spaces


def test_covariate_schema_and_sample_columns(fake_root):
  f = load_covariates(list(SAMPLES), root=fake_root)
  assert f.schema == pl.Schema(
    {
      'sample': pl.Enum(SAMPLES),
      's': pl.Int8,
      'a': pl.Int8,
      'age': pl.Float64,
      'educ': pl.Float64,
      'black': pl.Int8,
      'hisp': pl.Int8,
      'married': pl.Int8,
      'nodegree': pl.Int8,
      're74': pl.Float64,
      're75': pl.Float64,
      'u74': pl.Int8,
      'u75': pl.Int8,
      'row': pl.UInt32,
    }
  )
  assert f['s'].to_list() == [1] * 6 + [0] * 6
  assert f['a'].to_list() == [1] * 3 + [0] * 9
  # Ages differ by sample in the fixture, so a wrong sample-to-file mapping shows here.
  assert f['age'].to_list() == [20, 21, 22, 30, 31, 32, 25, 26, 27, 40, 41, 42]


def test_covariates_sorted_in_sample_order_without_repeats(fake_root):
  f = load_covariates(['psid', 'treated', 'psid'], root=fake_root)
  expected = [('treated', i) for i in range(3)] + [('psid', i) for i in range(3)]
  assert f.select('sample', 'row').rows() == expected


@pytest.mark.parametrize(
  ('samples', 'cause'),
  [
    (['bogus'], r"unknown samples \['bogus'\]"),
    (['cps', 'CPS'], r"unknown samples \['CPS'\]"),
    ('cps', "not the string 'cps'"),
    ([], 'no samples requested'),
  ],
)
def test_unknown_or_malformed_samples_are_rejected(fake_root, samples, cause):
  with pytest.raises(ValueError, match=cause):
    load_covariates(samples, root=fake_root)


def test_draft_freeze_file_keeps_lock_closed(fake_root):
  (fake_root / 'reports/nsw/DESIGN_FREEZE.draft.md').write_text('draft')
  assert not freeze_lock_open(fake_root)
  with pytest.raises(BlindingError):
    load_outcomes(['cps'], purpose='t', root=fake_root)


def test_control_refused_before_freeze_even_with_statement_on_main(fake_root):
  commit_statement_on_main(fake_root)
  assert not control_lock_open(fake_root)
  with pytest.raises(BlindingError):
    load_outcomes(['control'], purpose='t', root=fake_root)
  freeze(fake_root)
  assert control_lock_open(fake_root)


def test_control_in_mixed_request_is_refused_and_logged(fake_root):
  freeze(fake_root)
  for samples in (['cps', 'control'], ['control', 'treated']):
    with pytest.raises(BlindingError):
      load_outcomes(samples, purpose='mixed', root=fake_root)
  logged = [cells(row)[1:4] for row in log_rows(fake_root)]
  assert logged == [
    ['control, cps', 'mixed', 'refused'],
    ['treated, control', 'mixed', 'refused'],
  ]


def test_treated_outcomes_open_after_freeze_without_statement(fake_root):
  freeze(fake_root)
  f = load_outcomes(['treated', 'cps', 'psid'], purpose='t', root=fake_root)
  assert f.height == 9


def test_staged_statement_keeps_control_lock_closed(fake_root):
  freeze(fake_root)
  (fake_root / STATEMENT).write_text('blinded statement')
  git(fake_root, 'add', STATEMENT)
  assert not control_lock_open(fake_root)
  with pytest.raises(BlindingError):
    load_outcomes(['control'], purpose='t', root=fake_root)


def test_control_lock_reads_main_not_the_working_tree(fake_root):
  freeze(fake_root)
  git(fake_root, 'branch', 'later-work')  # cut before the statement exists
  commit_statement_on_main(fake_root)
  git(fake_root, 'switch', '--quiet', 'later-work')
  assert not (fake_root / STATEMENT).exists()
  assert control_lock_open(fake_root)
  assert load_outcomes(['control'], purpose='t', root=fake_root).height == 3


def test_outcomes_match_fixture_in_row_order(fake_root):
  freeze(fake_root)
  f = load_outcomes(['psid', 'cps'], purpose='t', root=fake_root)
  assert f.schema == pl.Schema({'sample': pl.Enum(SAMPLES), 'row': pl.UInt32, 're78': pl.Float64})
  expected = [('cps', i) for i in range(3)] + [('psid', i) for i in range(3)]
  assert f.select('sample', 'row').rows() == expected
  assert f['re78'].to_list() == [*RE78['cps'], *RE78['psid']]


def test_granted_call_is_logged_before_reading(fake_root):
  freeze(fake_root)
  (fake_root / 'data/raw/nsw/cps_controls.txt').unlink()
  with pytest.raises(OSError):
    load_outcomes(['cps'], purpose='missing file', root=fake_root)
  [row] = log_rows(fake_root)
  assert cells(row)[1:4] == ['cps', 'missing file', 'granted']


def test_access_log_keeps_each_call_on_one_row(fake_root):
  with pytest.raises(BlindingError):
    load_outcomes(['cps'], purpose='check a|b\nthen c', root=fake_root)
  lines = (fake_root / 'reports/nsw/ACCESS_LOG.md').read_text().splitlines()
  assert len(lines) == 3  # header, separator, one row
  assert ' | check a\\|b then c | refused | ' in lines[2]


def test_access_log_without_git_writes_no_git(tmp_path, monkeypatch):
  monkeypatch.setenv('GIT_CEILING_DIRECTORIES', str(tmp_path.resolve().parent))
  log_access(tmp_path, ['cps'], 'no repo', 'refused')  # no reports/nsw directory yet
  [row] = log_rows(tmp_path)
  assert cells(row)[1:] == ['cps', 'no repo', 'refused', 'no-git']


def test_missing_git_binary_closes_control_lock(fake_root, monkeypatch):
  freeze(fake_root)
  commit_statement_on_main(fake_root)
  assert control_lock_open(fake_root)
  monkeypatch.setenv('PATH', str(fake_root / 'no-bin'))
  assert not control_lock_open(fake_root)
  with pytest.raises(BlindingError):
    load_outcomes(['control'], purpose='no git', root=fake_root)
  [row] = log_rows(fake_root)
  assert cells(row)[3:] == ['refused', 'no-git']


def test_log_access_rejects_unknown_status(fake_root):
  with pytest.raises(ValueError):
    log_access(fake_root, ['cps'], 'p', 'grant')
  assert not (fake_root / 'reports/nsw/ACCESS_LOG.md').exists()


def test_repo_root_holds_pyproject():
  assert REPO_ROOT == Path(__file__).resolve().parents[1]
  assert (REPO_ROOT / 'pyproject.toml').is_file()


def test_bare_string_samples_get_a_clear_error(fake_root):
  with pytest.raises(ValueError, match='not the string'):
    load_covariates('cps', root=fake_root)


@pytest.mark.parametrize(('samples', 'logged'), [(['bogus'], 'bogus'), ([], ''), ('cps', 'cps')])
def test_invalid_outcome_requests_raise_and_are_logged_as_refused(fake_root, samples, logged):
  freeze(fake_root)
  with pytest.raises(ValueError):
    load_outcomes(samples, purpose='bad request', root=fake_root)
  [row] = log_rows(fake_root)
  assert cells(row)[1:4] == [logged, 'bad request', 'refused']


def test_tag_named_main_does_not_open_control_lock(fake_root):
  freeze(fake_root)
  git(fake_root, 'switch', '--quiet', '-c', 'feature')
  (fake_root / STATEMENT).write_text('blinded statement')
  git(fake_root, 'add', STATEMENT)
  git(fake_root, 'commit', '--quiet', '-m', 'blinded statement on feature')
  git(fake_root, 'tag', 'main')  # a tag that shadows the branch name
  git(fake_root, 'switch', '--quiet', 'main')
  assert not control_lock_open(fake_root)
  with pytest.raises(BlindingError):
    load_outcomes(['control'], purpose='t', root=fake_root)
