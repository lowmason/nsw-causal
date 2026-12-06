"""Tests for the outcome-withholding loader. Synthetic fixtures only (`conftest.fake_root`)."""

import re
from datetime import datetime

import numpy as np
import polars as pl
import pytest

from nsw_causal.nsw import SAMPLES, BlindingError, load_covariates, load_outcomes
from tests.conftest import SENTINELS, git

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
