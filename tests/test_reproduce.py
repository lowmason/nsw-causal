"""Tests for `scripts/nsw_g0_reproduce.py`. Synthetic fixtures only, never `data/raw/nsw/`.

The script must print only `PASS <label>` or `FAIL <label>` lines. The plan's `LINE` pattern
admits digits, `.` and `-`, so a value appended to a label would still match it. The
exact-output tests below close that gap.
"""

import importlib.util
import math
import re
import statistics
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import FILE_NAMES

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'nsw_g0_reproduce.py'


def _load_script():
  spec = importlib.util.spec_from_file_location('nsw_g0_reproduce', SCRIPT)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


reproduce = _load_script()

LINE = re.compile(r'^(PASS|FAIL) [A-Za-z0-9 ().,-]+$')
LOG_ROW = re.compile(r'^\| \d{4}-\d{2}-\d{2}T')

# Spec §6.4 Q1, in the brief's order. Hardcoded so a wrong target in the script cannot
# rewrite the test to match itself.
PUBLISHED = [
  ('experimental difference 1794', 1794),
  ('experimental SE 633 (unequal variances)', 633),
  ('experimental SE 633 (pooled)', 633),
  ('CPS-1 unadjusted -8498', -8498),
  ('PSID-1 unadjusted -15205', -15205),
  ('CPS-1 SE 583 (unequal variances)', 583),
  ('CPS-1 SE 583 (pooled)', 583),
  ('CPS-1 SE 712 (unequal variances)', 712),
  ('CPS-1 SE 712 (pooled)', 712),
]

# Unequal sizes and spreads, so the pooled and unequal-variance SEs differ.
SYNTHETIC_RE78 = {
  'treated': [0.0, 1200.0, 4800.0, 15300.5],
  'control': [0.0, 0.0, 250.0, 900.0, 2100.0, 3600.0],
  'cps': [9000.0, 12500.0, 14000.0, 18250.0, 21000.0, 30500.0, 41000.0],
  'psid': [16000.0, 19500.0, 26000.0, 33300.0, 52000.0],
}


class Interrupt(BaseException):
  """A non-`Exception` error that pytest does not treat as a session abort."""


@pytest.fixture(autouse=True)
def _restore_excepthook(monkeypatch):
  monkeypatch.setattr(sys, 'excepthook', sys.excepthook)


def output_lines(capsys):
  captured = capsys.readouterr()
  return (captured.out + captured.err).splitlines()


def log_rows(root):
  text = (root / 'reports/nsw/ACCESS_LOG.md').read_text()
  return [line for line in text.splitlines() if LOG_ROW.match(line)]


def cells(row):
  return [cell.strip() for cell in row.strip().strip('|').split('|')]


def constant(value):
  return lambda root: value


def raising(error):
  def compute(root):
    raise error

  return compute


def write_raw(root: Path, re78: dict[str, list[float]]) -> None:
  """Write 10-column rows whose column 9 (re75) differs from column 10 (re78)."""
  raw = root / 'data' / 'raw' / 'nsw'
  raw.mkdir(parents=True)
  for sample, values in re78.items():
    rows = [f'0 30 12 1 0 0 1 {50.0 * i} {1000.0 * (i + 1)} {v}' for i, v in enumerate(values)]
    (raw / FILE_NAMES[sample]).write_text('\n'.join(rows) + '\n')


def unequal_se(a, b):
  return math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))


def pooled_se(a, b):
  na, nb = len(a), len(b)
  pooled = ((na - 1) * statistics.variance(a) + (nb - 1) * statistics.variance(b)) / (na + nb - 2)
  return math.sqrt(pooled * (1 / na + 1 / nb))


def expected_values(re78):
  t, c, cps, psid = (re78[s] for s in ('treated', 'control', 'cps', 'psid'))
  return {
    'experimental difference 1794': statistics.mean(t) - statistics.mean(c),
    'experimental SE 633 (unequal variances)': unequal_se(t, c),
    'experimental SE 633 (pooled)': pooled_se(t, c),
    'CPS-1 unadjusted -8498': statistics.mean(t) - statistics.mean(cps),
    'PSID-1 unadjusted -15205': statistics.mean(t) - statistics.mean(psid),
    'CPS-1 SE 583 (unequal variances)': unequal_se(t, cps),
    'CPS-1 SE 583 (pooled)': pooled_se(t, cps),
    'CPS-1 SE 712 (unequal variances)': unequal_se(t, cps),
    'CPS-1 SE 712 (pooled)': pooled_se(t, cps),
  }


# Plan tests.


def test_reproduce_output_only_pass_fail(fake_root, capsys):
  reproduce.main(fake_root)
  assert all(LINE.match(line) for line in output_lines(capsys))


def test_reproduce_output_only_pass_fail_on_error(fake_root, capsys, monkeypatch):
  broken = replace(reproduce.CHECKS[0], compute=raising(ValueError('leak 1234.5')))
  monkeypatch.setattr(reproduce, 'CHECKS', [broken, *reproduce.CHECKS[1:]])
  reproduce.main(fake_root)
  lines = output_lines(capsys)
  assert f'FAIL {broken.label}' in lines
  assert all(LINE.match(line) for line in lines)
  assert not any('1234' in line for line in lines)


def test_reproduce_logs_access(fake_root):
  reproduce.main(fake_root)
  rows = log_rows(fake_root)
  assert len(rows) == 1
  assert cells(rows[0])[2] == 'G0 reproduce'


# Checks and their computations.


def test_checks_are_the_published_targets():
  got = [(check.label, check.target, check.tol) for check in reproduce.CHECKS]
  assert got == [(label, target, 0.5) for label, target in PUBLISHED]


def test_reproduce_prints_one_fail_line_per_check(fake_root, capsys):
  assert reproduce.main(fake_root) == 0
  captured = capsys.readouterr()
  assert captured.out.splitlines() == [f'FAIL {label}' for label, _ in PUBLISHED]
  assert captured.err == ''


def test_check_values_match_independent_formulas(tmp_path):
  write_raw(tmp_path, SYNTHETIC_RE78)
  expected = expected_values(SYNTHETIC_RE78)
  t, c = SYNTHETIC_RE78['treated'], SYNTHETIC_RE78['control']
  assert pooled_se(t, c) != pytest.approx(unequal_se(t, c))  # the data tell them apart
  got = {check.label: check.compute(tmp_path) for check in reproduce.CHECKS}
  assert got == pytest.approx(expected)


def test_checks_pass_end_to_end_when_targets_match(tmp_path, capsys, monkeypatch):
  write_raw(tmp_path, SYNTHETIC_RE78)
  expected = expected_values(SYNTHETIC_RE78)
  matched = [replace(check, target=round(expected[check.label])) for check in reproduce.CHECKS]
  monkeypatch.setattr(reproduce, 'CHECKS', matched)
  assert reproduce.main(tmp_path) == 0
  captured = capsys.readouterr()
  assert captured.out.splitlines() == [f'PASS {label}' for label, _ in PUBLISHED]
  assert captured.err == ''


# The verdict rule: abs(round(value) - target) <= tol.


def test_verdict_rounds_to_the_nearest_dollar(fake_root, capsys, monkeypatch):
  cases = [
    ('exact', 633.0, 633, 0.5, 'PASS'),
    ('just above', 633.4, 633, 0.5, 'PASS'),
    ('rounds up to the target', 632.6, 633, 0.5, 'PASS'),
    ('tie rounds away', 633.5, 633, 0.5, 'FAIL'),
    ('rounds past the target', 633.6, 633, 0.5, 'FAIL'),
    ('negative', -8497.6, -8498, 0.5, 'PASS'),
    ('negative off by one', -8497.4, -8498, 0.5, 'FAIL'),
    ('whole-dollar tol', 634.2, 633, 1.0, 'PASS'),
    ('beyond whole-dollar tol', 635.0, 633, 1.0, 'FAIL'),
  ]
  checks = [reproduce.Check(label, constant(v), target, tol) for label, v, target, tol, _ in cases]
  monkeypatch.setattr(reproduce, 'CHECKS', checks)
  assert reproduce.main(fake_root) == 0
  assert output_lines(capsys) == [f'{verdict} {label}' for label, *_, verdict in cases]


# Leak-proof output.


def test_a_check_that_warns_fails(fake_root, capsys, monkeypatch):
  def warns(root):
    warnings.warn('leak 1234.5', RuntimeWarning, stacklevel=1)
    return 633.0

  checks = [reproduce.Check('warns', warns, 633), reproduce.Check('quiet', constant(633.0), 633)]
  monkeypatch.setattr(reproduce, 'CHECKS', checks)
  reproduce.main(fake_root)
  assert output_lines(capsys) == ['FAIL warns', 'PASS quiet']


def test_non_finite_values_fail(fake_root, capsys, monkeypatch):
  checks = [
    reproduce.Check('not a number', constant(math.nan), 633),
    reproduce.Check('infinite', constant(math.inf), 633),
  ]
  monkeypatch.setattr(reproduce, 'CHECKS', checks)
  assert reproduce.main(fake_root) == 0
  assert output_lines(capsys) == ['FAIL not a number', 'FAIL infinite']


def test_base_exceptions_in_a_check_print_only_fail(fake_root, capsys, monkeypatch):
  checks = [
    reproduce.Check('system exit', raising(SystemExit('leak 1234.5')), 633),
    reproduce.Check('interrupt', raising(Interrupt('leak 1234.5')), 633),
    reproduce.Check('later', constant(633.0), 633),
  ]
  monkeypatch.setattr(reproduce, 'CHECKS', checks)
  assert reproduce.main(fake_root) == 0
  assert output_lines(capsys) == ['FAIL system exit', 'FAIL interrupt', 'PASS later']


def test_excepthook_prints_only_fail_script(fake_root, capsys):
  reproduce.main(fake_root)
  capsys.readouterr()
  try:
    raise ValueError('leak 1234.5')
  except ValueError as error:
    sys.excepthook(type(error), error, error.__traceback__)
  captured = capsys.readouterr()
  assert captured.out + captured.err == 'FAIL script\n'


# The access log.


def test_access_is_logged_before_any_outcome_is_read(fake_root, capsys, monkeypatch):
  reads = []

  def record_read(fname, *args, **kwargs):
    reads.append(fname)
    raise RuntimeError('read attempted')

  def refuse_log(*args, **kwargs):
    raise OSError('log unavailable')

  monkeypatch.setattr(np, 'loadtxt', record_read)
  monkeypatch.setattr(reproduce, 'log_access', refuse_log)
  with pytest.raises(OSError):
    reproduce.main(fake_root)
  assert reads == []
  assert output_lines(capsys) == []


def test_access_log_row_names_all_samples_as_granted(fake_root):
  reproduce.main(fake_root)
  (row,) = log_rows(fake_root)
  assert cells(row)[1:4] == ['treated, control, cps, psid', 'G0 reproduce', 'granted']
