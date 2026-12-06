"""Pass/fail reproduction of the published full-sample `re78` figures (spec §6.4, gate G0).

This script is the only pre-freeze reader of `re78`. It reads column 10 of the raw files with
its own `np.loadtxt`, not through `load_outcomes`, and appends one grant to
`reports/nsw/ACCESS_LOG.md` before it reads anything.

It prints one `PASS <label>` or `FAIL <label>` line per check and nothing else: no value,
mean, standard error or difference of `re78`. A check passes when its statistic, rounded to
the nearest dollar, is within `tol` of the published figure. A check that raises or warns
prints `FAIL <label>`. Any other error prints `FAIL script` in place of its traceback.

The SE checks try both formulas (unequal variances and pooled) against each published SE.
For CPS-1 the sources disagree (583 or 712), so they answer which formula and which source
match. A FAIL is an audit finding. Never rerun the script with prints added to chase one.

Run once, on the real files: `uv run python scripts/nsw_g0_reproduce.py`.
"""

import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from nsw_causal.nsw import FILES, RAW_DIR, RE78_COLUMN, REPO_ROOT, SAMPLES, log_access

PURPOSE = 'G0 reproduce'


@dataclass(frozen=True)
class Check:
  label: str
  compute: Callable[[Path], float]
  target: float
  tol: float = 0.5


def _re78(root: Path, sample: str) -> np.ndarray:
  return np.loadtxt(root / RAW_DIR / FILES[sample], usecols=(RE78_COLUMN,), ndmin=1)


def _difference(root: Path, comparison: str) -> float:
  """Treated mean minus comparison mean."""
  treated, other = _re78(root, 'treated'), _re78(root, comparison)
  return float(treated.mean() - other.mean())


def _se_unequal(root: Path, comparison: str) -> float:
  """SE of the difference in means with unequal variances: sqrt(s1^2/n1 + s2^2/n2)."""
  treated, other = _re78(root, 'treated'), _re78(root, comparison)
  return float(np.sqrt(treated.var(ddof=1) / treated.size + other.var(ddof=1) / other.size))


def _se_pooled(root: Path, comparison: str) -> float:
  """SE of the difference in means with one pooled variance: sp * sqrt(1/n1 + 1/n2)."""
  treated, other = _re78(root, 'treated'), _re78(root, comparison)
  n1, n2 = treated.size, other.size
  pooled = ((n1 - 1) * treated.var(ddof=1) + (n2 - 1) * other.var(ddof=1)) / (n1 + n2 - 2)
  return float(np.sqrt(pooled * (1 / n1 + 1 / n2)))


# Targets from spec §6.4 Q1. CPS-1 is `cps_controls.txt`, PSID-1 is `psid_controls.txt`.
CHECKS: list[Check] = [
  Check('experimental difference 1794', partial(_difference, comparison='control'), 1794),
  Check('experimental SE 633 (unequal variances)', partial(_se_unequal, comparison='control'), 633),
  Check('experimental SE 633 (pooled)', partial(_se_pooled, comparison='control'), 633),
  Check('CPS-1 unadjusted -8498', partial(_difference, comparison='cps'), -8498),
  Check('PSID-1 unadjusted -15205', partial(_difference, comparison='psid'), -15205),
  Check('CPS-1 SE 583 (unequal variances)', partial(_se_unequal, comparison='cps'), 583),
  Check('CPS-1 SE 583 (pooled)', partial(_se_pooled, comparison='cps'), 583),
  Check('CPS-1 SE 712 (unequal variances)', partial(_se_unequal, comparison='cps'), 712),
  Check('CPS-1 SE 712 (pooled)', partial(_se_pooled, comparison='cps'), 712),
]


def _verdict(check: Check, root: Path) -> str:
  """PASS or FAIL. An exception or warning of any kind is a FAIL and prints nothing."""
  try:
    with warnings.catch_warnings():
      warnings.simplefilter('error')
      value = check.compute(root)
      passed = abs(round(value) - check.target) <= check.tol
  except BaseException:
    return 'FAIL'
  return 'PASS' if passed else 'FAIL'


def _fail_script(exc_type, exc, tb) -> None:
  """Print one line in place of a traceback, which can hold values."""
  print('FAIL script')


def main(root: Path) -> int:
  sys.excepthook = _fail_script
  log_access(root, SAMPLES, PURPOSE, 'granted')
  for check in CHECKS:
    print(f'{_verdict(check, root)} {check.label}')
  return 0


if __name__ == '__main__':
  sys.exit(main(REPO_ROOT))
