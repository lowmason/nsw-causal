# %% [markdown]
# # Omitted-variable bias with `re75` alone as the benchmark, on R (after G5, exploratory)
#
# Spec §9 (optional) asks for the analysis of Cinelli and Hazlett (2020) "for comparison with
# Imbens and Xu's appendix". `ovb.md` (G4) used the group of the 1975-earnings terms,
# `re75, re75_2, u75`, on phi of the freeze. Imbens and Xu's Figure B3 uses `re75` alone, on a
# linear basis of ten covariates, at k = 1, 2 and 3 with k_D = k_Y = k (sensemakr's default).
# This notebook runs both benchmarks on both bases, on R, so the differences can be read one at
# a time. Every result is *exploratory* (`DEVIATIONS.md`, "After G5").
#
# - Region R: `region_cps.parquet`, read only if its SHA-256 is the freeze §5.4 digest.
# - Men: the 154 retained treated men and the 3,979 retained CPS-SSA-1 men. The controls are not
#   in the regression, and their outcomes are not loaded.
# - One outcome load: `('treated', 'cps')`, purpose `post-G5 exploratory OVB re75`.
# - Check: the grouped benchmark on phi at k = 1 must reproduce `ovb.md` (adjusted coefficient
#   −$386.378).
#
# Output: `reports/nsw/results/ovb_re75.md`.
#
# Run: `uv run python notebooks/nsw_09_ovb_re75.py`

# %%
import subprocess
from datetime import date
from importlib.metadata import version

import numpy as np
import polars as pl

from nsw_causal.basis import phi
from nsw_causal.design import CONFIG
from nsw_causal.nsw import ACCESS_LOG, REPO_ROOT, load_covariates
from nsw_causal.ovb import benchmark_bounds, fit_ovb, robustness_value
from nsw_causal.realdata import (
  EARNINGS_SCALE,
  REGION_DIGESTS,
  bootstrap_groups,
  load_region,
  outcome_vector,
  outcomes_thousands,
  retained_frame,
)

REGION_FILE = 'region_cps.parquet'
LOAD = (('treated', 'cps'), 'post-G5 exploratory OVB re75')
EXPECTED_SIZES = {'treated': 154, 'control': 204, 'comparison': 3979}  # freeze §5.3, R
KS = (1.0, 2.0, 3.0)
ALPHA = 0.05
OVB_MD_ADJUSTED = -386.378  # ovb.md, grouped benchmark at k = 1, dollars as printed
LINEAR_TERMS = (
  'age',
  'educ',
  'black',
  'hisp',
  'married',
  'nodegree',
  're74',
  're75',
  'u74',
  'u75',
)  # Imbens and Xu's ten covariates, linear
RE75_GROUP = CONFIG.sensitivity_calibration_terms
COMMAND = 'uv run python notebooks/nsw_09_ovb_re75.py'
OUT_FILE = REPO_ROOT / 'reports/nsw/results/ovb_re75.md'

log_path = REPO_ROOT / ACCESS_LOG
log_before = log_path.read_bytes()
log_lines_before = log_before.decode().splitlines()


def head_sha() -> str:
  done = subprocess.run(
    ['git', '-C', str(REPO_ROOT), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True
  )
  return done.stdout.strip() if done.returncode == 0 else 'unknown'


def check_new_log_rows() -> None:
  log_after = log_path.read_bytes()
  assert log_after.startswith(log_before), 'ACCESS_LOG.md: an existing row changed'
  new_lines = log_after.decode().splitlines()[len(log_lines_before) :]
  assert len(new_lines) == 1, f'expected 1 new ACCESS_LOG row, found {len(new_lines)}'
  cells = [cell.strip() for cell in new_lines[0].strip().strip('|').split('|')]
  assert cells[1:4] == [', '.join(LOAD[0]), LOAD[1], 'granted'], cells


# %%
frame = retained_frame(
  load_covariates(('treated', 'control', 'cps')),
  load_region(REPO_ROOT / 'data/processed/nsw' / REGION_FILE, REGION_DIGESTS[REGION_FILE]),
)
groups = bootstrap_groups(frame)
sizes = {key: int(groups[key].size) for key in groups}
assert sizes == EXPECTED_SIZES, sizes
rows = np.sort(np.concatenate([groups['treated'], groups['comparison']]))
a = frame.get_column('a').to_numpy().astype(np.float64)[rows]
bases = {
  'phi': (CONFIG.phi_terms, phi(frame, CONFIG.phi_terms)[rows]),
  'linear': (LINEAR_TERMS, phi(frame, LINEAR_TERMS)[rows]),
}

# %% [markdown]
# ## The outcome load (the only one)

# %%
outcomes = outcomes_thousands(*LOAD)
check_new_log_rows()
y = outcome_vector(frame, outcomes)[rows]
assert np.isfinite(y).all()

# %%
cases = (
  ('phi', 'group re75, re75_2, u75', RE75_GROUP),
  ('phi', 're75 alone', ('re75',)),
  ('linear', 're75 alone', ('re75',)),
)
fit_rows = []
bound_rows = []
for basis_name, bench_name, bench_terms in cases:
  terms, basis = bases[basis_name]
  group = [1 + terms.index(term) for term in bench_terms]
  fit = fit_ovb(y, a, basis, group)
  fit_rows.append(
    {
      'basis': basis_name,
      'benchmark': bench_name,
      'coefficient, dollars': fit.estimate * EARNINGS_SCALE,
      'se, dollars': fit.se * EARNINGS_SCALE,
      't': fit.t,
      'dof': fit.dof,
      'RV, q = 1': robustness_value(fit.t, fit.dof),
      'RV, q = 1, α = 0.05': robustness_value(fit.t, fit.dof, alpha=ALPHA),
      'benchmark R²(A ~ X_j | rest)': fit.r2_dxj,
      'benchmark R²(y ~ X_j | A, rest)': fit.r2_yxj,
    }
  )
  for k in KS:
    try:
      b = benchmark_bounds(fit.estimate, fit.se, fit.dof, fit.r2_dxj, fit.r2_yxj, k_d=k, k_y=k)
      row = {
        'adjusted coefficient, dollars': b.estimate * EARNINGS_SCALE,
        'adjusted se, dollars': b.se * EARNINGS_SCALE,
        'adjusted t': b.t,
        'R²(A ~ Z | X)': b.r2_dz_x,
        'bound R²(y ~ Z | A, X)': b.r2_yz_dx,
      }
    except ValueError as err:
      row = {'adjusted coefficient, dollars': None, 'note': f'ruled out by the data: {err}'}
    bound_rows.append({'basis': basis_name, 'benchmark': bench_name, 'k': k, **row})

fits = pl.DataFrame(fit_rows)
bounds = pl.DataFrame(bound_rows, infer_schema_length=None)
print(fits)
print(bounds)
grouped_k1 = bounds.filter(
  pl.col('basis').eq('phi'), pl.col('benchmark').eq(cases[0][1]), pl.col('k').eq(1.0)
).get_column('adjusted coefficient, dollars')[0]
assert abs(grouped_k1 - OVB_MD_ADJUSTED) < 1e-3, grouped_k1


# %%
def fmt(value: object) -> str:
  if value is None:
    return ''
  if isinstance(value, float):
    return f'{value:.6g}'
  return str(value)


def md_table(body: pl.DataFrame) -> list[str]:
  lines = ['| ' + ' | '.join(body.columns) + ' |', '|' + '---|' * body.width]
  lines.extend('| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in body.iter_rows())
  return lines


bound_cols = [
  c
  for c in (
    'basis',
    'benchmark',
    'k',
    'adjusted coefficient, dollars',
    'adjusted se, dollars',
    'adjusted t',
    'R²(A ~ Z | X)',
    'bound R²(y ~ Z | A, X)',
    'note',
  )
  if c in bounds.columns
]
text = [
  '# Omitted-variable bias with `re75` alone as the benchmark, on R (after G5, *exploratory*)',
  '',
  f'Written by `notebooks/nsw_09_ovb_re75.py` on {date.today().isoformat()}. This analysis ran '
  'after Lowell signed off G5. It is logged in `DEVIATIONS.md` ("After G5") and every number in '
  'it is *exploratory*. Its target is the coefficient of A in least squares, as in `ovb.md`, '
  'not an arm. `ovb.md` states when that coefficient is the ATT. This file gives no verdict.',
  '',
  f'- Command: `{COMMAND}`, run from the head `{head_sha()}`.',
  f'- Outcome load: `{", ".join(LOAD[0])}`, purpose `{LOAD[1]}`. The controls are not loaded.',
  f'- Region: `{REGION_FILE}`, SHA-256 `{REGION_DIGESTS[REGION_FILE]}`. The regression has '
  f'{rows.size} men: {sizes["treated"]} retained treated men and {sizes["comparison"]} retained '
  'CPS-SSA-1 men.',
  '- Bases. `phi`: the 14 terms of the freeze (an intercept is added). `linear`: the ten '
  'covariates of Imbens and Xu, `' + ', '.join(LINEAR_TERMS) + '`, with an intercept. Earnings '
  'enter in $1,000s. That changes no t-statistic or partial R².',
  '- Benchmarks. The group `re75, re75_2, u75` of `ovb.md`, and `re75` alone, which is what '
  'Imbens and Xu use. On the linear basis the group and `re75` alone differ only by `u75`, so '
  'only `re75` alone is run there.',
  "- k: k_D = k_Y = k for k = 1, 2, 3 (*assumption*), as in sensemakr's default.",
  '- Check: the grouped benchmark on phi at k = 1 reproduces `ovb.md` (adjusted coefficient '
  f'{grouped_k1:.3f} dollars against {OVB_MD_ADJUSTED}).',
  '- Formulas: `src/nsw_causal/ovb.py`. On 2026-12-07 its `fit_ovb`, `robustness_value` and '
  '`benchmark_bounds` were checked against sensemakr 0.1.6 (R 4.6.1, grf 2.6.1) on Imbens and '
  "Xu's Figure B3 samples. They agreed to every digit that sensemakr prints: coefficient "
  '1906.573, RV 0.1169817 and adjusted coefficients 1870.991, 1835.404 and 1799.810 on their '
  'CPS sample, and −271.1291 at k = 1 on their PSID sample. That check is not part of this run.',
  '- Packages: ' + ', '.join(f'{p} {version(p)}' for p in ('numpy', 'polars', 'scipy')) + '.',
  '',
  'Labels: coefficients, standard errors, t, RV, partial R² values and adjusted results are '
  '*estimate*s, and *exploratory*. Degrees of freedom are *closed form*. k is an *assumption*.',
  '',
  '## The regressions',
  '',
  *md_table(fits),
  '',
  '## Adjusted coefficients for a confounder k times as strong as the benchmark',
  '',
  'The adjustment moves the coefficient toward zero by the largest bias that such a confounder '
  'can cause (Cinelli and Hazlett, equation (13)).',
  '',
  *md_table(bounds.select(bound_cols)),
  '',
]
OUT_FILE.write_text('\n'.join(text))
print('wrote', OUT_FILE)
