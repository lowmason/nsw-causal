"""Check `nsw_causal.ovb` against sensemakr on Imbens and Xu's Figure B3 samples (post-G5).

Reads the two CSV files that `scripts/nsw_ix_figb3_rerun.R` writes (Imbens and Xu's data, not
this project's raw files) and prints the coefficient, RV and the adjusted coefficients, for
comparison with the sensemakr tables that the R script prints.

Run: uv run python scripts/nsw_ix_ovb_check.py <out dir of the R script>
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl

from nsw_causal.ovb import benchmark_bounds, fit_ovb, robustness_value

COVARIATES = (
  'age',
  'education',
  'black',
  'hispanic',
  'married',
  'nodegree',
  're74',
  're75',
  'u74',
  'u75',
)

out_dir = Path(sys.argv[1])
for name, ks in (('ldw_cps', (1, 2, 3)), ('ldw_psid', (1,))):
  d = pl.read_csv(out_dir / f'{name}_sens.csv', infer_schema_length=None)
  basis = np.column_stack([np.ones(d.height), d.select(COVARIATES).to_numpy().astype(float)])
  y = d.get_column('re78').to_numpy().astype(float)
  a = d.get_column('treat').to_numpy().astype(float)
  fit = fit_ovb(y, a, basis, [1 + COVARIATES.index('re75')])
  rv = robustness_value(fit.t, fit.dof)
  rv_a = robustness_value(fit.t, fit.dof, alpha=0.05)
  print(
    f'{name}: n {d.height}, estimate {fit.estimate:.7g}, se {fit.se:.7g}, RV {rv:.7g}, '
    f'RV(alpha=0.05) {rv_a:.7g}'
  )
  for k in ks:
    b = benchmark_bounds(fit.estimate, fit.se, fit.dof, fit.r2_dxj, fit.r2_yxj, k_d=k, k_y=k)
    print(f'  {k}x re75: adjusted {b.estimate:.7g}, se {b.se:.7g}, t {b.t:.7g}')
