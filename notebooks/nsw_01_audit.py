# %% [markdown]
# # NSW covariate audit, gate G0 (spec §6.4, audit Q1, Q3 and Q4)
#
# Covariates only. Every frame comes from `nsw_causal.nsw.load_covariates`, which never parses
# column 10 of the raw files. This notebook loads no outcome and calls no outcome loader. The
# answers go to `reports/nsw/DATA_AUDIT.md`.
#
# Run: `uv run python notebooks/nsw_01_audit.py`.

# %%
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

import polars as pl

from nsw_causal.audit import ceiling_mass, covariate_means, permutation_balance, zero_counts
from nsw_causal.nsw import SAMPLES, load_covariates
from nsw_causal.trim import BART_COVARIATES

SEED = 20261205
N_PERM = 9999

pl.Config.set_tbl_rows(-1)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_width_chars(160)
print(f'polars {pl.__version__}; seed {SEED}; n_perm {N_PERM}')

# %% [markdown]
# ## Q1: counts and column order
#
# The spec (§6.2) gives the row counts. Column order cannot be read from a headerless file, so
# the check is indirect: `a` must be 1 in the treated file only, binary columns must hold only
# 0 and 1, and ages, schooling and earnings must lie in plausible ranges.

# %%
EXPECTED_COUNTS = {'treated': 185, 'control': 260, 'cps': 15992, 'psid': 2490}

frame = load_covariates(SAMPLES)
print('columns:', frame.columns)

counts = (
  frame.group_by('sample')
  .agg(pl.len().alias('n'), pl.col('a').sum().alias('n_a_is_1'))
  .sort('sample')
  .with_columns(
    pl.col('sample')
    .cast(pl.String)
    .replace_strict(EXPECTED_COUNTS, return_dtype=pl.Int64)
    .alias('expected')
  )
)
print(counts)

ranges = (
  frame.unpivot(index='sample', on=list(BART_COVARIATES), variable_name='covariate')
  .group_by('sample', 'covariate')
  .agg(pl.col('value').min().alias('min'), pl.col('value').max().alias('max'))
  .sort('covariate', 'sample')
)
print(ranges)

# %% [markdown]
# ## Q1: covariate means beside Dehejia and Wahba (1999), Table 1
#
# Source: Dehejia and Wahba, NBER Working Paper 6586 (1998), Table 1, "Sample Means of
# Characteristics for NSW and Comparison Samples", PDF page 19. The table pages carry no
# printed page number. Rows: "RE74 subset" Treated and Control, PSID-1 and CPS-1. Values are
# transcribed as printed, so each cell keeps its own number of decimals. The table has no
# `u74` or `u75` column.
#
# Each loader mean is compared with the printed value at the printed precision. `rounds`: the
# mean rounds to the printed value. `truncates`: it matches only when cut off, not rounded.
# `differs`: neither.

# %%
DW_1999_TABLE_1 = {
  'treated': {
    'n': '185',
    'age': '25.81',
    'educ': '10.35',
    'black': '0.84',
    'hisp': '0.059',
    'nodegree': '0.71',
    'married': '0.19',
    're74': '2,096',
    're75': '1,532',
  },
  'control': {
    'n': '260',
    'age': '25.05',
    'educ': '10.09',
    'black': '0.83',
    'hisp': '0.1',
    'nodegree': '0.83',
    'married': '0.15',
    're74': '2,107',
    're75': '1,267',
  },
  'psid': {
    'n': '2,490',
    'age': '34.85',
    'educ': '12.11',
    'black': '0.25',
    'hisp': '0.032',
    'nodegree': '0.31',
    'married': '0.87',
    're74': '19,429',
    're75': '19,063',
  },
  'cps': {
    'n': '15,992',
    'age': '33.22',
    'educ': '12.02',
    'black': '0.07',
    'hisp': '0.07',
    'nodegree': '0.29',
    'married': '0.71',
    're74': '14,016',
    're75': '13,650',
  },
}


def printed_status(value: float, printed: str) -> str:
  """Compare a non-negative `value` with a table cell printed as `printed`."""
  target = Decimal(printed.replace(',', ''))
  step = Decimal(1).scaleb(target.as_tuple().exponent)
  exact = Decimal(repr(value))
  if exact.quantize(step, rounding=ROUND_HALF_UP) == target:
    return 'rounds'
  if exact.quantize(step, rounding=ROUND_DOWN) == target:
    return 'truncates'
  return 'differs'


means = covariate_means(frame).join(
  counts.select('sample', 'n'), on='sample', how='left', validate='1:1'
)
cells = []
for row in means.iter_rows(named=True):
  sample = str(row['sample'])
  for covariate, printed in DW_1999_TABLE_1[sample].items():
    value = float(row[covariate])
    cells.append(
      {
        'sample': sample,
        'covariate': covariate,
        'dw_1999': printed,
        'loader': value,
        'status': printed_status(value, printed),
      }
    )
comparison = pl.DataFrame(cells).sort('sample', 'covariate')
print(comparison)
print(comparison.group_by('status').agg(pl.len().alias('cells')).sort('status'))

# %% [markdown]
# ## Q3: zeros in RE74 and RE75, by sample
#
# Cross-check: Dehejia and Wahba, NBER Working Paper 6829 (1998), print columns headed `U74`
# and `U75` ("1 if unemployed") in Table 2 (NSW and Full CPS rows, PDF page 27) and Table 3
# (Full PSID row, PDF page 28). The printed shares are set beside the zero share and its
# complement, the share with non-zero earnings.

# %%
DW_2002_U_SHARES = pl.DataFrame(
  {
    'sample': ['treated', 'treated', 'cps', 'cps', 'psid', 'psid'],
    'col': ['re74', 're75', 're74', 're75', 're74', 're75'],
    'w6829_printed': [0.29, 0.40, 0.88, 0.89, 0.10, 0.09],
  }
)

zeros = zero_counts(frame)
print(zeros)

u_check = (
  zeros.with_columns(pl.col('sample').cast(pl.String))
  .join(DW_2002_U_SHARES, on=['sample', 'col'], how='inner', validate='1:1')
  .with_columns(pl.lit(1).sub(pl.col('share')).alias('nonzero_share'))
  .select('sample', 'col', 'w6829_printed', 'share', 'nonzero_share')
  .sort('sample', 'col')
)
print(u_check)

# %% [markdown]
# ## Q2 and Q3: zero RE75 given zero RE74, by sample
#
# Calonico and Smith (2015, p. 17) report that Dehejia and Wahba keep a man with non-zero
# "1974" earnings only if he was assigned in January to April 1976. If "1974" is months 13 to
# 24 before assignment, a man assigned later was kept only with zero earnings in a window that
# overlaps calendar 1975. The table shows, by sample and `u74`, how many men have zero RE75.

# %%
joint_zeros = (
  frame.group_by('sample', 'u74')
  .agg(
    pl.len().alias('n'),
    pl.col('u75').sum().alias('n_u75'),
    pl.col('u75').mean().alias('share_u75'),
  )
  .sort('sample', 'u74')
)
print(joint_zeros)

# %% [markdown]
# ## Q3: Social Security ceiling in CPS RE74 and RE75
#
# `ceiling_mass` gives, by sample, the column maximum, the rows at the maximum and the rows
# within $1 of it. The CPS row answers Q3. The other rows are for contrast: NSW and PSID
# earnings have no administrative cap.
#
# The ratio of the CPS maximum to the nominal Social Security taxable maximum is printed too.
# Taxable maxima, from memory and so *confirm*: $13,200 in 1974 and $14,100 in 1975. If the
# CPS maximum is the deflated cap, the ratio is the price deflator to 1982 dollars.

# %%
SS_TAXABLE_MAXIMUM = {'re74': 13200, 're75': 14100}  # nominal dollars, *confirm*

for col, nominal in SS_TAXABLE_MAXIMUM.items():
  mass = ceiling_mass(frame, col).with_columns(
    pl.col('maximum').truediv(nominal).alias('max_over_nominal_cap')
  )
  print(col)
  print(mass)

# %% [markdown]
# ## Q4: joint covariate balance within the 445 NSW men
#
# `permutation_balance`: Hotelling's T^2 on the arm mean differences of the ten BART
# covariates (spec §7.2 step 1), with its permutation p-value. `n_perm` and `seed` are fixed
# above. A per-covariate table follows: arm means, the standardized difference (difference
# over the root mean of the two arm variances) and a two-sample z (difference over its
# unequal-variance standard error). The z values are marginal and not adjusted for
# multiplicity.

# %%
nsw = frame.filter(pl.col('s').eq(1))
balance = permutation_balance(nsw, BART_COVARIATES, n_perm=N_PERM, seed=SEED)
print(f'NSW men: {nsw.height}; covariates: {", ".join(BART_COVARIATES)}')
print(balance)

treated = pl.col('a').eq(1)
control = pl.col('a').eq(0)
gaps = (
  pl.concat(
    [
      nsw.select(
        pl.lit(col).alias('covariate'),
        pl.col(col).filter(treated).mean().cast(pl.Float64).alias('treated'),
        pl.col(col).filter(control).mean().cast(pl.Float64).alias('control'),
        pl.col(col).filter(treated).var().cast(pl.Float64).alias('var_t'),
        pl.col(col).filter(control).var().cast(pl.Float64).alias('var_c'),
        treated.sum().cast(pl.Float64).alias('n_t'),
        control.sum().cast(pl.Float64).alias('n_c'),
      )
      for col in BART_COVARIATES
    ]
  )
  .with_columns(pl.col('treated').sub(pl.col('control')).alias('diff'))
  .with_columns(
    pl.col('diff')
    .truediv(pl.col('var_t').add(pl.col('var_c')).truediv(2).sqrt())
    .alias('std_diff'),
    pl.col('diff')
    .truediv(
      pl.col('var_t').truediv(pl.col('n_t')).add(pl.col('var_c').truediv(pl.col('n_c'))).sqrt()
    )
    .alias('z'),
  )
  .select('covariate', 'treated', 'control', 'diff', 'std_diff', 'z')
  .sort(pl.col('std_diff').abs(), descending=True)
)
print(gaps)
