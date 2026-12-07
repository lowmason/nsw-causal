# %% [markdown]
# # NSW design stage on real covariates, gate G3 (spec §7.2, plan Task 21)
#
# Covariates and the membership indicator S only. Every frame comes from
# `nsw_causal.nsw.load_covariates`, which never parses the outcome column of the raw files.
# This notebook calls no outcome loader and computes nothing from the 1978 outcome.
#
# - Region R (CPS-SSA-1) and the placebo region R_P are built with Lowell's c and q (memo
#   section 4), seeds 20261207 (first fit) and 20261208 (refit).
# - The arms A1, A2 and A3 take a comparison-outcome argument `y_c`, but their weights do not
#   depend on it. To get the weights without outcomes, the notebook passes a zero vector and
#   reads only `.weights` and `.info`. The arms' point estimates and standard errors are never
#   read or printed.
# - Lowell ruled that the placebo runs only after the freeze (spec §8.3 step 2). So R_P gets
#   region counts, stability and score diagnostics only: no weights, no balance statistic, and
#   no RE75 mean or contrast between groups. RE75 and `u75` are left out of every R_P table.
#
# Outputs: figures and `design_tables.md` in `reports/nsw/figures/`, and the two regions in
# `data/processed/nsw/`. Lowell reviews them at Checkpoint L5.
#
# Run: `uv run python notebooks/nsw_02_design.py` (about 8 minutes; four BART fits at 2000/2000,
# eight if the stability rule doubles them).

# %%
import time
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import beta as beta_dist

from nsw_causal.arms import a1_linear, a2_odds, a3_calibration, kish_ess, max_weight_share
from nsw_causal.basis import phi
from nsw_causal.calibrate import CalibrationError
from nsw_causal.design import CONFIG
from nsw_causal.nsw import NSW_SAMPLES, REPO_ROOT, load_covariates
from nsw_causal.trim import (
  LogisticConvergenceError,
  MembershipFit,
  Region,
  fit_membership_bart,
  fit_membership_logistic,
  logistic_region,
  region_stability,
  retained_region,
)

plt.switch_backend('Agg')

SAMPLES_USED = ('treated', 'control', 'cps')  # PSID-1's region is built in the G4-G5 plan
C = 0.9  # c for CPS-SSA-1 (Lowell, memo section 4)
Q = 0.5  # q (Lowell, memo section 4)
SEEDS = (20261207, 20261208)  # first fit, refit (spec §7.2 step 4)
NDPOST = 2000  # Lowell, Checkpoint L5 (memo, 'Design-stage revisions')
NSKIP = 2000
CHAINS = 4
MAX_CHANGED = 5  # more NSW men changing status than this doubles ndpost and nskip (L5 rule)
BORDERLINE = (0.3, 0.7)  # share of draws >= c that makes an NSW man borderline
INTERVAL = (0.05, 0.95)  # posterior interval of e_i
CALIBRATION_EDGES = (
  0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7,
  0.75, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 1.0,
)  # fmt: skip
EARNINGS = ('re74', 're75')
GROUP_COLORS = {'treated': 'tab:red', 'control': 'tab:orange', 'cps': 'tab:blue'}

FIGURES = REPO_ROOT / 'reports/nsw/figures'
PROCESSED = REPO_ROOT / 'data/processed/nsw'
FIGURES.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)

pl.Config.set_tbl_rows(-1)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_width_chars(160)

TABLES: list[str] = [
  '# Design-stage tables (plan Task 21)',
  '',
  f'Written by `notebooks/nsw_02_design.py` on {date.today().isoformat()}. Covariates and S only:',
  'no outcome was loaded. Labels follow the project convention. Counts, scores, weights and',
  'standardized differences are *estimate*s from the covariates. Seeds, c, q and sampler',
  'settings are *assumption*s (chosen settings).',
  '',
]


def fmt(value: object) -> str:
  if value is None:
    return ''
  if isinstance(value, float):
    if np.isnan(value):
      return 'nan'
    return f'{value:.4g}'
  return str(value)


def emit(title: str, body: pl.DataFrame | str, note: str | None = None) -> None:
  """Print a table or text and append it to design_tables.md."""
  print(f'\n== {title}')
  if note:
    print(note)
  print(body)
  TABLES.extend([f'## {title}', ''])
  if note:
    TABLES.extend([note, ''])
  if isinstance(body, pl.DataFrame):
    TABLES.append('| ' + ' | '.join(body.columns) + ' |')
    TABLES.append('|' + '---|' * body.width)
    for row in body.iter_rows():
      TABLES.append('| ' + ' | '.join(fmt(v) for v in row) + ' |')
  else:
    TABLES.append(body)
  TABLES.append('')


def save(fig: plt.Figure, name: str) -> None:
  fig.tight_layout()
  fig.savefig(FIGURES / name, dpi=120)
  plt.close(fig)
  print(f'saved reports/nsw/figures/{name}')


frame = load_covariates(SAMPLES_USED)
print('columns:', frame.columns)
print(frame.group_by('sample').agg(pl.len().alias('n')).sort('sample'))

# %% [markdown]
# ## Steps 1 and 2: fit, trim, refit
#
# Each region is fitted with both seeds at 2000/2000 (Lowell, L5). The stability rule counts
# only NSW men (treated and control) whose status changes between the two fits: if more than
# `MAX_CHANGED` do, `ndpost` and `nskip` are doubled once and both seeds are refitted.
# Comparison men who change status are reported beside it as information; the rule ignores
# them, because step 3 changes no estimand (spec §7.2). The first seed's fit (of the last
# round) defines the region.

# %%
RUN_LOG: list[dict] = []
SETTINGS: list[dict] = []


def build_region(name: str, covariates: tuple[str, ...]) -> tuple[MembershipFit, Region, Region]:
  ndpost, nskip = NDPOST, NSKIP
  while True:
    fits, regions = [], []
    for seed in SEEDS:
      start = time.perf_counter()
      fit = fit_membership_bart(frame, covariates, seed, ndpost=ndpost, nskip=nskip, chains=CHAINS)
      seconds = time.perf_counter() - start
      regions.append(retained_region(fit, C, Q))
      fits.append(fit)
      SETTINGS.append({'region': name, **fit.settings, 'seconds': round(seconds, 1)})
      print(f'{name}: seed {seed}, ndpost {ndpost}, nskip {nskip}: {seconds:.1f} s')
    doubled = ndpost > NDPOST
    pair = regions[0].keep.join(
      regions[1].keep.select('sample', 'row', pl.col('kept').alias('kept_b')),
      on=('sample', 'row'),
      validate='1:1',
    )
    by_sample = {
      f'changed_{group}': pair.filter(
        pl.col('sample').cast(pl.String).eq(group) & pl.col('kept').ne(pl.col('kept_b'))
      ).height
      for group in GROUP_COLORS
    }
    floors = {}
    for k, (fit, region) in enumerate(zip(fits, regions, strict=True)):
      kept_nsw = (
        fit.rows.with_columns(pl.Series('m', fit.mean))
        .join(region.keep, on=('sample', 'row'), validate='1:1')
        .filter(pl.col('sample').cast(pl.String).is_in(list(NSW_SAMPLES)) & pl.col('kept'))
      )
      floors[f'floor_seed{k + 1}'] = float(kept_nsw.get_column('m').min())
    changed_nsw = by_sample['changed_treated'] + by_sample['changed_control']
    changed_cps = by_sample['changed_cps']
    assert changed_nsw + changed_cps == region_stability(regions[0], regions[1])
    RUN_LOG.append(
      {
        'region': name,
        'ndpost': ndpost,
        'nskip': nskip,
        'changed_nsw': changed_nsw,
        'changed_treated': by_sample['changed_treated'],
        'changed_control': by_sample['changed_control'],
        'changed_cps_info': changed_cps,
        **floors,
        'doubled': doubled,
      }
    )
    print(f'{name}: {changed_nsw} NSW men and {changed_cps} CPS men change status')
    if changed_nsw <= MAX_CHANGED:
      break
    if doubled:
      print(f'{name}: {changed_nsw} NSW men still change status after doubling; flagged')
      break
    print(f'{name}: {changed_nsw} NSW men change status (> {MAX_CHANGED}); doubling')
    ndpost, nskip = 2 * ndpost, 2 * nskip
  return fits[0], regions[0], regions[1]


fit_r, region_r, region_r_refit = build_region('R', CONFIG.bart_covariates)
if CONFIG.placebo_outcome is not None:
  fit_p, region_p, region_p_refit = build_region('R_P', CONFIG.placebo_bart_covariates)
else:
  fit_p = region_p = region_p_refit = None

emit(
  'BART settings and seeds',
  pl.DataFrame(
    [{**s, 'covariates': ', '.join(s['covariates'])} for s in SETTINGS],
  ),
  note='*assumption* (chosen settings); `seconds` is the wall time of each fit (*estimate*).',
)
emit(
  'Region stability between the two seeds (rule on NSW men only)',
  pl.DataFrame(RUN_LOG),
  note=(
    f'`changed_nsw`: NSW men (treated and control) whose retained status differs between seeds '
    f'{SEEDS[0]} and {SEEDS[1]} (*estimate*). Rule (Lowell, L5): more than {MAX_CHANGED} NSW men '
    'doubles ndpost and nskip once. `changed_cps_info`: CPS men whose status differs, reported '
    'as information only; the rule does not apply to them. `floor_seed1` and `floor_seed2`: the '
    'lowest posterior-mean score among retained NSW men in each fit; CPS men below it are '
    'dropped (step 3). The region files come from the first seed of the last row for each '
    'region.'
  ),
)

# %% [markdown]
# ## Scores per man and region counts

# %%


def scored(fit: MembershipFit, region: Region) -> pl.DataFrame:
  """One row per man: covariates, posterior mean, share of draws >= c, interval, status."""
  lo, hi = np.quantile(fit.draws, INTERVAL, axis=0)
  scores = fit.rows.with_columns(
    pl.Series('score', fit.mean.astype(np.float64)),
    pl.Series('share_ge_c', np.mean(fit.draws >= C, axis=0).astype(np.float64)),
    pl.Series('lo', lo.astype(np.float64)),
    pl.Series('hi', hi.astype(np.float64)),
  )
  return (
    frame.join(scores, on=('sample', 'row'), how='inner', validate='1:1')
    .join(region.keep, on=('sample', 'row'), how='inner', validate='1:1')
    .sort('sample', 'row')
  )


def region_counts(men: pl.DataFrame) -> pl.DataFrame:
  return men.group_by('sample', 'kept', 'reason').agg(pl.len().alias('n')).sort('sample', 'kept')


men_r = scored(fit_r, region_r)
assert men_r.height == frame.height
emit('R: counts by sample and reason', region_counts(men_r), note='*estimate*')
men_p = None
if fit_p is not None:
  men_p = scored(fit_p, region_p)
  assert men_p.height == frame.height
  emit('R_P: counts by sample and reason', region_counts(men_p), note='*estimate*')

# %% [markdown]
# ## Diagnostics shared by R and R_P (spec §7.2)
#
# Histograms of posterior-mean scores by group, a profile of who was dropped, posterior
# intervals for dropped and borderline NSW men, and calibration by score bin. The R_P profile
# and listing leave out RE75 and `u75` (Lowell's placebo ruling).

# %%
PROFILE_R = ('age', 'educ', 'black', 'hisp', 'married', 'nodegree', 're74', 're75', 'u74', 'u75')
PROFILE_P = tuple(c for c in PROFILE_R if c not in ('re75', 'u75'))


def histograms(men: pl.DataFrame, tag: str) -> None:
  fig, axes = plt.subplots(1, 2, figsize=(11, 4))
  bins = np.linspace(0, 1, 51)
  upper_bins = np.linspace(0.5, 1, 26)
  for group, color in GROUP_COLORS.items():
    scores = men.filter(pl.col('sample').cast(pl.String).eq(group)).get_column('score')
    label = f'{group} (n={len(scores)})'
    axes[0].hist(scores, bins=bins, histtype='step', color=color, label=label)
    axes[1].hist(scores, bins=upper_bins, histtype='step', color=color, label=label)
  axes[0].set_yscale('log')
  axes[0].set_ylabel('men (log scale)')
  axes[1].set_xlim(0.5, 1.0)
  axes[1].set_ylabel('men')
  for ax in axes:
    ax.axvline(C, color='k', linestyle='--', linewidth=0.8)
    ax.set_xlabel('posterior-mean membership score')
  axes[0].legend()
  axes[1].set_title('upper scores')
  fig.suptitle(f'{tag}: posterior-mean BART scores by group (c = {C})')
  save(fig, f'{tag.lower()}_score_hist.png')


def profile(men: pl.DataFrame, tag: str, columns: tuple[str, ...]) -> None:
  table = (
    men.group_by('sample', 'kept')
    .agg(
      pl.len().alias('n'),
      pl.col('score').mean().alias('mean_score'),
      *[(pl.col(c).truediv(1000) if c in EARNINGS else pl.col(c)).mean().alias(c) for c in columns],
    )
    .sort('sample', 'kept')
  )
  emit(
    f'{tag}: profile of retained and dropped men (means; earnings in $1,000s)',
    table,
    note='*estimate*',
  )
  fig, ax = plt.subplots(figsize=(11, 4))
  shown = list(columns)
  rows = table.iter_rows(named=True)
  labels = []
  data = []
  for row in rows:
    labels.append(f'{row["sample"]} {"kept" if row["kept"] else "dropped"} (n={row["n"]})')
    data.append([row[c] for c in shown])
  data = np.asarray(data, dtype=np.float64)
  width = 0.8 / max(len(labels), 1)
  x = np.arange(len(shown))
  for k, label in enumerate(labels):
    ax.bar(x + k * width, data[k], width=width, label=label)
  ax.set_xticks(x + 0.4 - width / 2, shown)
  ax.set_ylabel('mean (earnings in $1,000s)')
  ax.legend(fontsize=7, ncol=2)
  ax.set_title(f'{tag}: who was dropped')
  save(fig, f'{tag.lower()}_dropped_profile.png')


def intervals(men: pl.DataFrame, tag: str, columns: tuple[str, ...]) -> None:
  nsw = men.filter(pl.col('sample').cast(pl.String).is_in(list(NSW_SAMPLES)))
  flagged = (
    nsw.filter(
      pl.col('kept').not_()
      | (pl.col('share_ge_c').ge(BORDERLINE[0]) & pl.col('share_ge_c').le(BORDERLINE[1]))
    )
    .with_columns(
      pl.when(pl.col('kept').not_())
      .then(pl.lit('dropped'))
      .otherwise(pl.lit('borderline'))
      .alias('status')
    )
    .sort('score')
  )
  emit(
    f'{tag}: dropped and borderline NSW men, posterior interval of e_i',
    flagged.select('sample', 'row', 'status', 'score', 'share_ge_c', 'lo', 'hi', *columns),
    note=(
      f'*estimate*. Borderline: share of draws >= c between {BORDERLINE[0]} and '
      f'{BORDERLINE[1]}. Interval: {INTERVAL[0]:.0%} to {INTERVAL[1]:.0%} posterior quantiles. '
      'Earnings in dollars.'
    ),
  )
  fig, ax = plt.subplots(figsize=(9, max(3, 0.18 * flagged.height + 1)))
  if flagged.height:
    y = np.arange(flagged.height)
    colors = np.where(flagged.get_column('status').eq('dropped').to_numpy(), 'tab:red', 'tab:gray')
    score = flagged.get_column('score').to_numpy()
    lo = flagged.get_column('lo').to_numpy()
    hi = flagged.get_column('hi').to_numpy()
    ax.hlines(y, lo, hi, colors=colors)
    ax.scatter(score, y, c=colors, s=12, zorder=3)
    ax.set_yticks(
      y, [f'{s} {r}' for s, r in flagged.select('sample', 'row').iter_rows()], fontsize=6
    )
  else:
    ax.text(0.5, 0.5, 'no dropped or borderline NSW men', ha='center', transform=ax.transAxes)
  ax.axvline(C, color='k', linestyle='--', linewidth=0.8)
  ax.set_xlim(0, 1)
  ax.set_xlabel(f'e_i: posterior mean and {INTERVAL[0]:.0%}-{INTERVAL[1]:.0%} interval')
  ax.set_title(f'{tag}: dropped (red) and borderline (gray) NSW men')
  save(fig, f'{tag.lower()}_nsw_intervals.png')


def calibration(men: pl.DataFrame, tag: str) -> None:
  edges = np.asarray(CALIBRATION_EDGES)
  score = men.get_column('score').to_numpy()
  is_nsw = men.get_column('s').to_numpy().astype(bool)
  index = np.clip(np.searchsorted(edges, score, side='right') - 1, 0, len(edges) - 2)
  rows = []
  for k in range(len(edges) - 1):
    inside = index == k
    n = int(inside.sum())
    hits = int(is_nsw[inside].sum())
    low, high = beta_dist.ppf([0.05, 0.95], hits + 0.5, n - hits + 0.5) if n else (np.nan, np.nan)
    # Jeffreys convention: the interval reaches 0 when no man in the bin is NSW, 1 when all are.
    low, high = (0.0 if hits == 0 else low), (1.0 if n and hits == n else high)
    rows.append(
      {
        'bin': f'[{edges[k]:g}, {edges[k + 1]:g})',
        'n': n,
        'n_nsw': hits,
        'mean_score': float(score[inside].mean()) if n else float('nan'),
        'observed_share': hits / n if n else float('nan'),
        'jeffreys_90_lo': float(low) if n else float('nan'),
        'jeffreys_90_hi': float(high) if n else float('nan'),
      }
    )
  table = pl.DataFrame(rows)
  emit(
    f'{tag}: calibration by posterior-mean score bin',
    table,
    note=(
      '*estimate*. Observed share of NSW men (both arms) in each bin, with a Jeffreys 90% '
      'interval. Upper bins are split finer because the base rate is low.'
    ),
  )
  fig, ax = plt.subplots(figsize=(6, 5))
  filled = table.filter(pl.col('n').gt(0))
  m = filled.get_column('mean_score').to_numpy()
  o = filled.get_column('observed_share').to_numpy()
  lo = filled.get_column('jeffreys_90_lo').to_numpy()
  hi = filled.get_column('jeffreys_90_hi').to_numpy()
  ax.errorbar(m, o, yerr=[o - lo, hi - o], fmt='o', markersize=4, capsize=2)
  ax.plot([0, 1], [0, 1], color='k', linewidth=0.8, linestyle=':')
  ax.axvline(C, color='k', linestyle='--', linewidth=0.8)
  ax.set_xlabel('mean posterior-mean score in bin')
  ax.set_ylabel('observed share of NSW men')
  ax.set_title(f'{tag}: calibration of BART scores')
  save(fig, f'{tag.lower()}_calibration.png')


for tag, men, columns in (('R', men_r, PROFILE_R), ('R_P', men_p, PROFILE_P)):
  if men is None:
    continue
  histograms(men, tag)
  profile(men, tag, columns)
  intervals(men, tag, columns)
  calibration(men, tag)

# %% [markdown]
# ## R only: the logistic region beside the BART region
#
# Maximum-likelihood logistic regression of S on phi (`CONFIG.phi_terms`), all 445 NSW men and
# the CPS men, with the same c. A point probability has no posterior, so q plays no role.

# %%
try:
  p_logit = fit_membership_logistic(frame, CONFIG.phi_terms)
  region_logit = logistic_region(p_logit, frame, C)
except LogisticConvergenceError as error:
  p_logit = region_logit = None
  emit('R: logistic region', f'Logistic fit failed: {error}')

if region_logit is not None:
  both = men_r.join(
    frame.select('sample', 'row')
    .with_columns(pl.Series('p_logit', p_logit))
    .join(
      region_logit.keep.select('sample', 'row', pl.col('kept').alias('kept_logit')),
      on=('sample', 'row'),
      validate='1:1',
    ),
    on=('sample', 'row'),
    validate='1:1',
  )
  floors = pl.DataFrame(
    [
      {
        'model': 'BART (posterior mean)',
        'nsw_dropped': both.filter(pl.col('s').eq(1) & pl.col('kept').not_()).height,
        'cps_dropped': both.filter(pl.col('s').eq(0) & pl.col('kept').not_()).height,
        'floor': both.filter(pl.col('s').eq(1) & pl.col('kept')).get_column('score').min(),
      },
      {
        'model': 'logistic on phi',
        'nsw_dropped': both.filter(pl.col('s').eq(1) & pl.col('kept_logit').not_()).height,
        'cps_dropped': both.filter(pl.col('s').eq(0) & pl.col('kept_logit').not_()).height,
        'floor': both.filter(pl.col('s').eq(1) & pl.col('kept_logit')).get_column('p_logit').min(),
      },
    ]
  )
  emit(
    'R: BART region beside the logistic region',
    floors,
    note=(
      '*estimate*. `floor`: the lowest score among retained NSW men; comparison men below it '
      'are dropped (spec §7.2 step 3).'
    ),
  )
  emit(
    'R: cross-tab of retained status, BART against logistic',
    both.group_by('sample', 'kept', 'kept_logit')
    .agg(pl.len().alias('n'))
    .sort('sample', 'kept', 'kept_logit'),
    note='*estimate*. `kept`: BART region; `kept_logit`: logistic region.',
  )
  differ = both.filter(pl.col('kept').ne(pl.col('kept_logit')))
  emit(
    'R: who differs between the two regions (means; earnings in $1,000s)',
    differ.with_columns(
      pl.when(pl.col('kept'))
      .then(pl.lit('BART keeps, logistic drops'))
      .otherwise(pl.lit('logistic keeps, BART drops'))
      .alias('direction')
    )
    .group_by('sample', 'direction')
    .agg(
      pl.len().alias('n'),
      pl.col('score').mean().alias('bart_score'),
      pl.col('share_ge_c').mean().alias('bart_share_ge_c'),
      pl.col('p_logit').mean().alias('p_logit'),
      *[
        (pl.col(c).truediv(1000) if c in EARNINGS else pl.col(c)).mean().alias(c) for c in PROFILE_R
      ],
    )
    .sort('sample', 'direction'),
    note=(
      '*estimate*. NSW men differ when one model puts them at or above c and the other does '
      'not. Comparison men differ when the two models give different floors or different '
      'scores near the floor.'
    ),
  )
  nsw_differ = differ.filter(pl.col('s').eq(1))
  if nsw_differ.height:
    emit(
      'R: NSW men whose status differs between the two models',
      nsw_differ.select(
        'sample', 'row', 'kept', 'kept_logit', 'score', 'share_ge_c', 'p_logit', *PROFILE_R
      ).sort('score'),
      note='*estimate*. Earnings in dollars.',
    )
  fig, ax = plt.subplots(figsize=(6.5, 6))
  for group, color in GROUP_COLORS.items():
    part = both.filter(pl.col('sample').cast(pl.String).eq(group))
    ax.scatter(part['score'], part['p_logit'], s=4, alpha=0.4, color=color, label=group)
  ax.scatter(
    differ['score'], differ['p_logit'], s=30, facecolors='none', edgecolors='k',
    label=f'status differs (n={differ.height})',
  )  # fmt: skip
  ax.axvline(C, color='k', linestyle='--', linewidth=0.8)
  ax.axhline(C, color='k', linestyle='--', linewidth=0.8)
  ax.set_xlabel('BART posterior-mean score')
  ax.set_ylabel('logistic-on-phi probability')
  ax.legend(fontsize=7)
  ax.set_title('R: BART against logistic membership scores')
  save(fig, 'r_bart_vs_logistic.png')

# %% [markdown]
# ## R only: weights of A1, A2 and A3
#
# The treated side is the retained treated arm in R and the comparison side the retained CPS
# men in R, as in `nsw_causal.simrun`. `y_c` is a zero vector: the weights do not depend on
# it, and only `.weights` and `.info` are read.

# %%
treated_r = men_r.filter(pl.col('sample').cast(pl.String).eq('treated') & pl.col('kept'))
cps_r = men_r.filter(pl.col('sample').cast(pl.String).eq('cps') & pl.col('kept'))
phi_t = phi(treated_r, CONFIG.phi_terms)
phi_c = phi(cps_r, CONFIG.phi_terms)
zeros_c = np.zeros(cps_r.height)  # placeholder: the weights do not depend on y_c

WEIGHTS: dict[str, np.ndarray] = {}
weight_rows = []
for arm, call in (
  ('A1', lambda: a1_linear(phi_t, phi_c, zeros_c)),
  ('A2', lambda: a2_odds(phi_t, phi_c, zeros_c)),
  ('A3', lambda: a3_calibration(treated_r, cps_r, zeros_c, CONFIG.phi_terms)),
):
  try:
    fit = call()
  except (LogisticConvergenceError, CalibrationError, np.linalg.LinAlgError) as error:
    weight_rows.append({'arm': arm, 'error': str(error)})
    continue
  w = fit.weights
  WEIGHTS[arm] = w
  weight_rows.append(
    {
      'arm': arm,
      'n_treated': treated_r.height,
      'n_comparison': w.size,
      'kish_ess': kish_ess(w),
      'max_weight_share': max_weight_share(w),
      'neg_share': fit.info.get('neg_share'),
      'neg_mass': fit.info.get('neg_mass'),
      'a3_dropped': (', '.join(fit.info['dropped']) or 'none') if arm == 'A3' else None,
      'error': None,
    }
  )
emit(
  'R: weights of A1, A2 and A3',
  pl.DataFrame(weight_rows),
  note=(
    '*estimate*. Kish ESS = (sum w)^2 / sum w^2. `max_weight_share`: largest |w| over sum w. '
    '`neg_share` and `neg_mass`: A1 only, share of comparison men with w < 0 and the total '
    "absolute weight on them. `a3_dropped`: A3's fallback drops, in order."
  ),
)

# Near-floor CPS men: retained status differs between the two seeds (L5 diagnostic).
flips = region_r.keep.join(
  region_r_refit.keep.select('sample', 'row', pl.col('kept').alias('kept_seed2')),
  on=('sample', 'row'),
  validate='1:1',
).filter(pl.col('sample').cast(pl.String).eq('cps') & pl.col('kept').ne(pl.col('kept_seed2')))
in_r_only = flips.filter(pl.col('kept'))  # kept in seed 1 (the region file), dropped in seed 2
in_refit_only = flips.filter(pl.col('kept').not_())  # dropped in seed 1, kept in seed 2
near_rows = []
if 'A2' in WEIGHTS:
  flagged_r = cps_r.select('sample', 'row').with_columns(
    pl.Series('w', WEIGHTS['A2']),
    pl.struct('sample', 'row')
    .is_in(in_r_only.select(pl.struct('sample', 'row')).to_series())
    .alias('flip'),
  )
  near_rows.append(
    {
      'group': 'CPS men in R (seed 1) dropped in seed 2',
      'n': in_r_only.height,
      'a2_weight_share': float(flagged_r.filter(pl.col('flip')).get_column('w').sum()),
    }
  )
  refit_keep = region_r_refit.keep.filter(pl.col('kept'))
  cps_refit = (
    men_r.drop('kept', 'reason')
    .join(refit_keep.select('sample', 'row'), on=('sample', 'row'), validate='1:1')
    .filter(pl.col('sample').cast(pl.String).eq('cps'))
  )
  treated_refit = (
    men_r.drop('kept', 'reason')
    .join(refit_keep.select('sample', 'row'), on=('sample', 'row'), validate='1:1')
    .filter(pl.col('sample').cast(pl.String).eq('treated'))
  )
  try:
    w_refit = a2_odds(
      phi(treated_refit, CONFIG.phi_terms),
      phi(cps_refit, CONFIG.phi_terms),
      np.zeros(cps_refit.height),  # placeholder: the weights do not depend on y_c
    ).weights
    flip_refit = (
      cps_refit.select(pl.struct('sample', 'row'))
      .to_series()
      .is_in(in_refit_only.select(pl.struct('sample', 'row')).to_series())
      .to_numpy()
    )
    share_refit = float(w_refit[flip_refit].sum())
  except LogisticConvergenceError as error:
    share_refit = float('nan')
    print(f'A2 on the seed-2 region failed: {error}')
  near_rows.append(
    {
      'group': 'CPS men dropped in seed 1 but kept in seed 2 (A2 refit on seed-2 region)',
      'n': in_refit_only.height,
      'a2_weight_share': share_refit,
    }
  )
emit(
  'R: A2 weight carried by near-floor CPS men (status differs between seeds)',
  pl.DataFrame(near_rows),
  note=(
    '*estimate*. `a2_weight_share`: their share of total A2 weight. The first row uses the A2 '
    'weights on R (seed 1, the region file). The second row has no weight on R, so it uses A2 '
    'weights refitted on the seed-2 region, with the seed-2 retained treated and CPS men.'
  ),
)

fig, ax = plt.subplots(figsize=(6.5, 5))
for arm, w in WEIGHTS.items():
  ordered = np.sort(np.abs(w))[::-1]
  ax.plot(np.arange(1, w.size + 1) / w.size, np.cumsum(ordered) / ordered.sum(), label=arm)
ax.set_xscale('log')
ax.set_xlabel('share of comparison men, largest |w| first (log scale)')
ax.set_ylabel('cumulative share of total |w|')
ax.legend()
ax.set_title('R: concentration of weights on CPS men')
save(fig, 'r_weight_concentration.png')

# %% [markdown]
# ## R only: standardized differences on phi and off it
#
# Standardized difference = (treated mean - weighted comparison mean) divided by
# sqrt((var_treated + var_comparison) / 2), with unweighted variances among the men in R.
# A0 is the unweighted comparison mean. Balance on phi is exact for A1 and A3 by construction
# (except for terms A3 dropped), so it shows nothing there; the off-phi rows are the check.
# Off phi: pairwise interactions of basis terms, and indicators for terciles of RE74 and RE75
# with cut points from the CPS men in R. Earnings are in $1,000s.

# %%
INTERACTIONS = (
  ('age', 'educ'),
  ('age', 're74'),
  ('educ', 're75'),
  ('black', 're74'),
  ('black', 'u75'),
  ('hisp', 'u74'),
  ('married', 'u75'),
  ('nodegree', 'u74'),
  ('re74', 're75'),
)


def scaled(column: str) -> pl.Expr:
  expr = pl.col(column).cast(pl.Float64)
  return expr.truediv(1000) if column in EARNINGS else expr


tercile_notes = []
tercile_exprs = []
for column in EARNINGS:
  cps_values = cps_r.select(scaled(column)).to_series()
  q1, q2 = (float(cps_values.quantile(p, interpolation='linear')) for p in (1 / 3, 2 / 3))
  tercile_notes.append(f'{column}: cut points {q1:.4g} and {q2:.4g} ($1,000s, *estimate*)')
  if q1 == 0.0:
    tercile_notes.append(
      f'{column}: the first cut point is 0, so {column}_t1 equals u{column[2:]} and repeats a '
      'basis term'
    )
  if q1 == q2:
    tercile_notes.append(f'{column}: cut points tie, so the middle tercile is empty (degenerate)')
  tercile_exprs.extend(
    [
      scaled(column).le(q1).cast(pl.Float64).alias(f'{column}_t1'),
      (scaled(column).gt(q1) & scaled(column).le(q2)).cast(pl.Float64).alias(f'{column}_t2'),
      scaled(column).gt(q2).cast(pl.Float64).alias(f'{column}_t3'),
    ]
  )

off_exprs = [scaled(a).mul(scaled(b)).alias(f'{a}*{b}') for a, b in INTERACTIONS] + tercile_exprs
off_t = treated_r.select(off_exprs)
off_c = cps_r.select(off_exprs)
on_t = phi_t[:, 1:]
on_c = phi_c[:, 1:]


def std_diffs(x_t: np.ndarray, x_c: np.ndarray, names: list[str], where: str) -> list[dict]:
  arms = {'A0': np.full(x_c.shape[0], 1 / x_c.shape[0]), **WEIGHTS}
  rows = []
  for j, name in enumerate(names):
    sd = np.sqrt((x_t[:, j].var(ddof=1) + x_c[:, j].var(ddof=1)) / 2)
    row = {'term': name, 'where': where, 'treated_mean': float(x_t[:, j].mean())}
    for arm, w in arms.items():
      diff = x_t[:, j].mean() - w @ x_c[:, j]
      row[arm] = float(diff / sd) if sd > 0 else float('nan')
    rows.append(row)
  return rows


balance = pl.DataFrame(
  std_diffs(on_t, on_c, list(CONFIG.phi_terms), 'phi')
  + std_diffs(off_t.to_numpy(), off_c.to_numpy(), off_t.columns, 'off phi')
)
emit(
  'R: standardized differences, treated against weighted CPS men',
  balance,
  note=(
    '*estimate*. Columns A0 to A3 hold standardized differences; nan marks a term with zero '
    'variance in R. ' + '; '.join(tercile_notes) + '.'
  ),
)

fig, ax = plt.subplots(figsize=(7, 0.28 * balance.height + 1.5))
y = np.arange(balance.height)[::-1]
for arm, marker in zip(('A0', *WEIGHTS), ('o', 's', '^', 'D'), strict=False):
  ax.scatter(balance.get_column(arm), y, marker=marker, s=18, label=arm)
ax.set_yticks(y, [f'{t} ({w})' for t, w in balance.select('term', 'where').iter_rows()], fontsize=7)
ax.axvline(0, color='k', linewidth=0.8)
for edge in (-0.1, 0.1):
  ax.axvline(edge, color='gray', linewidth=0.6, linestyle=':')
ax.set_xlabel('standardized difference (treated - weighted CPS)')
ax.legend(fontsize=7)
ax.set_title('R: balance on phi and off it')
save(fig, 'r_std_diffs.png')

# %% [markdown]
# ## D-3: which comparison men resemble the treated? (Lowell chose N25 at L5)
#
# `a5.predictive_check` and `a5.switch_to_two_part` need the comparison men who resemble the
# treated (`phi_c_near`); the caller chooses them. Candidates below use covariates and BART
# scores only. Score cut points come from all retained NSW men (both arms), so the choice stays
# blind to arm labels, as R is (D2). No check is applied here: both need outcomes.
# Lowell chose N25 at Checkpoint L5 (2026-12-06); the table keeps all three candidates.

# %%
nsw_scores = men_r.filter(pl.col('s').eq(1) & pl.col('kept')).get_column('score')
p25 = float(nsw_scores.quantile(0.25, interpolation='linear'))
p50 = float(nsw_scores.quantile(0.5, interpolation='linear'))
cps_scores = cps_r.get_column('score').to_numpy()
candidates = [
  {
    'candidate': 'N25',
    'definition': 'CPS men in R with score >= 25th percentile of retained NSW scores',
    'cut': p25,
    'n': int((cps_scores >= p25).sum()),
  },
  {
    'candidate': 'N50',
    'definition': 'CPS men in R with score >= median of retained NSW scores',
    'cut': p50,
    'n': int((cps_scores >= p50).sum()),
  },
]
if 'A2' in WEIGHTS:
  w2 = WEIGHTS['A2']
  order = np.argsort(-w2)
  k90 = int(np.searchsorted(np.cumsum(w2[order]), 0.9) + 1)
  candidates.append(
    {
      'candidate': 'W90',
      'definition': 'fewest CPS men in R that carry 90% of the A2 weight',
      'cut': float(w2[order][k90 - 1]),
      'n': k90,
    }
  )
emit(
  'D-3 candidates for the near-treated comparison men',
  pl.DataFrame(candidates),
  note=(
    f'*estimate*. Out of {cps_r.height} CPS men in R. `cut`: the score cut point (N25, N50) or '
    'the smallest A2 weight included (W90). Lowell chose N25 at L5; no check is applied here.'
  ),
)

n25 = candidates[0]['n']
emit(
  'D-3 decision (Lowell, Checkpoint L5, 2026-12-06)',
  f'Decided: N25 ({n25} CPS men in R, *estimate*). `a5.predictive_check` and '
  '`a5.switch_to_two_part` use this set (memo, "Design-stage revisions"). Claude proposed it '
  'because it is defined by the BART scores of R, blind to arm labels, and keeps enough men to '
  'estimate a share of zeros.',
)

# %% [markdown]
# ## Save the regions and the tables

# %%
region_r.keep.sort('sample', 'row').write_parquet(PROCESSED / 'region_cps.parquet')
print('saved data/processed/nsw/region_cps.parquet')
if region_p is not None:
  region_p.keep.sort('sample', 'row').write_parquet(PROCESSED / 'region_placebo_cps.parquet')
  print('saved data/processed/nsw/region_placebo_cps.parquet')

(FIGURES / 'design_tables.md').write_text('\n'.join(TABLES))
print('saved reports/nsw/figures/design_tables.md')
