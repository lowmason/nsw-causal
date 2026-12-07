# %% [markdown]
# # Arm A5 on R, gate G4 (spec §8.3 step 3)
#
# A5 is posterior standardization in NumPyro (spec §7.4; freeze §3). It is never inside the
# stratified bootstrap (freeze §3.2), and it never gets a verdict (spec §8.2).
#
# Order of the cells:
#
# 1. Checks that need no outcome: `jax_enable_x64` is off (bartz refuses it), the raw-file
#    digests, and region R through `load_region` and its freeze §5.4 digest.
# 2. N25, rebuilt by freeze §3.5 steps 1 to 5: BART on covariates only, seed 20261207,
#    2000/2000, 4 chains. The rebuilt region is written to a temporary file in the plan
#    workspace (never over `region_cps.parquet`). The run stops before any outcome load unless
#    that file's SHA-256 is the freeze §5.4 digest and N25 has 142 men.
# 3. The one outcome load: `outcomes_thousands(('treated', 'cps'), 'G4 step 3 A5')`. The
#    notebook checks `reports/nsw/ACCESS_LOG.md` at once: one new row, `granted`, with these
#    samples and this purpose, and no row naming the controls. The controls' outcomes are never
#    requested.
# 4. The Normal baseline fit, the predictive check and the switch rule on N25, then the selected
#    model's control mean and ATT, with the seeds of freeze §6.2.
#
# No file other than the temporary region is written before the log check and the fits have
# passed. Estimators work in $1,000s. The report prints dollars.
#
# Outputs: `reports/nsw/results/a5.md` and `data/processed/nsw/near_treated_cps.parquet`.
#
# Run: `uv run python notebooks/nsw_05_a5.py` (BART about 2 minutes, NUTS several minutes).

# %%
import hashlib
import subprocess
import sys
import time
from datetime import date
from importlib.metadata import version

import jax
import numpy as np
import polars as pl

from nsw_causal.a5 import (
  A5_SWITCH_RULE,
  a5_att,
  a5_control_mean,
  fit_a5,
  predictive_check,
  switch_to_two_part,
  two_part_priors,
)
from nsw_causal.basis import phi
from nsw_causal.design import A5_PRIORS, CONFIG
from nsw_causal.nsw import (
  ACCESS_LOG,
  FILES,
  NSW_SAMPLES,
  RAW_DIR,
  REPO_ROOT,
  SAMPLES,
  load_covariates,
)
from nsw_causal.realdata import (
  EARNINGS_SCALE,
  REGION_DIGESTS,
  bootstrap_groups,
  load_region,
  near_treated,
  outcome_vector,
  outcomes_thousands,
  retained_frame,
)
from nsw_causal.trim import fit_membership_bart, retained_region

COVARIATE_SAMPLES = ('treated', 'control', 'cps')
REGION_FILE = 'region_cps.parquet'
A5_LOAD = (('treated', 'cps'), 'G4 step 3 A5')
EXPECTED_SIZES = {'treated': 154, 'control': 204, 'comparison': 3979}  # freeze §5.3, R
N25_EXPECTED = 142  # freeze §3.5
N25_QUANTILE = 0.25  # freeze §3.5
BART_SEED = 20261207  # freeze §3.5 step 2, §5.1
BART_NDPOST = 2000
BART_NSKIP = 2000
BART_CHAINS = 4
C = 0.9  # freeze §3.5 step 3, §5.2
Q = 0.5
NUM_WARMUP = 1000  # freeze §3.2
NUM_SAMPLES = 1000
NUM_CHAINS = 4
SEED_FIT = 20261210  # freeze §6.2
SEED_CM = 20261211
SEED_CHECK = 20261212
SEED_FIT_TWO_PART = 20261213
SEED_CM_TWO_PART = 20261214
LEVELS = (0.90, 0.95)
COMMAND = 'uv run python notebooks/nsw_05_a5.py'

RESULTS = REPO_ROOT / 'reports/nsw/results'
PROCESSED = REPO_ROOT / 'data/processed/nsw'
N25_PATH = PROCESSED / 'near_treated_cps.parquet'
# The rebuilt region goes to the plan workspace, which git ignores. Never over the frozen file.
TEMP_REGION = REPO_ROOT / '.sdd/2-nsw-benchmark-spec/region_cps_rebuild.parquet'
assert TEMP_REGION.resolve() != (PROCESSED / REGION_FILE).resolve()

log_path = REPO_ROOT / ACCESS_LOG
log_before = log_path.read_bytes()
log_lines_before = log_before.decode().splitlines()
granted_before = sum('granted' in line for line in log_lines_before)

pl.Config.set_tbl_rows(-1)
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_width_chars(160)


def head_sha() -> str:
  done = subprocess.run(
    ['git', '-C', str(REPO_ROOT), 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True
  )
  return done.stdout.strip() if done.returncode == 0 else 'unknown'


def fmt(value: object) -> str:
  if value is None:
    return ''
  if isinstance(value, float):
    return 'nan' if np.isnan(value) else f'{value:.6g}'
  return str(value)


def md_table(body: pl.DataFrame) -> list[str]:
  lines = ['| ' + ' | '.join(body.columns) + ' |', '|' + '---|' * body.width]
  lines.extend('| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in body.iter_rows())
  return lines


REPORT: list[str] = []


def emit(title: str, body: pl.DataFrame | str, note: str | None = None) -> None:
  """Print a table or text and append it to the report, held in memory until the end."""
  print(f'\n== {title}')
  if note:
    print(note)
  print(body)
  REPORT.extend([f'## {title}', ''])
  if note:
    REPORT.extend([note, ''])
  REPORT.extend(md_table(body) if isinstance(body, pl.DataFrame) else [body])
  REPORT.append('')


def check_new_log_rows() -> list[str]:
  """The one row this notebook may add: `granted`, with the exact samples and purpose."""
  log_after = log_path.read_bytes()
  assert log_after.startswith(log_before), 'ACCESS_LOG.md: an existing row changed'
  new_lines = log_after.decode().splitlines()[len(log_lines_before) :]
  assert len(new_lines) == 1, f'expected 1 new ACCESS_LOG row, found {len(new_lines)}'
  samples, purpose = A5_LOAD
  cells = [cell.strip() for cell in new_lines[0].strip().strip('|').split('|')]
  assert cells[1] == ', '.join(samples), cells
  assert cells[2] == purpose, cells
  assert cells[3] == 'granted', cells
  assert 'control' not in new_lines[0].lower(), new_lines[0]
  return new_lines


def sha256_file(path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


# %% [markdown]
# ## Checks that need no outcome
#
# bartz refuses to run with `jax_enable_x64` on, and no module turns it on (`a5.py`, `trim.py`).
# The raw-file digests are checked against `data/raw/nsw/SHA256SUMS`. The control file is hashed
# but its rows are not read. `load_region` raises `RegionDigestError` if R differs from its
# freeze §5.4 digest.

# %%
assert not jax.config.jax_enable_x64, 'jax_enable_x64 is on; bartz refuses to run'

sums = {
  name: digest
  for digest, name in (
    line.split() for line in (REPO_ROOT / RAW_DIR / 'SHA256SUMS').read_text().splitlines()
  )
}
raw_digests = {}
for sample in SAMPLES:
  name = FILES[sample]
  actual = sha256_file(REPO_ROOT / RAW_DIR / name)
  assert actual == sums[name], f'{name}: SHA-256 {actual} is not the recorded {sums[name]}'
  raw_digests[name] = actual

covariates = load_covariates(COVARIATE_SAMPLES)
frame = retained_frame(
  covariates, load_region(PROCESSED / REGION_FILE, REGION_DIGESTS[REGION_FILE])
)
groups = bootstrap_groups(frame)
sizes = {key: int(groups[key].size) for key in groups}
print('retained men in R:', sizes)
assert sizes == EXPECTED_SIZES, sizes

# %% [markdown]
# ## N25, rebuilt by freeze §3.5 (hard stop before any outcome load)
#
# The region files hold no scores, so N25 is rebuilt from covariates only, as
# `notebooks/nsw_02_design.py` did. The rebuilt region is accepted only if its bytes have the
# freeze §5.4 digest of `region_cps.parquet` and N25 has 142 men. Otherwise the run stops here:
# no outcome is loaded and no output is written.

# %%
start = time.perf_counter()
membership = fit_membership_bart(
  covariates,
  CONFIG.bart_covariates,
  BART_SEED,
  ndpost=BART_NDPOST,
  nskip=BART_NSKIP,
  chains=BART_CHAINS,
)
seconds_bart = time.perf_counter() - start
print(f'BART fit in {seconds_bart:.1f} s')
region = retained_region(membership, C, Q)
TEMP_REGION.parent.mkdir(parents=True, exist_ok=True)
region.keep.sort('sample', 'row').write_parquet(TEMP_REGION)
rebuilt_digest = sha256_file(TEMP_REGION)
n25 = near_treated(membership, region, 'cps', quantile=N25_QUANTILE)

scores = (
  membership.rows.with_columns(pl.Series('score', membership.mean))
  .join(region.keep.select('sample', 'row', 'kept'), on=('sample', 'row'), validate='1:1')
  .filter(pl.col('kept'))
)
nsw_scores = scores.filter(pl.col('sample').cast(pl.String).is_in(list(NSW_SAMPLES)))
n25_cut = float(nsw_scores.get_column('score').quantile(N25_QUANTILE, interpolation='linear'))
print(f'rebuilt region SHA-256 {rebuilt_digest}; N25 has {n25.height} men, cut {n25_cut:.4f}')
if rebuilt_digest != REGION_DIGESTS[REGION_FILE] or n25.height != N25_EXPECTED:
  sys.exit(
    f'BLOCKED: the rebuilt region has SHA-256 {rebuilt_digest} (freeze §5.4 pins '
    f'{REGION_DIGESTS[REGION_FILE]}) and N25 has {n25.height} men (freeze §3.5: {N25_EXPECTED}). '
    'No outcome was loaded and no output was written.'
  )

# Positions of the N25 men in the retained frame. All are retained comparison men.
near = (
  frame.select('sample', 'row', 'group')
  .with_row_index('position')
  .join(n25.with_columns(pl.col('row').cast(pl.UInt32)), on=('sample', 'row'), how='inner')
  .sort('position')
)
assert near.height == N25_EXPECTED, near.height
assert near.get_column('group').cast(pl.String).eq('comparison').all()
near_positions = near.get_column('position').to_numpy().astype(np.int64)

# %% [markdown]
# ## The outcome load, then the log check
#
# `y` comes from the treated and CPS outcomes only. `outcome_vector` gives NaN at the control
# positions, and the notebook asserts that they are NaN.

# %%
outcomes = outcomes_thousands(*A5_LOAD)
new_log_rows = check_new_log_rows()
print('ACCESS_LOG rows added:', len(new_log_rows))
assert set(outcomes.get_column('sample').cast(pl.String).unique()) == {'treated', 'cps'}
y = outcome_vector(frame, outcomes)
del outcomes
t, k = groups['treated'], groups['comparison']
assert np.isnan(y[groups['control']]).all(), 'a control outcome is present in y'
assert np.isfinite(y[t]).all() and np.isfinite(y[k]).all()

basis = phi(frame, CONFIG.phi_terms)
phi_t, phi_c = basis[t], basis[k]
y_t, y_c = y[t], y[k]
phi_near, y_near = basis[near_positions], y[near_positions]
assert np.all(y_c >= 0.0) and np.all(y_t >= 0.0)

# %% [markdown]
# ## The Normal baseline, its predictive check and the switch rule on N25
#
# Freeze §3.1 priors (`A5_PRIORS`), freeze §3.2 sampler settings, seed 20261210. The check and
# the switch share seed 20261212, so they use the same replicates. The fit is on the raw basis
# and the check uses `coef` on N25's raw basis (`a5.py`, module docstring).

# %%
start = time.perf_counter()
fit_normal = fit_a5(
  phi_t,
  phi_c,
  y_c,
  A5_PRIORS,
  seed=SEED_FIT,
  num_warmup=NUM_WARMUP,
  num_samples=NUM_SAMPLES,
  num_chains=NUM_CHAINS,
)
seconds_normal = time.perf_counter() - start
print(f'Normal fit in {seconds_normal:.1f} s:', fit_normal.diagnostics)
check = predictive_check(fit_normal, phi_near, y_near, seed=SEED_CHECK)
switch = switch_to_two_part(fit_normal, phi_near, y_near, seed=SEED_CHECK)
print('predictive check:', check)
print('switch:', switch)
assert switch.n_near == N25_EXPECTED
assert np.isclose(switch.predicted_share_zero, check['predicted_share_zero'], atol=1e-12)

fits = {'linear': (fit_normal, SEED_FIT, seconds_normal)}
if switch.switch:
  start = time.perf_counter()
  fit_selected = fit_a5(
    phi_t,
    phi_c,
    y_c,
    A5_PRIORS,
    seed=SEED_FIT_TWO_PART,
    num_warmup=NUM_WARMUP,
    num_samples=NUM_SAMPLES,
    num_chains=NUM_CHAINS,
    model='two_part',
  )
  seconds_two_part = time.perf_counter() - start
  fits['two_part'] = (fit_selected, SEED_FIT_TWO_PART, seconds_two_part)
  print(f'two-part fit in {seconds_two_part:.1f} s:', fit_selected.diagnostics)
  seed_cm = SEED_CM_TWO_PART
else:
  fit_selected = fit_normal
  seed_cm = SEED_CM

# %% [markdown]
# ## Control mean and ATT of the selected model
#
# `a5_control_mean` and `a5_att` take the same seed, so each posterior draw uses one set of
# Dirichlet weights over the treated men for both. The notebook checks the identity
# ATT = weighted treated mean - control mean, draw by draw.

# %%
n_t = int(t.size)
cm_draws = a5_control_mean(fit_selected, n_t, seed_cm)
att_draws = a5_att(fit_selected, y_t, seed_cm)
weights = np.random.default_rng(seed_cm).dirichlet(np.ones(n_t), size=cm_draws.size)
np.testing.assert_allclose(att_draws, weights @ y_t - cm_draws, rtol=0, atol=1e-9)


def summarize(name: str, draws: np.ndarray) -> dict:
  dollars = np.asarray(draws, dtype=np.float64) * EARNINGS_SCALE
  row = {
    'quantity': name,
    'mean': float(dollars.mean()),
    'median': float(np.median(dollars)),
    'sd': float(dollars.std(ddof=1)),
  }
  for level in LEVELS:
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(dollars, [tail, 1.0 - tail])
    pct = round(level * 100)
    row |= {f'lo{pct}': float(lo), f'hi{pct}': float(hi)}
  return row


results = pl.DataFrame(
  [
    summarize('ATT', att_draws),
    summarize('control mean, E[Y(0) given S = 1]', cm_draws),
    summarize('Dirichlet-weighted treated mean', weights @ y_t),
  ]
)
print(results)

# %% [markdown]
# ## Report

# %%
sha = head_sha()
packages = ', '.join(
  f'{p} {version(p)}' for p in ('numpyro', 'jax', 'arviz', 'bartz', 'numpy', 'polars', 'scipy')
)
digest_text = '; '.join(f'`{name}` `{digest}`' for name, digest in raw_digests.items())
model_name = {'linear': 'Normal baseline', 'two_part': 'two-part model'}
selected = fit_selected.model
tp = two_part_priors(A5_PRIORS)

REPORT.extend(
  [
    '# Arm A5 on R (spec §8.3 step 3): no verdict',
    '',
    f'Written by `notebooks/nsw_05_a5.py` on {date.today().isoformat()}. A5 is posterior '
    'standardization in NumPyro (spec §7.4; freeze §3). The outcome is RE78 for the treated men '
    "and the CPS-SSA-1 men in region R. The experimental controls' outcomes were not loaded. "
    'A5 is never inside the stratified bootstrap (freeze §3.2). Its posterior interval is not on '
    'the same footing as the shared bootstrap, so A5 gets **no verdict** (spec §8.2). No '
    'benchmark exists yet, so this file holds no bias and no comparison with the experiment.',
    '',
    f'- Command: `{COMMAND}`, run from the head `{sha}` (the notebook and these results are '
    'committed on top of it).',
    f'- Outcome load: `{", ".join(A5_LOAD[0])}`, purpose `{A5_LOAD[1]}`. The loader added one '
    '`granted` row to `reports/nsw/ACCESS_LOG.md`, and no row names the controls. The notebook '
    'checked the row before it wrote any output.',
    f'- Region: `{REGION_FILE}`, SHA-256 `{REGION_DIGESTS[REGION_FILE]}` (freeze §5.4). Retained '
    f'men: {sizes["treated"]} treated, {sizes["comparison"]:,} CPS men. The '
    f'{sizes["control"]} retained controls take no part in A5.',
    f'- Seeds (freeze §6.2): Normal fit {SEED_FIT}, predictive check and switch {SEED_CHECK}, '
    f'two-part fit {SEED_FIT_TWO_PART} (only if the switch fires), control mean and ATT '
    f'{seed_cm}. BART for N25: seed {BART_SEED}. All seeds are *assumption*s.',
    f'- Sampler (freeze §3.2): NUTS, {NUM_WARMUP} warmup and {NUM_SAMPLES} samples in each of '
    f'{NUM_CHAINS} chains, run one after another (*assumption*).',
    f'- Packages: {packages}.',
    '- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS`): ' + digest_text + '.',
    '- Run time: '
    + ', '.join(
      [f'{seconds_bart:.0f} s for BART']
      + [f'{secs:.0f} s for the {model_name[m]}' for m, (_, _, secs) in fits.items()]
    )
    + '.',
    "- Post-freeze change: `a5_att` was added in step 3 to apply freeze §3.2's interval to the "
    'ATT (`reports/nsw/DEVIATIONS.md`, row of 2026-12-07). No frozen value changed.',
    '',
    'Labels: the ATT and its intervals are *exploratory*, because they depend on the '
    'post-freeze change `a5_att` (Lowell, L7, 2026-12-07). The control mean, its intervals, '
    'the diagnostics and the check values are *estimate*s. The digests are *closed form*. '
    'Priors, seeds, sampler settings and the switch level are *assumption*s.',
    '',
  ]
)

emit(
  'Result: ATT and control mean of the selected model (dollars of RE78), no verdict',
  results,
  note=(
    '*exploratory* for the ATT and its intervals (Lowell, L7), *estimate* for the other rows, '
    f'1982 dollars, from the {model_name[selected]} ({selected}), '
    f'{cm_draws.size:,} posterior draws. `mean` and `median` are the posterior mean and median; '
    'the posterior mean is the point estimate. `lo90`/`hi90` and `lo95`/`hi95` are the central '
    '90% and 95% posterior intervals (equal-tailed quantiles). Each posterior draw carries its '
    'own Dirichlet(1, ..., 1) weights over the treated men (the Bayesian bootstrap). The ATT '
    'draw is the weighted treated mean of RE78 minus the weighted mean of E[Y(0) | X] over the '
    'treated men, with the same weights (`a5_att`, `a5_control_mean`, one seed). The last row is '
    'shown so that the first two can be checked: ATT = weighted treated mean - control mean, per '
    'draw. **No verdict** (spec §8.2).'
  ),
)

diag_rows = [
  {
    'model': model_name[m],
    'seed': seed,
    'max_rhat': f.diagnostics['max_rhat'],
    'min_bulk_ess': f.diagnostics['min_bulk_ess'],
    'n_divergences': f.diagnostics['n_divergences'],
    'selected': m == selected,
  }
  for m, (f, seed, _) in fits.items()
]
emit(
  'Sampler diagnostics',
  pl.DataFrame(diag_rows),
  note=(
    '*estimate*. Over the model parameters (Normal: `intercept`, `beta`, `sigma`; two-part: '
    '`logit_intercept`, `logit_beta`, `amount_intercept`, `amount_beta`, `amount_sigma`), with '
    'ArviZ 1.x `rhat` and bulk `ess`. `n_divergences` counts divergent transitions after warmup '
    'over all chains. These check the computation. They are not evidence about identification '
    '(spec §4).'
  ),
)

emit(
  'Predictive check of the Normal baseline on N25',
  pl.DataFrame(
    {
      'statistic': ['share of zeros', '90th percentile (dollars)', '99th percentile (dollars)'],
      'observed': [
        check['observed_share_zero'],
        check['observed_q90'] * EARNINGS_SCALE,
        check['observed_q99'] * EARNINGS_SCALE,
      ],
      'predicted': [
        check['predicted_share_zero'],
        check['predicted_q90'] * EARNINGS_SCALE,
        check['predicted_q99'] * EARNINGS_SCALE,
      ],
    }
  ),
  note=(
    f'*estimate*. `a5.predictive_check`, seed {SEED_CHECK}, on the {N25_EXPECTED} N25 men. The '
    'Normal model puts no mass on exact zeros, so its predicted share is the share of '
    'replicated outcomes at or below zero, averaged over draws. Predicted percentiles are '
    'averaged over draws. A check of fit among the comparison men who resemble the treated, '
    'not evidence about identification (spec §4).'
  ),
)

emit(
  'Switch rule (freeze §3.3)',
  pl.DataFrame(
    {
      'item': [
        'statistic',
        'level',
        'observed share of zeros',
        'interval low',
        'interval high',
        'predicted share (mean of draws)',
        'N25 men',
        'posterior draws',
        'seed',
        'switch fired',
        'selected model',
      ],
      'value': [
        A5_SWITCH_RULE.statistic,
        fmt(switch.level),
        fmt(switch.observed_share_zero),
        fmt(switch.interval[0]),
        fmt(switch.interval[1]),
        fmt(switch.predicted_share_zero),
        str(switch.n_near),
        str(switch.n_draws),
        str(switch.seed),
        'yes' if switch.switch else 'no',
        model_name[selected],
      ],
    }
  ),
  note=(
    '*estimate* for the shares and the interval; the rule and its level are *assumption*s '
    '(Lowell, L2). The rule switches to the two-part model when the observed share falls '
    'outside the central 90% interval of the per-draw replicated shares (the bounds belong to '
    'the interval).'
  ),
)

emit(
  'N25: the near-treated comparison men (freeze §3.5)',
  pl.DataFrame(
    {
      'item': [
        'rebuilt region SHA-256',
        'freeze §5.4 digest',
        'match',
        'N25 men',
        'cut (25th percentile of retained NSW scores, linear)',
        'BART',
      ],
      'value': [
        rebuilt_digest,
        REGION_DIGESTS[REGION_FILE],
        'yes' if rebuilt_digest == REGION_DIGESTS[REGION_FILE] else 'no',
        str(n25.height),
        f'{n25_cut:.4f}',
        f'bartz pbart, seed {BART_SEED}, ndpost {BART_NDPOST}, nskip {BART_NSKIP}, '
        f'{BART_CHAINS} chains, covariates {", ".join(CONFIG.bart_covariates)}',
      ],
    }
  ),
  note=(
    '*closed form* for the digests; *estimate* for the count and the cut (freeze §3.5: 142 men, '
    'cut 0.3007). N25 is saved as `data/processed/nsw/near_treated_cps.parquet` (`sample`, '
    '`row`). The rebuilt region file stayed in the git-ignored plan workspace.'
  ),
)

REPORT.extend(
  [
    '## Bayesian reporting (spec §4)',
    '',
    'Spec §4 asks A5 to list its causal assumptions, likelihood, prior and estimand separately, '
    'and to say which conclusions the data inform and which rest on assumptions or the prior.',
    '',
    '### Causal assumptions (*assumption*)',
    '',
    "1. No unmeasured confounding on R: given the covariates in phi, the CPS men's untreated "
    "earnings in 1978 have the same mean as the treated men's would have had without the "
    'program, E[Y(0) | X, treated] = E[Y | X, CPS].',
    '2. Overlap: every retained treated man has CPS men like him. Region R (freeze §5) is built '
    'for this. A5 standardizes only over the retained treated men.',
    "3. Consistency and no interference: a man's observed earnings are his potential earnings "
    'under the arm he was in.',
    "4. The outcome model's mean structure, A1's phi (spec §7.2), is close enough to "
    "E[Y | X, CPS] over the treated men's covariates.",
    '',
    '### Likelihood',
    '',
    f'- Normal baseline (`a5_linear_model`): for each of the {sizes["comparison"]:,} retained '
    'CPS men, Y ~ Normal(phi @ coef, sigma), Y in $1,000s, phi of '
    f'`{", ".join(CONFIG.phi_terms)}` with an intercept. The model centers and scales the basis '
    "columns by the CPS men's means and SDs.",
    '- Two-part model (`a5_two_part_model`, used only if the switch fires): P(Y > 0 | X) = '
    'expit(phi @ logit_coef), and log Y | Y > 0 ~ Normal(phi @ amount_coef, amount_sigma).',
    f'- The selected model for the result is the **{model_name[selected]}**.',
    '',
    '### Prior (*assumption*)',
    '',
    f'- Normal baseline (freeze §3.1, P1b): intercept Normal({A5_PRIORS.intercept_loc}, '
    f"{A5_PRIORS.intercept_scale}) at the CPS men's mean of phi; each coefficient Normal(0, "
    f'{A5_PRIORS.beta_scale}) per SD of its basis term; sigma HalfNormal({A5_PRIORS.sigma_scale}). '
    'All in $1,000s.',
    f'- Two-part model (freeze §3.4): logit intercept Normal({tp.logit_intercept_loc}, '
    f'{tp.logit_intercept_scale}), logit coefficients Normal(0, {tp.logit_beta_scale}); amount '
    f'intercept Normal({tp.amount_intercept_loc:.4f}, {tp.amount_intercept_scale:.4f}), amount '
    f'coefficients Normal(0, {tp.amount_beta_scale:.4f}), amount sigma '
    f'HalfNormal({tp.amount_sigma_scale:.4f}).',
    '',
    '### Estimand',
    '',
    f'The ATT on R: E[Y(1) - Y(0) | treated, in R], for the population of treated men like the '
    f'{sizes["treated"]} retained treated men of R, RE78 in 1982 dollars. The control mean is '
    'E[Y(0) | treated, in R]. The Bayesian bootstrap over the treated men targets that '
    'population, not only the men in the sample.',
    '',
    '### What the interval includes',
    '',
    "- Included: the posterior uncertainty of the outcome model's parameters, and the Bayesian "
    'bootstrap over the treated men (spec line 276; freeze §3.2): their covariates for the '
    'control mean, and their covariates and outcomes for the ATT.',
    '- Not included: the uncertainty of region R (the BART trimming is held fixed), the choice '
    'of N25, the switch decision (the interval is conditional on the selected model), the '
    'choice of basis, and any failure of the causal assumptions above. It is not a stratified '
    "bootstrap interval, so it cannot be set beside the other arms' intervals as equals.",
    '',
    '### What the data inform and what rests on assumptions or the prior',
    '',
    "- The data inform the regression of RE78 on phi among the CPS men in R, the treated men's "
    'outcomes, and their covariate distribution.',
    "- That this regression gives the treated men's Y(0) rests on the causal assumptions 1 to 4. "
    'The data in this file do not test them.',
    f"- The prior's weight is not measured here: no prior sensitivity run was made. With "
    f'{sizes["comparison"]:,} CPS men and weakly informative scales, the likelihood is expected '
    'to dominate the coefficients (*assumption*, not checked).',
    '- The sampler diagnostics and the predictive check are checks of computation and fit, not '
    'evidence about identification (spec §4).',
    '',
    '## Verdict',
    '',
    "No verdict. A5's posterior interval is not on the same footing as the shared bootstrap, "
    'so A5 never gets a verdict (spec §8.2).',
    '',
  ]
)

# %% [markdown]
# ## Save, and check the access log again
#
# Nothing but the temporary region is written before this cell. The log check runs once more:
# only the one expected row may be new.

# %%
check_new_log_rows()
n25.select('sample', 'row').sort('sample', 'row').write_parquet(N25_PATH)
print(f'saved {N25_PATH.relative_to(REPO_ROOT)}')
RESULTS.mkdir(parents=True, exist_ok=True)
(RESULTS / 'a5.md').write_text('\n'.join(REPORT))
print(f'saved {(RESULTS / "a5.md").relative_to(REPO_ROOT)}')

granted_after = sum('granted' in line for line in log_path.read_text().splitlines())
assert granted_after == granted_before + 1, (granted_before, granted_after)
print(f'ACCESS_LOG.md: granted rows {granted_before} -> {granted_after}; no row lists control')
