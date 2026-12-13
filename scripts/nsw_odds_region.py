"""The second region R21 on the offset-corrected odds scale (plan 7, Stage 5).

  uv run python scripts/nsw_odds_region.py candidates [--extra-ratio R ...]

Mode `candidates` (Task 2) refits the membership model of the frozen regions, checks that the
refit reproduces the four frozen regions, and writes
`reports/nsw/results/odds_region_candidates.md`: covariate-only candidate cuts, with no outcome,
no placebo contrast and no pre-trend contrast. It writes no region file and no access-log row,
and it never loads an outcome. Mode `build` (Task 4) is not here yet.

"Same membership model, posterior rule and seeds" (R21): `trim.fit_membership_bart` with
`CONFIG.bart_covariates` (main) or `CONFIG.placebo_bart_covariates` (placebo), seeds 20261207
(defines the region) and 20261208 (stability refit), ndpost 2000, nskip 2000, chains 4, then
`trim.retained_region` with q = 0.5. More than 5 NSW men changing status doubles ndpost and
nskip once (freeze line 211). bartz refuses `jax_enable_x64`, so nothing here turns it on.
"""

import argparse
import hashlib
import subprocess
import sys
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path

import polars as pl

from nsw_causal import nsw
from nsw_causal.design import CONFIG
from nsw_causal.nsw import NSW_SAMPLES, load_covariates
from nsw_causal.odds_region import (
  CANDIDATE_COLUMNS,
  CANDIDATE_RATIOS,
  FROZEN_CUT,
  FROZEN_RATIO,
  N_COMPARISON,
  N_NSW,
  Q,
  _changed_nsw,
  candidate_summary,
  cut_for_ratio,
  require_logged_pick,
  same_as_frozen,
)
from nsw_causal.realdata import load_region
from nsw_causal.trim import (
  MembershipFit,
  Region,
  fit_membership_bart,
  region_stability,
  retained_region,
)

SEEDS = (20261207, 20261208)
NDPOST = 2000
NSKIP = 2000
CHAINS = 4
MAX_CHANGED = 5  # more NSW men changing status than this doubles ndpost and nskip once
KINDS = ('main', 'placebo')
SAMPLES = ('cps', 'psid')
ALL_SAMPLES = (*NSW_SAMPLES, *SAMPLES)

# Lowell's R21 pick (2026-12-09, DEVIATIONS "After G5"): the geometric midpoint of the grid.
PICKED_RATIO = CANDIDATE_RATIOS[2]

PROCESSED = Path('data/processed/nsw')
OUTPUT = Path('reports/nsw/results/odds_region_candidates.md')
COMMAND = 'uv run python scripts/nsw_odds_region.py candidates'
BUILD_OUTPUT = Path('reports/nsw/results/odds_region_build.md')
BUILD_COMMAND = 'uv run python scripts/nsw_odds_region.py build'
DEVIATIONS = 'reports/nsw/DEVIATIONS.md'

# The four new regions: (sample, kind) -> (region name, file). Plan 7, Task 4.
BUILT_FILES: dict[tuple[str, str], tuple[str, str]] = {
  ('cps', 'main'): ('R_O', 'region_odds_cps.parquet'),
  ('psid', 'main'): ('R_O,psid', 'region_odds_psid.parquet'),
  ('cps', 'placebo'): ('R_O,P', 'region_odds_placebo_cps.parquet'),
  ('psid', 'placebo'): ('R_O,P,psid', 'region_odds_placebo_psid.parquet'),
}

# The four frozen regions and their pinned SHA-256 digests (freeze section 5.4; plan 7).
FROZEN_FILES: dict[tuple[str, str], tuple[str, str]] = {
  ('cps', 'main'): (
    'region_cps.parquet',
    'ced6a3e2c43056d3b569d567256eece9fcbdec451c226f54aa399c027d8541a8',
  ),
  ('cps', 'placebo'): (
    'region_placebo_cps.parquet',
    '481b4b574d786c77e30b35e164ee7a34abc208db02e7df64af1ddeb96044f2d1',
  ),
  ('psid', 'main'): (
    'region_psid.parquet',
    'cfb70c1b6f93af014ce5698d50413c26ffc8c69beda360761eeef00f58f086be',
  ),
  ('psid', 'placebo'): (
    'region_placebo_psid.parquet',
    'dc2b6cc92aa8f7991317b02c4d8f9ca53ae33bfe60449d8a2fe1802de80270d2',
  ),
}

Fits = dict[tuple[str, str], tuple[MembershipFit, MembershipFit, bool]]


def picked_cuts() -> dict[str, float]:
  """The membership-probability cut of each sample at the picked ratio.

  A pick equal to a frozen ratio keeps the frozen cut exactly, because the draws are float32 and a
  cut moved by 1e-6 can flip a man near q = 0.5.
  """
  return {
    s: FROZEN_CUT[s]
    if PICKED_RATIO == FROZEN_RATIO[s]
    else cut_for_ratio(PICKED_RATIO, N_NSW, N_COMPARISON[s])
    for s in SAMPLES
  }


def _bart_covariates(kind: str) -> tuple[str, ...]:
  return CONFIG.bart_covariates if kind == 'main' else CONFIG.placebo_bart_covariates


def _terms(kind: str) -> tuple[str, ...]:
  return CONFIG.phi_terms if kind == 'main' else CONFIG.phi_d_terms


def stability_doubles(fit: MembershipFit, refit: MembershipFit, c: float) -> bool:
  """Whether more than `MAX_CHANGED` NSW men change retained status between the two fits at `c`.

  Comparison men who change status never count (spec section 7.2).
  """
  a = retained_region(fit, c, Q).keep
  b = retained_region(refit, c, Q).keep.select('sample', 'row', pl.col('kept').alias('kept_b'))
  pair = a.join(b, on=('sample', 'row'), validate='1:1')
  is_nsw = pl.col('sample').cast(pl.String).is_in(list(NSW_SAMPLES))
  return pair.filter(is_nsw & pl.col('kept').ne(pl.col('kept_b'))).height > MAX_CHANGED


def fit_all(
  cuts: dict[str, float],
  samples: Sequence[str] = SAMPLES,
  kinds: Sequence[str] = KINDS,
  fitter: Callable[..., MembershipFit] = fit_membership_bart,
  root: Path = nsw.REPO_ROOT,
) -> Fits:
  """Fit with both seeds for each (sample, kind), doubling ndpost and nskip once if unstable.

  The stability rule is applied at `cuts[sample]`. After one doubling the run stays as it is.
  """
  fits: Fits = {}
  for sample in samples:
    frame = load_covariates((*NSW_SAMPLES, sample), root)
    for kind in kinds:
      names = _bart_covariates(kind)
      ndpost, nskip, doubled = NDPOST, NSKIP, False
      while True:
        pair = tuple(
          fitter(frame, names, seed, ndpost=ndpost, nskip=nskip, chains=CHAINS) for seed in SEEDS
        )
        if doubled or not stability_doubles(pair[0], pair[1], cuts[sample]):
          break
        ndpost, nskip, doubled = 2 * NDPOST, 2 * NSKIP, True
      fits[(sample, kind)] = (pair[0], pair[1], doubled)
      print(f'{sample} {kind}: fitted with ndpost {ndpost}, nskip {nskip}, doubled {doubled}')
  return fits


def reproduction_checks(
  fits: Fits, root: Path = nsw.REPO_ROOT, files: dict | None = None
) -> list[dict]:
  """Does `retained_region(fit, FROZEN_CUT[sample], Q)` equal each frozen file?

  `differing` is `region_stability` against the frozen file, or None when the men differ.
  """
  files = FROZEN_FILES if files is None else files
  checks = []
  for (sample, kind), (fit, _refit, doubled) in sorted(fits.items()):
    name, digest = files[(sample, kind)]
    frozen = load_region(root / PROCESSED / name, digest)
    region = retained_region(fit, FROZEN_CUT[sample], Q)
    try:
      differing = region_stability(region, Region(frozen, FROZEN_CUT[sample], Q, -1))
    except ValueError:
      differing = None
    checks.append(
      {
        'sample': sample,
        'kind': kind,
        'file': name,
        'sha256': digest,
        'reproduced': same_as_frozen(region.keep, frozen),
        'differing': differing,
        'doubled': doubled,
      }
    )
  return checks


_SCHEMA = {
  'ratio': pl.Float64,
  'sample': pl.String,
  'kind': pl.String,
  'c': pl.Float64,
  'treated': pl.Int64,
  'control': pl.Int64,
  'comparison': pl.Int64,
  'nsw_dropped': pl.Int64,
  'changed_nsw': pl.Int64,
  'kish_ess': pl.Float64,
  'max_weight_share': pl.Float64,
  'overlap': pl.String,
}
assert tuple(_SCHEMA) == CANDIDATE_COLUMNS


def candidate_table(
  fits: Fits,
  ratios: Sequence[float],
  covariates: pl.DataFrame | None = None,
  root: Path = nsw.REPO_ROOT,
) -> pl.DataFrame:
  """One row per ratio, sample and kind, sorted by `ratio, sample, kind`. No outcome enters."""
  if covariates is None:
    covariates = load_covariates(ALL_SAMPLES, root)
  rows = [
    candidate_summary(fit, refit, covariates, sample, kind, ratio, _terms(kind))
    for ratio in ratios
    for (sample, kind), (fit, refit, _doubled) in sorted(fits.items())
  ]
  return pl.DataFrame(rows, schema=_SCHEMA).sort('ratio', 'sample', 'kind')


def _git(root: Path, *args: str) -> str | None:
  try:
    done = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
  except OSError:
    return None
  return done.stdout.strip() if done.returncode == 0 else None


def _sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def _cell(value) -> str:
  if value is None:
    return ''
  if isinstance(value, float):
    return f'{value:.6g}'
  return str(value)


def _markdown_table(frame: pl.DataFrame) -> list[str]:
  lines = ['| ' + ' | '.join(frame.columns) + ' |', '|' + '---|' * frame.width]
  lines += ['| ' + ' | '.join(_cell(v) for v in row) + ' |' for row in frame.iter_rows()]
  return lines


def render(fits: Fits, checks: list[dict], table: pl.DataFrame, command: str, root: Path) -> str:
  sha = _git(root, 'rev-parse', 'HEAD') or 'unknown'
  doubled = {f'{s} {k}': d for (s, k), (_f, _r, d) in sorted(fits.items())}
  settings = {fit.settings['ndpost'] for fit, _r, _d in fits.values()}
  nskips = {fit.settings['nskip'] for fit, _r, _d in fits.values()}
  raw = [f'- `{name}`: {_sha256(root / nsw.RAW_DIR / name)}' for name in nsw.FILES.values()]
  frozen = [f'- `{name}`: {digest}' for name, digest in (FROZEN_FILES[k] for k in sorted(fits))]
  repro = pl.DataFrame(
    [
      {k: c[k] for k in ('sample', 'kind', 'file', 'reproduced', 'differing', 'doubled')}
      for c in checks
    ]
  )
  lines = [
    '# R21 candidate cuts on the offset-corrected odds scale (no outcome)',
    '',
    f'- Branch commit: {sha}',
    f'- Command: `{command}`',
    f'- Library: bartz {version("bartz")}, `mc_gbart(type="pbart")`',
    f'- Seeds: {SEEDS[0]} (defines the region), {SEEDS[1]} (stability refit)',
    f'- Settings: ndpost {NDPOST}, nskip {NSKIP}, chains {CHAINS}, q = {Q}; '
    f'ndpost seen {sorted(settings)}, nskip seen {sorted(nskips)}; '
    f'stability rule: more than {MAX_CHANGED} NSW men changing status doubles both once. '
    f'Doubled: {doubled}',
    f'- n_nsw = {N_NSW}; n_comparison = {N_COMPARISON}',
    '- Labels: c and the density ratios are *closed form*. The counts and the Kish ESS are '
    '*estimate*. Every number here is *exploratory*.',
    '- Input files (SHA-256):',
    *raw,
    *frozen,
    '',
    '## Reproduction of the four frozen regions (*estimate*, *exploratory*)',
    '',
    'The refit at the frozen cut, with the same model and seeds, equals each frozen region file '
    '(`reproduced`). `differing` is the number of men whose status differs from the file.',
    '',
    *_markdown_table(repro),
    '',
    '## Candidate cuts (covariate-only; *exploratory*)',
    '',
    'One row per density ratio r*, sample and kind. `c` is the membership-probability cut that '
    'means r* in that sample (*closed form*). The table shows no outcome, no placebo contrast '
    'and no pre-trend contrast. It does not rank the candidates.',
    '',
    *_markdown_table(table),
    '',
    f'The two end rows reproduce one frozen region each: r* = {FROZEN_RATIO["psid"]:.2f} is the '
    f'PSID-1 frozen region (c = {FROZEN_CUT["psid"]}) and r* = {FROZEN_RATIO["cps"]:.2f} is the '
    f'CPS-SSA-1 frozen region (c = {FROZEN_CUT["cps"]}) (*closed form*).',
    '',
  ]
  return '\n'.join(lines)


def committed_deviations(root: Path = nsw.REPO_ROOT) -> str:
  """`DEVIATIONS.md` as committed at HEAD, never the working copy."""
  text = _git_raw(root, 'show', f'HEAD:{DEVIATIONS}')
  if text is None:
    raise RuntimeError(f'cannot read the committed {DEVIATIONS} (git show HEAD:{DEVIATIONS})')
  return text


def _git_raw(root: Path, *args: str) -> str | None:
  try:
    done = subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True)
  except OSError:
    return None
  return done.stdout if done.returncode == 0 else None


def write_region(region: Region, path: Path) -> str:
  """Write `region.keep` sorted by `sample, row` to a new `path` and return its SHA-256.

  Raises `FileExistsError` when `path` exists, and leaves it unchanged.
  """
  if path.exists():
    raise FileExistsError(f'{path} exists: a region file is never overwritten')
  path.parent.mkdir(parents=True, exist_ok=True)
  region.keep.sort('sample', 'row').write_parquet(path)
  return _sha256(path)


def _counts(keep: pl.DataFrame) -> pl.DataFrame:
  return (
    keep.select(pl.col('sample').cast(pl.String), 'kept', 'reason')
    .group_by('sample', 'kept', 'reason')
    .len()
    .rename({'len': 'n'})
    .sort('sample', 'kept', 'reason')
  )


def build_regions(fits: Fits, cuts: dict[str, float], root: Path) -> list[dict]:
  """Build and compare the four regions in memory. Nothing is written."""
  built = []
  for (sample, kind), (fit, refit, doubled) in sorted(fits.items()):
    c = cuts[sample]
    region = retained_region(fit, c, Q)
    frozen_name, frozen_digest = FROZEN_FILES[(sample, kind)]
    frozen = load_region(root / PROCESSED / frozen_name, frozen_digest)
    name, file = BUILT_FILES[(sample, kind)]
    built.append(
      {
        'sample': sample,
        'kind': kind,
        'name': name,
        'file': file,
        'c': c,
        'region': region,
        'doubled': doubled,
        'changed_nsw': _changed_nsw(region.keep, retained_region(refit, c, Q).keep),
        'frozen_file': frozen_name,
        'same_as_frozen': same_as_frozen(region.keep, frozen),
        'counts': _counts(region.keep),
      }
    )
  return built


def render_build(built: list[dict], command: str, root: Path) -> str:
  sha = _git(root, 'rev-parse', 'HEAD') or 'unknown'
  summary = pl.DataFrame(
    [
      {
        'sample': b['sample'],
        'kind': b['kind'],
        'region': b['name'],
        'c': b['c'],
        'doubled': b['doubled'],
        'changed_nsw': b['changed_nsw'],
        'file': b['file'],
        'sha256': b['digest'],
        'frozen_file': b['frozen_file'],
        'same_as_frozen': b['same_as_frozen'],
      }
      for b in built
    ]
  )
  counts = pl.concat(
    [b['counts'].select(pl.lit(b['name']).alias('region'), pl.all()) for b in built]
  )
  lines = [
    '# R21 regions built at the picked cut (no outcome)',
    '',
    f'- Branch commit: {sha}',
    f'- Command: `{command}`',
    f'- Library: bartz {version("bartz")}, `mc_gbart(type="pbart")`',
    f'- Pick: density ratio {PICKED_RATIO:.5g}, logged in `{DEVIATIONS}` (After G5)',
    f'- Seeds: {SEEDS[0]} (defines the region), {SEEDS[1]} (stability refit)',
    f'- Settings: ndpost {NDPOST}, nskip {NSKIP}, chains {CHAINS}, q = {Q}; '
    f'stability rule: more than {MAX_CHANGED} NSW men changing status doubles both once.',
    '- Labels: c is *closed form*. The counts, `changed_nsw` and `same_as_frozen` are '
    '*estimate*. Every number here is *exploratory*.',
    '',
    '## The four regions',
    '',
    '`changed_nsw` is the number of NSW men whose status differs between the two seeds at the '
    'picked cut. `doubled` says whether the stability rule doubled ndpost and nskip. '
    '`same_as_frozen` compares sample, row, kept and reason with the frozen region of the '
    'same sample and kind.',
    '',
    *_markdown_table(summary),
    '',
    '## Counts by sample and reason',
    '',
    *_markdown_table(counts),
    '',
  ]
  return '\n'.join(lines)


def run_build(args: argparse.Namespace, fit: Callable[..., Fits], root: Path) -> int:
  require_logged_pick(committed_deviations(root), PICKED_RATIO)
  targets = {key: root / PROCESSED / file for key, (_name, file) in BUILT_FILES.items()}
  for path in targets.values():
    if path.exists():
      raise FileExistsError(f'{path} exists: a region file is never overwritten')
  cuts = picked_cuts()
  fits = fit(cuts)
  built = build_regions(fits, cuts, root)
  for b in built:
    b['digest'] = write_region(b['region'], targets[(b['sample'], b['kind'])])
    print(f'{b["name"]}: c {b["c"]:.6g}, {b["file"]} {b["digest"]}, doubled {b["doubled"]}')
  out = root / BUILD_OUTPUT
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(render_build(built, BUILD_COMMAND, root))
  print(f'wrote {BUILD_OUTPUT}')
  return 0


def run_candidates(args: argparse.Namespace, fit: Callable[..., Fits], root: Path) -> int:
  ratios = sorted({*CANDIDATE_RATIOS, *args.extra_ratio})
  fits = fit(FROZEN_CUT)
  checks = reproduction_checks(fits, root)
  for check in checks:
    print(check)
  failed = [c for c in checks if not c['reproduced']]
  if failed:
    for c in failed:
      detail = (
        f'{c["differing"]} men differ from {c["file"]}'
        if c['differing'] is not None
        else f'{c["file"]} covers other men than the fit (region_stability is undefined)'
      )
      print(f'region_stability {c["sample"]} {c["kind"]}: {detail}')
    print('The same model and seeds do not reproduce the frozen regions: nothing written.')
    return 1
  table = candidate_table(fits, ratios, load_covariates(ALL_SAMPLES, root))
  command = COMMAND + ''.join(f' --extra-ratio {r}' for r in args.extra_ratio)
  text = render(fits, checks, table, command, root)
  out = root / OUTPUT
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(text)
  print(table)
  print(f'wrote {OUTPUT}')
  return 0


def main(argv: list[str], fit: Callable[..., Fits] = fit_all, root: Path = nsw.REPO_ROOT) -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  modes = parser.add_subparsers(dest='mode', required=True)
  candidates = modes.add_parser('candidates', help='covariate-only candidate table')
  candidates.add_argument('--extra-ratio', type=float, action='append', default=[])
  modes.add_parser('build', help='build the four R21 region files at the picked cut')
  args = parser.parse_args(argv)
  handlers = {'candidates': run_candidates, 'build': run_build}
  return handlers[args.mode](args, fit, root)


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
