"""Block calibration of Lambda on R and R_psid (R20).

  uv run python scripts/nsw_block_calibration.py

Plan 6, Task 7 (D3). Writes `reports/nsw/results/block_calibration.md`. It reads covariates only,
through `region_frames.covariate_frame`, and loads no outcome. First it checks that the R20 row of
`reports/nsw/DEVIATIONS.md` is committed at HEAD. Then:

1. Read the frozen and the sharp Lambda* of each region, and the frozen calibration on record,
   from the results files at the cited lines (`STARS`, `RECORD`).
2. For R (CPS-SSA-1) and R_psid (PSID-1), in that order, with the three outcome routes refused:
   build the covariate frame, check its group sizes, and compute the ratios and the summary of
   each block of D3 (`block_calibration.block_rows`). Assert that the `re75` row reproduces the
   frozen calibration at the printed digits.
3. Assert that no outcome route was called and that `ACCESS_LOG.md` is unchanged, byte for byte.

A failed assert stops the run before anything is written. The ratios have no unit. Every number
is *exploratory*.
"""

import hashlib
import importlib.metadata
import re
import subprocess
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from nsw_causal import nsw, region_frames
from nsw_causal.block_calibration import (
  BLOCKS,
  QUANTILE_KEYS,
  QUANTILES,
  BlockRow,
  block_rows,
  share_in_box,
  share_key,
)
from nsw_causal.realdata import bootstrap_groups
from nsw_causal.region_frames import REGIONS, covariate_frame
from nsw_causal.sensitivity import GRID

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / 'reports' / 'nsw' / 'results'
OUTPUT = RESULTS_DIR / 'block_calibration.md'
DEVIATIONS = Path('reports/nsw/DEVIATIONS.md')
COMMAND = 'uv run python scripts/nsw_block_calibration.py'
ROW_TAG = 'Block calibration of Λ (requirement 20'  # the start of the R20 row's Change cell
REGION_NAMES = ('R', 'R_psid')
LABELS = {'R': 'CPS-SSA-1', 'R_psid': 'PSID-1'}
STAR_KINDS = ('frozen', 'sharp')
SIGNIFICANT = 6  # the frozen tables print `.6g`
MEAN_SIGNIFICANT = 4  # sensitivity.md:45 prints the mean of r at `.4g`
SUMMARY_KEYS = (*QUANTILE_KEYS, 'mean', *(share_key(lam) for lam in GRID), 'spread_centered')
OUTCOME_ROUTES = (
  (nsw, 'load_outcomes'),
  (nsw, 'log_access'),
  (region_frames, 'read_lalonde_outcomes'),
)


@dataclass(frozen=True)
class Source:
  """Where a value on record is printed: a file in `RESULTS_DIR`, its line (from 1), and a
  pattern that the whole line must match. The pattern's group `value` is the printed text."""

  file: str
  line: int
  pattern: str

  @property
  def cite(self) -> str:
    return f'{self.file}:{self.line}'


@dataclass(frozen=True)
class Printed:
  """A value as a results file prints it, and the line it is on."""

  text: str
  source: str

  @property
  def value(self) -> float:
    return float(self.text)


def _row(label: str) -> str:
  """A two-cell table row with `label` in the first cell and the value in the second."""
  return rf'\| {re.escape(label)} \| (?P<value>\S+) \|'


# The Lambda* of each region, frozen and sharp (*estimate*s on record).
STARS: dict[str, dict[str, Source]] = {
  'R': {
    'frozen': Source('sensitivity.md', 35, r'Λ\\\* = (?P<value>\d+\.\d{4})'),
    'sharp': Source(
      'sharp_bounds.md', 66, r'\| R \| CPS-SSA-1 \| \d+\.\d{4} \| (?P<value>\d+\.\d{4}) \|.*'
    ),
  },
  'R_psid': {
    'frozen': Source('psid.md', 300, r'\| Λ\* \| (?P<value>\d+\.\d{4}) \|'),
    'sharp': Source(
      'sharp_bounds.md', 67, r'\| R_psid \| PSID-1 \| \d+\.\d{4} \| (?P<value>\d+\.\d{4}) \|.*'
    ),
  },
}

# The frozen calibration that the `re75` row must reproduce: each summary key, where it is
# printed, and the significant digits it is printed at. psid.md prints no mean of r.
RECORD: dict[str, dict[str, tuple[Source, int]]] = {
  'R': {
    **{
      key: (Source('sensitivity.md', 49 + i, _row(f'{q:g}')), SIGNIFICANT)
      for i, (key, q) in enumerate(zip(QUANTILE_KEYS, QUANTILES, strict=True))
    },
    'mean': (
      Source('sensitivity.md', 45, r'.* Mean of r: (?P<value>\d+\.\d+)\. .*'),
      MEAN_SIGNIFICANT,
    ),
    **{
      share_key(lam): (Source('sensitivity.md', 61 + i, _row(f'{lam:g}')), SIGNIFICANT)
      for i, lam in enumerate(GRID)
    },
  },
  'R_psid': {
    **{
      key: (Source('psid.md', 307 + i, _row(f'r_j quantile {q:g}')), SIGNIFICANT)
      for i, (key, q) in enumerate(zip(QUANTILE_KEYS, QUANTILES, strict=True))
    },
    **{
      share_key(lam): (
        Source('psid.md', 312 + i, _row(f'share of r_j in [1/Λ, Λ], Λ = {lam:g}')),
        SIGNIFICANT,
      )
      for i, lam in enumerate(GRID)
    },
  },
}


@dataclass(frozen=True)
class RegionRun:
  """One region: its group sizes, its Lambda* on record, a row per block, the share of r in
  [1/Lambda*, Lambda*] per block that did not fail, and the detail of the record check."""

  region: str
  sizes: dict[str, int]
  stars: dict[str, Printed]
  rows: dict[str, BlockRow]
  star_shares: dict[str, dict[str, float]]
  record_detail: str
  seconds: float


# Small helpers.


def _git(*args: str) -> str:
  return subprocess.run(
    ['git', '-C', str(ROOT), *args], check=True, capture_output=True, text=True
  ).stdout


def utc_today() -> str:
  return datetime.now(UTC).date().isoformat()


def sha256(path: Path) -> str:
  return hashlib.sha256(path.read_bytes()).hexdigest()


def cells(line: str) -> list[str]:
  return [cell.strip() for cell in line.strip().strip('|').split('|')]


def md_table(header: list[str], rows: list[list[str]]) -> str:
  return '\n'.join(
    [
      '| ' + ' | '.join(cell.replace('|', '\\|') for cell in header) + ' |',
      '|' + '|'.join('---' for _ in header) + '|',
      *('| ' + ' | '.join(cell.replace('|', '\\|') for cell in row) + ' |' for row in rows),
    ]
  )


def number(value: float) -> str:
  return f'{value:.{SIGNIFICANT}g}'


def _check(label: str, errors: list[str], detail: str) -> str:
  """Print the check. Raise `AssertionError` with every error unless it passes."""
  print(f'  {label}: {"FAIL" if errors else "pass"}: {detail}')
  for error in errors:
    print(f'    {error}')
  if errors:
    raise AssertionError('\n'.join(errors))
  return detail


# The DEVIATIONS row (R1): committed at HEAD before the run.


def deviation_rows(text: str) -> list[str]:
  """The table rows below the "After G5" heading whose Change cell starts with `ROW_TAG`."""
  lines = text.splitlines()
  starts = [i for i, line in enumerate(lines) if line.startswith('## After G5')]
  if not starts:
    return []
  return [
    line
    for line in lines[starts[0] + 1 :]
    if line.startswith('|') and len(cells(line)) > 1 and cells(line)[1].startswith(ROW_TAG)
  ]


def deviation_errors(head_text: str, work_text: str, today: str) -> list[str]:
  """The R20 row must be committed: one row at HEAD, the working file equal to HEAD, and a date
  on or before the run's UTC date."""
  if work_text != head_text:
    return [f'{DEVIATIONS} differs from HEAD: commit its R20 row before the run']
  rows = deviation_rows(head_text)
  if len(rows) != 1:
    return [f'{DEVIATIONS} at HEAD has {len(rows)} "After G5" rows starting "{ROW_TAG}", not 1']
  date = cells(rows[0])[0]
  if not (re.fullmatch(r'\d{4}-\d{2}-\d{2}', date) and date <= today):
    return [f'the R20 row of {DEVIATIONS} is dated {date!r}, not on or before {today} (UTC)']
  return []


def deviations_texts() -> tuple[str, str]:
  """`DEVIATIONS.md` at HEAD, through `git show`, and in the working tree."""
  return _git('show', f'HEAD:{DEVIATIONS.as_posix()}'), (ROOT / DEVIATIONS).read_text()


# The values on record: Lambda* and the frozen calibration.


def read_printed(source: Source, text: str | None = None) -> Printed:
  """The printed value at `source`, from `text` or from the file. Raises `ValueError` when the
  line does not match the pattern."""
  if text is None:
    text = (RESULTS_DIR / source.file).read_text()
  lines = text.splitlines()
  line = lines[source.line - 1] if 0 < source.line <= len(lines) else ''
  found = re.fullmatch(source.pattern, line)
  if found is None:
    raise ValueError(f'`{source.cite}` does not hold the expected value: it reads {line!r}')
  return Printed(found['value'], source.cite)


def read_stars(region: str) -> dict[str, Printed]:
  return {kind: read_printed(STARS[region][kind]) for kind in STAR_KINDS}


def read_record(region: str) -> dict[str, tuple[Printed, int]]:
  return {key: (read_printed(source), digits) for key, (source, digits) in RECORD[region].items()}


def record_errors(
  region: str, rows: Mapping[str, BlockRow], record: Mapping[str, tuple[Printed, int]]
) -> tuple[list[str], str]:
  """The `re75` row printed at each record value's digits must equal the record."""
  row = rows.get('re75')
  if row is None or row.failed:
    why = 'is missing' if row is None else f'failed ({row.error})'
    return [f'{region}: the re75 row {why}, so it cannot reproduce the frozen calibration'], ''
  errors = []
  for key, (printed, digits) in record.items():
    got = f'{row.summary[key]:.{digits}g}'
    if got != printed.text:
      errors.append(
        f'{region}: the re75 {key} prints {got}, the record {printed.text} ({printed.source})'
      )
  detail = (
    f'the {len(record)} values on record equal the `re75` row at their printed digits: '
    + ', '.join(f'{key} {p.text} (`{p.source}`)' for key, (p, _) in record.items())
  )
  return errors, detail


# The outcome routes and the access log.


@contextmanager
def outcome_routes_refused(calls: list[str]) -> Iterator[list[str]]:
  """Inside, each of `OUTCOME_ROUTES` records its name in `calls` and raises `AssertionError`.
  The routes are restored on the way out."""
  saved = [(module, name, getattr(module, name)) for module, name in OUTCOME_ROUTES]

  def refused(route: str):
    def refuse(*args, **kwargs):
      calls.append(route)
      raise AssertionError(f'{route} was called: the block calibration loads no outcome')

    return refuse

  for module, name, _ in saved:
    setattr(module, name, refused(f'{module.__name__}.{name}'))
  try:
    yield calls
  finally:
    for module, name, original in saved:
      setattr(module, name, original)


def route_errors(calls: list[str]) -> list[str]:
  return [f'an outcome route was called during the run: {", ".join(calls)}'] if calls else []


def access_log_errors(before: bytes, after: bytes) -> list[str]:
  if after != before:
    return ['ACCESS_LOG.md changed during the run: the block calibration loads no outcome']
  return []


# One region.


def prepare(region: str) -> tuple[pl.DataFrame, dict[str, int]]:
  """The covariate frame of `region` and its group sizes, which must be those on record."""
  spec = REGIONS[region]
  frame = covariate_frame(spec)
  sizes = {key: int(positions.size) for key, positions in bootstrap_groups(frame).items()}
  if sizes != spec.sizes:
    raise ValueError(f'{region}: the group sizes are {sizes}, not {spec.sizes}')
  return frame, sizes


def compute_rows(frame: pl.DataFrame) -> dict[str, BlockRow]:
  return block_rows(frame, GRID)


def star_shares(
  rows: Mapping[str, BlockRow], stars: Mapping[str, Printed]
) -> dict[str, dict[str, float]]:
  """The share of r in [1/Lambda*, Lambda*] at each printed Lambda*, for each block that did not
  fail."""
  return {
    block: {kind: share_in_box(row.ratios, stars[kind].value) for kind in STAR_KINDS}
    for block, row in rows.items()
    if not row.failed
  }


def run_region(
  region: str, stars: dict[str, Printed], record: dict[str, tuple[Printed, int]]
) -> RegionRun:
  print(f'\n== {LABELS[region]} on {region}')
  started = time.perf_counter()
  frame, sizes = prepare(region)
  rows = compute_rows(frame)
  detail = _check(f'{region} re75 row', *record_errors(region, rows, record))
  return RegionRun(
    region=region,
    sizes=sizes,
    stars=stars,
    rows=rows,
    star_shares=star_shares(rows, stars),
    record_detail=detail,
    seconds=time.perf_counter() - started,
  )


# The results file and its parsers.

BLOCK_HEADER = (
  'block',
  'terms left out',
  *SUMMARY_KEYS,
  'share at Λ\\* frozen',
  'share at Λ\\* sharp',
)
FAILED_CELL = '—'
CAVEAT = (
  'Λ also absorbs misspecification of the logistic odds model, so a Λ\\* near 1 means fragile to '
  'any departure, not to confounding alone'
)


def _escape(text: str) -> str:
  """A check detail as Markdown: no emphasis from Λ* and no math from a dollar sign."""
  return text.replace('*', '\\*').replace('$', '\\$')


def terms_text(block: str) -> str:
  return ', '.join(f'`{term}`' for term in BLOCKS[block])


def block_table(run: RegionRun) -> str:
  body = []
  for block, row in run.rows.items():
    if row.failed:
      cells_ = [f'failed: {row.error}', *([FAILED_CELL] * (len(BLOCK_HEADER) - 3))]
    else:
      shares = run.star_shares[block]
      cells_ = [
        *(number(row.summary[key]) for key in SUMMARY_KEYS),
        *(number(shares[kind]) for kind in STAR_KINDS),
      ]
    body.append([f'`{block}`', terms_text(block), *cells_])
  return md_table(list(BLOCK_HEADER), body)


def _section_lines(lines: list[str], heading: str) -> list[str]:
  """The lines below the one heading line `heading`, up to the next heading of level 1 or 2."""
  starts = [i for i, line in enumerate(lines) if line == heading]
  if len(starts) != 1:
    raise ValueError(f'{len(starts)} lines read {heading!r}, not 1')
  section = []
  for line in lines[starts[0] + 1 :]:
    if line.startswith('# ') or line.startswith('## '):
      break
    section.append(line)
  return section


def region_heading(region: str) -> str:
  return f'## {region} ({LABELS[region]}, *exploratory*)'


def table_rows(region: str, text: str | None = None) -> dict[str, dict[str, str]]:
  """The block table of `region` in the results file: block -> column -> printed cell."""
  lines = (OUTPUT.read_text() if text is None else text).splitlines()
  table = [line for line in _section_lines(lines, region_heading(region)) if line.startswith('|')]
  if len(table) < 2 or cells(table[0]) != list(BLOCK_HEADER):
    raise ValueError(f'the {region} block table has no header {list(BLOCK_HEADER)}')
  rows = {}
  for line in table[2:]:
    c = cells(line)
    rows[c[0].strip('`')] = dict(zip(BLOCK_HEADER[1:], c[1:], strict=True))
  return rows


def stars_text(run: RegionRun) -> str:
  frozen, sharp = run.stars['frozen'], run.stars['sharp']
  return (
    f'The frozen Λ\\* is {frozen.text} (`{frozen.source}`), and the sharp Λ\\* is {sharp.text} '
    f'(`{sharp.source}`).'
  )


def ones_text(run: RegionRun) -> str:
  """The plain statement for a Lambda* of 1, or '' when neither is 1."""
  ones = [kind for kind in STAR_KINDS if run.stars[kind].value == 1.0]
  if not ones:
    return ''
  which = ' and the '.join(ones)
  return (
    f' On {run.region} the {which} Λ\\* {"are" if len(ones) > 1 else "is"} 1, so [1/Λ\\*, Λ\\*] '
    'is the single point 1, and the share at Λ\\* is the share of the comparison men whose r_j '
    'equals 1 exactly, as in `share_1`.'
  )


def record_span(region: str) -> str:
  sources = [source for source, _ in RECORD[region].values()]
  files = {source.file for source in sources}
  (file,) = files
  lines = [source.line for source in sources]
  return f'`{file}:{min(lines)}` to `{file}:{max(lines)}`'


def region_section(run: RegionRun) -> str:
  n_k = run.sizes['comparison']
  failed = [block for block, row in run.rows.items() if row.failed]
  failed_text = (
    f' The reduced fit failed for {", ".join(f"`{b}`" for b in failed)}, so that row gives no '
    'summary.'
    if failed
    else ''
  )
  return '\n'.join(
    [
      region_heading(run.region),
      '',
      f'*estimate*s, *exploratory*, on {run.region} ({LABELS[run.region]}), over the '
      f'{n_k:,} retained comparison men. {stars_text(run)}{ones_text(run)} The `re75` row is '
      f'the frozen calibration ({record_span(run.region)}), reproduced at the printed '
      f'digits.{failed_text}',
      '',
      block_table(run),
    ]
  )


def reading_line(run: RegionRun, block: str) -> str:
  head = f'- {run.region} ({LABELS[run.region]}), `{block}`:'
  row = run.rows[block]
  if row.failed:
    return f'{head} the reduced fit failed ({row.error}), so no comparison is made.'
  spread = row.summary['spread_centered']
  parts = [f'{head} `spread_centered` is {number(spread)}.']
  for kind in STAR_KINDS:
    star = run.stars[kind]
    verb = 'lies' if star.value < spread else 'does not lie'
    parts.append(f'The {kind} Λ\\* ({star.text}) {verb} below it.')
  return ' '.join(parts)


def reading_section(runs: list[RegionRun]) -> str:
  return '\n'.join(
    [
      '## Reading (*exploratory*)',
      '',
      'Requirement 20 reads Λ\\* against the spreads. For each region and block, the reading '
      "says whether the frozen and the sharp Λ\\* lie below the block's `spread_centered`. "
      '`spread_centered` is the median over the comparison men of the factor by which r_j lies '
      'above or below g, the geometric mean of r. So Λ\\* lies below it when that median factor '
      'is larger than Λ\\*. The reading makes no other comparison and sets no threshold. Like '
      'the frozen calibration, it is informal: an unmeasured factor need not relate to the '
      'covariates as a block does (*assumption*).',
      '',
      f'{CAVEAT} (requirement 9, `specs/completed/nsw-benchmark.md:45`).',
      '',
      *(reading_line(run, block) for run in runs for block in run.rows),
    ]
  )


def checks_section(runs: list[RegionRun], row_date: str, routes: str, log: str) -> str:
  what = {
    2: 'The `re75` row reproduces the frozen calibration at the printed digits.',
    3: 'No outcome route was called.',
    4: '`reports/nsw/ACCESS_LOG.md` is unchanged, byte for byte.',
  }
  rows = [
    ['2', what[2], *(_escape(run.record_detail) for run in runs)],
    ['3', what[3], *(_escape(routes) for _ in runs)],
    ['4', what[4], *(_escape(log) for _ in runs)],
  ]
  return '\n'.join(
    [
      '## Checks before writing (plan 6, Task 7 Step 5)',
      '',
      'All four checks passed before this file was written. A failed check would have stopped '
      'the run before any write. Check 1, before any covariate was read: the R20 row of '
      f'`reports/nsw/DEVIATIONS.md`, dated {row_date}, is committed at HEAD (read with '
      '`git show`), and the working file equals HEAD. Checks 2 to 4:',
      '',
      md_table(['check', 'what', *(run.region for run in runs)], rows),
    ]
  )


def header(
  runs: list[RegionRun], *, today: str, head: str, row_date: str, log_sha256: str, seconds: float
) -> str:
  packages = ', '.join(
    f'{name} {importlib.metadata.version(name)}' for name in ('numpy', 'polars', 'scipy')
  )
  blocks = ', '.join(
    f'`{block}` ({terms_text(block)})' if len(terms) > 1 else f'`{block}`'
    for block, terms in BLOCKS.items()
  )
  stars = '; '.join(
    f'{run.region}: frozen {run.stars["frozen"].text} (`{run.stars["frozen"].source}`), sharp '
    f'{run.stars["sharp"].text} (`{run.stars["sharp"].source}`)'
    for run in runs
  )
  regions = '\n'.join(
    f'  - {run.region} ({LABELS[run.region]}): `{REGIONS[run.region].region_file}` '
    f'`{REGIONS[run.region].region_sha256}`, with {run.sizes["treated"]:,} treated, '
    f'{run.sizes["control"]:,} control and {run.sizes["comparison"]:,} comparison men.'
    for run in runs
  )
  samples = ('treated', 'control', *(REGIONS[run.region].comparison for run in runs))
  raw = '\n'.join(
    f'  - `{nsw.FILES[s]}` `{sha256(ROOT / nsw.RAW_DIR / nsw.FILES[s])}`'
    for s in dict.fromkeys(samples)
  )
  failed = [f'`{b}` on {run.region}' for run in runs for b, row in run.rows.items() if row.failed]
  failed_text = ', '.join(failed) if failed else 'none'
  timing = ' and '.join(f'{run.seconds:.0f} s on {run.region}' for run in runs)
  return f"""# Block calibration of Λ on R and R_psid (after G5, *exploratory*)

Written by `scripts/nsw_block_calibration.py` on {today} (UTC). This analysis ran after Lowell
signed off G5. It is logged in `reports/nsw/DEVIATIONS.md` ("After G5"), the row dated
{row_date}, which was committed before the run. It reads covariates only: no outcome was loaded,
and `reports/nsw/ACCESS_LOG.md` is unchanged. Every number in it is *exploratory*. It changes no
frozen value, verdict, region file or earlier results file, and no number here gets a verdict. It
is requirement 20 of `specs/completed/nsw-benchmark.md`.

- Method (plan 6, D3): for each block, the A2 logistic model of treated against comparison men is
  refit on phi without the block's terms. For each retained comparison man, r_j is his A2 odds on
  the full phi over his A2 odds on the reduced phi (`block_calibration.block_ratios`, which calls
  `sensitivity.calibration_ratios`). The `re75` block leaves out `re75`, `re75_2` and `u75`, so
  its r_j is the frozen calibration ratio.
- Blocks (D3), one per source covariate: {blocks}.
- Columns (D3): the frozen uncentered summary of r. `q05` to `q95` are the quantiles 0.05, 0.25,
  0.5, 0.75 and 0.95, by NumPy's linear rule, and `mean` is the mean of r. `share_<Λ>` is the
  share of r in [1/Λ, Λ] at each grid Λ. The added column `spread_centered` is the median over
  the comparison men of max(r/g, g/r), with g the geometric mean of r. It is 1 when r is
  constant, and never below 1. The last two columns give the share of r in [1/Λ\\*, Λ\\*] at the
  frozen and at the sharp Λ\\*.
- Λ\\* on record (*estimate*s, read by the script at these lines): {stars}. The shares at Λ\\*
  use these printed values.
- Failed fits: a reduced fit that raises one of `sampledef.FAILURES` gives a row marked failed,
  with its reason, and that block gets no comparison. Rows marked failed: {failed_text}.
- Calibration by leaving covariates out: the idea comes from Masten, Poirier and Zhang (2024),
  *Journal of Business & Economic Statistics* 42(1), 1–13 (`specs/nsw-refrences.md`, the Masten,
  Poirier and Zhang entry). R20 adapts it in three ways. It leaves out blocks of covariates, not
  single covariates. It measures the shift on the odds scale of the marginal sensitivity model,
  not on the probability scale of c-dependence. It works on the project's regions, not on the
  paper's PSID-1 subsample. No value or conclusion of the paper is used here.
- Command: `{COMMAND}`, run from git HEAD `{head}` (the script and this file are committed on top
  of it).
- Packages: {packages}.
- Outcomes: none loaded. During the computation the script refused `nsw.load_outcomes`,
  `nsw.log_access` and `region_frames.read_lalonde_outcomes`, and none was called.
  `reports/nsw/ACCESS_LOG.md` has the SHA-256 `{log_sha256}` before and after the run.
- Regions (SHA-256, *closed form*):
{regions}
- Raw files (SHA-256, checked against `data/raw/nsw/SHA256SUMS` by
  `region_frames.covariate_frame`, which reads the covariate columns only):
{raw}
- Units: r_j, its quantiles, its mean and `spread_centered` are ratios of odds, with no unit. The
  shares are fractions of the retained comparison men. The file prints no dollar amount.
- Run time: {timing}, {seconds:.0f} s in all.

Labels: r_j, its summary, `spread_centered` and the shares are *estimate*s, and *exploratory*. The
Λ\\* values are *estimate*s on record. The blocks, the grid and the quantile levels are
*assumption*s (D3, spec §9). Digests and group sizes are *closed form*. Every number names its
region: R for CPS-SSA-1 and R_psid for PSID-1. The two regions are set side by side, never
combined.
"""


def render(
  runs: list[RegionRun],
  *,
  today: str,
  head: str,
  row_date: str,
  log_sha256: str,
  routes: str,
  log: str,
  seconds: float,
) -> str:
  parts = [
    header(runs, today=today, head=head, row_date=row_date, log_sha256=log_sha256, seconds=seconds),
    *(region_section(run) for run in runs),
    reading_section(runs),
    checks_section(runs, row_date, routes, log),
  ]
  return '\n\n'.join(part.strip('\n') for part in parts) + '\n'


def main() -> None:
  started = time.perf_counter()
  log_path = ROOT / nsw.ACCESS_LOG
  log_before = log_path.read_bytes()
  head = _git('rev-parse', 'HEAD').strip()
  today = utc_today()

  # R1: the DEVIATIONS row is committed before the run.
  head_text, work_text = deviations_texts()
  _check('DEVIATIONS.md', deviation_errors(head_text, work_text, today), 'R20 row committed')
  row_date = cells(deviation_rows(head_text)[0])[0]

  stars = {region: read_stars(region) for region in REGION_NAMES}
  record = {region: read_record(region) for region in REGION_NAMES}
  calls: list[str] = []
  with outcome_routes_refused(calls):
    runs = [run_region(region, stars[region], record[region]) for region in REGION_NAMES]

  print('\n== whole run')
  routes = _check(
    'no outcome route',
    route_errors(calls),
    ', '.join(f'`{module.__name__}.{name}`' for module, name in OUTCOME_ROUTES)
    + ': refused during the computation, and none was called',
  )
  log_after = log_path.read_bytes()
  log_sha256 = hashlib.sha256(log_before).hexdigest()
  log = _check(
    'ACCESS_LOG.md',
    access_log_errors(log_before, log_after),
    f'SHA-256 `{log_sha256}` before and after the run; no row added',
  )
  text = render(
    runs,
    today=today,
    head=head,
    row_date=row_date,
    log_sha256=log_sha256,
    routes=routes,
    log=log,
    seconds=time.perf_counter() - started,
  )
  OUTPUT.parent.mkdir(parents=True, exist_ok=True)
  OUTPUT.write_text(text)
  print(f'wrote {OUTPUT}')


if __name__ == '__main__':
  main()
