"""Check whether the raw files identify the early assignees (spec requirement 23).

Reads covariates only and prints counts. It never imports `load_outcomes`.
Run: `uv run python scripts/nsw_early_assignment_check.py`
"""

from pathlib import Path

from nsw_causal.nsw import REPO_ROOT, load_covariates
from nsw_causal.sampledef import early_assignment_counts, require_consistent

OUT = Path('reports/nsw/results/early_assignment.md')
DW_FILES = {'nswre74_treated.txt': 185, 'nswre74_control.txt': 260}
LALONDE_FILES = {'nsw_treated.txt': 297, 'nsw_control.txt': 425}
DOC_FACTS = [
  ('Dehejia data page (users.nber.org/~rdehejia/data/): 22 files, no descriptions', 'confirmed'),
  (
    'Dehejia page .nswdata2.html lists treat, age, educ, black, hisp, married, nodegree, '
    're74, re75 and the outcome only: no assignment month, no early-RA flag',
    'confirmed',
  ),
  (
    'Imbens-Xu repository (xuyiqing/lalonde), data file names only: cps_controls*.dta, nsw.dta, '
    'nsw_dw.dta, psid_controls*.dta, datasets.csv, source.txt. No name marks early assignment. '
    'Their contents were not read',
    'confirmed',
  ),
  (
    'NSW User Guide masks date fields and deletes start-month variables (DATA_AUDIT.md:156)',
    'confirmed',
  ),
  (
    'Smith and Todd (2005) S322, S324 give the DW sizes 185 and 260 and the early-RA sizes '
    '108 and 142 (DATA_AUDIT.md:163)',
    'confirmed',
  ),
]


def field_row(root: Path, directory: str, name: str, expected_lines: int) -> str:
  with (root / directory / name).open() as handle:
    lines = handle.readlines()
  fields = len(lines[0].split())  # a count only: no value is printed
  return f'| {directory}/{name} | {fields} | {len(lines)} | {expected_lines} |'


def main() -> None:
  root = REPO_ROOT
  counts = early_assignment_counts(load_covariates(('treated', 'control')))
  require_consistent(counts)
  identified = all(k.identified for k in counts)
  answer = (
    'The raw files identify the early assignees.'
    if identified
    else 'The raw files do not identify the early assignees.'
  )
  rows = [field_row(root, 'data/raw/nsw', n, v) for n, v in DW_FILES.items()]
  rows += [field_row(root, 'data/raw/nsw_lalonde', n, v) for n, v in LALONDE_FILES.items()]
  lines = [
    '# Early-assignment check (requirement 23), *exploratory*',
    '',
    answer,
    '',
    '## Field counts (*closed form*)',
    '',
    'DW files hold 10 fields and LaLonde files 9. No file has a date or site column.',
    '',
    '| file | fields | lines | expected lines |',
    '|---|---|---|---|',
    *rows,
    '',
    '## Documentation evidence',
    '',
    *[f'- {text} (*{label}*)' for text, label in DOC_FACTS],
    '',
    '## Counts',
    '',
    '`n_dw` and `n_re74_positive` are *closed form* (from the files). `n_early_ra` is *confirmed*'
    ' (Smith and Todd). `n_early_zero` = `n_early_ra` - `n_re74_positive`, and `n_late` ='
    ' `n_dw` - `n_early_ra`.',
    '',
    '| group | n_dw | n_re74_positive | n_early_ra | n_early_zero | n_late |',
    '|---|---|---|---|---|---|',
    *[
      f'| {k.group} | {k.n_dw} | {k.n_re74_positive} | {k.n_early_ra} | {k.n_early_zero}'
      f' | {k.n_late} |'
      for k in counts
    ],
    '',
    'The men with RE74 > 0 are a selection on a covariate, not the early-assignment sample,'
    ' so no run on them stands in for R23.',
    '',
    'No outcome was read.',
    '',
  ]
  (root / OUT).write_text('\n'.join(lines))
  print(answer)
  for k in counts:
    print(k.group, k.n_dw, k.n_re74_positive, k.n_early_ra, k.n_early_zero, k.n_late)


if __name__ == '__main__':
  main()
