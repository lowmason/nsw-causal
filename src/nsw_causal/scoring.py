"""Scoring rules for the simulation predictions (spec requirement 12, memo "Prediction scoring").

All values are in $1,000s, as the simulation parquets are. `score` applies one rule to one claim.
`CLAIMS` and `BUNDLES` are the memo's 49 rows and its bundle table, transcribed from
`reports/nsw/DESIGN_MEMO.md` ("Scores"). Nothing here reads a data file or an outcome.
"""

from typing import Literal

Kind = Literal['unbiased', 'positive', 'negative', 'biased']
Rule = Literal['single_005', 'two_tier']

MC_FACTOR = 3.0  # B = 3s allows for Monte Carlo error (*assumption*)
SINGLE_SHARE = 0.05  # the first draft's share of T, every claim (*assumption*)
UNBIASED_SHARE = 0.10  # B_U's share of T in the two-tier rule (*assumption*)
NEAR_LOW = 0.75  # a row is "near the bound" between 0.75 and 1.25 times its bound (memo item 7)
NEAR_HIGH = 1.25


def bound(kind: Kind, s: float, t: float, rule: Rule) -> float:
  """The deciding bound: max(3s, 0.05 T) under `single_005`; B_U or B_B under `two_tier`."""
  if rule == 'single_005':
    return max(MC_FACTOR * s, SINGLE_SHARE * t)
  if kind == 'unbiased':
    return max(MC_FACTOR * s, UNBIASED_SHARE * t)
  return MC_FACTOR * s


def score(kind: Kind, b: float, s: float, t: float, rule: Rule) -> str:
  """'hit' or 'miss' for one claim about bias b (MC SE s, mean truth ATT t).

  Unbiased: hit when |b| <= B. Signed: hit when |b| > B and b has the sign. Biased (no sign):
  hit when |b| > B (memo "Prediction scoring", items 1 to 3).
  """
  limit = bound(kind, s, t, rule)
  if kind == 'unbiased':
    hit = abs(b) <= limit
  elif kind == 'positive':
    hit = abs(b) > limit and b > 0
  elif kind == 'negative':
    hit = abs(b) > limit and b < 0
  else:
    hit = abs(b) > limit
  return 'hit' if hit else 'miss'


def near_bound(kind: Kind, b: float, s: float, t: float, rule: Rule) -> bool:
  """True when |b| is between 0.75 and 1.25 times the deciding bound (memo item 7)."""
  ratio = abs(b) / bound(kind, s, t, rule)
  return NEAR_LOW <= ratio <= NEAR_HIGH


# (row, scenario, arm, kind). Kind None: the arm did not run (A5 on (c) to (g)), so not scored.
CLAIMS: tuple[tuple[int, str, str, Kind | None], ...] = (
  (1, 'a', 'A1', 'unbiased'),
  (2, 'a', 'A2', 'unbiased'),
  (3, 'a', 'A3', 'unbiased'),
  (4, 'a', 'A4', 'unbiased'),
  (5, 'a', 'A5', 'unbiased'),
  (6, 'a', 'A0', 'negative'),
  (7, 'a', 'A6', 'positive'),
  (8, 'b', 'A2', 'unbiased'),
  (9, 'b', 'A3', 'unbiased'),
  (10, 'b', 'A4', 'unbiased'),
  (11, 'b', 'A0', 'negative'),
  (12, 'b', 'A1', 'biased'),
  (13, 'b', 'A5', 'biased'),
  (14, 'b', 'A6', 'positive'),
  (15, 'c', 'A1', 'unbiased'),
  (16, 'c', 'A3', 'unbiased'),
  (17, 'c', 'A4', 'unbiased'),
  (18, 'c', 'A5', None),
  (19, 'c', 'A0', 'negative'),
  (20, 'c', 'A2', 'biased'),
  (21, 'c', 'A6', 'positive'),
  (22, 'd', 'A0', 'negative'),
  (23, 'd', 'A1', 'biased'),
  (24, 'd', 'A2', 'biased'),
  (25, 'd', 'A3', 'biased'),
  (26, 'd', 'A4', 'biased'),
  (27, 'd', 'A5', None),
  (28, 'd', 'A6', 'biased'),
  (29, 'e', 'A1', 'positive'),
  (30, 'e', 'A2', 'positive'),
  (31, 'e', 'A3', 'positive'),
  (32, 'e', 'A4', 'positive'),
  (33, 'e', 'A5', None),
  (34, 'e', 'A6', 'positive'),
  (35, 'e', 'A0', 'negative'),
  (36, 'f', 'A2', 'positive'),
  (37, 'f', 'A3', 'positive'),
  (38, 'f', 'A4', 'positive'),
  (39, 'f', 'A6', 'positive'),
  (40, 'f', 'A1', 'biased'),
  (41, 'f', 'A5', None),
  (42, 'f', 'A0', 'negative'),
  (43, 'g', 'A1', 'positive'),
  (44, 'g', 'A2', 'positive'),
  (45, 'g', 'A3', 'positive'),
  (46, 'g', 'A4', 'positive'),
  (47, 'g', 'A5', None),
  (48, 'g', 'A6', 'positive'),
  (49, 'g', 'A0', 'negative'),
)

# The memo's bundle table: (label from section 5, rows). Memo item 4 scores each one.
BUNDLES: tuple[tuple[str, tuple[int, ...]], ...] = (
  ('(a) "A1, A2, A3, A4, A5"', (1, 2, 3, 4, 5)),
  ('(b) "A2, A3, A4"', (8, 9, 10)),
  ('(b) "A1 and A5: direction uncertain."', (12, 13)),
  ('(c) "A1, A3, A4, A5"', (15, 16, 17, 18)),
  ('(d) "Some bias expected in every arm."', (22, 23, 24, 25, 26, 27, 28)),
  ('(e) "A1-A6: expected positive."', (29, 30, 31, 32, 33, 34)),
  ('(f) "A2, A3, A4 and A6: expected positive."', (36, 37, 38, 39)),
  ('(f) "A1 and A5: direction uncertain."', (40, 41)),
  ('(g) "A1-A6: expected positive."', (43, 44, 45, 46, 47, 48)),
)


def bundle_verdict(scores: list[str]) -> str:
  """Memo item 4: hit when all scored rows hit, miss when none hit, else partial.

  Rows 'not scored' count either way for nothing. A bundle with no scored row is 'not scored'.
  """
  scored = [s for s in scores if s != 'not scored']
  if not scored:
    return 'not scored'
  hits = scored.count('hit')
  if hits == len(scored):
    return 'hit'
  return 'miss' if hits == 0 else 'partial'
