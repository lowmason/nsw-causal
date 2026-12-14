#!/usr/bin/env bash
# Decide whether a pull request is docs-only or needs the full code checks.
#
# Usage: classify_changes.sh <base-ref> [head-ref]   (compares <base-ref>...<head-ref>, head HEAD)
# Prints one reason line per file that forces the full checks, then `code=true` or `code=false`.
#
# Docs-only means every changed file is Markdown and no file under tests/, src/, scripts/ or
# notebooks/ names it. Tests read some Markdown (the spec, DEVIATIONS.md, ACCESS_LOG.md, results
# files), so a change to one of those still runs the full suite.
set -euo pipefail

base="${1:?usage: classify_changes.sh <base-ref> [head-ref]}"
head="${2:-HEAD}"
code=false

while IFS= read -r path; do
  [[ -z "$path" ]] && continue
  if [[ "$path" != *.md ]]; then
    echo "not Markdown: $path"
    code=true
    continue
  fi
  name="$(basename "$path")"
  readers="$(grep -rlF -- "$name" tests src scripts notebooks 2>/dev/null || true)"
  if [[ -n "$readers" ]]; then
    echo "Markdown read by code: $path (named in $(echo "$readers" | head -1))"
    code=true
  fi
done < <(git diff --name-only "$base"..."$head")

echo "code=$code"
