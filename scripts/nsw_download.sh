#!/usr/bin/env bash
# Download the four Dehejia NSW files and record SHA-256 digests.
# Prints only digests-file creation and line counts, never file contents.
set -euo pipefail

base='https://users.nber.org/~rdehejia/data'
root="$(cd "$(dirname "$0")/.." && pwd)"
dest="$root/data/raw/nsw"
names=(nswre74_treated nswre74_control cps_controls psid_controls)

mkdir -p "$dest"
for name in "${names[@]}"; do
  out="$dest/$name.txt"
  if curl --fail --silent --show-error -o "$out" "$base/$name.txt"; then
    echo "resolved lower-case: $base/$name.txt"
  else
    upper="$(printf '%s' "$name" | tr '[:lower:]' '[:upper:]')"
    curl --fail --silent --show-error -o "$out" "$base/$upper.txt"
    echo "resolved upper-case: $base/$upper.txt"
  fi
done

(cd "$dest" && shasum -a 256 "${names[@]/%/.txt}" > SHA256SUMS)
echo "wrote $dest/SHA256SUMS"
for name in "${names[@]}"; do
  printf '%s %s\n' "$(wc -l < "$dest/$name.txt" | tr -d ' ')" "$name.txt"
done
