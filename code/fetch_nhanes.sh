#!/usr/bin/env bash
# Download the NHANES PHQ-9 (DPQ) and demographics (DEMO) files.
# NHANES public-use files are public domain (CDC/NCHS). Files go to data/.
# Each file is checked to be a SAS transport (XPORT) file, not an HTML error page, and its sha256 is written to
# data/SHA256SUMS; the committed copy of the expected sums is code/nhanes-sha256.txt (compare with --check).
# Cycles: 2005-06 (D) .. 2017-18 (J) and 2021-23 (L). The 2017-March 2020 pre-pandemic file (P_DPQ) is NOT used:
# it contains the 2017-18 participants (DPQ_J) again, so pooling it with J would count them twice.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dest="$here/data"; mkdir -p "$dest"
base="https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
cycles="2005:D 2007:E 2009:F 2011:G 2013:H 2015:I 2017:J 2021:L"
for c in $cycles; do
  yr="${c%%:*}"; s="${c##*:}"
  for f in DPQ DEMO; do
    out="$dest/${f}_${s}.xpt"
    if [ ! -s "$out" ]; then
      curl -fsSL --retry 3 -A "Mozilla/5.0 (research download)" -o "$out.part" "$base/$yr/DataFiles/${f}_${s}.xpt"
      mv "$out.part" "$out"
    fi
    head -c 80 "$out" | grep -q "HEADER RECORD\*\*\*\*\*\*\*LIBRARY HEADER RECORD" \
      || { echo "NOT AN XPORT FILE: $out" >&2; exit 1; }
  done
done
( cd "$dest" && shasum -a 256 DPQ_*.xpt DEMO_*.xpt > SHA256SUMS )
if [ "${1:-}" = "--check" ]; then
  expected="${NHANES_SHA_EXPECTED:-$here/code/nhanes-sha256.txt}"
  if diff "$expected" "$dest/SHA256SUMS"; then echo "sha256 match the committed list"; else echo "SHA256 MISMATCH" >&2; exit 2; fi
fi
cat "$dest/SHA256SUMS"
