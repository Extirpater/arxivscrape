#!/usr/bin/env bash
# Page counts and the pdftotext baseline for a sample (needs poppler-utils).
# usage: eval/baseline_pdftotext.sh <sample_dir>   -> <sample_dir>/pages.txt, <sample_dir>/out_pdftotext/
set -euo pipefail
D=$1; mkdir -p "$D/out_pdftotext"
for f in "$D"/pdfs/*.pdf; do echo "$(basename "$f") $(pdfinfo "$f" 2>/dev/null | awk '/^Pages:/{print $2}')"; done > "$D/pages.txt"
start=$(date +%s.%N)
ls "$D"/pdfs/*.pdf | xargs -P "$(nproc)" -I{} sh -c 'pdftotext -layout "$1" "$2/out_pdftotext/$(basename "$1" .pdf).txt" 2>/dev/null || echo "FAIL $1"' _ {} "$D"
awk -v s="$start" -v e="$(date +%s.%N)" '{p+=$2} END{printf "%d PDFs, %d pages, pdftotext %.0f pages/s on %d cores\n", NR, p, p/(e-s), '"$(nproc)"'}' "$D/pages.txt"
