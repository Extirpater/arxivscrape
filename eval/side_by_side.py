#!/usr/bin/env python3
"""Write samples.md: the most equation-dense page of a few papers, pdftotext vs PaddleOCR.

Usage: python3 eval/side_by_side.py <sample_dir> <ocr_out_dir> [n_papers]   (writes <ocr_out_dir>/samples.md)
"""
import json
import os
import re
import sys

P = sys.argv[1]
OCR = sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 4
CHARS = 1400

sample = [json.loads(l) for l in open(os.path.join(P, "sample.jsonl"))]
cands = []
for s in sample:
    vid = s["pdf"][:-4]
    pj = os.path.join(OCR, f"{vid}.pages.json")
    if not os.path.exists(pj):
        continue
    pages = json.load(open(pj))
    for i, pg in enumerate(pages):
        n_eq = len(re.findall(r"\\\[", pg)) + len(re.findall(r"\$\$", pg)) // 2
        cands.append((n_eq, s["group"], vid, i, pg))

# the densest page per group, so samples span different fields
seen, picks = set(), []
for c in sorted(cands, key=lambda c: -c[0]):
    if c[1] not in seen:
        seen.add(c[1])
        picks.append(c)
    if len(picks) >= N:
        break

out = ["# Side-by-side: pdftotext vs PaddleOCR-VL-1.8\n",
       f"Most equation-dense page of one paper per subject group; first {CHARS} characters of each.\n"]
for n_eq, group, vid, i, pg in picks:
    pt_pages = open(os.path.join(P, "out_pdftotext", f"{vid}.txt"), encoding="utf-8", errors="ignore").read().split("\f")
    pt = pt_pages[i] if i < len(pt_pages) else ""
    pt = re.sub(r"[ \t]{3,}", "  ", pt)
    out.append(f"\n## {vid} ({group}), page {i + 1}: {n_eq} display equations\n")
    out.append("### pdftotext\n```text\n" + pt.strip()[:CHARS] + "\n```\n")
    out.append("### PaddleOCR-VL-1.8\n```markdown\n" + pg.strip()[:CHARS] + "\n```\n")
open(os.path.join(OCR, "samples.md"), "w").write("\n".join(out))
print(f"wrote samples.md with {len(picks)} pages")
