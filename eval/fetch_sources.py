#!/usr/bin/env python3
"""Download arXiv LaTeX source (e-print) for a subset of the pilot sample, as ground truth.

Usage: python3 eval/fetch_sources.py <sample_dir> [per_group]
Each paper is extracted into <sample_dir>/src/<id_v>/ (only .tex/.bbl/.sty kept).
"""
import gzip
import io
import json
import os
import sys
import tarfile
import time
from collections import defaultdict

import requests

UA = {"User-Agent": "preprint-ocr-pilot/0.1 (research; python-requests)"}
KEEP = (".tex", ".sty", ".cls", ".def", ".macros")


def main():
    pilot = sys.argv[1]
    per_group = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    sample = [json.loads(l) for l in open(os.path.join(pilot, "sample.jsonl"))]
    by_group = defaultdict(list)
    for s in sample:
        by_group[s["group"]].append(s)
    chosen = [s for g in by_group.values() for s in g[:per_group]]
    srcroot = os.path.join(pilot, "src")
    os.makedirs(srcroot, exist_ok=True)
    ok = 0
    for s in chosen:
        vid = s["pdf"][:-4]
        dest = os.path.join(srcroot, vid)
        if os.path.isdir(dest) and os.listdir(dest):
            ok += 1
            continue
        r = requests.get(f"https://arxiv.org/e-print/{vid}", headers=UA, timeout=120)
        time.sleep(3)
        if r.status_code != 200:
            print(f"{vid}: HTTP {r.status_code}")
            continue
        data = r.content
        os.makedirs(dest, exist_ok=True)
        try:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
                members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(KEEP)]
                tf.extractall(dest, members=members, filter="data")
        except tarfile.ReadError:
            # single gzipped .tex file (or a PDF-only submission)
            try:
                raw = gzip.decompress(data)
            except OSError:
                raw = data
            if raw[:4] == b"%PDF":
                print(f"{vid}: PDF-only submission, no LaTeX")
                os.rmdir(dest)
                continue
            with open(os.path.join(dest, "main.tex"), "wb") as f:
                f.write(raw)
        ok += 1
    print(f"sources: {ok}/{len(chosen)}")


if __name__ == "__main__":
    main()
