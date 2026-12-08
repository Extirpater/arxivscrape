#!/usr/bin/env python3
"""Pick a category-balanced sample of recent arXiv papers and download their PDFs.

Usage: python3 eval/select_sample.py <sample_dir> [per_group] [yyyymm]
Writes <sample_dir>/sample.jsonl and PDFs into <sample_dir>/pdfs/.
"""
import calendar
import json
import os
import random
import sys
import time
import xml.etree.ElementTree as ET

import requests

GROUPS = {
    "math": ["math.AP", "math.PR", "math.NT", "math.AG", "math.CO", "math.OC", "math.DG"],
    "physics_theory": ["hep-th", "gr-qc", "quant-ph", "hep-ph"],
    "cs_ml": ["cs.LG", "cs.CL", "cs.CV", "cs.AI"],
    "phys_science": ["cond-mat.mtrl-sci", "cond-mat.str-el", "astro-ph.GA", "astro-ph.CO", "physics.flu-dyn"],
    "bio_stat_econ": ["q-bio.NC", "q-bio.QM", "q-bio.PE", "stat.ME", "stat.ML", "econ.EM"],
}
ATOM = "{http://www.w3.org/2005/Atom}"
ARX = "{http://arxiv.org/schemas/atom}"
UA = {"User-Agent": "preprint-ocr-pilot/0.1 (research; python-requests)"}


def query_group(cats, month):
    y, m = month[:4], month[4:]
    last = calendar.monthrange(int(y), int(m))[1]
    q = "(" + " OR ".join(f"cat:{c}" for c in cats) + f") AND submittedDate:[{y}{m}010000 TO {y}{m}{last}2359]"
    for attempt in range(5):
        r = requests.get("https://export.arxiv.org/api/query",
                         params={"search_query": q, "start": 0, "max_results": 300,
                                 "sortBy": "submittedDate", "sortOrder": "descending"},
                         headers=UA, timeout=120)
        if r.status_code == 200:
            break
        time.sleep(10 * (attempt + 1))
    r.raise_for_status()
    out = []
    for e in ET.fromstring(r.content).findall(f"{ATOM}entry"):
        vid = e.find(f"{ATOM}id").text.rsplit("/abs/", 1)[1]  # e.g. 2611.01234v2
        prim = e.find(f"{ARX}primary_category").get("term")
        if prim in cats:
            out.append({"id_v": vid, "primary": prim,
                        "title": " ".join(e.find(f"{ATOM}title").text.split())})
    return out


def download(rec, pdfdir):
    base, v = rec["id_v"].rsplit("v", 1)
    yymm = base.split(".")[0]
    for ver in range(int(v), 0, -1):
        name = f"{base}v{ver}.pdf"
        url = f"https://storage.googleapis.com/arxiv-dataset/arxiv/arxiv/pdf/{yymm}/{name}"
        r = requests.get(url, headers=UA, timeout=120)
        if r.status_code == 200 and r.content[:4] == b"%PDF":
            with open(os.path.join(pdfdir, name), "wb") as f:
                f.write(r.content)
            return name, len(r.content)
    return None, 0


def main():
    pilot = sys.argv[1]
    per_group = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    month = sys.argv[3] if len(sys.argv) > 3 else "202611"
    pdfdir = os.path.join(pilot, "pdfs")
    os.makedirs(pdfdir, exist_ok=True)
    rng = random.Random(0)
    sample, seen = [], set()
    for g, cats in GROUPS.items():
        cands = [c for c in query_group(cats, month) if c["id_v"].rsplit("v", 1)[0] not in seen]
        rng.shuffle(cands)
        got = 0
        for c in cands:
            if got >= per_group:
                break
            name, size = download(c, pdfdir)
            if not name:
                continue
            c.update(group=g, pdf=name, pdf_bytes=size)
            seen.add(c["id_v"].rsplit("v", 1)[0])
            sample.append(c)
            got += 1
        print(f"{g}: {got} papers ({len(cands)} candidates)", flush=True)
        time.sleep(3)  # arXiv API etiquette: >= 3 s between queries
    with open(os.path.join(pilot, "sample.jsonl"), "w") as f:
        for s in sample:
            f.write(json.dumps(s) + "\n")
    print(f"total {len(sample)} papers, {sum(s['pdf_bytes'] for s in sample)/1e6:.0f} MB")


if __name__ == "__main__":
    main()
