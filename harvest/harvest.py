#!/usr/bin/env python3
"""Resumable metadata harvester for preprint servers.

Sources
  arxiv     arXiv OAI-PMH (metadataPrefix=arXiv), ~2.9M papers
  rxiv      bioRxiv / medRxiv via api.biorxiv.org (every version of every preprint)
  crossref  Other preprint servers via Crossref `posted-content` records, by DOI prefix
            (ChemRxiv, Research Square, Preprints.org, SSRN, OSF family, TechRxiv, ...)

Output: <repo>/data/<source>/*.jsonl.gz (override with HARVEST_DATA) (one JSON record per line). Each harvester keeps a
state.json next to its output and can be killed and re-run; it resumes where it left
off. Re-running later also picks up new papers (current month/year is always refetched;
arXiv needs `--restart` for a full refresh).

Usage
  python3 harvest/harvest.py arxiv
  python3 harvest/harvest.py rxiv --server biorxiv --workers 2
  python3 harvest/harvest.py rxiv --server medrxiv
  python3 harvest/harvest.py crossref                 # all configured prefixes
  python3 harvest/harvest.py crossref --only chemrxiv,techrxiv
  python3 harvest/harvest.py status
"""
import argparse
import datetime as dt
import gzip
import json
import os
import shutil
import sys
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("HARVEST_DATA", os.path.join(REPO, "data"))
MIN_FREE_GB = 10
USER_AGENT = "preprint-metadata-harvester/0.1 (bulk research harvest; python-requests)"

CROSSREF_PREFIXES = {
    # name: DOI prefix (Crossref type=posted-content under that prefix)
    "chemrxiv": "10.26434",
    "researchsquare": "10.21203",
    "preprints_org": "10.20944",
    "ssrn": "10.2139",
    "techrxiv": "10.36227",
    "authorea": "10.22541",
    "osf_preprints": "10.31219",
    "psyarxiv": "10.31234",
    "socarxiv": "10.31235",
    "eartharxiv": "10.31223",
    "engrxiv": "10.31224",
    "edarxiv": "10.35542",
    "metaarxiv": "10.31222",
    "lawarxiv": "10.31228",
    "sportrxiv": "10.31236",
    "africarxiv": "10.31730",
    "osf_other_10.31221": "10.31221",
    "osf_other_10.31237": "10.31237",
    "qeios": "10.32388",
    "cambridge_open_engage": "10.33774",
}

RXIV_START = {"biorxiv": dt.date(2013, 11, 1), "medrxiv": dt.date(2019, 6, 1)}


# ---------------------------------------------------------------- helpers

def log(src, msg):
    print(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} [{src}] {msg}", flush=True)


def check_disk():
    free_gb = shutil.disk_usage(DATA if os.path.isdir(DATA) else REPO).free / 1e9
    if free_gb < MIN_FREE_GB:
        sys.exit(f"Refusing to continue: only {free_gb:.1f} GB free (< {MIN_FREE_GB} GB)")


def load_state(path, default):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def save_state(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


class Fetcher:
    """requests wrapper with retries, Retry-After handling and a min interval between calls."""

    def __init__(self, src, min_interval=0.0):
        self.src = src
        self.min_interval = min_interval
        self._last = 0.0
        self._lock = threading.Lock()
        self.local = threading.local()

    def _session(self):
        if not hasattr(self.local, "s"):
            s = requests.Session()
            s.headers["User-Agent"] = USER_AGENT
            self.local.s = s
        return self.local.s

    def get(self, url, params=None, timeout=180, max_tries=12):
        delay = 5
        for attempt in range(1, max_tries + 1):
            with self._lock:
                wait = self._last + self.min_interval - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            try:
                r = self._session().get(url, params=params, timeout=timeout)
            except requests.RequestException as e:
                log(self.src, f"network error ({e.__class__.__name__}), retry {attempt} in {delay}s")
                time.sleep(delay)
                delay = min(delay * 2, 300)
                continue
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                ra = r.headers.get("Retry-After")
                wait = int(ra) if ra and ra.isdigit() else delay
                log(self.src, f"HTTP {r.status_code}, retry {attempt} in {wait}s")
                time.sleep(wait)
                delay = min(delay * 2, 300)
                continue
            raise RuntimeError(f"HTTP {r.status_code} for {r.url}: {r.text[:300]}")
        raise RuntimeError(f"giving up on {url} {params} after {max_tries} tries")


class WindowWriter:
    """Streams records to <final>.tmp and renames on commit, so files on disk are always complete."""

    def __init__(self, final_path):
        self.final = final_path
        self.tmp = final_path + ".tmp"
        self.f = gzip.open(self.tmp, "wt", encoding="utf-8")
        self.n = 0

    def write(self, rec):
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.n += 1

    def commit(self):
        self.f.close()
        os.replace(self.tmp, self.final)

    def abort(self):
        self.f.close()
        if os.path.exists(self.tmp):
            os.remove(self.tmp)


# ---------------------------------------------------------------- arXiv OAI-PMH

OAI = "{http://www.openarchives.org/OAI/2.0/}"
ARX = "{http://arxiv.org/OAI/arXiv/}"
OAI_URL = "https://oaipmh.arxiv.org/oai"


def _text(el):
    return " ".join("".join(el.itertext()).split()) if el is not None else None


def parse_arxiv_record(rec):
    header = rec.find(f"{OAI}header")
    out = {
        "oai_identifier": _text(header.find(f"{OAI}identifier")),
        "datestamp": _text(header.find(f"{OAI}datestamp")),
        "sets": [_text(s) for s in header.findall(f"{OAI}setSpec")],
    }
    if header.get("status") == "deleted":
        out["deleted"] = True
        return out
    meta = rec.find(f"{OAI}metadata/{ARX}arXiv")
    if meta is None:
        return out
    for child in meta:
        tag = child.tag.replace(ARX, "")
        if tag == "authors":
            out["authors"] = [
                {a.tag.replace(ARX, ""): _text(a) for a in author}
                for author in child.findall(f"{ARX}author")
            ]
        elif tag == "abstract":
            out[tag] = "".join(child.itertext()).strip()
        else:
            out[tag] = _text(child)
    return out


def harvest_arxiv(args):
    src = "arxiv"
    outdir = os.path.join(DATA, src)
    os.makedirs(outdir, exist_ok=True)
    state_path = os.path.join(outdir, "state.json")
    state = load_state(state_path, {"token": None, "page": 0, "records": 0, "done": False})
    if args.restart:
        state = {"token": None, "page": 0, "records": 0, "done": False}
    if state["done"]:
        log(src, f"already complete ({state['records']} records). Use --restart to re-harvest.")
        return
    f = Fetcher(src, min_interval=1.0)
    while True:
        check_disk()
        if state["token"]:
            params = {"verb": "ListRecords", "resumptionToken": state["token"]}
        else:
            params = {"verb": "ListRecords", "metadataPrefix": "arXiv"}
        r = f.get(OAI_URL, params=params)
        root = ET.fromstring(r.content)
        err = root.find(f"{OAI}error")
        if err is not None:
            raise RuntimeError(f"OAI error {err.get('code')}: {err.text}")
        lr = root.find(f"{OAI}ListRecords")
        recs = lr.findall(f"{OAI}record") if lr is not None else []
        page = state["page"] + 1
        w = WindowWriter(os.path.join(outdir, f"page-{page:06d}.jsonl.gz"))
        for rec in recs:
            w.write(parse_arxiv_record(rec))
        w.commit()
        tok_el = lr.find(f"{OAI}resumptionToken") if lr is not None else None
        token = (tok_el.text or "").strip() if tok_el is not None else ""
        state.update(page=page, records=state["records"] + w.n, token=token or None, done=not token)
        save_state(state_path, state)
        if page % 25 == 0 or not token:
            log(src, f"page {page}: {state['records']:,} records total")
        if not token:
            log(src, "DONE")
            return


# ---------------------------------------------------------------- bioRxiv / medRxiv

def month_windows(start, end):
    d = start.replace(day=1)
    while d <= end:
        nxt = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        yield d, min(nxt - dt.timedelta(days=1), end)
        d = nxt


def harvest_rxiv(args):
    server = args.server
    src = server
    outdir = os.path.join(DATA, src)
    os.makedirs(outdir, exist_ok=True)
    state_path = os.path.join(outdir, "state.json")
    state = load_state(state_path, {"done_windows": {}})
    lock = threading.Lock()
    today = dt.date.today()
    windows = [w for w in month_windows(RXIV_START[server], today)
               if f"{w[0]:%Y-%m}" not in state["done_windows"]]
    log(src, f"{len(windows)} monthly windows to fetch ({len(state['done_windows'])} already done)")
    f = Fetcher(src, min_interval=0.5)

    def do_window(win):
        start, end = win
        key = f"{start:%Y-%m}"
        check_disk()
        w = WindowWriter(os.path.join(outdir, f"{key}.jsonl.gz"))
        try:
            cursor, total, empty_retries = 0, None, 0
            while total is None or cursor < total:
                url = f"https://api.biorxiv.org/details/{server}/{start}/{end}/{cursor}"
                data = f.get(url).json()
                msg = data["messages"][0]
                if msg.get("status") != "ok":
                    if cursor == 0 and "no posts found" in msg.get("status", "").lower():
                        total = 0
                        break
                    raise RuntimeError(f"{key} cursor {cursor}: {msg}")
                total = int(msg["total"])
                coll = data.get("collection", [])
                if not coll:
                    empty_retries += 1
                    if empty_retries > 3:
                        log(src, f"WARNING {key}: empty page at cursor {cursor}/{total}, stopping window")
                        break
                    time.sleep(10)
                    continue
                for rec in coll:
                    rec["server"] = server
                    w.write(rec)
                cursor += len(coll)
            w.commit()
        except BaseException:
            w.abort()
            raise
        complete = end < today  # current month keeps growing; refetch it next run
        with lock:
            if complete:
                state["done_windows"][key] = w.n
            save_state(state_path, state)
        return key, w.n, total

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(do_window, w) for w in windows]
        for fut in as_completed(futs):
            key, n, total = fut.result()
            done += 1
            if n != total:
                log(src, f"WARNING {key}: got {n} records, API reported {total}")
            if done % 6 == 0 or done == len(windows):
                tot = sum(state["done_windows"].values())
                log(src, f"{done}/{len(windows)} windows this run; {tot:,} records in completed months")
    log(src, "DONE")


# ---------------------------------------------------------------- Crossref

def year_windows(first_year=2000):
    this_year = dt.date.today().year
    yield "pre2000", None, f"{first_year - 1}-12-31"
    for y in range(first_year, this_year):
        yield str(y), f"{y}-01-01", f"{y}-12-31"
    yield str(this_year), f"{this_year}-01-01", None  # open-ended, never marked done


def harvest_crossref(args):
    names = list(CROSSREF_PREFIXES)
    if args.only:
        names = [n.strip() for n in args.only.split(",")]
        unknown = [n for n in names if n not in CROSSREF_PREFIXES]
        if unknown:
            sys.exit(f"unknown crossref source(s): {unknown}. Known: {list(CROSSREF_PREFIXES)}")
    # Crossref public pool: 1 concurrent request, 5 req/s. Stay well under.
    f = Fetcher("crossref", min_interval=0.5)
    this_year = str(dt.date.today().year)
    for name in names:
        prefix = CROSSREF_PREFIXES[name]
        outdir = os.path.join(DATA, "crossref", name)
        os.makedirs(outdir, exist_ok=True)
        state_path = os.path.join(outdir, "state.json")
        state = load_state(state_path, {"prefix": prefix, "done_windows": {}})
        log(name, f"prefix {prefix}: starting ({len(state['done_windows'])} windows already done)")
        for key, frm, until in year_windows():
            if key in state["done_windows"]:
                continue
            check_disk()
            filt = ["type:posted-content"]
            if frm:
                filt.append(f"from-created-date:{frm}")
            if until:
                filt.append(f"until-created-date:{until}")
            w = WindowWriter(os.path.join(outdir, f"{key}.jsonl.gz"))
            try:
                cursor, total = "*", None
                while True:
                    r = f.get(f"https://api.crossref.org/prefixes/{prefix}/works",
                              params={"filter": ",".join(filt), "rows": 1000, "cursor": cursor})
                    msg = r.json()["message"]
                    total = msg.get("total-results", total)
                    items = msg.get("items", [])
                    if not items:
                        break
                    for it in items:
                        it["_source"] = name
                        w.write(it)
                    cursor = msg.get("next-cursor")
                    if not cursor:
                        break
                w.commit()
            except BaseException:
                w.abort()
                raise
            if total is not None and w.n != total:
                log(name, f"WARNING {key}: got {w.n}, Crossref reported {total}")
            if key != this_year:
                state["done_windows"][key] = w.n
            save_state(state_path, state)
            if w.n:
                log(name, f"{key}: {w.n:,} records")
        log(name, f"DONE: {sum(state['done_windows'].values()):,} records in completed years")
    log("crossref", "ALL DONE")


# ---------------------------------------------------------------- status

def status(args):
    def size(path):
        return sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(path) for fn in fns)

    rows = []
    for dirpath, _, files in sorted(os.walk(DATA)):
        if "state.json" not in files:
            continue
        st = load_state(os.path.join(dirpath, "state.json"), {})
        name = os.path.relpath(dirpath, DATA)
        if "records" in st:
            n, extra = st["records"], ("complete" if st.get("done") else f"page {st.get('page')}")
        else:
            n = sum(st.get("done_windows", {}).values())
            extra = f"{len(st.get('done_windows', {}))} windows done"
        rows.append((name, n, size(dirpath) / 1e9, extra))
    if not rows:
        print("nothing harvested yet")
        return
    print(f"{'source':38} {'records':>12} {'GB':>8}  progress")
    for name, n, gb, extra in rows:
        print(f"{name:38} {n:>12,} {gb:>8.2f}  {extra}")
    print(f"{'TOTAL':38} {sum(r[1] for r in rows):>12,} {sum(r[2] for r in rows):>8.2f}")
    print(f"disk free: {shutil.disk_usage(DATA if os.path.isdir(DATA) else REPO).free / 1e9:.0f} GB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("arxiv")
    a.add_argument("--restart", action="store_true", help="discard progress and re-harvest everything")
    a.set_defaults(fn=harvest_arxiv)
    r = sub.add_parser("rxiv")
    r.add_argument("--server", choices=["biorxiv", "medrxiv"], required=True)
    r.add_argument("--workers", type=int, default=1)
    r.set_defaults(fn=harvest_rxiv)
    c = sub.add_parser("crossref")
    c.add_argument("--only", help="comma-separated subset of: " + ",".join(CROSSREF_PREFIXES))
    c.set_defaults(fn=harvest_crossref)
    s = sub.add_parser("status")
    s.set_defaults(fn=status)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
