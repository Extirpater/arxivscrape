#!/usr/bin/env python3
"""PaddleOCR-VL-1.8 over a directory of PDFs. Runs inside the paddleocr-vl pipeline container
(see ocr/run.sh); recognition requests go to a vLLM server started by ocr/serve.sh.

  python run_paddle.py --pdf-dir /pdfs --out-dir /out --server-url http://127.0.0.1:8118/v1 \
      [--workers 8] [--shard 0 --num-shards 1] [--chunk-pages 32] [--limit N] [--list ids.txt]
  python run_paddle.py --warmup        # only download the layout model into the cache

Per PDF it writes <name>.md (document markdown, cross-page tables merged and headings re-levelled)
and <name>.pages.json (per-page markdown). Figures are not saved. PDFs that already have <name>.md
are skipped, so re-running resumes. Long PDFs are processed in --chunk-pages slices, so one huge
document can't take a worker's memory with it. Stats go to run_stats.shard<k>.json.
"""
import argparse
import json
import multiprocessing as mp
import os
import tempfile
import time
import traceback

PIPE = None
CHUNK = 32


def _page_markdown(res):
    md = getattr(res, "markdown", None)
    if isinstance(md, dict):
        return md.get("markdown_texts") or md.get("markdown_text") or ""
    return md or ""


def make_pipeline(server_url):
    from paddleocr import PaddleOCRVL
    return PaddleOCRVL(pipeline_version="v1.8", vl_rec_backend="vllm-server", vl_rec_server_url=server_url)


def init_worker(server_url, chunk):
    global PIPE, CHUNK
    PIPE = make_pipeline(server_url)
    CHUNK = chunk


def split_pdf(path, chunk, tmpdir):
    """Return ([pdf paths], n_pages). Splits into chunk-page files only when needed."""
    import pypdfium2 as pdfium
    src = pdfium.PdfDocument(path)
    n = len(src)
    if n <= chunk:
        src.close()
        return [path], n
    base = os.path.basename(path)[:-4]
    parts = []
    for i, start in enumerate(range(0, n, chunk)):
        dst = pdfium.PdfDocument.new()
        dst.import_pages(src, list(range(start, min(start + chunk, n))))
        p = os.path.join(tmpdir, f"{base}.part{i:04d}.pdf")
        dst.save(p)
        dst.close()
        parts.append(p)
    src.close()
    return parts, n


def document_markdown(results, page_mds):
    try:
        r = PIPE.restructure_pages(results, merge_tables=True, relevel_titles=True, concatenate_pages=True)
        if isinstance(r, (list, tuple)):
            md = "\n\n".join(p for p in (_page_markdown(x) for x in r) if p)
        else:
            md = _page_markdown(r) if r is not None else ""
        if md:
            return md
    except Exception:
        pass
    return "\n\n".join(page_mds)


def process_one(task):
    path, out_dir = task
    vid = os.path.basename(path)[:-4]
    t0 = time.time()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            parts, n_pages = split_pdf(path, CHUNK, tmp)
            results = []
            for part in parts:
                results.extend(PIPE.predict(part))
                if part != path:
                    os.remove(part)
        page_mds = [_page_markdown(r) for r in results]
        doc_md = document_markdown(results, page_mds)
        for name, data in ((f"{vid}.pages.json", json.dumps(page_mds, ensure_ascii=False)), (f"{vid}.md", doc_md)):
            tmp_path = os.path.join(out_dir, name + ".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(data)
            os.replace(tmp_path, os.path.join(out_dir, name))  # .md last: its presence marks "done"
        return {"vid": vid, "pages": len(results), "pdf_pages": n_pages, "chunks": len(parts),
                "seconds": time.time() - t0}
    except Exception as e:
        return {"vid": vid, "error": f"{e.__class__.__name__}: {e}", "trace": traceback.format_exc()[-1500:],
                "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--server-url", default="http://127.0.0.1:8118/v1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--chunk-pages", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--list", help="file with PDF basenames (without .pdf) to process")
    ap.add_argument("--warmup", action="store_true", help="download models into the cache and exit")
    a = ap.parse_args()

    if a.warmup:
        make_pipeline(a.server_url)
        print("warm-up done", flush=True)
        return

    os.makedirs(a.out_dir, exist_ok=True)
    pdfs = sorted(f for f in os.listdir(a.pdf_dir) if f.endswith(".pdf"))
    if a.list:
        keep = {l.strip() for l in open(a.list) if l.strip()}
        pdfs = [p for p in pdfs if p[:-4] in keep]
    # Largest first (balances the tail), then deal round-robin so every shard gets a similar mix.
    pdfs.sort(key=lambda p: -os.path.getsize(os.path.join(a.pdf_dir, p)))
    pdfs = pdfs[a.shard::a.num_shards]
    done_before = {f[:-3] for f in os.listdir(a.out_dir) if f.endswith(".md")}
    pdfs = [p for p in pdfs if p[:-4] not in done_before]
    if a.limit:
        pdfs = pdfs[:a.limit]
    print(f"shard {a.shard}/{a.num_shards}: {len(pdfs)} PDFs to do", flush=True)
    if not pdfs:
        return

    tasks = [(os.path.join(a.pdf_dir, p), a.out_dir) for p in pdfs]
    t0 = time.time()
    done = []
    with mp.get_context("spawn").Pool(a.workers, initializer=init_worker,
                                      initargs=(a.server_url, a.chunk_pages)) as pool:
        for i, r in enumerate(pool.imap_unordered(process_one, tasks, chunksize=1), 1):
            done.append(r)
            if "error" in r:
                print(f"[{i}/{len(tasks)}] {r['vid']} ERROR {r['error']}", flush=True)
            elif i % 10 == 0 or i == len(tasks):
                pages = sum(d.get("pages", 0) for d in done)
                el = time.time() - t0
                print(f"[{i}/{len(tasks)}] {pages} pages in {el:.0f}s = {pages / el:.2f} pages/s", flush=True)
    wall = time.time() - t0
    stats = {"shard": a.shard, "num_shards": a.num_shards, "wall_seconds": wall, "workers": a.workers,
             "chunk_pages": a.chunk_pages, "papers": len(tasks), "pages": sum(d.get("pages", 0) for d in done),
             "failures": [d for d in done if "error" in d], "docs": done}
    with open(os.path.join(a.out_dir, f"run_stats.shard{a.shard}.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(f"DONE shard {a.shard}: {stats['pages']} pages, {len(tasks)} papers, {wall:.0f}s wall, "
          f"{stats['pages'] / wall:.2f} pages/s, {len(stats['failures'])} failures", flush=True)


if __name__ == "__main__":
    main()
