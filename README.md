# arxivscrape

Tools to collect preprint metadata (arXiv, bioRxiv, medRxiv and 20 other servers) and to turn
paper full text into training text. There are two full-text routes: arXiv LaTeX source (CPU) and
OCR of PDFs with PaddleOCR-VL-1.8 (GPU).

```
harvest/   metadata harvesters (arXiv OAI-PMH, bioRxiv/medRxiv API, Crossref)  -> data/
latex/     arXiv LaTeX source -> clean text (RedPajama/LLaMA recipe), CPU only
ocr/       PaddleOCR-VL-1.8 PDF -> markdown, one vLLM server + pipeline per GPU
eval/      pilot sample, LaTeX ground truth, pdftotext baseline, quality metrics
bench/     capture and replay the OCR server's requests to benchmark it alone
data/ logs/ work/   outputs, caches, pilot data (git-ignored)
```

## Requirements

- Python 3 with `requests`, and `poppler-utils` (`pdftotext`, `pdfinfo`) for eval.
- OCR: Docker with the NVIDIA container runtime, plus the two PaddleOCR images (~46 GB together;
  pulled from Baidu's registry, which can be slow). Model weights (~2 GB) download on first start
  into `work/cache/`.

## 1. Metadata

```bash
harvest/run_all.sh                  # start/resume all harvesters in the background
python3 harvest/harvest.py status   # records and GB per source
tail -f logs/*.log
```

Output is `data/<source>/*.jsonl.gz`. Each harvester keeps a `state.json` and resumes after a kill.
Sources: arXiv (OAI-PMH, ~2.9M), bioRxiv and medRxiv (every version), and through Crossref:
SSRN, Research Square, Preprints.org, ChemRxiv, Authorea, TechRxiv, the OSF family (PsyArXiv,
SocArXiv, EarthArXiv, ...), Qeios and Cambridge Open Engage. The current year and month are always
refetched on re-run. `status` only counts completed years and months, so records already saved for
the current period don't appear in its totals.

## 2. arXiv full text: LaTeX source (recommended)

```bash
python3 latex/latex_clean.py <dir_of_paper_source_dirs> <out_dir>
```

For each paper this finds the main `.tex`, inlines `\input`, and drops comments, the preamble and
the bibliography. It also expands zero-argument macros. Measured at **178 papers/s per core**, which
is about 10 minutes for all of arXiv on 32 cores, and the math is exact.

**Not built yet: bulk download.** arXiv's source is only in the requester-pays S3 bucket
`s3://arxiv/src/`. That means an AWS account and ~5–6 TB of transfer; it's nearly free from
`us-east-1` and roughly $500 elsewhere. `eval/fetch_sources.py` fetches single papers for testing
only.

## 3. OCR (PDFs without LaTeX source)

```bash
ocr/serve.sh                          # one vLLM server per GPU (ports 8118+gpu), waits until ready
ocr/run.sh <pdf_dir> <out_dir>        # one pipeline container per GPU, PDFs sharded across them
ocr/stop.sh                           # stop everything
```

- Settings are environment variables documented in `ocr/common.sh`. The main ones are `GPU_IDS`
  (default: all GPUs), `WORKERS` (per GPU, default 8), `SERVER_MEM` and `PIPE_MEM` (Docker
  host-RAM caps), `CHUNK_PAGES` (default 32) and `GPU_MODE` (`runtime` or `gpus`; auto by default).
- Output per PDF: `<name>.md`, the document markdown with inline `\( \)` and display `\[ \]` LaTeX,
  HTML tables, and cross-page tables merged. Also `<name>.pages.json` (per-page markdown) and
  `run_stats.shard<k>.json`. Figures are not saved.
- Re-running resumes: PDFs that already have a `.md` are skipped.
- **Memory safety.** Every container has a hard RAM cap, long PDFs are processed in page chunks,
  and `run.sh` starts `ocr/mem_watchdog.sh`. The watchdog stops all OCR containers if host
  `MemAvailable` drops below `MEM_WATCHDOG_GB` (15 by default). On a shared node, uncapped runs have
  OOM-killed other people's processes before.
- Server config: `ocr/configs/vllm_server.yaml` (`gpu-memory-utilization: 0.6`). Without it the
  server reserves only a 4 GiB KV cache and throughput drops by about a quarter.

## 4. Evaluating OCR quality and speed

```bash
python3 eval/select_sample.py work/pilot 40 202611   # 200 papers, 5 subject groups, PDFs from the free GCS bucket
python3 eval/fetch_sources.py work/pilot 10          # LaTeX ground truth for 50 of them
eval/baseline_pdftotext.sh work/pilot                # page counts + pdftotext baseline
ocr/serve.sh && ocr/run.sh work/pilot/pdfs work/pilot/ocr
python3 eval/evaluate.py work/pilot work/pilot/ocr    # -> work/pilot/ocr/metrics.json
python3 eval/side_by_side.py work/pilot work/pilot/ocr   # -> samples.md (pdftotext vs OCR on math-heavy pages)
```

The metrics are throughput, failure, empty-page and repetition-loop rates, word recall against the
LaTeX source (for OCR and for pdftotext), and display-equation similarity against the source.

## 5. Benchmarking the OCR server alone

```bash
python3 bench/capture_proxy.py 8119 http://127.0.0.1:8118 work/bench/requests.jsonl &   # then point run.sh at :8119
bench/run_replay.sh work/bench/requests.jsonl <pages> --concurrency 256 --url <server urls, comma-separated>
```

`work/bench/requests.jsonl` holds 5,372 captured requests from 388 pages.

## Results so far (2026-12-08, 1× H100 80GB, shared node)

| | Measured |
|---|---|
| pdftotext | 588 pages/s on 32 cores |
| LaTeX cleaning | 178 papers/s per core |
| PaddleOCR-VL-1.8, full pipeline | 3.3 pages/s at the default 4 GiB KV cache, **4.35 pages/s** with `vllm_server.yaml` and 16 workers |
| OCR server alone (request replay) | ~3.9 pages/s; one page ≈ 14 requests of ~200 prompt + ~70 output tokens |
| OCR quality, 4 papers / 99 pages / 416 equations | word recall vs LaTeX 98.9% (pdftotext 98.2%); display equations: mean similarity 0.89, 77% ≥ 0.8, 95% ≥ 0.6; no empty or looping pages |
| Pilot sample | recent arXiv papers average 30 pages; 90% of pages use math fonts |

Why OCR is slow and what was tried:

- Each engine step takes 80–90 ms for only ~280 tokens, and the cost grows with the number of
  requests in flight. The GPU isn't saturated.
- Didn't help: more pipeline workers; a second server on the same GPU (+12%); turning off prefix
  caching and the multimodal cache plus async scheduling (worse, 2.3 pages/s); smaller crops.
- This node's H100 benchmarks at about half of normal (326 bf16 TFLOPS, 1.4 TB/s), with nvidia-smi
  showing "SW Power Cap: Active" at a 700 W limit. Re-measure on the new node.

Next steps:

1. Read plain-text blocks from the PDF text layer instead of the VLM. 48.5% of layout blocks have
   no math, so this roughly halves the requests.
2. Build the S3 source → `latex_clean.py` bulk pipeline so arXiv needs no OCR.
3. bioRxiv/medRxiv: use their JATS XML (S3 `biorxiv-src-monthly` / `medrxiv-src-monthly`), not OCR.
