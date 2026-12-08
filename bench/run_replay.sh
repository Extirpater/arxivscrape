#!/usr/bin/env bash
# Replay captured VLM requests against running OCR server(s) to measure server-side throughput
# without the PDF/layout pipeline. Capture requests first with bench/capture_proxy.py.
# usage: bench/run_replay.sh <requests.jsonl> <pages_in_capture> [replay.py options]
#   e.g. bench/run_replay.sh work/bench/requests.jsonl 388 --concurrency 256 \
#          --url http://127.0.0.1:8118/v1/chat/completions,http://127.0.0.1:8119/v1/chat/completions
set -euo pipefail
source "$(dirname "$0")/../ocr/common.sh"
CAP=$(cd "$(dirname "$1")" && pwd)/$(basename "$1"); PAGES=$2; shift 2
docker run --rm --name paddleocr-replay --ulimit nofile=65536:65536 --memory=8g --memory-swap=8g --network host \
  --mount "type=bind,source=$CAP,target=/requests.jsonl,readonly" \
  --mount "type=bind,source=$REPO/bench,target=/bench,readonly" \
  --entrypoint python3 "$VLLM_IMAGE" /bench/replay.py /requests.jsonl "$PAGES" "$@" 2>&1 | grep '^{'
