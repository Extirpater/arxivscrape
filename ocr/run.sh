#!/usr/bin/env bash
# OCR every PDF in a directory using all GPUs: one pipeline container per GPU, each taking a shard
# of the PDFs and sending recognition requests to its own GPU's server (start them with serve.sh).
# Re-running resumes: PDFs that already have <name>.md in the output directory are skipped.
# usage: ocr/run.sh <pdf_dir> <out_dir>      (settings: see ocr/common.sh)
set -euo pipefail
source "$(dirname "$0")/common.sh"
[ $# -eq 2 ] || { echo "usage: $0 <pdf_dir> <out_dir>" >&2; exit 2; }
PDF_DIR=$(cd "$1" && pwd)
OUT=$(mkdir -p "$2" && cd "$2" && pwd)
mkdir -p "$CACHE/pipeline" "$WORK/logs"

pipe_run() {  # pipe_run <name> <gpu> <python args...>
  local name=$1 g=$2; shift 2
  docker rm -f "$name" >/dev/null 2>&1 || true
  # shellcheck disable=SC2046
  docker run --rm --name "$name" --memory="$PIPE_MEM" --memory-swap="$PIPE_MEM" \
    $(gpu_flags "$g") --network host --user 0:0 \
    --env HOME=/cache --env PADDLE_PDX_MODEL_SOURCE=bos --env PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    --mount "type=bind,source=$CACHE/pipeline,target=/cache" \
    --mount "type=bind,source=$PDF_DIR,target=/pdfs,readonly" \
    --mount "type=bind,source=$REPO/ocr,target=/ocr,readonly" \
    --mount "type=bind,source=$OUT,target=/out" \
    --entrypoint python "$PIPELINE_IMAGE" "$@"
}

WD_PID=""
if [ "$MEM_WATCHDOG_GB" -gt 0 ]; then
  bash "$REPO/ocr/mem_watchdog.sh" "$MEM_WATCHDOG_GB" >> "$WORK/logs/watchdog.log" 2>&1 &
  WD_PID=$!
fi
cleanup() { [ -n "$WD_PID" ] && kill "$WD_PID" 2>/dev/null || true; }
trap cleanup EXIT

# Download the layout model once before the shards start, so they don't race on the cache.
pipe_run paddleocr-pipe-warmup "${GPUS[0]}" /ocr/run_paddle.py --warmup \
  > "$WORK/logs/pipe-warmup.log" 2>&1 || { echo "warm-up failed; see $WORK/logs/pipe-warmup.log" >&2; exit 1; }

N=${#GPUS[@]}; k=0; pids=()
for g in "${GPUS[@]}"; do
  pipe_run "paddleocr-pipe-$g" "$g" /ocr/run_paddle.py --pdf-dir /pdfs --out-dir /out \
    --workers "$WORKERS" --chunk-pages "$CHUNK_PAGES" \
    --server-url "http://127.0.0.1:$(($BASE_PORT + g))/v1" --shard "$k" --num-shards "$N" \
    > "$WORK/logs/pipe-$g.log" 2>&1 &
  pids+=($!); k=$((k + 1))
done
echo "running $N shard(s); progress: grep -h '^\[' $WORK/logs/pipe-*.log | tail"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
grep -h "^DONE" "$WORK"/logs/pipe-[0-9]*.log || true
exit $fail
