#!/usr/bin/env bash
# Start one PaddleOCR-VL vLLM server per GPU (port BASE_PORT+gpu) and wait until all are ready.
# usage: ocr/serve.sh            (settings: see ocr/common.sh)
set -euo pipefail
source "$(dirname "$0")/common.sh"
mkdir -p "$CACHE/vlm" "$WORK/logs"
chown 1000:1000 "$CACHE/vlm" 2>/dev/null || true   # the server image runs as uid 1000

start_one() {
  local g=$1 port=$(($BASE_PORT + $1)) name=paddleocr-vlm-$1
  docker rm -f "$name" >/dev/null 2>&1 || true
  # shellcheck disable=SC2046
  docker run -d --rm --name "$name" --memory="$SERVER_MEM" --memory-swap="$SERVER_MEM" \
    $(gpu_flags "$g") --network host -e PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    --mount "type=bind,source=$CACHE/vlm,target=/home/paddleocr/.paddlex" \
    --mount "type=bind,source=$SERVER_CONFIG,target=/backend.yaml,readonly" \
    "$VLLM_IMAGE" paddleocr genai_server --model_name PaddleOCR-VL-1.8-0.9B \
      --host 127.0.0.1 --port "$port" --backend vllm --backend_config /backend.yaml >/dev/null
  (docker logs -f "$name" > "$WORK/logs/server-$g.log" 2>&1 &)
}

wait_ready() {
  local g=$1 port=$(($BASE_PORT + $1))
  for _ in $(seq 1 240); do
    if curl -sf -m 3 "http://127.0.0.1:$port/v1/models" >/dev/null; then
      echo "GPU $g: server ready on :$port"; return 0
    fi
    if ! docker ps -q -f "name=^paddleocr-vlm-$g\$" | grep -q .; then
      echo "GPU $g: server exited; see $WORK/logs/server-$g.log" >&2; return 1
    fi
    sleep 5
  done
  echo "GPU $g: server not ready after 20 min" >&2; return 1
}

# Start the first server alone so the model download into the shared cache isn't raced.
start_one "${GPUS[0]}"
wait_ready "${GPUS[0]}"
for g in "${GPUS[@]:1}"; do start_one "$g"; done
for g in "${GPUS[@]:1}"; do wait_ready "$g"; done
