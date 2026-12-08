# Shared settings for the OCR scripts (sourced, not run). Override any of them with env vars.

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${WORK:-$REPO/work}                  # caches, logs, outputs (git-ignored)
CACHE=${CACHE:-$WORK/cache}

REGISTRY=${REGISTRY:-ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle}
VLLM_IMAGE=${VLLM_IMAGE:-$REGISTRY/paddleocr-genai-vllm-server:paddleocr3.8-nvidia-gpu-vllm0.19.0}
PIPELINE_IMAGE=${PIPELINE_IMAGE:-$REGISTRY/paddleocr-vl:paddleocr3.8-nvidia-gpu}
SERVER_CONFIG=${SERVER_CONFIG:-$REPO/ocr/configs/vllm_server.yaml}

BASE_PORT=${BASE_PORT:-8118}              # server for GPU g listens on BASE_PORT+g
SERVER_MEM=${SERVER_MEM:-20g}             # host-RAM cap per vLLM server container
PIPE_MEM=${PIPE_MEM:-24g}                 # host-RAM cap per pipeline container
WORKERS=${WORKERS:-8}                     # pipeline worker processes per GPU
CHUNK_PAGES=${CHUNK_PAGES:-32}            # long PDFs are processed in chunks of this many pages
MEM_WATCHDOG_GB=${MEM_WATCHDOG_GB:-15}    # stop all OCR containers if host MemAvailable < this (0 = off)

# GPUs to use: GPU_IDS="0 1 2 3"; default is every GPU nvidia-smi can see.
if [ -z "${GPU_IDS:-}" ]; then
  GPU_IDS=$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')
fi
read -r -a GPUS <<< "$GPU_IDS"

# Docker GPU flags. Some hosts only work with the nvidia runtime (`--gpus` fails there with
# "couldn't find libnvidia-ml.so"); GPU_MODE=runtime|gpus forces one, auto prefers the runtime.
gpu_flags() {
  local mode=${GPU_MODE:-auto}
  if [ "$mode" = runtime ] || { [ "$mode" = auto ] && docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'; }; then
    echo "--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=$1"
  else
    echo "--gpus device=$1"
  fi
}
