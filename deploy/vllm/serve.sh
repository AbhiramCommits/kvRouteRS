#!/usr/bin/env bash
# Launch one vLLM worker with prefix caching for the kvRouteRS router.
#
#   PORT=8001 deploy/vllm/serve.sh
#
# To put several workers on one GPU, give each its own PORT and set KV_CACHE_BYTES
# so they do not all size their cache from the same free memory.
#
# VLLM_SERVER_DEV_MODE=1 adds /reset_prefix_cache, which the benchmarks use. Do
# not set it on a server that untrusted clients can reach.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"

args=(
  --port "$PORT"
  --enable-prefix-caching
  --enable-prompt-tokens-details
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
)
if [[ -n "${KV_CACHE_BYTES:-}" ]]; then
  args+=(--kv-cache-memory-bytes "$KV_CACHE_BYTES")
fi

exec vllm serve "$MODEL" "${args[@]}" "$@"
