#!/bin/bash
# Serve Qwen4-35B-A3B (GGUF) on 2x gfx906 with tensor parallelism (TP=2).
#
#   MODEL=/models/Qwen4-35B-A3B-xxx.gguf PLE_DIR=/nvme/ple-cache gfx906/scripts/serve-qwen4.sh
#
# All weights except the n-gram (PLE) table live in VRAM.  The n-gram table is
# written once to PLE_DIR as a flat file (~19 GB per GPU) and streamed from it:
# each lookup reads its rows with pread and drops them from the page cache again,
# so the table takes no RAM. Put PLE_DIR on a fast NVMe drive.
# Runs inside the glibc-2.43 container unless NO_CONTAINER=1.
#
# KVCACHE_DIR=/nvme/kvcache: hierarchical prefix cache. Prefixes evicted from VRAM
# move to pinned host RAM (KVCACHE_HOST_GB per GPU, default 3) and are written to
# KVCACHE_DIR (cap KVCACHE_MAX_SIZE, default 100G; keeps KVCACHE_MIN_FREE, default
# 50G, free on the drive), so a repeated long prompt skips most of its prefill,
# also after a restart. Expire unused pages with gfx906/scripts/kvcache-cleanup.sh.
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL:?set MODEL to the .gguf file}"
: "${PLE_DIR:?set PLE_DIR to a directory on a fast drive for the n-gram table}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
MEM_FRAC="${MEM_FRAC:-0.85}"
CTX="${CTX:-8192}"
# Decode HIP graphs on; prefill graphs off (not validated on gfx906).
if [ "${GRAPHS:-1}" = "1" ]; then
  GRAPH_FLAGS="--disable-prefill-cuda-graph"
else
  GRAPH_FLAGS="--disable-decode-cuda-graph --disable-prefill-cuda-graph"
fi
# The n-gram table streams from the file on every lookup (no page cache kept in RAM);
# the heap that startup freed goes back to the OS once before serving.
CMD="SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK=1 SGLANG_LOGPROB_CHUNK_SIZE=\${SGLANG_LOGPROB_CHUNK_SIZE:-256} \
SGLANG_QWEN4_PLE_FILE_STREAM=\${SGLANG_QWEN4_PLE_FILE_STREAM:-1} SGLANG_MALLOC_TRIM_AFTER_INIT=\${SGLANG_MALLOC_TRIM_AFTER_INIT:-1} \
exec python -m sglang.launch_server \
  --model-path '$MODEL' --served-model-name '$SERVED_NAME' \
  --host $HOST --port $PORT --tp 2 \
  --attention-backend triton --dtype float16 --mem-fraction-static $MEM_FRAC \
  --context-length $CTX \
  --reasoning-parser ${REASONING_PARSER:-qwen3} --tool-call-parser ${TOOL_CALL_PARSER:-qwen3_coder} \
  --ple-offload-embedding --ple-offload-backend file --ple-offload-dir '$PLE_DIR' \
  $GRAPH_FLAGS ${EXTRA:-}"
if [ -n "${KVCACHE_DIR:-}" ]; then
  mkdir -p "$KVCACHE_DIR"
  CMD="SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR='$KVCACHE_DIR' \
SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE=${KVCACHE_MAX_SIZE:-100G} \
SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE=${KVCACHE_MIN_FREE:-50G} $CMD \
  --enable-hierarchical-cache --hicache-size ${KVCACHE_HOST_GB:-3} \
  --hicache-storage-backend file --hicache-io-backend direct"
  export KVCACHE_DIR
fi
if [ "${NO_CONTAINER:-0}" = "1" ]; then
  source "$HERE/env.sh"
  eval "$CMD"
else
  export MODEL_DIR="$(dirname "$MODEL")" PLE_DIR NAME="${NAME:-sglang-qwen4}"
  exec "$HERE/in-container.sh" "$CMD"
fi
