#!/bin/bash
# Run a command in an Ubuntu 26.04 container (glibc 2.43, needed by the prebuilt
# ROCm 10.2 gfx906 wheels) with the GPUs, the repo, ROCm and the model mounted
# at their host paths.  Build the image once:
#   docker build -t sglang-gfx906-base:26.04 gfx906/docker
# then e.g.
#   MODEL_DIR=/models gfx906/scripts/in-container.sh 'gfx906/scripts/setup.sh'
#
# MEM_LIMIT caps the container's host RAM (default 44g) so a runaway pinned
# allocation is OOM-killed instead of freezing the machine.
set -eu
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ROCM_HOME="${ROCM_HOME:-/opt/rocm/core-10.2}"
MOUNTS=(-v "$REPO:$REPO" -v "$ROCM_HOME:$ROCM_HOME:ro")
[ -n "${MODEL_DIR:-}" ] && MOUNTS+=(-v "$MODEL_DIR:$MODEL_DIR:ro")
[ -n "${PLE_DIR:-}" ] && mkdir -p "$PLE_DIR" && MOUNTS+=(-v "$PLE_DIR:$PLE_DIR")
[ -n "${KVCACHE_DIR:-}" ] && mkdir -p "$KVCACHE_DIR" && MOUNTS+=(-v "$KVCACHE_DIR:$KVCACHE_DIR")
[ -d "$HOME/.local/share/uv/python" ] && MOUNTS+=(-v "$HOME/.local/share/uv/python:$HOME/.local/share/uv/python:ro")
GROUPS_ARGS=()
for g in video render; do
  gid=$(getent group "$g" | cut -d: -f3 || true)
  [ -n "$gid" ] && GROUPS_ARGS+=(--group-add "$gid")
done
exec docker run --rm --name "${NAME:-sglang-gfx906-$$}" \
  --network host --ipc=host --ulimit core=0 \
  --memory "${MEM_LIMIT:-44g}" --memory-swap "${MEM_LIMIT:-44g}" \
  --device=/dev/kfd --device=/dev/dri "${GROUPS_ARGS[@]}" \
  "${MOUNTS[@]}" ${EXTRA_DOCKER_ARGS:-} \
  -e ROCM_HOME="$ROCM_HOME" -e HOME="$REPO/.cache/home" -w "$REPO" \
  "${IMAGE:-sglang-gfx906-base:26.04}" \
  bash -c "source gfx906/scripts/env.sh && $*"
