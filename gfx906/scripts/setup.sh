#!/bin/bash
# One-time setup of the gfx906 / ROCm 10.2 Python environment for this fork.
#
#   ROCM_HOME=/opt/rocm/core-10.2 gfx906/scripts/setup.sh
#
# Needs: ROCm 10.2 (runtime + rocBLAS with gfx906 kernels) at $ROCM_HOME, `uv`,
# and glibc >= 2.43 for the prebuilt wheels (Ubuntu 26.04; on older hosts run
# this inside the container from gfx906/docker, see gfx906/README.md).
#
# Downloads the prebuilt gfx906 torch / triton / RCCL / vLLM wheels published by
# ttdxq/gfx906-vllm (Apache-2.0), checks their SHA-256, and installs them into
# $GFX906_VENV with SGLang's Python dependencies and the gfx906 shims.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
WHEELS="${WHEELS:-$GFX906_REPO/.cache/gfx906-wheels}"
REL=https://github.com/ttdxq/gfx906-vllm/releases/download

[ -r "$ROCM_HOME/lib/libamdhip64.so" ] || { echo "ROCm 10.2 not found at ROCM_HOME=$ROCM_HOME" >&2; exit 1; }
command -v uv >/dev/null || { echo "install uv first: https://docs.astral.sh/uv/" >&2; exit 1; }

mkdir -p "$WHEELS"
fetch() {  # url sha256
  local f="$WHEELS/$(basename "${1//%2B/+}")"
  if [ ! -f "$f" ] || ! echo "$2  $f" | sha256sum -c --quiet - 2>/dev/null; then
    curl -fL --retry 3 -o "$f" "$1"
    echo "$2  $f" | sha256sum -c --quiet -
  fi
  echo "$f"
}
TORCH=$(fetch "$REL/rocm10.2-beta1-wheel/torch-2.15.0%2Brocm10.2.0.gfx906-cp311-cp311-linux_x86_64.whl" 969b3186c25905f5d6ec0408a73b54277eb33ba3d81ae1baa1f0772fba4287ed)
VISION=$(fetch "$REL/rocm10.2-beta1-wheel/torchvision-0.29.2%2Brocm10.2.0.gfx906-py3-none-linux_x86_64.whl" 180d7889359ac868f98fd4a1de170e45ced48b7dcbe1f057c15b27a45f4f5c94)
AUDIO=$(fetch "$REL/rocm10.2-beta1-wheel/torchaudio-2.11.1%2Brocm10.2.0.gfx906-py3-none-linux_x86_64.whl" fd557109703ac35b28e544dab31489bac93742d7cca5244bf744c953b80d346b)
TRITON=$(fetch "$REL/rocm10.2-beta1-wheel/triton-3.9.0%2Bgit0a6e13e6.rocm10.2.0-cp311-cp311-linux_x86_64.whl" 5c081a00f06b3e89e17a199260b38c18338435a03e8cce35b120b33e5af133d0)
RCCL=$(fetch "$REL/rocm10.2-beta1-wheel/rccl-gfx906-2.32.3-rocm10.2.tar.gz" b31691b1305d3fb015647d3d0d4d9a8e91cfe7133a4acc45f3707934798de670)
VLLM=$(fetch "$REL/rocm10.2-12/08/vllm-0.26.1rc1.dev6688%2Bg463ade6006.rocm102.gfx906-cp311-cp311-linux_x86_64.whl" 984d632738021ed20bb06283be07dc0c7131de0f81044e68f065a964e9c4b0a9)

[ -x "$GFX906_VENV/bin/python" ] || uv venv --python 3.11 "$GFX906_VENV"
uv pip install --python "$GFX906_VENV/bin/python" "$TORCH" "$VISION" "$AUDIO" "$TRITON"
uv pip install --python "$GFX906_VENV/bin/python" -r "$GFX906_REPO/gfx906/requirements-rocm102.txt"

mkdir -p "$GFX906_VENV/rccl"
tar -xzf "$RCCL" --no-same-owner --strip-components=1 -C "$GFX906_VENV/rccl"

# Only the compiled op library is used (GGUF MMVQ/MMQ/MoE kernels); vLLM itself
# is not installed.
mkdir -p "$GFX906_REPO/gfx906/kernels/vllm-gfx906"
"$GFX906_VENV/bin/python" - "$VLLM" "$GFX906_REPO/gfx906/kernels/vllm-gfx906" <<'EOF'
import sys, zipfile, os
whl, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(whl) as z:
    for n in z.namelist():
        if n == "vllm/_C.abi3.so":
            with open(os.path.join(out, "_C.abi3.so"), "wb") as f:
                f.write(z.read(n))
            break
    else:
        sys.exit("vllm/_C.abi3.so not found in " + whl)
EOF

SITE=$("$GFX906_VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
cp -r "$GFX906_REPO/gfx906/shims/sgl_kernel" "$GFX906_REPO/gfx906/shims/aiter" "$SITE/"

"$GFX906_VENV/bin/python" -c 'import torch; print("torch", torch.__version__, [torch.cuda.get_device_properties(i).gcnArchName for i in range(torch.cuda.device_count())])'
echo "setup done: source gfx906/scripts/env.sh, then gfx906/scripts/serve-qwen4.sh"
