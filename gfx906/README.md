# SGLang on gfx906 (MI50 / MI60 / Radeon Pro VII / Radeon VII), ROCm 10.2

This branch runs **Qwen4-35B-A3B (GGUF)** with SGLang on two 16 GB gfx906 GPUs
(tensor parallel, TP=2), on ROCm 10.2. gfx906 has been dropped by upstream ROCm,
PyTorch, Triton and SGLang; this fork adds what is needed to run there again.

> **Status: working, still being tuned.** Plain decoding and MTP speculative
> decoding both give correct output. With MTP, code generation runs at ~103-107 tok/s;
> free prose at ~75-81 tok/s (see [MTP](#mtp-speculative-decoding)).

## Measured

2x Radeon Pro VII (16 GB, gfx906), power-capped at 90 W each, Xeon E5-2680 v4,
model `Qwen4-35B-A3B-abliterated-Mix-31G.gguf`, fp16 activations, decode HIP graphs on,
64k context, batch 1, cards capped at 90 W:

| | |
|---|---|
| Decode, plain, 512 tokens (essay prompt) | **62 tok/s** (before the Q8_0 / HC kernels below) |
| Decode, MTP (2 draft tokens), essay prompt | **75-81 tok/s** (accept length ~1.9) |
| Decode, MTP (2 draft tokens), coding prompt | **103-107 tok/s** end to end (accept length ~2.5) |
| Prefill | ~680 tok/s at 2k tokens, ~780 at 8k, 32k tokens in ~40 s; later turns reuse the cached prefix |
| Long context | needle at 32k tokens found at depth 0.4 and 0.7 |
| VRAM per GPU (weights) | 9.71 GB; KV cache 77k tokens at `MEM_FRAC=0.90` |
| Host RAM for the 20B-parameter n-gram table | none pinned: file on NVMe, page cache |

Correctness checks used so far: exact answers on short factual/arithmetic prompts,
coherent long generations, prompt-logprob perplexity on a reference text, tool calls
(qwen3_coder parser), the reasoning/content split with thinking on and off, and
answers in English, German and Arabic. Kernels are checked against fp32 references
(`gfx906/tests`), and a 32k-token needle retrieval passes. Not yet validated: batch > 2.

## What this fork changes

GGUF on gfx906
- GGUF matmuls and MoE use the compiled gfx906 MMVQ/MMQ/MoE kernels from
  [ttdxq/gfx906-vllm](https://github.com/ttdxq/gfx906-vllm) (loaded through the
  `sgl_kernel` shim, `SGLANG_GFX906_GGUF_LIB`); same-type shards of fused
  projections run as one kernel.
- Fixes in the GGUF loader: BF16 tensors arriving as raw bytes (PLE key/value and
  QSA indexer were ~1000x off), tokenizer control-token ids, Qwen4 name maps,
  packed expert tensors now follow the name map.

Qwen4 on gfx906
- The n-gram (PLE) table is read from a file on disk instead of VRAM or pinned RAM.
  gfx906 cannot read pageable host memory from a kernel (no HMM), so rows are
  staged into a static device buffer before each decode graph replay.
- QSA indexer and state caches follow the model dtype (fp16; gfx906 has no bf16
  math); QSA sparse-attention block sizes fit gfx906's 64 KB LDS.
- Triton kernels for M=1..16 decode GEMV, router top-k, activation and MoE weighted
  sum (`python/sglang/kernels/ops/gfx906_ops.py`,
  `python/sglang/kernels/ops/gemm/gfx906_gemv.py`), and a HIP hyper-connection mix
  for 1-8 rows (`kernels/jit/csrc/gemm/hc_mix_gfx906.cuh`). gfx906 has no float
  atomics and rocBLAS is very slow at M=1, which dominated decode before these.
- TP=2 all-reduce through pinned host memory
  (`srt/distributed/device_communicators/host_staged_all_reduce.py`): without GPU
  P2P, RCCL takes ~50 us per decode-sized all-reduce; this one-shot kernel takes
  14-17 us and is captured in the decode graphs. Tensors over 128 KiB (prefill) stay
  on RCCL; `SGLANG_GFX906_HOST_ALLREDUCE=0` turns it off.
- The GGUF tokenizer keeps `<think>`, `<tool_call>` and the other bare markup tags
  decodable, so the qwen3 reasoning parser and qwen3_coder tool parser work.
- 1-D positions take the Triton mrope path.
- Prefill MoE (64+ tokens) runs the grouped gfx906 MMQ kernels on expert-sorted
  tokens instead of one vector-kernel pass per token (3.7-5.7x per MoE layer). Its
  activations are quantized with a block sum of the int8 values themselves
  (`quantize_q8_1` in `gfx906_ops.py`), which keeps the Q4_K MMQ error at the vector
  kernel's level (the stock quantizer's float sum made it 2.4x larger).
- QSA indexer decode scoring without TileLang is a Triton kernel that reads only
  keys below each row's length; the torch fallback scored the whole max-context
  width in every captured step (+2.8 ms per MTP step at 64k context).

MTP draft
- The GGUF's embedded MTP block (`blk.40`) loads as the NEXTN draft
  (`Qwen4ExpForCausalLMMTP`), sharing the target's embedding and quantized LM head.
- Verify batches of 2-4 tokens use the MMVQ kernels (up to 16 rows for Q4/Q6_K).
- Q8_0 linears (`attn_qkv_gate`, `ssm_out`, shared experts, ...) are stored in a
  split row layout and multiplied with fp16 activations by a HIP GEMV for 1-8 rows
  (`kernels/jit/csrc/gemm/q8_0_gemv_gfx906.cuh`): no 8-bit quantization of the
  activations, ~15x lower error than the q8_1 path, faster at 1-8 rows.
- The hyper-connection mix reads the GGUF's Q8_0 `hc_*` weights directly instead of
  fp16 copies: half the bytes, ~260 MB less VRAM per GPU. Prefill dequantizes them
  to the same fp16 values as before.
- The draft's input projections (`eh_proj` halves) use the gfx906 GEMV instead of
  rocBLAS.

## MTP (speculative decoding)

Works. The draft is the GGUF's embedded MTP block, loaded as NEXTN:

```bash
MEM_FRAC=0.90 EXTRA="--speculative-algorithm NEXTN --speculative-num-steps 2 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 3 \
  --speculative-draft-model-quantization gguf" \
MODEL=... PLE_DIR=... gfx906/scripts/serve-qwen4.sh
```

Acceptance depends on the text: 70-90% of drafted tokens on code (accept length
~2.5 of 3), 40-50% on free prose (~1.9). One MTP step (verify 3 tokens + 2 draft
steps) takes ~21-24 ms, so MTP gains most on code and
structured output: ~103-107 tok/s on code, ~75-81 tok/s on an essay.
`MEM_FRAC=0.90` leaves room for the draft's state cache on 16 GB cards.

### DFlash2 (experimental, not faster here)

The `RadixArk/Qwen4-35B-A3B-Dflash2` draft (5 layers, BF16 safetensors) runs, and its
output is verified like any draft:

```bash
EXTRA="--speculative-algorithm DFLASH --speculative-draft-model-path /models/qwen4-dflash2 \
  --speculative-draft-load-format safetensors --speculative-dflash-block-size 4 \
  --speculative-use-block-verification" ...
```

What gfx906 needed: the candidate top-k accepts the target's GGUF `lm_head`; the draft
keeps its residual stream and output-side convolution in fp32 (in fp16 the BF16-trained
draft overflows by layer 3 and drafts only NaNs; `SGLANG_DFLASH_FP32_RESIDUAL=0` turns
this off); the `sgl_kernel` shim gained `rotary_embedding`.

Measured with block size 4, the most the QSA layers verify per step today:

| | DFlash2, block 4 | MTP |
|---|---|---|
| Code | 106-107 tok/s (accept length ~3.1 of 4) | 103-107 tok/s |
| Essay | ~62 tok/s (accept length ~1.8) | 75-81 tok/s |
| Step | ~29 ms (draft 8.3 + verify 19.1) | ~21 ms |

Not yet usable for long prompts: the 5-layer draft KV cache shrinks the token pool
from 77,568 to 43,776, and a 32k prompt runs out of memory at `MEM_FRAC=0.90`.
Block size 8, which the draft was trained for, needs the QSA pending index-key ring
to hold more than one group per step.

## Setup

Requirements
- 2x gfx906 GPUs (16 GB each for Qwen4-35B-A3B).
- ROCm 10.2 (runtime and rocBLAS with gfx906 kernels), e.g. at `/opt/rocm/core-10.2`.
- glibc >= 2.43 for the prebuilt wheels (Ubuntu 26.04). On an older host, use the
  container: `docker build -t sglang-gfx906-base:26.04 gfx906/docker`.
- `uv`, about 25 GB free on a fast drive for the n-gram table file.
- No `HSA_OVERRIDE_GFX_VERSION` is needed; gfx906 is detected natively.

Install (downloads and SHA-256-checks the gfx906 torch 2.15 / triton 3.9 / RCCL /
vLLM-kernel wheels from ttdxq/gfx906-vllm):

```bash
ROCM_HOME=/opt/rocm/core-10.2 gfx906/scripts/in-container.sh gfx906/scripts/setup.sh
# or, on a glibc >= 2.43 host:  ROCM_HOME=/opt/rocm/core-10.2 gfx906/scripts/setup.sh
```

Serve (OpenAI-compatible API on port 30000):

```bash
MODEL=/models/Qwen4-35B-A3B-abliterated-Mix-31G.gguf \
PLE_DIR=/nvme/qwen4-ple-cache \
ROCM_HOME=/opt/rocm/core-10.2 \
gfx906/scripts/serve-qwen4.sh
```

The first start writes the n-gram table to `PLE_DIR` (takes a few minutes); later
starts reuse it. Useful knobs: `CTX` (context length, default 8192), `MEM_FRAC`,
`PORT`, `HOST`, `SERVED_NAME`, `GRAPHS=0` (eager), `EXTRA` (more server flags).

Tests (on one GPU, while nothing else uses it):

```bash
source gfx906/scripts/env.sh
python gfx906/tests/test_gfx906_ops.py
python gfx906/tests/check_gguf_kernels.py <model.gguf> 39
```

## Credits

- [SGLang](https://github.com/sgl-project/sglang) (Apache-2.0): the base of this fork.
- [ttdxq/gfx906-vllm](https://github.com/ttdxq/gfx906-vllm) (Apache-2.0): ROCm 10.2
  gfx906 builds of PyTorch, Triton and RCCL, and the gfx906 GGUF kernels used here;
  its Qwen4 GGUF adapter was the reference for tensor layouts.
- [NnnHU/sglang-mi50](https://github.com/NnnHU/sglang-mi50): the original
  `sgl_kernel` / `aiter` shim approach for gfx906.
