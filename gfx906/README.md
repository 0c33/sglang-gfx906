# SGLang on gfx906 (MI50 / MI60 / Radeon Pro VII / Radeon VII), ROCm 10.2

This branch runs **Qwen4-35B-A3B (GGUF)** with SGLang on two 16 GB gfx906 GPUs
(tensor parallel, TP=2), on ROCm 10.2. gfx906 has been dropped by upstream ROCm,
PyTorch, Triton and SGLang; this fork adds what is needed to run there again.

> **Status: working.** Plain decoding and MTP speculative decoding both give correct
> output. With MTP, code generation runs at ~106-118 tok/s from short prompts up to
> 128k tokens of context; free prose is slower (see [MTP](#mtp-speculative-decoding)).
> Contexts up to 240k tokens work (needle found at 234.7k). The 20B-parameter n-gram
> table streams from NVMe and takes no RAM; the whole server uses ~6 GB of host RAM.
> Prefixes are cached in VRAM, pinned RAM and on disk
> ([prefix KV cache](#prefix-kv-cache-in-ram-and-on-disk)).

## Measured

2x Radeon Pro VII (16 GB, gfx906), power-capped at 90 W each, Xeon E5-2680 v4,
model `Qwen4-35B-A3B-abliterated-Mix-31G.gguf`, fp16 activations, decode HIP graphs on,
240k context limit (`CTX=245760`), cards capped at 90 W:

| | |
|---|---|
| Decode, plain, 512 tokens (essay prompt) | **62 tok/s** (before the Q8_0 / HC kernels below) |
| Decode, MTP (2 draft tokens), essay prompt | **75-81 tok/s** (accept length ~1.9) |
| Decode, MTP, coding answer, 1500 tokens, prompt cached | **118 tok/s** at 0.4k context, **113** at 14k, **111** at 66k, **106** at 128k (end to end, accept length ~2.6) |
| 3 concurrent requests | ~40-49 tok/s each |
| Prefill | ~850-890 tok/s up to 8k tokens; ~840 tok/s at 120k (119.5k tokens in 142 s) |
| Repeated prompt (7k tokens) | 0.3 s from VRAM, 0.7 s from RAM, 2.0 s from disk after a restart (10.4 s cold) |
| Long context | needle at 32k (depths 0.4, 0.7), 119.5k tokens (depths 0.3, 0.8) and 234.7k tokens (depth 0.5, 348 s prefill) found |
| VRAM per GPU (weights) | 9.71 GB; KV cache 253k tokens at `MEM_FRAC=0.90` |
| Host RAM for the 20B-parameter n-gram table | none: streamed from the NVMe file on every lookup, no page cache kept; decode speed unchanged (42.7 vs 42.6 MTP steps/s at 25k context) |
| Host RAM, whole server | ~6 GB, plus the RAM prefix cache (`KVCACHE_HOST_GB`, 3 GB per GPU by default) |

A short answer after a very long cached prompt shows a lower rate, because the request
itself costs ~1 s (tokenizing and matching 65k+ tokens) before decoding starts.

Correctness checks used so far: exact answers on short factual/arithmetic prompts,
coherent long generations, prompt-logprob perplexity on a reference text, tool calls
(qwen3_coder parser), the reasoning/content split with thinking on and off, and
answers in English, German and Arabic. Kernels are checked against fp32 references
(`gfx906/tests`), and needle retrieval passes at 32k, 119.5k and 234.7k tokens.

Not bit-reproducible beyond ~2k tokens: once a query sees more compressed blocks than
the QSA top-k keeps (512 blocks = 2048 tokens), the selection kernel (`fast_topk`, as
upstream on HIP) breaks score ties and orders its output with shared-memory atomics.
Identical requests then pick different, equally scored blocks, so greedy outputs and
logprobs can differ between runs. Up to that point repeated runs are bit-identical.

## What this fork changes

GGUF on gfx906
- GGUF matmuls and MoE use the compiled gfx906 MMVQ/MMQ/MoE kernels from
  [ttdxq/gfx906-vllm](https://github.com/ttdxq/gfx906-vllm) (loaded through the
  `sgl_kernel` shim, `SGLANG_GFX906_GGUF_LIB`); same-type shards of fused
  projections run as one kernel.
- Fixes in the GGUF loader: BF16 tensors arriving as raw bytes (PLE key/value and
  QSA indexer were ~1000x off), tokenizer control-token ids, Qwen4 name maps,
  packed expert tensors now follow the name map.
- The fused-MoE GGUF loader kept every expert's host copy after uploading it
  (`data_container` / `expert_data_map`), ~9.4 GiB of RAM per GPU process for
  Qwen4-35B Q4_K_M; it now drops them. `SGLANG_MALLOC_TRIM_AFTER_INIT=1` (set by
  `serve-qwen4.sh`) also returns the heap that loading freed: ~14.8 GiB -> 5.6 GiB
  resident per GPU process.

Qwen4 on gfx906
- The n-gram (PLE) table is read from a file on disk instead of VRAM or pinned RAM.
  gfx906 cannot read pageable host memory from a kernel (no HMM), so rows are
  staged into a static device buffer before each decode graph replay.
  With `SGLANG_QWEN4_PLE_FILE_STREAM=1` (set by `serve-qwen4.sh`) each lookup reads
  its rows with `pread` and drops their pages from the page cache again, so the
  19 GB per-GPU table never accumulates in RAM (~0.6 ms per decode step for ~24
  rows, no slower than the page-cache path).
- QSA indexer and state caches follow the model dtype (fp16; gfx906 has no bf16
  math); QSA sparse-attention block sizes fit gfx906's 64 KB LDS.
- Triton kernels for M=1..16 decode GEMV, router top-k, activation and MoE weighted
  sum (`python/sglang/kernels/ops/gfx906_ops.py`,
  `python/sglang/kernels/ops/gemm/gfx906_gemv.py`), and a HIP hyper-connection mix
  for 1-8 rows (`kernels/jit/csrc/gemm/hc_mix_gfx906.cuh`). gfx906 has no float
  atomics and rocBLAS is very slow at M=1, which dominated decode before these.
- RCCL is capped at 4 point-to-point channels per peer (`NCCL_MAX_P2P_NCHANNELS=4`
  in `scripts/env.sh`). Its default of 64, multiplied over SGLang's TP communicators,
  held ~2.4 GB of VRAM per GPU for send/recv that TP=2 never uses (3.16 GB in use
  before the weights load, 0.75 GB with the cap). That memory now goes to the KV cache:
  253k tokens instead of 64k with the same settings.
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
structured output: ~106-118 tok/s on code (0.4k-128k context), ~75-81 tok/s on an essay.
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

## Prefix KV cache in RAM and on disk

SGLang's hierarchical cache (HiCache) works on gfx906 with `--hicache-io-backend direct`.
`gfx906/shims/sgl_kernel/kvcacheio.py` implements the device<->host copies in torch,
plus `get_device_accessible_ptr` through `hipHostGetDevicePointer`. Prefixes evicted
from VRAM move to pinned host RAM and are written to files, which survive a restart.
Restored KV is a plain copy (`gfx906/tests/test_kvcacheio_shim.py` checks round trips
bit for bit). Enable it with `KVCACHE_DIR`:

```bash
KVCACHE_DIR=/nvme/kvcache MODEL=... PLE_DIR=... gfx906/scripts/serve-qwen4.sh
```

`KVCACHE_HOST_GB` sets the RAM tier per GPU (default 3). `KVCACHE_MAX_SIZE` caps the
directory (default 100G); the oldest pages are dropped first. `KVCACHE_MIN_FREE`
keeps that much space free on the drive (default 50G). Reading a page refreshes its
file time, so this deletes pages unused for 14 days, e.g. from a daily timer:

```bash
KVCACHE_KEEP_DAYS=14 gfx906/scripts/kvcache-cleanup.sh /nvme/kvcache
```

A page deleted under a running server is just a cache miss. The page-hash extension
is JIT-built against OpenSSL, which the container image includes (`libssl-dev`).
For a 7k-token prompt sent again: 10.4 s cold, 0.3 s from VRAM, 0.7 s from RAM, 2.0 s
from disk after a restart. One quirk of the hybrid (linear-attention) cache: the first
exact repeat of a chat prompt can be recomputed, since the linear-attention state at the
prompt's end is saved on that repeat. Later repeats, and conversations that extend an
earlier turn, hit the cache.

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
