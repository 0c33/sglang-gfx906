#!/usr/bin/env python3
"""Decode-throughput benchmark for the unified SGLang fork on gfx906 (2x Pro VII).

Sends a generation request to a running SGLang server (default port 30000),
streams the completion, and measures DECODE tokens/s: the steady-state token
rate between the first and last generated token, which excludes prefill and
therefore isolates the decode step rate (the metric that matters).

Baselines on this hardware (2x Vega20, INT4 W4A16 Qwen4-35B-A3B MoE):
  - Strata engine: 50-77 tok/s decode (62-69 short ctx, 54 @ 60k, 50 @ 120k)
  - vLLM:         ~100 tok/s decode
  - SGLang target: ~100 tok/s decode (match vLLM)

Method:
  1. Wait for the server (/health -> 200). Retries until WAIT_TIMEOUT seconds.
  2. One warmup generation (BENCH_WARMUP tokens) to absorb JIT/capture costs.
  3. BENCH_RUNS measured streaming generations; each run reports decode tok/s.
     Final summary: median + best of the runs, compared to the baselines.

Env knobs:
  BENCH_PORT        server port            (default 30000)
  BENCH_TOKENS      generated tokens/run   (default 128)
  BENCH_RUNS        measured runs         (default 5)
  BENCH_WARMUP      warmup tokens         (default 32, 0 disables)
  WAIT_TIMEOUT      seconds to wait for /health (default 1800)
  WAIT_INTERVAL     seconds between /health polls      (default 5)
  BENCH_RETRIES     retries per measured run after a failure or server crash
                    (default 3); between retries the bench re-waits for /health

Usage:
  python3 bench-qwen4.py            # waits for the server, then benches
  BENCH_TOKENS=256 BENCH_RUNS=9 python3 bench-qwen4.py

Tuning knobs worth sweeping (all are server-launch flags of serve-qwen4.sh):
  --max-running-requests N   batch size; decode is memory-bound on gfx906, so
                             larger batches amortize weight loads (check the
                             KV pool has room: mem-fraction x VRAM - weights).
  --mem-fraction-static F     larger F -> bigger KV pool -> bigger batches fit.
                             On 2x16 GiB with INT4 weights ~0.90 VRAM, F=0.95
                             leaves ~0.8 GiB for KV; F=0.97+ risks OOM.
  --chunked-prefill-size N    smaller chunks avoid OOM during prefill and lower
                             prefill stalls that interleave into decode.
  --disable-decode-cuda-graph  currently disabled by serve-qwen4.sh; a decode
                             CUDA-graph (capture graph) removes per-step launch
                             overhead -- worth testing enabled (gfx906 JITs it).
  --speculative-* / EAGLE      draft-verify raises tokens per decode step;
                             helps when the model is latency-bound (as here).
  --kv-cache-dtype             fp8 KV doubles the KV-pool batch headroom.
  --schedule-conservativeness  lower = admit more requests into the batch.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

PORT = int(os.environ.get("BENCH_PORT", "30000"))
TOKENS = int(os.environ.get("BENCH_TOKENS", "128"))
RUNS = int(os.environ.get("BENCH_RUNS", "5"))
WARMUP = int(os.environ.get("BENCH_WARMUP", "32"))
WAIT_TIMEOUT = int(os.environ.get("WAIT_TIMEOUT", "1800"))
WAIT_INTERVAL = float(os.environ.get("WAIT_INTERVAL", "5"))
RETRIES = int(os.environ.get("BENCH_RETRIES", "3"))

BASELINE = {"strata_low": 50.0, "strata_high": 77.0, "vllm": 100.0}

PROMPT = (
    "Write a short poem about two Radeon Pro VII graphics cards sharing "
    "their HBM2 memory on a PCIe bus in a quiet server room, mentioning "
    "wave64, V10-style compute, and the long night of benchmarking."
)


def http_json(url, payload=None, timeout=600):
    """POST/GET url, return parsed JSON (payload=None -> GET)."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_for_server():
    """Poll /health until it answers 200.

    Returns (seconds_waited, health_body) or (None, None) on timeout.
    """
    start = time.time()
    deadline = start + WAIT_TIMEOUT
    url = f"http://127.0.0.1:{PORT}/health"
    next_tick = start + WAIT_INTERVAL
    while True:
        try:
            resp = urllib.request.urlopen(url, timeout=5)
            body = resp.read().decode()[:120]
            if resp.status == 200:
                print(f"[wait] server ready after {time.time() - start:.0f}s", flush=True)
                return time.time() - start, body
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        now = time.time()
        if now >= next_tick:
            print(f"[wait] server not up yet ({now - start:.0f}s elapsed, "
                  f"timeout in {deadline - now:.0f}s) ...", flush=True)
            next_tick = now + 60
        if now >= deadline:
            print("[wait] timed out waiting for the server", flush=True)
            return None, None
        time.sleep(WAIT_INTERVAL)


def stream_generate(prompt, max_tokens):
    """Stream one completion via /generate.

    Returns (decode_tps, first_token_latency_s, n_tokens, wall_s) or raises.
    Decode tok/s = (n_tokens - 1) / (t_last - t_first_token): the per-step
    decode rate excluding the prefill step that produces the first token.
    """
    payload = {
        "prompt": prompt,
        "max_new_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    t0 = time.perf_counter()
    first = None
    last = None
    ntok = 0
    text = ""
    with urllib.request.urlopen(req, timeout=900) as resp:
        buf = ""
        while True:
            chunk = resp.read(1)  # line-oriented SSE parse
            if not chunk:
                break
            buf += chunk.decode()
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                line = line.rstrip("\r")
                if not line.startswith("data:"):
                    continue
                body = line[len("data:"):].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if ev.get("text"):
                    text += ev["text"]
                    ntok += 1
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
    wall = time.perf_counter() - t0
    if first is None or last is None:
        raise RuntimeError("stream produced no tokens")
    decode_steps = ntok - 1
    if decode_steps <= 0:
        raise RuntimeError("single token; need more max_new_tokens")
    decode_tps = decode_steps / (last - first)
    return decode_tps, first - t0, ntok, wall


def run_with_retry(fn, prompt, tokens, label):
    """Run one generation, retrying after a crash: re-wait for /health, then retry.

    Returns (decode_tps, first_token_s, ntok, wall_s) or raises on final failure.
    """
    attempts = RETRIES + 1
    last_err = None
    for attempt in range(1, attempts + 1):
        try:
            return fn(prompt, tokens)
        except Exception as e:
            last_err = e
            print(f"{label}: attempt {attempt}/{attempts} failed: {e}", flush=True)
            if attempt == attempts:
                raise
            print(f"{label}: re-waiting for the server ...", flush=True)
            waited, _ = wait_for_server()
            if waited is None:
                print(f"{label}: server did not come back within {WAIT_TIMEOUT}s", flush=True)
            time.sleep(5.0)
    raise last_err


def main():
    print(f"== SGLang decode benchmark (port {PORT}) ==")
    waited, health = wait_for_server()
    if waited is None:
        print(f"FAIL: server not up after {WAIT_TIMEOUT}s (last poll: {health})")
        return 1
    print(f"server ready after {waited:.1f}s  health={health!r}")

    if WARMUP > 0:
        print(f"warmup: {WARMUP} tokens ...", flush=True)
        try:
            d, ft, n, w = run_with_retry(stream_generate, PROMPT, WARMUP, "warmup")
            print(f"  warmup ok: {n} tokens in {w:.2f}s "
                  f"(first token {ft:.3f}s, decode {d:.1f} tok/s)")
        except Exception as e:
            print(f"  warmup failed: {e}")

    results = []
    for i in range(RUNS):
        try:
            d, ft, n, w = run_with_retry(stream_generate, PROMPT, TOKENS, f"run {i + 1}")
        except Exception as e:
            print(f"run {i + 1}: FAIL {e}")
            continue
        results.append((d, ft, n, w))
        print(f"run {i + 1}: {n} tokens, first token {ft:.3f}s, "
              f"end-to-end {w:.2f}s ({n / w:.1f} tok/s incl. prefill), "
              f"decode {d:.1f} tok/s")
        time.sleep(1.0)  # let the scheduler settle between runs

    if results:
        best = max(results, key=lambda r: r[0])
        med = sorted(r[0] for r in results)[len(results) // 2]
        print()
        print(f"decode tok/s: median {med:.1f} | best {best[0]:.1f}")
        print(f"baselines: Strata 50-77 tok/s, vLLM ~100 tok/s")
        if med >= BASELINE["vllm"]:
            verdict = "MEETS the vLLM baseline"
        elif med >= BASELINE["strata_high"]:
            verdict = "beats Strata-high"
        else:
            verdict = f"between Strata-low ({BASELINE['strata_low']:.0f}) and Strata-high"
        print(f"SGLang {med:.1f} tok/s -> {verdict}")
    else:
        print("no successful runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())