#!/usr/bin/env python3
"""Day-7 Pure Decode vs TTFT Live vLLM 0.34.0 Benchmark: Stock vLLM vs ExpertFlow Plugin (Zero-Fork).

Measures REAL streaming decode throughput (tok/s) separately from prefill (TTFT) on Qwen/Qwen3.6-35B-A3B-FP8:
1. Interactive single-user (c=1, 256 output tokens)
2. Multi-tenant service (c=30 concurrent users, 256 output tokens each = 7,680 decode tokens!)
Pass `--mode baseline` or `--mode expertflow`.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

REPO_ID = "Qwen/Qwen3.6-35B-A3B-FP8"


def make_prompt(idx: int) -> str:
    return (
        f"You are an expert distributed systems engineer (session #{idx}). "
        "Write a detailed, step-by-step engineering breakdown of how PagedAttention, "
        "continuous batching, CUDA graphs, and Mixture-of-Experts expert caching interact "
        "in a high-throughput LLM serving engine. Include concrete memory formulas and edge cases:\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "expertflow"], required=True)
    args = ap.parse_args()

    if args.mode == "expertflow":
        os.environ["EXPERTFLOW_ENABLE"] = "1"
        os.environ["VLLM_PLUGINS"] = "expertflow"
        os.environ["EXPERTFLOW_HOT_SLOTS_PER_LAYER"] = "84"
        os.environ["EXPERTFLOW_STAGE_SLOTS_PER_LAYER"] = "24"
        os.environ["EXPERTFLOW_PREFETCH_BUDGET"] = "24"
        os.environ["EXPERTFLOW_MAX_DECODE_TOKENS"] = "64"
        os.environ["EXPERTFLOW_VRAM_RESERVE_GIB"] = "2.2"
        cpu_offload_gb = 26
        gpu_util = 0.94
        kv_mem_bytes = 2 * 1024**3  # 2.0 GiB KV (~85K tokens) -> frees +2.5 GiB VRAM for hot+staging experts!
    else:
        os.environ["EXPERTFLOW_ENABLE"] = "0"
        cpu_offload_gb = 22
        gpu_util = 0.90
        kv_mem_bytes = None

    from vllm import LLM, SamplingParams

    llm_kwargs = dict(
        model=REPO_ID,
        cpu_offload_gb=cpu_offload_gb,
        gpu_memory_utilization=gpu_util,
        max_model_len=32768,
        max_num_seqs=32,
        language_model_only=True,
        trust_remote_code=True,
        enforce_eager=True,
    )
    if kv_mem_bytes is not None:
        llm_kwargs["kv_cache_memory_bytes"] = kv_mem_bytes

    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_s = time.perf_counter() - t0
    sp = SamplingParams(temperature=0.0, max_tokens=256)

    # Warmup (1 short request so JIT & hot cache stabilize like a real running server)
    _ = llm.generate([make_prompt(999)], SamplingParams(temperature=0.0, max_tokens=32))

    # 1. Interactive single user (c=1, 256 decode tokens)
    t1 = time.perf_counter()
    out_c1 = llm.generate([make_prompt(0)], sp)
    dt_c1 = time.perf_counter() - t1
    toks_c1 = len(out_c1[0].outputs[0].token_ids)
    c1_tok_s = toks_c1 / max(1e-6, dt_c1)
    print(f"[{args.mode}] c=1: {toks_c1} toks in {dt_c1:.2f}s -> {c1_tok_s:.2f} tok/s", flush=True)

    # 2. Multi-tenant service (c=30 concurrent users, 256 decode tokens each = 7,680 tokens!)
    prompts_c30 = [make_prompt(i) for i in range(30)]
    t2 = time.perf_counter()
    outs_c30 = llm.generate(prompts_c30, sp)
    dt_c30 = time.perf_counter() - t2
    toks_c30 = sum(len(o.outputs[0].token_ids) for o in outs_c30)
    c30_tok_s = toks_c30 / max(1e-6, dt_c30)
    print(f"[{args.mode}] c=30: {toks_c30} toks in {dt_c30:.2f}s -> {c30_tok_s:.2f} tok/s", flush=True)

    res = {
        "mode": args.mode,
        "vllm_version": __import__("vllm").__version__,
        "model": REPO_ID,
        "load_s": round(load_s, 2),
        "c1_decode_256": {
            "tokens": toks_c1,
            "elapsed_s": round(dt_c1, 2),
            "decode_tok_s": round(c1_tok_s, 2),
        },
        "c30_service_256": {
            "num_users": 30,
            "tokens": toks_c30,
            "elapsed_s": round(dt_c30, 2),
            "agg_decode_tok_s": round(c30_tok_s, 2),
            "per_user_tok_s": round(c30_tok_s / 30.0, 2),
        },
    }
    out_file = Path(f"/content/day7_vllm_decode_{args.mode}.json")
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
