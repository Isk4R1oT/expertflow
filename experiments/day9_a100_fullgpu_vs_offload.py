#!/usr/bin/env python3
"""Day-9 Honest % of Full-GPU Benchmark on 1x NVIDIA A100-SXM4-40GB: Qwen/Qwen3.6-35B-A3B-FP8 (~35 GiB).

Because Qwen/Qwen3.6-35B-A3B-FP8 (~35 GiB) fits ENTIRELY inside a single 40 GiB A100,
we can measure the true 100% Full-GPU ceiling (zero offload) on the exact same silicon
and compare it directly against an offload ladder (85%, 70%, 50% experts in VRAM)
and stock vLLM CPU offload.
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
    ap.add_argument("--mode", choices=["fullgpu", "stock_offload", "expertflow"], required=True)
    ap.add_argument("--model", type=str, default=REPO_ID)
    ap.add_argument("--hot-slots", type=int, default=218)
    ap.add_argument("--stage-slots", type=int, default=0)
    ap.add_argument("--cpu-offload-gb", type=float, default=0.0)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--mtp", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "fullgpu":
        os.environ["EXPERTFLOW_ENABLE"] = "0"
        cpu_offload_gb = 0.0
        gpu_util = 0.94
        enforce_eager = args.enforce_eager
    elif args.mode == "stock_offload":
        os.environ["EXPERTFLOW_ENABLE"] = "0"
        cpu_offload_gb = args.cpu_offload_gb if args.cpu_offload_gb > 0 else 14.0
        gpu_util = 0.90
        enforce_eager = True
    else:
        os.environ["EXPERTFLOW_ENABLE"] = "1"
        os.environ["VLLM_PLUGINS"] = "expertflow"
        os.environ["EXPERTFLOW_HOT_SLOTS_PER_LAYER"] = str(args.hot_slots)
        os.environ["EXPERTFLOW_STAGE_SLOTS_PER_LAYER"] = str(args.stage_slots)
        os.environ["EXPERTFLOW_LOOKAHEAD_MAX_TOKENS"] = "8"
        os.environ["EXPERTFLOW_MAX_DECODE_TOKENS"] = "128"
        os.environ["EXPERTFLOW_VRAM_RESERVE_GIB"] = "2.5"
        cpu_offload_gb = args.cpu_offload_gb if args.cpu_offload_gb > 0 else 35.0
        gpu_util = 0.94
        enforce_eager = True

    from vllm import LLM, SamplingParams

    llm_kwargs = dict(
        model=args.model,
        cpu_offload_gb=cpu_offload_gb,
        gpu_memory_utilization=gpu_util,
        max_model_len=8192,
        max_num_seqs=32,
        language_model_only=True,
        trust_remote_code=True,
        enforce_eager=enforce_eager,
    )
    if args.mtp > 0:
        llm_kwargs["speculative_config"] = {"method": "mtp", "num_speculative_tokens": args.mtp}

    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_s = time.perf_counter() - t0
    sp = SamplingParams(temperature=0.0, max_tokens=256)

    # Warmup (populates hot slots in expertflow mode and warms kernels in fullgpu mode)
    _ = llm.generate([make_prompt(999)], SamplingParams(temperature=0.0, max_tokens=64))

    # 1. Interactive c=1 (256 tokens)
    t1 = time.perf_counter()
    out_c1 = llm.generate([make_prompt(0)], sp)
    dt_c1 = time.perf_counter() - t1
    toks_c1 = len(out_c1[0].outputs[0].token_ids)
    c1_tok_s = toks_c1 / max(1e-6, dt_c1)
    print(f"[{args.mode}] A100 Qwen3.6-35B-FP8 c=1: {toks_c1} toks in {dt_c1:.2f}s -> {c1_tok_s:.2f} tok/s", flush=True)

    # 2. Multi-tenant service c=30 (7,680 tokens)
    prompts_c30 = [make_prompt(i) for i in range(30)]
    t2 = time.perf_counter()
    outs_c30 = llm.generate(prompts_c30, sp)
    dt_c30 = time.perf_counter() - t2
    toks_c30 = sum(len(o.outputs[0].token_ids) for o in outs_c30)
    c30_tok_s = toks_c30 / max(1e-6, dt_c30)
    print(f"[{args.mode}] A100 Qwen3.6-35B-FP8 c=30: {toks_c30} toks in {dt_c30:.2f}s -> {c30_tok_s:.2f} tok/s", flush=True)

    import torch

    res = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown",
        "mode": args.mode,
        "hot_slots": args.hot_slots if args.mode == "expertflow" else 256,
        "stage_slots": args.stage_slots if args.mode == "expertflow" else 0,
        "vram_expert_pct": round((args.hot_slots / 256.0) * 100.0, 1) if args.mode == "expertflow" else 100.0,
        "enforce_eager": enforce_eager,
        "mtp": args.mtp,
        "vllm_version": __import__("vllm").__version__,
        "model": args.model,
        "load_s": round(load_s, 2),
        "c1_decode_256": {
            "tokens": toks_c1,
            "elapsed_s": round(dt_c1, 2),
            "decode_tok_s": round(c1_tok_s, 2),
            "sample": out_c1[0].outputs[0].text[:180],
        },
        "c30_service_256": {
            "num_users": 30,
            "tokens": toks_c30,
            "elapsed_s": round(dt_c30, 2),
            "agg_decode_tok_s": round(c30_tok_s, 2),
            "per_user_tok_s": round(c30_tok_s / 30.0, 2),
        },
    }
    eager_tag = "eager" if enforce_eager else "cg"
    tag = f"{args.mode}_{eager_tag}_h{args.hot_slots}_s{args.stage_slots}_mtp{args.mtp}"
    out_path = Path(f"/content/day9_fullgpu_{tag}.json")
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"SAVED {out_path}", flush=True)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
