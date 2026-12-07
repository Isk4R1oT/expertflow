#!/usr/bin/env python3
"""Day-6 Live vLLM 0.34.0 + ExpertFlow Zero-Fork Plugin Benchmark on Qwen/Qwen3.6-35B-A3B-FP8 (1x L4 22 GiB).

Runs the EXACT same two production workloads as `day6_vllm_live_baseline.py`:
1. Service load: 30 concurrent users × ~5.5K tokens (163.7K prompt tokens, 1,920 gen tokens)
2. Deep agent: 55.3K prompt tokens, 64 gen tokens
Activated purely via `EXPERTFLOW_ENABLE=1 VLLM_PLUGINS=expertflow` (zero fork of vLLM).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ["EXPERTFLOW_ENABLE"] = "1"
os.environ["VLLM_PLUGINS"] = "expertflow"
os.environ.setdefault("EXPERTFLOW_HOT_SLOTS_PER_LAYER", "56")
os.environ.setdefault("EXPERTFLOW_MAX_DECODE_TOKENS", "64")

from vllm import LLM, SamplingParams  # noqa: E402

REPO_ID = "Qwen/Qwen3.6-35B-A3B-FP8"


def make_agentic_context(target_chars: int, tag: str = "") -> str:
    chunk = (
        "def process_kv_block(block_id: int, slot_map: list[int], active_experts: list[int]) -> dict:\n"
        "    '''Agent tool trace: inspecting vLLM block table and MoE expert residency.'''\n"
        "    hits = [e for e in active_experts if slot_map[e] >= 0]\n"
        "    misses = [e for e in active_experts if slot_map[e] < 0]\n"
        "    return {'block': block_id, 'hits': len(hits), 'misses': len(misses)}\n\n"
    )
    reps = max(1, target_chars // len(chunk))
    return (
        f"You are a senior systems engineer reviewing codebase trace {tag}.\n\n"
        + (chunk * reps)
        + "\nQuestion: Summarize in 3 concise bullet points what process_kv_block computes:\n"
    )


def main() -> None:
    t0 = time.perf_counter()
    # Reserve ~6.5 GiB headroom outside vLLM's static KV pool for ExpertFlow's per-expert VRAM Hot Cache
    # (64 hot slots x 3 MiB x ~28 offloaded layers = ~5.4 GiB) while keeping full 131K context capacity.
    llm = LLM(
        model=REPO_ID,
        cpu_offload_gb=26,
        gpu_memory_utilization=0.92,
        max_model_len=131072,
        max_num_seqs=32,
        language_model_only=True,
        trust_remote_code=True,
        enforce_eager=True,
    )
    load_s = time.perf_counter() - t0
    print(f"[vllm-expertflow] Loaded {REPO_ID} in {load_s:.1f}s", flush=True)

    sp = SamplingParams(temperature=0.0, max_tokens=64)

    # 1. Service workload: 30 concurrent users, ~5.5K tokens each
    service_prompts = [make_agentic_context(18000, tag=f"user-{i}") for i in range(30)]
    t1 = time.perf_counter()
    outs_svc = llm.generate(service_prompts, sp)
    dt_svc = time.perf_counter() - t1
    svc_gen = sum(len(o.outputs[0].token_ids) for o in outs_svc)
    svc_prompt = sum(len(o.prompt_token_ids) for o in outs_svc)
    print(f"[vllm-expertflow] Service 30 users: {svc_gen} gen toks in {dt_svc:.1f}s ({svc_gen/dt_svc:.2f} gen tok/s)", flush=True)

    # 2. Deep agent workload: ~55K tokens
    long_50k = make_agentic_context(180000, tag="agent-50k")
    t2 = time.perf_counter()
    outs_50k = llm.generate([long_50k], sp)
    dt_50k = time.perf_counter() - t2
    gen_50k = len(outs_50k[0].outputs[0].token_ids)
    prompt_50k = len(outs_50k[0].prompt_token_ids)
    print(f"[vllm-expertflow] Agent 50K: {prompt_50k} prompt toks, {gen_50k} gen toks in {dt_50k:.1f}s ({gen_50k/dt_50k:.2f} tok/s)", flush=True)

    res = {
        "vllm_version": __import__("vllm").__version__,
        "model": REPO_ID,
        "mode": "vllm_plus_expertflow_plugin_zero_fork",
        "hot_slots_per_layer": int(os.environ["EXPERTFLOW_HOT_SLOTS_PER_LAYER"]),
        "load_s": round(load_s, 2),
        "service_30_users_5k": {
            "num_users": 30,
            "prompt_tokens_total": svc_prompt,
            "generated_tokens_total": svc_gen,
            "elapsed_s": round(dt_svc, 3),
            "agg_gen_tok_s": round(svc_gen / max(1e-6, dt_svc), 2),
            "total_tok_s": round((svc_prompt + svc_gen) / max(1e-6, dt_svc), 2),
            "sample_output": outs_svc[0].outputs[0].text[:200],
        },
        "agent_50k": {
            "prompt_tokens": prompt_50k,
            "generated_tokens": gen_50k,
            "elapsed_s": round(dt_50k, 3),
            "gen_tok_s": round(gen_50k / max(1e-6, dt_50k), 2),
            "sample_output": outs_50k[0].outputs[0].text[:200],
        },
    }
    Path("/content/day6_vllm_expertflow.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
