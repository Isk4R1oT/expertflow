#!/usr/bin/env python3
"""Day-12 Live Head-to-Head Benchmark on Apple M5 24GB: Stock `mlx-lm` vs Zero-Repack `ExpertFlow-MLX`.

Runs unmodified April 2026 `mlx-community/Qwen3.6-35B-A3B-4bit` (20.4 GB) directly from `.safetensors`
with ZERO disk repacking:
  - `--mode expertflow`: loads ONLY dense weights (~2.2 GB) + LFU hot experts (`hot_slots` / 256),
    streams rare cold experts directly via `os.pread()` with Zero-Training `RMSNorm^(l+1)` Lookahead.
  - `--mode stock`: standard `mlx_lm.load()` + `mlx_lm.generate()` (loads full 20.4 GB into 24GB M5).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

MODEL_DIR = Path(
    "/Users/igor/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit"
    "/snapshots/38740b847e4cb78f352aba30aa41c76e08e6eb46"
)

PROMPT = (
    "You are an expert distributed systems engineer. Explain step-by-step how PagedAttention, "
    "CUDA graphs, and Mixture-of-Experts expert caching interact in a high-throughput LLM engine:\n"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["expertflow", "stock"], required=True)
    ap.add_argument("--hot-slots", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--nocache", action="store_true")
    ap.add_argument("--no-lookahead", action="store_true")
    args = ap.parse_args()

    mx.reset_peak_memory()
    t_load0 = time.perf_counter()
    store = None
    ef_layers = []

    if args.mode == "expertflow":
        from expertflow.mlx_live import load_expertflow_mlx_model

        model, tokenizer, store, ef_layers = load_expertflow_mlx_model(
            MODEL_DIR,
            hot_slots_per_layer=args.hot_slots,
            io_threads=8,
            enable_lookahead=not args.no_lookahead,
            lookahead_k=12,
            nocache_ssd=args.nocache,
        )
    else:
        model, tokenizer = load(str(MODEL_DIR))

    load_s = time.perf_counter() - t_load0
    sampler = make_sampler(temp=0.0)

    # Warmup (populates initial LFU hot set on real tokens, then freezes contiguous Metal slab -> 0 copies!)
    _ = generate(model, tokenizer, prompt=PROMPT, max_tokens=24, sampler=sampler, verbose=False)
    for l in ef_layers:
        if hasattr(l, "freeze_hot_slab"):
            l.freeze_hot_slab()

    # Reset telemetry counters after warmup so decode stats measure steady state
    for l in ef_layers:
        l.total_calls = 0
        l.um_hits = 0
        l.prefetch_hits = 0
        l.ssd_reads = 0

    t0 = time.perf_counter()
    text = generate(model, tokenizer, prompt=PROMPT, max_tokens=args.max_tokens, sampler=sampler, verbose=False)
    dt = time.perf_counter() - t0

    gen_toks = len(tokenizer.encode(text))
    tok_s = gen_toks / max(1e-6, dt)
    peak_gb = mx.get_peak_memory() / (1024.0**3)
    active_gb = mx.get_active_memory() / (1024.0**3)

    tot_calls = sum(l.total_calls for l in ef_layers)
    um_hits = sum(l.um_hits for l in ef_layers)
    pf_hits = sum(l.prefetch_hits for l in ef_layers)
    ssd_reads = sum(l.ssd_reads for l in ef_layers)

    res = {
        "hardware": "Apple M5 (24 GB Unified Memory)",
        "model": "mlx-community/Qwen3.6-35B-A3B-4bit",
        "mode": args.mode,
        "hot_slots": args.hot_slots if args.mode == "expertflow" else 256,
        "lookahead": (not args.no_lookahead) if args.mode == "expertflow" else False,
        "nocache_ssd": args.nocache,
        "load_s": round(load_s, 2),
        "gen_tokens": gen_toks,
        "elapsed_s": round(dt, 2),
        "tok_s": round(tok_s, 2),
        "peak_metal_gib": round(peak_gb, 2),
        "active_metal_gib": round(active_gb, 2),
        "um_hit_pct": round((um_hits / max(1, tot_calls)) * 100.0, 2) if tot_calls else 100.0,
        "prefetch_hit_pct": round((pf_hits / max(1, tot_calls)) * 100.0, 2) if tot_calls else 0.0,
        "ssd_reads": ssd_reads,
        "sample": text[:240],
    }
    print(json.dumps(res, indent=2), flush=True)
    tag = f"{args.mode}_h{args.hot_slots}_la{int(not args.no_lookahead)}_nc{int(args.nocache)}"
    out_p = Path(__file__).resolve().parent.parent / "results" / f"day12_m5_live_{tag}.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if store is not None:
        store.close()


if __name__ == "__main__":
    main()
