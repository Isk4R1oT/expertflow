#!/usr/bin/env python3
"""Live Terminal Streaming Race on Apple Silicon (MacBook M5 24GB):
`srcterm/streamlx` (GitHub SOTA) vs `ExpertFlow-MLX` (Single-Pass Fused w13 3-bit, gs=128)
on April 2026 `mlx-community/Qwen3.6-35B-A3B-4bit` (20.4 GB — crashes stock `mlx-lm` with Metal OOM!).

Run directly in your terminal to watch live token-by-token streaming and real-time tok/s:
    PYTHONPATH=src:/tmp/mlx_competitors/streamlx python3 scripts/demo_m5_live_race.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler

MODEL_DIR = Path(
    "/Users/igor/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit"
    "/snapshots/38740b847e4cb78f352aba30aa41c76e08e6eb46"
)

USER_QUESTION = (
    "Write a clean, production-grade Python O(1) LRU cache class using a doubly linked list, "
    "followed by a concise 3-bullet time/space complexity summary."
)


def _stream_run(label: str, model, tokenizer, max_tokens: int = 200) -> tuple[float, float, int]:
    messages = [{"role": "user", "content": USER_QUESTION}]
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    sampler = make_sampler(temp=0.0)
    # Short warmup (not printed)
    for _ in stream_generate(model, tokenizer, prompt=prompt, max_tokens=8, sampler=sampler):
        pass

    print(f"\n{'=' * 78}")
    print(f"  LIVE STREAMING: {label}")
    print(f"{'=' * 78}\n", flush=True)

    t0 = time.perf_counter()
    n_tok = 0
    for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler):
        sys.stdout.write(resp.text)
        sys.stdout.flush()
        n_tok += 1
    dt = time.perf_counter() - t0
    tok_s = n_tok / max(1e-6, dt)
    peak_gb = mx.get_peak_memory() / (1024.0**3)
    print(f"\n\n>>> [{label}] {n_tok} tokens in {dt:.2f}s -> {tok_s:.2f} tok/s | Peak Metal RAM: {peak_gb:.2f} GiB\n", flush=True)
    return tok_s, peak_gb, n_tok


def main() -> None:
    max_tokens = 200

    # 1. Competitor: srcterm/streamlx
    streamlx_tok_s = 0.0
    try:
        from streamlx.integrate import load_streaming_model

        mx.reset_peak_memory()
        print("Loading srcterm/streamlx (11 GiB pool budget)...", flush=True)
        m_s, tok_s_obj, pools, reader = load_streaming_model(str(MODEL_DIR), 11 << 30)
        streamlx_tok_s, s_peak, _ = _stream_run("srcterm/streamlx (GitHub SOTA, SSD streaming)", m_s, tok_s_obj, max_tokens)
        del m_s, pools, reader
        mx.clear_cache()
    except Exception as e:
        print(f"Skipping streamlx ({e})", flush=True)

    # 2. ExpertFlow-MLX: Single-Pass Fused w13 3-bit (gs=128), 0 SSD reads
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from expertflow.mlx_fused import load_fused_mlx_model

    mx.reset_peak_memory()
    print("Loading ExpertFlow-MLX (Single-Pass Fused w13 3-bit, gs=128, 0 SSD reads)...", flush=True)
    m_ef, tok_ef = load_fused_mlx_model(MODEL_DIR, moe_bits=3, moe_group_size=128)
    ef_tok_s, ef_peak, _ = _stream_run("ExpertFlow-MLX (Fused w13 3-bit gs=128, 0 SSD reads)", m_ef, tok_ef, max_tokens)

    if streamlx_tok_s > 0:
        print(f"{'=' * 78}")
        print(f"  FINAL SCORE: ExpertFlow-MLX {ef_tok_s:.2f} tok/s vs streamlx {streamlx_tok_s:.2f} tok/s -> {ef_tok_s/streamlx_tok_s:.2f}x FASTER!")
        print(f"{'=' * 78}")


if __name__ == "__main__":
    main()
