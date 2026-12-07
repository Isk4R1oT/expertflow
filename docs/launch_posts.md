# Launch Copy — ExpertFlow (`v0.2.0`)

## 1. Show HN
**Title:** `Show HN: ExpertFlow – Zero-training, lossless MoE offloading with 2,768× less PCIe traffic`

**Body:**
Hi HN,

I built **ExpertFlow** (Apache-2.0) to serve 2025–2026 Sparse MoE models (`Qwen3.6-35B-A3B-FP8`, `openai/gpt-oss-20b`, `Nemotron-3-Nano`) on a single 24GB GPU without touching model weights, training auxiliary predictors, or losing quality (`0.00%` degradation — exact greedy token match).

The surprising engineering finding while building it: **naive next-layer lookahead prefetching actually makes batched MoE decode slower.** At concurrency `c = 4..32`, prefetching every predicted expert floods PCIe (`1,762+ MiB/step`) with cold 1-token experts that are `3×` cheaper to compute directly on CPU in pinned RAM (`0.094 ms` CPU vs `0.288 ms` PCIe+GPU for a 3 MiB FP8 expert).

ExpertFlow combines four pieces in one CUDA-graph-safe stack:
1. **Zero-Training `RMSNorm^(l+1)` Lookahead:** Projects `RMSNorm^(l+1)(h_mid) @ W_gate^(l+1)^T` (`<15 µs`, 0 training steps). Verified across all layers of `Qwen/Qwen3.6-35B-A3B-FP8` (**40/40L: 96.74% @24**) and `openai/gpt-oss-20b` (**24/24L: 99.20% @12**, where exact `RMSNorm` alone adds `+24.35 pp`).
2. **Warm-Fill + Roofline-Filtered Prefetch + Async `CPU-Tail`:** Warms free VRAM slots first; once full, skips PCIe for cold low-token misses (`cpu_ms < pcie_ms`) and computes them on CPU threads while GPU runs hot experts (`2,768×` less PCIe traffic, up to `5.70×` throughput on L4, `5.95×` with MTP `k=4`).
3. **Unified Elastic VRAM Pool (`KV ↔ Experts`):** Single pre-allocated super-block slab indexed via a fixed-address `slot_map[L, E]`. Survives `4K → 256K` agentic KV ramps with `0 OOM` while static 50/50 splits OOM at 256K.
4. **Fused Triton `Slot-Indexed MoE FFN` (BF16 & Native FP8 `e4m3fn`):** Reads `slot_map` directly on GPU inside `FULL CUDA Graph` (`22.8×` vs Python expert loop, `1.8×` extra speedup + `2×` VRAM savings in native FP8, **0 CUDA-graph recaptures** on live eviction/relocation).

Repo (all raw A100/L4 JSON benchmarks, Triton kernels, CLI, and `vLLM` plugin entry point):
https://github.com/Isk4R1oT/expertflow

Happy to answer questions on the roofline crossover, Triton FP8 slot indirection, or vLLM integration!

---

## 2. Reddit (`r/LocalLLaMA`)
**Title:** `I built ExpertFlow: zero-training, 100% lossless MoE offloading (Qwen3.6-35B-A3B-FP8 & GPT-OSS-20B on 1x24GB GPU, 2,768x less PCIe, 0 CUDA-graph recaptures)`

**Key points to include:**
- One command to run: `pip install -e . && expertflow generate Qwen/Qwen3.6-35B-A3B-FP8`
- Side-by-side live generation output (`100%` exact greedy token match vs HF `device_map="auto"`, plus live speedup)
- Link to `fig1..fig4` and GitHub `v0.2.0` release.

---

## 3. X / Twitter Thread (5 Posts)
1. **Hook:** Naive MoE prefetching makes batched LLM serving SLOWER. Why? Prefetching cold 1-token experts floods PCIe (`5.2 GB/step`) when computing them on CPU in pinned RAM is `3×` faster. Meet **ExpertFlow** (Apache-2.0): zero-training, `0.00%` quality loss, up to `5.95×` faster MoE inference on 1 GPU. 🧵
2. **Lookahead:** Without training a single predictor MLP, projecting `RMSNorm^(l+1)(h_mid) @ W_gate^(l+1)^T` hits **`96.74%` @24 across ALL 40/40 layers of `Qwen3.6-35B-A3B-FP8`** (256 experts) and **`99.20%` @12 across ALL 24/24 layers of `openai/gpt-oss-20b`**. Exact `RMSNorm` alone adds `+24.35 pp`. [attach `fig1`]
3. **Roofline + CPU-Tail:** Warm free VRAM slots first, then gate prefetch + misses by hardware roofline (`cpu_ms < pcie_ms`). Result on NVIDIA L4 (`40L × 256E`, 20% VRAM pool): PCIe drops **`2,768×`** (`5,260 → 1.9 MiB/step`), throughput jumps **`5.70×`** (`5.95×` with MTP `k=4`). [attach `fig2`]
4. **CUDA-Graph-Safe Unified Pool + Native FP8 Triton:** KV cache and experts share one VRAM slab via fixed-address `slot_map[L, E]`. Fused Triton `e4m3fn` kernel runs **`22.8×`** faster than Python loops (`1.8×` faster in FP8 vs BF16), **`0` CUDA-graph recaptures** on live eviction, and **`0 OOM`** at 256K context. [attach `fig3`, `fig4`]
5. **CTA:** Everything is open-source (Apache-2.0), reproducible, with CLI (`expertflow doctor`, `expertflow profile`, `expertflow generate`) and `vLLM` plugin entry point: https://github.com/Isk4R1oT/expertflow
