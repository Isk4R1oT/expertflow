# Launch Copy — ExpertFlow (`v0.3.0`)

## 1. Show HN
**Title:** `Show HN: ExpertFlow – 3.41× faster zero-fork vLLM plugin for 2026 MoE offloading (0% quality loss)`

**Body:**
Hi HN,

I built **ExpertFlow** (Apache-2.0) — a **zero-fork `vLLM 0.34.0` plugin (`EXPERTFLOW_ENABLE=1 VLLM_PLUGINS=expertflow`)** and lossless MoE offloading stack for 2025–2026 Sparse MoE models (`Qwen3.6-35B-A3B` BF16/FP8, `openai/gpt-oss-20b`, `Nemotron-3-Nano`) on a single GPU, with zero auxiliary predictor training and **`0.00%` quality degradation** (`100.0%` character-for-character greedy token parity).

**Live Zero-Fork `vLLM 0.34.0` Results on 1× `NVIDIA A100-40GB` (`Qwen/Qwen3.6-35B-A3B`, Full BF16, 70 GiB, 40L × 256E):**
- `c=30` multi-user decode (`7,680` tokens): **`27.64 → 94.23 tok/s` (`3.41×` PURE, no MTP!)** — cutting serving cost from **`$15.08 → $4.42 / 1M tokens`** (`@ $1.50/hr`).
- `c=1` single-user decode (`256` tokens): **`3.35 → 8.57 tok/s` (`2.56×` PURE, exact char-for-char match)** and **`11.72 tok/s` (`3.50×`)** with native `Qwen3.6` `MTP k=3`.
- Also verified live on 1× `NVIDIA L4` (22 GiB, `Qwen3.6-35B-A3B-FP8`): **`2.17×`** faster startup (`482s → 222s`), **`1.40×`** pure decode at `c=30`, **`1.82×`** at `c=1` + MTP.

The surprising engineering finding while building it: **naive next-layer lookahead prefetching actually makes batched MoE decode slower** (verified both in our standalone runtime and live inside `vLLM 0.34.0`, where unfiltered 24-slot staging dropped L4 `c=30` from `64.55 → 49.06 tok/s`). Splitting hot VRAM experts from cold UVA/CPU-Tail misses eliminates PCIe thrashing while keeping `vLLM`'s native kernels fast.

ExpertFlow combines four pieces in one CUDA-graph-safe stack:
1. **Zero-Fork `vLLM 0.34.0` Split Hot/Cold Plugin:** Offloads only MoE expert weights (`w13_weight`, `w2_weight`) to pinned UVA, executes hot `(token, expert)` pairs in VRAM HBM without full-batch fallback, and auto-clamps cache slots via `torch.cuda.mem_get_info` (`0` OOM).
2. **Zero-Training `RMSNorm^(l+1)` Lookahead:** Projects `RMSNorm^(l+1)(h_mid) @ W_gate^(l+1)^T` (`<15 µs`, 0 training steps). Verified across all layers of `Qwen/Qwen3.6-35B-A3B-FP8` (**40/40L: 96.74% @24**) and `openai/gpt-oss-20b` (**24/24L: 99.20% @12**, where exact `RMSNorm` alone adds `+24.35 pp`).
3. **Roofline-Filtered `CPU-Tail` + Unified Elastic Pool (`KV ↔ Experts`):** Cuts PCIe traffic up to **`2,768×`**, hits **`5.70×` (`5.95×` +MTP)** on L4, and survives `4K → 256K` agentic KV ramps with **`0 OOM`**.
4. **Fused Triton `Slot-Indexed MoE FFN` (BF16 & Native FP8 `e4m3fn`):** Reads fixed-address `slot_map[L, E]` directly on GPU inside `FULL CUDA Graph` (`22.8×` vs Python loop, `1.8×` extra speedup in FP8, **0 CUDA-graph recaptures** on live eviction/relocation).

Repo (all raw A100/L4 JSON benchmarks, Triton kernels, CLI, TCO script, and zero-fork `vLLM` plugin):
https://github.com/Isk4R1oT/expertflow

Happy to answer questions on Split Hot/Cold inside `vLLM`, the A100 vs L4 roofline, or Triton FP8 slot indirection!

---

## 2. Reddit (`r/LocalLLaMA`)
**Title:** `I built ExpertFlow v0.3.0: zero-fork vLLM plugin giving 3.41x pure (3.50x +MTP) lossless speedup on Qwen3.6-35B-A3B BF16 on 1x A100-40GB ($15.08 -> $4.42 / 1M tok)`

**Key points to include:**
- Zero-fork `vLLM 0.34.0` activation: `EXPERTFLOW_ENABLE=1 VLLM_PLUGINS=expertflow`
- Live A100-40GB table (`27.64 → 94.23 tok/s` pure at `c=30`, `3.35 → 8.57 / 11.72 tok/s` at `c=1`, `100.0%` exact char-for-char match)
- Attach `fig5_a100_vllm_live_341x.png` and link to GitHub `v0.3.0` release.

---

## 3. X / Twitter Thread (5 Posts)
1. **Hook:** Running 70 GB `Qwen3.6-35B-A3B` (Full BF16, April 2026) on 1× `A100-40GB` in stock `vLLM 0.34.0`: `27.6 tok/s` (`$15.08/1M tok`). With **ExpertFlow v0.3.0** (`VLLM_PLUGINS=expertflow`, zero vLLM fork, 0% quality loss): **`94.2 tok/s` (`3.41×` PURE)** and **`$4.42/1M tok`** (`3.50×` at `c=1` with MTP). 🧵 [attach `fig5_a100_vllm_live_341x.png`]
2. **Why stock `--cpu-offload-gb` stalls:** Stock `vLLM` offloads whole layers in declaration order, forcing hot attention/routers over PCIe. ExpertFlow offloads *only* MoE experts to pinned UVA and splits every batch into Hot (VRAM HBM) + Cold (flattened UVA) with `0` full-batch fallback.
3. **Surprising finding:** Unfiltered next-layer prefetching actually makes batched MoE decode *slower* — both in our standalone runtime and live inside `vLLM 0.34.0` (`64.55 → 49.06 tok/s` on L4). Gating cold misses by hardware roofline cuts PCIe **`2,768×`**.
4. **Zero-Training Lookahead + Native FP8 Triton:** `RMSNorm^(l+1)(h_mid) @ W_gate^(l+1)^T` hits **`96.74%` @24** across 40/40L of `Qwen3.6` and **`99.20%` @12** across 24/24L of `gpt-oss-20b`. Fused Triton `e4m3fn` kernel hits **`22.8×`** with **`0` CUDA-graph recaptures** on live eviction.
5. **CTA:** Apache-2.0, zero-fork `vLLM` plugin, CLI (`expertflow doctor`, `profile`, `generate`), paper, and raw A100/L4 JSON logs: https://github.com/Isk4R1oT/expertflow
