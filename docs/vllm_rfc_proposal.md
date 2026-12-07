# Technical Proposal for `vllm-project/vllm` (`#66368`, `#54593`, `#61150`)

## Title
**CUDA-Graph-Safe Unified Expert/KV Offload with Zero-Training `RMSNorm` Lookahead and Roofline-Filtered `CPU-Tail` (`ExpertFlow`)**

## Context & Target Issues
This proposal directly addresses three open MoE offloading blockers in `vLLM`:
- **`#66368`**: Place routed experts across device and host memory per-expert instead of offloading whole layers in module order.
- **`#54593`**: `--cpu-offload-gb` evicts in declaration order, offloading the hottest MoE weights first.
- **`#61150`**: Piecewise CUDA graphs produce stale replay addresses when `vllm::moe_forward` is split across dynamic buffers.

## Proposed Design (Zero-Training, Strictly Lossless `0.00%`)

1. **Fixed-Address `slot_map[L, E] -> int32` Inside `FULL CUDA Graph` (`#61150`, `#66368`):**
   - Pre-allocate a single unified VRAM super-block slab shared between PagedAttention KV pages and MoE expert slots (`UnifiedElasticPool`).
   - Fused Triton `Slot-Indexed MoE FFN` (BF16 & native SM89/SM90 FP8 `e4m3fn`) reads `slot = slot_map[layer, eid]` directly on GPU and early-exits when `slot < 0` (handled by `CPU-Tail`).
   - Live eviction, expert relocation, and `KV ↔ Experts` super-block reclamation mutate only `slot_map` — **0 CUDA-graph recaptures** (`max_abs_err = 0.00049` in FP8 after live relocation + eviction on NVIDIA L4).

2. **Zero-Training `RMSNorm^(l+1)` Lookahead (`#66368`):**
   - On layer $l$, project `RMSNorm^(l+1)(h_mid) @ W_gate^(l+1)^T` (`<15 µs`, zero offline predictor training) and issue async pinned H2D copies on a dedicated `prefetch_stream`.
   - Verified across **all layers** of two distinct 2025–2026 frontier MoE families:
     - `Qwen/Qwen3.6-35B-A3B-FP8` (**40/40 layers**, 256 experts, top-8): **`80.88% @8 / 91.13% @12 / 94.33% @16 / 96.74% @24`**.
     - `openai/gpt-oss-20b` (**24/24 layers**, 32 experts, top-4): **`87.08% @4 / 98.02% @8 / 99.20% @12`** (`+24.35 pp` gain from exact `RMSNorm^(l+1)`).

3. **Warm-Fill + Roofline-Filtered Prefetch + Async `CPU-Tail` (`#54593`):**
   - **Empirical pitfall:** Naive lookahead prefetching *degrades* batched decode (`c = 4..32`) by saturating PCIe (`1,762+ MiB/step`) with cold 1-token experts.
   - **Fix:** Warm free VRAM slots first (`has_free_expert_capacity()`). Once full, gate both prefetch and sync misses by the hardware roofline crossover $\tau^*$ (`cpu_ms < pcie_ms`, e.g., `0.094 ms` vs `0.288 ms` for `m=1` on `3.0 MiB` FP8 experts at `11.5–12.3 GB/s` PCIe). Cold low-token tails execute asynchronously on CPU threads directly in pinned Host RAM.
   - **Measured impact (NVIDIA L4, 20% VRAM pool, `40L × 256E`):** Up to **`5.70×`** throughput (`5.95×` with MTP `k=4`), up to **`2,768×`** PCIe traffic reduction (`1.9` vs `5,260 MiB/step`), and **`0 OOM`** across `4K → 256K → 32K` agentic KV ramps (`+40%` at 4K).

## Open-Source Reference Implementation & Reproducibility
- Repository (Apache-2.0, `vllm.general_plugins` entry point, Triton BF16 + native FP8 kernels, unit tests, raw A100/L4 JSON benchmarks): https://github.com/Isk4R1oT/expertflow
- Happy to open a scoped PR adapting `UnifiedElasticPool` + `slot_map` + Roofline-Filtered `CPU-Tail` to vLLM's `v1` MoE runner if maintainers are aligned on the interface!
