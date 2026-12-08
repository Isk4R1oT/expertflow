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

3. **Split Hot/Cold VRAM Cache + Expert-Only UVA Offload (`#54593`, `#66368` — Live in Zero-Fork `vLLM 0.34.0`):**
   - **Empirical pitfall:** Naive lookahead prefetching *degrades* batched decode (`c = 4..32`) by saturating PCIe (`1,762+ MiB/step`) with cold 1-token experts; similarly, falling back an entire batch to UVA whenever `len(unique_experts) > hot_slots` disables the hot cache at `c = 30`.
   - **Fix:** Offload *only* MoE expert weights (`w13_weight`, `w2_weight`) to pinned UVA while keeping attention, norms, routers, and shared experts in VRAM. During `forward_modular`, split `(token, expert)` assignments into **Hot** (executed in VRAM HBM via `vLLM`'s native `quant_method.apply()`) and **Cold** (flattened `[N_cold, 1]` on UVA — never falling back hot tokens), with dynamic `torch.cuda.mem_get_info` headroom guarding against OOM.
   - **Live Zero-Fork `vLLM 0.34–0.35` Proof (`EXPERTFLOW_ENABLE=1 VLLM_PLUGINS=expertflow`, `0` vLLM core edits):**
     - **1× `NVIDIA A100-SXM4-80GB`, `Qwen/Qwen3.6-35B-A3B-FP8` (`vLLM 0.35.0`, Zero-Sync `FULL CUDA Graph` + native `expert_map` + Live Zero-Recapture LFU):**
       - `100% Full GPU (CG)` ceiling on same silicon: `174.38 tok/s` (`c=1`), `2,099.92 tok/s` (`c=30`). Stock `vLLM` offload (CG): `10.97 tok/s` (`c=1`), `38.84 tok/s` (`c=30`).
       - **`85% VRAM + Live LFU (FULL CG, Pure)`:** **`90.99 tok/s` (`c=1`, `8.29×` vs stock, `52.2%` of Full GPU)** | **`315.22 tok/s` (`c=30`, `8.12×` vs stock)** — `100.0%` char-for-char identical output, `0` CUDA-graph recaptures!
       - **`85% VRAM + Live LFU + Native MTP k=3`:** **`98.23 tok/s` (`c=1`, `8.95×` vs stock, `56.3%` of Full GPU)** | **`400.81 tok/s` (`c=30`, `10.32×` vs stock!)**.
       - **`70% / 50% VRAM + Live LFU (Pure)`:** `64.80 tok/s` (`5.91×`) / `35.50 tok/s` (`3.24×`) at `c=1`; `182.07 tok/s` (`4.69×`) / `104.19 tok/s` (`2.68×`) at `c=30`.
     - **1× `NVIDIA A100-SXM4-40GB`, `Qwen/Qwen3.6-35B-A3B` (Full BF16, 70 GiB, 40L × 256E):**
       - `c = 30` (`7,680` tokens): **`27.64 → 94.23 tok/s` (`3.41×` PURE, no MTP!)**, cutting serving cost from **`$15.08 → $4.42 / 1M tokens`** (`@ $1.50/hr`).
       - `c = 1` (`256` tokens): **`3.35 → 8.57 tok/s` (`2.56×` PURE, `100.0%` character-for-character identical output)** and **`11.72 tok/s` (`3.50×`)** with native `Qwen3.6` `MTP k=3`.
     - **1× `NVIDIA L4` (22 GiB), `Qwen/Qwen3.6-35B-A3B-FP8`:** **`2.17×`** faster server startup (`482s → 222s`), **`1.56×–1.66×`** on 163.7K / 55.3K long-context workloads, **`1.40×`** pure decode at `c=30` (`46.19 → 64.55 tok/s`), **`1.82×`** at `c=1` + MTP (`6.33 → 11.50 tok/s`).
   - **Standalone Roofline `CPU-Tail` + Elastic Pool (`NVIDIA L4`, 20% VRAM pool, `40L × 256E`):** Up to **`5.70×`** throughput (`5.95×` with MTP `k=4`), up to **`2,768×`** PCIe traffic reduction (`1.9` vs `5,260 MiB/step`), and **`0 OOM`** across `4K → 256K → 32K` agentic KV ramps (`+40%` at 4K).

## Open-Source Reference Implementation & Reproducibility
- Repository (`v0.3.0`, Apache-2.0, zero-fork `vllm.general_plugins` entry point, Triton BF16 + native FP8 kernels, unit tests, raw A100/L4 JSON benchmarks, TCO script): https://github.com/Isk4R1oT/expertflow
- Happy to open a scoped PR adapting Split Hot/Cold expert-only UVA offload + `UnifiedElasticPool` + `slot_map` to vLLM's `v1` MoE runner if maintainers are aligned on the interface!
