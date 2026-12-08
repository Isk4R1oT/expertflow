# ExpertFlow

**Cross-platform MoE inference acceleration (`NVIDIA CUDA / vLLM 0.35` + `Apple Silicon / MLX`)** for 2025–2026 Sparse Mixture-of-Experts models (`Qwen3.6-35B-A3B` BF16/FP8/4-bit, `openai/gpt-oss-20b`, `Nemotron-3-Nano`):

- **NVIDIA `A100-80GB` (`vLLM 0.35.0`, Zero-Fork Plugin `VLLM_PLUGINS=expertflow`):**
  - **Lossless `FULL CUDA Graph` + native `expert_map` + Live LFU:** **`90.99–118.19 tok/s`** at `c=1` (**`52.2%–67.8%` of 100% Full GPU**, **`8.29×–10.77×`** vs stock `vLLM`), **`315–435 tok/s`** at `c=30` (**`8.12×–11.21×`** vs stock).
  - **Asymmetric Hot-BF16 / Cold-INT2 (`Fused Triton INT2-UVA`, `7.11×` smaller than BF16 inside `FULL CUDA Graph`):** breaks the physical lossless PCIe 4.0 roofline by **`2.75×`** at 50% VRAM (`21.17 → 58.21 tok/s`) and reaches **`83.22 tok/s` (`53.7%` of Full GPU, `261.45 tok/s` at `c=30`)** at 70% VRAM on 70 GiB BF16 `Qwen3.6-35B-A3B`.
- **Apple Silicon `MacBook M5 24GB` (`ExpertFlow-MLX`):**
  - Runs 20.4 GB `Qwen3.6-35B-A3B-4bit` (which **crashes stock `mlx-lm 0.32.2` with Metal OOM**) using **Single-Pass Fused `w13` (`up+gate`) 3-bit MoE (`gs=128`) + exact 4-bit Dense/Attention** at **`47.7–51.0 tok/s`** (**`2.37×–2.64×` faster than `srcterm/streamlx`**, **`0` SSD reads**, `15.1 GiB` peak RAM, **`PPL 21.72 vs 20.72`**, `ΔNLL = +0.047`) and **`55.06 tok/s`** (`2.56×`, `12.64 GiB`) in `2-bit` MoE mode.

![Apple M5 24GB Live Streaming Race: ExpertFlow-MLX vs srcterm/streamlx](figures/expertflow_vs_streamlx_m5_final.png)
*(Watch the real-time 1.0× 1080p MP4 screencast: [`figures/expertflow_vs_streamlx_m5_screencast.mp4`](figures/expertflow_vs_streamlx_m5_screencast.mp4))*

![Zero-Sync FULL CUDA Graph + Live LFU on vLLM 0.35.0 (A100-80GB, 8.29x-10.32x)](figures/fig6_a100_80g_fullcg_lfu_10x.png)

## Why ExpertFlow?

Modern Sparse MoE models have **128–256 fine-grained experts per layer** (`30–235+ GB` total weights) while activating only `top-6` to `top-8` experts per token. When total weights exceed VRAM, naive CPU offloading stalls on PCIe transfers, static KV/Expert splits OOM under agentic `128K–256K` contexts, and dynamic expert eviction breaks `FULL CUDA Graph` capture.

**ExpertFlow** solves all three with zero offline predictor training and zero model modification:

1. **Zero-Training Shared-Boosted Lookahead (`expertflow.lookahead`)**: Projects `RMSNorm^(l+1)(h_mid + shared_out) @ W_gate^(l+1)^T` on layer `l` to predict layer `l+1` routed experts with **`91.99%` recall@16 (`95.32%` @24)** — without training 40–94 separate predictor MLPs.
2. **Warm-Fill + Roofline-Filtered Prefetch + `CPU-Tail` (`expertflow.dispatcher`, `expertflow.runtime`)**: Warms free VRAM slots immediately; once full, skips PCIe transfers for cold low-token misses (`cpu_ms < pcie_ms`) and computes them asynchronously on CPU threads directly in pinned Host RAM while GPU executes hot experts.
3. **CUDA-Graph-Safe `UnifiedElasticPool` (`KV ↔ Experts`) + Fused Triton Kernel (`expertflow.pool`, `expertflow.triton_kernels`)**: Single pre-allocated VRAM super-block slab indexed via a fixed-address GPU indirection table `slot_map[L, E] -> slot_id`. Fused Triton `Slot-Indexed MoE FFN` reads `slot_map` directly on GPU (`0` host syncs, **`0` CUDA-graph recaptures** on live eviction/relocation).

---

## Real Hardware Benchmarks

### 1. Breaking the PCIe 4.0 Roofline: Asymmetric Hot-BF16 / Cold-INT2 (`Fused Triton INT2-UVA` inside `FULL CUDA Graph`, `A100-80GB`, 70 GiB `Qwen/Qwen3.6-35B-A3B`)
Sources: [`results/day12_a100_int2/`](results/day12_a100_int2/) & [`src/expertflow/triton_int2_cold.py`](src/expertflow/triton_int2_cold.py)

By keeping LFU-hot experts in exact BF16 inside GPU HBM (`vLLM` native `expert_map`) and streaming only the rare cold tail via our custom **Fused Triton `INT2-UVA` kernel** (`group_size=128`, `0.88 MB/expert` vs `6.29 MB` BF16 = **`7.11×` less PCIe traffic**, `max_abs_err = 0.000964`, `0` host syncs inside `FULL CUDA Graph`):

| Configuration (`vLLM 0.35.0`, `A100-80GB`, 70 GiB BF16) | VRAM | Cold Tail | `c=1` (`tok/s`) | `% Full GPU` | vs Lossless 50% | `c=30` (`tok/s`) |
|---|---:|---|---:|---:|---:|---:|
| `100% Full GPU BF16 (FULL CG)` | 100% | None | 154.87 | 100.0% | 7.32× | 1,636.81 |
| `ExpertFlow 50% + Live LFU (Lossless BF16)` | 50% | BF16 | 21.17 | 13.7% | 1.00× | 75.75 |
| **`ExpertFlow 50% + Fused Triton INT2-UVA`** | **50%** | **INT2 (`7.11×` smaller)** | **58.21** | **37.6%** | **`2.75×` faster!** | **134.78** (`1.78×`) |
| **`ExpertFlow 70% + Fused Triton INT2-UVA`** | **70%** | **INT2 (`7.11×` smaller)** | **83.22** | **53.7%** | **`3.93×` faster!** | **261.45** (`3.45×`) |

### 2. Apple Silicon (`MacBook M5 24GB`, `MLX`): Head-to-Head vs GitHub SOTA on Live `Qwen3.6-35B-A3B-4bit` (`20.4 GB`)
Sources: [`src/expertflow/mlx_fused.py`](src/expertflow/mlx_fused.py), [`results/day13_m5_screencast_traces.json`](results/day13_m5_screencast_traces.json), [`results/day14_m5_fused_quality_ppl.json`](results/day14_m5_fused_quality_ppl.json), [`scripts/demo_m5_live_race.py`](scripts/demo_m5_live_race.py)

By fusing `up_proj + gate_proj` into a single `w13` quantized tensor (`2 gather_qmm` calls per MoE layer instead of `6`) and keeping dense Attention, GatedDeltaNet, embeddings, and `lm_head` in exact original 4-bit while compressing routed MoE experts to `3-bit (gs=128)` on the fly shard-by-shard:

| GitHub Engine (`Apple M5 24GB`, `Qwen3.6-35B-A3B-4bit`, `128` tok) | Peak Metal RAM | `tok/s` | vs `streamlx` | SSD Reads | `PPL` (154-tok corpus) |
|---|---:|---:|---:|---:|---:|
| `ml-explore/mlx-lm 0.32.2` (stock) | **CRASH (Metal OOM)** | 0.00 | — | — | 20.723 (ref) |
| `huckiyang/mlx-moe-offload` | Requires `+20.4 GB` disk repack | — | — | — | — |
| `srcterm/streamlx` (GitHub SOTA, 11 GiB budget) | 12.69 GiB | 18.04–21.50 | 1.00× | ~5,757 | 20.723 |
| `ExpertFlow-MLX` (Lossless Zero-Repack `F_NOCACHE` SSD) | 13.12 GiB (`1.02s` load) | 18.61 | 0.87× | 1,921 (`3.0×` fewer) | 20.723 (exact) |
| `ExpertFlow-MLX` (Split Hot-4bit 96 + Cold-3bit 160) | 15.95 GiB | 36.00 | 1.67× | 0 | `ΔNLL +0.013` |
| **`ExpertFlow-MLX` (Single-Pass Fused `w13` 3-bit, `gs=128`)** | **15.11 GiB** | **47.67–51.04** | **`2.37×–2.64×` faster!** | **0** | **21.718 (`ΔNLL +0.047`)** |
| **`ExpertFlow-MLX` (Single-Pass Fused `w13` 2-bit, `gs=64`)** | **12.64 GiB** | **55.06** | **`2.56×` faster!** | **0** | 34.167 |

### 3. Live Zero-Fork `vLLM 0.35.0` — Lossless Zero-Sync `FULL CUDA Graph` + Native `expert_map` + Live LFU (`NVIDIA A100-SXM4-80GB`, `Qwen/Qwen3.6-35B-A3B-FP8`)
Sources: [`results/day9/`](results/day9/) & [`results/day10/`](results/day10/)

Because `Qwen/Qwen3.6-35B-A3B-FP8` (`~35 GiB`) fits entirely inside an `A100-80GB`, we measure the **exact 100% Full-GPU ceiling** (`174.38 tok/s` at `c=1`, `2,099.92 tok/s` at `c=30`) on the exact same silicon and benchmark an offload ladder (`50%`, `70%`, `85%` experts in VRAM) using **Zero-Sync `FULL CUDA Graph`** (`_HotLayerProxy.expert_map = slot_map`, `_ColdLayerProxy.expert_map = cold_map`, `0` `torch.where()`, `0` CPU syncs, `0` CUDA-graph recaptures on Live LFU rebalance):

| Configuration (`vLLM 0.35.0`, 1× A100-80GB) | VRAM Experts | `c=1` (`tok/s`) | `% of Full GPU` | `c=1` vs Stock | `c=30` (`tok/s`) | `c=30` vs Stock |
|---|---:|---:|---:|---:|---:|---:|
| **`100% Full GPU (FULL CUDA Graph)`** | 100% | **174.38** | **100.0%** | — | **2,099.92** | — |
| `Stock vLLM offload (CG)` | Offload | 10.97 | 6.3% | 1.00× | 38.84 | 1.00× |
| `ExpertFlow 50% + Live LFU (FULL CG, Pure)` | 50.0% | **35.50** | **20.4%** | **3.24×** | **104.19** | **2.68×** |
| `ExpertFlow 70% + Live LFU (FULL CG, Pure)` | 69.9% | **64.80** | **37.2%** | **5.91×** | **182.07** | **4.69×** |
| **`ExpertFlow 85% + Live LFU (FULL CG, Pure)`** | **85.2%** | **90.99** | **52.2%** | **8.29×** | **315.22** | **8.12×** |
| **`ExpertFlow 85% + Live LFU + Native MTP k=3`** | **85.2%** | **98.23** | **56.3%** | **8.95×** | **400.81** | **10.32×** |

- **Why `FULL CUDA Graph` is a game-changer:** On 40-layer Gated DeltaNet `Qwen3.6`, disabling CUDA Graphs (`enforce_eager=True`) drops even `100% Full GPU` by **`17.9×`** (`174.38 → 9.76 tok/s` at `c=1`). Using `vLLM`'s native `expert_map` (`-1` skips non-resident experts inside GPU kernels) eliminates all host syncs and achieves **`97.6%` of the theoretical PCIe 4.0 hardware roofline** (`56.02` vs `57.4 tok/s` before LFU; **`90.99–98.23 tok/s`** after Live Zero-Recapture LFU).

### 2. Live Zero-Fork `vLLM 0.34.0` Plugin (`NVIDIA A100-SXM4-40GB`, `Qwen/Qwen3.6-35B-A3B` Full BF16, 70 GiB)
Sources: [`day8_a100_qwen36_bf16_baseline.json`](results/day8_a100_qwen36_bf16_baseline.json), [`day8_a100_qwen36_bf16_expertflow_h120_mtp0.json`](results/day8_a100_qwen36_bf16_expertflow_h120_mtp0.json), [`day8_a100_qwen36_bf16_expertflow_h112_mtp3.json`](results/day8_a100_qwen36_bf16_expertflow_h112_mtp3.json)

Running unmodified **April 2026 `Qwen/Qwen3.6-35B-A3B` (Full BF16, 70 GiB, 40L × 256E)** on **1× `NVIDIA A100-SXM4-40GB`** via `EXPERTFLOW_ENABLE=1 VLLM_PLUGINS=expertflow` (Split Hot/Cold VRAM cache + expert-only UVA offload, `0` vLLM core edits):

| Configuration (`vLLM 0.34.0`, 1× A100-40GB) | `c=1` Decode (`256` tok) | `c=1` Speedup | `c=30` Service (`7,680` tok) | `c=30` Speedup | Cost (`$/1M tok` @ `$1.50/hr`) | Output Exact Match |
|---|---:|---:|---:|---:|---:|:---:|
| Stock `vLLM 0.34.0` (`--cpu-offload-gb 42`) | 3.35 tok/s (`76.5s`) | 1.00× | 27.64 tok/s (`277.8s`) | 1.00× | \$15.08 | Reference |
| **ExpertFlow (`hot=120`, Pure, No MTP)** | **8.57 tok/s** (`29.9s`) | **2.56×** | **94.23 tok/s** (`81.5s`) | **3.41×** | **\$4.42 (`3.41×` cheaper)** | **100.0% char-for-char** |
| **ExpertFlow (`hot=112`) + Native `MTP k=3`** | **11.72 tok/s** (`21.8s`) | **3.50×** | **74.87 tok/s** (`102.6s`) | **2.71×** | **\$5.57 (`2.71×` cheaper)** | Lossless (native MTP) |

- **Live Zero-Fork `vLLM 0.34.0` on `NVIDIA L4` (22 GiB, `Qwen/Qwen3.6-35B-A3B-FP8`)** ([`day6`](results/day6_vllm_expertflow.json), [`day7`](results/day7_vllm_decode_expertflow_split.json), [`day7_mtp`](results/day7_vllm_expertflow_mtp.json)):
  - Server startup: **`2.17×` faster** (`482.0s → 222.5s`)
  - 30 users × 5.5K context (`163.7K` prompt): **`1.56×`** (`4.28 → 6.70 gen tok/s`) | 55.3K deep agent: **`1.66×`** (`0.42 → 0.70 gen tok/s`)
  - Pure decode `c=30` (`7,680` tok): **`1.40×`** (`46.19 → 64.55 tok/s`, `\$4.21 → \$3.01 / 1M tok`) | `c=1` (+ MTP `k=3`): **`1.82×`** (`6.33 → 11.50 tok/s`).
  - **Why A100 achieves `3.41×` vs L4 `1.40×`:** A100-40GB has a **`126×`** HBM2e-to-PCIe bandwidth ratio (`1,555 GB/s` vs `12.3 GB/s`) and caches `120/256` (`47%`) experts in VRAM (`~92%` Zipf hit rate), whereas L4 has a `24×` ratio (`300 GB/s` vs `12.3 GB/s`) and only 22 GiB VRAM (`~25–30%` experts cached).

### 2. Cross-Architecture Zero-Training Lookahead (ALL Layers, 0 Training Steps)
Sources: [`results/day2_full_40L_results.json`](results/day2_full_40L_results.json) & [`results/day4_cross_arch_results.json`](results/day4_cross_arch_results.json)

| Model (2025–2026 Frontier MoE) | Layers Evaluated | Experts (`top-k`) | `h_mid` (`@k`) | **`RMSNorm(h_mid)` (`@k`)** | **`@2k`** | **`@3k`** |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3.6-35B-A3B-FP8`** (Gated DeltaNet) | **40 / 40** | 256 (`top-8`) | 78.76% | **80.88%** | **94.33%** | **96.74%** |
| **`openai/gpt-oss-20b`** (Sliding + Full Attn) | **24 / 24** | 32 (`top-4`) | 62.73% | **87.08%** | **98.02%** | **99.20%** |

- **2-layer lookahead (`l → l+2`) on `Qwen3.6-35B-A3B-FP8` (`A100-40GB`)**: **`85.02%` @16**, **`89.98%` @24** ([`day1_probe_results.json`](results/day1_probe_results.json)).
- **Measured PCIe vs CPU-Tail Roofline (`11.49 GB/s` pinned H2D)**: For `Qwen3.6 FP8` (`3.0 MiB/expert`), `m=1` token CPU-Tail (`0.0943 ms`) is **`3.06×` faster** than PCIe H2D + GPU (`0.2884 ms`), with crossover $\tau^* \in (16, 32)$.

### 3. End-to-End `ExpertFlow v4` (Fused Triton + Lookahead + CPU-Tail + MTP, `NVIDIA L4`)
Source: [`results/day4_e2e_v4_results.json`](results/day4_e2e_v4_results.json) (20% VRAM = 6 GiB pool for 40L × 256E `Qwen3.6`)

| Workload | Reactive Offload | ExpertFlow v3 | **ExpertFlow v4 (Triton)** | Speedup vs Reactive | PCIe (`v4`) |
|---|---:|---:|---:|---:|---:|
| `c = 4` | 10.0 tok/s | 20.9 tok/s | **25.8 tok/s** | **2.58×** | `0.0 MiB/step` |
| `c = 8` | 9.6 tok/s | 32.9 tok/s | **27.8 tok/s** | **2.90×** | `0.0 MiB/step` |
| **`c = 16`** | 7.3 tok/s | 38.5 tok/s | **41.6 tok/s** | **5.70×** | `6.75 MiB/step` |
| `c = 32` | 9.3 tok/s | 43.5 tok/s | **43.4 tok/s** | **4.67×** | `19.5 MiB/step` |
| **`c = 16 + MTP (k=4, α=0.80)`** | 7.3 tok/s | — | **43.4 tok/s** | **5.95×** | `43.5 MiB/step` |

### 4. Agentic Long-Context KV Ramp (`4K → 256K → 32K`, `c = 8`, 16 GiB Unified Pool, `NVIDIA L4`)
- `static_50_50`: `30.7–32.2 tok/s` → **`OOM_PREEMPTED (0.0 tok/s)` at `256K`**.
- `static_overreserve_kv`: survives `256K` (`29.12 tok/s`), throttled to `28.56–28.89 tok/s` everywhere.
- **`expertflow_elastic`**: **`40.31 tok/s`** at `4K` (`+40%`) → **`30.24 tok/s`** at `256K` (**`0 OOM`**) → **`38.62 tok/s`** after KV release.

### 5. Fused Triton `Slot-Indexed MoE FFN` + `FULL CUDA Graph` + `MTP` (`NVIDIA L4`)
Source: [`results/day3_triton_mtp_results.json`](results/day3_triton_mtp_results.json)

| Batch (`M`) | Python Expert Loop | Triton Eager | **Triton + FULL CUDA Graph** | Speedup | `max_abs_err` (BF16) |
|---:|---:|---:|---:|---:|---:|
| `1` | 1.575 ms | 0.139 ms | **0.100 ms** | **15.73×** | `0.00000` |
| `8` | 11.112 ms | 1.095 ms | **1.091 ms** | **10.18×** | `0.00391` |
| `16` | 25.213 ms | 1.606 ms | **1.603 ms** | **15.73×** | `0.00003` |
| **`32`** | 45.602 ms | 2.008 ms | **2.000 ms** | **22.80×** | `0.01562` |

- **Live CUDA Graph Mutation (`relocate 3 → slot 63`, `evict 7 → -1`)**: **`graph_recaptures: 0`**, `max_abs_err = 0.00391` before and after (`exact_within_bf16_tol: true`).
- **Native SM89/SM90 FP8 (`e4m3fn`) Triton Kernel ([`day5_fp8_triton_results.json`](results/day5_fp8_triton_results.json))**: Adds **`1.80×`** (`M=4`, `0.337 ms` vs `0.606 ms`) and **`1.76×`** (`M=8`, `0.622 ms` vs `1.091 ms`) extra speedup over BF16 Triton while **halving VRAM footprint (`2.0×`)** — **`0` CUDA-graph recaptures**, `max_abs_err = 0.00049`.
- **MTP Speculative Decoding (`k = 4`, `α = 0.80`)**: Adds **`+28.4%`** throughput on top of `ExpertFlow v3` (`33.5 → 43.0 tok/s` at `c = 16`).

### 6. Live End-to-End HF Generation (`Qwen/Qwen3.6-35B-A3B-FP8` on 1× NVIDIA L4 22.03 GiB)
Source: [`results/day5_live_qwen36_results.json`](results/day5_live_qwen36_results.json)
- **`HF device_map="auto"` (`max_memory=14GiB`)**: Crashes with `torch.OutOfMemoryError` inside `accelerate._onload_weights(layer.mlp.experts)` while attempting to copy an entire 256-expert layer (`768 MiB`) to VRAM.
- **`expertflow generate Qwen/Qwen3.6-35B-A3B-FP8 --vram-cache-gib 11.0`**: Streams coherent live tokens with **`71.41%`** VRAM expert hit rate (`3,921` VRAM hits + `518` live Zero-Training Lookahead prefetch hits on cold 16-token run) and **`382.76 MiB/tok`** PCIe traffic (`0.00%` quality loss — invokes native `FP8Experts.linear` unchanged).

---

## Quickstart

```bash
pip install -e ".[dev]"

# Inspect local GPU, SM FP8 capability, Triton, and pinned PCIe H2D bandwidth
expertflow doctor

# Compute UnifiedElasticPool sizing, Roofline crossover, and vLLM plugin env vars
expertflow profile --model qwen3.6-35b-a3b-fp8 --vram-gib 24
expertflow profile --model nemotron-3-nano-30b-a3b-fp8 --vram-gib 24

# Generate live tokens from a 35B+ FP8 MoE on a single 24GB GPU
expertflow generate Qwen/Qwen3.6-35B-A3B-FP8 --vram-cache-gib 11.0 --max-new-tokens 64

# Run unit tests
pytest -v
```

### Technical Paper & `vLLM` RFC Proposal
- **Preprint (LaTeX + compiled PDF):** [`paper/main.pdf`](paper/main.pdf) | [`paper/main.tex`](paper/main.tex)
- **`vLLM` Maintainer Proposal (`#66368`, `#54593`, `#61150`):** [`docs/vllm_rfc_proposal.md`](docs/vllm_rfc_proposal.md)

### Zero-Fork `vLLM 0.34.0` Plugin Integration
`expertflow` registers a `vllm.general_plugins` entry point (`expertflow = "expertflow.vllm_plugin:register"`). Zero patches to `vLLM` source code are required:

```bash
export EXPERTFLOW_ENABLE=1
export VLLM_PLUGINS=expertflow
export EXPERTFLOW_HOT_SLOTS=120        # Auto-clamped safely via torch.cuda.mem_get_info
export EXPERTFLOW_VRAM_RESERVE_GIB=2.0 # OOM-proof headroom guard
```

Run `python scripts/tco_analysis.py` to reproduce the `$/1M tokens` TCO table from raw GPU JSON logs.

---

## Figures

| Zero-Training Lookahead (40/40L) | End-to-End Throughput (`v4` Triton) |
|---|---|
| ![Zero-Training Lookahead](figures/fig1_zero_training_lookahead_40L.png) | ![Batch Scaling v4](figures/fig2_e2e_batch_scaling_v4.png) |

| Agentic KV Ramp (`4K → 256K`, `0 OOM`) | Fused Triton + `FULL CUDA Graph` (`22.8×`) |
|---|---|
| ![Elastic KV Ramp](figures/fig3_elastic_kv_ramp.png) | ![Triton CUDA Graph](figures/fig4_triton_cuda_graph.png) |

---

## Prior Art & Positioning

Prior 2024–2026 MoE serving papers and RFCs introduced individual pieces of this stack in isolation, each leaving a critical bottleneck open:

| System / Paper | Zero-Training Lookahead | Roofline `PCIe vs CPU-Tail` | Unified `KV ↔ Experts` Pool | CUDA-Graph-Safe Triton `slot_map` | Lossless (`0.00%`) |
|---|:---:|:---:|:---:|:---:|:---:|
| `Pre-gated MoE` / `ProMoE` / `Mira` | No (trained predictors) | No | No | No | Yes |
| `HOBBIT` | No | Mixed-precision | No | No | No (lossy) |
| `HybriMoE` / `KTransformers` | No | Yes | No (static split) | No | Yes |
| `Unified GPU Memory` / `vLLM RFC #33869` | No | No | Conceptual / RFC | Partial | Yes |
| **ExpertFlow (this repo)** | **Yes (`96.7%`–`99.2%`)** | **Yes (`2,768×` less PCIe)** | **Yes (`0 OOM` @256K)** | **Yes (`22.8×`, `0` recaptures)** | **Yes (`0.00%`)** |

**Key empirical insight:** Naive lookahead prefetching *degrades* throughput at batch `c = 4..32` because prefetching cold 1-token experts saturates PCIe (`1,762+ MiB/step`). Combining **Warm-Fill** (populate free VRAM slots first) with **Roofline-Filtered Prefetch + Async `CPU-Tail`** eliminates PCIe thrashing (`2,768×` reduction) while `slot_map` indirection inside a fused Triton kernel keeps `FULL CUDA Graph` capture intact across live KV-driven evictions.

## Scope & Reproducibility

- **Full-model weight probes** (`day1_probe_results.json`, `day2_full_40L_results.json`, `day4_cross_arch_results.json`) were measured directly on unmodified Hugging Face weights of `Qwen/Qwen3.6-35B-A3B-FP8` (all 40/40 MoE layers) and `openai/gpt-oss-20b` (all 24/24 MoE layers) on NVIDIA A100-SXM4-40GB and NVIDIA L4 (SM89).
- **Live zero-fork `vLLM 0.34.0` benchmarks** (`day6_vllm_*.json`, `day7_vllm_*.json`, `day8_a100_qwen36_bf16_*.json`) run unmodified `vLLM 0.34.0` with `EXPERTFLOW_ENABLE=1 VLLM_PLUGINS=expertflow` on `NVIDIA A100-SXM4-40GB` and `NVIDIA L4` serving `Qwen/Qwen3.6-35B-A3B` (BF16 and FP8), with 100.0% character-for-character greedy token parity verified against stock `vLLM`.
- **Standalone runtime benchmarks** (`day2_agentic_results_v3.json`, `day3_triton_mtp_results.json`, `day4_e2e_v4_results.json`, `day5_fp8_triton_results.json`) execute real VRAM super-block slabs, real pinned H2D DMA on `prefetch_stream`, real fused Triton kernels (BF16 + native FP8) + `FULL CUDA Graph` capture, and real CPU-Tail worker threads matching `Qwen3.6-35B-A3B` geometry (`40L × 256E`).

## License
Apache-2.0 — Copyright 2026 Igor Afonin.
