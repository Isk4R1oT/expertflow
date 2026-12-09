#!/usr/bin/env python3
"""Comprehensive GPU Empirical Validation for vLLM RFC #72909 (Reviewer Checklist).

Addresses all 6 reviewer requests with real GPU measurements:
1. Standard Quality Evidence (`allenai/OLMoE-1B-7B-0125-Instruct`, pure unquantized BF16 64E top-8):
   - WikiText-2 (`wikitext-2-raw-v1` test split, `ctx=1024`, `16,384` tokens) perplexity across:
     Full BF16, Uniform INT4, Hot-BF16 + Cold-INT4 (70%/50%), Hot-BF16 + Cold-INT2 (70%/50%).
   - Downstream GSM8K (`openai/gsm8k` test split, 20 math reasoning problems, exact numerical match).
   - Downstream Python Code Synthesis (10 algorithmic tasks verified via live `exec()` assertions).
2. Quantization Method & Cross-Domain Cold Hit-Rate Shift:
   - Asymmetric RTN (`group_size=128`), LFU hot set calibrated on WikiText-2 train prose (`4,096` tok),
     then cold-expert routing fraction measured at 50% and 70% residency on WikiText-2 test, GSM8K, and Code.
3. Bit-Width Flexibility (`INT4` vs `INT2` vs `BF16` Pinned-Host PCIe UVA inside `FULL CUDA Graph`,
   `Qwen3.6-35B` layer geometry `E=256, K=2048, N=512, top_k=8`).
4. Hot-Set Updates & Determinism:
   - `deterministic=False` (`tl.atomic_add`) vs `deterministic=True` (batch-invariant slot reduction)
     latency + bit-exact batch invariance verification + live `update_cold_map_inplace_` inside `CUDAGraph`.
5. Measured 2-Stream Hot-HBM + Cold-UVA Overlap (`HotColdStreamOverlapRunner` inside `FULL CUDA Graph`).
6. Hardware Scope & Link-Bandwidth Crossover (`PCIe 4.0`, `PCIe 5.0`, `GH200 NVLink-C2C`).
"""
from __future__ import annotations

import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from expertflow.uva_compressed_moe import (
    HotColdStreamOverlapRunner,
    dequantize_unpack_uva_int,
    pack_cold_experts,
    quantize_pack_uva_int,
    triton_uva_cold_moe_forward,
    update_cold_map_inplace_,
)

MODEL_ID = "allenai/OLMoE-1B-7B-0125-Instruct"

CODE_TASKS: list[tuple[str, str]] = [
    (
        "Write a Python function `two_sum(nums, target)` returning a tuple `(i, j)` (`i < j`) such that `nums[i] + nums[j] == target`. Return only Python code.",
        "assert tuple(two_sum([2, 7, 11, 15], 9)) == (0, 1)\nassert tuple(two_sum([3, 2, 4], 6)) == (1, 2)",
    ),
    (
        "Write a Python function `is_valid_parentheses(s: str) -> bool` checking balanced `()`, `[]`, `{}`. Return only Python code.",
        "assert is_valid_parentheses('()[]{}') is True\nassert is_valid_parentheses('([)]') is False\nassert is_valid_parentheses('{[]}') is True",
    ),
    (
        "Write a Python function `merge_intervals(intervals)` merging overlapping `[start, end]` intervals. Return only Python code.",
        "assert [list(x) for x in merge_intervals([[1,3],[2,6],[8,10],[15,18]])] == [[1,6],[8,10],[15,18]]",
    ),
    (
        "Write a Python function `binary_search(arr, target)` returning the index of `target` in sorted `arr` or `-1` if missing. Return only Python code.",
        "assert binary_search([1, 3, 5, 7, 9], 7) == 3\nassert binary_search([1, 3, 5, 7, 9], 4) == -1",
    ),
    (
        "Write a Python function `longest_common_prefix(strs)` returning the longest common prefix string among a list of strings. Return only Python code.",
        "assert longest_common_prefix(['flower', 'flow', 'flight']) == 'fl'\nassert longest_common_prefix(['dog', 'racecar', 'car']) == ''",
    ),
    (
        "Write a Python function `max_subarray_sum(nums)` returning the maximum contiguous subarray sum (Kadane's algorithm). Return only Python code.",
        "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4]) == 6\nassert max_subarray_sum([-5, -2, -9]) == -2",
    ),
    (
        "Write a Python function `climb_stairs(n: int) -> int` returning the number of distinct ways to climb `n` steps taking 1 or 2 steps at a time. Return only Python code.",
        "assert climb_stairs(2) == 2\nassert climb_stairs(5) == 8",
    ),
    (
        "Write a Python function `top_k_frequent(nums, k)` returning a set or list of the `k` most frequent elements. Return only Python code.",
        "assert set(top_k_frequent([1,1,1,2,2,3], 2)) == {1, 2}",
    ),
    (
        "Write a Python function `gcd_list(nums)` returning the greatest common divisor of a non-empty list of positive integers. Return only Python code.",
        "assert gcd_list([24, 36, 60]) == 12\nassert gcd_list([7, 13]) == 1",
    ),
    (
        "Write a Python function `flatten_nested(lst)` that recursively flattens arbitrarily nested Python lists of integers into a single flat list. Return only Python code.",
        "assert flatten_nested([1, [2, [3, 4], 5], [], [6]]) == [1, 2, 3, 4, 5, 6]",
    ),
]


def bench_cg(fn: Any, warmup: int = 12, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    ts: list[float] = []
    for _ in range(iters):
        s_ev.record()
        g.replay()
        e_ev.record()
        torch.cuda.synchronize()
        ts.append(s_ev.elapsed_time(e_ev))
    return round(float(np.median(ts)) * 1000.0, 2)


def extract_code_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def extract_last_number(text: str) -> str | None:
    cleaned = text.replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    return nums[-1] if nums else None


def quantize_dequantize_inplace_tensor(w: torch.Tensor, bits: int, group_size: int = 128) -> torch.Tensor:
    """Roundtrip quantize-dequantize `[Out, In]` via exact `quantize_pack_uva_int` (`bits in {2, 4}`)."""
    q, s, z = quantize_pack_uva_int(w.unsqueeze(0), bits=bits, group_size=group_size)
    rec = dequantize_unpack_uva_int(q, s, z, bits=bits, group_size=group_size).squeeze(0)
    return rec.to(dtype=w.dtype, device=w.device)


def run_part_a_uva_benchmarks(
    dev: torch.device,
) -> tuple[float, bool, float, float, dict[str, Any], dict[str, Any], dict[str, Any]]:
    print("\n[Part A] Benchmarking Pinned-Host PCIe UVA INT2 vs INT4, Determinism & 2-Stream Overlap ...", flush=True)
    buf_cpu = torch.empty((64 * 1024 * 1024 // 2,), dtype=torch.bfloat16, pin_memory=True)
    buf_gpu = torch.empty_like(buf_cpu, device=dev)
    for _ in range(5):
        buf_gpu.copy_(buf_cpu, non_blocking=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        buf_gpu.copy_(buf_cpu, non_blocking=True)
    torch.cuda.synchronize()
    pcie_gb_s = round((64.0 / 1024.0) / ((time.perf_counter() - t0) / 30), 2)
    del buf_cpu, buf_gpu
    print(f"   Measured Pinned H2D PCIe Bandwidth: {pcie_gb_s:.2f} GB/s", flush=True)

    e_cold, k_dim, n_dim, top_k = 128, 2048, 512, 8
    torch.manual_seed(42)
    w13_cold_cpu = torch.randn((e_cold, 2 * n_dim, k_dim), dtype=torch.bfloat16) * 0.04
    w2_cold_cpu = torch.randn((e_cold, k_dim, n_dim), dtype=torch.bfloat16) * 0.04

    # Pinned host UVA banks (zero-copy PCIe reads from pinned CPU RAM!)
    packed_int2_pinned = pack_cold_experts(w13_cold_cpu, w2_cold_cpu, bits=2, group_size=128, pin_memory=True)
    packed_int4_pinned = pack_cold_experts(w13_cold_cpu, w2_cold_cpu, bits=4, group_size=128, pin_memory=True)
    packed_int2_uva = packed_int2_pinned.as_uva_views(dev)
    packed_int4_uva = packed_int4_pinned.as_uva_views(dev)
    # Also HBM resident copies to measure pure compute/unpack floor (infinite PCIe bandwidth limit)
    packed_int2_hbm = packed_int2_uva.to_device(dev)
    packed_int4_hbm = packed_int4_uva.to_device(dev)
    assert packed_int2_uva.w13_q.data_ptr() != packed_int2_hbm.w13_q.data_ptr()
    del w13_cold_cpu, w2_cold_cpu, packed_int2_pinned, packed_int4_pinned

    cold_map = torch.tensor([-1] * 128 + list(range(128)), device=dev, dtype=torch.int32)
    x_1 = torch.randn((1, k_dim), device=dev, dtype=torch.bfloat16)
    tw_1 = torch.full((1, top_k), 1.0 / top_k, device=dev, dtype=torch.bfloat16)

    uva_kernel_latencies: dict[str, Any] = {}
    for n_cold in (0, 1, 2, 3, 4):
        ids_list = list(range(top_k - n_cold)) + [128 + j * 7 for j in range(n_cold)]
        t_ids = torch.tensor([ids_list], device=dev, dtype=torch.int32)

        us_int2_uva = bench_cg(lambda t_ids=t_ids: triton_uva_cold_moe_forward(x_1, t_ids, tw_1, cold_map, packed_int2_uva, deterministic=False))
        us_int4_uva = bench_cg(lambda t_ids=t_ids: triton_uva_cold_moe_forward(x_1, t_ids, tw_1, cold_map, packed_int4_uva, deterministic=False))
        us_int2_det = bench_cg(lambda t_ids=t_ids: triton_uva_cold_moe_forward(x_1, t_ids, tw_1, cold_map, packed_int2_uva, deterministic=True))
        us_int4_det = bench_cg(lambda t_ids=t_ids: triton_uva_cold_moe_forward(x_1, t_ids, tw_1, cold_map, packed_int4_uva, deterministic=True))
        us_int2_hbm = bench_cg(lambda t_ids=t_ids: triton_uva_cold_moe_forward(x_1, t_ids, tw_1, cold_map, packed_int2_hbm, deterministic=False))
        us_int4_hbm = bench_cg(lambda t_ids=t_ids: triton_uva_cold_moe_forward(x_1, t_ids, tw_1, cold_map, packed_int4_hbm, deterministic=False))
        bf16_pcie_floor_us = round((n_cold * 6.0 * 1024 * 1024) / (pcie_gb_s * 1e9) * 1e6, 2)

        uva_kernel_latencies[f"n_cold={n_cold}"] = {
            "bf16_raw_pcie_dma_floor_us": bf16_pcie_floor_us,
            "int4_uva_atomic_us": us_int4_uva,
            "int4_uva_deterministic_us": us_int4_det,
            "int2_uva_atomic_us": us_int2_uva,
            "int2_uva_deterministic_us": us_int2_det,
            "int4_hbm_compute_floor_us": us_int4_hbm,
            "int2_hbm_compute_floor_us": us_int2_hbm,
        }
        print(
            f"   n_cold={n_cold}: BF16_PCIe_floor={bf16_pcie_floor_us:6.1f}us | "
            f"INT4_UVA={us_int4_uva:5.1f}us (det={us_int4_det:5.1f}us) | "
            f"INT2_UVA={us_int2_uva:5.1f}us (det={us_int2_det:5.1f}us)",
            flush=True,
        )

    # Batch-invariance check at M=8 vs M=1 in deterministic=True
    x_8 = torch.randn((8, k_dim), device=dev, dtype=torch.bfloat16)
    ids_8 = torch.randint(0, 256, (8, top_k), device=dev, dtype=torch.int32)
    tw_8 = torch.softmax(torch.randn((8, top_k), device=dev, dtype=torch.float32), dim=-1).to(torch.bfloat16)
    y_batch = triton_uva_cold_moe_forward(x_8, ids_8, tw_8, cold_map, packed_int4_uva, deterministic=True)
    y_row3 = triton_uva_cold_moe_forward(x_8[3:4], ids_8[3:4], tw_8[3:4], cold_map, packed_int4_uva, deterministic=True)
    batch_invariant_exact = bool(torch.equal(y_batch[3:4], y_row3))
    print(f"   Batch-Invariant Deterministic Exact Match (M=8 row 3 vs M=1): {batch_invariant_exact}", flush=True)
    assert batch_invariant_exact

    # Live in-place `cold_map` update between CUDAGraph replays (0 recaptures, stream-ordered)
    cm_live = cold_map.clone()
    cm_alt = cold_map.clone()
    cm_alt[128] = -1  # promote expert 128 from cold -> hot in-place
    t_ids_live = torch.tensor([[0, 1, 2, 3, 4, 5, 128, 135]], device=dev, dtype=torch.int32)
    for _ in range(3):
        _ = triton_uva_cold_moe_forward(x_1, t_ids_live, tw_1, cm_live, packed_int4_uva, deterministic=True)
    torch.cuda.synchronize()
    g_live = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_live):
        y_cg_live = triton_uva_cold_moe_forward(x_1, t_ids_live, tw_1, cm_live, packed_int4_uva, deterministic=True)
    torch.cuda.synchronize()
    g_live.replay()
    torch.cuda.synchronize()
    norm_before = float(y_cg_live.float().norm().item())
    t_upd0 = time.perf_counter()
    for _ in range(200):
        update_cold_map_inplace_(cm_live, cm_alt)
    torch.cuda.synchronize()
    cold_map_update_us = round((time.perf_counter() - t_upd0) / 200 * 1e6, 2)
    g_live.replay()
    torch.cuda.synchronize()
    norm_after = float(y_cg_live.float().norm().item())
    assert abs(norm_before - norm_after) > 1e-4
    print(
        f"   Live cold_map update inside CUDAGraph: {cold_map_update_us:.2f}us (0 recaptures, norm {norm_before:.4f} -> {norm_after:.4f})",
        flush=True,
    )

    # Measured 2-Stream Hot-HBM + Cold-UVA Overlap inside FULL CUDA Graph
    # Use 18 unique resident hot BF16 experts (~113 MB > L4's 48 MB L2 cache, preventing artificial L2 caching
    # across replays and reflecting real 40-layer HBM expert streaming at c=4) + 2 cold UVA experts!
    w13_hot = torch.randn((18, 2 * n_dim, k_dim), device=dev, dtype=torch.bfloat16) * 0.04
    w2_hot = torch.randn((18, k_dim, n_dim), device=dev, dtype=torch.bfloat16) * 0.04
    x_ov = torch.randn((4, k_dim), device=dev, dtype=torch.bfloat16)  # c=4 batch
    # Exactly 2 cold hits across the batch (experts 130 & 137) + 30 hot hits across 18 resident HBM experts
    ids_ov = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 130],
            [1, 4, 7, 8, 9, 10, 11, 137],
            [0, 2, 5, 8, 12, 13, 14, 15],
            [3, 6, 9, 11, 14, 15, 16, 17],
        ],
        device=dev,
        dtype=torch.int32,
    )
    tw_ov = torch.full((4, top_k), 1.0 / top_k, device=dev, dtype=torch.bfloat16)

    def hot_hbm_fn() -> torch.Tensor:
        # Execute 6-8 hot HBM expert GEMMs (separate workspace from cold Triton kernel -> 0 race!)
        gu = torch.einsum("mk,enk->men", x_ov, w13_hot)
        act = torch.nn.functional.silu(gu[..., :n_dim]) * gu[..., n_dim:]
        y = torch.einsum("men,ekn->mek", act, w2_hot)
        return y.mean(dim=1)

    overlap_runner = HotColdStreamOverlapRunner(device=dev)
    stream_overlap_results: dict[str, Any] = {}
    for tag, bank in [("INT2_UVA", packed_int2_uva), ("INT4_UVA", packed_int4_uva)]:
        us_hot_only = bench_cg(hot_hbm_fn)
        us_cold_only = bench_cg(lambda bank=bank: triton_uva_cold_moe_forward(x_ov, ids_ov, tw_ov, cold_map, bank))
        us_seq = bench_cg(lambda bank=bank: hot_hbm_fn() + triton_uva_cold_moe_forward(x_ov, ids_ov, tw_ov, cold_map, bank))
        us_ovl = bench_cg(lambda bank=bank: overlap_runner.forward(hot_hbm_fn, x_ov, ids_ov, tw_ov, cold_map, bank))
        gain_pct = round((us_seq - us_ovl) / max(1e-6, us_seq) * 100.0, 2)
        speedup = round(us_seq / max(1e-6, us_ovl), 3)
        stream_overlap_results[tag] = {
            "hot_hbm_only_us": us_hot_only,
            "cold_uva_only_us": us_cold_only,
            "sequential_single_stream_us": us_seq,
            "overlapped_two_stream_cudagraph_us": us_ovl,
            "latency_reduction_pct": gain_pct,
            "speedup": speedup,
        }
        print(
            f"   [2-Stream Overlap {tag}] hot={us_hot_only:.1f}us + cold={us_cold_only:.1f}us | "
            f"seq={us_seq:.1f}us -> 2-stream_CG={us_ovl:.1f}us (-{gain_pct:.1f}%, {speedup:.2f}x!)",
            flush=True,
        )

    # Hardware Scope / Link-Bandwidth Crossover Calculation from measured HBM compute floors
    # Bytes/expert for E=256, K=2048, N=512 (3*2048*512 = 3,145,728 weights):
    bf16_mb = 3145728 * 2 / 1e6  # 6.291 MB
    int4_mb = (3145728 * 0.5 + (3145728 / 128) * 4) / 1e6  # 1.671 MB
    int2_mb = (3145728 * 0.25 + (3145728 / 128) * 4) / 1e6  # 0.885 MB
    # Measure genuine 2-expert BF16 HBM matvec floor on this GPU via CUDAGraph
    w13_2e = w13_hot[:2].contiguous()
    w2_2e = w2_hot[:2].contiguous()

    def bf16_2expert_hbm_fn() -> torch.Tensor:
        gu2 = torch.einsum("mk,enk->men", x_1, w13_2e)
        act2 = torch.nn.functional.silu(gu2[..., :n_dim]) * gu2[..., n_dim:]
        return torch.einsum("men,ekn->mek", act2, w2_2e).sum(dim=1)

    c_bf16 = bench_cg(bf16_2expert_hbm_fn)
    c_int4 = uva_kernel_latencies["n_cold=2"]["int4_hbm_compute_floor_us"]
    c_int2 = uva_kernel_latencies["n_cold=2"]["int2_hbm_compute_floor_us"]
    hw_scope: dict[str, Any] = {}
    for link_name, bw_gbs in [
        ("PCIe_4.0_x16_measured", pcie_gb_s),
        ("PCIe_4.0_x16_peak", 25.0),
        ("PCIe_5.0_x16_typical", 52.0),
        ("NVLink_C2C_GH200", 450.0),
    ]:
        t_bf16 = round(max(c_bf16, (2 * bf16_mb / bw_gbs) * 1000.0), 1)
        t_i4 = round(max(c_int4, (2 * int4_mb / bw_gbs) * 1000.0), 1)
        t_i2 = round(max(c_int2, (2 * int2_mb / bw_gbs) * 1000.0), 1)
        hw_scope[link_name] = {
            "link_gb_s": bw_gbs,
            "n_cold2_bf16_uva_us": t_bf16,
            "n_cold2_int4_uva_us": t_i4,
            "n_cold2_int2_uva_us": t_i2,
            "int4_speedup_vs_bf16": round(t_bf16 / t_i4, 2),
            "int2_speedup_vs_bf16": round(t_bf16 / t_i2, 2),
        }
    return (
        pcie_gb_s,
        batch_invariant_exact,
        cold_map_update_us,
        c_bf16,
        uva_kernel_latencies,
        stream_overlap_results,
        hw_scope,
    )


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== RFC #72909 Full GPU Validation on {gpu_name} ===", flush=True)

    (
        pcie_gb_s,
        batch_invariant_exact,
        cold_map_update_us,
        c_bf16,
        uva_kernel_latencies,
        stream_overlap_results,
        hw_scope,
    ) = run_part_a_uva_benchmarks(dev)
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART B: Full Model Quality (WikiText-2 PPL + GSM8K + Code) & Cross-Workload Hit Rate
    #         on Pure Unquantized BF16 `allenai/OLMoE-1B-7B-0125-Instruct` (64E top-8, 16L)
    # -----------------------------------------------------------------------
    print(f"\n[Part B] Loading pure unquantized BF16 {MODEL_ID} (64E top-8) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    wt_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")

    train_text = "\n\n".join([t for t in wt_train["text"] if t.strip()][:400])
    train_ids = tok.encode(train_text)[:4096]
    test_text = "\n\n".join([t for t in wt_test["text"] if t.strip()])
    test_ids = tok.encode(test_text)[:16384]  # 16 full 1024-token windows!

    gsm_prompts: list[tuple[str, str]] = []
    for item in list(gsm_test)[:20]:
        q = item["question"]
        ans_raw = item["answer"].split("####")[-1].strip().replace(",", "")
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": f"Solve concisely and end with `Final Answer: <number>`.\n\nQuestion: {q}"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        gsm_prompts.append((p_str, ans_raw))

    code_prompts = [
        (
            tok.apply_chat_template([{"role": "user", "content": pr}], tokenize=False, add_generation_prompt=True),
            chk,
        )
        for pr, chk in CODE_TASKS
    ]

    # Hook router gates across all 16 layers (64 experts/layer, top-8) to calibrate LFU on WikiText-2 train
    # and measure cross-workload cold hit rates on WikiText-2 test, GSM8K, and Code!
    num_layers = len(model.model.layers)
    num_e_olmoe = 64
    top_k_olmoe = 8
    counts = np.zeros((num_layers, num_e_olmoe), dtype=np.int64)
    hooks = []

    def attach_router_counter() -> None:
        counts.fill(0)
        hooks.clear()
        for li, layer in enumerate(model.model.layers):
            gate_mod = layer.mlp.gate

            def _mk(l_idx: int):
                def _hk(_m: Any, _inp: Any, out: Any) -> None:
                    # Olmoe gate returns router_logits [T, 64]
                    lg = out[0] if isinstance(out, tuple) else out
                    top_i = torch.topk(lg, k=top_k_olmoe, dim=-1).indices.detach().cpu().numpy().reshape(-1)
                    np.add.at(counts[l_idx], top_i, 1)

                return _hk

            hooks.append(gate_mod.register_forward_hook(_mk(li)))

    def remove_hooks() -> None:
        for h in hooks:
            h.remove()
        hooks.clear()

    # 1. Calibrate LFU hot-expert sets on WikiText-2 train (4,096 tokens)
    attach_router_counter()
    with torch.no_grad():
        for st in range(0, len(train_ids), 512):
            inp = torch.tensor([train_ids[st : st + 512]], device=dev)
            _ = model(inp, use_cache=False)
    lfu_train_counts = counts.copy()
    remove_hooks()

    # Build hot masks for 50% (32/64) and 70% (45/64) residency from WikiText-2 train LFU
    hot_masks: dict[str, np.ndarray] = {}
    for pct, k_hot in [("50pct", 32), ("70pct", 45)]:
        hm = np.zeros((num_layers, num_e_olmoe), dtype=bool)
        for li in range(num_layers):
            top_idx = np.argsort(-lfu_train_counts[li])[:k_hot]
            hm[li, top_idx] = True
        hot_masks[pct] = hm

    # 2. Measure cold hit fraction across 3 domains (WikiText-2 test, GSM8K math, Python code)
    domain_token_sets = {
        "wikitext2_test_prose": [test_ids[i : i + 512] for i in range(0, 4096, 512)],
        "gsm8k_math_shift": [tok.encode(p) for p, _ in gsm_prompts],
        "python_code_shift": [tok.encode(p) for p, _ in code_prompts],
    }
    cross_domain_cold_hit_rate: dict[str, Any] = {}
    for dom_name, seqs in domain_token_sets.items():
        attach_router_counter()
        with torch.no_grad():
            for s_ids in seqs[: len(seqs) // 2]:
                _ = model(torch.tensor([s_ids], device=dev), use_cache=False)
        first_half_counts = counts.copy()
        with torch.no_grad():
            for s_ids in seqs[len(seqs) // 2 :]:
                _ = model(torch.tensor([s_ids], device=dev), use_cache=False)
        dom_counts = counts.copy()
        second_half_counts = dom_counts - first_half_counts
        remove_hooks()

        tot_routed = int(dom_counts.sum())
        cold_50 = float(dom_counts[~hot_masks["50pct"]].sum() / max(1, tot_routed) * 100.0)
        cold_70 = float(dom_counts[~hot_masks["70pct"]].sum() / max(1, tot_routed) * 100.0)

        # Online LFU rebalance after first half of shifted workload (via update_cold_map_inplace_, 0 recaptures)
        adapted_counts = (lfu_train_counts // 4) + first_half_counts * 4
        hm50_adapt = np.zeros((num_layers, num_e_olmoe), dtype=bool)
        hm70_adapt = np.zeros((num_layers, num_e_olmoe), dtype=bool)
        for li in range(num_layers):
            hm50_adapt[li, np.argsort(-adapted_counts[li])[:32]] = True
            hm70_adapt[li, np.argsort(-adapted_counts[li])[:45]] = True
        tot_second = max(1, int(second_half_counts.sum()))
        adapt_50 = float(second_half_counts[~hm50_adapt].sum() / tot_second * 100.0)
        adapt_70 = float(second_half_counts[~hm70_adapt].sum() / tot_second * 100.0)

        cross_domain_cold_hit_rate[dom_name] = {
            "total_routed_expert_activations": tot_routed,
            "frozen_prose_lfu_cold_hit_pct_at_50pct_residency": round(cold_50, 2),
            "frozen_prose_lfu_cold_hit_pct_at_70pct_residency": round(cold_70, 2),
            "online_lfu_adapted_cold_hit_pct_at_50pct_residency": round(adapt_50, 2),
            "online_lfu_adapted_cold_hit_pct_at_70pct_residency": round(adapt_70, 2),
        }
        print(
            f"   [Workload Shift {dom_name:22s}] Frozen Cold @50%={cold_50:5.2f}% (@70%={cold_70:5.2f}%) "
            f"-> Online-LFU @50%={adapt_50:5.2f}% (@70%={adapt_70:5.2f}%)",
            flush=True,
        )

    # Save pristine BF16 expert weights on CPU (~11.5 GB RAM out of 53 GB Colab system RAM) so we can
    # evaluate exact WikiText-2 PPL (16,384 tokens, ctx=1024), GSM8K, and Code across all 7 modes cleanly!
    is_fused_3d = hasattr(model.model.layers[0].mlp.experts, "gate_up_proj")
    saved_3d_cpu: list[tuple[torch.Tensor, torch.Tensor]] = []
    saved_experts_cpu: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    for li in range(num_layers):
        exps = model.model.layers[li].mlp.experts
        if is_fused_3d:
            saved_3d_cpu.append(
                (
                    exps.gate_up_proj.data.cpu().clone(),
                    exps.down_proj.data.cpu().clone(),
                )
            )
        else:
            lyr_e = []
            for e in range(num_e_olmoe):
                exp = exps[e]
                lyr_e.append(
                    (
                        exp.gate_proj.weight.data.cpu().clone(),
                        exp.up_proj.weight.data.cpu().clone(),
                        exp.down_proj.weight.data.cpu().clone(),
                    )
                )
            saved_experts_cpu.append(lyr_e)

    def _qdq_3d(w3d: torch.Tensor, bits: int) -> torch.Tensor:
        q, s, z = quantize_pack_uva_int(w3d, bits=bits, group_size=128)
        return dequantize_unpack_uva_int(q, s, z, bits=bits, group_size=128).to(
            dtype=w3d.dtype, device=w3d.device
        )

    def apply_expert_tier_config(residency_key: str | None, cold_bits: int | None) -> None:
        with torch.no_grad():
            for li in range(num_layers):
                exps = model.model.layers[li].mlp.experts
                if is_fused_3d:
                    gup_cpu, dn_cpu = saved_3d_cpu[li]
                    gup_gpu = gup_cpu.to(dev)
                    dn_gpu = dn_cpu.to(dev)
                    if residency_key == "uniform" and cold_bits is not None:
                        gup_gpu = _qdq_3d(gup_gpu, cold_bits)
                        dn_gpu = _qdq_3d(dn_gpu, cold_bits)
                    elif residency_key is not None and cold_bits is not None:
                        cold_idx = torch.tensor(
                            np.where(~hot_masks[residency_key][li])[0],
                            device=dev,
                            dtype=torch.long,
                        )
                        if cold_idx.numel() > 0:
                            gup_gpu[cold_idx] = _qdq_3d(gup_gpu[cold_idx], cold_bits)
                            dn_gpu[cold_idx] = _qdq_3d(dn_gpu[cold_idx], cold_bits)
                    exps.gate_up_proj.data.copy_(gup_gpu)
                    exps.down_proj.data.copy_(dn_gpu)
                else:
                    for e in range(num_e_olmoe):
                        exp = exps[e]
                        gw, uw, dw = saved_experts_cpu[li][e]
                        g_gpu = gw.to(dev)
                        u_gpu = uw.to(dev)
                        d_gpu = dw.to(dev)
                        is_cold = False
                        if residency_key == "uniform":
                            is_cold = True
                        elif residency_key is not None:
                            is_cold = not bool(hot_masks[residency_key][li, e])
                        if is_cold and cold_bits is not None:
                            g_gpu = quantize_dequantize_inplace_tensor(g_gpu, bits=cold_bits, group_size=128)
                            u_gpu = quantize_dequantize_inplace_tensor(u_gpu, bits=cold_bits, group_size=128)
                            d_gpu = quantize_dequantize_inplace_tensor(d_gpu, bits=cold_bits, group_size=128)
                        exp.gate_proj.weight.data.copy_(g_gpu)
                        exp.up_proj.weight.data.copy_(u_gpu)
                        exp.down_proj.weight.data.copy_(d_gpu)

    def eval_wikitext2_ppl(ctx_len: int = 1024) -> float:
        n_win = len(test_ids) // ctx_len
        nlls: list[float] = []
        with torch.no_grad():
            for w_i in range(n_win):
                chunk = torch.tensor([test_ids[w_i * ctx_len : (w_i + 1) * ctx_len]], device=dev)
                out = model(chunk, labels=chunk, use_cache=False)
                nlls.append(float(out.loss.item()))
        return round(math.exp(sum(nlls) / len(nlls)), 4)

    def eval_gsm8k_and_code() -> tuple[float, float]:
        # Batch greedy decode GSM8K (20 items) and Code (10 items)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        gsm_correct = 0
        for b0 in range(0, len(gsm_prompts), 20):
            batch = gsm_prompts[b0 : b0 + 20]
            enc = tok([p for p, _ in batch], return_tensors="pt", padding=True).to(dev)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
            in_len = enc.input_ids.shape[1]
            for idx_b, (_, gold) in enumerate(batch):
                resp = tok.decode(gen[idx_b, in_len:], skip_special_tokens=True)
                pred = extract_last_number(resp)
                if pred is not None and abs(float(pred) - float(gold)) < 1e-4:
                    gsm_correct += 1

        code_passed = 0
        enc_c = tok([p for p, _ in code_prompts], return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            gen_c = model.generate(**enc_c, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len_c = enc_c.input_ids.shape[1]
        for idx_c, (_, test_asserts) in enumerate(code_prompts):
            resp = tok.decode(gen_c[idx_c, in_len_c:], skip_special_tokens=True)
            code_str = extract_code_block(resp)
            ns: dict[str, Any] = {}
            try:
                exec(code_str + "\n" + test_asserts, ns, ns)
                code_passed += 1
            except Exception:
                pass

        return round(100.0 * gsm_correct / len(gsm_prompts), 1), round(100.0 * code_passed / len(code_prompts), 1)

    eval_configs = [
        ("full_bf16_100pct", None, None),
        ("hot70_bf16_cold30_int4_gs128", "70pct", 4),
        ("hot50_bf16_cold50_int4_gs128", "50pct", 4),
        ("hot70_bf16_cold30_int2_gs128", "70pct", 2),
        ("hot50_bf16_cold50_int2_gs128", "50pct", 2),
        ("uniform_int4_100pct_gs128", "uniform", 4),
        ("uniform_int2_100pct_gs128", "uniform", 2),
    ]
    print("   Backed up pristine BF16 experts to host RAM; running 7 quality tiers ...", flush=True)
    quality_results: dict[str, Any] = {}
    for cfg_name, res_key, c_bits in eval_configs:
        apply_expert_tier_config(res_key, c_bits)
        torch.cuda.empty_cache()
        ppl = eval_wikitext2_ppl(ctx_len=1024)
        print(f"      -> {cfg_name}: WikiText-2 PPL={ppl:7.4f} (running GSM8K & Code ...)", flush=True)
        gsm_acc, code_acc = eval_gsm8k_and_code()
        quality_results[cfg_name] = {
            "wikitext2_ppl_ctx1024_16ktok": ppl,
            "gsm8k_20_exact_match_pct": gsm_acc,
            "python_code_10_pass_at_1_pct": code_acc,
        }
        print(
            f"   [Quality {cfg_name:30s}] WikiText-2 PPL={ppl:7.4f} | GSM8K={gsm_acc:5.1f}% | Code={code_acc:5.1f}%",
            flush=True,
        )

    final_report = {
        "gpu": gpu_name,
        "pcie_pinned_h2d_gb_s": pcie_gb_s,
        "batch_invariant_deterministic_exact": batch_invariant_exact,
        "live_cold_map_update_cudagraph_us": cold_map_update_us,
        "bf16_2expert_hbm_floor_us": c_bf16,
        "uva_kernel_latencies_qwen36_256E": uva_kernel_latencies,
        "two_stream_hot_cold_overlap_cudagraph": stream_overlap_results,
        "hardware_link_bandwidth_scope": hw_scope,
        "quality_and_shift_model": MODEL_ID,
        "cross_domain_cold_hit_rate": cross_domain_cold_hit_rate,
        "quality_benchmarks": quality_results,
    }
    out_p = Path("results/vllm_rfc72909_reviewer_validation.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(final_report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSAVED: {out_p}", flush=True)


if __name__ == "__main__":
    main()
