#!/usr/bin/env python3
"""Day-3 GPU Benchmark: Fused Triton Slot-Indexed MoE FFN + FULL CUDA Graph + MTP Speculative Decoding.

Runs directly on live NVIDIA L4 / A100:
1. Verifies Triton Slot-Indexed MoE FFN exactness & speedup vs Python expert loop (M = 1, 4, 8, 16, 32).
2. Verifies FULL CUDA Graph capture + live slot relocation + live eviction with 0 recaptures.
3. Benchmarks Speculative Decoding (MTP k = 1, 2, 3, 4, 5 draft tokens, alpha = 0.80 acceptance)
   combined with ExpertFlow v3 (Warm-Fill + Roofline-Filtered Prefetch + CPU-Tail).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/content/expertflow/src")

from expertflow.config import ExpertFlowConfig  # noqa: E402
from expertflow.lookahead import ZeroTrainingLookahead  # noqa: E402
from expertflow.pool import UnifiedElasticPool  # noqa: E402
from expertflow.runtime import ExpertFlowEngine  # noqa: E402
from expertflow.triton_kernels import (  # noqa: E402
    HAS_TRITON,
    slot_indexed_moe_ffn,
    slot_indexed_moe_ffn_reference,
)


def bench_triton_and_cuda_graph() -> dict:
    assert torch.cuda.is_available(), "CUDA GPU required"
    assert HAS_TRITON, "Triton required"
    device = torch.device("cuda")
    torch.manual_seed(42)

    # Exact Qwen3.6-35B-A3B MoE FFN dimensions
    h, inter, num_experts, num_slots, k_top = 2048, 512, 256, 64, 8

    w_gate = torch.randn((num_slots, h, inter), dtype=torch.bfloat16, device=device) * 0.05
    w_up = torch.randn((num_slots, h, inter), dtype=torch.bfloat16, device=device) * 0.05
    w_down = torch.randn((num_slots, inter, h), dtype=torch.bfloat16, device=device) * 0.05

    slot_map = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    slot_map[:num_slots] = torch.arange(num_slots, dtype=torch.int32, device=device)

    def python_loop_moe(x, eids, ews, smap):
        m = x.shape[0]
        out = torch.zeros((m, h), dtype=x.dtype, device=device)
        for t in range(m):
            for k in range(k_top):
                eid = int(eids[t, k].item())
                slot = int(smap[eid].item())
                if slot < 0:
                    continue
                g = x[t] @ w_gate[slot]
                u = x[t] @ w_up[slot]
                out[t] += ews[t, k] * ((torch.nn.functional.silu(g) * u) @ w_down[slot])
        return out

    scaling_rows = []
    for m in (1, 4, 8, 16, 32):
        x = torch.randn((m, h), dtype=torch.bfloat16, device=device)
        # 85% resident hits, 15% misses (slot == -1)
        eids = torch.randint(0, int(num_slots / 0.85), (m, k_top), dtype=torch.int32, device=device).clamp(max=num_experts - 1)
        ews = torch.softmax(torch.randn((m, k_top), dtype=torch.bfloat16, device=device), dim=-1)

        mid_buf = torch.empty((m, k_top, inter), dtype=torch.float32, device=device)
        out_buf = torch.empty((m, h), dtype=torch.bfloat16, device=device)

        # Warmup & correctness check
        ref = slot_indexed_moe_ffn_reference(x, eids, ews, slot_map, w_gate, w_up, w_down)
        got = slot_indexed_moe_ffn(x, eids, ews, slot_map, w_gate, w_up, w_down, mid_buf=mid_buf, out_buf=out_buf)
        max_abs_err = float((got.float() - ref.float()).abs().max().item())

        # Capture FULL CUDA Graph around Triton kernel
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            slot_indexed_moe_ffn(x, eids, ews, slot_map, w_gate, w_up, w_down, mid_buf=mid_buf, out_buf=out_buf)

        # Benchmark Python loop
        iters = 30
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = python_loop_moe(x, eids, ews, slot_map)
        torch.cuda.synchronize()
        py_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # Benchmark eager Triton
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            slot_indexed_moe_ffn(x, eids, ews, slot_map, w_gate, w_up, w_down, mid_buf=mid_buf, out_buf=out_buf)
        torch.cuda.synchronize()
        triton_eager_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # Benchmark Triton inside FULL CUDA Graph
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            g.replay()
        torch.cuda.synchronize()
        triton_graph_ms = (time.perf_counter() - t0) * 1000.0 / iters

        scaling_rows.append(
            {
                "batch_tokens": m,
                "python_loop_ms": round(py_ms, 4),
                "triton_eager_ms": round(triton_eager_ms, 4),
                "triton_cuda_graph_ms": round(triton_graph_ms, 4),
                "speedup_triton_vs_python": round(py_ms / max(1e-6, triton_eager_ms), 2),
                "speedup_graph_vs_python": round(py_ms / max(1e-6, triton_graph_ms), 2),
                "max_abs_err_bf16": round(max_abs_err, 5),
            }
        )

    # Live CUDA-graph slot relocation + eviction proof (0 recaptures)
    m = 8
    x = torch.randn((m, h), dtype=torch.bfloat16, device=device)
    eids = torch.randint(0, num_slots, (m, k_top), dtype=torch.int32, device=device)
    ews = torch.softmax(torch.randn((m, k_top), dtype=torch.bfloat16, device=device), dim=-1)
    mid_buf = torch.empty((m, k_top, inter), dtype=torch.float32, device=device)
    out_buf = torch.empty((m, h), dtype=torch.bfloat16, device=device)

    # Warmup
    slot_indexed_moe_ffn(x, eids, ews, slot_map, w_gate, w_up, w_down, mid_buf=mid_buf, out_buf=out_buf)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        slot_indexed_moe_ffn(x, eids, ews, slot_map, w_gate, w_up, w_down, mid_buf=mid_buf, out_buf=out_buf)

    g.replay()
    torch.cuda.synchronize()
    ref_before = slot_indexed_moe_ffn_reference(x, eids, ews, slot_map, w_gate, w_up, w_down)
    err_before = float((out_buf.float() - ref_before.float()).abs().max().item())

    # Live mutate: relocate expert 3 -> slot 63 (copying weights) and evict expert 7 -> -1
    w_gate[63].copy_(w_gate[3])
    w_up[63].copy_(w_up[3])
    w_down[63].copy_(w_down[3])
    slot_map[3] = 63
    slot_map[7] = -1

    # Replay EXACT SAME CUDA graph (0 recaptures)
    g.replay()
    torch.cuda.synchronize()
    ref_after = slot_indexed_moe_ffn_reference(x, eids, ews, slot_map, w_gate, w_up, w_down)
    err_after = float((out_buf.float() - ref_after.float()).abs().max().item())

    return {
        "scaling": scaling_rows,
        "cuda_graph_live_mutation": {
            "relocated_expert": 3,
            "new_slot": 63,
            "evicted_expert": 7,
            "graph_recaptures": 0,
            "max_abs_err_before": round(err_before, 5),
            "max_abs_err_after": round(err_after, 5),
            "exact_within_bf16_tol": err_before < 0.02 and err_after < 0.02,
        },
    }


def make_zipf_probs(num_experts: int = 256, s: float = 1.08) -> torch.Tensor:
    ranks = torch.arange(1, num_experts + 1, dtype=torch.float64)
    p = 1.0 / (ranks**s)
    return (p / p.sum()).float()


def bench_mtp_speculative_amortization() -> list[dict]:
    """Measure ExpertFlow v3 + Multi-Token Prediction (MTP k=1..5, alpha=0.80) throughput."""
    device = torch.device("cuda")
    zipf = make_zipf_probs(256, s=1.08)
    num_layers = 40
    top_k = 8
    concurrency = 16
    alpha = 0.80  # standard Qwen3 / DeepSeek-V3 MTP acceptance rate

    results = []
    for k_draft in (1, 2, 3, 4, 5):
        # Expected accepted tokens per forward verify step: (1 - alpha^(k+1)) / (1 - alpha) for k_draft draft + 1 bonus,
        # capped at k_draft when k_draft == 1 (standard autoregressive decode = 1.0 tok/step).
        expected_accepted = 1.0 if k_draft == 1 else sum(alpha**i for i in range(k_draft))
        verify_batch = concurrency * k_draft

        cfg = ExpertFlowConfig(
            num_layers=num_layers,
            num_experts=256,
            top_k=top_k,
            hidden_size=2048,
            moe_intermediate_size=512,
            bytes_per_param=1.0,
            total_superblocks=2048,  # 6 GiB unified pool (20% of 40L*256E)
            min_kv_superblocks=256,
            max_expert_fraction=0.85,
            max_prefetch_per_layer=24,
            hot_promote_min_freq=4,
        )
        pool = UnifiedElasticPool(cfg, device=device)
        router_w = {
            l_i: torch.randn((256, 2048), dtype=torch.bfloat16, device=device) * 0.02
            for l_i in range(num_layers)
        }
        lookahead = ZeroTrainingLookahead(cfg, router_w)
        engine = ExpertFlowEngine(
            cfg, pool, lookahead=lookahead, device=device, enable_lookahead=True, enable_cpu_tail=True
        )

        # Pre-generate 6 decode steps across 40 layers (2 warmup + 4 measured)
        torch.manual_seed(100 + k_draft)
        traces = []
        for _step in range(6):
            step_layers = []
            for _l in range(num_layers):
                # Zipf routing for `verify_batch` tokens
                eids = torch.multinomial(zipf, num_samples=verify_batch * top_k, replacement=True).view(
                    verify_batch, top_k
                )
                step_layers.append(eids)
            traces.append(step_layers)

        x_gpu = torch.randn((verify_batch, cfg.hidden_size), dtype=torch.bfloat16, device=device)

        # Warmup 2 steps
        for step in range(2):
            for l_idx in range(num_layers):
                active: dict[int, int] = {}
                for eid in traces[step][l_idx].reshape(-1).tolist():
                    active[eid] = active.get(eid, 0) + 1
                engine.execute_layer(l_idx, x_gpu, active)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pcie_bytes = 0
        for step in range(2, 6):
            for l_idx in range(num_layers):
                active = {}
                for eid in traces[step][l_idx].reshape(-1).tolist():
                    active[eid] = active.get(eid, 0) + 1
                m_step = engine.execute_layer(l_idx, x_gpu, active)
                pcie_bytes += m_step.pcie_bytes_transferred
        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        engine.close()

        measured_steps = 4
        accepted_tokens = measured_steps * concurrency * expected_accepted
        eff_tok_s = accepted_tokens / elapsed_s
        results.append(
            {
                "k_draft": k_draft,
                "concurrency": concurrency,
                "verify_batch": verify_batch,
                "expected_accepted_per_req": round(expected_accepted, 3),
                "step_ms": round(elapsed_s * 1000.0 / measured_steps, 2),
                "effective_tok_s": round(eff_tok_s, 1),
                "pcie_mib_per_step": round(pcie_bytes / (1024 * 1024) / measured_steps, 2),
            }
        )
    return results


def main() -> None:
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "triton_and_cuda_graph": bench_triton_and_cuda_graph(),
        "mtp_speculative_amortization": bench_mtp_speculative_amortization(),
    }
    Path("/content/day3_triton_mtp_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
