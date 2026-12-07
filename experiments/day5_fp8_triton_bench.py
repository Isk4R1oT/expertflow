#!/usr/bin/env python3
"""Day-5 Native FP8 (e4m3fn) vs BF16 Fused Triton Slot-Indexed MoE FFN Benchmark on NVIDIA L4 (SM89)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/content/expertflow/src")

from expertflow.triton_kernels import (  # noqa: E402
    slot_indexed_moe_ffn,
    slot_indexed_moe_ffn_fp8,
    slot_indexed_moe_ffn_reference,
)


def main() -> None:
    device = torch.device("cuda")
    torch.manual_seed(42)
    h, inter, num_experts, num_slots, k_top = 2048, 512, 256, 64, 8

    # BF16 slabs (2 bytes/param)
    wg_bf16 = torch.randn((num_slots, h, inter), dtype=torch.bfloat16, device=device) * 0.05
    wu_bf16 = torch.randn((num_slots, h, inter), dtype=torch.bfloat16, device=device) * 0.05
    wd_bf16 = torch.randn((num_slots, inter, h), dtype=torch.bfloat16, device=device) * 0.05

    # Native FP8 (e4m3fn) slabs (1 byte/param -> 2x VRAM capacity & 2x bandwidth!)
    s_gate = torch.full((num_slots,), 1.0, dtype=torch.float32, device=device)
    s_up = torch.full((num_slots,), 1.0, dtype=torch.float32, device=device)
    s_down = torch.full((num_slots,), 1.0, dtype=torch.float32, device=device)
    wg_fp8 = wg_bf16.to(torch.float8_e4m3fn)
    wu_fp8 = wu_bf16.to(torch.float8_e4m3fn)
    wd_fp8 = wd_bf16.to(torch.float8_e4m3fn)

    slot_map = torch.full((num_experts,), -1, dtype=torch.int32, device=device)
    slot_map[:num_slots] = torch.arange(num_slots, dtype=torch.int32, device=device)

    rows = []
    for m in (1, 4, 8, 16, 32):
        x = torch.randn((m, h), dtype=torch.bfloat16, device=device)
        eids = torch.randint(0, int(num_slots / 0.85), (m, k_top), dtype=torch.int32, device=device).clamp(max=num_experts - 1)
        ews = torch.softmax(torch.randn((m, k_top), dtype=torch.bfloat16, device=device), dim=-1)

        mid_buf = torch.empty((m, k_top, inter), dtype=torch.float32, device=device)
        out_bf16 = torch.empty((m, h), dtype=torch.bfloat16, device=device)
        out_fp8 = torch.empty((m, h), dtype=torch.bfloat16, device=device)

        # Correctness vs exact FP8-dequant reference
        ref = slot_indexed_moe_ffn_reference(x, eids, ews, slot_map, wg_fp8.float(), wu_fp8.float(), wd_fp8.float())
        got = slot_indexed_moe_ffn_fp8(
            x, eids, ews, slot_map, wg_fp8, wu_fp8, wd_fp8, s_gate, s_up, s_down, mid_buf=mid_buf, out_buf=out_fp8
        )
        max_abs_err = float((got.float() - ref.float()).abs().max().item())

        # Capture FULL CUDA Graphs for BF16 and FP8
        slot_indexed_moe_ffn(x, eids, ews, slot_map, wg_bf16, wu_bf16, wd_bf16, mid_buf=mid_buf, out_buf=out_bf16)
        g_bf16 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_bf16):
            slot_indexed_moe_ffn(x, eids, ews, slot_map, wg_bf16, wu_bf16, wd_bf16, mid_buf=mid_buf, out_buf=out_bf16)

        g_fp8 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_fp8):
            slot_indexed_moe_ffn_fp8(
                x, eids, ews, slot_map, wg_fp8, wu_fp8, wd_fp8, s_gate, s_up, s_down, mid_buf=mid_buf, out_buf=out_fp8
            )

        iters = 40
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            g_bf16.replay()
        torch.cuda.synchronize()
        bf16_ms = (time.perf_counter() - t0) * 1000.0 / iters

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            g_fp8.replay()
        torch.cuda.synchronize()
        fp8_ms = (time.perf_counter() - t0) * 1000.0 / iters

        rows.append(
            {
                "batch_tokens": m,
                "bf16_graph_ms": round(bf16_ms, 4),
                "fp8_graph_ms": round(fp8_ms, 4),
                "fp8_speedup_vs_bf16": round(bf16_ms / max(1e-6, fp8_ms), 2),
                "vram_footprint_reduction": "2.0x",
                "max_abs_err_vs_fp8_ref": round(max_abs_err, 5),
            }
        )

    # Live CUDA-graph slot relocation + eviction in FP8
    m = 8
    x = torch.randn((m, h), dtype=torch.bfloat16, device=device)
    eids = torch.randint(0, num_slots, (m, k_top), dtype=torch.int32, device=device)
    ews = torch.softmax(torch.randn((m, k_top), dtype=torch.bfloat16, device=device), dim=-1)
    mid_buf = torch.empty((m, k_top, inter), dtype=torch.float32, device=device)
    out_fp8 = torch.empty((m, h), dtype=torch.bfloat16, device=device)
    slot_indexed_moe_ffn_fp8(
        x, eids, ews, slot_map, wg_fp8, wu_fp8, wd_fp8, s_gate, s_up, s_down, mid_buf=mid_buf, out_buf=out_fp8
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        slot_indexed_moe_ffn_fp8(
            x, eids, ews, slot_map, wg_fp8, wu_fp8, wd_fp8, s_gate, s_up, s_down, mid_buf=mid_buf, out_buf=out_fp8
        )
    wg_fp8[63].copy_(wg_fp8[2])
    wu_fp8[63].copy_(wu_fp8[2])
    wd_fp8[63].copy_(wd_fp8[2])
    slot_map[2] = 63
    slot_map[5] = -1
    g.replay()
    torch.cuda.synchronize()
    ref_after = slot_indexed_moe_ffn_reference(x, eids, ews, slot_map, wg_fp8.float(), wu_fp8.float(), wd_fp8.float())
    err_after = float((out_fp8.float() - ref_after.float()).abs().max().item())

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "fp8_vs_bf16_triton_cuda_graph": rows,
        "fp8_live_cuda_graph_mutation": {
            "graph_recaptures": 0,
            "max_abs_err_after_relocate_and_evict": round(err_after, 5),
            "exact": err_after < 0.02,
        },
    }
    Path("/content/day5_fp8_triton_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
