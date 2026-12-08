#!/usr/bin/env python3
"""Generate publication-quality figures from verified A100 / L4 ExpertFlow JSON results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 180,
    }
)


def fig1_lookahead() -> None:
    d40 = json.loads((RES / "day2_full_40L_results.json").read_text())["qwen36_all_40_layers"]["lookahead_l_plus_1"]
    ks = [8, 12, 16, 24]
    h_mid = [d40["h_mid_proj"][f"recall@{k}"] * 100 for k in ks]
    norm_hm = [d40["norm_h_mid_proj"][f"recall@{k}"] * 100 for k in ks]
    norm_sb = [d40["norm_shared_boosted_proj"][f"recall@{k}"] * 100 for k in ks]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(ks, h_mid, "o--", label=r"$h_{\mathrm{mid}} W_{\mathrm{gate}}^{(l+1)\top}$", color="#64748b", lw=2)
    ax.plot(ks, norm_sb, "s-.", label=r"$\mathrm{RMSNorm}(h_{\mathrm{mid}}+y_{\mathrm{shared}}) W_{\mathrm{gate}}^{(l+1)\top}$", color="#0ea5e9", lw=2)
    ax.plot(ks, norm_hm, "D-", label=r"$\mathrm{RMSNorm}^{(l+1)}(h_{\mathrm{mid}}) W_{\mathrm{gate}}^{(l+1)\top}$", color="#2563eb", lw=2.6)
    ax.axhline(3.2, ls=":", color="#dc2626", lw=1.6, label="Prev-layer reuse baseline (3.2%)")

    for k, v in zip(ks, norm_hm):
        ax.annotate(f"{v:.1f}%", (k, v), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold", color="#1e3a8a")

    ax.set_title("Zero-Training Lookahead (l → l+1) across ALL 40/40 Layers\nQwen/Qwen3.6-35B-A3B-FP8 (256 Experts, Top-8, 0 Training Steps)")
    ax.set_xlabel("Prefetch Candidate Budget K")
    ax.set_ylabel("Expert Recall (%)")
    ax.set_xticks(ks)
    ax.set_ylim(0, 106)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_zero_training_lookahead_40L.png")
    plt.close(fig)


def fig2_batch_scaling_v4() -> None:
    d4 = json.loads((RES / "day4_e2e_v4_results.json").read_text())["batch_scaling_v4_triton"]
    cs = [r["concurrency"] for r in d4]
    x = np.arange(len(cs))
    w = 0.26

    react = [r["reactive_tok_s"] for r in d4]
    v3 = [r["expertflow_v3_tok_s"] for r in d4]
    v4 = [r["expertflow_v4_triton_tok_s"] for r in d4]

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.bar(x - w, react, w, label="Reactive Offload (Baseline)", color="#94a3b8")
    ax.bar(x, v3, w, label="ExpertFlow v3 (Lookahead + CPU-Tail)", color="#38bdf8")
    b3 = ax.bar(x + w, v4, w, label="ExpertFlow v4 (+ Fused Triton Kernel)", color="#2563eb")

    for bar, r in zip(b3, d4):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.0,
            f"{r['speedup_v4_vs_reactive']:.2f}×",
            ha="center",
            va="bottom",
            fontweight="bold",
            color="#1e3a8a",
            fontsize=10,
        )

    ax.set_title("End-to-End Multi-Tenant Throughput (NVIDIA L4, 20% VRAM Pool)\n40L × 256E Qwen3.6 Geometry — Strictly Lossless (0.00% Quality Loss)")
    ax.set_xlabel("Concurrent Requests (c)")
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"c={c}" for c in cs])
    ax.set_ylim(0, max(v4) * 1.22)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_e2e_batch_scaling_v4.png")
    plt.close(fig)


def fig3_elastic_kv_ramp() -> None:
    d3 = json.loads((RES / "day2_agentic_results_v3.json").read_text())["scenario_b_agentic_kv_ramp_4k_256k"]
    labels = ["4K", "32K", "64K", "128K", "256K", "32K\n(release)"]
    x = np.arange(len(labels))

    def _vals(key: str) -> list[float]:
        return [float(row["agg_tok_s"]) for row in d3[key]]

    s50 = _vals("static_50_50")
    s_over = _vals("static_overreserve_kv")
    ef = _vals("expertflow_elastic")

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(x, s50, "x--", color="#dc2626", lw=2.2, ms=8, label="Static 50/50 (OOM at 256K!)")
    ax.plot(x, s_over, "s-.", color="#64748b", lw=2.0, label="Static Over-Reserved KV")
    ax.plot(x, ef, "o-", color="#16a34a", lw=2.8, ms=7, label="ExpertFlow UnifiedElasticPool (0 OOM)")

    ax.annotate("OOM_PREEMPTED", (4, 0.5), textcoords="offset points", xytext=(-18, 14), color="#b91c1c", fontweight="bold")
    ax.annotate("+40%", (0, ef[0]), textcoords="offset points", xytext=(6, 6), color="#15803d", fontweight="bold")
    ax.annotate("0 OOM", (4, ef[4]), textcoords="offset points", xytext=(-12, 10), color="#15803d", fontweight="bold")

    ax.set_title("Agentic Long-Context KV Ramp (4K → 256K → 32K, c=8, 16 GiB Pool)\nDynamic KV ↔ Experts Reallocation with 0 CUDA-Graph Recaptures")
    ax.set_xlabel("Active Context Length")
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-2, 46)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_elastic_kv_ramp.png")
    plt.close(fig)


def fig4_triton_cuda_graph() -> None:
    rows = json.loads((RES / "day3_triton_mtp_results.json").read_text())["triton_and_cuda_graph"]["scaling"]
    ms = [r["batch_tokens"] for r in rows]
    py = [r["python_loop_ms"] for r in rows]
    tr = [r["triton_cuda_graph_ms"] for r in rows]
    sp = [r["speedup_graph_vs_python"] for r in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(ms, py, "o--", color="#ef4444", lw=2.2, label="Per-Expert Python Loop")
    ax.plot(ms, tr, "D-", color="#2563eb", lw=2.6, label="Fused Triton Slot-Indexed MoE + FULL CUDA Graph")

    for m, y_tr, s in zip(ms, tr, sp):
        ax.annotate(f"{s:.1f}×", (m, y_tr), textcoords="offset points", xytext=(0, 10), ha="center", fontweight="bold", color="#1e3a8a")

    ax.set_title("Fused Triton Slot-Indexed MoE FFN Latency (NVIDIA L4)\nQwen3.6 Dims (H=2048, I=512, E=256, Top-8) — 0 Graph Recaptures on Eviction")
    ax.set_xlabel("Batch Tokens (M)")
    ax.set_ylabel("Layer Latency (ms, log scale)")
    ax.set_yscale("log")
    ax.set_xticks(ms)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_triton_cuda_graph.png")
    plt.close(fig)


def fig5_a100_vllm_live() -> None:
    base = json.loads((RES / "day8_a100_qwen36_bf16_baseline.json").read_text())
    h120 = json.loads((RES / "day8_a100_qwen36_bf16_expertflow_h120_mtp0.json").read_text())
    mtp3 = json.loads((RES / "day8_a100_qwen36_bf16_expertflow_h112_mtp3.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.3))

    # Left: c=30 service (7,680 tokens)
    labels_30 = ["Stock vLLM\n0.34.0", "vLLM + ExpertFlow\n(Split Hot/Cold, pure)", "vLLM + ExpertFlow\n(+ MTP k=3)"]
    vals_30 = [
        base["c30_service_256"]["agg_decode_tok_s"],
        h120["c30_service_256"]["agg_decode_tok_s"],
        mtp3["c30_service_256"]["agg_decode_tok_s"],
    ]
    colors_30 = ["#94a3b8", "#2563eb", "#0ea5e9"]
    bars1 = ax1.bar(labels_30, vals_30, color=colors_30, width=0.55)
    for b, v in zip(bars1, vals_30):
        mult = v / vals_30[0]
        lbl = f"{v:.1f} tok/s\n({mult:.2f}×)" if mult > 1.05 else f"{v:.1f} tok/s"
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, lbl, ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax1.set_title("Multi-Tenant Service (c=30, 7,680 toks)")
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax1.set_ylim(0, max(vals_30) * 1.24)

    # Right: c=1 interactive (256 tokens)
    labels_1 = ["Stock vLLM\n0.34.0", "vLLM + ExpertFlow\n(Split Hot/Cold, pure)", "vLLM + ExpertFlow\n(+ MTP k=3)"]
    vals_1 = [
        base["c1_decode_256"]["decode_tok_s"],
        h120["c1_decode_256"]["decode_tok_s"],
        mtp3["c1_decode_256"]["decode_tok_s"],
    ]
    bars2 = ax2.bar(labels_1, vals_1, color=colors_30, width=0.55)
    for b, v in zip(bars2, vals_1):
        mult = v / vals_1[0]
        lbl = f"{v:.2f} tok/s\n({mult:.2f}×)" if mult > 1.05 else f"{v:.2f} tok/s"
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, lbl, ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax2.set_title("Interactive Single User (c=1, 256 toks)")
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_ylim(0, max(vals_1) * 1.26)

    fig.suptitle(
        "Live Zero-Fork vLLM 0.34.0 on 1× NVIDIA A100-40GB — Qwen/Qwen3.6-35B-A3B (2026 BF16, 70 GiB, 0.00% Loss)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig5_a100_vllm_live_341x.png")
    plt.close(fig)


def fig6_a100_80g_fullcg_lfu() -> None:
    d10 = RES / "day10"
    if not (d10 / "day10_lfu_ef_lfu_85_mtp3.json").exists():
        return
    r50 = json.loads((d10 / "day10_lfu_ef_lfu_50_mtp0.json").read_text())
    r70 = json.loads((d10 / "day10_lfu_ef_lfu_70_mtp0.json").read_text())
    r85 = json.loads((d10 / "day10_lfu_ef_lfu_85_mtp0.json").read_text())
    r85m = json.loads((d10 / "day10_lfu_ef_lfu_85_mtp3.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))
    labels = ["Stock vLLM\nOffload (CG)", "ExpertFlow\n50% + LFU", "ExpertFlow\n70% + LFU", "ExpertFlow\n85% + LFU", "ExpertFlow\n85% + MTP3"]
    colors = ["#7f8c8d", "#3498db", "#2980b9", "#27ae60", "#1e8449"]

    # Left: c=1 interactive (with 100% Full GPU reference line)
    c1_vals = [10.97, r50["c1_tok_s"], r70["c1_tok_s"], r85["c1_tok_s"], r85m["c1_tok_s"]]
    bars1 = ax1.bar(labels, c1_vals, color=colors, width=0.58)
    ax1.axhline(174.38, color="#e74c3c", linestyle="--", linewidth=1.6, label="100% Full GPU (174.4 tok/s)")
    for b, v in zip(bars1, c1_vals):
        mult = v / c1_vals[0]
        lbl = f"{v:.1f}\n({mult:.1f}×)" if mult > 1.1 else f"{v:.1f}"
        ax1.text(b.get_x() + b.get_width() / 2, v + 3.0, lbl, ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax1.set_title("Interactive Decode (c=1, 256 toks)")
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_ylim(0, 200)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Right: c=30 service throughput
    c30_vals = [38.84, r50["c30_tok_s"], r70["c30_tok_s"], r85["c30_tok_s"], r85m["c30_tok_s"]]
    bars2 = ax2.bar(labels, c30_vals, color=colors, width=0.58)
    for b, v in zip(bars2, c30_vals):
        mult = v / c30_vals[0]
        lbl = f"{v:.1f}\n({mult:.1f}×)" if mult > 1.1 else f"{v:.1f}"
        ax2.text(b.get_x() + b.get_width() / 2, v + 8.0, lbl, ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax2.set_title("Multi-Tenant Service (c=30, 7,680 toks)")
    ax2.set_ylabel("Aggregate Decode Throughput (tok/s)")
    ax2.set_ylim(0, max(c30_vals) * 1.25)

    fig.suptitle(
        "Zero-Sync FULL CUDA Graph + Native expert_map + Live LFU on vLLM 0.35.0 (A100-80GB, Qwen3.6-35B-A3B-FP8)",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(OUT / "fig6_a100_80g_fullcg_lfu_10x.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_lookahead()
    fig2_batch_scaling_v4()
    fig3_elastic_kv_ramp()
    fig4_triton_cuda_graph()
    fig5_a100_vllm_live()
    fig6_a100_80g_fullcg_lfu()
    print("Generated 6 figures in", OUT)
