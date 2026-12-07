#!/usr/bin/env python3
"""Day-4 End-to-End ExpertFlow v4 (Fused Triton + Lookahead + CPU-Tail + MTP) Benchmark on NVIDIA L4."""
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


def make_zipf_probs(num_experts: int = 256, s: float = 1.08) -> torch.Tensor:
    ranks = torch.arange(1, num_experts + 1, dtype=torch.float64)
    p = 1.0 / (ranks**s)
    return (p / p.sum()).float()


def run_mode(
    concurrency: int,
    k_draft: int,
    enable_lookahead: bool,
    enable_cpu_tail: bool,
    use_triton: bool,
    alpha: float = 0.80,
) -> dict:
    device = torch.device("cuda")
    num_layers = 40
    top_k = 8
    verify_batch = concurrency * k_draft
    expected_accepted = 1.0 if k_draft == 1 else sum(alpha**i for i in range(k_draft))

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
    router_w = (
        {l_i: torch.randn((256, 2048), dtype=torch.bfloat16, device=device) * 0.02 for l_i in range(num_layers)}
        if enable_lookahead
        else None
    )
    lookahead = ZeroTrainingLookahead(cfg, router_w) if router_w is not None else None
    engine = ExpertFlowEngine(
        cfg,
        pool,
        lookahead=lookahead,
        device=device,
        enable_lookahead=enable_lookahead,
        enable_cpu_tail=enable_cpu_tail,
        use_triton_kernel=use_triton,
    )

    torch.manual_seed(777 + concurrency * 10 + k_draft)
    zipf = make_zipf_probs(256, s=1.08)
    traces_ids = []
    traces_w = []
    for _step in range(6):
        step_ids = []
        step_w = []
        for _l in range(num_layers):
            eids = torch.multinomial(zipf, num_samples=verify_batch * top_k, replacement=True).view(
                verify_batch, top_k
            ).to(dtype=torch.int32, device=device)
            ews = torch.softmax(torch.randn((verify_batch, top_k), dtype=torch.bfloat16, device=device), dim=-1)
            step_ids.append(eids)
            step_w.append(ews)
        traces_ids.append(step_ids)
        traces_w.append(step_w)

    x_gpu = torch.randn((verify_batch, cfg.hidden_size), dtype=torch.bfloat16, device=device)

    # Warmup 2 steps
    for step in range(2):
        for l_idx in range(num_layers):
            active: dict[int, int] = {}
            for eid in traces_ids[step][l_idx].reshape(-1).tolist():
                active[eid] = active.get(eid, 0) + 1
            engine.execute_layer(
                l_idx, x_gpu, active, expert_ids=traces_ids[step][l_idx], expert_weights=traces_w[step][l_idx]
            )

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pcie_bytes = 0
    for step in range(2, 6):
        for l_idx in range(num_layers):
            active = {}
            for eid in traces_ids[step][l_idx].reshape(-1).tolist():
                active[eid] = active.get(eid, 0) + 1
            m_step = engine.execute_layer(
                l_idx, x_gpu, active, expert_ids=traces_ids[step][l_idx], expert_weights=traces_w[step][l_idx]
            )
            pcie_bytes += m_step.pcie_bytes_transferred
    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    engine.close()

    measured_steps = 4
    eff_tok_s = (measured_steps * concurrency * expected_accepted) / elapsed_s
    return {
        "concurrency": concurrency,
        "k_draft": k_draft,
        "step_ms": round(elapsed_s * 1000.0 / measured_steps, 2),
        "effective_tok_s": round(eff_tok_s, 1),
        "pcie_mib_per_step": round(pcie_bytes / (1024 * 1024) / measured_steps, 2),
    }


def main() -> None:
    rows = []
    for c in (4, 8, 16, 32):
        base = run_mode(c, k_draft=1, enable_lookahead=False, enable_cpu_tail=False, use_triton=False)
        ef_v3 = run_mode(c, k_draft=1, enable_lookahead=True, enable_cpu_tail=True, use_triton=False)
        ef_v4 = run_mode(c, k_draft=1, enable_lookahead=True, enable_cpu_tail=True, use_triton=True)
        rows.append(
            {
                "concurrency": c,
                "reactive_tok_s": base["effective_tok_s"],
                "expertflow_v3_tok_s": ef_v3["effective_tok_s"],
                "expertflow_v4_triton_tok_s": ef_v4["effective_tok_s"],
                "speedup_v4_vs_reactive": round(ef_v4["effective_tok_s"] / max(0.1, base["effective_tok_s"]), 2),
                "v4_pcie_mib_per_step": ef_v4["pcie_mib_per_step"],
            }
        )

    mtp_v4 = []
    for k in (1, 2, 3, 4):
        r = run_mode(16, k_draft=k, enable_lookahead=True, enable_cpu_tail=True, use_triton=True)
        mtp_v4.append(r)

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "batch_scaling_v4_triton": rows,
        "mtp_v4_triton_c16": mtp_v4,
    }
    Path("/content/day4_e2e_v4_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
