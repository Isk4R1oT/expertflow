#!/usr/bin/env python3
"""Total Cost of Ownership ($/1M tokens & tok/s/$) and % of Full-GPU Ceiling analyzer for ExpertFlow."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


@dataclass(frozen=True)
class CloudTier:
    name: str
    hourly_usd: float
    gpus: int
    vram_gib: float


# Representative 2026 on-demand cloud GPU pricing (Lambda / RunPod / GCP spot-to-ondemand midpoints)
TIERS = {
    "1x_L4_24G": CloudTier("1x NVIDIA L4 (24 GiB)", 0.70, 1, 24.0),
    "1x_A100_40G": CloudTier("1x NVIDIA A100-40GB", 1.50, 1, 40.0),
    "2x_A100_40G": CloudTier("2x NVIDIA A100-40GB (Full-GPU BF16 70GB)", 3.00, 2, 80.0),
    "1x_H100_80G": CloudTier("1x NVIDIA H100-80GB", 3.00, 1, 80.0),
    "4x_H100_80G": CloudTier("4x NVIDIA H100-80GB (Full-GPU 235B FP8)", 12.00, 4, 320.0),
    "8x_H100_80G": CloudTier("8x NVIDIA H100-80GB (Full-GPU 235B BF16)", 24.00, 8, 640.0),
}


def cost_per_1m_tokens(tok_s: float, hourly_usd: float) -> float:
    toks_per_hour = tok_s * 3600.0
    return (hourly_usd / max(1.0, toks_per_hour)) * 1e6


def main() -> None:
    l4_base = json.loads((RES / "day7_vllm_decode_baseline.json").read_text())
    l4_ef = json.loads((RES / "day7_vllm_decode_expertflow_split.json").read_text())

    rows = [
        {
            "config": "1x L4 + Stock vLLM 0.34.0 (Qwen3.6-35B FP8, c=30)",
            "hourly_usd": TIERS["1x_L4_24G"].hourly_usd,
            "tok_s": l4_base["c30_service_256"]["agg_decode_tok_s"],
            "usd_per_1m_tok": round(
                cost_per_1m_tokens(l4_base["c30_service_256"]["agg_decode_tok_s"], TIERS["1x_L4_24G"].hourly_usd), 3
            ),
        },
        {
            "config": "1x L4 + vLLM 0.34.0 + ExpertFlow (Qwen3.6-35B FP8, c=30)",
            "hourly_usd": TIERS["1x_L4_24G"].hourly_usd,
            "tok_s": l4_ef["c30_service_256"]["agg_decode_tok_s"],
            "usd_per_1m_tok": round(
                cost_per_1m_tokens(l4_ef["c30_service_256"]["agg_decode_tok_s"], TIERS["1x_L4_24G"].hourly_usd), 3
            ),
        },
    ]

    # Include A100-40GB results automatically once day8_a100_qwen36_bf16_*.json are present
    a100_base_p = RES / "day8_a100_qwen36_bf16_baseline.json"
    a100_ef_p = RES / "day8_a100_qwen36_bf16_expertflow_h120_mtp0.json"
    if not a100_ef_p.exists():
        a100_ef_p = RES / "day8_a100_qwen36_bf16_expertflow.json"
    a100_mtp_p = RES / "day8_a100_qwen36_bf16_expertflow_h112_mtp3.json"
    if a100_base_p.exists() and a100_ef_p.exists():
        ab = json.loads(a100_base_p.read_text())
        ae = json.loads(a100_ef_p.read_text())
        rows.extend(
            [
                {
                    "config": "1x A100-40GB + Stock vLLM 0.34.0 (Qwen3.6-35B BF16, c=30)",
                    "hourly_usd": TIERS["1x_A100_40G"].hourly_usd,
                    "tok_s": ab["c30_service_256"]["agg_decode_tok_s"],
                    "usd_per_1m_tok": round(
                        cost_per_1m_tokens(ab["c30_service_256"]["agg_decode_tok_s"], TIERS["1x_A100_40G"].hourly_usd),
                        3,
                    ),
                },
                {
                    "config": "1x A100-40GB + vLLM 0.34.0 + ExpertFlow (hot=120, Pure, c=30)",
                    "hourly_usd": TIERS["1x_A100_40G"].hourly_usd,
                    "tok_s": ae["c30_service_256"]["agg_decode_tok_s"],
                    "usd_per_1m_tok": round(
                        cost_per_1m_tokens(ae["c30_service_256"]["agg_decode_tok_s"], TIERS["1x_A100_40G"].hourly_usd),
                        3,
                    ),
                },
            ]
        )
        if a100_mtp_p.exists():
            am = json.loads(a100_mtp_p.read_text())
            rows.append(
                {
                    "config": "1x A100-40GB + vLLM 0.34.0 + ExpertFlow + MTP k=3 (c=1 / c=30)",
                    "hourly_usd": TIERS["1x_A100_40G"].hourly_usd,
                    "tok_s": am["c30_service_256"]["agg_decode_tok_s"],
                    "c1_tok_s": am["c1_decode_256"]["decode_tok_s"],
                    "usd_per_1m_tok": round(
                        cost_per_1m_tokens(am["c30_service_256"]["agg_decode_tok_s"], TIERS["1x_A100_40G"].hourly_usd),
                        3,
                    ),
                }
            )

    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
