"""Command-line interface for ExpertFlow (`expertflow doctor | profile | bench`)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

import torch

from expertflow.config import ExpertFlowConfig
from expertflow.dispatcher import HybridMissDispatcher
from expertflow.triton_kernels import HAS_TRITON

MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3.6-35b-a3b-fp8": {
        "repo_id": "Qwen/Qwen3.6-35B-A3B-FP8",
        "num_layers": 40,
        "num_experts": 256,
        "top_k": 8,
        "hidden_size": 2048,
        "moe_intermediate_size": 512,
        "num_expert_matrices": 3,
        "bytes_per_param": 1.0,
    },
    "nemotron-3-nano-30b-a3b-fp8": {
        "repo_id": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
        "num_layers": 52,
        "num_experts": 128,
        "top_k": 6,
        "hidden_size": 2688,
        "moe_intermediate_size": 1856,
        "num_expert_matrices": 2,
        "bytes_per_param": 1.0,
    },
    "qwen3-235b-a22b-fp8": {
        "repo_id": "Qwen/Qwen3-235B-A22B-FP8",
        "num_layers": 94,
        "num_experts": 128,
        "top_k": 8,
        "hidden_size": 4096,
        "moe_intermediate_size": 1536,
        "num_expert_matrices": 3,
        "bytes_per_param": 1.0,
    },
}


def cmd_doctor(_args: argparse.Namespace) -> int:
    """Inspect local hardware, CUDA/SM capability, Triton availability, and PCIe H2D bandwidth."""
    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "triton_available": HAS_TRITON,
        "gpu": None,
        "sm_capability": None,
        "native_fp8": False,
        "vram_gib": None,
        "measured_pcie_h2d_gb_s": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        cc = torch.cuda.get_device_capability(0)
        info["gpu"] = props.name
        info["sm_capability"] = f"SM{cc[0]}{cc[1]}"
        info["native_fp8"] = cc >= (8, 9)
        info["vram_gib"] = round(props.total_memory / (1024**3), 2)

        # Quick 32 MiB pinned H2D bandwidth probe
        nbytes = 32 * 1024 * 1024
        src = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
        dst = torch.empty((nbytes,), dtype=torch.uint8, device="cuda")
        dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            dst.copy_(src, non_blocking=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        info["measured_pcie_h2d_gb_s"] = round((10 * nbytes / 1e9) / max(1e-9, dt), 2)

    print(json.dumps(info, indent=2))
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    """Compute recommended UnifiedElasticPool sizing and Roofline CPU-Tail crossover for a target MoE."""
    key = args.model.lower()
    if key not in MODEL_PRESETS:
        print(f"Unknown preset '{args.model}'. Available: {', '.join(MODEL_PRESETS)}", file=sys.stderr)
        return 2
    preset = MODEL_PRESETS[key]
    expert_bytes = round(
        preset["num_expert_matrices"]
        * preset["hidden_size"]
        * preset["moe_intermediate_size"]
        * preset["bytes_per_param"]
    )
    pool_bytes = int(args.vram_gib * 0.75 * (1024**3))
    total_superblocks = max(64, pool_bytes // expert_bytes)

    cfg = ExpertFlowConfig(
        num_layers=preset["num_layers"],
        num_experts=preset["num_experts"],
        top_k=preset["top_k"],
        hidden_size=preset["hidden_size"],
        moe_intermediate_size=preset["moe_intermediate_size"],
        num_expert_matrices=preset["num_expert_matrices"],
        bytes_per_param=preset["bytes_per_param"],
        total_superblocks=total_superblocks,
        pcie_h2d_gb_s=args.pcie_gb_s,
    )
    dispatcher = HybridMissDispatcher(cfg)
    crossover = dispatcher.crossover_tokens()
    total_experts = cfg.num_layers * cfg.num_experts
    max_resident_experts = int(total_superblocks * cfg.max_expert_fraction)

    report = {
        "model": preset["repo_id"],
        "vram_gib": args.vram_gib,
        "expert_mib": round(cfg.expert_mib, 2),
        "total_model_experts": total_experts,
        "total_routed_weights_gib": round((total_experts * cfg.expert_bytes) / (1024**3), 2),
        "unified_pool_superblocks": total_superblocks,
        "max_resident_experts": max_resident_experts,
        "resident_expert_coverage_pct": round(100.0 * min(1.0, max_resident_experts / total_experts), 1),
        "roofline_cpu_tail_crossover_tokens": crossover,
        "pcie_1_expert_ms": round(dispatcher.estimate_pcie_plus_gpu_ms(1), 4),
        "cpu_1_token_ms": round(dispatcher.estimate_cpu_tail_ms(1), 4),
        "vllm_env": {
            "VLLM_PLUGINS": "expertflow",
            "EXPERTFLOW_TOTAL_SUPERBLOCKS": str(total_superblocks),
            "EXPERTFLOW_PCIE_GB_S": str(args.pcie_gb_s),
        },
    }
    print(json.dumps(report, indent=2))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    """Run live greedy text generation on a Hugging Face FP8 MoE checkpoint using ExpertFlow."""
    from expertflow.hf_engine import generate_with_expertflow

    res = generate_with_expertflow(
        repo_id=args.model,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        vram_cache_gib=args.vram_cache_gib,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="expertflow",
        description="ExpertFlow: Zero-training lossless MoE inference acceleration CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check GPU, SM FP8 support, Triton, and PCIe bandwidth.")
    p_doc.set_defaults(func=cmd_doctor)

    p_prof = sub.add_parser("profile", help="Compute UnifiedElasticPool sizing and Roofline crossover.")
    p_prof.add_argument(
        "--model",
        default="qwen3.6-35b-a3b-fp8",
        help=f"Model preset ({', '.join(MODEL_PRESETS)}).",
    )
    p_prof.add_argument("--vram-gib", type=float, default=24.0, help="GPU VRAM capacity in GiB.")
    p_prof.add_argument("--pcie-gb-s", type=float, default=12.0, help="Measured pinned PCIe H2D GB/s.")
    p_prof.set_defaults(func=cmd_profile)

    p_gen = sub.add_parser("generate", help="Generate live tokens on a 35B+ FP8 MoE using ExpertFlow.")
    p_gen.add_argument("model", help="Hugging Face FP8 MoE repo id (e.g. Qwen/Qwen3.6-35B-A3B-FP8).")
    p_gen.add_argument("--prompt", default="Explain how PagedAttention eliminates KV cache fragmentation in 3 bullet points:")
    p_gen.add_argument("--max-new-tokens", type=int, default=48)
    p_gen.add_argument("--vram-cache-gib", type=float, default=11.0, help="VRAM budget for hot expert cache (GiB).")
    p_gen.set_defaults(func=cmd_generate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
