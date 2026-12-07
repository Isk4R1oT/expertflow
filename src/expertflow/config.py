"""Configuration dataclasses for ExpertFlow MoE runtime."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExpertFlowConfig:
    """Model, memory pool, lookahead, and hardware roofline parameters."""

    # Model MoE geometry (defaults match Qwen/Qwen3.6-35B-A3B-FP8)
    num_layers: int = 40
    num_experts: int = 256
    top_k: int = 8
    hidden_size: int = 2048
    moe_intermediate_size: int = 512
    num_expert_matrices: int = 3  # 3 for SwiGLU (gate/up/down), 2 for ReLU^2 (Nemotron-3)
    bytes_per_param: float = 1.0  # 1.0 = FP8, 0.5 = INT4, 2.0 = BF16

    # Unified Elastic VRAM Pool
    total_superblocks: int = 2048
    kv_pages_per_superblock: int = 4
    min_kv_superblocks: int = 128
    max_expert_fraction: float = 0.85
    lfu_decay_interval: int = 256

    # Zero-Training Lookahead
    lookahead_oversample: int = 4  # prefetch top-(top_k + oversample) candidates
    use_shared_expert_boost: bool = True
    max_prefetch_per_layer: int = 16

    # Hardware Roofline (default: PCIe Gen4 x16 + modern Xeon/EPYC host RAM)
    pcie_h2d_gb_s: float = 14.0
    cpu_dram_gb_s: float = 45.0
    gpu_tflops: float = 120.0
    cpu_gflops: float = 350.0
    pcie_launch_overhead_ms: float = 0.015
    cpu_dispatch_overhead_ms: float = 0.040
    hot_promote_min_freq: int = 4

    @property
    def expert_bytes(self) -> int:
        return round(self.num_expert_matrices * self.hidden_size * self.moe_intermediate_size * self.bytes_per_param)

    @property
    def expert_mib(self) -> float:
        return self.expert_bytes / (1024.0 * 1024.0)

    @property
    def expert_flops_per_token(self) -> int:
        # 2 * M * K * N per matrix
        return 2 * self.num_expert_matrices * self.hidden_size * self.moe_intermediate_size
