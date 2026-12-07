"""Roofline-driven Hybrid Miss Dispatcher: PCIe-Fetch+GPU vs Async CPU-Tail execution."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from expertflow.config import ExpertFlowConfig
from expertflow.pool import UnifiedElasticPool


class DispatchRoute(str, Enum):
    GPU_HIT = "gpu_hit"
    PCIE_FETCH_GPU = "pcie_fetch_gpu"
    CPU_TAIL = "cpu_tail"


@dataclass(frozen=True)
class ExpertDispatchDecision:
    expert_id: int
    token_count: int
    route: DispatchRoute
    vram_slot: int
    est_pcie_gpu_ms: float
    est_cpu_ms: float


class HybridMissDispatcher:
    """Chooses GPU_HIT vs PCIE_FETCH_GPU vs CPU_TAIL per expert using hardware roofline costs."""

    def __init__(self, cfg: ExpertFlowConfig) -> None:
        self.cfg = cfg

    def estimate_pcie_plus_gpu_ms(self, token_count: int) -> float:
        h2d_ms = (self.cfg.expert_bytes / (self.cfg.pcie_h2d_gb_s * 1e9)) * 1000.0 + self.cfg.pcie_launch_overhead_ms
        flops = self.cfg.expert_flops_per_token * token_count
        gpu_compute_ms = (flops / (self.cfg.gpu_tflops * 1e12)) * 1000.0
        # Memory-bound floor on GPU HBM (~300 GB/s conservative floor for L4/4090)
        gpu_mem_ms = (self.cfg.expert_bytes / (300.0 * 1e9)) * 1000.0
        return h2d_ms + max(gpu_compute_ms, gpu_mem_ms)

    def estimate_cpu_tail_ms(self, token_count: int) -> float:
        mem_ms = (self.cfg.expert_bytes / (self.cfg.cpu_dram_gb_s * 1e9)) * 1000.0
        flops = self.cfg.expert_flops_per_token * token_count
        compute_ms = (flops / (self.cfg.cpu_gflops * 1e9)) * 1000.0
        return self.cfg.cpu_dispatch_overhead_ms + max(mem_ms, compute_ms)

    def crossover_tokens(self, max_scan: int = 128) -> int:
        """Smallest token count m >= 1 where PCIe-Fetch + GPU becomes faster than CPU-Tail."""
        for m in range(1, max_scan + 1):
            if self.estimate_pcie_plus_gpu_ms(m) <= self.estimate_cpu_tail_ms(m):
                return m
        return max_scan + 1

    def route_layer(
        self,
        layer_idx: int,
        token_counts_by_expert: dict[int, int],
        pool: UnifiedElasticPool,
    ) -> list[ExpertDispatchDecision]:
        """Assign execution route for every active expert in `layer_idx`."""
        decisions: list[ExpertDispatchDecision] = []
        pool.pin_layer(layer_idx)
        try:
            for eid, m in token_counts_by_expert.items():
                if m <= 0:
                    continue
                slot = pool.lookup(layer_idx, eid, record_hit=True)
                pcie_ms = self.estimate_pcie_plus_gpu_ms(m)
                cpu_ms = self.estimate_cpu_tail_ms(m)
                if slot >= 0:
                    decisions.append(
                        ExpertDispatchDecision(
                            expert_id=eid,
                            token_count=m,
                            route=DispatchRoute.GPU_HIT,
                            vram_slot=slot,
                            est_pcie_gpu_ms=0.0,
                            est_cpu_ms=cpu_ms,
                        )
                    )
                    continue

                freq = pool.frequency(layer_idx, eid)
                # Prefer CPU_TAIL for cold low-token misses ONLY once VRAM expert capacity is warmed/full;
                # while free super-blocks remain, warm them into VRAM immediately to avoid cold-start stalls.
                if cpu_ms < pcie_ms and freq < self.cfg.hot_promote_min_freq and not pool.has_free_expert_capacity():
                    decisions.append(
                        ExpertDispatchDecision(
                            expert_id=eid,
                            token_count=m,
                            route=DispatchRoute.CPU_TAIL,
                            vram_slot=-1,
                            est_pcie_gpu_ms=pcie_ms,
                            est_cpu_ms=cpu_ms,
                        )
                    )
                else:
                    new_slot = pool.stage_expert(layer_idx, eid, hot=True)
                    if new_slot >= 0:
                        decisions.append(
                            ExpertDispatchDecision(
                                expert_id=eid,
                                token_count=m,
                                route=DispatchRoute.PCIE_FETCH_GPU,
                                vram_slot=new_slot,
                                est_pcie_gpu_ms=pcie_ms,
                                est_cpu_ms=cpu_ms,
                            )
                        )
                    else:
                        # KV reserve full -> graceful fallback to CPU_TAIL without OOM
                        decisions.append(
                            ExpertDispatchDecision(
                                expert_id=eid,
                                token_count=m,
                                route=DispatchRoute.CPU_TAIL,
                                vram_slot=-1,
                                est_pcie_gpu_ms=pcie_ms,
                                est_cpu_ms=cpu_ms,
                            )
                        )
        finally:
            pool.pin_layer(None)
        return decisions
