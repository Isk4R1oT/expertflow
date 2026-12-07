"""Unit tests for ExpertFlow core components (pool, lookahead, roofline dispatcher)."""
from __future__ import annotations

import pytest
import torch

from expertflow import (
    DispatchRoute,
    ExpertFlowConfig,
    HybridMissDispatcher,
    UnifiedElasticPool,
    ZeroTrainingLookahead,
)


def _small_cfg(**overrides) -> ExpertFlowConfig:
    base = {
        "num_layers": 4,
        "num_experts": 16,
        "top_k": 2,
        "hidden_size": 64,
        "moe_intermediate_size": 32,
        "total_superblocks": 16,
        "min_kv_superblocks": 4,
        "max_expert_fraction": 0.75,
        "lookahead_oversample": 2,
        "max_prefetch_per_layer": 4,
    }
    base.update(overrides)
    return ExpertFlowConfig(**base)


def test_unified_pool_elastic_reclaim_kv_from_cold_experts():
    cfg = _small_cfg(total_superblocks=16, min_kv_superblocks=4, max_expert_fraction=0.75)
    pool = UnifiedElasticPool(cfg)

    # Fill up to 12 expert slots (75% of 16, respecting min_kv_superblocks=4)
    for e in range(12):
        slot = pool.stage_expert(0, e, hot=True)
        assert slot >= 0
        assert int(pool.slot_map[0, e].item()) == slot

    # Touch experts 0..5 repeatedly so 6..11 are colder
    for _ in range(5):
        for e in range(6):
            assert pool.lookup(0, e) >= 0

    # Allocate 10 KV super-blocks (4 free + 6 reclaimed from cold experts 6..11!)
    kv_blocks = pool.allocate_kv_superblocks(10)
    assert len(kv_blocks) == 10
    st = pool.stats()
    assert st.kv_blocks == 10
    assert st.expert_hot_blocks == 6
    assert st.reclaims_for_kv == 6

    # Hot experts 0..5 must remain intact, cold experts 6..11 evicted to -1 in slot_map
    for e in range(6):
        assert int(pool.slot_map[0, e].item()) >= 0
    for e in range(6, 12):
        assert int(pool.slot_map[0, e].item()) == -1

    # Releasing KV blocks returns capacity immediately to expert cache
    pool.release_kv_superblocks(kv_blocks[:6])
    new_slot = pool.stage_expert(1, 0, hot=True)
    assert new_slot >= 0
    assert pool.stats().kv_blocks == 4


def test_unified_pool_pin_layer_protects_active_layer_and_rolls_back_oom():
    cfg = _small_cfg(total_superblocks=8, min_kv_superblocks=2, max_expert_fraction=0.75)
    pool = UnifiedElasticPool(cfg)

    for e in range(6):
        assert pool.stage_expert(2, e, hot=True) >= 0

    pool.pin_layer(2)
    # Only 2 free blocks exist; requesting 4 KV blocks must fail cleanly without corrupting state
    with pytest.raises(MemoryError):
        pool.allocate_kv_superblocks(4)
    assert pool.stats().kv_blocks == 0
    assert pool.stats().free_blocks == 2
    pool.pin_layer(None)


def test_zero_training_lookahead_shared_boost_and_hit_filtering():
    torch.manual_seed(0)
    cfg = _small_cfg(num_layers=3, num_experts=16, top_k=2, hidden_size=32, lookahead_oversample=2)
    W_next = torch.randn(16, 32)
    lookahead = ZeroTrainingLookahead(cfg, router_weights={1: W_next})
    pool = UnifiedElasticPool(cfg)

    # Construct h_mid + shared_out aligned strongly with experts 3 and 7
    h_mid = torch.zeros(4, 32)
    shared_out = W_next[3].unsqueeze(0).repeat(4, 1) + 0.8 * W_next[7].unsqueeze(0).repeat(4, 1)

    # Pre-cache expert 3 -> should be filtered out from prefetch misses, while expert 7 is prioritized
    pool.stage_expert(1, 3, hot=True)
    plan = lookahead.plan_prefetch(current_layer=0, h_mid=h_mid, pool=pool, shared_out=shared_out)
    assert plan.target_layer == 1
    assert 3 not in plan.expert_ids
    assert 7 in plan.expert_ids
    assert plan.expert_ids[0] == 7
    assert plan.predicted_token_counts[7] == 4


def test_roofline_hybrid_dispatcher_cpu_tail_vs_pcie_fetch():
    # Qwen3.6-35B-A3B-FP8 default geometry: 3.0 MiB expert
    cfg = ExpertFlowConfig(
        num_layers=4,
        num_experts=32,
        top_k=8,
        hidden_size=2048,
        moe_intermediate_size=512,
        num_expert_matrices=3,
        bytes_per_param=1.0,
        total_superblocks=64,
        min_kv_superblocks=8,
        pcie_h2d_gb_s=14.0,
        cpu_dram_gb_s=45.0,
        gpu_tflops=120.0,
        cpu_gflops=120.0,
    )
    disp = HybridMissDispatcher(cfg)
    tau = disp.crossover_tokens()
    # On 3 MiB expert with 14 GB/s PCIe vs 45 GB/s DDR, m=1 token is faster on CPU; large m is faster on PCIe+GPU
    assert tau >= 2
    assert disp.estimate_cpu_tail_ms(1) < disp.estimate_pcie_plus_gpu_ms(1)
    assert disp.estimate_pcie_plus_gpu_ms(32) < disp.estimate_cpu_tail_ms(32)

    pool = UnifiedElasticPool(cfg)
    # Warm the expert cache to capacity so roofline CPU_TAIL kicks in for cold 1-token misses
    for e in range(cfg.total_superblocks):
        if not pool.has_free_expert_capacity():
            break
        pool.stage_expert(1 + (e // cfg.num_experts), e % cfg.num_experts, hot=True)
    pool.stage_expert(0, 1, hot=True)  # pre-cached hit

    decisions = {d.expert_id: d for d in disp.route_layer(0, {1: 4, 2: 1, 3: 32}, pool)}
    assert decisions[1].route == DispatchRoute.GPU_HIT
    assert decisions[2].route == DispatchRoute.CPU_TAIL
    assert decisions[3].route == DispatchRoute.PCIE_FETCH_GPU
    assert decisions[3].vram_slot >= 0


def test_expertflow_engine_cpu_smoke_overlap_and_metrics():
    from expertflow import ExpertFlowEngine

    torch.manual_seed(42)
    cfg = _small_cfg(num_layers=3, num_experts=16, top_k=2, hidden_size=32, moe_intermediate_size=16)
    pool = UnifiedElasticPool(cfg, device="cpu")
    lookahead = ZeroTrainingLookahead(cfg, router_weights={1: torch.randn(16, 32), 2: torch.randn(16, 32)})
    eng = ExpertFlowEngine(
        cfg,
        pool,
        lookahead=lookahead,
        device="cpu",
        enable_lookahead=True,
        enable_cpu_tail=True,
        allocate_real_slabs=True,
        cpu_workers=2,
    )
    try:
        h_mid = torch.randn(4, 32)
        m0 = eng.execute_layer(0, h_mid, {1: 2, 3: 1, 5: 1})
        assert m0.total_active_experts == 3
        assert m0.elapsed_ms >= 0.0
        # Next layer should see prefetched experts already staged in slot_map[1]
        staged_l1 = int((pool.slot_map[1] >= 0).sum().item())
        assert staged_l1 > 0
    finally:
        eng.close()


def test_vllm_plugin_controller_attaches_prefetches_and_reclaims_kv():
    from torch import nn

    from expertflow.vllm_plugin import ExpertFlowVLLMController

    class TinyMoELayer(nn.Module):
        def __init__(self, h: int, e: int):
            super().__init__()
            self.post_attention_layernorm = nn.RMSNorm(h)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(h, e, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.post_attention_layernorm(x)

    class TinyModel(nn.Module):
        def __init__(self, n_layers: int, h: int, e: int):
            super().__init__()
            self.layers = nn.ModuleList([TinyMoELayer(h, e) for _ in range(n_layers)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for layer in self.layers:
                x = layer(x)
            return x

    cfg = _small_cfg(num_layers=3, num_experts=16, top_k=2, hidden_size=32, total_superblocks=20, min_kv_superblocks=4)
    model = TinyModel(3, 32, 16)
    ctrl = ExpertFlowVLLMController(cfg, device="cpu")
    try:
        attached = ctrl.attach_to_model(model, allocate_real_slabs=False)
        assert attached == 2  # layers 0 and 1 prefetch into 1 and 2
        _ = model(torch.randn(2, 4, 32))
        tel = ctrl.telemetry()
        assert tel.total_prefetches_scheduled == 2
        assert tel.total_prefetch_bytes > 0
        # Elastic KV allocation reclaims cold experts cleanly
        assert ctrl.on_kv_pages_requested(cfg.kv_pages_per_superblock * 12)
        ctrl.on_kv_pages_freed(cfg.kv_pages_per_superblock * 8)
        assert ctrl.telemetry().pool_stats.kv_blocks == 4
    finally:
        ctrl.detach()
