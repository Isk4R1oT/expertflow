"""Unit tests for Slot-Indexed MoE FFN kernel (reference + Triton dispatch)."""
from __future__ import annotations

import torch

from expertflow.triton_kernels import slot_indexed_moe_ffn, slot_indexed_moe_ffn_reference


def test_slot_indexed_moe_ffn_matches_reference_with_misses() -> None:
    torch.manual_seed(0)
    m, h, inter, num_experts, num_slots, k_top = 4, 64, 32, 16, 6, 4
    x = torch.randn((m, h), dtype=torch.float32)
    expert_ids = torch.randint(0, num_experts, (m, k_top), dtype=torch.int32)
    expert_weights = torch.softmax(torch.randn((m, k_top), dtype=torch.float32), dim=-1)

    slot_map = torch.full((num_experts,), -1, dtype=torch.int32)
    for idx, eid in enumerate([0, 2, 5, 7, 11, 14]):
        slot_map[eid] = idx

    w_gate = torch.randn((num_slots, h, inter), dtype=torch.float32) * 0.1
    w_up = torch.randn((num_slots, h, inter), dtype=torch.float32) * 0.1
    w_down = torch.randn((num_slots, inter, h), dtype=torch.float32) * 0.1

    ref = slot_indexed_moe_ffn_reference(x, expert_ids, expert_weights, slot_map, w_gate, w_up, w_down)
    got = slot_indexed_moe_ffn(x, expert_ids, expert_weights, slot_map, w_gate, w_up, w_down)
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)

    # Relocate expert 5 from slot 2 -> slot 5 and evict expert 14 -> -1
    w_gate[5].copy_(w_gate[2])
    w_up[5].copy_(w_up[2])
    w_down[5].copy_(w_down[2])
    slot_map[5] = 5
    slot_map[14] = -1

    ref2 = slot_indexed_moe_ffn_reference(x, expert_ids, expert_weights, slot_map, w_gate, w_up, w_down)
    got2 = slot_indexed_moe_ffn(x, expert_ids, expert_weights, slot_map, w_gate, w_up, w_down)
    assert torch.allclose(got2, ref2, atol=1e-4, rtol=1e-4)
