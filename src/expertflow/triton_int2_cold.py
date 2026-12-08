"""Fused Triton INT2-UVA Cold-Tail MoE Kernel (Zero-Sync, FULL CUDA Graph Safe).

Breaks the lossless PCIe 4.0 hardware roofline by storing cold (infrequently activated) MoE experts
in 2-bit asymmetric group-quantized format (`group_size=128`, 4 weights packed per `uint8` byte ->
3.56x smaller than FP8, 7.1x smaller than BF16) in pinned UVA memory while keeping LFU hot experts
in exact FP8/BF16 inside GPU HBM.

Inside a captured `FULL CUDA Graph`:
- Each Triton program handles one `(token_idx, k_idx)` routing assignment.
- Reads `eid = topk_ids[m, k]` and checks `is_cold = cold_map[eid] >= 0`.
- If `is_cold` is False (expert already computed in exact FP8/BF16 HBM), the program exits
  immediately in <1 us with ZERO PCIe traffic and ZERO host synchronization.
- If `is_cold` is True, it streams packed INT2 weights directly over UVA, dequantizes in registers,
  computes fused SwiGLU (`silu(gate) * up @ down^T`), scales by `topk_weights[m, k]`, and
  accumulates into `out[m, :]` via `tl.atomic_add`.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    HAS_TRITON = False
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


@dataclass
class PackedINT2Experts:
    """Pinned UVA 2-bit packed expert weights for one MoE layer (group_size=128)."""

    w13_q: torch.Tensor  # uint8 [E, 2*N, K // 4]
    w13_scale: torch.Tensor  # float16 [E, 2*N, K // G]
    w13_zero: torch.Tensor  # float16 [E, 2*N, K // G]
    w2_q: torch.Tensor  # uint8 [E, K, N // 4]
    w2_scale: torch.Tensor  # float16 [E, K, N // G]
    w2_zero: torch.Tensor  # float16 [E, K, N // G]
    group_size: int = 128


def quantize_pack_int2(weight_fp: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 3D weight tensor `[E, Out, In]` to asymmetric 2-bit packed uint8 (4 weights/byte).

    Args:
        weight_fp: Float/BF16/FP16 tensor of shape `[E, Out, In]` where `In % group_size == 0`.
        group_size: Quantization group size along `In` (default 128, must be divisible by 4).

    Returns:
        (q_packed `uint8[E, Out, In//4]`, scale `fp16[E, Out, In//G]`, zero `fp16[E, Out, In//G]`).
    """
    e, out_dim, in_dim = weight_fp.shape
    assert in_dim % group_size == 0 and group_size % 4 == 0
    num_groups = in_dim // group_size
    w = weight_fp.to(torch.float32).reshape(e, out_dim, num_groups, group_size)
    w_min = w.amin(dim=-1, keepdim=True)
    w_max = w.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / 3.0).clamp(min=1e-6)
    q = torch.round((w - w_min) / scale).clamp(0, 3).to(torch.uint8)
    # Pack 4 consecutive 2-bit values along last dim into 1 uint8 byte
    q4 = q.reshape(e, out_dim, in_dim // 4, 4)
    packed = q4[..., 0] | (q4[..., 1] << 2) | (q4[..., 2] << 4) | (q4[..., 3] << 6)
    return (
        packed.contiguous(),
        scale.squeeze(-1).to(torch.float16).contiguous(),
        w_min.squeeze(-1).to(torch.float16).contiguous(),
    )


def dequantize_unpack_int2(
    q_packed: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, group_size: int = 128
) -> torch.Tensor:
    """Reference PyTorch unpacker for unit tests and accuracy verification."""
    e, out_dim, packed_in = q_packed.shape
    in_dim = packed_in * 4
    q0 = (q_packed & 0x03).to(torch.float32)
    q1 = ((q_packed >> 2) & 0x03).to(torch.float32)
    q2 = ((q_packed >> 4) & 0x03).to(torch.float32)
    q3 = ((q_packed >> 6) & 0x03).to(torch.float32)
    q = torch.stack([q0, q1, q2, q3], dim=-1).reshape(e, out_dim, in_dim // group_size, group_size)
    w = q * scale.to(torch.float32).unsqueeze(-1) + zero.to(torch.float32).unsqueeze(-1)
    return w.reshape(e, out_dim, in_dim)


if HAS_TRITON:

    @triton.jit
    def _int2_cold_w13_swiglu_kernel(
        x_ptr,  # [M, K] bf16/fp16
        topk_ids_ptr,  # [M, TOP_K] int32/int64
        cold_map_ptr,  # [E] int32 (-1 = hot in VRAM -> SKIP!)
        w13_q_ptr,  # [E, 2*N, K//4] uint8 (pinned UVA)
        w13_s_ptr,  # [E, 2*N, K//G] fp16 (pinned UVA)
        w13_z_ptr,  # [E, 2*N, K//G] fp16 (pinned UVA)
        inter_ptr,  # [M, TOP_K, N] fp32 scratch (fixed address in CUDA Graph!)
        stride_xm,
        stride_id_m,
        stride_w_e,
        stride_w_n,
        stride_s_e,
        stride_s_n,
        stride_inter_m,
        stride_inter_k,
        M,
        E: tl.constexpr,
        K: tl.constexpr,
        N: tl.constexpr,
        TOP_K: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Phase 1: Compute fused INT2-dequant `silu(x @ W_gate^T) * (x @ W_up^T)` for cold experts only."""
        pid_mk = tl.program_id(0)
        pid_nb = tl.program_id(1)
        m = pid_mk // TOP_K
        k_idx = pid_mk % TOP_K

        eid = tl.load(topk_ids_ptr + m * stride_id_m + k_idx)
        if (eid < 0) | (eid >= E):
            return
        is_cold = tl.load(cold_map_ptr + eid)
        if is_cold < 0:
            return

        n_offs = pid_nb * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N

        acc_gate = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_N,), dtype=tl.float32)

        num_groups: tl.constexpr = K // GROUP_SIZE
        packed_g: tl.constexpr = GROUP_SIZE // 4
        base_gate_w = eid * stride_w_e + n_offs * stride_w_n
        base_up_w = eid * stride_w_e + (n_offs + N) * stride_w_n
        base_gate_s = eid * stride_s_e + n_offs * stride_s_n
        base_up_s = eid * stride_s_e + (n_offs + N) * stride_s_n

        g_p_offs = tl.arange(0, packed_g)  # [32] for G=128
        for g in tl.static_range(0, num_groups):
            k_base = g * GROUP_SIZE
            # Load x slice for 4 sub-lanes: [32] each
            x0 = tl.load(x_ptr + m * stride_xm + k_base + g_p_offs * 4 + 0).to(tl.float32)
            x1 = tl.load(x_ptr + m * stride_xm + k_base + g_p_offs * 4 + 1).to(tl.float32)
            x2 = tl.load(x_ptr + m * stride_xm + k_base + g_p_offs * 4 + 2).to(tl.float32)
            x3 = tl.load(x_ptr + m * stride_xm + k_base + g_p_offs * 4 + 3).to(tl.float32)

            # Gate projection: [BLOCK_N, packed_g]
            sg = tl.load(w13_s_ptr + base_gate_s + g, mask=n_mask, other=0.0).to(tl.float32)
            zg = tl.load(w13_z_ptr + base_gate_s + g, mask=n_mask, other=0.0).to(tl.float32)
            pg = tl.load(
                w13_q_ptr + base_gate_w[:, None] + g * packed_g + g_p_offs[None, :],
                mask=n_mask[:, None],
                other=0,
            )
            q0 = (pg & 3).to(tl.float32) * sg[:, None] + zg[:, None]
            q1 = ((pg >> 2) & 3).to(tl.float32) * sg[:, None] + zg[:, None]
            q2 = ((pg >> 4) & 3).to(tl.float32) * sg[:, None] + zg[:, None]
            q3 = ((pg >> 6) & 3).to(tl.float32) * sg[:, None] + zg[:, None]
            acc_gate += tl.sum(q0 * x0[None, :] + q1 * x1[None, :] + q2 * x2[None, :] + q3 * x3[None, :], axis=1)

            # Up projection: [BLOCK_N, packed_g]
            su = tl.load(w13_s_ptr + base_up_s + g, mask=n_mask, other=0.0).to(tl.float32)
            zu = tl.load(w13_z_ptr + base_up_s + g, mask=n_mask, other=0.0).to(tl.float32)
            pu = tl.load(
                w13_q_ptr + base_up_w[:, None] + g * packed_g + g_p_offs[None, :],
                mask=n_mask[:, None],
                other=0,
            )
            u0 = (pu & 3).to(tl.float32) * su[:, None] + zu[:, None]
            u1 = ((pu >> 2) & 3).to(tl.float32) * su[:, None] + zu[:, None]
            u2 = ((pu >> 4) & 3).to(tl.float32) * su[:, None] + zu[:, None]
            u3 = ((pu >> 6) & 3).to(tl.float32) * su[:, None] + zu[:, None]
            acc_up += tl.sum(u0 * x0[None, :] + u1 * x1[None, :] + u2 * x2[None, :] + u3 * x3[None, :], axis=1)

        # SwiGLU: silu(gate) * up
        silu_gate = acc_gate * tl.sigmoid(acc_gate)
        h = silu_gate * acc_up
        tl.store(inter_ptr + m * stride_inter_m + k_idx * stride_inter_k + n_offs, h, mask=n_mask)

    @triton.jit
    def _int2_cold_w2_accum_kernel(
        inter_ptr,  # [M, TOP_K, N] fp32
        topk_ids_ptr,  # [M, TOP_K]
        topk_w_ptr,  # [M, TOP_K] fp32
        cold_map_ptr,  # [E] int32 (-1 = hot -> SKIP!)
        w2_q_ptr,  # [E, K, N//4] uint8 (pinned UVA)
        w2_s_ptr,  # [E, K, N//G] fp16 (pinned UVA)
        w2_z_ptr,  # [E, K, N//G] fp16 (pinned UVA)
        out_ptr,  # [M, K] fp32 accumulator
        stride_inter_m,
        stride_inter_k,
        stride_id_m,
        stride_tw_m,
        stride_w_e,
        stride_w_k,
        stride_s_e,
        stride_s_k,
        stride_om,
        M,
        E: tl.constexpr,
        K: tl.constexpr,
        N: tl.constexpr,
        TOP_K: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Phase 2: Compute `weighted(inter @ W_down^T)` for cold experts and atomic-add into `out`."""
        pid_mk = tl.program_id(0)
        pid_kb = tl.program_id(1)
        m = pid_mk // TOP_K
        k_idx = pid_mk % TOP_K

        eid = tl.load(topk_ids_ptr + m * stride_id_m + k_idx)
        if (eid < 0) | (eid >= E):
            return
        is_cold = tl.load(cold_map_ptr + eid)
        if is_cold < 0:
            return

        w_route = tl.load(topk_w_ptr + m * stride_tw_m + k_idx).to(tl.float32)
        k_offs = pid_kb * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K

        acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
        num_groups: tl.constexpr = N // GROUP_SIZE
        packed_g: tl.constexpr = GROUP_SIZE // 4
        base_w = eid * stride_w_e + k_offs * stride_w_k
        base_s = eid * stride_s_e + k_offs * stride_s_k
        g_p_offs = tl.arange(0, packed_g)

        for g in tl.static_range(0, num_groups):
            n_base = g * GROUP_SIZE
            h0 = tl.load(inter_ptr + m * stride_inter_m + k_idx * stride_inter_k + n_base + g_p_offs * 4 + 0)
            h1 = tl.load(inter_ptr + m * stride_inter_m + k_idx * stride_inter_k + n_base + g_p_offs * 4 + 1)
            h2 = tl.load(inter_ptr + m * stride_inter_m + k_idx * stride_inter_k + n_base + g_p_offs * 4 + 2)
            h3 = tl.load(inter_ptr + m * stride_inter_m + k_idx * stride_inter_k + n_base + g_p_offs * 4 + 3)

            s = tl.load(w2_s_ptr + base_s + g, mask=k_mask, other=0.0).to(tl.float32)
            z = tl.load(w2_z_ptr + base_s + g, mask=k_mask, other=0.0).to(tl.float32)
            p = tl.load(
                w2_q_ptr + base_w[:, None] + g * packed_g + g_p_offs[None, :],
                mask=k_mask[:, None],
                other=0,
            )
            w0 = (p & 3).to(tl.float32) * s[:, None] + z[:, None]
            w1 = ((p >> 2) & 3).to(tl.float32) * s[:, None] + z[:, None]
            w2 = ((p >> 4) & 3).to(tl.float32) * s[:, None] + z[:, None]
            w3 = ((p >> 6) & 3).to(tl.float32) * s[:, None] + z[:, None]
            acc += tl.sum(w0 * h0[None, :] + w1 * h1[None, :] + w2 * h2[None, :] + w3 * h3[None, :], axis=1)

        tl.atomic_add(out_ptr + m * stride_om + k_offs, acc * w_route, mask=k_mask)


def triton_int2_cold_moe_forward(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    cold_map: torch.Tensor,
    packed: PackedINT2Experts,
) -> torch.Tensor:
    """Zero-sync, FULL CUDA Graph-safe INT2-UVA cold expert MoE forward."""
    if not HAS_TRITON or not x.is_cuda:
        raise RuntimeError("triton_int2_cold_moe_forward requires CUDA + Triton")
    m, k_dim = x.shape
    top_k = topk_ids.shape[1]
    num_e = packed.w13_q.shape[0]
    n_dim = packed.w13_q.shape[1] // 2
    g_size = packed.group_size

    inter = torch.empty((m, top_k, n_dim), dtype=torch.float32, device=x.device)
    out_fp32 = torch.zeros((m, k_dim), dtype=torch.float32, device=x.device)

    block_n = 32
    block_k = 32
    _int2_cold_w13_swiglu_kernel[(m * top_k, triton.cdiv(n_dim, block_n))](
        x,
        topk_ids,
        cold_map,
        packed.w13_q,
        packed.w13_scale,
        packed.w13_zero,
        inter,
        x.stride(0),
        topk_ids.stride(0),
        packed.w13_q.stride(0),
        packed.w13_q.stride(1),
        packed.w13_scale.stride(0),
        packed.w13_scale.stride(1),
        inter.stride(0),
        inter.stride(1),
        m,
        E=num_e,
        K=k_dim,
        N=n_dim,
        TOP_K=top_k,
        GROUP_SIZE=g_size,
        BLOCK_N=block_n,
    )
    _int2_cold_w2_accum_kernel[(m * top_k, triton.cdiv(k_dim, block_k))](
        inter,
        topk_ids,
        topk_weights,
        cold_map,
        packed.w2_q,
        packed.w2_scale,
        packed.w2_zero,
        out_fp32,
        inter.stride(0),
        inter.stride(1),
        topk_ids.stride(0),
        topk_weights.stride(0),
        packed.w2_q.stride(0),
        packed.w2_q.stride(1),
        packed.w2_scale.stride(0),
        packed.w2_scale.stride(1),
        out_fp32.stride(0),
        m,
        E=num_e,
        K=k_dim,
        N=n_dim,
        TOP_K=top_k,
        GROUP_SIZE=g_size,
        BLOCK_K=block_k,
    )
    return out_fp32.to(x.dtype)
