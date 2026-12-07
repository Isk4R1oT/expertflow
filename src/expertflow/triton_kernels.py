"""CUDA-graph-safe Fused Triton Slot-Indexed MoE FFN Kernels.

Eliminates per-expert Python loop & kernel-launch overhead while remaining 100% compatible with
FULL CUDA-graph capture under live expert eviction/relocation:
- Reads `slot = slot_map_layer[eid]` directly inside the Triton kernel on GPU.
- If `slot < 0` (expert evicted / handled by CPU-Tail), the thread block early-exits cleanly.
- Mutating `slot_map_layer` between graph replays requires ZERO CUDA-graph recaptures.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _slot_indexed_up_silu_kernel(
        X_ptr,
        W_gate_ptr,
        W_up_ptr,
        slot_map_ptr,
        expert_ids_ptr,
        Mid_ptr,
        M,
        K_TOP,
        H: tl.constexpr,
        INTER: tl.constexpr,
        stride_xm,
        stride_xh,
        stride_ws,
        stride_wh,
        stride_wi,
        stride_mm,
        stride_mk,
        stride_mi,
        BLOCK_H: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        """Fused Gate + Up + SiLU projection with GPU-side `slot_map[eid]` indirection."""
        pid_mk = tl.program_id(0)
        pid_i = tl.program_id(1)

        tok_idx = pid_mk // K_TOP
        k_idx = pid_mk % K_TOP
        if tok_idx >= M:
            return

        eid = tl.load(expert_ids_ptr + tok_idx * K_TOP + k_idx)
        slot = tl.load(slot_map_ptr + eid)

        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < INTER

        # Early exit for non-resident (CPU-Tail / evicted) experts: write zeros so reduction is exact.
        if slot < 0:
            tl.store(
                Mid_ptr + tok_idx * stride_mm + k_idx * stride_mk + offs_i * stride_mi,
                tl.zeros((BLOCK_I,), dtype=tl.float32),
                mask=mask_i,
            )
            return

        acc_gate = tl.zeros((BLOCK_I,), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_I,), dtype=tl.float32)

        slot_offset = slot.to(tl.int64) * stride_ws
        x_row_ptr = X_ptr + tok_idx * stride_xm

        for h_start in range(0, H, BLOCK_H):
            offs_h = h_start + tl.arange(0, BLOCK_H)
            mask_h = offs_h < H
            x_vec = tl.load(x_row_ptr + offs_h * stride_xh, mask=mask_h, other=0.0).to(tl.float32)

            w_offs = slot_offset + offs_h[:, None] * stride_wh + offs_i[None, :] * stride_wi
            w_mask = mask_h[:, None] & mask_i[None, :]
            wg = tl.load(W_gate_ptr + w_offs, mask=w_mask, other=0.0).to(tl.float32)
            wu = tl.load(W_up_ptr + w_offs, mask=w_mask, other=0.0).to(tl.float32)

            acc_gate += tl.sum(x_vec[:, None] * wg, axis=0)
            acc_up += tl.sum(x_vec[:, None] * wu, axis=0)

        silu_gate = acc_gate * tl.sigmoid(acc_gate)
        mid = silu_gate * acc_up
        tl.store(
            Mid_ptr + tok_idx * stride_mm + k_idx * stride_mk + offs_i * stride_mi,
            mid,
            mask=mask_i,
        )

    @triton.jit
    def _slot_indexed_down_reduce_kernel(
        Mid_ptr,
        W_down_ptr,
        slot_map_ptr,
        expert_ids_ptr,
        expert_weights_ptr,
        Out_ptr,
        M,
        K_TOP: tl.constexpr,
        H: tl.constexpr,
        INTER: tl.constexpr,
        stride_mm,
        stride_mk,
        stride_mi,
        stride_ws,
        stride_wi,
        stride_wh,
        stride_om,
        stride_oh,
        BLOCK_I: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Fused Down projection + weighted top-k reduction with GPU-side `slot_map[eid]` indirection."""
        tok_idx = tl.program_id(0)
        pid_h = tl.program_id(1)
        if tok_idx >= M:
            return

        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        acc_out = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for k_idx in range(K_TOP):
            eid = tl.load(expert_ids_ptr + tok_idx * K_TOP + k_idx)
            slot = tl.load(slot_map_ptr + eid)
            if slot >= 0:
                rw = tl.load(expert_weights_ptr + tok_idx * K_TOP + k_idx).to(tl.float32)
                slot_offset = slot.to(tl.int64) * stride_ws
                mid_base = Mid_ptr + tok_idx * stride_mm + k_idx * stride_mk
                acc_k = tl.zeros((BLOCK_H,), dtype=tl.float32)
                for i_start in range(0, INTER, BLOCK_I):
                    offs_i = i_start + tl.arange(0, BLOCK_I)
                    mask_i = offs_i < INTER
                    m_vec = tl.load(mid_base + offs_i * stride_mi, mask=mask_i, other=0.0).to(tl.float32)
                    wd = tl.load(
                        W_down_ptr + slot_offset + offs_i[:, None] * stride_wi + offs_h[None, :] * stride_wh,
                        mask=mask_i[:, None] & mask_h[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc_k += tl.sum(m_vec[:, None] * wd, axis=0)
                acc_out += rw * acc_k

        tl.store(Out_ptr + tok_idx * stride_om + offs_h * stride_oh, acc_out, mask=mask_h)


    @triton.jit
    def _slot_indexed_up_silu_fp8_kernel(
        X_ptr,
        W_gate_ptr,
        W_up_ptr,
        S_gate_ptr,
        S_up_ptr,
        slot_map_ptr,
        expert_ids_ptr,
        Mid_ptr,
        M,
        K_TOP,
        H: tl.constexpr,
        INTER: tl.constexpr,
        stride_xm,
        stride_xh,
        stride_ws,
        stride_wh,
        stride_wi,
        stride_mm,
        stride_mk,
        stride_mi,
        BLOCK_H: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        """Native FP8 (e4m3fn) fused Gate + Up + SiLU with GPU-side `slot_map[eid]` indirection."""
        pid_mk = tl.program_id(0)
        pid_i = tl.program_id(1)

        tok_idx = pid_mk // K_TOP
        k_idx = pid_mk % K_TOP
        if tok_idx >= M:
            return

        eid = tl.load(expert_ids_ptr + tok_idx * K_TOP + k_idx)
        slot = tl.load(slot_map_ptr + eid)

        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_i = offs_i < INTER

        if slot < 0:
            tl.store(
                Mid_ptr + tok_idx * stride_mm + k_idx * stride_mk + offs_i * stride_mi,
                tl.zeros((BLOCK_I,), dtype=tl.float32),
                mask=mask_i,
            )
            return

        s_gate = tl.load(S_gate_ptr + slot).to(tl.float32)
        s_up = tl.load(S_up_ptr + slot).to(tl.float32)
        acc_gate = tl.zeros((BLOCK_I,), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_I,), dtype=tl.float32)

        slot_offset = slot.to(tl.int64) * stride_ws
        x_row_ptr = X_ptr + tok_idx * stride_xm

        for h_start in range(0, H, BLOCK_H):
            offs_h = h_start + tl.arange(0, BLOCK_H)
            mask_h = offs_h < H
            x_vec = tl.load(x_row_ptr + offs_h * stride_xh, mask=mask_h, other=0.0).to(tl.float32)

            w_offs = slot_offset + offs_h[:, None] * stride_wh + offs_i[None, :] * stride_wi
            w_mask = mask_h[:, None] & mask_i[None, :]
            wg = tl.load(W_gate_ptr + w_offs, mask=w_mask, other=0.0).to(tl.float32) * s_gate
            wu = tl.load(W_up_ptr + w_offs, mask=w_mask, other=0.0).to(tl.float32) * s_up

            acc_gate += tl.sum(x_vec[:, None] * wg, axis=0)
            acc_up += tl.sum(x_vec[:, None] * wu, axis=0)

        silu_gate = acc_gate * tl.sigmoid(acc_gate)
        mid = silu_gate * acc_up
        tl.store(
            Mid_ptr + tok_idx * stride_mm + k_idx * stride_mk + offs_i * stride_mi,
            mid,
            mask=mask_i,
        )

    @triton.jit
    def _slot_indexed_down_reduce_fp8_kernel(
        Mid_ptr,
        W_down_ptr,
        S_down_ptr,
        slot_map_ptr,
        expert_ids_ptr,
        expert_weights_ptr,
        Out_ptr,
        M,
        K_TOP: tl.constexpr,
        H: tl.constexpr,
        INTER: tl.constexpr,
        stride_mm,
        stride_mk,
        stride_mi,
        stride_ws,
        stride_wi,
        stride_wh,
        stride_om,
        stride_oh,
        BLOCK_I: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Native FP8 (e4m3fn) fused Down projection + weighted top-k reduction with `slot_map[eid]`."""
        tok_idx = tl.program_id(0)
        pid_h = tl.program_id(1)
        if tok_idx >= M:
            return

        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        acc_out = tl.zeros((BLOCK_H,), dtype=tl.float32)

        for k_idx in range(K_TOP):
            eid = tl.load(expert_ids_ptr + tok_idx * K_TOP + k_idx)
            slot = tl.load(slot_map_ptr + eid)
            if slot >= 0:
                rw = tl.load(expert_weights_ptr + tok_idx * K_TOP + k_idx).to(tl.float32)
                s_down = tl.load(S_down_ptr + slot).to(tl.float32)
                slot_offset = slot.to(tl.int64) * stride_ws
                mid_base = Mid_ptr + tok_idx * stride_mm + k_idx * stride_mk
                acc_k = tl.zeros((BLOCK_H,), dtype=tl.float32)
                for i_start in range(0, INTER, BLOCK_I):
                    offs_i = i_start + tl.arange(0, BLOCK_I)
                    mask_i = offs_i < INTER
                    m_vec = tl.load(mid_base + offs_i * stride_mi, mask=mask_i, other=0.0).to(tl.float32)
                    wd = (
                        tl.load(
                            W_down_ptr + slot_offset + offs_i[:, None] * stride_wi + offs_h[None, :] * stride_wh,
                            mask=mask_i[:, None] & mask_h[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        * s_down
                    )
                    acc_k += tl.sum(m_vec[:, None] * wd, axis=0)
                acc_out += rw * acc_k

        tl.store(Out_ptr + tok_idx * stride_om + offs_h * stride_oh, acc_out, mask=mask_h)


def slot_indexed_moe_ffn_fp8(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    expert_weights: torch.Tensor,
    slot_map_layer: torch.Tensor,
    w_gate_fp8: torch.Tensor,
    w_up_fp8: torch.Tensor,
    w_down_fp8: torch.Tensor,
    s_gate: torch.Tensor,
    s_up: torch.Tensor,
    s_down: torch.Tensor,
    mid_buf: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native FP8 (e4m3fn) Fused Triton Slot-Indexed MoE FFN (2x VRAM capacity, 0 CUDA-graph recaptures)."""
    if not (HAS_TRITON and x.is_cuda):
        wg = w_gate_fp8.float() * s_gate.float().view(-1, 1, 1)
        wu = w_up_fp8.float() * s_up.float().view(-1, 1, 1)
        wd = w_down_fp8.float() * s_down.float().view(-1, 1, 1)
        res = slot_indexed_moe_ffn_reference(x, expert_ids, expert_weights, slot_map_layer, wg, wu, wd)
        if out_buf is not None:
            out_buf.copy_(res)
            return out_buf
        return res

    m, h = x.shape
    k_top = expert_ids.shape[1]
    inter = w_gate_fp8.shape[2]

    if mid_buf is None:
        mid_buf = torch.empty((m, k_top, inter), dtype=torch.float32, device=x.device)
    if out_buf is None:
        out_buf = torch.empty((m, h), dtype=x.dtype, device=x.device)

    out_f32 = out_buf if out_buf.dtype == torch.float32 else torch.empty((m, h), dtype=torch.float32, device=x.device)
    block_h, block_i = 64, 64

    _slot_indexed_up_silu_fp8_kernel[(m * k_top, triton.cdiv(inter, block_i))](
        x,
        w_gate_fp8,
        w_up_fp8,
        s_gate,
        s_up,
        slot_map_layer,
        expert_ids,
        mid_buf,
        m,
        k_top,
        H=h,
        INTER=inter,
        stride_xm=x.stride(0),
        stride_xh=x.stride(1),
        stride_ws=w_gate_fp8.stride(0),
        stride_wh=w_gate_fp8.stride(1),
        stride_wi=w_gate_fp8.stride(2),
        stride_mm=mid_buf.stride(0),
        stride_mk=mid_buf.stride(1),
        stride_mi=mid_buf.stride(2),
        BLOCK_H=block_h,
        BLOCK_I=block_i,
    )

    _slot_indexed_down_reduce_fp8_kernel[(m, triton.cdiv(h, block_h))](
        mid_buf,
        w_down_fp8,
        s_down,
        slot_map_layer,
        expert_ids,
        expert_weights,
        out_f32,
        m,
        K_TOP=k_top,
        H=h,
        INTER=inter,
        stride_mm=mid_buf.stride(0),
        stride_mk=mid_buf.stride(1),
        stride_mi=mid_buf.stride(2),
        stride_ws=w_down_fp8.stride(0),
        stride_wi=w_down_fp8.stride(1),
        stride_wh=w_down_fp8.stride(2),
        stride_om=out_f32.stride(0),
        stride_oh=out_f32.stride(1),
        BLOCK_I=block_i,
        BLOCK_H=block_h,
    )

    if out_f32 is not out_buf:
        out_buf.copy_(out_f32.to(dtype=out_buf.dtype))
    return out_buf


def slot_indexed_moe_ffn_reference(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    expert_weights: torch.Tensor,
    slot_map_layer: torch.Tensor,
    w_gate_slab: torch.Tensor,
    w_up_slab: torch.Tensor,
    w_down_slab: torch.Tensor,
) -> torch.Tensor:
    """Exact PyTorch reference for Slot-Indexed SwiGLU MoE FFN (skips `slot < 0`)."""
    m, h = x.shape
    k_top = expert_ids.shape[1]
    out = torch.zeros((m, h), dtype=torch.float32, device=x.device)
    xf = x.float()
    for t in range(m):
        for k in range(k_top):
            eid = int(expert_ids[t, k].item())
            slot = int(slot_map_layer[eid].item())
            if slot < 0:
                continue
            g = xf[t] @ w_gate_slab[slot].float()
            u = xf[t] @ w_up_slab[slot].float()
            mid = torch.nn.functional.silu(g) * u
            out[t] += float(expert_weights[t, k].item()) * (mid @ w_down_slab[slot].float())
    return out.to(dtype=x.dtype)


def slot_indexed_moe_ffn(
    x: torch.Tensor,
    expert_ids: torch.Tensor,
    expert_weights: torch.Tensor,
    slot_map_layer: torch.Tensor,
    w_gate_slab: torch.Tensor,
    w_up_slab: torch.Tensor,
    w_down_slab: torch.Tensor,
    mid_buf: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Triton Slot-Indexed SwiGLU MoE FFN (100% CUDA-graph safe, 0 host syncs).

    Falls back to exact PyTorch reference on CPU or when Triton is unavailable.
    """
    if not (HAS_TRITON and x.is_cuda):
        res = slot_indexed_moe_ffn_reference(
            x, expert_ids, expert_weights, slot_map_layer, w_gate_slab, w_up_slab, w_down_slab
        )
        if out_buf is not None:
            out_buf.copy_(res)
            return out_buf
        return res

    m, h = x.shape
    k_top = expert_ids.shape[1]
    inter = w_gate_slab.shape[2]

    if mid_buf is None:
        mid_buf = torch.empty((m, k_top, inter), dtype=torch.float32, device=x.device)
    if out_buf is None:
        out_buf = torch.empty((m, h), dtype=x.dtype, device=x.device)

    out_f32 = out_buf if out_buf.dtype == torch.float32 else torch.empty((m, h), dtype=torch.float32, device=x.device)

    block_h = 64
    block_i = 64

    grid_up = (m * k_top, triton.cdiv(inter, block_i))
    _slot_indexed_up_silu_kernel[grid_up](
        x,
        w_gate_slab,
        w_up_slab,
        slot_map_layer,
        expert_ids,
        mid_buf,
        m,
        k_top,
        H=h,
        INTER=inter,
        stride_xm=x.stride(0),
        stride_xh=x.stride(1),
        stride_ws=w_gate_slab.stride(0),
        stride_wh=w_gate_slab.stride(1),
        stride_wi=w_gate_slab.stride(2),
        stride_mm=mid_buf.stride(0),
        stride_mk=mid_buf.stride(1),
        stride_mi=mid_buf.stride(2),
        BLOCK_H=block_h,
        BLOCK_I=block_i,
    )

    grid_down = (m, triton.cdiv(h, block_h))
    _slot_indexed_down_reduce_kernel[grid_down](
        mid_buf,
        w_down_slab,
        slot_map_layer,
        expert_ids,
        expert_weights,
        out_f32,
        m,
        K_TOP=k_top,
        H=h,
        INTER=inter,
        stride_mm=mid_buf.stride(0),
        stride_mk=mid_buf.stride(1),
        stride_mi=mid_buf.stride(2),
        stride_ws=w_down_slab.stride(0),
        stride_wi=w_down_slab.stride(1),
        stride_wh=w_down_slab.stride(2),
        stride_om=out_f32.stride(0),
        stride_oh=out_f32.stride(1),
        BLOCK_I=block_i,
        BLOCK_H=block_h,
    )

    if out_f32 is not out_buf:
        out_buf.copy_(out_f32.to(dtype=out_buf.dtype))
    return out_buf
