"""Zero-training cross-layer MoE router lookahead with Shared-Expert boost & speculative batching."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from expertflow.config import ExpertFlowConfig
from expertflow.pool import UnifiedElasticPool


@dataclass(frozen=True)
class PrefetchPlan:
    target_layer: int
    expert_ids: list[int]
    predicted_token_counts: dict[int, int]
    scores: dict[int, float]


class ZeroTrainingLookahead:
    """Predicts next-layer routed experts with zero training using W_gate^(l+1) and RMSNorm^(l+1)."""

    def __init__(
        self,
        cfg: ExpertFlowConfig,
        router_weights: dict[int, torch.Tensor],
        norm_weights: dict[int, torch.Tensor] | None = None,
        gemma_style_norm: bool = False,
        eps: float = 1e-6,
    ) -> None:
        self.cfg = cfg
        self.router_weights = router_weights
        self.norm_weights = norm_weights or {}
        self.gemma_style_norm = gemma_style_norm
        self.eps = eps

    def _apply_rmsnorm(self, x: torch.Tensor, target_layer: int) -> torch.Tensor:
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        xn = xf * inv_rms
        w = self.norm_weights.get(target_layer)
        if w is not None:
            wf = w.to(device=x.device, dtype=torch.float32)
            xn = xn * (1.0 + wf) if self.gemma_style_norm else xn * wf
        return xn

    @torch.no_grad()
    def plan_prefetch(
        self,
        current_layer: int,
        h_mid: torch.Tensor,
        pool: UnifiedElasticPool,
        shared_out: torch.Tensor | None = None,
        layer_delta: int = 1,
    ) -> PrefetchPlan:
        """Predict missing experts for `current_layer + layer_delta` from post-attention hidden states.

        `h_mid`: [N_tokens, H] (flattened across continuous-batch & speculative candidate tokens).
        `shared_out`: optional [N_tokens, H] output of the VRAM-resident shared expert at `current_layer`.
        """
        target_layer = current_layer + layer_delta
        W_next = self.router_weights.get(target_layer)
        if W_next is None or h_mid.numel() == 0:
            return PrefetchPlan(target_layer=target_layer, expert_ids=[], predicted_token_counts={}, scores={})

        x = h_mid
        if self.cfg.use_shared_expert_boost and shared_out is not None:
            x = x + shared_out

        xn = self._apply_rmsnorm(x, target_layer)
        logits = xn @ W_next.to(device=xn.device, dtype=torch.float32).T  # [N, E]
        probs = torch.softmax(logits, dim=-1)

        k_cand = min(self.cfg.num_experts, self.cfg.top_k + self.cfg.lookahead_oversample)
        top_vals, top_idx = torch.topk(probs, k=k_cand, dim=-1)

        # Aggregate predicted token multiplicity and total probability mass per expert across the batch/spec tokens
        token_counts: dict[int, int] = {}
        score_mass: dict[int, float] = {}
        idx_list = top_idx.tolist()
        val_list = top_vals.tolist()
        for row_ids, row_vals in zip(idx_list, val_list):
            for eid, p in zip(row_ids, row_vals):
                token_counts[eid] = token_counts.get(eid, 0) + 1
                score_mass[eid] = score_mass.get(eid, 0.0) + float(p)

        # Filter out experts already resident in VRAM; prioritize by (predicted tokens, probability mass)
        misses: list[tuple[int, int, float]] = []
        for eid, cnt in token_counts.items():
            if pool.lookup(target_layer, eid, record_hit=False) < 0:
                misses.append((eid, cnt, score_mass[eid]))

        misses.sort(key=lambda item: (item[1], item[2]), reverse=True)
        chosen = misses[: self.cfg.max_prefetch_per_layer]
        return PrefetchPlan(
            target_layer=target_layer,
            expert_ids=[e for e, _, _ in chosen],
            predicted_token_counts={e: c for e, c, _ in chosen},
            scores={e: round(s, 5) for e, _, s in chosen},
        )
