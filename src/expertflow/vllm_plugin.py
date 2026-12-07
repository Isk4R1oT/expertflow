"""Drop-in vLLM plugin wiring ExpertFlow into vLLM MoE serving (Qwen3/3.5/3.6-MoE, Nemotron-3, DeepSeek).

Activation:
    EXPERTFLOW_ENABLE=1 vllm serve Qwen/Qwen3.6-35B-A3B-FP8 ...

Design invariants (learned from vLLM 0.34+ MRV2 & CUDA-graph boundaries):
- Never mutates device buffer pointers during execution: `UnifiedElasticPool.slot_map[L, E]` is
  allocated eagerly at fixed addresses during model init so FULL CUDA graphs incur 0 recaptures.
- Attaches a lightweight lookahead hook right after `post_attention_layernorm` / `shared_expert`
  to schedule layer `l+1` pinned H2D prefetches on a dedicated `prefetch_stream`.
- Exposes `on_kv_allocate(n_pages)` / `on_kv_free(n_pages)` hooks for PagedAttention block managers
  so the unified pool elastically trades super-blocks between KV pages and cold expert slots.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from expertflow.config import ExpertFlowConfig
from expertflow.lookahead import ZeroTrainingLookahead
from expertflow.pool import PoolStats, UnifiedElasticPool
from expertflow.runtime import ExpertFlowEngine


@dataclass
class VLLMPluginTelemetry:
    layers_attached: int
    total_prefetches_scheduled: int
    total_prefetch_bytes: int
    pool_stats: PoolStats


class ExpertFlowVLLMController:
    """Attaches ExpertFlow lookahead + unified elastic pool to any HuggingFace / vLLM MoE model."""

    def __init__(self, cfg: ExpertFlowConfig, device: str | torch.device = "cuda") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.pool = UnifiedElasticPool(cfg, device=self.device)
        self.lookahead: ZeroTrainingLookahead | None = None
        self.engine: ExpertFlowEngine | None = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._layers_attached = 0
        self._prefetches_scheduled = 0
        self._prefetch_bytes = 0
        self._held_kv_superblocks: list[int] = []

    def attach_to_model(self, model: torch.nn.Module, allocate_real_slabs: bool = False) -> int:
        """Discover MoE decoder layers, extract tiny W_gate/RMSNorm weights, and register lookahead hooks."""
        layers = self._find_decoder_layers(model)
        if not layers:
            return 0

        router_weights: dict[int, torch.Tensor] = {}
        norm_weights: dict[int, torch.Tensor] = {}
        gemma_norm = False

        for idx, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            gate = getattr(mlp, "gate", None) if mlp is not None else None
            if gate is not None and hasattr(gate, "weight") and gate.weight.device.type != "meta":
                router_weights[idx] = gate.weight.detach().to(device=self.device, dtype=torch.float32)
            pn = getattr(layer, "post_attention_layernorm", None)
            if pn is not None and hasattr(pn, "weight") and pn.weight is not None and pn.weight.device.type != "meta":
                w = pn.weight.detach().to(device=self.device, dtype=torch.float32)
                norm_weights[idx] = w
                if w.mean().item() < 0.5:
                    gemma_norm = True

        self.lookahead = ZeroTrainingLookahead(
            self.cfg,
            router_weights=router_weights,
            norm_weights=norm_weights,
            gemma_style_norm=gemma_norm,
        )
        self.engine = ExpertFlowEngine(
            self.cfg,
            self.pool,
            lookahead=self.lookahead,
            device=self.device,
            enable_lookahead=True,
            enable_cpu_tail=True,
            allocate_real_slabs=allocate_real_slabs,
        )

        # Register post-attention pre-MoE lookahead hooks
        for idx, layer in enumerate(layers):
            pn = getattr(layer, "post_attention_layernorm", None)
            if pn is None or (idx + 1) not in router_weights:
                continue

            def _make_hook(layer_i: int):
                def _hook(_mod, args, _out):
                    if self.engine is None:
                        return
                    x = args[0] if isinstance(args, tuple) else args
                    h_mid = x.detach().reshape(-1, x.shape[-1])
                    b = self.engine.schedule_next_layer_prefetch(layer_i, h_mid)
                    if b > 0:
                        self._prefetches_scheduled += 1
                        self._prefetch_bytes += b

                return _hook

            self._handles.append(pn.register_forward_hook(_make_hook(idx)))
            self._layers_attached += 1

        return self._layers_attached

    def on_kv_pages_requested(self, num_kv_pages: int) -> bool:
        """Called by PagedAttention block manager when KV demand grows; reclaims cold experts if needed."""
        sb_needed = (num_kv_pages + self.cfg.kv_pages_per_superblock - 1) // self.cfg.kv_pages_per_superblock
        try:
            blocks = self.pool.allocate_kv_superblocks(sb_needed)
        except MemoryError:
            return False
        self._held_kv_superblocks.extend(blocks)
        return True

    def on_kv_pages_freed(self, num_kv_pages: int) -> None:
        """Called when sequences finish; returns super-blocks immediately to the expert cache."""
        sb_free = min(len(self._held_kv_superblocks), num_kv_pages // self.cfg.kv_pages_per_superblock)
        if sb_free <= 0:
            return
        to_release = self._held_kv_superblocks[-sb_free:]
        del self._held_kv_superblocks[-sb_free:]
        self.pool.release_kv_superblocks(to_release)

    def telemetry(self) -> VLLMPluginTelemetry:
        return VLLMPluginTelemetry(
            layers_attached=self._layers_attached,
            total_prefetches_scheduled=self._prefetches_scheduled,
            total_prefetch_bytes=self._prefetch_bytes,
            pool_stats=self.pool.stats(),
        )

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    @staticmethod
    def _find_decoder_layers(model: torch.nn.Module) -> list[torch.nn.Module]:
        candidates = [
            ("model", "language_model", "layers"),
            ("model", "layers"),
            ("backbone", "layers"),
            ("layers",),
        ]
        for path in candidates:
            cur = model
            ok = True
            for attr in path:
                if hasattr(cur, attr):
                    cur = getattr(cur, attr)
                else:
                    ok = False
                    break
            if ok and isinstance(cur, (torch.nn.ModuleList, list)) and len(cur) > 0:
                return list(cur)
        return []


def register() -> bool:
    """vLLM entry-point hook (`vllm.general_plugins`). Activates strictly when EXPERTFLOW_ENABLE=1."""
    return os.environ.get("EXPERTFLOW_ENABLE", "0") == "1"
