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
from typing import Any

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


class _LayerHotExpertCache:
    """Per-layer VRAM Hot-Expert Cache + Async Lookahead Staging Ring for UVA-offloaded vLLM MoE layers.

    Layout of VRAM slots `[0 .. total_slots - 1]`:
    - `[0 .. hot_slots - 1]`: LFU-managed permanent hot expert cache (zero eviction during steady decode).
    - `[hot_slots .. hot_slots + stage_slots - 1]`: Async `prefetch_stream` staging ring populated by
      layer `l-1`'s Zero-Training Lookahead (`next_runner.gate(hidden_states)`) while layer `l-1` computes.
    """

    def __init__(self, layer: torch.nn.Module, hot_slots: int, stage_slots: int = 24) -> None:
        self.layer = layer
        self.device = layer.w13_weight.device
        self.num_experts = int(layer.w13_weight.shape[0])
        self.hot_slots = min(hot_slots, self.num_experts)
        self.stage_slots = min(stage_slots, max(0, self.num_experts - self.hot_slots))
        self.total_slots = self.hot_slots + self.stage_slots

        self.slot_map = torch.full((self.num_experts,), -1, dtype=torch.int32, device=self.device)
        self.cold_map = torch.arange(self.num_experts, dtype=torch.int32, device=self.device)
        self.slot_map_cpu: list[int] = [-1] * self.num_experts
        self.slot_to_eid: list[int] = [-1] * self.hot_slots
        self.stage_to_eid: list[int] = [-1] * self.stage_slots
        self.free_slots: list[int] = list(range(self.hot_slots - 1, -1, -1))
        self.freq: list[int] = [0] * self.num_experts
        self.last_touch: list[int] = [0] * self.num_experts
        self.step = 0
        self._prefetch_event: torch.cuda.Event | None = None

        # Allocate real VRAM slabs for [hot_slots + stage_slots]
        self.vram_w13 = torch.empty(
            (self.total_slots, *layer.w13_weight.shape[1:]),
            dtype=layer.w13_weight.dtype,
            device=self.device,
        )
        self.vram_w2 = torch.empty(
            (self.total_slots, *layer.w2_weight.shape[1:]),
            dtype=layer.w2_weight.dtype,
            device=self.device,
        )
        self.scale_names: list[str] = []
        self.vram_scales: dict[str, torch.Tensor] = {}
        for attr_name in (
            "w13_weight_scale_inv",
            "w2_weight_scale_inv",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_input_scale",
            "w2_input_scale",
            "w13_bias",
            "w2_bias",
        ):
            t = getattr(layer, attr_name, None)
            if isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] == self.num_experts:
                self.scale_names.append(attr_name)
                self.vram_scales[attr_name] = torch.empty(
                    (self.total_slots, *t.shape[1:]), dtype=t.dtype, device=self.device
                )

        self.hits = 0
        self.prefetch_hits = 0
        self.misses = 0
        self.steady_hot_calls = 0
        self.steady_total_calls = 0
        self.lfu_counts = torch.zeros((self.num_experts,), dtype=torch.int64, device=self.device)
        self.lfu_updates = 0
        self.rebalances = 0
        self.cold_int2: Any = None
        self._cold_int2_pinned_refs: list[torch.Tensor] = []

    def init_cold_int2(self, group_size: int = 128) -> bool:
        """Pack cold expert weights into 2-bit pinned UVA (7.11x smaller than BF16) for FULL CG Triton cold path."""
        w13 = self.layer.w13_weight
        w2 = self.layer.w2_weight
        if w13.dtype not in (torch.bfloat16, torch.float16) or w13.ndim != 3 or w2.ndim != 3:
            return False
        if w13.shape[2] % group_size != 0 or w2.shape[2] % group_size != 0:
            return False
        try:
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

            from expertflow.triton_int2_cold import PackedINT2Experts, quantize_pack_int2
        except ImportError:
            return False

        # Quantize in chunks on GPU so 256 experts pack in <0.1s per layer without extra host RAM
        w13_q_list, w13_s_list, w13_z_list = [], [], []
        w2_q_list, w2_s_list, w2_z_list = [], [], []
        chunk = 32
        for start in range(0, self.num_experts, chunk):
            end = min(self.num_experts, start + chunk)
            q13, s13, z13 = quantize_pack_int2(w13[start:end].to(self.device), group_size=group_size)
            w13_q_list.append(q13.cpu())
            w13_s_list.append(s13.cpu())
            w13_z_list.append(z13.cpu())
            q2, s2, z2 = quantize_pack_int2(w2[start:end].to(self.device), group_size=group_size)
            w2_q_list.append(q2.cpu())
            w2_s_list.append(s2.cpu())
            w2_z_list.append(z2.cpu())

        def _to_uva(parts: list[torch.Tensor]) -> torch.Tensor:
            t = torch.cat(parts, dim=0).pin_memory()
            self._cold_int2_pinned_refs.append(t)
            return get_accelerator_view_from_cpu_tensor(t)

        self.cold_int2 = PackedINT2Experts(
            w13_q=_to_uva(w13_q_list),
            w13_scale=_to_uva(w13_s_list),
            w13_zero=_to_uva(w13_z_list),
            w2_q=_to_uva(w2_q_list),
            w2_scale=_to_uva(w2_s_list),
            w2_zero=_to_uva(w2_z_list),
            group_size=group_size,
        )
        return True

    def record_lfu_and_rebalance(self, topk_ids: torch.Tensor, min_tokens: int = 16, rebalance_every: int = 1) -> bool:
        """Accumulate real routing frequencies during prefill and rebalance VRAM slots IN-PLACE (0 CG recaptures)."""
        if topk_ids.shape[0] < min_tokens:
            return False
        flat = topk_ids.reshape(-1).to(torch.int64)
        valid = flat[(flat >= 0) & (flat < self.num_experts)]
        if valid.numel() == 0:
            return False
        counts = torch.bincount(valid, minlength=self.num_experts)
        # Drop any dummy profile_run counts on first real workload update, then accumulate cleanly
        if self.lfu_updates == 1:
            self.lfu_counts.zero_()
        self.lfu_counts.add_(counts)
        self.lfu_updates += 1
        if self.lfu_updates % max(1, rebalance_every) != 0:
            return False

        # Select top-hot_slots most frequently activated experts across observed traffic
        top_eids = torch.topk(self.lfu_counts, k=self.hot_slots).indices.tolist()
        desired = set(top_eids)
        slot_map_cpu = self.slot_map_cpu

        # Find currently resident experts that are NOT in desired (eviction candidates)
        evictable_slots = [s for s, owner in enumerate(self.slot_to_eid) if owner not in desired]
        to_load = [eid for eid in top_eids if not (0 <= slot_map_cpu[eid] < self.hot_slots)]
        if not to_load:
            return False

        for eid, slot in zip(to_load, evictable_slots):
            old_owner = self.slot_to_eid[slot]
            if old_owner >= 0:
                slot_map_cpu[old_owner] = -1
            self._copy_to_slot(eid, slot)
            self.slot_to_eid[slot] = eid
            slot_map_cpu[eid] = slot

        # In-place copy into fixed-address GPU maps -> 0 CUDA-graph recaptures!
        sm = torch.tensor(slot_map_cpu, dtype=torch.int32)
        self.slot_map.copy_(sm, non_blocking=True)
        cm = torch.tensor([-1 if s >= 0 else i for i, s in enumerate(slot_map_cpu)], dtype=torch.int32)
        self.cold_map.copy_(cm, non_blocking=True)
        self.rebalances += 1
        return True

    def _copy_to_slot(self, eid: int, slot: int) -> None:
        self.vram_w13[slot].copy_(self.layer.w13_weight[eid], non_blocking=True)
        self.vram_w2[slot].copy_(self.layer.w2_weight[eid], non_blocking=True)
        for sname in self.scale_names:
            src_s = getattr(self.layer, sname)
            self.vram_scales[sname][slot].copy_(src_s[eid], non_blocking=True)

    def ensure_experts(self, active_eids: list[int]) -> None:
        self.step += 1
        pinned = set(active_eids)
        dirty = False
        slot_map_cpu = self.slot_map_cpu
        freq = self.freq
        last_touch = self.last_touch
        step = self.step

        for eid in active_eids:
            if eid < 0 or eid >= self.num_experts:
                continue
            freq[eid] += 1
            last_touch[eid] = step
            if 0 <= slot_map_cpu[eid] < self.hot_slots:
                self.hits += 1
                continue
            self.misses += 1
            dirty = True
            if self.free_slots:
                slot = self.free_slots.pop()
            else:
                best_slot = -1
                best_score: tuple[int, int] | None = None
                for s_idx, owner in enumerate(self.slot_to_eid):
                    if owner in pinned:
                        continue
                    sc = (freq[owner], last_touch[owner])
                    if best_score is None or sc < best_score:
                        best_score = sc
                        best_slot = s_idx
                if best_slot < 0:
                    raise RuntimeError("No evictable hot expert slot available")
                old_owner = self.slot_to_eid[best_slot]
                if old_owner >= 0:
                    slot_map_cpu[old_owner] = -1
                slot = best_slot

            self._copy_to_slot(eid, slot)
            self.slot_to_eid[slot] = eid
            slot_map_cpu[eid] = slot

        if dirty:
            sm = torch.tensor(slot_map_cpu, dtype=torch.int32)
            self.slot_map.copy_(sm, non_blocking=True)
            cm = torch.tensor(
                [-1 if s >= 0 else i for i, s in enumerate(slot_map_cpu)],
                dtype=torch.int32,
            )
            self.cold_map.copy_(cm, non_blocking=True)

    def prefetch_cold_candidates(self, candidate_eids: list[int], prefetch_stream: torch.cuda.Stream) -> None:
        """Asynchronously stage predicted cold experts into `[hot_slots .. total_slots - 1]` on `prefetch_stream`."""
        if self.stage_slots <= 0:
            return
        slot_map_cpu = self.slot_map_cpu
        to_stage = [eid for eid in candidate_eids if 0 <= eid < self.num_experts and slot_map_cpu[eid] < 0]
        if not to_stage:
            return
        to_stage = to_stage[: self.stage_slots]

        # Clear previous staging mappings in slot_map_cpu (only for slots we overwrite)
        with torch.cuda.stream(prefetch_stream):
            for idx, eid in enumerate(to_stage):
                old_eid = self.stage_to_eid[idx]
                if old_eid >= 0 and slot_map_cpu[old_eid] == self.hot_slots + idx:
                    slot_map_cpu[old_eid] = -1
                phys_slot = self.hot_slots + idx
                self._copy_to_slot(eid, phys_slot)
                self.stage_to_eid[idx] = eid
                slot_map_cpu[eid] = phys_slot
            self.slot_map.copy_(torch.tensor(slot_map_cpu, dtype=torch.int32), non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(prefetch_stream)
            self._prefetch_event = ev


class _HotLayerProxy:
    """Zero-copy attribute proxy presenting VRAM hot + staging slabs to vLLM's `quant_method.apply()`."""

    def __init__(self, orig_layer: torch.nn.Module, cache: _LayerHotExpertCache, use_expert_map: bool = False) -> None:
        object.__setattr__(self, "_orig", orig_layer)
        object.__setattr__(self, "_cache", cache)
        object.__setattr__(self, "_use_expert_map", use_expert_map)

    def __getattr__(self, name: str):
        cache: _LayerHotExpertCache = object.__getattribute__(self, "_cache")
        use_em: bool = object.__getattribute__(self, "_use_expert_map")
        if name == "w13_weight":
            return cache.vram_w13
        if name == "w2_weight":
            return cache.vram_w2
        if name in cache.vram_scales:
            return cache.vram_scales[name]
        if name == "local_num_experts":
            return cache.total_slots
        if name == "global_num_experts":
            return cache.num_experts if use_em else cache.total_slots
        if name == "expert_map" and use_em:
            return cache.slot_map
        return getattr(object.__getattribute__(self, "_orig"), name)


class _ColdLayerProxy:
    """Zero-copy attribute proxy presenting UVA cold experts via native vLLM `expert_map` (-1 skips hot)."""

    def __init__(self, orig_layer: torch.nn.Module, cache: _LayerHotExpertCache) -> None:
        object.__setattr__(self, "_orig", orig_layer)
        object.__setattr__(self, "_cache", cache)

    def __getattr__(self, name: str):
        cache: _LayerHotExpertCache = object.__getattribute__(self, "_cache")
        if name == "expert_map":
            return cache.cold_map
        return getattr(object.__getattribute__(self, "_orig"), name)


def _install_vllm_runtime_hooks() -> bool:
    """Zero-fork runtime hooks for vLLM 0.34+ (`UVAOffloader` + `MoERunner` Lookahead + `RoutedExperts`)."""
    try:
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
        from vllm.model_executor.offloader.uva import UVAOffloader
    except ImportError:
        return False

    # 1. Patch UVAOffloader so --cpu-offload-gb offloads ONLY MoE routed expert weights (fixes vllm#54593)
    if not getattr(UVAOffloader, "_expertflow_patched", False):
        orig_uva_init = UVAOffloader.__init__

        def _ef_uva_init(self, cpu_offload_max_bytes: int, cpu_offload_params=None):
            if not cpu_offload_params:
                cpu_offload_params = {"w13_weight", "w2_weight"}
            return orig_uva_init(self, cpu_offload_max_bytes, cpu_offload_params=cpu_offload_params)

        UVAOffloader.__init__ = _ef_uva_init  # type: ignore[method-assign]
        UVAOffloader._expertflow_patched = True  # type: ignore[attr-defined]

    hot_slots = int(os.environ.get("EXPERTFLOW_HOT_SLOTS_PER_LAYER", "96"))
    stage_slots = int(os.environ.get("EXPERTFLOW_STAGE_SLOTS_PER_LAYER", "0"))
    max_decode_tokens = int(os.environ.get("EXPERTFLOW_MAX_DECODE_TOKENS", "64"))
    prefetch_budget = int(os.environ.get("EXPERTFLOW_PREFETCH_BUDGET", "24"))

    # Shared dedicated prefetch CUDA stream + ordered MoERunner registry
    runner_order: list[torch.nn.Module] = []
    runner_index: dict[int, int] = {}
    prefetch_stream_holder: list[torch.cuda.Stream | None] = [None]
    lookahead_max_tokens = int(os.environ.get("EXPERTFLOW_LOOKAHEAD_MAX_TOKENS", "8"))

    # 2. Patch MoERunner._forward_impl to fire Zero-Training Lookahead for layer l+1 on `prefetch_stream`
    if stage_slots > 0 and not getattr(MoERunner, "_expertflow_patched", False):
        orig_runner_fwd = MoERunner._forward_impl

        def _ef_runner_fwd(
            self,
            hidden_states: torch.Tensor,
            router_logits: torch.Tensor,
            shared_experts_input: torch.Tensor | None,
            input_ids: torch.Tensor | None = None,
        ):
            rid = id(self)
            idx = runner_index.get(rid)
            if idx is None:
                idx = len(runner_order)
                runner_index[rid] = idx
                runner_order.append(self)

            # Fire async l -> l+1 Zero-Training Lookahead on `prefetch_stream` ONLY for low-batch (c <= 8)
            if (
                hidden_states.shape[0] <= lookahead_max_tokens
                and idx + 1 < len(runner_order)
                and not torch.cuda.is_current_stream_capturing()
            ):
                next_runner = runner_order[idx + 1]
                next_re = getattr(next_runner, "routed_experts", None)
                next_cache = getattr(next_re, "_expertflow_hot_cache", None) if next_re is not None else None
                next_gate = getattr(next_runner, "gate", None)
                if (
                    isinstance(next_cache, _LayerHotExpertCache)
                    and not next_cache.free_slots
                    and next_gate is not None
                    and not getattr(next_runner, "_fse_fuse_gate", False)
                ):
                    if prefetch_stream_holder[0] is None:
                        prefetch_stream_holder[0] = torch.cuda.Stream(device=hidden_states.device)
                    with torch.no_grad():
                        pred_logits, _ = next_gate(hidden_states)
                        k_cand = min(prefetch_budget, pred_logits.shape[-1])
                        top_pred = torch.topk(pred_logits, k=min(12, k_cand), dim=-1).indices
                        cand_eids = torch.unique(top_pred).tolist()
                    next_cache.prefetch_cold_candidates(cand_eids, prefetch_stream_holder[0])

            return orig_runner_fwd(
                self,
                hidden_states=hidden_states,
                router_logits=router_logits,
                shared_experts_input=shared_experts_input,
                input_ids=input_ids,
            )

        MoERunner._forward_impl = _ef_runner_fwd  # type: ignore[method-assign]
        MoERunner._expertflow_patched = True  # type: ignore[attr-defined]

    # 3. Patch RoutedExperts.forward_modular with Hot Cache + Async Staging Ring + Split Hot/Cold
    if hot_slots > 0 and not getattr(RoutedExperts, "_expertflow_patched", False):
        orig_forward_modular = RoutedExperts.forward_modular

        def _ef_run_split_hot_cold(
            self,
            x: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            shared_experts=None,
            shared_experts_input=None,
        ):
            cache = getattr(self, "_expertflow_hot_cache", None)
            if cache is False:
                return orig_forward_modular(
                    self,
                    x=x,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=shared_experts,
                    shared_experts_input=shared_experts_input,
                )
            if cache is None:
                w13 = self.w13_weight
                free_b, _ = torch.cuda.mem_get_info(w13.device)
                per_slot_b = (
                    int(w13[0].numel()) * w13.element_size()
                    + int(self.w2_weight[0].numel()) * self.w2_weight.element_size()
                )
                reserve_b = int(float(os.environ.get("EXPERTFLOW_VRAM_RESERVE_GIB", "1.5")) * (1024**3))
                avail_slots = max(0, (free_b - reserve_b) // max(1, per_slot_b))
                use_stage = min(stage_slots, max(0, avail_slots - 32))
                use_hot = min(hot_slots, max(0, avail_slots - use_stage))
                if use_hot < 16:
                    self._expertflow_hot_cache = False
                    return orig_forward_modular(
                        self,
                        x=x,
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        shared_experts=shared_experts,
                        shared_experts_input=shared_experts_input,
                    )
                try:
                    cache = _LayerHotExpertCache(self, hot_slots=use_hot, stage_slots=use_stage)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    self._expertflow_hot_cache = False
                    return orig_forward_modular(
                        self,
                        x=x,
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        shared_experts=shared_experts,
                        shared_experts_input=shared_experts_input,
                    )
                self._expertflow_hot_cache = cache
                self._expertflow_proxy = _HotLayerProxy(self, cache)

            # Wait on async prefetch_stream event if layer l-1 staged cold experts for us (0 CPU sync!)
            if cache._prefetch_event is not None:
                torch.cuda.current_stream(x.device).wait_event(cache._prefetch_event)
                cache._prefetch_event = None

            # Warmup phase: populate free hot slots + LFU profile during first N decode steps
            if cache.free_slots or cache.step < 24:
                uniq = torch.unique(topk_ids).tolist()
                if len(uniq) <= cache.hot_slots:
                    cache.ensure_experts(uniq)
                    mapped_ids = cache.slot_map[topk_ids.to(torch.int64)].to(dtype=topk_ids.dtype)
                    return self.quant_method.apply(
                        layer=self._expertflow_proxy,
                        x=x,
                        topk_weights=topk_weights,
                        topk_ids=mapped_ids,
                        shared_experts=shared_experts,
                        shared_experts_input=shared_experts_input,
                    )
                else:
                    counts = torch.bincount(topk_ids.reshape(-1).to(torch.int64), minlength=cache.num_experts)
                    top_eids = torch.topk(counts, k=cache.hot_slots).indices.tolist()
                    cache.ensure_experts(top_eids)

            # Steady-state Split Hot+Staged / Cold execution:
            mapped = cache.slot_map[topk_ids.to(torch.int64)]
            hot_mask = mapped >= 0
            if os.environ.get("EXPERTFLOW_TRACK_STATS", "0") == "1":
                cache.steady_total_calls += int(hot_mask.numel())
                cache.steady_hot_calls += int(hot_mask.sum().item())
            hot_weights = torch.where(hot_mask, topk_weights, torch.zeros_like(topk_weights))
            hot_ids = mapped.clamp(min=0).to(dtype=topk_ids.dtype)

            out = self.quant_method.apply(
                layer=self._expertflow_proxy,
                x=x,
                topk_weights=hot_weights,
                topk_ids=hot_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )

            cold_mask = ~hot_mask
            cold_tok_idx, cold_k_idx = torch.where(cold_mask)
            if cold_tok_idx.numel() > 0:
                x_cold = x.index_select(0, cold_tok_idx)
                ids_cold = topk_ids[cold_tok_idx, cold_k_idx].unsqueeze(1)
                w_cold = topk_weights[cold_tok_idx, cold_k_idx].unsqueeze(1)
                out_cold = self.quant_method.apply(
                    layer=self,
                    x=x_cold,
                    topk_weights=w_cold,
                    topk_ids=ids_cold,
                    shared_experts=None,
                    shared_experts_input=None,
                )
                if isinstance(out, torch.Tensor) and isinstance(out_cold, torch.Tensor):
                    out = out.index_add(0, cold_tok_idx, out_cold.to(out.dtype))
            return out

        def _ef_forward_modular(
            self,
            x: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            shared_experts=None,
            shared_experts_input=None,
        ):
            w13 = getattr(self, "w13_weight", None)
            if w13 is None or not getattr(w13, "_vllm_is_uva_offloaded", False):
                return orig_forward_modular(
                    self,
                    x=x,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=shared_experts,
                    shared_experts_input=shared_experts_input,
                )

            full_cg = os.environ.get("EXPERTFLOW_FULL_CG", "1") == "1"
            lfu_enabled = os.environ.get("EXPERTFLOW_LIVE_LFU", "1") == "1"

            # Prefill path (x.shape[0] > max_decode_tokens): runs outside decode CUDA Graph.
            # Opportunistically harvest real routing frequencies and rebalance hot slots IN-PLACE!
            if x.shape[0] > max_decode_tokens:
                cache = getattr(self, "_expertflow_hot_cache", None)
                if (
                    lfu_enabled
                    and isinstance(cache, _LayerHotExpertCache)
                    and not torch.cuda.is_current_stream_capturing()
                    and cache.rebalances < int(os.environ.get("EXPERTFLOW_MAX_REBALANCES", "16"))
                ):
                    cache.record_lfu_and_rebalance(topk_ids, min_tokens=16, rebalance_every=1)
                return orig_forward_modular(
                    self,
                    x=x,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=shared_experts,
                    shared_experts_input=shared_experts_input,
                )

            if full_cg:
                cache = getattr(self, "_expertflow_hot_cache", None)
                if cache is None and not torch.cuda.is_current_stream_capturing():
                    free_b, _ = torch.cuda.mem_get_info(w13.device)
                    per_slot_b = (
                        int(w13[0].numel()) * w13.element_size()
                        + int(self.w2_weight[0].numel()) * self.w2_weight.element_size()
                    )
                    reserve_b = int(float(os.environ.get("EXPERTFLOW_VRAM_RESERVE_GIB", "1.5")) * (1024**3))
                    avail_slots = max(0, (free_b - reserve_b) // max(1, per_slot_b))
                    use_hot = min(hot_slots, max(0, avail_slots))
                    if use_hot >= 16:
                        try:
                            cache = _LayerHotExpertCache(self, hot_slots=use_hot, stage_slots=0)
                            # Pre-populate [0 .. use_hot - 1] immediately before CUDA graph capture!
                            cache.ensure_experts(list(range(use_hot)))
                            if os.environ.get("EXPERTFLOW_COLD_INT2", "0") == "1":
                                cache.init_cold_int2(group_size=128)
                            self._expertflow_hot_cache = cache
                            self._expertflow_proxy = _HotLayerProxy(self, cache, use_expert_map=True)
                            self._expertflow_cold_proxy = _ColdLayerProxy(self, cache)
                        except torch.OutOfMemoryError:
                            torch.cuda.empty_cache()
                            self._expertflow_hot_cache = False
                            cache = False
                    else:
                        self._expertflow_hot_cache = False
                        cache = False

                if isinstance(cache, _LayerHotExpertCache):
                    # Also harvest LFU from medium-batch prefill prompts (e.g. 16..128 tokens) outside CG capture
                    if (
                        lfu_enabled
                        and not torch.cuda.is_current_stream_capturing()
                        and x.shape[0] >= 16
                        and cache.rebalances < int(os.environ.get("EXPERTFLOW_MAX_REBALANCES", "16"))
                    ):
                        cache.record_lfu_and_rebalance(topk_ids, min_tokens=16, rebalance_every=1)

                    # ZERO-SYNC FULL CUDA GRAPH PATH: native vLLM `expert_map` (-1 skips non-resident experts!)
                    # Hot experts run in exact VRAM precision; cold tail runs either in lossless UVA or
                    # in Fused Triton INT2-UVA (7.11x less PCIe traffic vs BF16) inside the SAME FULL CUDA Graph!
                    out_hot = self.quant_method.apply(
                        layer=self._expertflow_proxy,
                        x=x,
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        shared_experts=shared_experts,
                        shared_experts_input=shared_experts_input,
                    )
                    if cache.cold_int2 is not None:
                        from expertflow.triton_int2_cold import triton_int2_cold_moe_forward

                        out_cold = triton_int2_cold_moe_forward(
                            x=x,
                            topk_ids=topk_ids,
                            topk_weights=topk_weights,
                            cold_map=cache.cold_map,
                            packed=cache.cold_int2,
                        )
                    else:
                        out_cold = self.quant_method.apply(
                            layer=self._expertflow_cold_proxy,
                            x=x,
                            topk_weights=topk_weights,
                            topk_ids=topk_ids,
                            shared_experts=None,
                            shared_experts_input=None,
                        )
                    if isinstance(out_hot, torch.Tensor) and isinstance(out_cold, torch.Tensor):
                        return out_hot + out_cold
                    if isinstance(out_hot, tuple) and len(out_hot) == 2 and isinstance(out_cold, torch.Tensor):
                        return (out_hot[0], out_hot[1] + out_cold)
                    return out_hot

            if torch.cuda.is_current_stream_capturing():
                return orig_forward_modular(
                    self,
                    x=x,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    shared_experts=shared_experts,
                    shared_experts_input=shared_experts_input,
                )

            return _ef_run_split_hot_cold(
                self,
                x=x,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )

        RoutedExperts.forward_modular = _ef_forward_modular  # type: ignore[method-assign]
        RoutedExperts._expertflow_patched = True  # type: ignore[attr-defined]

    return True


def register() -> bool:
    """vLLM entry-point hook (`vllm.general_plugins`). Activates strictly when EXPERTFLOW_ENABLE=1."""
    if os.environ.get("EXPERTFLOW_ENABLE", "0") != "1":
        return False
    _install_vllm_runtime_hooks()
    return True
