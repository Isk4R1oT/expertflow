"""Live Hugging Face FP8 MoE acceleration engine for ExpertFlow (`expertflow generate`).

Attaches ExpertFlow's `UnifiedElasticPool`, `ZeroTrainingLookahead`, and async `prefetch_stream`
pinned-RAM streaming directly onto unmodified `transformers` FP8 MoE checkpoints (such as
`Qwen/Qwen3.6-35B-A3B-FP8`) so 35B+ MoE models run on a single 22-24 GiB GPU with:
- 0.00% quality degradation (calls the model's exact native `FP8Experts.linear` + `_apply_gate`)
- Expert-level VRAM caching across ALL layers (instead of layer-level offload copying 256 experts/layer)
- Async `l -> l+1` Zero-Training `RMSNorm^(l+1)` lookahead prefetching overlapped on `prefetch_stream`.
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from expertflow.config import ExpertFlowConfig
from expertflow.lookahead import ZeroTrainingLookahead
from expertflow.pool import UnifiedElasticPool


@dataclass
class LiveTelemetry:
    prompt_tokens: int = 0
    generated_tokens: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    expert_hits: int = 0
    prefetch_hits: int = 0
    sync_misses: int = 0
    pcie_bytes: int = 0

    @property
    def decode_tok_s(self) -> float:
        return self.generated_tokens / max(1e-6, self.decode_s)

    @property
    def total_expert_calls(self) -> int:
        return self.expert_hits + self.prefetch_hits + self.sync_misses

    @property
    def hit_rate_pct(self) -> float:
        tot = self.total_expert_calls
        return 100.0 * (self.expert_hits + self.prefetch_hits) / tot if tot > 0 else 0.0

    @property
    def pcie_mib_per_tok(self) -> float:
        toks = max(1, self.prompt_tokens + self.generated_tokens)
        return (self.pcie_bytes / (1024.0 * 1024.0)) / toks


class SharedFP8ExpertCache:
    """Global pre-allocated VRAM slab pool shared across all MoE layers for FP8 expert weights."""

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        gate_up_shape: tuple[int, ...],
        gate_up_scale_shape: tuple[int, ...],
        down_shape: tuple[int, ...],
        down_scale_shape: tuple[int, ...],
        weight_dtype: torch.dtype,
        scale_dtype: torch.dtype,
        vram_cache_gib: float = 11.0,
        device: str | torch.device = "cuda",
    ) -> None:
        self.device = torch.device(device)
        per_expert_bytes = (
            int(torch.tensor(gate_up_shape).prod().item()) * torch.empty((), dtype=weight_dtype).element_size()
            + int(torch.tensor(down_shape).prod().item()) * torch.empty((), dtype=weight_dtype).element_size()
        )
        max_slots = max(num_experts, int((vram_cache_gib * (1024**3)) // max(1, per_expert_bytes)))
        max_slots = min(max_slots, num_layers * num_experts)

        self.cfg = ExpertFlowConfig(
            num_layers=num_layers,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden_size,
            moe_intermediate_size=intermediate_size,
            total_superblocks=max_slots,
            min_kv_superblocks=0,
            max_expert_fraction=1.0,
            lookahead_oversample=4,
            max_prefetch_per_layer=top_k + 4,
        )
        self.pool = UnifiedElasticPool(self.cfg, device=self.device)
        self.prefetch_stream = torch.cuda.Stream(device=self.device)
        self.telemetry = LiveTelemetry()
        self.per_expert_bytes = per_expert_bytes

        # Pre-allocated unified VRAM expert slabs
        self.vram_gate_up = torch.empty((max_slots, *gate_up_shape), dtype=weight_dtype, device=self.device)
        self.vram_gate_up_scale = torch.empty((max_slots, *gate_up_scale_shape), dtype=scale_dtype, device=self.device)
        self.vram_down = torch.empty((max_slots, *down_shape), dtype=weight_dtype, device=self.device)
        self.vram_down_scale = torch.empty((max_slots, *down_scale_shape), dtype=scale_dtype, device=self.device)

        self._host_layers: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._slot_events: dict[int, torch.cuda.Event] = {}
        self._prefetched_keys: set[tuple[int, int]] = set()
        self.lookahead: ZeroTrainingLookahead | None = None

    def register_host_layer(
        self,
        layer_idx: int,
        gate_up: torch.Tensor,
        gate_up_scale: torch.Tensor,
        down: torch.Tensor,
        down_scale: torch.Tensor,
    ) -> None:
        self._host_layers[layer_idx] = (gate_up, gate_up_scale, down, down_scale)

    def _copy_expert_h2d(self, layer_idx: int, expert_id: int, slot: int, async_prefetch: bool) -> None:
        gu, gus, dn, dns = self._host_layers[layer_idx]
        self.telemetry.pcie_bytes += self.per_expert_bytes
        if async_prefetch:
            with torch.cuda.stream(self.prefetch_stream):
                self.vram_gate_up[slot].copy_(gu[expert_id], non_blocking=True)
                self.vram_gate_up_scale[slot].copy_(gus[expert_id], non_blocking=True)
                self.vram_down[slot].copy_(dn[expert_id], non_blocking=True)
                self.vram_down_scale[slot].copy_(dns[expert_id], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self.prefetch_stream)
                self._slot_events[slot] = ev
        else:
            self.vram_gate_up[slot].copy_(gu[expert_id], non_blocking=True)
            self.vram_gate_up_scale[slot].copy_(gus[expert_id], non_blocking=True)
            self.vram_down[slot].copy_(dn[expert_id], non_blocking=True)
            self.vram_down_scale[slot].copy_(dns[expert_id], non_blocking=True)

    def prefetch_next_layer(self, current_layer: int, h_mid: torch.Tensor) -> None:
        if self.lookahead is None or current_layer + 1 not in self._host_layers:
            return
        h_2d = h_mid.reshape(-1, h_mid.shape[-1])
        plan = self.lookahead.plan_prefetch(current_layer, h_2d, self.pool)
        for eid in plan.expert_ids:
            slot = self.pool.stage_expert(plan.target_layer, eid, hot=False)
            if slot >= 0:
                self._copy_expert_h2d(plan.target_layer, eid, slot, async_prefetch=True)
                self._prefetched_keys.add((plan.target_layer, eid))

    def ensure_expert_slot(self, layer_idx: int, expert_id: int) -> int:
        slot = self.pool.lookup(layer_idx, expert_id, record_hit=True)
        if slot >= 0:
            key = (layer_idx, expert_id)
            if key in self._prefetched_keys:
                self.telemetry.prefetch_hits += 1
                self._prefetched_keys.discard(key)
                ev = self._slot_events.pop(slot, None)
                if ev is not None:
                    torch.cuda.current_stream(self.device).wait_event(ev)
            else:
                self.telemetry.expert_hits += 1
            return slot

        self.telemetry.sync_misses += 1
        slot = self.pool.stage_expert(layer_idx, expert_id, hot=True)
        if slot < 0:
            raise RuntimeError(f"UnifiedElasticPool exhausted at layer={layer_idx}, expert={expert_id}")
        self._copy_expert_h2d(layer_idx, expert_id, slot, async_prefetch=False)
        return slot


class ExpertFlowFP8ExpertsProxy(nn.Module):
    """Drop-in lossless proxy around `transformers.integrations.finegrained_fp8.FP8Experts`."""

    def __init__(self, orig_experts: nn.Module, layer_idx: int, cache: SharedFP8ExpertCache) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.cache = cache
        self.num_experts: int = orig_experts.num_experts
        self.has_gate: bool = orig_experts.has_gate
        self.activation_scheme: str = orig_experts.activation_scheme
        self.act_fn = orig_experts.act_fn
        self._apply_gate = orig_experts._apply_gate
        self._linear = orig_experts.linear
        self.gate_up_act_scale = getattr(orig_experts, "gate_up_proj_activation_scale", None)
        self.down_act_scale = getattr(orig_experts, "down_proj_activation_scale", None)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).view(-1)

        self.cache.pool.pin_layer(self.layer_idx)
        try:
            for expert_idx_t in expert_hit:
                eid = int(expert_idx_t.item())
                if eid == self.num_experts:
                    continue
                slot = self.cache.ensure_expert_slot(self.layer_idx, eid)
                top_k_pos, token_idx = torch.where(expert_mask[eid])
                current_state = hidden_states[token_idx]
                gu_as = self.gate_up_act_scale[eid] if self.gate_up_act_scale is not None else None
                proj_out = self._linear(
                    current_state,
                    self.cache.vram_gate_up[slot],
                    self.cache.vram_gate_up_scale[slot],
                    activation_scale=gu_as,
                )
                proj_out = self._apply_gate(proj_out) if self.has_gate else self.act_fn(proj_out)
                dn_as = self.down_act_scale[eid] if self.down_act_scale is not None else None
                proj_out = self._linear(
                    proj_out,
                    self.cache.vram_down[slot],
                    self.cache.vram_down_scale[slot],
                    activation_scale=dn_as,
                )
                routing_weights = top_k_weights[token_idx, top_k_pos, None]
                weighted_out = proj_out * routing_weights.to(proj_out.dtype)
                final_hidden_states.index_add_(0, token_idx, weighted_out.to(final_hidden_states.dtype))
        finally:
            self.cache.pool.pin_layer(None)

        return final_hidden_states.to(hidden_states.dtype)


def attach_expertflow_to_fp8_moe(
    model: nn.Module,
    vram_cache_gib: float = 11.0,
    device: str | torch.device = "cuda",
    pin_host_experts: bool = True,
) -> SharedFP8ExpertCache:
    """Attach ExpertFlow's UnifiedElasticPool + ZeroTrainingLookahead to a CPU-loaded FP8 MoE model.

    Moves all non-expert parameters (attention/DeltaNet, norms, routers, shared experts, embeddings,
    lm_head) permanently to `device`, keeps routed FP8 experts in pinned Host RAM, and serves hot
    experts from a unified VRAM cache with async `l -> l+1` zero-training lookahead prefetching.
    """
    dev = torch.device(device)
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        layers = model.model.language_model.layers
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    else:
        raise RuntimeError(f"Unsupported model layout: {type(model)}")

    num_layers = len(layers)
    first_ex = layers[0].mlp.experts
    cfg_m = getattr(model.config, "text_config", model.config)
    top_k = int(getattr(cfg_m, "num_experts_per_tok", 8))

    gu0 = first_ex.gate_up_proj
    gus0 = first_ex.gate_up_proj_scale_inv
    dn0 = first_ex.down_proj
    dns0 = first_ex.down_proj_scale_inv

    cache = SharedFP8ExpertCache(
        num_layers=num_layers,
        num_experts=first_ex.num_experts,
        top_k=top_k,
        hidden_size=first_ex.hidden_dim,
        intermediate_size=first_ex.intermediate_dim,
        gate_up_shape=tuple(gu0.shape[1:]),
        gate_up_scale_shape=tuple(gus0.shape[1:]),
        down_shape=tuple(dn0.shape[1:]),
        down_scale_shape=tuple(dns0.shape[1:]),
        weight_dtype=gu0.dtype,
        scale_dtype=gus0.dtype,
        vram_cache_gib=vram_cache_gib,
        device=dev,
    )

    # 1. Detach routed FP8 expert tensors into pinned Host RAM and replace with ExpertFlow proxy
    for i, layer in enumerate(layers):
        ex = layer.mlp.experts
        gu = ex.gate_up_proj.detach().cpu()
        gus = ex.gate_up_proj_scale_inv.detach().cpu()
        dn = ex.down_proj.detach().cpu()
        dns = ex.down_proj_scale_inv.detach().cpu()
        if pin_host_experts and dev.type == "cuda":
            gu = gu.pin_memory()
            gus = gus.pin_memory()
            dn = dn.pin_memory()
            dns = dns.pin_memory()
        cache.register_host_layer(i, gu, gus, dn, dns)

        # Free parameter storage on the original module before moving non-expert weights to GPU
        ex._parameters.pop("gate_up_proj", None)
        ex._parameters.pop("gate_up_proj_scale_inv", None)
        ex._parameters.pop("down_proj", None)
        ex._parameters.pop("down_proj_scale_inv", None)
        layer.mlp.experts = ExpertFlowFP8ExpertsProxy(ex, layer_idx=i, cache=cache)

    gc.collect()
    # 2. Move all remaining (non-expert) weights permanently to GPU (~4.5 GiB for Qwen3.6-35B)
    model.to(dev)

    # 3. Build ZeroTrainingLookahead using VRAM-resident W_gate and post_attention_layernorm weights
    router_weights: dict[int, torch.Tensor] = {}
    norm_weights: dict[int, torch.Tensor] = {}
    for i, layer in enumerate(layers):
        router_weights[i] = layer.mlp.gate.weight.detach()
        if hasattr(layer, "post_attention_layernorm"):
            norm_weights[i] = layer.post_attention_layernorm.weight.detach()
    cache.lookahead = ZeroTrainingLookahead(cache.cfg, router_weights, norm_weights=norm_weights)

    # 4. Register post_attention_layernorm forward hook on layer l -> async prefetch layer l+1
    for i in range(num_layers - 1):
        pn = getattr(layers[i], "post_attention_layernorm", None)
        if pn is not None:
            def _make_hook(l_idx: int):
                def _hook(_mod: nn.Module, args: tuple[Any, ...], _out: torch.Tensor) -> None:
                    h_mid = args[0] if isinstance(args, tuple) else args
                    cache.prefetch_next_layer(l_idx, h_mid)
                return _hook
            pn.register_forward_hook(_make_hook(i))

    return cache


@torch.no_grad()
def generate_with_expertflow(
    repo_id: str,
    prompt: str,
    max_new_tokens: int = 48,
    vram_cache_gib: float = 11.0,
    device: str = "cuda",
) -> dict[str, Any]:
    """Load an FP8 MoE checkpoint with ExpertFlow and run live greedy generation with telemetry."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        device_map="cpu",
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()
    cache = attach_expertflow_to_fp8_moe(model, vram_cache_gib=vram_cache_gib, device=device)
    load_s = time.perf_counter() - t_load0

    enc = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = int(enc["input_ids"].shape[1])
    cache.telemetry.prompt_tokens = prompt_len

    # Prefill (1st token)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=enc["input_ids"], use_cache=True)
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    past_kv = out.past_key_values
    torch.cuda.synchronize()
    cache.telemetry.prefill_s = time.perf_counter() - t0

    generated = [int(next_tok.item())]
    # Autoregressive decode loop
    torch.cuda.synchronize()
    t_dec0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        out = model(input_ids=next_tok, past_key_values=past_kv, use_cache=True)
        past_kv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tok_id = int(next_tok.item())
        generated.append(tok_id)
        if tokenizer.eos_token_id is not None and tok_id == tokenizer.eos_token_id:
            break
    torch.cuda.synchronize()
    cache.telemetry.decode_s = time.perf_counter() - t_dec0
    cache.telemetry.generated_tokens = len(generated)

    text = tokenizer.decode(generated, skip_special_tokens=True)
    return {
        "repo_id": repo_id,
        "load_s": round(load_s, 2),
        "prompt_tokens": prompt_len,
        "generated_tokens": len(generated),
        "generated_ids": generated,
        "generated_text": text,
        "prefill_s": round(cache.telemetry.prefill_s, 3),
        "decode_s": round(cache.telemetry.decode_s, 3),
        "decode_tok_s": round(cache.telemetry.decode_tok_s, 2),
        "vram_hit_rate_pct": round(cache.telemetry.hit_rate_pct, 2),
        "expert_hits": cache.telemetry.expert_hits,
        "prefetch_hits": cache.telemetry.prefetch_hits,
        "sync_misses": cache.telemetry.sync_misses,
        "pcie_mib_per_tok": round(cache.telemetry.pcie_mib_per_tok, 2),
    }
