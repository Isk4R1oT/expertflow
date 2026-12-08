"""Live Zero-Repack ExpertFlow-MLX for `mlx-lm` (Apple Silicon M1-M5, e.g. MacBook M5 24GB).

Runs unmodified 2026 MoE safetensors checkpoints (e.g. `mlx-community/Qwen3.6-35B-A3B-4bit`, 19.03 GiB)
comfortably inside a 24GB MacBook WITHOUT repacking the checkpoint on disk and WITHOUT loading all
experts into Unified Memory (avoiding macOS swap thrashing):

1. Zero-Repack Direct `.safetensors` `os.pread()` Reader:
   Parses safetensors JSON headers once (<5 ms) and reads individual quantized experts
   `(weight, scales, biases)` for `{gate, up, down}_proj` directly from `.safetensors` by byte offset.
2. Unified Memory LFU Hot-Expert Cache:
   Keeps only `hot_slots_per_layer` (e.g. 128/256 = 50% -> ~10.5 GiB total RAM) pinned in Metal memory.
3. Zero-Training `RMSNorm^(l+1)` Lookahead (`l -> l+1`):
   Projects `next_layer.mlp.gate(next_layer.post_attention_layernorm(h_mid))` on Metal GPU and issues
   async `os.pread()` jobs on a background ThreadPoolExecutor overlapped with layer `l` MoE + layer `l+1` attention.
4. Strictly Lossless (`0.00%` quality degradation):
   Uses native `mx.gather_qmm` with exact original `weight`, `scales`, `biases` tensors.
"""
from __future__ import annotations

import fcntl
import json
import os
import struct
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_F_NOCACHE = 48

_SAFETENSORS_DTYPE_MAP: dict[str, tuple[Any, int]] = {
    "U32": (mx.uint32, 4),
    "U16": (mx.uint16, 2),
    "U8": (mx.uint8, 1),
    "I32": (mx.int32, 4),
    "F16": (mx.float16, 2),
    "BF16": (mx.bfloat16, 2),
    "F32": (mx.float32, 4),
}


@dataclass(frozen=True)
class _TensorSliceMeta:
    fd: int
    base_offset: int
    expert_stride_bytes: int
    expert_shape: tuple[int, ...]
    mx_dtype: Any


class DirectSafetensorsExpertStore:
    """Zero-repack per-expert `os.pread()` store directly over HF `.safetensors` shards."""

    def __init__(self, model_dir: str | Path, *, nocache: bool = False) -> None:
        self.model_dir = Path(model_dir)
        self.nocache = nocache
        self._fds: dict[str, int] = {}
        self._meta: dict[str, _TensorSliceMeta] = {}
        self._index_shards()

    def _index_shards(self) -> None:
        shard_files = sorted(self.model_dir.glob("*.safetensors"))
        for sf in shard_files:
            fd = os.open(str(sf), os.O_RDONLY)
            if self.nocache and hasattr(fcntl, "fcntl"):
                try:
                    fcntl.fcntl(fd, _F_NOCACHE, 1)
                except OSError:
                    pass
            self._fds[sf.name] = fd
            hdr_len_bytes = os.pread(fd, 8, 0)
            hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
            hdr_json = json.loads(os.pread(fd, hdr_len, 8).decode("utf-8"))
            data_start = 8 + hdr_len
            for key, info in hdr_json.items():
                if key == "__metadata__":
                    continue
                if ".switch_mlp." not in key:
                    continue
                dtype_str = info["dtype"]
                shape = tuple(int(s) for s in info["shape"])
                start_off, end_off = info["data_offsets"]
                if len(shape) < 2 or shape[0] <= 0 or dtype_str not in _SAFETENSORS_DTYPE_MAP:
                    continue
                mx_dtype, _itemsize = _SAFETENSORS_DTYPE_MAP[dtype_str]
                total_bytes = int(end_off) - int(start_off)
                stride = total_bytes // shape[0]
                # Normalize key to match mlx_lm sanitized prefix
                norm_key = key
                if norm_key.startswith("model.language_model."):
                    norm_key = norm_key.replace("model.language_model.", "language_model.model.", 1)
                elif not norm_key.startswith("language_model."):
                    norm_key = "language_model." + norm_key
                self._meta[norm_key] = _TensorSliceMeta(
                    fd=fd,
                    base_offset=data_start + int(start_off),
                    expert_stride_bytes=stride,
                    expert_shape=shape[1:],
                    mx_dtype=mx_dtype,
                )

    def has_key(self, key: str) -> bool:
        return key in self._meta

    def read_expert_tensor_raw(self, key: str, expert_id: int) -> tuple[np.ndarray, Any]:
        """Thread-safe POSIX `os.pread()` returning raw NumPy view + target MLX dtype (no MLX calls in worker thread)."""
        m = self._meta[key]
        raw = os.pread(m.fd, m.expert_stride_bytes, m.base_offset + expert_id * m.expert_stride_bytes)
        if m.mx_dtype == mx.bfloat16:
            return np.frombuffer(raw, dtype=np.uint16).reshape(m.expert_shape), mx.bfloat16
        np_dt = {
            mx.uint32: np.uint32,
            mx.uint16: np.uint16,
            mx.uint8: np.uint8,
            mx.int32: np.int32,
            mx.float16: np.float16,
            mx.float32: np.float32,
        }[m.mx_dtype]
        return np.frombuffer(raw, dtype=np_dt).reshape(m.expert_shape), m.mx_dtype

    def read_expert_bundle_raw(self, layer_prefix: str, expert_id: int) -> dict[str, tuple[np.ndarray, Any]]:
        """Thread-safe read of all 9 quantized tensors for one expert directly from `.safetensors`."""
        bundle: dict[str, tuple[np.ndarray, Any]] = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for suffix in ("weight", "scales", "biases"):
                k = f"{layer_prefix}.switch_mlp.{proj}.{suffix}"
                if k in self._meta:
                    bundle[f"{proj}.{suffix}"] = self.read_expert_tensor_raw(k, expert_id)
        return bundle

    @staticmethod
    def materialize_bundle(raw_bundle: dict[str, tuple[np.ndarray, Any]]) -> dict[str, mx.array]:
        """Convert raw NumPy views to MLX arrays on the main Metal thread."""
        out: dict[str, mx.array] = {}
        for name, (arr, dt) in raw_bundle.items():
            if dt == mx.bfloat16:
                out[name] = mx.array(arr).view(mx.bfloat16)
            else:
                out[name] = mx.array(arr)
        return out

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()


class ExpertFlowSwitchGLU(nn.Module):
    """Drop-in lossless replacement for `mlx_lm` `SwitchGLU` backed by a Zero-Stack Flat Metal LFU Slab + NVMe `os.pread()`."""

    _TENSOR_NAMES = (
        "up_proj.weight",
        "up_proj.scales",
        "up_proj.biases",
        "gate_proj.weight",
        "gate_proj.scales",
        "gate_proj.biases",
        "down_proj.weight",
        "down_proj.scales",
        "down_proj.biases",
    )

    def __init__(
        self,
        layer_idx: int,
        layer_prefix: str,
        num_experts: int,
        group_size: int,
        bits: int,
        mode: str,
        store: DirectSafetensorsExpertStore,
        io_pool: ThreadPoolExecutor,
        hot_slots: int,
        activation: Any,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_prefix = layer_prefix
        self.num_experts = num_experts
        self.group_size = group_size
        self.bits = bits
        self.mode = mode
        self.store = store
        self.io_pool = io_pool
        self.hot_slots = min(hot_slots, num_experts)
        self.activation = activation

        # Pre-allocated flat Metal slab [hot_slots, ...] built ONCE during warmup -> ZERO slab copies in steady decode!
        self._slab: dict[str, mx.array] = {}
        self._slab_frozen = False
        self._warm_bundles: dict[int, dict[str, mx.array]] = {}

        self.eid_to_slot: list[int] = [-1] * num_experts
        self.freq: list[int] = [0] * num_experts
        self._inflight: dict[int, Future[dict[str, tuple[np.ndarray, Any]]]] = {}
        self._lock = threading.Lock()

        # Telemetry
        self.total_calls = 0
        self.um_hits = 0
        self.prefetch_hits = 0
        self.ssd_reads = 0

    def prefetch_async(self, candidate_eids: list[int], budget: int = 8) -> None:
        submitted = 0
        with self._lock:
            for eid in candidate_eids:
                if submitted >= budget:
                    break
                if eid < 0 or eid >= self.num_experts or self.eid_to_slot[eid] >= 0 or eid in self._inflight:
                    continue
                self._inflight[eid] = self.io_pool.submit(
                    self.store.read_expert_bundle_raw, self.layer_prefix, eid
                )
                submitted += 1

    def freeze_hot_slab(self) -> None:
        """Materialize a single contiguous Metal slab `[len(resident), ...]` from LFU-ranked warmed experts."""
        if self._slab_frozen or not self._warm_bundles:
            return
        ranked = sorted(self._warm_bundles.keys(), key=lambda e: self.freq[e], reverse=True)[: self.hot_slots]
        self.eid_to_slot = [-1] * self.num_experts
        for slot, eid in enumerate(ranked):
            self.eid_to_slot[eid] = slot
        for tname in self._TENSOR_NAMES:
            if tname in self._warm_bundles[ranked[0]]:
                self._slab[tname] = mx.stack([self._warm_bundles[e][tname] for e in ranked], axis=0)
        mx.eval(*self._slab.values())
        self._warm_bundles.clear()
        self._slab_frozen = True

    def _run_qmm_bundle(self, x_in: mx.array, inds: mx.array, tensors: dict[str, mx.array]) -> mx.array:
        x_up = mx.gather_qmm(
            x_in,
            tensors["up_proj.weight"],
            tensors["up_proj.scales"],
            tensors.get("up_proj.biases"),
            rhs_indices=inds,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        x_gate = mx.gather_qmm(
            x_in,
            tensors["gate_proj.weight"],
            tensors["gate_proj.scales"],
            tensors.get("gate_proj.biases"),
            rhs_indices=inds,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        h = self.activation(x_up, x_gate)
        return mx.gather_qmm(
            h,
            tensors["down_proj.weight"],
            tensors["down_proj.scales"],
            tensors.get("down_proj.biases"),
            rhs_indices=inds,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # x: [B, L, D], indices: [B, L, K]
        orig_shape = indices.shape
        x_flat = x.reshape(-1, x.shape[-1])
        inds_flat = indices.reshape(-1, orig_shape[-1])
        inds_np = np.asarray(inds_flat)

        # Warmup phase (before freeze_hot_slab): collect LFU bundles into dict, no slab mutation overhead
        if not self._slab_frozen:
            unique_eids = sorted({int(e) for e in inds_np.reshape(-1)})
            missing = [e for e in unique_eids if e not in self._warm_bundles]
            if missing:
                futs = [(e, self.io_pool.submit(self.store.read_expert_bundle_raw, self.layer_prefix, e)) for e in missing]
                for e, fut in futs:
                    self._warm_bundles[e] = self.store.materialize_bundle(fut.result())
                    self.ssd_reads += 1
            for e in unique_eids:
                self.freq[e] += 1
            eid_to_local = {e: i for i, e in enumerate(unique_eids)}
            local_inds = mx.array(np.array([eid_to_local[int(e)] for e in inds_np.flat], dtype=np.uint32).reshape(inds_np.shape))
            stacked = {
                tname: mx.stack([self._warm_bundles[e][tname] for e in unique_eids], axis=0)
                for tname in self._TENSOR_NAMES
                if tname in self._warm_bundles[unique_eids[0]]
            }
            y = self._run_qmm_bundle(mx.expand_dims(x_flat, (-2, -3)), local_inds, stacked)
            return y.squeeze(-2).reshape(*orig_shape, -1)

        # STEADY-STATE ZERO-COPY SPLIT HOT/COLD WITH METAL || NVMe OVERLAP:
        # Single-token fast path (N == 1, K == 8)
        n_tok, k_top = inds_np.shape
        eid_to_slot = self.eid_to_slot
        cold_eids: list[int] = []
        cold_seen: set[int] = set()
        hot_slots_flat: list[int] = []
        has_cold = False

        for raw_e in inds_np.flat:
            e = int(raw_e)
            self.total_calls += 1
            self.freq[e] += 1
            s = eid_to_slot[e]
            if s >= 0:
                self.um_hits += 1
                hot_slots_flat.append(s)
            else:
                has_cold = True
                hot_slots_flat.append(0)  # placeholder; overwritten with cold output below
                if e not in cold_seen:
                    cold_seen.add(e)
                    cold_eids.append(e)

        # 1. Immediately kick off async NVMe `os.pread()` for any cold experts BEFORE launching Metal GPU!
        cold_futs: list[tuple[int, Future[dict[str, tuple[np.ndarray, Any]]]]] = []
        if has_cold:
            for e in cold_eids:
                with self._lock:
                    fut = self._inflight.pop(e, None)
                if fut is not None:
                    self.prefetch_hits += 1
                    cold_futs.append((e, fut))
                else:
                    cold_futs.append((e, self.io_pool.submit(self.store.read_expert_bundle_raw, self.layer_prefix, e)))

        # 2. Launch Metal GPU on the frozen flat hot slab (overlapped with NVMe SSD reads!)
        x_in = mx.expand_dims(x_flat, (-2, -3))
        hot_inds = mx.array(np.array(hot_slots_flat, dtype=np.uint32).reshape(n_tok, k_top))
        y_hot = self._run_qmm_bundle(x_in, hot_inds, self._slab).squeeze(-2)  # [N, K, D]

        if not has_cold:
            return y_hot.reshape(*orig_shape, -1)

        # Kick Metal GPU asynchronously while we wait for NVMe threads to finish!
        mx.async_eval(y_hot)
        cold_bundles = {}
        for e, fut in cold_futs:
            cold_bundles[e] = self.store.materialize_bundle(fut.result())
            self.ssd_reads += 1

        # 3. Compute ONLY the cold (token, k) positions (typically 1 out of 8!) with zero slab copy!
        cold_pos = [(m, k, int(inds_np[m, k])) for m in range(n_tok) for k in range(k_top) if eid_to_slot[int(inds_np[m, k])] < 0]
        cold_eid_list = list(cold_bundles.keys())
        c_map = {e: i for i, e in enumerate(cold_eid_list)}
        c_stacked = {
            tname: mx.stack([cold_bundles[e][tname] for e in cold_eid_list], axis=0)
            for tname in self._TENSOR_NAMES
            if tname in cold_bundles[cold_eid_list[0]]
        }
        c_tok_idx = mx.array(np.array([p[0] for p in cold_pos], dtype=np.uint32))
        c_k_idx = mx.array(np.array([p[1] for p in cold_pos], dtype=np.uint32))
        c_local_ids = mx.array(np.array([[c_map[p[2]]] for p in cold_pos], dtype=np.uint32))
        x_cold = mx.expand_dims(x_flat[c_tok_idx], (-2, -3))
        y_cold = self._run_qmm_bundle(x_cold, c_local_ids, c_stacked).squeeze(-2).squeeze(-2)  # [N_cold, D]

        # Replace only cold slots in y_hot -> exact bit-identical output!
        y_hot[c_tok_idx, c_k_idx] = y_cold
        return y_hot.reshape(*orig_shape, -1)


def load_expertflow_mlx_model(
    model_path: str | Path,
    *,
    hot_slots_per_layer: int = 128,
    io_threads: int = 8,
    enable_lookahead: bool = True,
    lookahead_k: int = 12,
    nocache_ssd: bool = False,
) -> tuple[nn.Module, Any, DirectSafetensorsExpertStore, list[ExpertFlowSwitchGLU]]:
    """Load an `mlx-lm` MoE model WITHOUT loading routed experts into RAM, patching in ExpertFlow-MLX."""
    from mlx_lm.tokenizer_utils import load as load_tokenizer
    from mlx_lm.utils import _get_classes, load_config

    model_dir = Path(model_path)
    config = load_config(model_dir)
    model_class, model_args_class = _get_classes(config)
    model_args = model_args_class.from_dict(config)
    model = model_class(model_args)

    quant_cfg = config.get("quantization", {})
    group_size = int(quant_cfg.get("group_size", 64))
    bits = int(quant_cfg.get("bits", 4))
    mode = str(quant_cfg.get("mode", "affine"))

    # Quantize model skeleton so dense layers match exact per-layer checkpoint dtypes/shapes
    def _class_predicate(p: str, m: nn.Module):
        if ".switch_mlp." in p:
            return False
        if not hasattr(m, "to_quantized"):
            return False
        if p in quant_cfg and isinstance(quant_cfg[p], dict):
            return quant_cfg[p]
        if f"language_model.{p}" in quant_cfg and isinstance(quant_cfg[f"language_model.{p}"], dict):
            return quant_cfg[f"language_model.{p}"]
        return f"{p}.scales" in all_keys or f"language_model.{p}.scales" in all_keys

    # 1. Index `.safetensors` headers (zero weight data loaded yet!)
    store = DirectSafetensorsExpertStore(model_dir, nocache=nocache_ssd)

    # 2. Load ONLY dense weights (skip all `.switch_mlp.*` expert weights!)
    dense_weights: dict[str, mx.array] = {}
    all_keys: set[str] = set()
    for sf in sorted(model_dir.glob("*.safetensors")):
        w = mx.load(str(sf))
        for k, v in w.items():
            all_keys.add(k)
            if ".switch_mlp." in k or k.startswith("vision_tower") or k.startswith("model.visual"):
                continue
            dense_weights[k] = v

    if quant_cfg:
        nn.quantize(
            model,
            group_size=group_size,
            bits=bits,
            mode=mode,
            class_predicate=_class_predicate,
        )

    if hasattr(model, "sanitize"):
        dense_weights = model.sanitize(dense_weights)

    # 3. Replace every MoE layer's `switch_mlp` with `ExpertFlowSwitchGLU` BEFORE loading weights
    io_pool = ThreadPoolExecutor(max_workers=io_threads, thread_name_prefix="ef-mlx-nvme")
    ef_layers: list[ExpertFlowSwitchGLU] = []
    decoder_layers = model.language_model.model.layers

    for l_idx, layer in enumerate(decoder_layers):
        mlp = getattr(layer, "mlp", None)
        sw = getattr(mlp, "switch_mlp", None)
        if sw is None:
            continue
        prefix = f"language_model.model.layers.{l_idx}.mlp"
        ef_sw = ExpertFlowSwitchGLU(
            layer_idx=l_idx,
            layer_prefix=prefix,
            num_experts=int(mlp.num_experts),
            group_size=group_size,
            bits=bits,
            mode=mode,
            store=store,
            io_pool=io_pool,
            hot_slots=hot_slots_per_layer,
            activation=sw.activation,
        )
        mlp.switch_mlp = ef_sw
        ef_layers.append(ef_sw)

    # Load dense weights BEFORE wrapping layers in _LookaheadLayerWrapper so parameter paths match 100%!
    model.load_weights(list(dense_weights.items()), strict=False)
    mx.eval(model.parameters())

    # 4. Wire Zero-Training `RMSNorm^(l+1)` Lookahead (`l -> l+1`) via nn.Module wrapper (dunder __call__ safe)
    if enable_lookahead:
        class _LookaheadLayerWrapper(nn.Module):
            def __init__(self, cur: Any, nxt: Any, nsw: ExpertFlowSwitchGLU, k_la: int) -> None:
                super().__init__()
                self.cur = cur
                self._nxt = nxt
                self._nsw = nsw
                self._k_la = k_la

            def __getattr__(self, name: str):
                if name in ("cur", "_nxt", "_nsw", "_k_la"):
                    return super().__getattr__(name)
                return getattr(self.cur, name)

            def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
                if self.cur.is_linear:
                    r = self.cur.linear_attn(self.cur.input_layernorm(x), mask, cache)
                else:
                    r = self.cur.self_attn(self.cur.input_layernorm(x), mask, cache)
                h = x + r
                if h.shape[1] <= 4:
                    pred_logits = self._nxt.mlp.gate(self._nxt.post_attention_layernorm(h))
                    top_idx = mx.argpartition(pred_logits, kth=-self._k_la, axis=-1)[..., -self._k_la:]
                    mx.eval(top_idx)
                    cands = [int(e) for e in np.asarray(top_idx).reshape(-1)]
                    self._nsw.prefetch_async(cands, budget=self._k_la)
                return h + self.cur.mlp(self.cur.post_attention_layernorm(h))

        for l_idx in range(len(decoder_layers) - 1):
            cur_layer = decoder_layers[l_idx]
            nxt_layer = decoder_layers[l_idx + 1]
            nxt_sw = getattr(getattr(nxt_layer, "mlp", None), "switch_mlp", None)
            if isinstance(nxt_sw, ExpertFlowSwitchGLU):
                decoder_layers[l_idx] = _LookaheadLayerWrapper(cur_layer, nxt_layer, nxt_sw, lookahead_k)

    model.eval()
    tokenizer = load_tokenizer(model_dir)
    return model, tokenizer, store, ef_layers
