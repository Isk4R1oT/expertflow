#!/usr/bin/env python3
"""Full 40/40-layer Qwen3.6-35B-A3B + Nemotron-3-Nano-30B-A3B probe (no accelerate meta-tensor skips).

Reads W_gate and post_attention_layernorm weights directly from cached safetensors shards so ALL
MoE layers (40/40 on Qwen3.6-35B-A3B and all MoE layers on Nemotron-3-Nano) are evaluated without
missing CPU-offloaded layers.
"""
from __future__ import annotations

import gc
import json
import time
from collections import Counter
from pathlib import Path

import torch


def load_tensors_from_hf_cache(repo_id: str, tensor_names: list[str]) -> dict[str, torch.Tensor]:
    """Load specific small tensors (routers, RMSNorms) directly from safetensors files in HF cache."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import safe_open

    index_path = hf_hub_download(repo_id, "model.safetensors.index.json")
    weight_map: dict[str, str] = json.loads(Path(index_path).read_text())["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for name in tensor_names:
        if name in weight_map:
            by_shard.setdefault(weight_map[name], []).append(name)

    loaded: dict[str, torch.Tensor] = {}
    for shard, names in by_shard.items():
        shard_path = hf_hub_download(repo_id, shard)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for name in names:
                loaded[name] = f.get_tensor(name).float()
    return loaded


def probe_all_layers(repo_id: str, max_gpu_gib: str = "18GiB") -> dict:
    """Evaluate zero-training lookahead across ALL MoE layers of a 2026 frontier MoE checkpoint."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[full-probe] Loading {repo_id} ...", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    load_kwargs: dict = {
        "device_map": "auto",
        "max_memory": {0: max_gpu_gib, "cpu": "44GiB"},
        "offload_folder": "/content/offload",
        "dtype": torch.bfloat16,
        "trust_remote_code": True,
    }
    if cc < (8, 9):
        try:
            from transformers import FineGrainedFP8Config

            load_kwargs["quantization_config"] = FineGrainedFP8Config(dequantize=True)
        except ImportError:
            pass
    else:
        print(f"[full-probe] Native FP8 GPU detected (SM{cc[0]}{cc[1]}): keeping FP8 weights compact", flush=True)

    model = AutoModelForCausalLM.from_pretrained(repo_id, **load_kwargs)
    model.eval()
    load_s = time.perf_counter() - t0
    print(f"[full-probe] Loaded {repo_id} in {load_s:.1f}s", flush=True)

    # Locate layers & determine weight prefix from index.json
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        layers = model.model.language_model.layers
        prefix = "model.language_model.layers"
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
        prefix = "model.layers"
    elif hasattr(model, "backbone") and hasattr(model.backbone, "layers"):
        layers = model.backbone.layers
        prefix = "backbone.layers"
    else:
        raise RuntimeError(f"Unknown layer container on {type(model)}")

    num_layers = len(layers)
    # Auto-detect exact weight prefix from safetensors index (handles Qwen3.6 VL/text wrapper vs Nemotron)
    from huggingface_hub import hf_hub_download

    index_path = hf_hub_download(repo_id, "model.safetensors.index.json")
    wm = json.loads(Path(index_path).read_text())["weight_map"]
    for k in wm:
        if k.startswith("mtp.") or "visual" in k:
            continue
        for suffix in (".0.mlp.gate.weight", ".0.mixer.gate.weight", ".1.mlp.gate.weight", ".1.mixer.gate.weight"):
            if k.endswith(suffix):
                prefix = k[: -len(suffix)]
                break
    print(f"[full-probe] Detected safetensors prefix: {prefix}", flush=True)

    want_names: list[str] = []
    for i in range(num_layers):
        want_names.extend([
            f"{prefix}.{i}.mlp.gate.weight",
            f"{prefix}.{i}.mixer.gate.weight",
            f"{prefix}.{i}.post_attention_layernorm.weight",
            f"{prefix}.{i}.norm.weight",
            f"{prefix}.{i}.mlp.shared_expert_gate.weight",
        ])

    raw_weights = load_tensors_from_hf_cache(repo_id, want_names)
    router_weights: dict[int, torch.Tensor] = {}
    norm_weights: dict[int, torch.Tensor] = {}
    sg_weights: dict[int, torch.Tensor] = {}

    for i in range(num_layers):
        for k in (f"{prefix}.{i}.mlp.gate.weight", f"{prefix}.{i}.mixer.gate.weight"):
            if k in raw_weights:
                router_weights[i] = raw_weights[k]
                break
        for k in (f"{prefix}.{i}.post_attention_layernorm.weight", f"{prefix}.{i}.norm.weight"):
            if k in raw_weights:
                norm_weights[i] = raw_weights[k]
                break
        k_sg = f"{prefix}.{i}.mlp.shared_expert_gate.weight"
        if k_sg in raw_weights:
            sg_weights[i] = raw_weights[k_sg]

    moe_layers = sorted(router_weights.keys())
    num_experts = router_weights[moe_layers[0]].shape[0]
    cfg = getattr(model.config, "text_config", model.config)
    top_k = int(getattr(cfg, "num_experts_per_tok", 8))
    print(f"[full-probe] {repo_id}: {len(moe_layers)}/{num_layers} MoE layers loaded from safetensors, E={num_experts}, top_k={top_k}", flush=True)

    prompts = [
        "Implement a lock-free ring buffer in C++20 with acquire-release memory ordering and explain false sharing.",
        "Derive the exact KV-cache memory footprint per token for Grouped-Query Attention vs Multi-Head Latent Attention.",
        "Debug a distributed NCCL all-to-all timeout on 8xH100 NVLink during expert-parallel MoE inference.",
    ]
    recall_ks = [top_k, top_k + 4, top_k + 8, top_k + 16]
    hits_l1 = {m: {k: 0 for k in recall_ks} for m in ("h_mid_proj", "norm_h_mid_proj", "norm_shared_boosted_proj")}
    total_l1 = 0
    zipf_counts: dict[int, Counter[int]] = {i: Counter() for i in moe_layers}

    for prompt in prompts:
        enc = tok(prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to("cuda:0")
        h_mid_cap: dict[int, torch.Tensor] = {}
        h_mlp_in_cap: dict[int, torch.Tensor] = {}
        se_out_cap: dict[int, torch.Tensor] = {}
        hooks = []

        for i in moe_layers:
            layer = layers[i]
            pn = getattr(layer, "post_attention_layernorm", None) or getattr(layer, "norm", None)
            if pn is not None:
                def make_pn(idx, ms=h_mid_cap, ins=h_mlp_in_cap):
                    def _h(_m, args, out):
                        x = args[0] if isinstance(args, tuple) else args
                        ms[idx] = x.detach().float().cpu().reshape(-1, x.shape[-1])
                        ins[idx] = out.detach().float().cpu().reshape(-1, out.shape[-1])
                    return _h
                hooks.append(pn.register_forward_hook(make_pn(i)))

            mlp = getattr(layer, "mlp", None) or getattr(layer, "mixer", None)
            se = getattr(mlp, "shared_expert", None) or getattr(mlp, "shared_experts", None) if mlp is not None else None
            if se is not None:
                def make_se(idx, ss=se_out_cap):
                    def _h(_m, _args, out):
                        y = out[0] if isinstance(out, tuple) else out
                        ss[idx] = y.detach().float().cpu().reshape(-1, y.shape[-1])
                    return _h
                hooks.append(se.register_forward_hook(make_se(i)))

        with torch.no_grad():
            _ = model(input_ids=input_ids, use_cache=False)
        for h in hooks:
            h.remove()

        gt_topk: dict[int, torch.Tensor] = {}
        for i in moe_layers:
            if i not in h_mlp_in_cap:
                continue
            gt_topk[i] = torch.topk(h_mlp_in_cap[i] @ router_weights[i].T, k=top_k, dim=-1).indices
            for row in gt_topk[i].tolist():
                zipf_counts[i].update(row)

        def _norm(x: torch.Tensor, target_l: int) -> torch.Tensor:
            xn = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            w = norm_weights.get(target_l)
            if w is not None:
                xn = xn * (1.0 + w) if w.mean().item() < 0.5 else xn * w
            return xn

        def _hits(logits: torch.Tensor, truth: torch.Tensor) -> dict[int, int]:
            pt = torch.topk(logits, k=max(recall_ks), dim=-1).indices
            return {k: int((truth.unsqueeze(-1) == pt[:, :k].unsqueeze(-2)).any(dim=-1).sum().item()) for k in recall_ks}

        for p in range(len(moe_layers) - 1):
            l, ln = moe_layers[p], moe_layers[p + 1]
            if l not in h_mid_cap or ln not in gt_topk:
                continue
            truth = gt_topk[ln]
            W_next = router_weights[ln]
            total_l1 += truth.numel()
            hm = h_mid_cap[l]
            for k, v in _hits(hm @ W_next.T, truth).items():
                hits_l1["h_mid_proj"][k] += v
            for k, v in _hits(_norm(hm, ln) @ W_next.T, truth).items():
                hits_l1["norm_h_mid_proj"][k] += v
            hm_sb = hm
            if l in se_out_cap:
                se_y = se_out_cap[l]
                if l in sg_weights and l in h_mlp_in_cap:
                    se_y = se_y * torch.sigmoid(h_mlp_in_cap[l] @ sg_weights[l].T)
                hm_sb = hm + se_y
            for k, v in _hits(_norm(hm_sb, ln) @ W_next.T, truth).items():
                hits_l1["norm_shared_boosted_proj"][k] += v

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "repo_id": repo_id,
        "num_layers": num_layers,
        "moe_layers_evaluated": len(moe_layers),
        "num_experts": num_experts,
        "top_k": top_k,
        "lookahead_l_plus_1": {
            m: {f"recall@{k}": round(hits_l1[m][k] / max(1, total_l1), 4) for k in recall_ks}
            for m in hits_l1
        },
    }


def main():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    res = {
        "qwen36_all_40_layers": probe_all_layers("Qwen/Qwen3.6-35B-A3B-FP8", max_gpu_gib="14GiB"),
    }
    Path("/content/day2_full_40L_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
