#!/usr/bin/env python3
"""Cross-architecture Zero-Training Lookahead validation across DeepSeek-V3/Moonlight-16B & OpenAI GPT-OSS-20B."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch


def probe_generic_moe(repo_id: str, max_gpu_gib: str = "18GiB") -> dict:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[cross-arch] Loading {repo_id} ...", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        device_map="auto",
        max_memory={0: max_gpu_gib, "cpu": "44GiB"},
        offload_folder="/content/offload_cross",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    print(f"[cross-arch] Loaded {repo_id} in {time.perf_counter() - t0:.1f}s", flush=True)

    layers = model.model.layers
    num_layers = len(layers)

    index_path = hf_hub_download(repo_id, "model.safetensors.index.json")
    wm: dict[str, str] = json.loads(Path(index_path).read_text())["weight_map"]

    # Map each layer i -> router key and post_attention_layernorm key
    router_keys: dict[int, str] = {}
    norm_keys: dict[int, str] = {}
    for k in wm:
        for i in range(num_layers):
            token = f".layers.{i}."
            if token not in k:
                continue
            if k.endswith(".mlp.gate.weight") or k.endswith(".mlp.router.weight"):
                router_keys[i] = k
            elif k.endswith(".post_attention_layernorm.weight"):
                norm_keys[i] = k

    # Load router + norm tensors directly from safetensors
    by_shard: dict[str, list[str]] = {}
    for k in list(router_keys.values()) + list(norm_keys.values()):
        by_shard.setdefault(wm[k], []).append(k)
    loaded: dict[str, torch.Tensor] = {}
    for shard, names in by_shard.items():
        sp = hf_hub_download(repo_id, shard)
        with safe_open(sp, framework="pt", device="cpu") as f:
            for name in names:
                loaded[name] = f.get_tensor(name).float()

    moe_layers = sorted(router_keys.keys())
    router_w = {i: loaded[router_keys[i]] for i in moe_layers}
    norm_w = {i: loaded[norm_keys[i]] for i in norm_keys}
    num_experts = int(router_w[moe_layers[0]].shape[0])
    cfg = model.config
    top_k = int(getattr(cfg, "num_experts_per_tok", getattr(cfg, "top_k", 6)))
    print(f"[cross-arch] {repo_id}: {len(moe_layers)}/{num_layers} MoE layers, E={num_experts}, top_k={top_k}", flush=True)

    prompts = [
        "Implement a lock-free ring buffer in C++20 with acquire-release memory ordering and explain false sharing.",
        "Derive the exact KV-cache memory footprint per token for Grouped-Query Attention vs Multi-Head Latent Attention.",
        "Debug a distributed NCCL all-to-all timeout on 8xH100 NVLink during expert-parallel MoE inference.",
    ]
    recall_ks = sorted({k for k in (top_k, top_k + 4, top_k + 8, min(num_experts, top_k * 2), min(num_experts, top_k * 3)) if k <= num_experts})
    hits_l1 = {m: {k: 0 for k in recall_ks} for m in ("h_mid_proj", "norm_h_mid_proj")}
    total_l1 = 0

    for prompt in prompts:
        enc = tok(prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to("cuda:0")
        h_mid_cap: dict[int, torch.Tensor] = {}
        h_mlp_in_cap: dict[int, torch.Tensor] = {}
        hooks = []

        for i in moe_layers:
            pn = getattr(layers[i], "post_attention_layernorm", None)
            if pn is not None:
                def make_pn(idx, ms=h_mid_cap, ins=h_mlp_in_cap):
                    def _h(_m, args, out):
                        x = args[0] if isinstance(args, tuple) else args
                        ms[idx] = x.detach().float().cpu().reshape(-1, x.shape[-1])
                        ins[idx] = out.detach().float().cpu().reshape(-1, out.shape[-1])
                    return _h
                hooks.append(pn.register_forward_hook(make_pn(i)))

        with torch.no_grad():
            _ = model(input_ids=input_ids, use_cache=False)
        for h in hooks:
            h.remove()

        gt_topk = {
            i: torch.topk(h_mlp_in_cap[i] @ router_w[i].T, k=top_k, dim=-1).indices
            for i in moe_layers
            if i in h_mlp_in_cap
        }

        def _norm(x: torch.Tensor, target_l: int) -> torch.Tensor:
            xn = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            w = norm_w.get(target_l)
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
            W_next = router_w[ln]
            total_l1 += truth.numel()
            hm = h_mid_cap[l]
            for k, v in _hits(hm @ W_next.T, truth).items():
                hits_l1["h_mid_proj"][k] += v
            for k, v in _hits(_norm(hm, ln) @ W_next.T, truth).items():
                hits_l1["norm_h_mid_proj"][k] += v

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


def main() -> None:
    out = {}
    for key, repo in [
        ("moonlight_16b_deepseekv3_mla", "moonshotai/Moonlight-16B-A3B-Instruct"),
        ("openai_gpt_oss_20b", "openai/gpt-oss-20b"),
    ]:
        try:
            out[key] = probe_generic_moe(repo, max_gpu_gib="16GiB")
        except Exception as exc:
            out[key] = {"error": f"{type(exc).__name__}: {exc}"}
    Path("/content/day4_cross_arch_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
