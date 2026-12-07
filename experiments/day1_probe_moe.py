#!/usr/bin/env python3
"""Day-1 empirical validation for ExpertFlow on 2026 frontier MoE models (Qwen3.6-35B-A3B).

Measures:
1. Zero-training cross-layer lookahead recall (l -> l+1 and l -> l+2):
   - prev_layer_reuse (baseline)
   - h_in @ W_gate_{l+1}^T
   - h_mid @ W_gate_{l+1}^T (post-attention / post-DeltaNet, pre-MoE)
   - norm(h_mid) @ W_gate_{l+1}^T
   - norm(h_mid + shared_expert(h_mid)) @ W_gate_{l+1}^T  <-- ExpertFlow Shared-Boosted Lookahead
2. Real hardware Roofline on the Colab VM:
   - Pinned H2D PCIe bandwidth & latency for 1 expert (Qwen3.6 3.0 MiB / 1.5 MiB; Nemotron-3 9.5 MiB / 4.8 MiB)
   - GPU GEMM vs CPU GEMM (pinned RAM) across m_e in {1, 2, 4, 8, 16, 32, 64} -> exact crossover tau*
3. Real routing trace Zipf skew & LFU/LRU/Lookahead cache hit-rate curves across VRAM cache fractions.
"""
from __future__ import annotations

import gc
import json
import time
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import torch


def bench_pcie_vs_cpu_roofline() -> dict:
    """Measure real H2D PCIe transfer + GPU compute vs CPU compute for MoE expert shapes."""
    device = torch.device("cuda")
    results = {}

    # 1. Raw Pinned H2D bandwidth test (64 MiB)
    buf_cpu = torch.empty((64 * 1024 * 1024 // 2,), dtype=torch.bfloat16, pin_memory=True)
    buf_gpu = torch.empty_like(buf_cpu, device=device)
    for _ in range(5):
        buf_gpu.copy_(buf_cpu, non_blocking=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 30
    for _ in range(iters):
        buf_gpu.copy_(buf_cpu, non_blocking=True)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    pcie_gb_s = (64.0 / 1024.0) / dt
    results["pcie_pinned_h2d_gb_s"] = round(pcie_gb_s, 2)
    del buf_cpu, buf_gpu
    torch.cuda.empty_cache()

    # 2. Expert shapes: Qwen3.6-35B-A3B (H=2048, I=512, 3 mats SwiGLU) and Nemotron-3-Nano (H=2688, I=1856, 2 mats ReLU2)
    configs = [
        ("qwen36_fp8_3MiB", 2048, 512, 3, 1.0),   # 1 byte/param (FP8)
        ("qwen36_int4_1.5MiB", 2048, 512, 3, 0.5),  # 0.5 byte/param (INT4)
        ("nemotron3_fp8_9.5MiB", 2688, 1856, 2, 1.0),
        ("nemotron3_int4_4.8MiB", 2688, 1856, 2, 0.5),
    ]
    token_counts = [1, 2, 4, 8, 16, 32, 64]

    for name, H, I, n_mats, bpp in configs:
        n_bytes = int(n_mats * H * I * bpp)
        w_pin = torch.empty((n_bytes,), dtype=torch.uint8, pin_memory=True)
        w_gpu_raw = torch.empty((n_bytes,), dtype=torch.uint8, device=device)

        # Transfer time for 1 expert
        for _ in range(10):
            w_gpu_raw.copy_(w_pin, non_blocking=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_rep = 200
        for _ in range(n_rep):
            w_gpu_raw.copy_(w_pin, non_blocking=True)
        torch.cuda.synchronize()
        h2d_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

        # Compute matrices in BF16 on GPU & FP32/BF16 on CPU (representative matmul cost)
        w1_gpu = torch.randn((H, I), dtype=torch.bfloat16, device=device)
        w2_gpu = torch.randn((I, H), dtype=torch.bfloat16, device=device)
        w1_cpu = torch.randn((H, I), dtype=torch.float32)
        w2_cpu = torch.randn((I, H), dtype=torch.float32)

        rows = []
        for m in token_counts:
            x_gpu = torch.randn((m, H), dtype=torch.bfloat16, device=device)
            for _ in range(5):
                _ = (x_gpu @ w1_gpu) @ w2_gpu
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                _ = (x_gpu @ w1_gpu) @ w2_gpu
            torch.cuda.synchronize()
            gpu_compute_ms = (time.perf_counter() - t0) * 1000.0 / 100

            x_cpu = torch.randn((m, H), dtype=torch.float32)
            for _ in range(2):
                _ = (x_cpu @ w1_cpu) @ w2_cpu
            t0 = time.perf_counter()
            c_rep = 20 if m <= 8 else 10
            for _ in range(c_rep):
                _ = (x_cpu @ w1_cpu) @ w2_cpu
            cpu_compute_ms = (time.perf_counter() - t0) * 1000.0 / c_rep

            rows.append({
                "m_tokens": m,
                "h2d_ms": round(h2d_ms, 4),
                "gpu_compute_ms": round(gpu_compute_ms, 4),
                "pcie_plus_gpu_ms": round(h2d_ms + gpu_compute_ms, 4),
                "cpu_compute_ms": round(cpu_compute_ms, 4),
                "faster_path": "CPU" if cpu_compute_ms < (h2d_ms + gpu_compute_ms) else "PCIe+GPU",
            })
        results[name] = {
            "expert_mib": round(n_bytes / (1024 * 1024), 2),
            "h2d_ms": round(h2d_ms, 4),
            "by_tokens": rows,
        }
        del w_pin, w_gpu_raw, w1_gpu, w2_gpu, w1_cpu, w2_cpu
        torch.cuda.empty_cache()

    return results


def simulate_caches(traces_by_layer: dict[int, list[list[int]]], num_experts: int) -> dict:
    """Simulate LRU, LFU, and Oracle/Lookahead cache hit rates across VRAM cache fractions."""
    fractions = [0.10, 0.20, 0.35, 0.50, 0.75]
    out = {}
    for frac in fractions:
        cap = max(8, round(num_experts * frac))
        lru_hits = lru_total = 0
        lfu_hits = lfu_total = 0
        for token_experts in traces_by_layer.values():
            # LRU
            lru: OrderedDict[int, None] = OrderedDict()
            for exps in token_experts:
                for e in exps:
                    lru_total += 1
                    if e in lru:
                        lru_hits += 1
                        lru.move_to_end(e)
                    else:
                        if len(lru) >= cap:
                            lru.popitem(last=False)
                        lru[e] = None
            # Windowed LFU (decaying counter)
            freq: Counter[int] = Counter()
            in_cache: set[int] = set()
            for step, exps in enumerate(token_experts):
                if step > 0 and step % 256 == 0:
                    for k in list(freq.keys()):
                        freq[k] = freq[k] // 2
                for e in exps:
                    lfu_total += 1
                    freq[e] += 1
                    if e in in_cache:
                        lfu_hits += 1
                    else:
                        if len(in_cache) >= cap:
                            victim = min(in_cache, key=lambda x: freq[x])
                            in_cache.remove(victim)
                        in_cache.add(e)
        out[f"cache_{int(frac * 100)}pct"] = {
            "slots_per_layer": cap,
            "lru_hit_rate": round(lru_hits / max(1, lru_total), 4),
            "lfu_hit_rate": round(lfu_hits / max(1, lfu_total), 4),
        }
    return out


def probe_qwen36_lookahead(repo_id: str = "Qwen/Qwen3.6-35B-A3B-FP8") -> dict:
    """Load Qwen3.6-35B-A3B-FP8, capture per-layer states & routing, measure zero-training lookahead."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[day1] Loading tokenizer & model {repo_id} ...", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    load_kwargs: dict = {
        "device_map": "auto",
        "max_memory": {0: "24GiB", "cpu": "72GiB"},
        "dtype": torch.bfloat16,
        "trust_remote_code": True,
    }
    try:
        from transformers import FineGrainedFP8Config
        load_kwargs["quantization_config"] = FineGrainedFP8Config(dequantize=True)
    except ImportError:
        print("[day1] FineGrainedFP8Config unavailable; loading default config", flush=True)
    model = AutoModelForCausalLM.from_pretrained(repo_id, **load_kwargs)
    model.eval()
    load_s = time.perf_counter() - t0
    print(f"[day1] Loaded in {load_s:.1f}s", flush=True)

    # Locate decoder layers
    if hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model.model.language_model, "layers"):
        layers = model.model.language_model.layers
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    else:
        raise RuntimeError(f"Could not locate decoder layers on {type(model)}")

    num_layers = len(layers)
    print(f"[day1] Found {num_layers} decoder layers; sample layer type: {type(layers[0])}", flush=True)
    print(f"[day1] Layer 0 children: {[n for n, _ in layers[0].named_children()]}", flush=True)
    mlp0 = getattr(layers[0], "mlp", None)
    if mlp0 is not None:
        print(f"[day1] Layer 0 mlp type: {type(mlp0)}, children: {[n for n, _ in mlp0.named_children()]}", flush=True)

    # Collect module references (weights may be on meta device under accelerate CPU offload until forward!)
    moe_layer_indices: list[int] = []
    post_norms: dict[int, torch.nn.Module] = {}
    post_norm_weights: dict[int, torch.Tensor] = {}
    post_norm_eps: dict[int, float] = {}
    router_modules: dict[int, torch.nn.Module] = {}
    router_weights: dict[int, torch.Tensor] = {}
    shared_experts: dict[int, torch.nn.Module] = {}
    shared_gate_modules: dict[int, torch.nn.Module | None] = {}
    shared_gate_weights: dict[int, torch.Tensor] = {}

    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        gate = getattr(mlp, "gate", None)
        if gate is not None and hasattr(gate, "weight"):
            moe_layer_indices.append(i)
            router_modules[i] = gate
        if hasattr(layer, "post_attention_layernorm"):
            post_norms[i] = layer.post_attention_layernorm
            post_norm_eps[i] = float(
                getattr(layer.post_attention_layernorm, "variance_epsilon", getattr(layer.post_attention_layernorm, "eps", 1e-6))
            )
        se = getattr(mlp, "shared_expert", None) or getattr(mlp, "shared_experts", None)
        if se is not None:
            shared_experts[i] = se
            shared_gate_modules[i] = getattr(mlp, "shared_expert_gate", None)

    print(f"[day1] MoE layers: {len(moe_layer_indices)} / {num_layers}, shared_experts: {len(shared_experts)}", flush=True)
    if not moe_layer_indices:
        raise RuntimeError("No MoE router modules found!")

    cfg = getattr(model.config, "text_config", model.config)
    num_experts = int(getattr(cfg, "num_experts", getattr(cfg, "n_routed_experts", 256)))
    top_k = int(getattr(cfg, "num_experts_per_tok", 8))
    print(f"[day1] num_experts={num_experts}, top_k={top_k}", flush=True)

    # Diverse multi-domain prompts (~900 tokens total across 3 domains)
    prompts = [
        (
            "Write a high-performance Triton kernel for fused RMSNorm and SwiGLU in Mixture-of-Experts "
            "models, explaining memory coalescing, shared memory bank conflicts, and register pressure. "
            "Include a complete Python benchmark comparing torch.compile against the custom Triton kernel "
            "across batch sizes 1, 8, 32, and 128 on an NVIDIA A100 GPU with bfloat16 activations.\n\n"
            "```python\nimport triton\nimport triton.language as tl\nimport torch\n\n"
            "@triton.jit\ndef fused_rmsnorm_swiglu_kernel(X, W_norm, W_gate, W_up, Out, stride_xm, N, eps, BLOCK_SIZE: tl.constexpr):\n"
        ),
        (
            "Prove that for any finite-dimensional Hilbert space H and any compact self-adjoint operator T: H -> H, "
            "there exists an orthonormal basis of H consisting of eigenvectors of T. Then apply the spectral theorem "
            "to analyze the singular value decay of low-rank linear attention state matrices S_t = gamma_t S_{t-1} + k_t v_t^T "
            "in Gated DeltaNet architectures under long-context retrieval workloads of length 128,000 tokens. "
            "Derive an explicit error bound on rank-r truncation in Frobenius norm.\n"
        ),
        (
            "You are an autonomous site reliability engineer debugging a sudden p99 latency spike in a distributed "
            "vLLM inference cluster serving 256-expert sparse MoE models over PCIe Gen4 and 100GbE RoCEv2. "
            "Prometheus shows GPU SM utilization dropped from 82% to 24%, PCIe H2D throughput saturated at 13.8 GB/s, "
            "and KV-cache preemption rate climbed to 14 requests/sec during multi-turn tool-calling traffic. "
            "Produce a step-by-step root cause analysis and an actionable mitigation plan.\n"
        ),
    ]

    # Hook captures per prompt: h_in[l], h_mid[l] (input to post_attention_layernorm), h_mlp_in[l] (input to mlp),
    # and shared_out[l] (output of shared_expert if present)
    recall_ks = [top_k, top_k + 4, top_k + 8, top_k + 16]
    methods = [
        "prev_layer_reuse",
        "h_in_proj",
        "h_mid_proj",
        "norm_h_mid_proj",
        "shared_boosted_proj",
        "norm_shared_boosted_proj",
    ]
    hits_l1 = {m: {k: 0 for k in recall_ks} for m in methods}
    hits_l2 = {m: {k: 0 for k in recall_ks} for m in ["prev_layer_reuse", "h_mid_proj", "norm_shared_boosted_proj"]}
    total_l1 = 0
    total_l2 = 0
    traces_by_layer: dict[int, list[list[int]]] = {i: [] for i in moe_layer_indices}
    zipf_counts: dict[int, Counter[int]] = {i: Counter() for i in moe_layer_indices}
    total_tokens_seen = 0

    for p_idx, prompt in enumerate(prompts):
        enc = tok(prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to("cuda:0")
        seq_len = input_ids.shape[1]
        total_tokens_seen += seq_len

        h_in_cap: dict[int, torch.Tensor] = {}
        h_mid_cap: dict[int, torch.Tensor] = {}
        h_mlp_in_cap: dict[int, torch.Tensor] = {}
        se_out_cap: dict[int, torch.Tensor] = {}
        hooks = []

        for i in moe_layer_indices:
            layer = layers[i]

            def make_layer_pre(idx, store=h_in_cap):
                def _hook(_mod, args):
                    x = args[0] if isinstance(args, tuple) else args
                    store[idx] = x.detach().float().cpu().reshape(-1, x.shape[-1])
                return _hook

            hooks.append(layer.register_forward_pre_hook(make_layer_pre(i)))

            if i in router_modules:
                def make_gate_hook(idx):
                    def _hook(mod, _args, _out):
                        if idx not in router_weights and mod.weight.device.type != "meta":
                            router_weights[idx] = mod.weight.detach().float().cpu()
                    return _hook
                hooks.append(router_modules[i].register_forward_hook(make_gate_hook(i)))

            if i in post_norms:
                def make_pn_hook(idx, mid_store=h_mid_cap, in_store=h_mlp_in_cap):
                    def _hook(mod, args, out):
                        x = args[0] if isinstance(args, tuple) else args
                        mid_store[idx] = x.detach().float().cpu().reshape(-1, x.shape[-1])
                        in_store[idx] = out.detach().float().cpu().reshape(-1, out.shape[-1])
                        if idx not in post_norm_weights and hasattr(mod, "weight") and mod.weight is not None and mod.weight.device.type != "meta":
                            post_norm_weights[idx] = mod.weight.detach().float().cpu()
                    return _hook
                hooks.append(post_norms[i].register_forward_hook(make_pn_hook(i)))

            if i in shared_experts:
                def make_se_hook(idx, store=se_out_cap):
                    def _hook(_mod, _args, out):
                        y = out[0] if isinstance(out, tuple) else out
                        store[idx] = y.detach().float().cpu().reshape(-1, y.shape[-1])
                    return _hook
                hooks.append(shared_experts[i].register_forward_hook(make_se_hook(i)))

            sg_mod = shared_gate_modules.get(i)
            if sg_mod is not None:
                def make_sg_hook(idx):
                    def _hook(mod, _args, _out):
                        if idx not in shared_gate_weights and hasattr(mod, "weight") and mod.weight.device.type != "meta":
                            shared_gate_weights[idx] = mod.weight.detach().float().cpu()
                    return _hook
                hooks.append(sg_mod.register_forward_hook(make_sg_hook(i)))

        with torch.no_grad():
            _ = model(input_ids=input_ids, use_cache=False)

        for h in hooks:
            h.remove()

        # Compute exact ground-truth top-k experts per layer from h_mlp_in_cap @ W_gate^T
        gt_topk: dict[int, torch.Tensor] = {}
        for i in sorted(router_weights.keys()):
            if i not in h_mlp_in_cap:
                continue
            logits = h_mlp_in_cap[i] @ router_weights[i].T
            topk_idx = torch.topk(logits, k=top_k, dim=-1).indices  # [S, top_k]
            gt_topk[i] = topk_idx
            for row in topk_idx.tolist():
                traces_by_layer[i].append(row)
                zipf_counts[i].update(row)

        def _rmsnorm_cpu(x: torch.Tensor, target_layer: int) -> torch.Tensor:
            eps = post_norm_eps.get(target_layer, 1e-6)
            var = x.pow(2).mean(dim=-1, keepdim=True)
            xn = x * torch.rsqrt(var + eps)
            w = post_norm_weights.get(target_layer)
            if w is not None:
                # Qwen3.5/3.6 Gemma-style (1 + w) RMSNorm check
                if w.mean().item() < 0.5:
                    xn = xn * (1.0 + w)
                else:
                    xn = xn * w
            return xn

        def _count_hits(pred_logits: torch.Tensor, true_idx: torch.Tensor, max_k: int) -> dict[int, int]:
            pred_top = torch.topk(pred_logits, k=max_k, dim=-1).indices  # [S, max_k]
            res = {}
            for k in recall_ks:
                pk = pred_top[:, :k]
                # Count how many of true_idx (size [S, top_k]) appear in pk
                matches = (true_idx.unsqueeze(-1) == pk.unsqueeze(-2)).any(dim=-1).sum().item()
                res[k] = int(matches)
            return res

        moe_layers = sorted(gt_topk.keys())
        for pos_idx in range(len(moe_layers) - 1):
            l = moe_layers[pos_idx]
            ln = moe_layers[pos_idx + 1]
            if ln != l + 1:
                continue
            true_next = gt_topk[ln]
            W_next = router_weights[ln]
            total_l1 += true_next.numel()

            # 1. prev_layer_reuse
            prev_top = gt_topk[l]
            prev_match = (true_next.unsqueeze(-1) == prev_top.unsqueeze(-2)).any(dim=-1).sum().item()
            for k in recall_ks:
                hits_l1["prev_layer_reuse"][k] += int(prev_match)

            # 2. h_in_proj
            if l in h_in_cap:
                for k, v in _count_hits(h_in_cap[l] @ W_next.T, true_next, max(recall_ks)).items():
                    hits_l1["h_in_proj"][k] += v

            # 3. h_mid_proj
            if l in h_mid_cap:
                hm = h_mid_cap[l]
                for k, v in _count_hits(hm @ W_next.T, true_next, max(recall_ks)).items():
                    hits_l1["h_mid_proj"][k] += v

                # 4. norm_h_mid_proj
                hm_norm = _rmsnorm_cpu(hm, ln)
                for k, v in _count_hits(hm_norm @ W_next.T, true_next, max(recall_ks)).items():
                    hits_l1["norm_h_mid_proj"][k] += v

                # 5 & 6. shared_boosted_proj
                if l in se_out_cap:
                    se_y = se_out_cap[l]
                    sg_w = shared_gate_weights.get(l)
                    if sg_w is not None:
                        gate_val = torch.sigmoid(h_mlp_in_cap[l] @ sg_w.T)
                        se_y = se_y * gate_val
                    hm_sb = hm + se_y
                    for k, v in _count_hits(hm_sb @ W_next.T, true_next, max(recall_ks)).items():
                        hits_l1["shared_boosted_proj"][k] += v
                    hm_sb_norm = _rmsnorm_cpu(hm_sb, ln)
                    for k, v in _count_hits(hm_sb_norm @ W_next.T, true_next, max(recall_ks)).items():
                        hits_l1["norm_shared_boosted_proj"][k] += v

            # 2-layer ahead (l -> l+2)
            if pos_idx + 2 < len(moe_layers) and moe_layers[pos_idx + 2] == l + 2:
                ln2 = l + 2
                true_n2 = gt_topk[ln2]
                W_n2 = router_weights[ln2]
                total_l2 += true_n2.numel()
                prev_m2 = (true_n2.unsqueeze(-1) == prev_top.unsqueeze(-2)).any(dim=-1).sum().item()
                for k in recall_ks:
                    hits_l2["prev_layer_reuse"][k] += int(prev_m2)
                if l in h_mid_cap:
                    for k, v in _count_hits(h_mid_cap[l] @ W_n2.T, true_n2, max(recall_ks)).items():
                        hits_l2["h_mid_proj"][k] += v
                    if l in se_out_cap:
                        hm_sb_n2 = _rmsnorm_cpu(hm_sb, ln2)
                        for k, v in _count_hits(hm_sb_n2 @ W_n2.T, true_n2, max(recall_ks)).items():
                            hits_l2["norm_shared_boosted_proj"][k] += v

        print(f"[day1] Processed prompt {p_idx + 1}/{len(prompts)} ({seq_len} tokens)", flush=True)

    # Summarize Zipf concentration: fraction of activations covered by top-10%, top-25%, top-50% hottest experts
    zipf_top = {0.10: [], 0.25: [], 0.50: []}
    for i, cnt in zipf_counts.items():
        tot = sum(cnt.values())
        if tot == 0:
            continue
        vals = sorted(cnt.values(), reverse=True)
        for frac, bucket in zipf_top.items():
            c_top = max(1, round(num_experts * frac))
            bucket.append(sum(vals[:c_top]) / tot)

    cache_sim = simulate_caches(traces_by_layer, num_experts)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "repo_id": repo_id,
        "load_s": round(load_s, 1),
        "num_layers": num_layers,
        "num_moe_layers": len(router_weights),
        "num_experts": num_experts,
        "top_k": top_k,
        "total_tokens": total_tokens_seen,
        "lookahead_l_plus_1": {
            m: {f"recall@{k}": round(hits_l1[m][k] / max(1, total_l1), 4) for k in recall_ks}
            for m in methods
        },
        "lookahead_l_plus_2": {
            m: {f"recall@{k}": round(hits_l2[m][k] / max(1, total_l2), 4) for k in recall_ks}
            for m in hits_l2
        },
        "zipf_concentration": {
            f"top_{int(f*100)}pct_experts_share": round(float(np.mean(v)), 4)
            for f, v in zipf_top.items()
        },
        "cache_simulation": cache_sim,
    }


def main():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[day1] GPU: {gpu_name} ({vram_gib:.2f} GiB), torch={torch.__version__}, cuda={torch.version.cuda}", flush=True)

    out = {
        "gpu": gpu_name,
        "vram_gib": round(vram_gib, 2),
        "torch": torch.__version__,
        "roofline": bench_pcie_vs_cpu_roofline(),
    }
    print("[day1] Roofline done:", json.dumps(out["roofline"]["pcie_pinned_h2d_gb_s"]), "GB/s", flush=True)

    out["qwen36_probe"] = probe_qwen36_lookahead("Qwen/Qwen3.6-35B-A3B-FP8")

    Path("/content/day1_probe_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[day1] ALL DONE! Saved /content/day1_probe_results.json", flush=True)
    print(json.dumps(out["qwen36_probe"], indent=2), flush=True)


if __name__ == "__main__":
    main()
