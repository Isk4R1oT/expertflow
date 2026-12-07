#!/usr/bin/env python3
"""Live side-by-side lossless verification on Qwen/Qwen3.6-35B-A3B-FP8 (1x NVIDIA L4 22 GiB)."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/content/expertflow/src")
from expertflow.hf_engine import generate_with_expertflow  # noqa: E402

REPO_ID = "Qwen/Qwen3.6-35B-A3B-FP8"
PROMPT = "Explain in 3 concise technical bullet points why PagedAttention eliminates KV-cache fragmentation:"
MAX_NEW_TOKENS = 16


@torch.no_grad()
def run_hf_baseline() -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(REPO_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        REPO_ID,
        device_map="auto",
        max_memory={0: "14GiB", "cpu": "44GiB"},
        offload_folder="/content/offload_base",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    load_s = time.perf_counter() - t_load0

    enc = tok(PROMPT, return_tensors="pt").to("cuda:0")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=enc["input_ids"], use_cache=True)
    next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    past_kv = out.past_key_values
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0

    generated = [int(next_tok.item())]
    torch.cuda.synchronize()
    t_dec0 = time.perf_counter()
    for _ in range(MAX_NEW_TOKENS - 1):
        out = model(input_ids=next_tok, past_key_values=past_kv, use_cache=True)
        past_kv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        tok_id = int(next_tok.item())
        generated.append(tok_id)
        if tok.eos_token_id is not None and tok_id == tok.eos_token_id:
            break
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - t_dec0
    text = tok.decode(generated, skip_special_tokens=True)

    del model, past_kv
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "load_s": round(load_s, 2),
        "generated_tokens": len(generated),
        "generated_ids": generated,
        "generated_text": text,
        "prefill_s": round(prefill_s, 3),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(len(generated) / max(1e-6, decode_s), 3),
    }


def main() -> None:
    out_path = Path("/content/day5_live_qwen36_results.json")
    ef = generate_with_expertflow(
        repo_id=REPO_ID,
        prompt=PROMPT,
        max_new_tokens=MAX_NEW_TOKENS,
        vram_cache_gib=11.0,
        device="cuda",
    )
    print(f"[verify] ExpertFlow: {ef['decode_tok_s']} tok/s | hit={ef['vram_hit_rate_pct']}% | pcie={ef['pcie_mib_per_tok']} MiB/tok", flush=True)
    out_path.write_text(json.dumps({"expertflow": ef}, indent=2, ensure_ascii=False), encoding="utf-8")

    gc.collect()
    torch.cuda.empty_cache()

    base = run_hf_baseline()
    print(f"[verify] HF Baseline: {base['decode_tok_s']} tok/s", flush=True)

    n = min(len(ef["generated_ids"]), len(base["generated_ids"]))
    exact = sum(1 for a, b in zip(ef["generated_ids"][:n], base["generated_ids"][:n]) if a == b)
    res = {
        "gpu": torch.cuda.get_device_name(0),
        "repo_id": REPO_ID,
        "prompt": PROMPT,
        "expertflow": ef,
        "hf_device_map_auto_baseline": base,
        "comparison": {
            "exact_greedy_token_matches": f"{exact}/{n}",
            "exact_match_pct": round(100.0 * exact / max(1, n), 2),
            "decode_speedup_vs_hf_auto": round(ef["decode_tok_s"] / max(1e-6, base["decode_tok_s"]), 2),
        },
    }
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
