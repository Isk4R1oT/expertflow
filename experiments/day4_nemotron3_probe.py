#!/usr/bin/env python3
"""Full-depth Zero-Training Lookahead probe on nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8 (52L Mamba-2 + 128E)."""
from __future__ import annotations

import gc
import json
from pathlib import Path

import torch

from day2_full_40L_and_nemotron import probe_all_layers


def main() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    res = {
        "nemotron3_nano_all_layers": probe_all_layers(
            "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8",
            max_gpu_gib="14GiB",
        ),
    }
    Path("/content/day4_nemotron3_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
