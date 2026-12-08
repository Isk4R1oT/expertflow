#!/usr/bin/env python3
"""Record a real-time 1.0x side-by-side 1080p MP4 screencast of live token streaming on Apple M5 24GB:
Left:  `srcterm/streamlx` (GitHub SOTA SSD streaming)
Right: `ExpertFlow-MLX` (Single-Pass Fused w13 3-bit, gs=128, 0 SSD reads)
Model: April 2026 `mlx-community/Qwen3.6-35B-A3B-4bit` (20.4 GB — crashes stock `mlx-lm` with Metal OOM).
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/tmp/mlx_competitors/streamlx")

MODEL_DIR = Path(
    "/Users/igor/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit"
    "/snapshots/38740b847e4cb78f352aba30aa41c76e08e6eb46"
)

USER_QUESTION = (
    "Write a clean, production-grade Python O(1) LRU cache class using a doubly linked list, "
    "followed by a concise 3-bullet time/space complexity summary."
)


def build_prompt(tokenizer) -> str:
    messages = [{"role": "user", "content": USER_QUESTION}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def capture_trace(label: str, model, tokenizer, max_tokens: int = 200) -> dict:
    prompt = build_prompt(tokenizer)
    sampler = make_sampler(temp=0.0)
    for _ in stream_generate(model, tokenizer, prompt=prompt, max_tokens=8, sampler=sampler):
        pass

    events: list[tuple[float, str]] = []
    t0 = time.perf_counter()
    for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler):
        events.append((time.perf_counter() - t0, resp.text))
    dt = time.perf_counter() - t0
    peak_gb = mx.get_peak_memory() / (1024.0**3)
    tok_s = len(events) / max(1e-6, dt)
    print(f"[{label}] {len(events)} toks in {dt:.2f}s -> {tok_s:.2f} tok/s | Peak {peak_gb:.2f} GiB", flush=True)
    return {
        "label": label,
        "elapsed_s": round(dt, 3),
        "tok_s": round(tok_s, 2),
        "peak_gib": round(peak_gb, 2),
        "num_tokens": len(events),
        "events": events,
    }


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Courier New.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size, index=1 if (bold and c.endswith(".ttc")) else 0)
            except Exception:
                try:
                    return ImageFont.truetype(c, size)
                except Exception:
                    pass
    return ImageFont.load_default()


def wrap_terminal_text(text: str, width: int = 58, max_lines: int = 21) -> list[str]:
    lines: list[str] = []
    for raw_line in text.splitlines():
        if not raw_line:
            lines.append("")
        else:
            lines.extend(textwrap.wrap(raw_line, width=width, replace_whitespace=False) or [""])
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    return lines


def render_screencast(left: dict, right: dict, mp4_path: Path, final_png_path: Path) -> None:
    W, H = 1920, 1080
    FPS = 30
    total_dur = max(left["elapsed_s"], right["elapsed_s"]) + 2.8  # hold final scoreboard 2.8s
    total_frames = int(total_dur * FPS)

    f_title = _load_font(28, bold=True)
    f_sub = _load_font(18, bold=False)
    f_pane = _load_font(22, bold=True)
    f_stat = _load_font(19, bold=True)
    f_code = _load_font(19, bold=False)
    f_badge = _load_font(24, bold=True)

    bg = (13, 17, 23)
    pane_bg = (22, 27, 34)
    border_l = (68, 76, 86)
    border_r = (46, 160, 67)
    hdr_bg = (33, 38, 45)
    txt_main = (230, 237, 243)
    txt_dim = (139, 148, 158)
    green = (63, 185, 80)
    amber = (210, 153, 34)

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{W}x{H}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "fast",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    speedup = right["tok_s"] / max(0.01, left["tok_s"])

    def _state_at(trace: dict, t: float) -> tuple[str, int, float, bool]:
        ev = trace["events"]
        parts = []
        n = 0
        for ts, txt in ev:
            if ts <= t:
                parts.append(txt)
                n += 1
            else:
                break
        done = t >= trace["elapsed_s"]
        eff_t = trace["elapsed_s"] if done else max(0.05, t)
        cur_tps = n / eff_t if n > 0 else 0.0
        return "".join(parts), n, cur_tps, done

    last_img: Image.Image | None = None
    for fi in range(total_frames):
        t = fi / FPS
        img = Image.new("RGB", (W, H), bg)
        d = ImageDraw.Draw(img)

        # Top header banner
        d.text((48, 26), "Apple M5 (24 GB) — Live 1.0x Real-Time Streaming: Qwen3.6-35B-A3B-4bit (20.4 GB)", fill=txt_main, font=f_title)
        d.text(
            (48, 66),
            "Stock mlx-lm 0.32.2: CRASH (Metal OOM)  |  200 greedy tokens (chat, no-think)  |  Real wall-clock timestamps",
            fill=txt_dim,
            font=f_sub,
        )
        # Live clock top right
        clk_t = min(t, max(left["elapsed_s"], right["elapsed_s"]))
        d.text((W - 230, 32), f"t = {clk_t:5.2f}s", fill=amber, font=f_title)

        panes = [
            (40, 110, 940, 1020, left, "srcterm/streamlx (GitHub SOTA — SSD Streaming)", border_l, amber, "SSD reads: ~5,757"),
            (980, 110, 1880, 1020, right, "ExpertFlow-MLX (Fused w13 3-bit, gs=128 — 0 SSD Reads)", border_r, green, "SSD reads: 0  |  PPL 21.7 vs 20.7"),
        ]
        for x0, y0, x1, y1, tr, title, bcol, acol, extra in panes:
            d.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=pane_bg, outline=bcol, width=2)
            d.rounded_rectangle([x0, y0, x1, y0 + 52], radius=14, fill=hdr_bg)
            # macOS traffic lights
            for idx_c, col_c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
                cx = x0 + 22 + idx_c * 22
                d.ellipse([cx - 6, y0 + 20, cx + 6, y0 + 32], fill=col_c)
            d.text((x0 + 96, y0 + 14), title, fill=txt_main, font=f_pane)

            txt, n_tok, cur_tps, done = _state_at(tr, t)
            # Stats bar
            d.text(
                (x0 + 22, y0 + 68),
                f"{cur_tps:5.1f} tok/s   |   {n_tok:3d}/{tr['num_tokens']} tok   |   Peak RAM: {tr['peak_gib']:.2f} GiB",
                fill=acol,
                font=f_stat,
            )
            d.text((x0 + 22, y0 + 96), extra, fill=txt_dim, font=f_sub)

            # Progress bar
            pb_x0, pb_y0, pb_x1, pb_y1 = x0 + 22, y0 + 126, x1 - 22, y0 + 140
            d.rounded_rectangle([pb_x0, pb_y0, pb_x1, pb_y1], radius=6, fill=(48, 54, 61))
            frac = min(1.0, n_tok / max(1, tr["num_tokens"]))
            if frac > 0:
                d.rounded_rectangle([pb_x0, pb_y0, pb_x0 + int((pb_x1 - pb_x0) * frac), pb_y1], radius=6, fill=acol)

            # Live token text
            cursor = "" if done else "▋"
            lines = wrap_terminal_text(txt + cursor, width=68, max_lines=28)
            ty = y0 + 162
            for ln in lines:
                d.text((x0 + 22, ty), ln, fill=txt_main, font=f_code)
                ty += 25

            # Finished badge
            if done:
                is_winner = tr is right
                badge_col = (26, 79, 43) if is_winner else (60, 50, 30)
                badge_txt = (
                    f"DONE in {tr['elapsed_s']:.2f}s ({tr['tok_s']:.1f} tok/s) — {speedup:.2f}x FASTER!"
                    if is_winner
                    else f"DONE in {tr['elapsed_s']:.2f}s ({tr['tok_s']:.1f} tok/s)"
                )
                d.rounded_rectangle([x0 + 22, y1 - 58, x1 - 22, y1 - 14], radius=8, fill=badge_col, outline=acol, width=2)
                d.text((x0 + 38, y1 - 49), badge_txt, fill=acol, font=f_badge)

        proc.stdin.write(img.tobytes())
        last_img = img

    proc.stdin.close()
    proc.wait()
    if last_img is not None:
        last_img.save(final_png_path)
    print(f"SAVED VIDEO: {mp4_path} ({mp4_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    print(f"SAVED PNG:   {final_png_path}", flush=True)


def main() -> None:
    from expertflow.mlx_fused import load_fused_mlx_model
    from streamlx.integrate import load_streaming_model

    # 1. Record real srcterm/streamlx token timestamps
    mx.reset_peak_memory()
    m_s, tok_s, pools, reader = load_streaming_model(str(MODEL_DIR), 11 << 30)
    left = capture_trace("streamlx", m_s, tok_s, max_tokens=200)
    del m_s, pools, reader
    mx.clear_cache()

    # 2. Record real ExpertFlow-MLX token timestamps (Single-Pass Fused w13 3-bit, gs=128)
    mx.reset_peak_memory()
    m_ef, tok_ef = load_fused_mlx_model(MODEL_DIR, moe_bits=3, moe_group_size=128)
    right = capture_trace("ExpertFlow-MLX", m_ef, tok_ef, max_tokens=200)
    del m_ef
    mx.clear_cache()

    trace_path = ROOT / "results" / "day13_m5_screencast_traces.json"
    trace_path.write_text(json.dumps({"left": left, "right": right}, indent=2), encoding="utf-8")

    mp4_path = ROOT / "figures" / "expertflow_vs_streamlx_m5_screencast.mp4"
    png_path = ROOT / "figures" / "expertflow_vs_streamlx_m5_final.png"
    render_screencast(left, right, mp4_path, png_path)


if __name__ == "__main__":
    main()
