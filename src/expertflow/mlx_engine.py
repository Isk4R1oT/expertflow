"""ExpertFlow-MLX: Apple Silicon (M1-M5) Unified Memory + Async NVMe SSD MoE Engine.

On Apple Silicon (e.g., MacBook M5 24GB), CPU and GPU share Unified Memory (no PCIe RAM<->VRAM bus).
When a frontier MoE model (e.g. Qwen3.6-35B-A3B 8-bit ~36GB or 70B-120B 4-bit) exceeds Unified Memory,
naive mmap/SSD-streaming engines (like reactive layer/expert streaming) stall on NVMe random reads.

ExpertFlow-MLX applies the exact same three principles to the `Unified Memory <-> NVMe SSD` hierarchy:
1. LFU Hot-Expert Cache pinned in Unified Memory (`mx.array` Metal buffers).
2. Zero-Training `RMSNorm^(l+1)` Lookahead (`l -> l+1` / `l -> l+2`) on Metal GPU.
3. Asynchronous multi-threaded `os.pread()` NVMe staging pool overlapping SSD reads with Metal GPU compute.
"""
from __future__ import annotations

import ctypes
import fcntl
import os
import tempfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import mlx.core as mx
except ImportError:  # pragma: no cover - optional on non-Apple platforms
    mx = None  # type: ignore[assignment]

# macOS F_NOCACHE fcntl constant (bypasses OS page cache for honest cold NVMe SSD benchmarking)
_F_NOCACHE = 48


def _set_nocache(fd: int, enable: bool) -> None:
    if enable and hasattr(fcntl, "fcntl"):
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except OSError:
            pass


@dataclass
class MLXBenchmarkMetrics:
    mode: str
    device: str
    num_layers: int
    num_experts: int
    top_k: int
    vram_expert_pct: float
    expert_bytes: int
    nocache_ssd: bool
    steps: int
    elapsed_s: float
    tok_s: float
    hit_rate: float
    prefetch_hit_rate: float
    ssd_mb_per_tok: float
    ssd_reads: int


class NVMeExpertSlab:
    """4KB-aligned binary NVMe expert store using concurrent `os.pread()` (zero seek, zero global lock)."""

    def __init__(
        self,
        path: str | Path,
        num_layers: int,
        num_experts: int,
        expert_bytes: int,
        *,
        nocache: bool = True,
        create_if_missing: bool = True,
    ) -> None:
        self.path = Path(path)
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.expert_bytes = expert_bytes
        # 4KB alignment for optimal Apple NVMe DMA throughput
        self.stride_bytes = ((expert_bytes + 4095) // 4096) * 4096
        self.total_bytes = num_layers * num_experts * self.stride_bytes
        self.nocache = nocache

        if create_if_missing and (not self.path.exists() or self.path.stat().st_size < self.total_bytes):
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Allocate real non-sparse blocks on disk so F_NOCACHE pread reads genuine NVMe blocks
            chunk = np.random.default_rng(42).bytes(4 * 1024 * 1024)
            written = 0
            with open(self.path, "wb") as f:
                while written < self.total_bytes:
                    n = min(len(chunk), self.total_bytes - written)
                    f.write(chunk[:n])
                    written += n
                f.flush()
                os.fsync(f.fileno())

        self.fd = os.open(str(self.path), os.O_RDONLY)
        _set_nocache(self.fd, nocache)

    def offset(self, layer_idx: int, expert_id: int) -> int:
        return (layer_idx * self.num_experts + expert_id) * self.stride_bytes

    def pread_expert(self, layer_idx: int, expert_id: int) -> bytes:
        return os.pread(self.fd, self.expert_bytes, self.offset(layer_idx, expert_id))

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1


class MLXExpertFlowRuntime:
    """Unified Memory LFU Hot-Expert Cache + Async NVMe Lookahead Prefetcher for Apple Silicon MLX."""

    def __init__(
        self,
        slab: NVMeExpertSlab,
        hot_slots_per_layer: int,
        *,
        io_threads: int = 8,
        hidden_dim: int = 2048,
        inter_dim: int = 512,
    ) -> None:
        if mx is None:
            raise RuntimeError("mlx is required for MLXExpertFlowRuntime (Apple Silicon only)")
        self.slab = slab
        self.num_layers = slab.num_layers
        self.num_experts = slab.num_experts
        self.hot_slots = min(hot_slots_per_layer, self.num_experts)
        self.hidden_dim = hidden_dim
        self.inter_dim = inter_dim

        # Per-layer LFU hot resident sets in Unified Memory (Metal-backed mx.array slabs)
        self.resident: list[dict[int, mx.array]] = [{} for _ in range(self.num_layers)]
        self.freq: list[list[int]] = [[0] * self.num_experts for _ in range(self.num_layers)]

        # Async NVMe pread staging pool
        self._pool = ThreadPoolExecutor(max_workers=io_threads, thread_name_prefix="ef-nvme")
        self._inflight: dict[tuple[int, int], Future[bytes]] = {}
        self._lock = threading.Lock()

        # Stats
        self.total_calls = 0
        self.um_hits = 0
        self.prefetch_hits = 0
        self.ssd_reads = 0
        self.ssd_bytes = 0

    def _bytes_to_mx(self, raw: bytes) -> Any:
        # Zero-copy view into uint8 Metal array (represents quantized FP4/FP8 packed expert slab)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return mx.array(arr)

    def warm_lfu(self, layer_hot_eids: list[list[int]]) -> None:
        """Populate Unified Memory hot expert slots from LFU calibration profile."""
        for layer_idx, eids in enumerate(layer_hot_eids):
            for eid in eids[: self.hot_slots]:
                if eid not in self.resident[layer_idx]:
                    raw = self.slab.pread_expert(layer_idx, eid)
                    self.resident[layer_idx][eid] = self._bytes_to_mx(raw)
        mx.eval(*[arr for layer_map in self.resident for arr in layer_map.values()])

    def submit_lookahead(self, next_layer: int, candidate_eids: list[int], budget: int = 8) -> None:
        """Asynchronously pread predicted cold experts for `next_layer` from NVMe while Metal computes layer `l`."""
        if next_layer < 0 or next_layer >= self.num_layers:
            return
        res = self.resident[next_layer]
        submitted = 0
        with self._lock:
            for eid in candidate_eids:
                if submitted >= budget:
                    break
                if eid in res:
                    continue
                key = (next_layer, eid)
                if key in self._inflight:
                    continue
                self._inflight[key] = self._pool.submit(self.slab.pread_expert, next_layer, eid)
                submitted += 1

    def fetch_layer_experts(self, layer_idx: int, active_eids: list[int]) -> list[Any]:
        """Resolve all active experts for `layer_idx` from Unified Memory, inflight NVMe prefetch, or sync pread."""
        res = self.resident[layer_idx]
        freq = self.freq[layer_idx]
        out: list[Any] = []
        sync_missing: list[int] = []
        inflight_futures: list[tuple[int, Future[bytes]]] = []

        for eid in active_eids:
            self.total_calls += 1
            freq[eid] += 1
            if eid in res:
                self.um_hits += 1
                out.append(res[eid])
                continue
            key = (layer_idx, eid)
            with self._lock:
                fut = self._inflight.pop(key, None)
            if fut is not None:
                self.prefetch_hits += 1
                inflight_futures.append((eid, fut))
            else:
                sync_missing.append(eid)

        # Issue any unpredicted cold misses in parallel across NVMe queue depth
        sync_futs = [(eid, self._pool.submit(self.slab.pread_expert, layer_idx, eid)) for eid in sync_missing]

        for _eid, fut in inflight_futures:
            raw = fut.result()
            self.ssd_reads += 1
            self.ssd_bytes += len(raw)
            out.append(self._bytes_to_mx(raw))

        for _eid, fut in sync_futs:
            raw = fut.result()
            self.ssd_reads += 1
            self.ssd_bytes += len(raw)
            out.append(self._bytes_to_mx(raw))

        return out

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self.slab.close()


def probe_apple_silicon_roofline(slab_size_mb: int = 256) -> dict[str, Any]:
    """Measure real Apple Silicon Metal Unified Memory bandwidth and cold NVMe `F_NOCACHE` read bandwidth."""
    if mx is None:
        raise RuntimeError("mlx is not installed")

    # 1. Metal Unified Memory bandwidth (256 MiB float16 copy)
    n_elem = (128 * 1024 * 1024) // 2
    a = mx.ones((n_elem,), dtype=mx.float16)
    mx.eval(a)
    t0 = time.perf_counter()
    for _ in range(10):
        b = a + a
        mx.eval(b)
    dt_mem = (time.perf_counter() - t0) / 10.0
    # 128 MiB read + 128 MiB write = 256 MiB effective transfer per iter
    um_gb_s = (256.0 / 1024.0) / max(1e-6, dt_mem)

    # 2. Cold NVMe SSD random 1.5 MiB expert read bandwidth (F_NOCACHE, 8 threads)
    with tempfile.TemporaryDirectory() as td:
        slab_path = Path(td) / "probe.slab"
        num_e = max(64, (slab_size_mb * 1024 * 1024) // (1536 * 1024))
        slab = NVMeExpertSlab(slab_path, num_layers=1, num_experts=num_e, expert_bytes=1536 * 1024, nocache=True)
        pool = ThreadPoolExecutor(max_workers=8)
        eids = list(range(min(64, num_e)))
        t1 = time.perf_counter()
        futs = [pool.submit(slab.pread_expert, 0, e) for e in eids]
        total_b = sum(len(f.result()) for f in futs)
        dt_ssd = time.perf_counter() - t1
        pool.shutdown(wait=True)
        slab.close()
        nvme_gb_s = (total_b / (1024.0**3)) / max(1e-6, dt_ssd)

    return {
        "metal_device": str(mx.default_device()),
        "unified_memory_gb_s": round(um_gb_s, 1),
        "cold_nvme_nocache_gb_s": round(nvme_gb_s, 2),
        "um_to_nvme_ratio": round(um_gb_s / max(0.1, nvme_gb_s), 1),
    }


def _check_libc_available() -> bool:
    return ctypes.sizeof(ctypes.c_void_p) == 8
