"""CUDA-graph-safe Unified Elastic VRAM Pool sharing super-blocks between KV cache and MoE experts.

Key invariant for vLLM MRV2 / FULL CUDA-graph compatibility:
- Physical VRAM is pre-allocated once as `total_superblocks` fixed-size slabs.
- Expert lookup uses a persistent fixed-address indirection table `slot_map[L, E] -> int32`:
    -1  => expert not resident in VRAM (miss)
    >=0 => super-block slot index inside the unified pool.
- Evicting an expert or reclaiming an expert super-block for PagedAttention KV pages ONLY mutates
  `slot_map[l, e]` and block metadata — never reallocating device buffers or invalidating CUDA graphs.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import Enum

import torch

from expertflow.config import ExpertFlowConfig


class BlockKind(str, Enum):
    FREE = "free"
    KV = "kv"
    EXPERT_HOT = "expert_hot"
    EXPERT_STAGE = "expert_stage"


@dataclass
class PoolStats:
    total_superblocks: int
    free_blocks: int
    kv_blocks: int
    expert_hot_blocks: int
    expert_stage_blocks: int
    expert_hits: int
    expert_misses: int
    evictions_for_expert: int
    reclaims_for_kv: int

    @property
    def hit_rate(self) -> float:
        tot = self.expert_hits + self.expert_misses
        return self.expert_hits / tot if tot > 0 else 0.0


class UnifiedElasticPool:
    """Unified super-block allocator dynamically trading VRAM between KV cache and MoE expert slots."""

    def __init__(self, cfg: ExpertFlowConfig, device: str | torch.device = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.total = cfg.total_superblocks

        # Fixed-address indirection table read by GPU kernels inside CUDA graphs.
        self.slot_map = torch.full(
            (cfg.num_layers, cfg.num_experts),
            fill_value=-1,
            dtype=torch.int32,
            device=self.device,
        )

        self._block_kind: list[BlockKind] = [BlockKind.FREE] * self.total
        self._block_owner: list[tuple[int, int] | None] = [None] * self.total
        self._free_blocks: list[int] = list(range(self.total - 1, -1, -1))
        self._kv_blocks: set[int] = set()
        self._expert_to_block: dict[tuple[int, int], int] = {}

        # Windowed LFU + recency tie-breaker for eviction
        self._freq: Counter[tuple[int, int]] = Counter()
        self._last_touch: dict[tuple[int, int], int] = {}
        self._step: int = 0
        self._pinned_layer: int | None = None

        # Telemetry
        self._hits = 0
        self._misses = 0
        self._evictions_for_expert = 0
        self._reclaims_for_kv = 0

    def pin_layer(self, layer_idx: int | None) -> None:
        """Prevent eviction of experts belonging to the currently executing layer."""
        self._pinned_layer = layer_idx

    def _maybe_decay_freq(self) -> None:
        self._step += 1
        if self.cfg.lfu_decay_interval > 0 and self._step % self.cfg.lfu_decay_interval == 0:
            for k in list(self._freq.keys()):
                nv = self._freq[k] >> 1
                if nv == 0:
                    del self._freq[k]
                else:
                    self._freq[k] = nv

    def _max_expert_blocks(self) -> int:
        cap_by_frac = int(self.total * self.cfg.max_expert_fraction)
        cap_by_kv_reserve = max(0, self.total - max(self.cfg.min_kv_superblocks, len(self._kv_blocks)))
        return min(cap_by_frac, cap_by_kv_reserve)

    def has_free_expert_capacity(self) -> bool:
        """True while the unified pool still has free super-blocks available for warming the expert cache."""
        return len(self._free_blocks) > 0 and len(self._expert_to_block) < self._max_expert_blocks()

    def _select_victim(self, exclude_layer: int | None = None) -> tuple[int, int] | None:
        """Pick lowest-(freq, last_touch) unpinned expert resident in VRAM."""
        best_key: tuple[int, int] | None = None
        best_score: tuple[int, int] | None = None
        for key, blk in self._expert_to_block.items():
            layer_idx = key[0]
            if layer_idx == self._pinned_layer or layer_idx == exclude_layer:
                continue
            if self._block_kind[blk] == BlockKind.EXPERT_STAGE:
                continue
            score = (self._freq.get(key, 0), self._last_touch.get(key, 0))
            if best_score is None or score < best_score:
                best_score = score
                best_key = key
        return best_key

    def _evict_expert(self, key: tuple[int, int]) -> int:
        blk = self._expert_to_block.pop(key)
        layer_idx, eid = key
        self.slot_map[layer_idx, eid] = -1
        self._block_kind[blk] = BlockKind.FREE
        self._block_owner[blk] = None
        return blk

    def allocate_kv_superblocks(self, count: int) -> list[int]:
        """Allocate `count` super-blocks for PagedAttention KV pages, reclaiming cold experts if needed."""
        if count <= 0:
            return []
        allocated: list[int] = []
        while len(allocated) < count:
            if self._free_blocks:
                blk = self._free_blocks.pop()
            else:
                victim = self._select_victim()
                if victim is None:
                    # Roll back partial allocation so caller gets clean OOM signal
                    self.release_kv_superblocks(allocated)
                    raise MemoryError(
                        f"UnifiedElasticPool OOM: requested {count} KV super-blocks, "
                        f"kv={len(self._kv_blocks)}, experts={len(self._expert_to_block)}, total={self.total}"
                    )
                blk = self._evict_expert(victim)
                self._reclaims_for_kv += 1
            self._block_kind[blk] = BlockKind.KV
            self._block_owner[blk] = None
            self._kv_blocks.add(blk)
            allocated.append(blk)
        return allocated

    def release_kv_superblocks(self, block_ids: list[int]) -> None:
        """Return KV super-blocks to the unified free list (immediately usable by expert cache)."""
        for blk in block_ids:
            if blk in self._kv_blocks:
                self._kv_blocks.remove(blk)
                self._block_kind[blk] = BlockKind.FREE
                self._block_owner[blk] = None
                self._free_blocks.append(blk)

    def lookup(self, layer_idx: int, expert_id: int, record_hit: bool = True) -> int:
        """Return VRAM slot index or -1 on miss."""
        key = (layer_idx, expert_id)
        blk = self._expert_to_block.get(key, -1)
        if record_hit:
            self._maybe_decay_freq()
            self._freq[key] += 1
            self._last_touch[key] = self._step
            if blk >= 0:
                self._hits += 1
                if self._block_kind[blk] == BlockKind.EXPERT_STAGE:
                    self._block_kind[blk] = BlockKind.EXPERT_HOT
            else:
                self._misses += 1
        return blk

    def frequency(self, layer_idx: int, expert_id: int) -> int:
        return self._freq.get((layer_idx, expert_id), 0)

    def stage_expert(self, layer_idx: int, expert_id: int, hot: bool = False) -> int:
        """Reserve a VRAM super-block for an incoming async PCIe prefetch (or promote to HOT).

        Returns the assigned slot index, or -1 if no slot can be acquired without violating KV reserve.
        """
        key = (layer_idx, expert_id)
        if key in self._expert_to_block:
            blk = self._expert_to_block[key]
            if hot:
                self._block_kind[blk] = BlockKind.EXPERT_HOT
            return blk

        max_exp = self._max_expert_blocks()
        if max_exp <= 0:
            return -1

        if len(self._expert_to_block) < max_exp and self._free_blocks:
            blk = self._free_blocks.pop()
        else:
            victim = self._select_victim(exclude_layer=layer_idx)
            if victim is None:
                return -1
            blk = self._evict_expert(victim)
            self._evictions_for_expert += 1

        self._block_kind[blk] = BlockKind.EXPERT_HOT if hot else BlockKind.EXPERT_STAGE
        self._block_owner[blk] = key
        self._expert_to_block[key] = blk
        self.slot_map[layer_idx, expert_id] = blk
        self._last_touch[key] = self._step
        return blk

    def stats(self) -> PoolStats:
        hot = sum(1 for k in self._block_kind if k == BlockKind.EXPERT_HOT)
        stage = sum(1 for k in self._block_kind if k == BlockKind.EXPERT_STAGE)
        return PoolStats(
            total_superblocks=self.total,
            free_blocks=len(self._free_blocks),
            kv_blocks=len(self._kv_blocks),
            expert_hot_blocks=hot,
            expert_stage_blocks=stage,
            expert_hits=self._hits,
            expert_misses=self._misses,
            evictions_for_expert=self._evictions_for_expert,
            reclaims_for_kv=self._reclaims_for_kv,
        )
