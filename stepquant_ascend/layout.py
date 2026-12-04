# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Ascend 256B-aligned flat-quarter packed page layout & TP sharding utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .core import QuantizationPlan

PAGE_ALIGN_BYTES = 256  # >= 32B UB block alignment, optimal 256B DMA burst alignment


@dataclass
class AscendPageLayout:
    """Fixed per-layer page layout matching csrc/kernels/stepquant_common.h."""

    num_heads: int
    head_k_dim: int
    head_v_dim: int
    value_group_size: int
    head_bits: list[int]          # [H] in {2, 4, 6, 8, 16}
    head_code_offsets: list[int]  # [H] byte offset of codes / FP16 pivots (256B aligned)
    head_row_offsets: list[int]   # [H] byte offset of FP16 row scales (-1 for FP16 pivot)
    head_col_offsets: list[int]   # [H] byte offset of FP16 col scales (-1 for FP16 pivot)
    page_bytes: int               # exact bytes for this layer's TP shard (256B aligned)
    impact: torch.Tensor          # [H, K] float32

    def to_device_tensors(
        self, device: torch.device | str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.head_bits, dtype=torch.int32, device=device),
            torch.tensor(self.head_code_offsets, dtype=torch.int32, device=device),
            torch.tensor(self.head_row_offsets, dtype=torch.int32, device=device),
            torch.tensor(self.head_col_offsets, dtype=torch.int32, device=device),
            self.impact.to(device=device, dtype=torch.float32).contiguous(),
        )


def head_storage_bytes(bits: int, k_dim: int = 128, v_dim: int = 128, value_group_size: int = 32) -> tuple[int, int, int]:
    """Return (code_bytes, row_scale_bytes, col_scale_bytes) for one GDN head."""
    if bits == 16:
        return k_dim * v_dim * 2, 0, 0
    if bits not in (2, 4, 6, 8):
        raise ValueError(f"Unsupported head bit width: {bits}")
    code_bytes = (k_dim * v_dim * bits) // 8
    row_elems = k_dim * (v_dim // value_group_size) if bits == 2 else k_dim
    row_bytes = row_elems * 2
    col_bytes = v_dim * 2
    return code_bytes, row_bytes, col_bytes


def build_ascend_page_layout(
    plan: QuantizationPlan,
    head_v_dim: int = 128,
) -> AscendPageLayout:
    """Build Ascend 256B-aligned flat-quarter page layout for a single layer's TP shard."""
    if plan.architecture != "gdn":
        raise ValueError(f"Ascend flat-quarter GDN layout requires architecture='gdn', got {plan.architecture!r}")
    num_heads, head_k_dim = plan.bits.shape
    if head_k_dim != 128 or head_v_dim != 128:
        raise ValueError(f"Ascend C STEPQuant kernels expect K=V=128, got K={head_k_dim}, V={head_v_dim}")
    if head_v_dim % plan.value_group_size != 0:
        raise ValueError("head_v_dim must be divisible by value_group_size")

    widths = [int(b) for b in plan.bits[:, 0].cpu().tolist()]
    code_offsets: list[int] = []
    row_offsets: list[int] = []
    col_offsets: list[int] = []

    cursor = 0
    # Region 1: packed codes / FP16 pivots (each head is a multiple of 4096 B)
    for b in widths:
        c_bytes, _, _ = head_storage_bytes(b, head_k_dim, head_v_dim, plan.value_group_size)
        code_offsets.append(cursor)
        cursor += c_bytes

    # Region 2: FP16 row scales (each integer head is 256 B or 1024 B for INT2)
    for b in widths:
        _, r_bytes, _ = head_storage_bytes(b, head_k_dim, head_v_dim, plan.value_group_size)
        if b == 16:
            row_offsets.append(-1)
        else:
            row_offsets.append(cursor)
            cursor += r_bytes

    # Region 3: FP16 column scales (each integer head is 256 B)
    for b in widths:
        _, _, col_bytes = head_storage_bytes(b, head_k_dim, head_v_dim, plan.value_group_size)
        if b == 16:
            col_offsets.append(-1)
        else:
            col_offsets.append(cursor)
            cursor += col_bytes

    page_bytes = int(math.ceil(cursor / PAGE_ALIGN_BYTES) * PAGE_ALIGN_BYTES)
    return AscendPageLayout(
        num_heads=num_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        value_group_size=plan.value_group_size,
        head_bits=widths,
        head_code_offsets=code_offsets,
        head_row_offsets=row_offsets,
        head_col_offsets=col_offsets,
        page_bytes=page_bytes,
        impact=plan.impact.detach().cpu().float().contiguous(),
    )


def compute_global_max_page_bytes(
    layer_plans: dict[int, QuantizationPlan],
    tp_size: int,
    head_v_dim: int = 128,
) -> tuple[int, dict[str, float]]:
    """Compute uniform aligned SSM page_bytes across ALL layers and ALL TP ranks.

    vLLM's MambaSpec requires all GDN layers and all TP ranks to agree on a single
    physical page stride so KVCacheManager block pools, prefix caching memcpy, and
    TP block counts stay identical across ranks without extra collective sync.
    """
    max_bytes = 0
    total_bytes = 0
    total_dense_bytes = 0
    num_shards = 0

    for _layer_idx, full_plan in sorted(layer_plans.items()):
        total_heads, k_dim = full_plan.bits.shape
        if total_heads % tp_size != 0:
            raise ValueError(f"num_v_heads ({total_heads}) must be divisible by tp_size ({tp_size})")
        local_heads = total_heads // tp_size
        for rank in range(tp_size):
            shard = full_plan.slice_heads(rank * local_heads, (rank + 1) * local_heads)
            layout = build_ascend_page_layout(shard, head_v_dim=head_v_dim)
            max_bytes = max(max_bytes, layout.page_bytes)
            total_bytes += layout.page_bytes
            total_dense_bytes += local_heads * k_dim * head_v_dim * 4
            num_shards += 1

    if max_bytes == 0:
        raise ValueError("Empty layer_plans provided to compute_global_max_page_bytes")

    max_bytes = int(math.ceil(max_bytes / PAGE_ALIGN_BYTES) * PAGE_ALIGN_BYTES)
    padded_total = max_bytes * num_shards
    stats = {
        "max_page_bytes": float(max_bytes),
        "avg_page_bytes": float(total_bytes) / max(num_shards, 1),
        "dense_fp32_page_bytes": float(total_dense_bytes) / max(num_shards, 1),
        "compact_compression_ratio": float(total_dense_bytes) / max(total_bytes, 1),
        "padded_compression_ratio": float(total_dense_bytes) / max(padded_total, 1),
    }
    return max_bytes, stats
