# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Lifetime-aware Bit Allocation (Section 3.2, Appendix C.2) with optional TP-shard cap."""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
import torch

from .core import QuantizationPlan
from .layout import PAGE_ALIGN_BYTES, head_storage_bytes


def shard_page_bytes(
    head_bits: list[int],
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    value_group_size: int = 32,
) -> int:
    """Exact 256B-aligned page bytes for a single TP shard (matches layout.build_ascend_page_layout)."""
    total = 0
    for b in head_bits:
        c_b, r_b, col_b = head_storage_bytes(int(b), head_k_dim, head_v_dim, value_group_size)
        total += c_b + r_b + col_b
    return int(math.ceil(total / PAGE_ALIGN_BYTES) * PAGE_ALIGN_BYTES)


def _head_total_bytes(bits: int, head_k_dim: int = 128, head_v_dim: int = 128, value_group_size: int = 32) -> int:
    c_b, r_b, col_b = head_storage_bytes(int(bits), head_k_dim, head_v_dim, value_group_size)
    return c_b + r_b + col_b


def allocate_dp(
    cost: torch.Tensor,
    candidates: list[int],
    budget: int,
) -> torch.Tensor:
    """Exact multiple-choice knapsack DP for GDN head-level bit allocation (Eq. 8).

    Args:
        cost: [N, C] float64 lifetime-weighted distortion cost matrix.
        candidates: sorted positive integer bit widths of length C (e.g. [4, 6, 8]).
        budget: total integer bit budget across all N units.
    Returns:
        [N] int64 assigned bit width per unit.
    """
    cost_np = cost.detach().cpu().to(torch.float64).numpy()
    n, num_cand = cost_np.shape
    cand = [int(b) for b in candidates]
    if len(cand) != num_cand:
        raise ValueError("cost second dimension must match len(candidates)")
    if n == 0:
        return torch.empty(0, dtype=torch.int64)
    min_b = min(cand)
    if budget < n * min_b:
        raise ValueError(f"budget {budget} < minimum required {n * min_b}")

    inf = float("inf")
    dp = np.full(budget + 1, inf, dtype=np.float64)
    dp[0] = 0.0
    back = np.full((n, budget + 1), -1, dtype=np.int8)

    for i in range(n):
        nxt = np.full(budget + 1, inf, dtype=np.float64)
        for ci, b in enumerate(cand):
            shifted = dp[: budget + 1 - b] + cost_np[i, ci]
            better = shifted < nxt[b:]
            nxt[b:][better] = shifted[better]
            back[i, b:][better] = ci
        dp = nxt

    rem = int(np.argmin(dp))
    if not math.isfinite(dp[rem]):
        raise RuntimeError("DP allocation failed to find a feasible assignment")

    out = np.empty(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        ci = int(back[i, rem])
        out[i] = cand[ci]
        rem -= cand[ci]
    return torch.from_numpy(out)


def _enforce_shard_cap_with_cost(
    assignment: torch.Tensor,
    cost_np: np.ndarray,
    candidates: list[int],
    local_heads: int,
    max_shard_bytes: int,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    value_group_size: int = 32,
) -> tuple[torch.Tensor, int]:
    """Repair overloaded TP shards with minimum distortion/byte and reinvest freed bits."""
    assign = assignment.clone().cpu().numpy()
    n = len(assign)
    assert n % local_heads == 0
    num_shards = n // local_heads
    cand = sorted(int(b) for b in candidates)
    cand_to_idx = {b: idx for idx, b in enumerate(cand)}
    bytes_by_b = {b: _head_total_bytes(b, head_k_dim, head_v_dim, value_group_size) for b in (*cand, 16)}

    min_possible = shard_page_bytes([cand[0]] * local_heads, head_k_dim, head_v_dim, value_group_size)
    if max_shard_bytes < min_possible:
        raise ValueError(
            f"max_shard_bytes ({max_shard_bytes}) < minimum feasible shard size ({min_possible}) "
            f"for local_heads={local_heads}, min_bits={cand[0]}"
        )

    def _cur_shard_bytes(s_idx: int) -> int:
        sl = assign[s_idx * local_heads : (s_idx + 1) * local_heads]
        return shard_page_bytes(sl.tolist(), head_k_dim, head_v_dim, value_group_size)

    freed_bits = 0
    shards_repaired = 0

    for s_idx in range(num_shards):
        if _cur_shard_bytes(s_idx) <= max_shard_bytes:
            continue
        shards_repaired += 1
        start = s_idx * local_heads
        end = start + local_heads
        while _cur_shard_bytes(s_idx) > max_shard_bytes:
            # Prefer integer downgrades first (lowest distortion penalty per byte saved)
            best_choice: tuple[float, int, int, int] | None = None
            for u in range(start, end):
                cur_b = int(assign[u])
                if cur_b == 16:
                    continue
                ci = cand_to_idx[cur_b]
                if ci == 0:
                    continue
                prev_b = cand[ci - 1]
                saved = bytes_by_b[cur_b] - bytes_by_b[prev_b]
                if saved <= 0:
                    continue
                penalty = max(0.0, float(cost_np[u, ci - 1] - cost_np[u, ci]))
                score = penalty / float(saved)
                if best_choice is None or score < best_choice[0]:
                    best_choice = (score, u, cur_b, prev_b)

            # Only downgrade a pivot (16 -> max(cand)) if all integer heads are already at min(cand)
            if best_choice is None:
                for u in range(start, end):
                    if int(assign[u]) != 16:
                        continue
                    top_b = cand[-1]
                    saved = bytes_by_b[16] - bytes_by_b[top_b]
                    penalty = max(0.0, float(cost_np[u, len(cand) - 1]))
                    score = penalty / float(max(saved, 1))
                    if best_choice is None or score < best_choice[0]:
                        best_choice = (score, u, 16, top_b)

            if best_choice is None:
                break
            _, u_pick, old_b, new_b = best_choice
            assign[u_pick] = new_b
            freed_bits += (8 if old_b == 16 else old_b) - new_b

    # Reinvest freed integer bits into non-overloaded shards with highest distortion reduction per bit
    if freed_bits > 0:
        heap: list[tuple[float, int, int, int]] = []
        for u in range(n):
            cur_b = int(assign[u])
            if cur_b == 16:
                continue
            ci = cand_to_idx[cur_b]
            for ni in range(ci + 1, len(cand)):
                gain = float(cost_np[u, ci] - cost_np[u, ni])
                db = cand[ni] - cur_b
                if gain > 0.0 and db > 0:
                    heapq.heappush(heap, (-gain / float(db), u, cur_b, cand[ni]))

        while heap and freed_bits > 0:
            _, u, old_b, new_b = heapq.heappop(heap)
            if int(assign[u]) != old_b or (new_b - old_b) > freed_bits:
                continue
            s_idx = u // local_heads
            assign[u] = new_b
            if _cur_shard_bytes(s_idx) > max_shard_bytes:
                assign[u] = old_b
                continue
            freed_bits -= new_b - old_b

    return torch.from_numpy(assign), shards_repaired


def allocate_gdn_with_pivots(
    cost: torch.Tensor,
    candidates: list[int],
    nominal_bits: int,
    num_pivots: int = 32,
    *,
    tp_size: int = 1,
    heads_per_layer: int | None = None,
    max_shard_bytes: int | None = None,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    value_group_size: int = 32,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Two-stage GDN precision allocation with residual-risk FP16 pivot selection (App. C.2).

    When ``max_shard_bytes`` and ``heads_per_layer`` are provided, enforces that every
    ``(layer, tp_rank)`` shard fits within ``max_shard_bytes`` (shrinking vLLM-Ascend's
    unified hybrid ``block_size`` e.g. from 768 -> 384 or 512 tokens) while preserving
    the exact global bit budget via distortion-optimal repair.
    """
    n = int(cost.shape[0])
    num_pivots = min(max(int(num_pivots), 0), n)
    cand = sorted(int(b) for b in candidates)
    cost_np = cost.detach().cpu().to(torch.float64).numpy()

    local_heads: int | None = None
    if max_shard_bytes is not None and heads_per_layer is not None:
        if heads_per_layer % tp_size != 0:
            raise ValueError(f"heads_per_layer ({heads_per_layer}) must be divisible by tp_size ({tp_size})")
        local_heads = heads_per_layer // tp_size
        if n % local_heads != 0:
            raise ValueError(f"total heads ({n}) must be divisible by local_heads ({local_heads})")

    # Stage 1: initial DP under full nominal budget to rank residual allocation risk
    initial = allocate_dp(cost, cand, budget=nominal_bits * n)
    cand_to_idx = {b: idx for idx, b in enumerate(cand)}
    choice_idx = torch.tensor([cand_to_idx[int(b)] for b in initial.tolist()], dtype=torch.int64)
    residual_risk = cost[torch.arange(n), choice_idx]

    pivot_mask = torch.zeros(n, dtype=torch.bool)
    if num_pivots > 0:
        ranked = torch.argsort(residual_risk, descending=True, stable=True).tolist()
        if max_shard_bytes is None or local_heads is None:
            for pid in ranked[:num_pivots]:
                pivot_mask[pid] = True
        else:
            # Cap pivots per shard so the remaining heads in that shard can still hold at least
            # nominal_bits (or min(cand) if tighter) without blowing max_shard_bytes!
            pivots_per_shard: dict[int, int] = {}
            nom_b = min(cand, key=lambda b: abs(b - nominal_bits))
            chosen = 0
            for pid in ranked:
                if chosen >= num_pivots:
                    break
                s_idx = pid // local_heads
                p_next = pivots_per_shard.get(s_idx, 0) + 1
                # Check feasibility assuming non-pivot heads in that shard stay at >= min(cand)
                # and prefer keeping at least nominal_bits headroom when possible.
                min_layout = [16] * p_next + [cand[0]] * (local_heads - p_next)
                nom_layout = [16] * p_next + [nom_b] * (local_heads - p_next)
                # Allow up to nominal-feasible pivot count; if max_shard_bytes is very tight, allow min-feasible
                limit_bytes = (
                    shard_page_bytes(nom_layout, head_k_dim, head_v_dim, value_group_size)
                    if shard_page_bytes([nom_b] * local_heads, head_k_dim, head_v_dim, value_group_size)
                    <= max_shard_bytes
                    else shard_page_bytes(min_layout, head_k_dim, head_v_dim, value_group_size)
                )
                if limit_bytes > max_shard_bytes:
                    continue
                pivot_mask[pid] = True
                pivots_per_shard[s_idx] = p_next
                chosen += 1

    actual_pivots = int(pivot_mask.sum().item())
    # Stage 2: allocate remaining non-pivot heads under residual integer budget
    # Convention from App. D (Eq. 22): each FP16 pivot replaces an 8-bit head
    integer_budget = nominal_bits * n - 8 * actual_pivots
    assignment = torch.full((n,), 16, dtype=torch.int64)
    non_pivot = ~pivot_mask
    if non_pivot.any():
        assignment[non_pivot] = allocate_dp(cost[non_pivot], cand, budget=integer_budget)

    shards_repaired = 0
    if max_shard_bytes is not None and local_heads is not None:
        assignment, shards_repaired = _enforce_shard_cap_with_cost(
            assignment=assignment,
            cost_np=cost_np,
            candidates=cand,
            local_heads=local_heads,
            max_shard_bytes=max_shard_bytes,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            value_group_size=value_group_size,
        )

    final_non_pivot = assignment != 16
    meta: dict[str, Any] = {
        "nominal_bits": nominal_bits,
        "pivots": int((assignment == 16).sum().item()),
        "integer_budget": integer_budget,
        "integer_bits_used": int(assignment[final_non_pivot].sum().item()) if final_non_pivot.any() else 0,
    }
    if max_shard_bytes is not None and local_heads is not None:
        num_shards = n // local_heads
        actual_max = max(
            shard_page_bytes(
                assignment[s * local_heads : (s + 1) * local_heads].tolist(),
                head_k_dim,
                head_v_dim,
                value_group_size,
            )
            for s in range(num_shards)
        )
        meta["max_shard_bytes_target"] = int(max_shard_bytes)
        meta["actual_max_shard_bytes"] = int(actual_max)
        meta["shards_repaired"] = int(shards_repaired)
        meta["tp_size"] = int(tp_size)

    return assignment, meta


def rebalance_plan_shards(
    layer_plans: dict[int, QuantizationPlan],
    tp_size: int,
    max_shard_bytes: int,
    head_v_dim: int = 128,
    candidates: list[int] | None = None,
) -> tuple[dict[int, QuantizationPlan], dict[str, Any]]:
    """Rebalance an existing calibrated .pt plan so every (layer, tp_rank) shard <= max_shard_bytes.

    Allows shrinking vLLM-Ascend's hybrid ``block_size`` (e.g. 768 -> 384 or 512 tokens)
    in <1 second on CPU without re-running 27B offline calibration.

    Strategy:
      - Only modifies shards strictly exceeding ``max_shard_bytes`` (typically 1-5 of 192 shards).
      - Inside an overloaded shard, downgrades lowest-priority heads first:
        8 -> 6, then 6 -> 4, and only if still overloaded (pivot clustering), excess 16 -> 8
        ranked by smallest row-impact dynamic range (``std(log(impact))``).
      - Reinvests freed integer bits (and any displaced pivots) into under-budget shards
        with the highest sensitivity proxy so total model precision budget is preserved.
    """
    sorted_layers = sorted(layer_plans.keys())
    if not sorted_layers:
        raise ValueError("Empty layer_plans")

    sample_plan = layer_plans[sorted_layers[0]]
    total_heads, head_k_dim = sample_plan.bits.shape
    v_group = sample_plan.value_group_size
    if total_heads % tp_size != 0:
        raise ValueError(f"num_v_heads ({total_heads}) must be divisible by tp_size ({tp_size})")
    local_heads = total_heads // tp_size

    # Infer candidate set from existing plan if omitted
    if candidates is None:
        observed = set()
        for p in layer_plans.values():
            observed.update(int(b) for b in p.bits[:, 0].tolist())
        candidates = [2, 4, 6, 8] if 2 in observed else [4, 6, 8]
    cand = sorted(int(b) for b in candidates)
    cand_to_idx = {b: idx for idx, b in enumerate(cand)}

    min_possible = shard_page_bytes([cand[0]] * local_heads, head_k_dim, head_v_dim, v_group)
    if max_shard_bytes < min_possible:
        raise ValueError(
            f"max_shard_bytes ({max_shard_bytes}) < minimum feasible shard size ({min_possible})"
        )

    # Clone mutable per-layer head-bit arrays + sensitivity proxy per head
    layer_bits: dict[int, list[int]] = {}
    layer_sens: dict[int, list[float]] = {}
    for l_idx in sorted_layers:
        p = layer_plans[l_idx]
        layer_bits[l_idx] = [int(b) for b in p.bits[:, 0].tolist()]
        # Row-impact log-std captures spatial outlier severity when raw cost tensor isn't present
        log_w = torch.log(p.impact.float().clamp_min(1e-12))
        sens = log_w.std(dim=-1).tolist()
        layer_sens[l_idx] = [float(x) for x in sens]

    def _get_shard(l_idx: int, r: int) -> list[int]:
        return layer_bits[l_idx][r * local_heads : (r + 1) * local_heads]

    def _shard_bytes(l_idx: int, r: int) -> int:
        return shard_page_bytes(_get_shard(l_idx, r), head_k_dim, head_v_dim, v_group)

    before_max = max(_shard_bytes(l_idx, r) for l_idx in sorted_layers for r in range(tp_size))

    downgraded_int = 0
    displaced_pivots = 0
    freed_bits = 0
    touched_shards: list[tuple[int, int, int, int]] = []

    for l_idx in sorted_layers:
        for r in range(tp_size):
            b_before = _shard_bytes(l_idx, r)
            if b_before <= max_shard_bytes:
                continue
            h0 = r * local_heads
            h1 = h0 + local_heads
            while _shard_bytes(l_idx, r) > max_shard_bytes:
                # 1. Try downgrading highest-bit non-pivot head with lowest sensitivity
                chosen_h = -1
                chosen_new_b = -1
                best_key: tuple[int, float] | None = None
                for h in range(h0, h1):
                    cur_b = layer_bits[l_idx][h]
                    if cur_b == 16 or cur_b <= cand[0]:
                        continue
                    # Prefer downgrading 8->6 before 6->4 (smaller relative error increase)
                    tier_rank = 0 if cur_b >= 8 else (1 if cur_b >= 6 else 2)
                    key = (tier_rank, layer_sens[l_idx][h])
                    if best_key is None or key < best_key:
                        best_key = key
                        chosen_h = h
                        chosen_new_b = cand[cand_to_idx[cur_b] - 1]

                if chosen_h >= 0:
                    old_b = layer_bits[l_idx][chosen_h]
                    layer_bits[l_idx][chosen_h] = chosen_new_b
                    freed_bits += old_b - chosen_new_b
                    downgraded_int += 1
                    continue

                # 2. All integer heads are at min(cand); step down lowest-sensitivity FP16 pivot -> top integer
                piv_h = -1
                piv_sens = float("inf")
                for h in range(h0, h1):
                    if layer_bits[l_idx][h] == 16 and layer_sens[l_idx][h] < piv_sens:
                        piv_sens = layer_sens[l_idx][h]
                        piv_h = h
                if piv_h < 0:
                    break
                # Step pivot to max(cand) if it fits or keeps progress; if max(cand) is still > cap it will loop once more
                top_b = cand[-1]
                layer_bits[l_idx][piv_h] = top_b
                displaced_pivots += 1
                freed_bits += 8 - top_b

            touched_shards.append((l_idx, r, b_before, _shard_bytes(l_idx, r)))

    # Re-home displaced pivots onto highest-bit, highest-sensitivity heads in shards with spare capacity
    rehomed_pivots = 0
    if displaced_pivots > 0:
        promo_cands: list[tuple[int, float, int, int, int]] = []
        for l_idx in sorted_layers:
            for r in range(tp_size):
                h0 = r * local_heads
                for h in range(h0, h0 + local_heads):
                    cur_b = layer_bits[l_idx][h]
                    if cur_b != 16:
                        promo_cands.append((-cur_b, -layer_sens[l_idx][h], l_idx, r, h))
        promo_cands.sort()
        for _, _, l_idx, r, h in promo_cands:
            if rehomed_pivots >= displaced_pivots:
                break
            old_b = layer_bits[l_idx][h]
            layer_bits[l_idx][h] = 16
            if _shard_bytes(l_idx, r) <= max_shard_bytes:
                rehomed_pivots += 1
            else:
                layer_bits[l_idx][h] = old_b

    # Reinvest any remaining freed integer bits into highest-sensitivity heads with shard headroom
    reinvested_bits = 0
    if freed_bits > 0:
        up_cands: list[tuple[float, int, int, int]] = []
        for l_idx in sorted_layers:
            for r in range(tp_size):
                h0 = r * local_heads
                for h in range(h0, h0 + local_heads):
                    cur_b = layer_bits[l_idx][h]
                    if cur_b != 16 and cur_b < cand[-1]:
                        up_cands.append((-layer_sens[l_idx][h], l_idx, r, h))
        up_cands.sort()
        for _, l_idx, r, h in up_cands:
            if freed_bits <= 0:
                break
            cur_b = layer_bits[l_idx][h]
            next_b = cand[cand_to_idx[cur_b] + 1]
            if next_b - cur_b > freed_bits:
                continue
            layer_bits[l_idx][h] = next_b
            if _shard_bytes(l_idx, r) <= max_shard_bytes:
                freed_bits -= next_b - cur_b
                reinvested_bits += next_b - cur_b
            else:
                layer_bits[l_idx][h] = cur_b

    after_max = max(_shard_bytes(l_idx, r) for l_idx in sorted_layers for r in range(tp_size))
    new_plans: dict[int, QuantizationPlan] = {}
    for l_idx in sorted_layers:
        orig = layer_plans[l_idx]
        bits_t = torch.tensor(layer_bits[l_idx], dtype=torch.int64)[:, None].expand_as(orig.bits).clone()
        new_plans[l_idx] = QuantizationPlan(
            architecture=orig.architecture,
            bits=bits_t,
            impact=orig.impact.clone(),
            value_group_size=orig.value_group_size,
        )

    report = {
        "tp_size": tp_size,
        "max_shard_bytes_target": max_shard_bytes,
        "before_max_shard_bytes": before_max,
        "after_max_shard_bytes": after_max,
        "shards_rebalanced": len(touched_shards),
        "touched_shards": touched_shards,
        "downgraded_integer_steps": downgraded_int,
        "displaced_pivots": displaced_pivots,
        "rehomed_pivots": rehomed_pivots,
        "reinvested_bits": reinvested_bits,
    }
    return new_plans, report
