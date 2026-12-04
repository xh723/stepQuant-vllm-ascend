# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Lifetime-aware Bit Allocation (Section 3.2, Appendix C.2)."""

from __future__ import annotations

import math

import numpy as np
import torch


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


def allocate_gdn_with_pivots(
    cost: torch.Tensor,
    candidates: list[int],
    nominal_bits: int,
    num_pivots: int = 32,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Two-stage GDN precision allocation with residual-risk FP16 pivot selection (App. C.2)."""
    n = int(cost.shape[0])
    num_pivots = min(max(int(num_pivots), 0), n)
    cand = sorted(int(b) for b in candidates)

    # Stage 1: initial DP under full nominal budget to rank residual allocation risk
    initial = allocate_dp(cost, cand, budget=nominal_bits * n)
    cand_to_idx = {b: idx for idx, b in enumerate(cand)}
    choice_idx = torch.tensor([cand_to_idx[int(b)] for b in initial.tolist()], dtype=torch.int64)
    residual_risk = cost[torch.arange(n), choice_idx]

    pivot_mask = torch.zeros(n, dtype=torch.bool)
    if num_pivots > 0:
        pivot_ids = torch.argsort(residual_risk, descending=True, stable=True)[:num_pivots]
        pivot_mask[pivot_ids] = True

    # Stage 2: allocate remaining non-pivot heads under residual integer budget
    # Convention from App. D (Eq. 22): each FP16 pivot replaces an 8-bit head
    integer_budget = nominal_bits * n - 8 * num_pivots
    assignment = torch.full((n,), 16, dtype=torch.int64)
    non_pivot = ~pivot_mask
    if non_pivot.any():
        assignment[non_pivot] = allocate_dp(cost[non_pivot], cand, budget=integer_budget)

    meta = {
        "nominal_bits": nominal_bits,
        "pivots": num_pivots,
        "integer_budget": integer_budget,
        "integer_bits_used": int(assignment[non_pivot].sum().item()) if non_pivot.any() else 0,
    }
    return assignment, meta
