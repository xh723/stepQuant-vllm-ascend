# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Offline WikiText-2 calibration and STEPQuant format_version=2 .pt plan I/O."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch

from .allocation import allocate_gdn_with_pivots
from .core import (
    QuantizationPlan,
    chunk_delta_rule_wy,
    delta_step,
    fit_state,
    impact_factors,
    lifetime_weight,
    row_impact,
)
from .logging_utils import get_logger

logger = get_logger(__name__)

_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def extract_layer_index(name: str) -> int:
    m = _LAYER_INDEX_RE.search(name)
    if m is None:
        raise ValueError(f"Cannot extract integer layer index from module name: {name!r}")
    return int(m.group(1))


def load_plan_artifact(path: str | Path) -> tuple[dict[int, QuantizationPlan], dict[str, Any]]:
    """Load a STEPQuant format_version=2 .pt plan file (compatible with original STEPQuant repo)."""
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "plans" not in payload:
        raise ValueError(f"Invalid STEPQuant plan artifact at {path}: missing 'plans' dict")

    plans_by_layer: dict[int, QuantizationPlan] = {}
    for mod_name, entry in payload["plans"].items():
        layer_idx = extract_layer_index(mod_name)
        plans_by_layer[layer_idx] = QuantizationPlan(
            architecture=str(entry.get("architecture", "gdn")),
            bits=entry["bits"].to(dtype=torch.int64, device="cpu").contiguous(),
            impact=entry["impact"].to(dtype=torch.float32, device="cpu").contiguous(),
            value_group_size=int(entry.get("value_group_size", 32)),
        )
    return plans_by_layer, payload.get("settings", {})


def save_plan_artifact(
    path: str | Path,
    plans_by_name: dict[str, QuantizationPlan],
    settings: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    """Save a STEPQuant format_version=2 .pt plan file."""
    payload: dict[str, Any] = {
        "format_version": 2,
        "state_format": "stepquant",
        "plans": {
            name: {
                "architecture": plan.architecture,
                "bits": plan.bits.detach().cpu().to(torch.int64),
                "impact": plan.impact.detach().cpu().to(torch.float32),
                "value_group_size": int(plan.value_group_size),
            }
            for name, plan in plans_by_name.items()
        },
        "settings": settings,
    }
    if extra:
        payload.update(extra)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))


def build_fallback_uniform_plans(
    layer_indices: list[int],
    num_v_heads: int,
    head_k_dim: int = 128,
    nominal_bits: int = 6,
    value_group_size: int = 32,
) -> dict[int, QuantizationPlan]:
    """Create a uniform spatial-only fallback plan when no calibrated .pt file is present."""
    bits_val = 6 if nominal_bits >= 6 else 4
    plans: dict[int, QuantizationPlan] = {}
    for idx in layer_indices:
        plans[idx] = QuantizationPlan(
            architecture="gdn",
            bits=torch.full((num_v_heads, head_k_dim), bits_val, dtype=torch.int64),
            impact=torch.ones((num_v_heads, head_k_dim), dtype=torch.float32),
            value_group_size=value_group_size,
        )
    return plans


class LayerCalibrationObserver:
    """Collects omega, mean log_decay, and reservoir-sampled FP32 state snapshots (App. A.3/C.2)."""

    def __init__(
        self,
        num_heads: int,
        head_k_dim: int,
        sample_every: int = 8,
        max_snapshots: int = 64,
        seed: int = 0,
    ) -> None:
        self.num_heads = num_heads
        self.head_k_dim = head_k_dim
        self.sample_every = sample_every
        self.max_snapshots = max_snapshots
        self.omega_sum = torch.zeros((num_heads, head_k_dim), dtype=torch.float64)
        self.log_decay_sum = torch.zeros((num_heads,), dtype=torch.float64)
        self.token_count = 0
        self.update_count = 0
        self.seen_snapshots = 0
        self.snapshots: list[torch.Tensor] = []
        self.rng = torch.Generator(device="cpu").manual_seed(seed)

    def observe_sequence(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        scale: float | None = None,
        use_qk_l2norm_in_kernel: bool = True,
    ) -> None:
        """Replay a single [B, T, H, K/V] sequence in FP32 to collect exact calibration stats."""
        bsz, seq_len, h_v, v_dim = v.shape
        k_dim = k.shape[-1]
        if scale is None:
            scale = k_dim**-0.5

        q_f = q.float()
        k_f = k.float()
        if q_f.shape[2] != h_v:
            q_f = q_f.repeat_interleave(h_v // q_f.shape[2], dim=2)
        if k_f.shape[2] != h_v:
            k_f = k_f.repeat_interleave(h_v // k_f.shape[2], dim=2)

        if use_qk_l2norm_in_kernel:
            q_f = q_f * torch.rsqrt(q_f.square().sum(dim=-1, keepdim=True) + 1e-6)
            k_f = k_f * torch.rsqrt(k_f.square().sum(dim=-1, keepdim=True) + 1e-6)
        q_f = q_f * scale
        v_f = v.float()
        g_f = log_decay.float()
        beta_f = beta.float()

        state = torch.zeros((bsz, h_v, k_dim, v_dim), dtype=torch.float32, device=q.device)
        for t in range(seq_len):
            qt = q_f[:, t]
            kt = k_f[:, t]
            vt = v_f[:, t]
            gt = g_f[:, t]
            bt = beta_f[:, t]

            w_t = row_impact(qt, kt, gt, bt)
            self.omega_sum += w_t.sum(dim=0).double().cpu()
            self.log_decay_sum += gt.sum(dim=0).double().cpu()
            self.token_count += bsz

            state, _ = delta_step(state, qt, kt, vt, gt, bt)
            self.update_count += 1

            if self.update_count % self.sample_every == 0:
                snap_cpu = state.detach().cpu().float()
                for b_i in range(bsz):
                    self.seen_snapshots += 1
                    if len(self.snapshots) < self.max_snapshots:
                        self.snapshots.append(snap_cpu[b_i].clone())
                    else:
                        j = int(torch.randint(0, self.seen_snapshots, (1,), generator=self.rng).item())
                        if j < self.max_snapshots:
                            self.snapshots[j] = snap_cpu[b_i].clone()

    def observe_and_forward_chunked(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        scale: float | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        chunk_size: int = 64,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast NPU-native chunkwise WY forward + vectorized calibration statistics.

        Computes exact omega_sum and log_decay_sum over all T tokens in ONE NPU call
        (1 CPU sync per segment instead of 4096) and collects exact FP32 chunk-boundary
        state snapshots via chunk_delta_rule_wy (no flash-linear-attention needed).
        """
        bsz, seq_len, h_v, _ = v.shape
        k_dim = k.shape[-1]
        eff_scale = k_dim**-0.5 if scale is None else scale

        # 1. Fully vectorized omega and log_decay accumulation across all T tokens on NPU
        q_f = q.float()
        k_f = k.float()
        if q_f.shape[2] != h_v:
            q_f = q_f.repeat_interleave(h_v // q_f.shape[2], dim=2)
        if k_f.shape[2] != h_v:
            k_f = k_f.repeat_interleave(h_v // k_f.shape[2], dim=2)
        if use_qk_l2norm_in_kernel:
            q_f = q_f * torch.rsqrt(q_f.square().sum(dim=-1, keepdim=True) + 1e-6)
            k_f = k_f * torch.rsqrt(k_f.square().sum(dim=-1, keepdim=True) + 1e-6)
        q_f = q_f * eff_scale

        g_f = log_decay.float()
        b_f = beta.float()
        kq = (k_f * q_f).sum(dim=-1, keepdim=True)
        transported = g_f.exp().unsqueeze(-1) * (q_f - b_f.unsqueeze(-1) * k_f * kq)
        omega_batch_sum = transported.square().sum(dim=(0, 1))  # [H, K]
        decay_batch_sum = g_f.sum(dim=(0, 1))                   # [H]

        self.omega_sum += omega_batch_sum.double().cpu()
        self.log_decay_sum += decay_batch_sum.double().cpu()
        self.token_count += bsz * seq_len

        # 2. Exact chunkwise WY forward + chunk-boundary state snapshots (zero CPU sync inside loop)
        out, final_state, chunk_states = chunk_delta_rule_wy(
            q=q,
            k=k,
            v=v,
            log_decay=log_decay,
            beta=beta,
            initial_state=initial_state,
            scale=eff_scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            chunk_size=chunk_size,
            collect_chunk_states=True,
        )

        # 3. Reservoir sample from chunk states, transferring to CPU ONLY when accepted
        for st in chunk_states:
            self.update_count += 1
            for b_i in range(bsz):
                self.seen_snapshots += 1
                if len(self.snapshots) < self.max_snapshots:
                    self.snapshots.append(st[b_i].detach().cpu().float().clone())
                else:
                    j = int(torch.randint(0, self.seen_snapshots, (1,), generator=self.rng).item())
                    if j < self.max_snapshots:
                        self.snapshots[j] = st[b_i].detach().cpu().float().clone()

        return out, final_state

    def export(self) -> dict[str, Any]:
        if self.token_count == 0:
            raise RuntimeError("LayerCalibrationObserver observed 0 tokens")
        return {
            "architecture": "gdn",
            "omega": self.omega_sum / float(self.token_count),
            "log_decay": self.log_decay_sum / float(self.token_count),
            "snapshots": torch.stack(self.snapshots, dim=0) if self.snapshots else torch.empty(0),
            "tokens": self.token_count,
            "sampled_states": len(self.snapshots),
        }


def fit_gdn_plans_from_statistics(
    statistics: dict[str, dict[str, Any]],
    nominal_bits: int = 6,
    pivots: int = 32,
    horizon: int = 2048,
    value_group_size: int = 32,
    device: str | torch.device = "cpu",
    tp_size: int = 1,
    max_shard_bytes: int | None = None,
) -> tuple[dict[str, QuantizationPlan], dict[str, Any]]:
    """Run exact STEPQuant GDN calibration from exported layer statistics (Eq. 8, 17, App. C.2)."""
    candidates = [4, 6, 8] if nominal_bits == 6 else [2, 4, 6, 8]
    layer_names = sorted(statistics.keys(), key=extract_layer_index)

    all_costs: list[torch.Tensor] = []
    impacts: dict[str, torch.Tensor] = {}
    head_counts: list[tuple[str, int]] = []

    for name in layer_names:
        stat = statistics[name]
        w = impact_factors(stat["omega"])  # [H, K]
        impacts[name] = w
        h_cnt, k_dim = w.shape
        head_counts.append((name, h_cnt))

        life = lifetime_weight(stat["log_decay"], horizon=horizon)  # [H] fp64
        snaps = stat["snapshots"].to(device=device, dtype=torch.float32)  # [M, H, K, V]
        weights_sq = w.to(device)[None, :, :, None].square()

        dist_cols = []
        for b in candidates:
            cand_plan = QuantizationPlan(
                architecture="gdn",
                bits=torch.full((h_cnt, k_dim), b, dtype=torch.int64, device=device),
                impact=w.to(device),
                value_group_size=value_group_size,
            )
            _, _, _, _, recon = fit_state(snaps, cand_plan)
            # Eq. 17: row-impact-weighted MSE averaged over snapshots, K, V
            mse_h = (weights_sq * (recon - snaps).square()).mean(dim=(0, 2, 3)).double().cpu()
            dist_cols.append(mse_h * life)
        all_costs.append(torch.stack(dist_cols, dim=-1))  # [H, C]

    global_cost = torch.cat(all_costs, dim=0)  # [total_heads, C]
    heads_per_layer = head_counts[0][1] if head_counts else None
    assignment, alloc_meta = allocate_gdn_with_pivots(
        global_cost,
        candidates=candidates,
        nominal_bits=nominal_bits,
        num_pivots=pivots,
        tp_size=tp_size,
        heads_per_layer=heads_per_layer,
        max_shard_bytes=max_shard_bytes,
        value_group_size=value_group_size,
    )

    plans: dict[str, QuantizationPlan] = {}
    cursor = 0
    for name, h_cnt in head_counts:
        w = impacts[name]
        head_bits = assignment[cursor : cursor + h_cnt]
        cursor += h_cnt
        plans[name] = QuantizationPlan(
            architecture="gdn",
            bits=head_bits[:, None].expand_as(w).clone(),
            impact=w.clone(),
            value_group_size=value_group_size,
        )

    settings = {
        **alloc_meta,
        "horizon": horizon,
        "value_group_size": value_group_size,
        "candidates": candidates,
        "calibration_tokens": {name: int(statistics[name]["tokens"]) for name in layer_names},
    }
    return plans, settings
