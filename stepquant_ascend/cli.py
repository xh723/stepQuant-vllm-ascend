# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Command-line interface for STEPQuant on vLLM-Ascend."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from .allocation import rebalance_plan_shards, shard_page_bytes
from .calibration import (
    LayerCalibrationObserver,
    fit_gdn_plans_from_statistics,
    load_plan_artifact,
    save_plan_artifact,
)
from .core import QuantizationPlan, delta_step, fit_state
from .layout import build_ascend_page_layout, compute_global_max_page_bytes
from .ops import (
    compute_decay_stride,
    get_device_aiv_num,
    has_dual_stream_ops,
    load_ascendc_extension,
    ref_decode_state,
    ref_encode_state,
    ref_recurrent_gdn,
    ref_unpack_flat_quarter,
    stepquant_decode_state,
    stepquant_encode_state,
    stepquant_recurrent_gdn,
    stepquant_recurrent_readout,
    stepquant_recurrent_writeback,
)


def _load_calibration_tokens(
    tokenizer: Any,
    segments: int,
    seq_len: int,
    seed: int,
    calibration_file: str | None,
) -> list[torch.Tensor]:
    if calibration_file:
        text = Path(calibration_file).read_text(encoding="utf-8")
    else:
        try:
            from datasets import load_dataset  # type: ignore

            ds = load_dataset(
                "Salesforce/wikitext",
                "wikitext-2-raw-v1",
                split="train",
            )
            text = "\n\n".join(row["text"] for row in ds if row.get("text", "").strip())
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download WikiText-2 via `datasets` ({exc}). "
                "If your environment is behind a corporate/MITM proxy or offline, "
                "download wikitext-2-raw-v1 train text locally and pass "
                "`--calibration-file /path/to/wikitext2-train.txt`."
            ) from exc

    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    total = int(ids.numel())
    if total < seq_len:
        raise ValueError(f"Calibration corpus has {total} tokens < sequence_length {seq_len}")

    gen = torch.Generator(device="cpu").manual_seed(seed)
    max_start = total - seq_len
    starts = torch.randint(0, max_start + 1, (segments,), generator=gen).tolist()
    return [ids[s : s + seq_len].unsqueeze(0) for s in starts]


def _cmd_calibrate(args: argparse.Namespace) -> None:
    try:
        import torch_npu  # noqa: F401
    except Exception:
        pass
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[stepquant-ascend] Loading tokenizer & model from {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    token_segments = _load_calibration_tokens(
        tokenizer,
        segments=args.segments,
        seq_len=args.seq_len,
        seed=args.seed,
        calibration_file=args.calibration_file,
    )

    device_map = args.device_map if args.device_map else args.device
    cfg_json_path = Path(args.model) / "config.json"
    model_cfg_json = json.loads(cfg_json_path.read_text(encoding="utf-8")) if cfg_json_path.is_file() else {}
    load_kwargs: dict[str, Any] = dict(
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=args.trust_remote_code,
    )

    if model_cfg_json.get("model_type") == "qwen3_5" and "text_config" in model_cfg_json:
        # Match STEPQuant/stepquant/models.py: load text backbone directly (skips vision encoder)
        try:
            from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

            text_cfg = Qwen3_5TextConfig(**model_cfg_json["text_config"])
            model = Qwen3_5ForCausalLM.from_pretrained(args.model, config=text_cfg, **load_kwargs)
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()

    # Locate GatedDeltaNet linear attention modules
    gdn_modules: dict[str, torch.nn.Module] = {}
    observers: dict[str, LayerCalibrationObserver] = {}
    hooks = []
    originals: list[tuple[torch.nn.Module, str, Any]] = []

    for mod_name, mod in model.named_modules():
        if hasattr(mod, "A_log") and hasattr(mod, "dt_bias") and hasattr(mod, "conv1d"):
            gdn_modules[mod_name] = mod
            num_v_heads = int(mod.A_log.shape[0])
            head_k_dim = int(getattr(mod, "head_k_dim", 128))
            observers[mod_name] = LayerCalibrationObserver(
                num_heads=num_v_heads,
                head_k_dim=head_k_dim,
                sample_every=args.sample_every,
                max_snapshots=args.max_snapshots,
                seed=args.seed,
            )

    if not gdn_modules:
        raise RuntimeError(
            f"No GatedDeltaNet modules (with A_log, dt_bias, conv1d) found in {args.model}."
        )
    print(f"[stepquant-ascend] Discovered {len(gdn_modules)} GatedDeltaNet layers for calibration.")

    # Primary calibration hook (matches STEPQuant/stepquant/adapters.py):
    # Wrap Qwen3_5GatedDeltaNet.{chunk_gated_delta_rule, recurrent_gated_delta_rule} directly
    # using our NPU-native chunkwise WY implementation so calibration runs at full NPU Cube
    # speed (~1-2 s/segment instead of 40+ min) even without flash-linear-attention installed.
    def _make_rule_wrapper(obs: LayerCalibrationObserver, _orig_fn: Any):
        chunk_sz = int(args.chunk_size)

        def _wrapped_rule(*r_args, **r_kwargs):
            q = r_kwargs.get("q", r_kwargs.get("query", r_args[0] if len(r_args) > 0 else None))
            k = r_kwargs.get("k", r_kwargs.get("key", r_args[1] if len(r_args) > 1 else None))
            v = r_kwargs.get("v", r_kwargs.get("value", r_args[2] if len(r_args) > 2 else None))
            g = r_kwargs.get("g", r_args[3] if len(r_args) > 3 else None)
            beta = r_kwargs.get("beta", r_args[4] if len(r_args) > 4 else None)
            initial_state = r_kwargs.get("initial_state", None)
            output_final_state = bool(r_kwargs.get("output_final_state", False))
            use_l2 = bool(r_kwargs.get("use_qk_l2norm_in_kernel", True))
            scale = r_kwargs.get("scale", None)

            with torch.no_grad():
                out, final_state = obs.observe_and_forward_chunked(
                    q=q,
                    k=k,
                    v=v,
                    log_decay=g,
                    beta=beta,
                    initial_state=initial_state,
                    scale=scale,
                    use_qk_l2norm_in_kernel=use_l2,
                    chunk_size=chunk_sz,
                )
            return out, (final_state if output_final_state else None)

        return _wrapped_rule

    # Fallback kwarg-safe forward pre-hook for custom modules without chunk_gated_delta_rule attr
    def _make_fallback_pre_hook(name: str, mod: torch.nn.Module):
        obs = observers[name]
        num_k_heads = int(getattr(mod, "num_k_heads", 16))
        num_v_heads = int(mod.A_log.shape[0])
        head_k_dim = int(getattr(mod, "head_k_dim", 128))
        head_v_dim = int(getattr(mod, "head_v_dim", 128))
        gqa = num_v_heads // num_k_heads

        def _pre_hook(_module, hook_args, hook_kwargs):
            hidden_states = (
                hook_kwargs["hidden_states"]
                if "hidden_states" in hook_kwargs
                else hook_args[0]
            )
            with torch.no_grad():
                bsz, seq_len, _ = hidden_states.shape
                if hasattr(mod, "in_proj_qkv"):
                    mixed_qkv = mod.in_proj_qkv(hidden_states)
                    b_raw = mod.in_proj_b(hidden_states) if hasattr(mod, "in_proj_b") else None
                    a_raw = mod.in_proj_a(hidden_states) if hasattr(mod, "in_proj_a") else None
                    if b_raw is None or a_raw is None:
                        ba = mod.in_proj_ba(hidden_states)
                        b_raw, a_raw = ba.chunk(2, dim=-1)
                else:
                    qkvz = mod.in_proj_qkvz(hidden_states)
                    qkv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
                    mixed_qkv = qkvz[..., :qkv_dim]
                    ba = mod.in_proj_ba(hidden_states)
                    b_raw, a_raw = ba.chunk(2, dim=-1)

                conv_in = mixed_qkv.transpose(1, 2)
                conv_out = mod.conv1d(conv_in)[..., :seq_len].transpose(1, 2)
                conv_out = torch.nn.functional.silu(conv_out)

                k_dim_total = num_k_heads * head_k_dim
                v_dim_total = num_v_heads * head_v_dim
                q, k, v = conv_out.split([k_dim_total, k_dim_total, v_dim_total], dim=-1)
                q = q.view(bsz, seq_len, num_k_heads, head_k_dim).repeat_interleave(gqa, dim=2)
                k = k.view(bsz, seq_len, num_k_heads, head_k_dim).repeat_interleave(gqa, dim=2)
                v = v.view(bsz, seq_len, num_v_heads, head_v_dim)

                u = a_raw.float() + mod.dt_bias.float()
                log_decay = -mod.A_log.float().exp() * torch.nn.functional.softplus(u)
                beta = torch.sigmoid(b_raw.float())

                obs.observe_sequence(q, k, v, log_decay, beta, scale=head_k_dim**-0.5)

        return _pre_hook

    wrapped_rule_count = 0
    for name, mod in gdn_modules.items():
        if hasattr(mod, "chunk_gated_delta_rule") or hasattr(mod, "recurrent_gated_delta_rule"):
            for attr in ("chunk_gated_delta_rule", "recurrent_gated_delta_rule"):
                if hasattr(mod, attr):
                    orig_fn = getattr(mod, attr)
                    originals.append((mod, attr, orig_fn))
                    setattr(mod, attr, _make_rule_wrapper(observers[name], orig_fn))
            wrapped_rule_count += 1
        else:
            hooks.append(
                mod.register_forward_pre_hook(_make_fallback_pre_hook(name, mod), with_kwargs=True)
            )
    print(
        f"[stepquant-ascend] Attached observers ({wrapped_rule_count} native delta-rule wrappers, "
        f"{len(hooks)} fallback kwarg pre-hooks)."
    )

    first_dev = next(model.parameters()).device
    try:
        with torch.no_grad():
            for seg_idx, seg_ids in enumerate(token_segments):
                t0 = time.perf_counter()
                model(input_ids=seg_ids.to(first_dev), use_cache=False)
                dt = time.perf_counter() - t0
                print(
                    f"[stepquant-ascend] Calibration segment {seg_idx + 1}/{len(token_segments)} "
                    f"({seg_ids.shape[1]} tokens) done in {dt:.2f}s."
                )
    finally:
        for h in hooks:
            h.remove()
        for mod, attr, orig_fn in reversed(originals):
            setattr(mod, attr, orig_fn)

    statistics = {name: obs.export() for name, obs in observers.items()}
    if args.statistics_output:
        torch.save(
            {"statistics_version": 1, "statistics": statistics},
            args.statistics_output,
        )
        print(f"[stepquant-ascend] Saved raw calibration statistics to {args.statistics_output}.")

    max_shard_bytes: int | None = None
    if args.max_shard_kib is not None:
        max_shard_bytes = int(args.max_shard_kib) * 1024
    elif args.target_block_size is not None:
        # Qwen3.8-27B TP=4: K_token = 512 B (head_dim=256, 1 KV head/rank, BF16)
        max_shard_bytes = int(args.target_block_size) * int(args.attn_k_token_bytes)

    print(
        f"[stepquant-ascend] Running Lifetime-Aware DP allocation "
        f"(bits={args.bits}, pivots={args.pivots}, horizon={args.horizon}, "
        f"tp={args.tp_size}, max_shard_bytes={max_shard_bytes}) ..."
    )
    plans, settings = fit_gdn_plans_from_statistics(
        statistics=statistics,
        nominal_bits=args.bits,
        pivots=args.pivots,
        horizon=args.horizon,
        value_group_size=args.value_group_size,
        device=args.fit_device,
        tp_size=args.tp_size,
        max_shard_bytes=max_shard_bytes,
    )
    save_plan_artifact(args.output, plans, settings)
    print(f"[stepquant-ascend] Saved calibrated STEPQuant plan to {args.output}.")


def _cmd_inspect_plan(args: argparse.Namespace) -> None:
    plans_by_layer, settings = load_plan_artifact(args.plan)
    bit_hist: Counter[int] = Counter()
    total_heads = 0
    shard_rows: list[tuple[int, int, int, dict[int, int]]] = []
    for l_idx, plan in sorted(plans_by_layer.items()):
        widths = [int(b) for b in plan.bits[:, 0].tolist()]
        bit_hist.update(widths)
        total_heads += len(widths)
        local_h = len(widths) // args.tp_size
        for r in range(args.tp_size):
            sh = widths[r * local_h : (r + 1) * local_h]
            sb = shard_page_bytes(sh, head_k_dim=plan.bits.shape[1], head_v_dim=128, value_group_size=plan.value_group_size)
            shard_rows.append((sb, l_idx, r, dict(sorted(Counter(sh).items()))))

    max_bytes, stats = compute_global_max_page_bytes(
        plans_by_layer, tp_size=args.tp_size, head_v_dim=128
    )
    k_chunk = 128 * int(args.attn_k_token_bytes)
    proj_bs = 128 * max(1, (max_bytes + k_chunk - 1) // k_chunk)
    over_384 = sum(1 for sb, *_ in shard_rows if sb > 384 * int(args.attn_k_token_bytes))
    over_512 = sum(1 for sb, *_ in shard_rows if sb > 512 * int(args.attn_k_token_bytes))

    print(f"Plan file            : {args.plan}")
    print(f"GDN layers           : {len(plans_by_layer)}")
    print(f"Total heads          : {total_heads}")
    print(f"Bit histogram        : {dict(sorted(bit_hist.items()))}")
    print(f"Settings             : {settings}")
    print(f"TP size              : {args.tp_size}")
    print(f"Avg shard page       : {stats['avg_page_bytes']:.0f} B ({stats['avg_page_bytes']/1024:.2f} KiB)")
    print(f"Max aligned page     : {max_bytes} B ({max_bytes/1024:.2f} KiB)")
    print(f"Dense FP32 page      : {stats['dense_fp32_page_bytes']:.0f} B ({stats['dense_fp32_page_bytes']/1024:.2f} KiB)")
    print(f"Compact compression  : {stats['compact_compression_ratio']:.2f}x")
    print(f"Padded compression   : {stats['padded_compression_ratio']:.2f}x")
    print(f"Hybrid block_size    : {proj_bs} tokens (shards >384tok: {over_384}/{len(shard_rows)}, >512tok: {over_512}/{len(shard_rows)})")
    shard_rows.sort(reverse=True)
    print("Top-8 heaviest (layer, tp_rank) shards:")
    for sb, l_idx, r, hist in shard_rows[:8]:
        print(f"  layer={l_idx:2d} rank={r}: {sb:6d} B ({sb/1024:6.2f} KiB) bits={hist}")


def _cmd_rebalance_plan(args: argparse.Namespace) -> None:
    max_shard_bytes = (
        int(args.max_shard_kib) * 1024
        if args.max_shard_kib is not None
        else int(args.target_block_size) * int(args.attn_k_token_bytes)
    )
    if args.statistics:
        raw = torch.load(args.statistics, map_location="cpu", weights_only=True)
        statistics = raw["statistics"] if isinstance(raw, dict) and "statistics" in raw else raw
        plans_by_name, settings = fit_gdn_plans_from_statistics(
            statistics=statistics,
            nominal_bits=args.bits,
            pivots=args.pivots,
            horizon=args.horizon,
            value_group_size=args.value_group_size,
            device=args.fit_device,
            tp_size=args.tp_size,
            max_shard_bytes=max_shard_bytes,
        )
        save_plan_artifact(args.output, plans_by_name, settings)
        print(
            f"[stepquant-ascend] Re-ran exact shard-capped DP from {args.statistics} -> {args.output} "
            f"(max_shard_bytes={settings.get('actual_max_shard_bytes')}/{max_shard_bytes}, "
            f"repaired={settings.get('shards_repaired')})."
        )
        return

    payload = torch.load(args.plan, map_location="cpu", weights_only=True)
    plans_by_layer, settings = load_plan_artifact(args.plan)
    # Preserve original module names from the input .pt artifact
    layer_to_name = {}
    for mod_name in payload["plans"].keys():
        from .calibration import extract_layer_index

        layer_to_name[extract_layer_index(mod_name)] = mod_name

    new_plans, report = rebalance_plan_shards(
        layer_plans=plans_by_layer,
        tp_size=args.tp_size,
        max_shard_bytes=max_shard_bytes,
        head_v_dim=128,
    )
    new_plans_by_name = {layer_to_name[idx]: plan for idx, plan in sorted(new_plans.items())}
    new_settings = {**settings, "rebalance": {k: v for k, v in report.items() if k != "touched_shards"}}
    save_plan_artifact(args.output, new_plans_by_name, new_settings)

    k_chunk = 128 * int(args.attn_k_token_bytes)
    bs_before = 128 * max(1, (report["before_max_shard_bytes"] + k_chunk - 1) // k_chunk)
    bs_after = 128 * max(1, (report["after_max_shard_bytes"] + k_chunk - 1) // k_chunk)
    print(f"[stepquant-ascend] Rebalanced plan saved to {args.output}")
    print(
        f"  Max shard bytes : {report['before_max_shard_bytes']} B -> {report['after_max_shard_bytes']} B "
        f"(target <= {max_shard_bytes} B)"
    )
    print(f"  Hybrid block_sz : {bs_before} tokens -> {bs_after} tokens")
    print(
        f"  Shards touched  : {report['shards_rebalanced']} "
        f"(int_steps={report['downgraded_integer_steps']}, "
        f"pivots_moved={report['displaced_pivots']}, pivots_rehomed={report['rehomed_pivots']}, "
        f"reinvested_bits={report['reinvested_bits']})"
    )


def _cmd_verify_npu(args: argparse.Namespace) -> None:
    import torch_npu  # noqa: F401

    device = torch.device(args.device)
    torch.npu.set_device(device)
    has_ext = load_ascendc_extension()
    print(f"[stepquant-ascend] Device={device}, Ascend C extension loaded={has_ext}")
    if not has_ext:
        raise RuntimeError("Compiled _stepquant_ascend_C extension is not loaded; run scripts/build.sh first.")

    torch.manual_seed(42)
    h_v = 12
    h_k = 4
    k_dim = 128
    v_dim = 128
    bsz = args.batch_size
    num_blocks = bsz + 8

    # Select bit-width profile:
    # - mixed : all 5 formats (INT2/4/6/8 + FP16 pivot) for full codec verification
    # - qwen6 : realistic Qwen3.8-27B 6-bit TP4 shard (zero INT2 heads)
    # - qwen4 : realistic Qwen3.8-27B 4-bit TP4 shard (INT2/4/6 + FP16 pivot)
    profile_map = {
        "mixed": [2, 4, 4, 6, 6, 6, 6, 6, 8, 8, 8, 16],
        "qwen6": [4, 4, 6, 6, 6, 6, 6, 6, 8, 8, 8, 16],
        "qwen4": [2, 2, 4, 4, 4, 4, 4, 4, 6, 6, 6, 16],
    }
    widths = profile_map[args.profile]
    bits = torch.tensor(widths, dtype=torch.int64)[:, None].expand(h_v, k_dim).clone()
    impact = torch.exp(torch.randn(h_v, k_dim) * 0.25)
    impact = impact / impact.log().mean(dim=-1, keepdim=True).exp()
    plan = QuantizationPlan("gdn", bits, impact, value_group_size=32)
    layout = build_ascend_page_layout(plan, head_v_dim=v_dim)
    head_bits, head_code_off, head_row_off, head_col_off, imp_dev = layout.to_device_tensors(device)
    print(f"[verify] Profile={args.profile}, widths={widths}, page={layout.page_bytes} B")

    dense_init = torch.randn((bsz, h_v, k_dim, v_dim), dtype=torch.float32, device=device) * 0.5
    state_indices = torch.arange(1, bsz + 1, dtype=torch.int32, device=device)

    pages_npu = torch.zeros((num_blocks, layout.page_bytes), dtype=torch.uint8, device=device)
    pages_ref = torch.zeros((num_blocks, layout.page_bytes), dtype=torch.uint8, device=device)

    # 1. Encode / Decode parity check
    stepquant_encode_state(
        dense_init, pages_npu, state_indices,
        head_bits, head_code_off, head_row_off, head_col_off, imp_dev,
        value_group_size=32, use_ascendc=True,
    )
    ref_encode_state(dense_init, pages_ref, state_indices, layout)

    dec_npu = stepquant_decode_state(
        pages_npu, state_indices, None,
        head_bits, head_code_off, head_row_off, head_col_off,
        head_k_dim=k_dim, head_v_dim=v_dim, value_group_size=32,
        out_dtype=torch.float32, use_ascendc=True,
    )
    dec_ref = ref_decode_state(pages_ref, state_indices, None, layout, out_dtype=torch.float32)
    _, _, _, _, ref_fit_recon = fit_state(dense_init, plan)

    enc_dec_diff = (dec_npu - dec_ref).abs().max().item()
    enc_dec_mean = (dec_npu - dec_ref).abs().mean().item()
    fit_diff = (dec_npu - ref_fit_recon).abs().max().item()
    print(f"[verify] Encode/Decode max abs diff vs PyTorch ref : {enc_dec_diff:.6e} (mean={enc_dec_mean:.6e})")
    print(f"[verify] Encode/Decode max abs diff vs fit_state   : {fit_diff:.6e}")
    pages_npu_cpu = pages_npu.detach().cpu()
    pages_ref_cpu = pages_ref.detach().cpu()
    slots_cpu = state_indices.detach().cpu().tolist()
    for b_val in (2, 4, 6, 8, 16):
        h_mask = [i for i, bw in enumerate(widths) if bw == b_val]
        if not h_mask:
            continue
        dn = dec_npu[:, h_mask]
        dr = dec_ref[:, h_mask]
        orig = dense_init[:, h_mask]
        ref_mse = (dr - orig).square().mean().item()
        npu_mse = (dn - orig).square().mean().item()
        disc_mse = (dn - dr).square().mean().item()
        deq_mm = ((dn - dr).abs() > (3e-4 + 2e-3 * dr.abs())).float().mean().item() * 100.0
        if b_val == 16:
            code_mm = (dn != dr).float().mean().item() * 100.0
        else:
            c_bytes = (k_dim * v_dim * b_val) // 8
            cm, ct = 0, 0
            for s_slot in slots_cpu[: min(16, len(slots_cpu))]:
                for hi in h_mask:
                    c_off = layout.head_code_offsets[hi]
                    zn = ref_unpack_flat_quarter(pages_npu_cpu[s_slot, c_off : c_off + c_bytes], b_val)
                    zr = ref_unpack_flat_quarter(pages_ref_cpu[s_slot, c_off : c_off + c_bytes], b_val)
                    cm += int((zn != zr).sum().item())
                    ct += zn.numel()
            code_mm = (cm / max(ct, 1)) * 100.0
        print(
            f"[verify]   bits={b_val:2d}: max_diff={(dn - dr).abs().max().item():.3e}, "
            f"code_mm={code_mm:.4f}%, deq_mm={deq_mm:.4f}%, "
            f"disc_mse/ref_mse={disc_mse / max(ref_mse, 1e-12):.3e}, npu_mse/ref_mse={npu_mse / max(ref_mse, 1e-12):.6f}"
        )

    # 2. Recurrent decode step parity check (same-page kernel parity matching STEPQuant/tests/test_fused_cuda.py,
    #    plus end-to-end encode+decode parity for full transparency)
    q_raw = torch.randn(bsz, h_k, k_dim, dtype=torch.bfloat16, device=device) * 2.5
    k_raw = torch.randn(bsz, h_k, k_dim, dtype=torch.bfloat16, device=device) * 2.5
    q = torch.nn.functional.normalize(q_raw.float(), p=2, dim=-1).to(torch.bfloat16)
    k = torch.nn.functional.normalize(k_raw.float(), p=2, dim=-1).to(torch.bfloat16)
    v = torch.randn(bsz, h_v, v_dim, dtype=torch.bfloat16, device=device)
    g = -torch.rand(bsz, h_v, dtype=torch.float32, device=device) * 0.2
    beta = torch.sigmoid(torch.randn(bsz, h_v, dtype=torch.bfloat16, device=device))
    seq_lens = torch.tensor([0] + [1] * bsz, dtype=torch.int32, device=device)
    scale = k_dim**-0.5

    # 2a. Same-page recurrent readout parity (isolates recurrent kernel from prefill midpoint ties)
    pages_npu_sp = pages_npu.clone()
    pages_ref_sp = pages_npu.clone()
    out_npu = stepquant_recurrent_gdn(
        q, k, v, g, beta, pages_npu_sp, seq_lens, state_indices,
        head_bits, head_code_off, head_row_off, head_col_off, imp_dev,
        scale=scale, value_group_size=32, use_ascendc=True, use_qk_l2norm=False,
    )
    out_ref = ref_recurrent_gdn(
        q, k, v, g, beta, pages_ref_sp, seq_lens, state_indices,
        None, layout, scale=scale, use_qk_l2norm=False,
    )
    out_diff = (out_npu.float() - out_ref.float()).abs().max().item()
    print(f"[verify] Recurrent readout max abs diff vs ref     : {out_diff:.6e}")

    pages_npu_l2 = pages_npu.clone()
    pages_ref_l2 = pages_npu.clone()
    out_npu_l2 = stepquant_recurrent_gdn(
        q_raw, k_raw, v, g, beta, pages_npu_l2, seq_lens, state_indices,
        head_bits, head_code_off, head_row_off, head_col_off, imp_dev,
        scale=scale, value_group_size=32, use_ascendc=True, use_qk_l2norm=True,
    )
    out_ref_l2 = ref_recurrent_gdn(
        q_raw, k_raw, v, g, beta, pages_ref_l2, seq_lens, state_indices,
        None, layout, scale=scale, use_qk_l2norm=True,
    )
    out_l2_diff = (out_npu_l2.float() - out_ref_l2.float()).abs().max().item()
    print(f"[verify] Fused-L2Norm readout max abs diff vs ref  : {out_l2_diff:.6e}")

    # 2a-2. Fused GDN gating (A_log, a, b, dt_bias) & Dual-Stream bit-exact parity check
    a_raw = torch.randn(bsz, h_v, dtype=torch.bfloat16, device=device) * 1.5
    b_raw = torch.randn(bsz, h_v, dtype=torch.bfloat16, device=device) * 1.5
    a_log = torch.randn(h_v, dtype=torch.float32, device=device) * 0.5 - 1.0
    dt_bias = torch.randn(h_v, dtype=torch.float32, device=device) * 0.5
    pages_fg = pages_npu.clone()
    pages_fg_ref = pages_npu.clone()
    out_fg = stepquant_recurrent_gdn(
        q_raw, k_raw, v, a_raw, b_raw, pages_fg, seq_lens, state_indices,
        head_bits, head_code_off, head_row_off, head_col_off, imp_dev,
        scale=scale, value_group_size=32, use_ascendc=True, use_qk_l2norm=True,
        a_log=a_log, dt_bias=dt_bias,
    )
    out_fg_ref = ref_recurrent_gdn(
        q_raw, k_raw, v, a_raw, b_raw, pages_fg_ref, seq_lens, state_indices,
        None, layout, scale=scale, use_qk_l2norm=True,
        a_log=a_log, dt_bias=dt_bias,
    )
    fg_diff = (out_fg.float() - out_fg_ref.float()).abs().max().item()
    print(f"[verify] Fused-Gating+L2 readout max abs diff      : {fg_diff:.6e}")

    if has_dual_stream_ops():
        decay_stride = compute_decay_stride(h_v)
        delta_buf = torch.empty((bsz, h_v, v_dim), dtype=torch.float32, device=device)
        k_norm_buf = torch.empty((bsz, h_k, k_dim), dtype=torch.float32, device=device)
        decay_buf = torch.empty((bsz, decay_stride), dtype=torch.float32, device=device)
        pages_ds = pages_npu.clone()
        wb_stream = torch.npu.Stream(device=device)
        main_stream = torch.npu.current_stream()
        out_ds = stepquant_recurrent_readout(
            q_raw, k_raw, v, a_raw, b_raw, pages_ds, seq_lens, state_indices,
            head_bits, head_code_off, head_row_off, head_col_off,
            delta_buf, k_norm_buf, decay_buf,
            scale=scale, value_group_size=32, use_qk_l2norm=True,
            a_log=a_log, dt_bias=dt_bias,
        )
        ev = main_stream.record_event()
        with torch.npu.stream(wb_stream):
            wb_stream.wait_event(ev)
            stepquant_recurrent_writeback(
                delta_buf, k_norm_buf, decay_buf, pages_ds, seq_lens, state_indices,
                head_bits, head_code_off, head_row_off, head_col_off, imp_dev,
                value_group_size=32,
            )
        main_stream.wait_stream(wb_stream)
        torch.npu.synchronize()
        ds_out_diff = (out_ds.float() - out_fg.float()).abs().max().item()
        ds_page_mismatches = int((pages_ds != pages_fg).sum().item())
        print(
            f"[verify] Dual-Stream vs Single-Stream parity       : "
            f"out_diff={ds_out_diff:.6e}, page_byte_mismatches={ds_page_mismatches}"
        )

    # 2b. End-to-end encode+recurrent parity (pages_npu vs pages_ref, includes prefill tie flips)
    out_ref_e2e = ref_recurrent_gdn(
        q_raw, k_raw, v, g, beta, pages_ref.clone(), seq_lens, state_indices,
        None, layout, scale=scale, use_qk_l2norm=True,
    )
    out_e2e_diff = (out_npu_l2.float() - out_ref_e2e.float()).abs().max().item()
    print(f"[verify] End-to-end encode+readout diff (info)     : {out_e2e_diff:.6e}")

    # 3. Benchmark Ascend C recurrent step latency (fused L2 norm path used in serving)
    dev_idx = device.index if device.index is not None else 0
    aiv_num = get_device_aiv_num(dev_idx)
    if aiv_num is not None:
        blk_dim = min(aiv_num, bsz * h_v)
        max_heads = (bsz * h_v + blk_dim - 1) // blk_dim
        print(f"[bench]  Device AIV cores={aiv_num}, block_dim={blk_dim}, max_heads/core={max_heads}")
    def _bench_profile(label: str, prof_widths: list[int]) -> None:
        p_bits = torch.tensor(prof_widths, dtype=torch.int64)[:, None].expand(h_v, k_dim).clone()
        p_plan = QuantizationPlan("gdn", p_bits, impact, value_group_size=32)
        p_layout = build_ascend_page_layout(p_plan, head_v_dim=v_dim)
        p_hb, p_hco, p_hro, p_hcol, p_imp = p_layout.to_device_tensors(device)
        p_pages = torch.zeros((num_blocks, p_layout.page_bytes), dtype=torch.uint8, device=device)
        stepquant_encode_state(
            dense_init, p_pages, state_indices, p_hb, p_hco, p_hro, p_hcol, p_imp,
            value_group_size=32, use_ascendc=True,
        )
        for _ in range(10):
            stepquant_recurrent_gdn(
                q_raw, k_raw, v, a_raw, b_raw, p_pages, seq_lens, state_indices,
                p_hb, p_hco, p_hro, p_hcol, p_imp,
                scale=scale, value_group_size=32, use_ascendc=True, use_qk_l2norm=True,
                a_log=a_log, dt_bias=dt_bias,
            )
        torch.npu.synchronize()
        iters = args.iters
        t0 = time.perf_counter()
        for _ in range(iters):
            stepquant_recurrent_gdn(
                q_raw, k_raw, v, a_raw, b_raw, p_pages, seq_lens, state_indices,
                p_hb, p_hco, p_hro, p_hcol, p_imp,
                scale=scale, value_group_size=32, use_ascendc=True, use_qk_l2norm=True,
                a_log=a_log, dt_bias=dt_bias,
            )
        torch.npu.synchronize()
        avg_us = (time.perf_counter() - t0) * 1e6 / iters
        total_bytes = (2 * p_layout.page_bytes + (2 * h_k * k_dim + 2 * h_v * v_dim) * 2 + h_v * 4) * bsz
        bw_gbs = (total_bytes / 1e9) / (avg_us / 1e6)
        print(
            f"[bench]  [{label:5s}] Fused (1-stream) B={bsz}, page={p_layout.page_bytes} B -> "
            f"{avg_us:.2f} us/layer ({avg_us * 48 / 1000:.2f} ms / 48 layers, eff BW={bw_gbs:.1f} GB/s)"
        )

        if has_dual_stream_ops():
            d_stride = compute_decay_stride(h_v)
            b_delta = torch.empty((bsz, h_v, v_dim), dtype=torch.float32, device=device)
            b_knorm = torch.empty((bsz, h_k, k_dim), dtype=torch.float32, device=device)
            b_decay = torch.empty((bsz, d_stride), dtype=torch.float32, device=device)
            for _ in range(10):
                stepquant_recurrent_readout(
                    q_raw, k_raw, v, a_raw, b_raw, p_pages, seq_lens, state_indices,
                    p_hb, p_hco, p_hro, p_hcol, b_delta, b_knorm, b_decay,
                    scale=scale, value_group_size=32, use_qk_l2norm=True,
                    a_log=a_log, dt_bias=dt_bias,
                )
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                stepquant_recurrent_readout(
                    q_raw, k_raw, v, a_raw, b_raw, p_pages, seq_lens, state_indices,
                    p_hb, p_hco, p_hro, p_hcol, b_delta, b_knorm, b_decay,
                    scale=scale, value_group_size=32, use_qk_l2norm=True,
                    a_log=a_log, dt_bias=dt_bias,
                )
            torch.npu.synchronize()
            ro_us = (time.perf_counter() - t0) * 1e6 / iters

            for _ in range(10):
                stepquant_recurrent_writeback(
                    b_delta, b_knorm, b_decay, p_pages, seq_lens, state_indices,
                    p_hb, p_hco, p_hro, p_hcol, p_imp, value_group_size=32,
                )
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                stepquant_recurrent_writeback(
                    b_delta, b_knorm, b_decay, p_pages, seq_lens, state_indices,
                    p_hb, p_hco, p_hro, p_hcol, p_imp, value_group_size=32,
                )
            torch.npu.synchronize()
            wb_us = (time.perf_counter() - t0) * 1e6 / iters
            wb_28_us = None
            cap_cores = max(1, (int(aiv_num or 40) * 7) // 10)
            for _ in range(10):
                stepquant_recurrent_writeback(
                    b_delta, b_knorm, b_decay, p_pages, seq_lens, state_indices,
                    p_hb, p_hco, p_hro, p_hcol, p_imp, value_group_size=32, max_blocks=cap_cores,
                )
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                stepquant_recurrent_writeback(
                    b_delta, b_knorm, b_decay, p_pages, seq_lens, state_indices,
                    p_hb, p_hco, p_hro, p_hcol, p_imp, value_group_size=32, max_blocks=cap_cores,
                )
            torch.npu.synchronize()
            wb_28_us = (time.perf_counter() - t0) * 1e6 / iters
            print(
                f"[bench]  [{label:5s}] Dual-Stream      B={bsz} -> "
                f"readout(crit)={ro_us:.2f} us/layer ({ro_us * 48 / 1000:.2f} ms/48L), "
                f"writeback(bg,full)={wb_us:.2f} us, writeback(bg,{cap_cores}c)={wb_28_us:.2f} us"
            )

            # Synthetic 1-layer Qwen3.8-27B TP4 AIC/AIV overlap microbenchmark
            # (self.norm [AIV] -> out_proj [Cube] -> post_ln [AIV] -> gate_up [Cube] -> silu*mul [AIV] -> down [Cube])
            if label == "qwen6":
                wb_s = torch.npu.Stream(device=device)
                m_s = torch.npu.current_stream()
                x_attn = torch.randn((bsz, h_v * v_dim), dtype=torch.bfloat16, device=device)
                z_gate = torch.randn((bsz, h_v * v_dim), dtype=torch.bfloat16, device=device)
                w_out = torch.randn((h_v * v_dim, 5120), dtype=torch.bfloat16, device=device)
                w_gu = torch.randn((5120, 8704), dtype=torch.bfloat16, device=device)
                w_dn = torch.randn((4352, 5120), dtype=torch.bfloat16, device=device)
                ln_w = torch.ones((5120,), dtype=torch.bfloat16, device=device)

                def _run_norm(y_in: torch.Tensor) -> torch.Tensor:
                    y_f = y_in.reshape(bsz, h_v * v_dim)
                    rms = torch.rsqrt(y_f.float().square().mean(dim=-1, keepdim=True) + 1e-6).to(torch.bfloat16)
                    return y_f * rms * torch.nn.functional.silu(z_gate)

                def _run_out_and_mlp(normed: torch.Tensor) -> torch.Tensor:
                    h = torch.matmul(normed, w_out)
                    rms2 = torch.rsqrt(h.float().square().mean(dim=-1, keepdim=True) + 1e-6).to(torch.bfloat16)
                    h_ln = h * rms2 * ln_w
                    gu = torch.matmul(h_ln, w_gu)
                    g1, g2 = gu.chunk(2, dim=-1)
                    act = torch.nn.functional.silu(g1) * g2
                    return torch.matmul(act, w_dn)

                def _time_mode(name: str, fn) -> float:
                    for _ in range(5):
                        fn()
                    torch.npu.synchronize()
                    t_s = time.perf_counter()
                    for _ in range(iters):
                        fn()
                    torch.npu.synchronize()
                    us = (time.perf_counter() - t_s) * 1e6 / iters
                    return us

                def _mode_single():
                    y = stepquant_recurrent_gdn(
                        q_raw, k_raw, v, a_raw, b_raw, p_pages, seq_lens, state_indices,
                        p_hb, p_hco, p_hro, p_hcol, p_imp,
                        scale=scale, value_group_size=32, use_ascendc=True, use_qk_l2norm=True,
                        a_log=a_log, dt_bias=dt_bias,
                    )
                    _run_out_and_mlp(_run_norm(y))

                def _mode_dual_before_norm(mb: int):
                    y = stepquant_recurrent_readout(
                        q_raw, k_raw, v, a_raw, b_raw, p_pages, seq_lens, state_indices,
                        p_hb, p_hco, p_hro, p_hcol, b_delta, b_knorm, b_decay,
                        scale=scale, value_group_size=32, use_qk_l2norm=True,
                        a_log=a_log, dt_bias=dt_bias,
                    )
                    ev0 = m_s.record_event()
                    with torch.npu.stream(wb_s):
                        wb_s.wait_event(ev0)
                        stepquant_recurrent_writeback(
                            b_delta, b_knorm, b_decay, p_pages, seq_lens, state_indices,
                            p_hb, p_hco, p_hro, p_hcol, p_imp, value_group_size=32, max_blocks=mb,
                        )
                    _run_out_and_mlp(_run_norm(y))
                    m_s.wait_stream(wb_s)

                def _mode_dual_after_norm(mb: int):
                    y = stepquant_recurrent_readout(
                        q_raw, k_raw, v, a_raw, b_raw, p_pages, seq_lens, state_indices,
                        p_hb, p_hco, p_hro, p_hcol, b_delta, b_knorm, b_decay,
                        scale=scale, value_group_size=32, use_qk_l2norm=True,
                        a_log=a_log, dt_bias=dt_bias,
                    )
                    normed = _run_norm(y)
                    ev0 = m_s.record_event()
                    with torch.npu.stream(wb_s):
                        wb_s.wait_event(ev0)
                        stepquant_recurrent_writeback(
                            b_delta, b_knorm, b_decay, p_pages, seq_lens, state_indices,
                            p_hb, p_hco, p_hro, p_hcol, p_imp, value_group_size=32, max_blocks=mb,
                        )
                    _run_out_and_mlp(normed)
                    m_s.wait_stream(wb_s)

                t_single = _time_mode("single", _mode_single)
                t_pre40 = _time_mode("pre40", lambda: _mode_dual_before_norm(0))
                t_post40 = _time_mode("post40", lambda: _mode_dual_after_norm(0))
                t_post_cap = _time_mode("post_cap", lambda: _mode_dual_after_norm(cap_cores))
                t_post_half = _time_mode("post_half", lambda: _mode_dual_after_norm(max(1, int(aiv_num or 40) // 2)))
                print(
                    f"[bench]  [AIC||AIV 1-layer B={bsz}] "
                    f"1-stream={t_single:.1f} us | "
                    f"pre-norm(40c)={t_pre40:.1f} us | "
                    f"post-norm(40c)={t_post40:.1f} us | "
                    f"post-norm({cap_cores}c)={t_post_cap:.1f} us ({(t_single - t_post_cap) / t_single * 100:+.1f}%) | "
                    f"post-norm({max(1, int(aiv_num or 40) // 2)}c)={t_post_half:.1f} us"
                )

    _bench_profile(args.profile, widths)
    if args.profile == "mixed":
        _bench_profile("qwen6", profile_map["qwen6"])


def main() -> None:
    parser = argparse.ArgumentParser(prog="stepquant-ascend", description="STEPQuant CLI for vLLM-Ascend")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Run offline WikiText-2 calibration on Qwen3.8-27B")
    p_cal.add_argument("--model", required=True, help="Path to HF model directory")
    p_cal.add_argument("--output", required=True, help="Output .pt plan path")
    p_cal.add_argument("--statistics-output", default=None, help="Optional raw statistics .pt output")
    p_cal.add_argument("--bits", type=int, default=6, choices=[4, 6])
    p_cal.add_argument("--pivots", type=int, default=32)
    p_cal.add_argument("--horizon", type=int, default=2048)
    p_cal.add_argument("--value-group-size", type=int, default=32)
    p_cal.add_argument("--segments", type=int, default=32)
    p_cal.add_argument("--seq-len", type=int, default=2048)
    p_cal.add_argument("--chunk-size", type=int, default=64, help="Chunk size (power of 2) for NPU-native WY calibration")
    p_cal.add_argument("--sample-every", type=int, default=8)
    p_cal.add_argument("--max-snapshots", type=int, default=64)
    p_cal.add_argument("--seed", type=int, default=0)
    p_cal.add_argument("--calibration-file", default=None, help="Offline local UTF-8 text file (optional)")
    p_cal.add_argument("--tp-size", type=int, default=4, help="Target TP size for optional shard-budget cap")
    p_cal.add_argument("--target-block-size", type=int, default=None, help="Optional target hybrid block_size (e.g. 384 or 512)")
    p_cal.add_argument("--max-shard-kib", type=int, default=None, help="Explicit max KiB per (layer, tp_rank) shard")
    p_cal.add_argument("--attn-k-token-bytes", type=int, default=512, help="Per-token K cache bytes per TP rank (512 for Qwen3.8-27B TP4)")
    p_cal.add_argument("--device", default="npu:0")
    p_cal.add_argument("--device-map", default="auto")
    p_cal.add_argument("--fit-device", default="npu:0")
    p_cal.add_argument("--trust-remote-code", action="store_true")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_ins = sub.add_parser("inspect-plan", help="Inspect a STEPQuant .pt plan and TP memory budget")
    p_ins.add_argument("--plan", required=True)
    p_ins.add_argument("--tp-size", type=int, default=4)
    p_ins.add_argument("--attn-k-token-bytes", type=int, default=512)
    p_ins.set_defaults(func=_cmd_inspect_plan)

    p_reb = sub.add_parser("rebalance-plan", help="Cap per-TP-shard bytes on a .pt plan to shrink hybrid block_size (e.g. 768->384)")
    p_reb.add_argument("--plan", required=True, help="Existing calibrated .pt plan path")
    p_reb.add_argument("--output", required=True, help="Output rebalanced .pt plan path")
    p_reb.add_argument("--statistics", default=None, help="Optional raw statistics .pt for exact distortion-optimal DP")
    p_reb.add_argument("--tp-size", type=int, default=4)
    p_reb.add_argument("--target-block-size", type=int, default=384, help="Target hybrid block_size (e.g. 384 or 512)")
    p_reb.add_argument("--max-shard-kib", type=int, default=None, help="Override max KiB per TP shard directly")
    p_reb.add_argument("--attn-k-token-bytes", type=int, default=512)
    p_reb.add_argument("--bits", type=int, default=6, choices=[4, 6])
    p_reb.add_argument("--pivots", type=int, default=32)
    p_reb.add_argument("--horizon", type=int, default=2048)
    p_reb.add_argument("--value-group-size", type=int, default=32)
    p_reb.add_argument("--fit-device", default="cpu")
    p_reb.set_defaults(func=_cmd_rebalance_plan)

    p_ver = sub.add_parser("verify-npu", help="Verify Ascend C kernel accuracy and latency on NPU")
    p_ver.add_argument("--device", default="npu:0")
    p_ver.add_argument("--batch-size", type=int, default=128)
    p_ver.add_argument("--iters", type=int, default=50)
    p_ver.add_argument("--profile", default="mixed", choices=["mixed", "qwen6", "qwen4"])
    p_ver.set_defaults(func=_cmd_verify_npu)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
