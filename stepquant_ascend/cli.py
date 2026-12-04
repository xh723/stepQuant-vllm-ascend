# Copyright (c) 2026 STEPQuant-vLLM-Ascend Contributors.
# Licensed under the Apache License, Version 2.0.

"""Command-line interface for STEPQuant on vLLM-Ascend."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from .calibration import (
    LayerCalibrationObserver,
    fit_gdn_plans_from_statistics,
    load_plan_artifact,
    save_plan_artifact,
)
from .core import QuantizationPlan, delta_step, fit_state
from .layout import build_ascend_page_layout, compute_global_max_page_bytes
from .ops import (
    load_ascendc_extension,
    ref_decode_state,
    ref_encode_state,
    ref_recurrent_gdn,
    stepquant_decode_state,
    stepquant_encode_state,
    stepquant_recurrent_gdn,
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
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(
            "Salesforce/wikitext",
            "wikitext-2-raw-v1",
            split="train",
        )
        text = "\n\n".join(row["text"] for row in ds if row.get("text", "").strip())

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
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()

    # Locate GatedDeltaNet linear attention modules
    gdn_modules: dict[str, torch.nn.Module] = {}
    observers: dict[str, LayerCalibrationObserver] = {}
    hooks = []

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

    # Hook linear attention inputs by wrapping recurrent / forward projections
    def _make_hook(name: str, mod: torch.nn.Module):
        obs = observers[name]
        num_k_heads = int(getattr(mod, "num_k_heads", 16))
        num_v_heads = int(mod.A_log.shape[0])
        head_k_dim = int(getattr(mod, "head_k_dim", 128))
        head_v_dim = int(getattr(mod, "head_v_dim", 128))
        gqa = num_v_heads // num_k_heads

        def _pre_hook(_module, hook_args):
            hidden_states = hook_args[0]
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

                # Apply causal depthwise conv1d + SiLU matching Qwen3.5/Qwen3.8 GDN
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

    for name, mod in gdn_modules.items():
        hooks.append(mod.register_forward_pre_hook(_make_hook(name, mod)))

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

    statistics = {name: obs.export() for name, obs in observers.items()}
    if args.statistics_output:
        torch.save(
            {"statistics_version": 1, "statistics": statistics},
            args.statistics_output,
        )
        print(f"[stepquant-ascend] Saved raw calibration statistics to {args.statistics_output}.")

    print(
        f"[stepquant-ascend] Running Lifetime-Aware DP allocation "
        f"(bits={args.bits}, pivots={args.pivots}, horizon={args.horizon}) ..."
    )
    plans, settings = fit_gdn_plans_from_statistics(
        statistics=statistics,
        nominal_bits=args.bits,
        pivots=args.pivots,
        horizon=args.horizon,
        value_group_size=args.value_group_size,
        device=args.fit_device,
    )
    save_plan_artifact(args.output, plans, settings)
    print(f"[stepquant-ascend] Saved calibrated STEPQuant plan to {args.output}.")


def _cmd_inspect_plan(args: argparse.Namespace) -> None:
    plans_by_layer, settings = load_plan_artifact(args.plan)
    bit_hist: Counter[int] = Counter()
    total_heads = 0
    for _idx, plan in sorted(plans_by_layer.items()):
        widths = [int(b) for b in plan.bits[:, 0].tolist()]
        bit_hist.update(widths)
        total_heads += len(widths)

    max_bytes, stats = compute_global_max_page_bytes(
        plans_by_layer, tp_size=args.tp_size, head_v_dim=128
    )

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

    # Mixed precision head allocation exercising ALL 5 formats: INT2, INT4, INT6, INT8, FP16 pivot
    widths = [2, 4, 4, 6, 6, 6, 6, 6, 8, 8, 8, 16]
    bits = torch.tensor(widths, dtype=torch.int64)[:, None].expand(h_v, k_dim).clone()
    impact = torch.exp(torch.randn(h_v, k_dim) * 0.25)
    impact = impact / impact.log().mean(dim=-1, keepdim=True).exp()
    plan = QuantizationPlan("gdn", bits, impact, value_group_size=32)
    layout = build_ascend_page_layout(plan, head_v_dim=v_dim)
    head_bits, head_code_off, head_row_off, head_col_off, imp_dev = layout.to_device_tensors(device)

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
    fit_diff = (dec_npu - ref_fit_recon).abs().max().item()
    print(f"[verify] Encode/Decode max abs diff vs PyTorch ref : {enc_dec_diff:.6e}")
    print(f"[verify] Encode/Decode max abs diff vs fit_state   : {fit_diff:.6e}")

    # 2. Recurrent decode step parity check
    q = torch.nn.functional.normalize(torch.randn(bsz, h_k, k_dim, dtype=torch.bfloat16, device=device), p=2, dim=-1)
    k = torch.nn.functional.normalize(torch.randn(bsz, h_k, k_dim, dtype=torch.bfloat16, device=device), p=2, dim=-1)
    v = torch.randn(bsz, h_v, v_dim, dtype=torch.bfloat16, device=device)
    g = -torch.rand(bsz, h_v, dtype=torch.float32, device=device) * 0.2
    beta = torch.sigmoid(torch.randn(bsz, h_v, dtype=torch.bfloat16, device=device))
    seq_lens = torch.tensor([0] + [1] * bsz, dtype=torch.int32, device=device)
    scale = k_dim**-0.5

    out_npu = stepquant_recurrent_gdn(
        q, k, v, g, beta, pages_npu, seq_lens, state_indices,
        head_bits, head_code_off, head_row_off, head_col_off, imp_dev,
        scale=scale, value_group_size=32, use_ascendc=True,
    )
    out_ref = ref_recurrent_gdn(
        q, k, v, g, beta, pages_ref, seq_lens, state_indices,
        None, layout, scale=scale,
    )
    out_diff = (out_npu.float() - out_ref.float()).abs().max().item()
    print(f"[verify] Recurrent readout max abs diff vs ref     : {out_diff:.6e}")

    # 3. Benchmark Ascend C recurrent step latency
    for _ in range(10):
        stepquant_recurrent_gdn(
            q, k, v, g, beta, pages_npu, seq_lens, state_indices,
            head_bits, head_code_off, head_row_off, head_col_off, imp_dev,
            scale=scale, value_group_size=32, use_ascendc=True,
        )
    torch.npu.synchronize()
    iters = args.iters
    t0 = time.perf_counter()
    for _ in range(iters):
        stepquant_recurrent_gdn(
            q, k, v, g, beta, pages_npu, seq_lens, state_indices,
            head_bits, head_code_off, head_row_off, head_col_off, imp_dev,
            scale=scale, value_group_size=32, use_ascendc=True,
        )
    torch.npu.synchronize()
    avg_us = (time.perf_counter() - t0) * 1e6 / iters
    print(f"[bench]  B={bsz}, H_v={h_v}, page={layout.page_bytes} B -> {avg_us:.2f} us/layer ({avg_us * 48 / 1000:.2f} ms / 48 layers)")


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
    p_cal.add_argument("--sample-every", type=int, default=8)
    p_cal.add_argument("--max-snapshots", type=int, default=64)
    p_cal.add_argument("--seed", type=int, default=0)
    p_cal.add_argument("--calibration-file", default=None, help="Offline local UTF-8 text file (optional)")
    p_cal.add_argument("--device", default="npu:0")
    p_cal.add_argument("--device-map", default="auto")
    p_cal.add_argument("--fit-device", default="npu:0")
    p_cal.add_argument("--trust-remote-code", action="store_true")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_ins = sub.add_parser("inspect-plan", help="Inspect a STEPQuant .pt plan and TP memory budget")
    p_ins.add_argument("--plan", required=True)
    p_ins.add_argument("--tp-size", type=int, default=4)
    p_ins.set_defaults(func=_cmd_inspect_plan)

    p_ver = sub.add_parser("verify-npu", help="Verify Ascend C kernel accuracy and latency on NPU")
    p_ver.add_argument("--device", default="npu:0")
    p_ver.add_argument("--batch-size", type=int, default=128)
    p_ver.add_argument("--iters", type=int, default=50)
    p_ver.set_defaults(func=_cmd_verify_npu)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
