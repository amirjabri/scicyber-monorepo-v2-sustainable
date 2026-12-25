#!/usr/bin/env python3
"""Verify Ouro-1.4B-Thinking loop hooks: early-exit count, steering window, FP16 logits.

Checks (per AGENTS.md Phase 3):
  * peak VRAM, tok/s and all-finite logits;
  * ``backbone.early_exit_gate`` fires exactly ``total_ut_steps`` (=4) times per
    forward pass (``current_ut = 0, 1, 2, 3``), so Loops 1-2 steered and Loops
    3-4 locked at 0.0 align with the hook schedule;
  * sample ``LatentLoopTelemetry`` and the split think/answer trace.

Runs on CUDA+FP16 (Vega 64 / gfx900) or CPU (smoke only; FP32 on CPU).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    _ROOT / "core/tier0_glyphlang/src",
    _ROOT / "core/tier1_scicyber/src",
    _ROOT / "core/tier2_shamanic_harness/src",
    _ROOT / "apps/dialectic-lab/src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
except ImportError as exc:  # pragma: no cover - environment probe
    print(json.dumps({"ok": False, "reason": f"missing torch/transformers: {exc}"}))
    raise SystemExit(2)

from glyphlang import RecurrentSteeringSchedule  # noqa: E402

from dialectic_lab.ouro_loop_port import (  # noqa: E402
    DEFAULT_EARLY_EXIT_THRESHOLD,
    OuroPyTorchLoopPort,
    split_think_and_answer,
)

PROMPT = (
    "In one sentence: map kula ring exchange onto multi-agent code review, "
    "then output a compact JSON object with keys source_domain and target_domain."
)


def _finite_logits(logits: "torch.Tensor") -> bool:
    return bool(torch.isfinite(logits).all().item())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ByteDance/Ouro-1.4B-Thinking")
    parser.add_argument("--max-new-tokens-generate", type=int, default=64)
    args = parser.parse_args()

    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    # gfx900 requires FP16; CPU fallback is FP32 because fp16 CPU GEMM is unsupported.
    dtype_name = "float16" if cuda else "float32"
    gfx = None
    if cuda:
        try:
            gfx = torch.cuda.get_device_name(0)
        except Exception:  # pragma: no cover - environment probe
            gfx = None

    port = OuroPyTorchLoopPort(
        model_id=args.model,
        device=device,
        dtype_name=dtype_name,
        early_exit_threshold=DEFAULT_EARLY_EXIT_THRESHOLD,
    )

    # --- 1) single forward pass: count early-exit gate fires + logits finite ---
    gate_fires: list[int] = []

    def _count_gate(_module, _inputs, output):
        gate_fires.append(len(gate_fires))
        return output

    handle = port.backbone.early_exit_gate.register_forward_hook(_count_gate)
    encoded = port._encode_prompt(PROMPT)
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            out = port.model(**encoded, use_cache=False)
        forward_s = time.perf_counter() - t0
        logits_ok = _finite_logits(out.logits)
    finally:
        handle.remove()
    ut_steps = len(gate_fires)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 3) if cuda else 0.0

    # --- 2) steered generate_turn with a deterministic synthetic steering axis ---
    torch.manual_seed(0)
    hidden = port.hidden_size
    lo = 8
    hi = 20
    layer_map = {
        layer_idx: torch.randn(hidden, dtype=torch.float32)
        for layer_idx in range(lo, hi + 1)
    }
    port.register_steering_axis("verify_partnership", layer_map)

    schedule = RecurrentSteeringSchedule(
        axis_name="verify_partnership",
        loop_alphas=(0.35, 0.35, 0.0, 0.0),
        min_loops=1,
        max_loops=4,
        layer_start=lo,
        layer_end=hi,
    )
    t1 = time.perf_counter()
    result = port.generate_turn(
        PROMPT,
        schedule,
        max_new_tokens=args.max_new_tokens_generate,
    )
    generate_s = max(time.perf_counter() - t1, 1e-6)
    tok_per_s = round(result.completion_tokens / generate_s, 3)
    thinking, answer = split_think_and_answer(result.text)
    # generate_turn already splits; verify the helper agrees with the payload.
    thinking_from_raw, answer_from_raw = split_think_and_answer(
        f"{result.thinking}{result.text}"
    )

    summary = {
        "ok": bool(ut_steps == port.total_ut_steps and logits_ok),
        "model": args.model,
        "device": device,
        "dtype": str(port.dtype),
        "gpu_name": gfx,
        "peak_vram_gb": peak_vram_gb,
        "rope_buffers_fp32": port.rope_buffers_fp32,
        "early_exit_gate_fires": ut_steps,
        "expected_ut_steps": port.total_ut_steps,
        "logits_finite": logits_ok,
        "forward_seconds": round(forward_s, 4),
        "completion_tokens": result.completion_tokens,
        "tokens_per_second": tok_per_s,
        "steering_schedule": {
            "loop_alphas": list(schedule.loop_alphas),
            "loops_1_2_steered": [a > 0.0 for a in schedule.loop_alphas[:2]],
            "loops_3_4_locked_zero": [a == 0.0 for a in schedule.loop_alphas[2:]],
            "layer_start": schedule.layer_start,
            "layer_end": schedule.layer_end,
        },
        "telemetry": {
            "mean_loop_deltas": list(result.telemetry.mean_loop_deltas),
            "mean_effective_depth": result.telemetry.mean_effective_depth,
            "kv_tokens_used": result.telemetry.kv_tokens_used,
        },
        "trace": {
            "thinking_chars": len(thinking),
            "answer_chars": len(answer),
            "thinking_preview": thinking[:200],
            "answer_preview": answer[:200],
            "helper_agrees": bool(
                thinking == thinking_from_raw and answer == answer_from_raw
            ),
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
