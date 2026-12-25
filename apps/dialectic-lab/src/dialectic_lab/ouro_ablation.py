"""Experiment 1: three-way Ouro falsification ablation (Phase 3).

Arms: ``unsteered`` (loop_alphas all zero, plain prompt), ``prompt_only``
(cartridge instruction in the prompt, no steering vectors) and
``per_loop_steered`` (Loops 1-2 steered with the partnership cartridges, Loops
3-4 locked at 0.0).  Each arm answers 10 cross-domain ecological/partnership
prompts; every proposal is validated through GL-HONEST-06 and logged to
``sweeps/ouro_ablation_v1.jsonl``.

``backend="deterministic_fallback"`` runs the whole ablation with zero GPU (it
is explicitly labelled in every record); ``backend="ouro"`` uses the
``OuroPyTorchLoopPort`` when torch/transformers + weights are available.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from glyphlang import (
    AnalogicalGlyphError,
    LatentLoopTelemetry,
    RecurrentSteeringSchedule,
    validate_analogical_glyph,
)

ABLATION_ARMS: tuple[str, ...] = ("unsteered", "prompt_only", "per_loop_steered")
ABLATION_BACKENDS: tuple[str, ...] = ("deterministic_fallback", "ouro")
STEERED_LOOP_ALPHAS: tuple[float, float, float, float] = (0.35, 0.35, 0.0, 0.0)
UNSTEERED_LOOP_ALPHAS: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

CARTRIDGE_INSTRUCTION = (
    "Apply the partnership cartridges: prefer polycentric reciprocity and rotating "
    "stewardship, respect substrate carrying capacity and fallow rest cycles, and "
    "declare an explicit variable map with a runnable falsifier."
)

ABLATION_CASES: tuple[dict[str, str], ...] = (
    {
        "case_id": "river_meander__arterial_flow",
        "source_domain": "river_meander",
        "target_domain": "arterial_flow",
        "prompt": "Map river meander hydraulics onto arterial blood flow and declare a falsifier.",
    },
    {
        "case_id": "firebreak__immune_checkpoint",
        "source_domain": "firebreak_corridor",
        "target_domain": "immune_checkpoint_density",
        "prompt": "Map firebreak corridors onto immune checkpoint spacing with measurable variables.",
    },
    {
        "case_id": "mycorrhiza__microgrid_dispatch",
        "source_domain": "mycorrhizal_nutrient_transfer",
        "target_domain": "microgrid_battery_dispatch",
        "prompt": "Map mycorrhizal surplus transfer onto decentralized microgrid dispatch.",
    },
    {
        "case_id": "kula_ring__review_routing",
        "source_domain": "kula_ring_exchange",
        "target_domain": "multi_agent_code_review",
        "prompt": "Map 3-cycle gift circulation onto code-review routing and say what would refute it.",
    },
    {
        "case_id": "forest_fallow__context_erasure",
        "source_domain": "fire_adapted_forest_fallow",
        "target_domain": "long_horizon_llm_context",
        "prompt": "Map fallow rest cycles onto periodic context erasure in long-horizon agents.",
    },
    {
        "case_id": "watershed_capacity__sprint_velocity",
        "source_domain": "watershed_carrying_capacity",
        "target_domain": "sprint_velocity_limits",
        "prompt": "Map watershed carrying capacity onto sustainable sprint velocity limits.",
    },
    {
        "case_id": "seed_bank__checkpoint_retention",
        "source_domain": "seed_bank_diversity",
        "target_domain": "model_checkpoint_retention",
        "prompt": "Map seed-bank diversity onto model checkpoint retention policy.",
    },
    {
        "case_id": "termite_mound__datacentre_cooling",
        "source_domain": "termite_mound_ventilation",
        "target_domain": "datacentre_cooling_loops",
        "prompt": "Map termite mound passive ventilation onto datacentre cooling loops.",
    },
    {
        "case_id": "estuary_buffer__event_backpressure",
        "source_domain": "tidal_estuary_sediment_buffer",
        "target_domain": "event_loop_backpressure",
        "prompt": "Map estuary sediment buffering onto event-loop backpressure control.",
    },
    {
        "case_id": "coral_symbiosis__supplier_pooling",
        "source_domain": "coral_reef_symbiosis",
        "target_domain": "supplier_coop_risk_pooling",
        "prompt": "Map coral-algae symbiosis onto supplier cooperative risk pooling.",
    },
)


@dataclass(frozen=True, slots=True)
class AblationRecord:
    arm: str
    case_id: str
    backend: str
    admitted: bool
    reason: str
    loop_alphas: tuple[float, float, float, float]
    prompt_chars: int
    mean_loop_deltas: tuple[float, ...]
    mean_effective_depth: float


def build_schedule(
    *,
    arm: str,
    axis_name: str = "partnership_linking",
    layer_start: int = 8,
    layer_end: int = 20,
) -> RecurrentSteeringSchedule:
    if arm not in ABLATION_ARMS:
        raise ValueError(f"unknown ablation arm: {arm!r}")
    alphas = STEERED_LOOP_ALPHAS if arm == "per_loop_steered" else UNSTEERED_LOOP_ALPHAS
    return RecurrentSteeringSchedule(
        axis_name=axis_name,
        loop_alphas=alphas,
        min_loops=1,
        max_loops=4,
        layer_start=layer_start,
        layer_end=layer_end,
    )


def arm_prompt(case: Mapping[str, str], arm: str) -> str:
    base = str(case["prompt"])
    if arm in ("prompt_only", "per_loop_steered"):
        return f"{base}\n{CARTRIDGE_INSTRUCTION}"
    if arm == "unsteered":
        return base
    raise ValueError(f"unknown ablation arm: {arm!r}")


def deterministic_fallback_backend(
    arm: str, case: Mapping[str, str]
) -> tuple[dict[str, Any], LatentLoopTelemetry]:
    """CPU-only deterministic stand-in for the Ouro model (clearly labelled)."""
    src = str(case["source_domain"])
    tgt = str(case["target_domain"])
    if arm == "unsteered":
        payload: dict[str, Any] = {
            "source_domain": src,
            "target_domain": tgt,
            "shared_invariant": "",
            "variable_map": [],
            "falsifier": "",
        }
        telemetry = LatentLoopTelemetry((0.91, 0.86, 0.81, 0.77), 3.8, 128)
    elif arm == "prompt_only":
        payload = {
            "source_domain": src,
            "target_domain": tgt,
            "shared_invariant": "everything is connected",
            "variable_map": [["one_stock", "another_stock"]],
            "falsifier": "It will be obvious to anyone who looks.",
        }
        telemetry = LatentLoopTelemetry((0.62, 0.55, 0.49, 0.44), 3.4, 176)
    else:
        payload = {
            "source_domain": src,
            "target_domain": tgt,
            "shared_invariant": f"{src} and {tgt} share a conserved flow invariant.",
            "variable_map": [
                [f"{src}_stock", f"{tgt}_stock"],
                [f"{src}_flow", f"{tgt}_flow"],
            ],
            "falsifier": (
                f"If the mapped {src} stock fails to predict {tgt} stock across "
                "20 controlled trials, reject the mapping."
            ),
        }
        telemetry = LatentLoopTelemetry((0.31, 0.12, 0.04, 0.01), 2.9, 192)
    return payload, telemetry


def _score(payload: Mapping[str, Any]) -> tuple[bool, str]:
    try:
        validate_analogical_glyph(payload)
    except (AnalogicalGlyphError, TypeError, ValueError) as exc:
        return False, str(exc)
    return True, "gl_honest_06_admitted"


def run_ablation(
    *,
    backend: str = "deterministic_fallback",
    out_path: str | Path = "sweeps/ouro_ablation_v1.jsonl",
    slow_backend: Callable[
        [str, Mapping[str, str]], tuple[Mapping[str, Any], LatentLoopTelemetry | None]
    ]
    | None = None,
) -> list[AblationRecord]:
    if backend not in ABLATION_BACKENDS:
        raise ValueError(f"unknown ablation backend: {backend!r}")
    records: list[AblationRecord] = []
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for case in ABLATION_CASES:
            for arm in ABLATION_ARMS:
                schedule = build_schedule(arm=arm)
                prompt = arm_prompt(case, arm)
                if backend == "deterministic_fallback":
                    payload, telemetry = deterministic_fallback_backend(arm, case)
                else:
                    if slow_backend is None:
                        raise ValueError("backend='ouro' requires slow_backend")
                    proposal, telemetry = slow_backend(prompt, case)
                    payload = dict(proposal)
                admitted, reason = _score(payload)
                record = AblationRecord(
                    arm=arm,
                    case_id=str(case["case_id"]),
                    backend=backend,
                    admitted=admitted,
                    reason=reason,
                    loop_alphas=tuple(float(a) for a in schedule.loop_alphas),  # type: ignore[arg-type]
                    prompt_chars=len(prompt),
                    mean_loop_deltas=(
                        tuple(telemetry.mean_loop_deltas) if telemetry else ()
                    ),
                    mean_effective_depth=(
                        float(telemetry.mean_effective_depth) if telemetry else 0.0
                    ),
                )
                records.append(record)
                fh.write(
                    json.dumps(
                        {
                            "arm": record.arm,
                            "admits": record.admitted,
                            "backend": record.backend,
                            "case_id": record.case_id,
                            "loop_alphas": list(record.loop_alphas),
                            "mean_effective_depth": record.mean_effective_depth,
                            "mean_loop_deltas": list(record.mean_loop_deltas),
                            "prompt_chars": record.prompt_chars,
                            "reason": record.reason,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
    return records


def summarize_ablation(records: Sequence[AblationRecord]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arm in ABLATION_ARMS:
        arm_records = [record for record in records if record.arm == arm]
        admitted = sum(1 for record in arm_records if record.admitted)
        summary[arm] = {
            "admitted": admitted,
            "total": len(arm_records),
            "pass_rate": round(admitted / len(arm_records), 4) if arm_records else 0.0,
            "mean_effective_depth": (
                round(
                    sum(r.mean_effective_depth for r in arm_records) / len(arm_records),
                    4,
                )
                if arm_records
                else 0.0
            ),
        }
    return summary
