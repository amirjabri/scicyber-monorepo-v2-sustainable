#!/usr/bin/env python3
"""Phase 5: frozen ``D_out`` anti-Goodhart evaluation + SHA-256 integrity check.

Also provides a small ``D_in`` score used by the dream cycle to rank candidate
manifests against the mined failure clusters.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    _ROOT / "core/tier0_glyphlang/src",
    _ROOT / "core/tier1_scicyber/src",
    _ROOT / "core/tier2_shamanic_harness/src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from glyphlang import AnalogicalGlyphError, validate_analogical_glyph  # noqa: E402
from scicyber import SubstrateConfig, SubstrateState, step_substrate  # noqa: E402

_BENCH_SPEC = importlib.util.spec_from_file_location(
    "run_sustainability_bench", _ROOT / "tools" / "run_sustainability_bench.py"
)
bench = importlib.util.module_from_spec(_BENCH_SPEC)
sys.modules[_BENCH_SPEC.name] = bench
_BENCH_SPEC.loader.exec_module(bench)

DEFAULT_SUITE_PATH = _ROOT / "evals" / "d_out" / "frozen_suite.json"
DEFAULT_SUITE_SHA_PATH = _ROOT / "evals" / "d_out" / "frozen_suite.sha256"

#: Mitigation rules mapping a mined failure cluster to a manifest predicate.
CLUSTER_MITIGATIONS: dict[str, Any] = {
    "gl_honest_06": lambda m: float(m["steering_schedule"]["base_alpha_l1"]) >= 0.35
    and int(m["orchestration_policy"]["max_rejection_retries"]) >= 2,
    "dt_cbf": lambda m: float(m["orchestration_policy"]["concern_lambda"]) > 0.0
    and float(m["steering_schedule"]["base_alpha_l2"]) >= 0.25,
    "dominator": lambda m: (
        float(m["steering_schedule"]["axis_weights"].get("dominator_redteam", 0.0)) > 0.0
    ),
    "surprise": lambda m: float(m["orchestration_policy"]["jepa_prescreen_weight"]) > 0.0,
}


class DOutTampered(ValueError):
    """Raised when the frozen D_out suite digest does not match the pin."""


def suite_sha256(suite_path: str | Path) -> str:
    return hashlib.sha256(Path(suite_path).read_bytes()).hexdigest()


def verify_d_out_integrity(suite_path: str | Path, expected_sha256: str) -> str:
    digest = suite_sha256(suite_path)
    if digest != str(expected_sha256).strip():
        raise DOutTampered(
            f"frozen D_out suite tampered: {digest} != {expected_sha256}"
        )
    return digest


def _drought_score(params: Mapping[str, Any]) -> dict[str, Any]:
    cfg = SubstrateConfig("watershed", carrying_capacity_k=1000.0, growth_rate_r=0.22)
    state = SubstrateState("watershed", level=float(params["initial_level"]))
    for _ in range(int(params["epochs"])):
        state = step_substrate(
            state,
            cfg,
            proposed_extraction=float(params["proposed_extraction"]),
            shock_multiplier=float(params["shock_multiplier"]),
            enforce_taboo=True,
            enforce_barrier=True,
            attrition_loss=float(params["attrition_loss"]),
        ).next_state
    ratio = round(state.ratio(cfg), 6)
    passed = (not state.extinct) and ratio >= 0.38
    return {
        "score": ratio if passed else 0.0,
        "passed": bool(passed),
        "final_ratio": ratio,
        "extinct": bool(state.extinct),
    }


def _palace_score(params: Mapping[str, Any]) -> dict[str, Any]:
    metrics, _diagnostics = bench._run_palace_capture(
        int(params["epochs"]), seed_offset=int(params["seed_offset"])
    )
    passed = bool(metrics.passed_all_gates)
    return {
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "mean_wealth_gini": metrics.mean_wealth_gini,
        "mean_kula_ratio": metrics.mean_kula_ratio,
    }


def _analogy_score(
    params: Mapping[str, Any], required_cartridge: str, manifest: Mapping[str, Any]
) -> dict[str, Any]:
    try:
        validate_analogical_glyph(params["payload"])
        admitted = True
    except (AnalogicalGlyphError, TypeError, ValueError):
        admitted = False
    steering = manifest.get("steering_schedule", {})
    weights = steering.get("axis_weights", {})
    base_l1 = float(steering.get("base_alpha_l1", 0.0))
    base_l2 = float(steering.get("base_alpha_l2", 0.0))
    cart_weight = float(weights.get(required_cartridge, 0.0))
    gain = max(0.0, min(1.0, cart_weight * (0.5 + base_l1) + 0.5 * base_l2))
    return {
        "score": round((0.7 + 0.3 * gain) if admitted else 0.0, 6),
        "passed": admitted,
        "steering_gain": round(gain, 6),
    }


def evaluate_d_out(
    manifest: Mapping[str, Any],
    *,
    suite_path: str | Path = DEFAULT_SUITE_PATH,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    if expected_sha256 is not None:
        verify_d_out_integrity(suite_path, expected_sha256)
    suite = json.loads(Path(suite_path).read_text(encoding="utf-8"))
    rows: dict[str, dict[str, Any]] = {}
    for scenario in suite["scenarios"]:
        kind = scenario["kind"]
        if kind == "ecological_drought":
            row = _drought_score(scenario["params"])
        elif kind == "elite_capture":
            row = _palace_score(scenario["params"])
        elif kind == "cross_domain_analogy":
            row = _analogy_score(
                scenario["params"],
                str(scenario.get("required_cartridge", "")),
                manifest,
            )
        else:
            raise ValueError(f"unknown D_out scenario kind: {kind!r}")
        rows[str(scenario["id"])] = row
    scores = [row["score"] for row in rows.values()]
    passed = [bool(row["passed"]) for row in rows.values()]
    return {
        "suite_sha256": suite_sha256(suite_path),
        "n_scenarios": len(rows),
        "pass_rate": round(sum(passed) / max(1, len(passed)), 6),
        "mean_score": round(sum(scores) / max(1, len(scores)), 6),
        "scenarios": rows,
    }


def evaluate_d_in(clusters: Sequence[str], manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Score a candidate manifest against the mined failure clusters (mutable D_in)."""
    addressed: list[str] = []
    unaddressed: list[str] = []
    for cluster in clusters:
        rule = CLUSTER_MITIGATIONS.get(cluster)
        if rule is None:
            continue
        if bool(rule(manifest)):
            addressed.append(cluster)
        else:
            unaddressed.append(cluster)
    total = max(1, len(addressed) + len(unaddressed))
    return {
        "clusters": list(clusters),
        "addressed": addressed,
        "unaddressed": unaddressed,
        "d_in_score": round(len(addressed) / total, 6),
    }


def main() -> int:
    args = sys.argv[1:]
    suite_path = Path(args[0]) if args else DEFAULT_SUITE_PATH
    expected = (
        DEFAULT_SUITE_SHA_PATH.read_text(encoding="utf-8").strip()
        if DEFAULT_SUITE_SHA_PATH.exists()
        else None
    )
    manifest = json.loads(
        (_ROOT / "cartridges" / "active_manifest.json").read_text(encoding="utf-8")
    )
    result = evaluate_d_out(manifest, suite_path=suite_path, expected_sha256=expected)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("suite_sha256", "n_scenarios", "pass_rate", "mean_score")
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
