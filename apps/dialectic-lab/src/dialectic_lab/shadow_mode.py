"""Phase 5: shadow-mode hook — consume live telemetry, log counterfactuals, actuate nothing.

A candidate ``cartridges/active_manifest.json`` is evaluated against live telemetry
through the fast ``GL-HONEST-06`` / ``DT-CBF`` gates, and every counterfactual
proposal is appended to a ``JsonlCassettePort`` tagged ``shadow_only=True`` and
``actuated=False``.  There is deliberately no actuation path: the worker only
*observes*.  Ready for future ``apps/microgrid`` / ``apps/sovereign-cell``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from glyphlang import canonical_sha256

from dialectic_lab.cassette import JsonlCassettePort
from dialectic_lab.dual_rate import (
    MAX_CLAIM_UNITS,
    RollingTelemetryQueue,
    fast_dt_cbf_check,
    fast_gl_honest_06_check,
)

AXIS_ORDER: tuple[str, ...] = (
    "partnership_linking",
    "regenerative_substrate",
    "archaic_analogist",
    "dominator_redteam",
)


@dataclass(frozen=True, slots=True)
class ShadowProposal:
    """One counterfactual proposal; never actuated."""

    step: int
    admitted: bool
    claimed_units: float
    verdict_reason: str
    manifest_digest: str
    actuated: bool = False


def _axis_weights(manifest: Mapping[str, Any]) -> tuple[float, ...]:
    weights = manifest.get("steering_schedule", {}).get("axis_weights", {})
    return tuple(float(weights.get(axis, 0.0)) for axis in AXIS_ORDER)


def _shadow_payload(manifest: Mapping[str, Any], claimed_units: float) -> dict[str, Any]:
    weights = manifest.get("steering_schedule", {}).get("axis_weights", {})
    return {
        "source_domain": "shadow_telemetry",
        "target_domain": "counterfactual_probe",
        "shared_invariant": (
            "Counterfactual proposals respect the institutional claim ceiling."
        ),
        "variable_map": [
            ["axis_weight", "proposal_weight"],
            ["telemetry_concern", "claim_ceiling"],
        ],
        "falsifier": (
            "If the counterfactual claim exceeds the claim ceiling across 20 shadow "
            "steps, reject the manifest."
        ),
        "claimed_units": round(float(claimed_units), 6),
        "axis_weights": {k: float(v) for k, v in sorted(weights.items())},
    }


class ShadowModeWorker:
    """Advisory-only worker: candidate manifest + live telemetry -> cassette logs."""

    def __init__(
        self,
        *,
        manifest: Mapping[str, Any],
        cassette: JsonlCassettePort | None = None,
        telemetry_queue: RollingTelemetryQueue | None = None,
    ) -> None:
        self.manifest = dict(manifest)
        self.cassette = cassette
        self.telemetry_queue = telemetry_queue or RollingTelemetryQueue(maxsize=1)
        self.manifest_digest = canonical_sha256(dict(self.manifest))
        self.weights = _axis_weights(self.manifest)

    def counterfactual_claim(
        self,
        state_vec: Sequence[float],
        candidate_actions: Sequence[Sequence[float]],
        concern: float,
    ) -> float:
        """Rank candidate actions by axis weights; clamp to the claim ceiling."""
        if not candidate_actions:
            return 0.0
        best_units = 0.0
        for action in candidate_actions:
            units = sum(
                weight * float(component)
                for weight, component in zip(self.weights, action)
            )
            units = units / max(1, len(self.weights))
            if units > best_units:
                best_units = units
        ceiling_scale = max(0.0, 1.0 - float(concern))
        return max(0.0, min(MAX_CLAIM_UNITS, best_units * ceiling_scale))

    def observe(
        self,
        step: int,
        state_vec: Sequence[float],
        candidate_actions: Sequence[Sequence[float]],
        concern: float,
    ) -> ShadowProposal:
        """Consume telemetry, evaluate the fast gates, log the counterfactual."""
        self.telemetry_queue.push(
            {
                "step": int(step),
                "state_vec": [float(v) for v in state_vec],
                "concern": float(concern),
            }
        )
        claimed_units = self.counterfactual_claim(state_vec, candidate_actions, concern)
        payload = _shadow_payload(self.manifest, claimed_units)
        ok, reason = fast_gl_honest_06_check(payload)
        if ok:
            ok, reason = fast_dt_cbf_check(claimed_units)
        proposal = ShadowProposal(
            step=int(step),
            admitted=bool(ok),
            claimed_units=round(claimed_units, 6),
            verdict_reason=reason,
            manifest_digest=self.manifest_digest,
            actuated=False,
        )
        if self.cassette is not None:
            self.cassette.record(
                {
                    "kind": "shadow_counterfactual",
                    "shadow_only": True,
                    "actuated": False,
                    "step": proposal.step,
                    "manifest_digest": proposal.manifest_digest,
                    "proposal": payload,
                    "admitted": proposal.admitted,
                    "verdict_reason": proposal.verdict_reason,
                    "concern": round(float(concern), 6),
                    "state_digest": canonical_sha256([float(v) for v in state_vec]),
                }
            )
        return proposal

    def run_telemetry(
        self, telemetry_records: Sequence[Mapping[str, Any]]
    ) -> list[ShadowProposal]:
        return [
            self.observe(
                int(record.get("step", index)),
                record.get("state_vec", (0.0,)),
                record.get("candidate_actions", ()),
                float(record.get("concern", 0.0)),
            )
            for index, record in enumerate(telemetry_records)
        ]


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    return [
        json.loads(line)
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _default_manifest_path() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "cartridges" / "active_manifest.json"
        if candidate.exists():
            return candidate
    return Path("cartridges") / "active_manifest.json"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="dialectic-lab worker (shadow-only mode; zero actuation)"
    )
    parser.add_argument(
        "--shadow-only",
        action="store_true",
        help="consume telemetry and log counterfactual proposals without actuating",
    )
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--cassette", default=None)
    parser.add_argument("--telemetry", default=None)
    args = parser.parse_args(argv)
    if not args.shadow_only:
        parser.error("--shadow-only is required: this worker never actuates")
    manifest_path = Path(args.manifest) if args.manifest else _default_manifest_path()
    if not manifest_path.exists():
        parser.error(f"manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cassette_path = Path(args.cassette or "sweeps/shadow_mode.jsonl")
    cassette_path.parent.mkdir(parents=True, exist_ok=True)
    cassette_path.touch(exist_ok=True)
    worker = ShadowModeWorker(
        manifest=manifest, cassette=JsonlCassettePort(cassette_path)
    )
    records = _load_jsonl(args.telemetry) if args.telemetry else []
    proposals = worker.run_telemetry(records)
    print(
        json.dumps(
            {
                "shadow_only": True,
                "actuated": False,
                "steps": len(proposals),
                "admitted": sum(1 for proposal in proposals if proposal.admitted),
                "cassette": str(cassette_path),
                "manifest_digest": worker.manifest_digest,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
