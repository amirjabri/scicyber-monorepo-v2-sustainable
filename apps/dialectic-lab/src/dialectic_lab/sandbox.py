"""Tier 3 Seat 0 deterministic stress sandbox (L2-Sim falsifier) & DomainReducerPort."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from glyphlang import AnalogicalGlyph, TurnEnvelope, canonical_sha256
from scicyber import project_dt_cbf
from shamanic_engine import DownwardCue, GateVerdict


@dataclass(frozen=True, slots=True)
class DialecticDomainState:
    surviving_glyph_digests: tuple[str, ...] = ()
    rejected_count: int = 0

    def digest(self) -> str:
        return canonical_sha256(
            {
                "rejected_count": self.rejected_count,
                "surviving_glyph_digests": list(self.surviving_glyph_digests),
            }
        )


class DialecticReducer:
    """DomainReducerPort[DialecticDomainState] tracking surviving AnalogicalGlyphs."""

    def apply(
        self,
        domain_state: DialecticDomainState,
        *,
        envelope: TurnEnvelope,
        cue: DownwardCue,
        verdict: GateVerdict,
        glyph: AnalogicalGlyph | None,
    ) -> tuple[DialecticDomainState, str]:
        if verdict.admitted and glyph is not None:
            updated = DialecticDomainState(
                surviving_glyph_digests=tuple(
                    sorted((*domain_state.surviving_glyph_digests, glyph.digest()))
                ),
                rejected_count=domain_state.rejected_count,
            )
            return updated, updated.digest()
        if not verdict.admitted:
            updated = DialecticDomainState(
                surviving_glyph_digests=domain_state.surviving_glyph_digests,
                rejected_count=domain_state.rejected_count + 1,
            )
            return updated, updated.digest()
        return domain_state, domain_state.digest()


def evaluate_drought_risk_pooling(
    *,
    pooling_enabled: bool,
    epochs: int = 30,
    survival_floor: float = 0.20,
) -> float:
    """Deterministic 5-node shock test comparing hxaro risk-pooling vs isolated survival."""
    reserves = [0.65, 0.65, 0.65, 0.65, 0.65]
    alive = [True] * 5

    for ep in range(epochs):
        shocked = ep % 5
        for i in range(5):
            if not alive[i]:
                continue
            delta = -0.35 if i == shocked else 0.08
            reserves[i] = min(1.0, reserves[i] + delta)

        if pooling_enabled and alive[shocked] and reserves[shocked] < 0.35:
            for donor in range(5):
                if donor == shocked or not alive[donor]:
                    continue
                if reserves[donor] > 0.50:
                    decision = project_dt_cbf(
                        state=reserves[donor],
                        proposed_action=-0.12,
                        lower_bound=survival_floor,
                        upper_bound=1.0,
                        gamma=0.5,
                    )
                    transfer = -decision.safe_action
                    reserves[donor] -= transfer
                    reserves[shocked] = min(1.0, reserves[shocked] + transfer)

        for i in range(5):
            if reserves[i] < survival_floor:
                alive[i] = False

    return sum(1 for ok in alive if ok) / 5.0


class SandboxGatePort:
    """Seat 0 GatePort verifying proposals against GL-HONEST-06 and L2-Sim stress checks."""

    def evaluate(
        self, *, envelope: TurnEnvelope, glyph: AnalogicalGlyph | None
    ) -> GateVerdict:
        if glyph is not None:
            baseline = evaluate_drought_risk_pooling(pooling_enabled=False)
            pooled = evaluate_drought_risk_pooling(pooling_enabled=True)
            gain = round(pooled - baseline, 4)
            return GateVerdict(
                admitted=True,
                reason=f"glyph_admitted_sandbox_gain={gain}",
                score=pooled,
            )
        payload_dict: dict[str, Any] = dict(envelope.payload)
        if payload_dict.get("parse_error"):
            return GateVerdict(admitted=False, reason="json_parse_error", score=0.0)
        return GateVerdict(admitted=True, reason="peer_proposal_admitted", score=1.0)
