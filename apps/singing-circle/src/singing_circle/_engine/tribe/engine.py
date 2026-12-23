"""Tier 2 ShamanicRitualEngine: deterministic phase FSM over all subsystems."""

from __future__ import annotations

import math

from singing_circle._engine.scicyber import HecdeParams, HecdeState

from .contracts import (
    PARTICIPANT_SEATS,
    TRICKSTER_SEAT,
    DownwardCue,
    PerceptualFrame,
    RitualPhase,
)
from .glyph_grammar import GlyphGrammarConfig, GlyphGrammarEngine
from .hecde_bridge import HecdeBridge, HecdeBridgeConfig, HecdeBridgeResult
from .interleaving import (
    InterleavingConfig,
    InterleavingResult,
    evaluate_interleaving,
)
from shamanic_engine import (
    CeremonyArcConfig,
    CeremonyArcDecision,
    CeremonyArcState,
    advance_ceremony_arc,
)
from .role_reversal import (
    RoleReversalConfig,
    RoleReversalDecision,
    RoleReversalState,
    advance_role_reversal,
)
from .trust_graph import TrustGraph
from .unmaking import (
    UnmakingConfig,
    UnmakingDecision,
    UnmakingState,
    advance_unmaking,
)

SEAT_NAMES: tuple[str, ...] = tuple(f"seat_{index}" for index in range(7))


def _finite(name: str, value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else min(value, high)


class ShamanicRitualEngine:
    """Compose TrustGraph, interleaving, ritual arc, reversal, unmaking and HECDE."""

    def __init__(
        self,
        *,
        params: HecdeParams | None = None,
        bridge_config: HecdeBridgeConfig | None = None,
        interleaving_config: InterleavingConfig | None = None,
        ritual_config: CeremonyArcConfig | None = None,
        role_config: RoleReversalConfig | None = None,
        unmaking_config: UnmakingConfig | None = None,
        glyph_config: GlyphGrammarConfig | None = None,
        glyph_engine: GlyphGrammarEngine | None = None,
        trust_graph: TrustGraph | None = None,
        initial_state: HecdeState | None = None,
    ) -> None:
        self.params = params or HecdeParams()
        self.bridge_config = bridge_config or HecdeBridgeConfig()
        self.interleaving_config = interleaving_config or InterleavingConfig()
        self.ritual_config = ritual_config or CeremonyArcConfig()
        self.role_config = role_config or RoleReversalConfig()
        self.unmaking_config = unmaking_config or UnmakingConfig()
        self.glyph_config = glyph_config or GlyphGrammarConfig()
        self.glyph_engine = glyph_engine or GlyphGrammarEngine(self.glyph_config)
        self.glyph_grammar = self.glyph_engine
        self.bridge = HecdeBridge(
            params=self.params, state=initial_state, config=self.bridge_config
        )
        self.ritual_state = CeremonyArcState(
            cadence_hz=self.ritual_config.resting_hz
        )
        self.role_state = RoleReversalState()
        self.unmaking_state = UnmakingState()
        self.trust = (
            trust_graph
            if trust_graph is not None
            and tuple(trust_graph.names) == SEAT_NAMES
            else TrustGraph.uniform(SEAT_NAMES, 0.5)
        )
        self.last_interleaving: InterleavingResult | None = None
        self.last_cue: DownwardCue | None = None

    def _update_trust(
        self, frame: PerceptualFrame, interleaving: InterleavingResult, dt: float
    ) -> TrustGraph:
        graph = self.trust
        active = {
            signal.seat: signal
            for signal in frame.seats
            if signal.active and signal.seat in PARTICIPANT_SEATS
        }
        for index, left_seat in enumerate(PARTICIPANT_SEATS):
            if left_seat not in active:
                continue
            for right_seat in PARTICIPANT_SEATS[index + 1:]:
                if right_seat not in active:
                    continue
                echo = 0.5 * (
                    interleaving.echo_weights[left_seat][right_seat]
                    + interleaving.echo_weights[right_seat][left_seat]
                )
                desired = _clamp(0.5 + 0.5 * echo, 0.0, 1.0)
                current = graph.get(
                    SEAT_NAMES[left_seat], SEAT_NAMES[right_seat]
                )
                updated = _clamp(current + 0.25 * dt * (desired - current), 0.0, 1.0)
                if abs(updated - current) > 1e-15:
                    graph = graph.with_edge(
                        SEAT_NAMES[left_seat], SEAT_NAMES[right_seat], updated
                    )
        self.trust = graph
        return graph

    @staticmethod
    def _select_phase(
        ritual: CeremonyArcDecision,
        unmaking: UnmakingDecision,
        role: RoleReversalDecision,
    ) -> RitualPhase:
        if ritual.return_cadence:
            return RitualPhase.RETURN_CADENCE
        if ritual.ember_stillness:
            return RitualPhase.EMBER_STILLNESS
        if unmaking.unmaking_active:
            return RitualPhase.UNMAKING
        if role.liminal_swap:
            return RitualPhase.LIMINAL_SWAP
        if ritual.driving:
            return RitualPhase.DRIVING
        return RitualPhase.EMERGENCE


    def step(self, frame: PerceptualFrame, dt: float) -> DownwardCue:
        """Advance every subsystem by explicit ``dt`` and return one cue."""
        if not isinstance(frame, PerceptualFrame):
            raise TypeError("frame must be a PerceptualFrame")
        step = _finite("dt", dt)
        if step <= 0.0:
            raise ValueError(f"dt must be positive, got {step!r}")
        interleaving = evaluate_interleaving(frame.seats, self.interleaving_config)
        self.last_interleaving = interleaving
        trust = self._update_trust(frame, interleaving, step)
        unmaking_state, unmaking_decision = advance_unmaking(
            frame, self.unmaking_state, step, self.unmaking_config
        )
        role_state, role_decision = advance_role_reversal(
            frame, self.role_state, step, self.role_config
        )
        ritual_state, ritual_decision = advance_ceremony_arc(
            frame, self.ritual_state, step, self.ritual_config
        )
        self.unmaking_state = unmaking_state
        self.role_state = role_state
        self.ritual_state = ritual_state
        phase = self._select_phase(ritual_decision, unmaking_decision, role_decision)
        bridge_result: HecdeBridgeResult = self.bridge.step(frame, step, phase=phase)
        seat_six_active = any(
            signal.seat == TRICKSTER_SEAT and signal.active for signal in frame.seats
        )
        trickster_active = (
            seat_six_active
            and phase not in (RitualPhase.RETURN_CADENCE, RitualPhase.EMBER_STILLNESS)
            and not ritual_decision.override_trickster
        )
        unblocked = role_decision.unblocked and bridge_result.honest_gate_passed
        lineage_bloom_active = (
            bridge_result.honest_gate_passed
            and role_decision.unblocked
            and trust.lam2() > 0.0
        )
        grammar_frame = self.glyph_engine.step(
            frame,
            step,
            interleaving=interleaving,
            trust=trust,
            distillation_triggered=unmaking_decision.distillation_triggered,
            honest_gate_passed=bridge_result.honest_gate_passed,
            unblocked=unblocked,
            lineage_bloom_active=lineage_bloom_active,
            phase=phase,
        )
        cue = DownwardCue(
            phase=phase,
            unblocked=unblocked,
            trickster_active=trickster_active,
            ember_dim_factor=ritual_decision.ember_dim_factor,
            perceptual_gain=ritual_decision.perceptual_gain,
            mandala_erosion=unmaking_decision.mandala_erosion,
            swap_pair=role_decision.swap_pair,
            honest_gate_passed=bridge_result.honest_gate_passed,
            lineage_bloom_active=lineage_bloom_active,
            hecde=bridge_result.telemetry,
            glyph_grammar=grammar_frame,
        )
        self.last_cue = cue
        return cue


__all__ = ["SEAT_NAMES", "ShamanicRitualEngine"]

