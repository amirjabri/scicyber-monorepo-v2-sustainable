"""Tier 2 inversion-of-control Ports (SignerPort, DomainReducerPort[D], HarnessRunner[D])."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, Mapping, Protocol, TypeVar

from glyphlang.analogical_glyph import (
    AnalogicalGlyph,
    AnalogicalGlyphError,
    validate_analogical_glyph,
)
from glyphlang.causal import ActorId, ActorRole, EventId, SignedEventEnvelope
from glyphlang.contracts import TurnEnvelope
from glyphlang.ed25519 import derive_public_key, test_sign_ed25519
from glyphlang.loop_contracts import LatentLoopTelemetry, RecurrentSteeringSchedule
from shamanic_engine.engine import DownwardCue, RitualArcState, ShamanicRitualEngine

D = TypeVar("D")


@dataclass(frozen=True, slots=True)
class GateVerdict:
    admitted: bool
    reason: str
    score: float = 0.0


@dataclass(frozen=True, slots=True)
class TurnResult(Generic[D]):
    state: RitualArcState
    domain_state: D
    domain_state_digest: str
    cue: DownwardCue
    envelope: TurnEnvelope
    signed_envelope: SignedEventEnvelope | None
    verdict: GateVerdict
    glyph: AnalogicalGlyph | None


class SignerPort(Protocol):
    """Abstract signing boundary (Tier 3 plugs in Android StrongBox / OpenSSL)."""

    @property
    def public_key_hex(self) -> str: ...

    def sign(self, message: bytes) -> bytes: ...


class DeterministicTestSigner:
    """Offline deterministic test signer backed by RFC 8032 test_sign_ed25519."""

    def __init__(self, secret_seed: bytes) -> None:
        self._seed = secret_seed
        self._pk_hex = derive_public_key(secret_seed).hex()

    @property
    def public_key_hex(self) -> str:
        return self._pk_hex

    def sign(self, message: bytes) -> bytes:
        return test_sign_ed25519(self._seed, message)


class ProposalPort(Protocol):
    def propose(
        self,
        *,
        actor_id: ActorId,
        context: Mapping[str, Any],
        schedule: RecurrentSteeringSchedule,
    ) -> tuple[Mapping[str, Any], LatentLoopTelemetry | None]: ...


class GatePort(Protocol):
    def evaluate(
        self,
        *,
        envelope: TurnEnvelope,
        glyph: AnalogicalGlyph | None,
    ) -> GateVerdict: ...


class DomainReducerPort(Protocol[D]):
    """Pure application reducer advancing opaque DomainState D inside the atomic commit."""

    def apply(
        self,
        domain_state: D,
        *,
        envelope: TurnEnvelope,
        cue: DownwardCue,
        verdict: GateVerdict,
        glyph: AnalogicalGlyph | None,
    ) -> tuple[D, str]: ...


class CassettePort(Protocol):
    def record(self, record: Mapping[str, Any]) -> None: ...


class _IdentityReducer(Generic[D]):
    def apply(
        self,
        domain_state: D,
        *,
        envelope: TurnEnvelope,
        cue: DownwardCue,
        verdict: GateVerdict,
        glyph: AnalogicalGlyph | None,
    ) -> tuple[D, str]:
        return domain_state, envelope.digest()


class HarnessRunner(Generic[D]):
    """Unified propose -> validate -> commit -> reduce loop for all Tier 3 apps."""

    def __init__(
        self,
        engine: ShamanicRitualEngine,
        proposal_port: ProposalPort,
        gate_port: GatePort,
        *,
        reducer_port: DomainReducerPort[D] | None = None,
        signer_port: SignerPort | None = None,
        cassette_port: CassettePort | None = None,
    ) -> None:
        self.engine = engine
        self.proposal_port = proposal_port
        self.gate_port = gate_port
        self.reducer_port: DomainReducerPort[D] = (
            reducer_port if reducer_port is not None else _IdentityReducer()
        )
        self.signer_port = signer_port
        self.cassette_port = cassette_port

    def _maybe_sign(self, envelope: TurnEnvelope) -> SignedEventEnvelope | None:
        if self.signer_port is None:
            return None
        eid = EventId(
            lamport_clock=envelope.lamport_clock,
            actor_id=envelope.actor_id,
            digest=envelope.digest(),
        )
        unsigned = SignedEventEnvelope(
            event_id=eid,
            epoch=envelope.epoch,
            actor_id=envelope.actor_id,
            proposal_kind=envelope.proposal_kind,
            payload=envelope.payload,
            public_key_hex=self.signer_port.public_key_hex,
            signature_hex="",
        )
        sig_hex = self.signer_port.sign(unsigned.signing_bytes()).hex()
        return SignedEventEnvelope(
            event_id=unsigned.event_id,
            epoch=unsigned.epoch,
            actor_id=unsigned.actor_id,
            proposal_kind=unsigned.proposal_kind,
            payload=unsigned.payload,
            public_key_hex=unsigned.public_key_hex,
            signature_hex=sig_hex,
        )

    def run_turn(
        self,
        state: RitualArcState,
        domain_state: D,
        *,
        actor_id: ActorId,
        target_actor: ActorId | None,
        context: Mapping[str, Any],
        dt: float = 1.0,
        ftle_sample: float | None = None,
    ) -> TurnResult[D]:
        _, pre_cue = self.engine.step(state, dt=0.0, actor_id="seat_0")
        raw_payload, loop_tele = self.proposal_port.propose(
            actor_id=actor_id,
            context=context,
            schedule=pre_cue.steering_schedule,
        )

        next_clock = state.lamport_clock + 1
        is_trickster = state.roster.role_of(actor_id) == ActorRole.TRICKSTER
        glyph: AnalogicalGlyph | None = None
        parse_failed = False

        if is_trickster:
            try:
                glyph = validate_analogical_glyph(raw_payload)
            except AnalogicalGlyphError as exc:
                parse_failed = True
                verdict = GateVerdict(admitted=False, reason=f"GL-HONEST-06: {exc}")
                envelope = TurnEnvelope(
                    epoch=state.epoch,
                    lamport_clock=next_clock,
                    actor_id=actor_id,
                    proposal_kind="analogical_glyph_rejected",
                    payload=tuple(sorted((str(k), v) for k, v in raw_payload.items())),
                )
                signed = self._maybe_sign(envelope)
                next_state, cue = self.engine.step(
                    state,
                    dt=dt,
                    actor_id=actor_id,
                    target_actor=target_actor,
                    ftle_sample=ftle_sample,
                    parse_failed=True,
                    loop_telemetry=loop_tele,
                )
                next_domain, domain_digest = self.reducer_port.apply(
                    domain_state,
                    envelope=envelope,
                    cue=cue,
                    verdict=verdict,
                    glyph=None,
                )
                self._emit_cassette(envelope, signed, verdict, cue, domain_digest)
                return TurnResult(
                    next_state, next_domain, domain_digest, cue, envelope, signed, verdict, None
                )

        envelope = TurnEnvelope(
            epoch=state.epoch,
            lamport_clock=next_clock,
            actor_id=actor_id,
            proposal_kind="analogical_glyph" if glyph is not None else "peer_proposal",
            payload=tuple(sorted((str(k), v) for k, v in raw_payload.items())),
        )
        signed = self._maybe_sign(envelope)
        verdict = self.gate_port.evaluate(envelope=envelope, glyph=glyph)

        next_state, cue = self.engine.step(
            state,
            dt=dt,
            actor_id=actor_id,
            target_actor=target_actor,
            rupture_detected=not verdict.admitted,
            mend_verified=verdict.admitted and state.kintsugi.open_rupture_actor is not None,
            ftle_sample=ftle_sample,
            parse_failed=parse_failed,
            loop_telemetry=loop_tele,
        )
        next_domain, domain_digest = self.reducer_port.apply(
            domain_state,
            envelope=envelope,
            cue=cue,
            verdict=verdict,
            glyph=glyph,
        )
        self._emit_cassette(envelope, signed, verdict, cue, domain_digest)
        return TurnResult(
            next_state, next_domain, domain_digest, cue, envelope, signed, verdict, glyph
        )

    def _emit_cassette(
        self,
        envelope: TurnEnvelope,
        signed: SignedEventEnvelope | None,
        verdict: GateVerdict,
        cue: DownwardCue,
        domain_digest: str,
    ) -> None:
        if self.cassette_port is None:
            return
        self.cassette_port.record(
            {
                "actor_id": envelope.actor_id,
                "admitted": verdict.admitted,
                "domain_state_digest": domain_digest,
                "envelope_digest": envelope.digest(),
                "force_unmaking": cue.force_unmaking,
                "kula_ratio": cue.kula_assessment.ratio,
                "lamport_clock": envelope.lamport_clock,
                "loop_alphas": list(cue.steering_schedule.loop_alphas),
                "proposal_kind": envelope.proposal_kind,
                "reason": verdict.reason,
                "signature_verified": signed.verify_signature() if signed is not None else None,
            }
        )
