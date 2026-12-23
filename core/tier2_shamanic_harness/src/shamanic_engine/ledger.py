"""Tier 2 exact-integer FlowLedger with DT-CBF envelopes and CRDT replay/merge.

Uses integer micro-units (1_000_000 == 1.0) so ARM (Pixel 10 Pro) and x86_64
never suffer floating-point balance drift. Supports:
  - conserved=True  -> zero-sum mutual credit (sum(balances) == 0) for economies
  - conserved=False -> bounded resource pools (food, energy, inventory) for games/microgrids
"""

from __future__ import annotations

from dataclasses import dataclass

from glyphlang.causal import ActorId, EventId
from glyphlang.hashing import canonical_sha256
from scicyber.dt_cbf import ConstraintSpec, project_dt_cbf, project_dt_cbf_vector

MICRO_UNIT: int = 1_000_000
COMMONS_POOL_ACTOR: ActorId = "__commons_pool__"


@dataclass(frozen=True, slots=True)
class BalanceEnvelope:
    """Per-actor hard DT-CBF bounds in exact integer micro-units."""

    min_micro: int
    max_micro: int
    gamma: float = 0.5

    def __post_init__(self) -> None:
        if self.min_micro >= self.max_micro:
            raise ValueError("min_micro must be strictly less than max_micro")


@dataclass(frozen=True, slots=True)
class LedgerOp:
    """Immutable causally ordered ledger operation for deterministic CRDT replay."""

    event_id: EventId
    op_kind: str                  # "transfer" | "pool_delta" | "demurrage"
    src_actor: ActorId | None
    dst_actor: ActorId | None
    amount_micro: int             # positive for transfer, signed for pool_delta, bps for demurrage


@dataclass(frozen=True, slots=True)
class LedgerResult:
    admitted: bool
    ledger: FlowLedger
    executed_micro: int
    reason: str


@dataclass(frozen=True, slots=True)
class FlowLedger:
    """Exact-integer append-only causal ledger with deterministic replay & merge."""

    conserved: bool = True
    default_envelope: BalanceEnvelope = BalanceEnvelope(
        min_micro=-100 * MICRO_UNIT,
        max_micro=100 * MICRO_UNIT,
        gamma=0.5,
    )
    envelopes: tuple[tuple[ActorId, BalanceEnvelope], ...] = ()
    ops: tuple[LedgerOp, ...] = ()

    def envelope_for(self, actor_id: ActorId) -> BalanceEnvelope:
        for aid, env in self.envelopes:
            if aid == actor_id:
                return env
        return self.default_envelope

    def with_envelope(self, actor_id: ActorId, envelope: BalanceEnvelope) -> FlowLedger:
        table = dict(self.envelopes)
        table[actor_id] = envelope
        return FlowLedger(
            conserved=self.conserved,
            default_envelope=self.default_envelope,
            envelopes=tuple((k, table[k]) for k in sorted(table.keys())),
            ops=self.ops,
        )

    def balances(self) -> dict[ActorId, int]:
        """Recompute exact integer balances by replaying causally sorted ops."""
        bal: dict[ActorId, int] = {}
        for op in self.ops:
            if op.op_kind == "transfer":
                assert op.src_actor is not None and op.dst_actor is not None
                bal[op.src_actor] = bal.get(op.src_actor, 0) - op.amount_micro
                bal[op.dst_actor] = bal.get(op.dst_actor, 0) + op.amount_micro
            elif op.op_kind == "pool_delta":
                assert op.dst_actor is not None
                bal[op.dst_actor] = bal.get(op.dst_actor, 0) + op.amount_micro
            elif op.op_kind == "demurrage":
                bps = op.amount_micro
                if bps <= 0:
                    continue
                total_collected = 0
                for aid in sorted(bal.keys()):
                    if aid == COMMONS_POOL_ACTOR:
                        continue
                    cur = bal[aid]
                    if cur > 0:
                        decay = (cur * bps) // 10_000
                        bal[aid] = cur - decay
                        total_collected += decay
                if self.conserved and total_collected > 0:
                    bal[COMMONS_POOL_ACTOR] = bal.get(COMMONS_POOL_ACTOR, 0) + total_collected
        return {k: bal[k] for k in sorted(bal.keys())}

    def total_supply_micro(self) -> int:
        return sum(self.balances().values())

    def digest(self) -> str:
        return canonical_sha256(
            {
                "balances": self.balances(),
                "conserved": self.conserved,
                "op_ids": [op.event_id.to_canonical_dict() for op in self.ops],
            }
        )

    def _insert_op(self, op: LedgerOp) -> FlowLedger:
        by_id: dict[EventId, LedgerOp] = {existing.event_id: existing for existing in self.ops}
        by_id[op.event_id] = op
        ordered = tuple(by_id[eid] for eid in sorted(by_id.keys()))
        return FlowLedger(
            conserved=self.conserved,
            default_envelope=self.default_envelope,
            envelopes=self.envelopes,
            ops=ordered,
        )

    def apply_transfer(
        self,
        *,
        src_actor: ActorId,
        dst_actor: ActorId,
        amount_micro: int,
        event_id: EventId,
        allow_partial_projection: bool = True,
    ) -> LedgerResult:
        """Execute an atomic integer transfer gated by coupled DT-CBF envelopes."""
        if src_actor == dst_actor or amount_micro <= 0:
            return LedgerResult(False, self, 0, "invalid_transfer_arguments")

        cur = self.balances()
        src_bal = cur.get(src_actor, 0)
        dst_bal = cur.get(dst_actor, 0)
        src_env = self.envelope_for(src_actor)
        dst_env = self.envelope_for(dst_actor)

        decision = project_dt_cbf_vector(
            [
                ConstraintSpec(
                    name=src_actor,
                    state=float(src_bal),
                    proposed_action=float(-amount_micro),
                    lower_bound=float(src_env.min_micro),
                    upper_bound=float(src_env.max_micro),
                    gamma=src_env.gamma,
                ),
                ConstraintSpec(
                    name=dst_actor,
                    state=float(dst_bal),
                    proposed_action=float(amount_micro),
                    lower_bound=float(dst_env.min_micro),
                    upper_bound=float(dst_env.max_micro),
                    gamma=dst_env.gamma,
                ),
            ],
            coupled_scale=True,
        )

        if not decision.admitted and not allow_partial_projection:
            return LedgerResult(False, self, 0, f"dt_cbf_rejected:{decision.violated_constraints}")

        safe_map = dict(decision.safe_actions)
        executed = min(int(abs(safe_map[src_actor])), int(abs(safe_map[dst_actor])))
        if executed <= 0:
            return LedgerResult(False, self, 0, "dt_cbf_zero_headroom")

        op = LedgerOp(
            event_id=event_id,
            op_kind="transfer",
            src_actor=src_actor,
            dst_actor=dst_actor,
            amount_micro=executed,
        )
        updated = self._insert_op(op)
        reason = "admitted" if decision.admitted else "dt_cbf_projected_transfer"
        return LedgerResult(decision.admitted, updated, executed, reason)

    def apply_pool_delta(
        self,
        *,
        actor_id: ActorId,
        delta_micro: int,
        event_id: EventId,
    ) -> LedgerResult:
        """Adjust non-conserved resource pool (games/microgrids) under DT-CBF bounds."""
        if self.conserved:
            return LedgerResult(False, self, 0, "pool_delta_forbidden_in_conserved_ledger")

        cur = self.balances().get(actor_id, 0)
        env = self.envelope_for(actor_id)
        dec = project_dt_cbf(
            state=float(cur),
            proposed_action=float(delta_micro),
            lower_bound=float(env.min_micro),
            upper_bound=float(env.max_micro),
            gamma=env.gamma,
        )
        executed = int(dec.safe_action)
        op = LedgerOp(
            event_id=event_id,
            op_kind="pool_delta",
            src_actor=None,
            dst_actor=actor_id,
            amount_micro=executed,
        )
        return LedgerResult(
            dec.admitted,
            self._insert_op(op),
            executed,
            "admitted" if dec.admitted else "dt_cbf_projected_pool",
        )

    def apply_unmaking_decay(self, *, demurrage_bps: int, event_id: EventId) -> FlowLedger:
        """Record exact basis-point Sacred Unmaking decay (demurrage or seasonal spoilage)."""
        if demurrage_bps <= 0:
            return self
        op = LedgerOp(
            event_id=event_id,
            op_kind="demurrage",
            src_actor=None,
            dst_actor=None,
            amount_micro=int(demurrage_bps),
        )
        return self._insert_op(op)

    def merge(self, other: FlowLedger) -> FlowLedger:
        """Associative, commutative, idempotent join-semilattice merge of two ledgers."""
        if self.conserved != other.conserved:
            raise ValueError("cannot merge conserved and non-conserved ledgers")

        merged_ops: dict[EventId, LedgerOp] = {op.event_id: op for op in self.ops}
        for op in other.ops:
            merged_ops[op.event_id] = op

        merged_envs: dict[ActorId, BalanceEnvelope] = dict(self.envelopes)
        for aid, env in other.envelopes:
            prev = merged_envs.get(aid)
            if prev is None:
                merged_envs[aid] = env
            else:
                lo = max(prev.min_micro, env.min_micro)
                hi = min(prev.max_micro, env.max_micro)
                if lo >= hi:
                    hi = lo + 1
                merged_envs[aid] = BalanceEnvelope(
                    min_micro=lo,
                    max_micro=hi,
                    gamma=min(prev.gamma, env.gamma),
                )

        return FlowLedger(
            conserved=self.conserved,
            default_envelope=self.default_envelope,
            envelopes=tuple((k, merged_envs[k]) for k in sorted(merged_envs.keys())),
            ops=tuple(merged_ops[eid] for eid in sorted(merged_ops.keys())),
        )
