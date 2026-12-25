"""Tier 3 dual-rate async worker: fast deterministic checks vs. slower Ouro passes.

Fast ``GL-HONEST-06`` / ``DT-CBF`` checks run synchronously on every proposal;
rolling telemetry from the slower Ouro loop is absorbed through a bounded
``maxsize=1`` latest-wins queue.  Rejected proposals produce structured
counterexamples that are fed back into a bounded number of retries, after which
a deterministic baseline proposal is used (never letting the model loop stall
the harness).
"""

from __future__ import annotations

import math
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from glyphlang import AnalogicalGlyphError, canonical_sha256, validate_analogical_glyph
from scicyber import project_dt_cbf

#: Institutional per-peer claim ceiling (matches the Tier 2 orchestrator).
MAX_CLAIM_UNITS = 7.0

#: Deterministic baseline proposal used once the retry budget is exhausted.
FALLBACK_PROPOSAL: dict[str, Any] = {
    "source_domain": "kula_ring_exchange",
    "target_domain": "multi_agent_code_review",
    "shared_invariant": "Directed 3-cycle circulation prevents dyadic hoarding.",
    "variable_map": [
        ["ring_flow", "review_routing"],
        ["dyadic_clique", "two_agent_loop"],
    ],
    "falsifier": (
        "If 3-cycle routing fails to reduce rubber-stamped seeded defects "
        "over 20 trials, reject."
    ),
}


@dataclass(frozen=True, slots=True)
class RejectionCounterexample:
    """Structured deterministic rejection fed back into the next slow attempt."""

    stage: str
    reason: str
    payload_digest: str
    attempt: int


@dataclass(frozen=True, slots=True)
class RetryContext:
    """Bounded counterexample history handed to the slow (Ouro) loop."""

    counterexamples: tuple[RejectionCounterexample, ...] = ()

    def as_prompt_suffix(self) -> str:
        if not self.counterexamples:
            return ""
        lines = ["Previous proposals were rejected by deterministic checks:"]
        for item in self.counterexamples:
            lines.append(
                f"- [{item.stage}] {item.reason} "
                f"(digest {item.payload_digest[:12]}, attempt {item.attempt})"
            )
        lines.append(
            "Produce a corrected JSON proposal that satisfies GL-HONEST-06 and DT-CBF."
        )
        return "\n".join(lines)


class RollingTelemetryQueue:
    """Bounded ``maxsize=1`` latest-wins queue decoupling fast and slow loops."""

    def __init__(self, maxsize: int = 1) -> None:
        if int(maxsize) < 1:
            raise ValueError("maxsize must be >= 1")
        self._maxsize = int(maxsize)
        self._items: deque[Any] = deque(maxlen=self._maxsize)
        self._lock = threading.Lock()

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def push(self, item: Any) -> None:
        with self._lock:
            self._items.append(item)

    def latest(self) -> Any | None:
        with self._lock:
            return self._items[-1] if self._items else None

    def drain(self) -> tuple[Any, ...]:
        with self._lock:
            items = tuple(self._items)
            self._items.clear()
        return items


def fast_gl_honest_06_check(payload: Mapping[str, Any]) -> tuple[bool, str]:
    """Fast deterministic GL-HONEST-06 structural check (Tier 0 contract)."""
    try:
        validate_analogical_glyph(payload)
    except (AnalogicalGlyphError, TypeError, ValueError) as exc:
        return False, f"gl_honest_06: {exc}"
    return True, "gl_honest_06_ok"


def fast_dt_cbf_check(
    claimed_units: float = 0.0,
    *,
    state: float = 0.75,
    lower_bound: float = 0.20,
    upper_bound: float = 1.0,
    gamma: float = 0.5,
) -> tuple[bool, str]:
    """Fast deterministic claim-ceiling + DT-CBF barrier check."""
    raw = float(claimed_units)
    if not math.isfinite(raw):
        return False, "dt_cbf: non-finite claim"
    requested = max(0.0, raw)
    if requested > MAX_CLAIM_UNITS:
        return (
            False,
            f"dt_cbf: claim {requested:.2f} exceeds ceiling {MAX_CLAIM_UNITS:.2f}",
        )
    decision = project_dt_cbf(
        state=state,
        proposed_action=-requested * 0.02,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        gamma=gamma,
    )
    if not math.isfinite(float(decision.safe_action)):
        return False, "dt_cbf: non-finite safe action"
    return True, "dt_cbf_ok"


@dataclass(frozen=True, slots=True)
class DualRateResult:
    admitted: bool
    attempts: int
    proposal: Mapping[str, Any]
    telemetry: Any | None
    counterexamples: tuple[RejectionCounterexample, ...]
    used_fallback: bool
    verdict_reason: str


class DualRateWorker:
    """Fast deterministic gate + bounded retries for the slow Ouro loop."""

    def __init__(
        self,
        *,
        max_retries: int = 2,
        fallback_proposal: Mapping[str, Any] | None = None,
        telemetry_queue: RollingTelemetryQueue | None = None,
    ) -> None:
        if int(max_retries) < 0:
            raise ValueError("max_retries must be >= 0")
        self.max_retries = int(max_retries)
        self.fallback_proposal = dict(fallback_proposal or FALLBACK_PROPOSAL)
        self.telemetry_queue = telemetry_queue or RollingTelemetryQueue(maxsize=1)

    def fast_check(self, payload: Mapping[str, Any]) -> tuple[bool, str]:
        ok, reason = fast_gl_honest_06_check(payload)
        if not ok:
            return False, reason
        claimed = payload.get("claimed_units", 0.0)
        try:
            claimed_units = float(claimed)
        except (TypeError, ValueError):
            return False, "dt_cbf: non-numeric claimed_units"
        return fast_dt_cbf_check(claimed_units)

    def run(
        self,
        prompt: str,
        slow_propose: Callable[
            [str, RetryContext], tuple[Mapping[str, Any], Any | None]
        ],
    ) -> DualRateResult:
        counterexamples: list[RejectionCounterexample] = []
        context = RetryContext()
        proposal: Mapping[str, Any] = {}
        telemetry: Any | None = None
        for attempt in range(self.max_retries + 1):
            proposal, telemetry = slow_propose(prompt, context)
            if telemetry is not None:
                self.telemetry_queue.push(telemetry)
            ok, reason = self.fast_check(proposal)
            if ok:
                return DualRateResult(
                    admitted=True,
                    attempts=attempt + 1,
                    proposal=dict(proposal),
                    telemetry=telemetry,
                    counterexamples=tuple(counterexamples),
                    used_fallback=False,
                    verdict_reason=reason,
                )
            try:
                digest = canonical_sha256(dict(proposal))
            except (TypeError, ValueError):
                digest = canonical_sha256({"repr": repr(dict(proposal))})
            counterexamples.append(
                RejectionCounterexample(
                    stage=reason.split(":", 1)[0],
                    reason=reason,
                    payload_digest=digest,
                    attempt=attempt,
                )
            )
            context = RetryContext(tuple(counterexamples))

        fallback = dict(self.fallback_proposal)
        ok, reason = self.fast_check(fallback)
        return DualRateResult(
            admitted=ok,
            attempts=self.max_retries + 1,
            proposal=fallback,
            telemetry=self.telemetry_queue.latest(),
            counterexamples=tuple(counterexamples),
            used_fallback=True,
            verdict_reason=f"fallback:{reason}",
        )

    def run_advisory(
        self,
        prompt: str,
        *,
        screen: Any,
        state_vec: tuple[float, ...],
        candidate_actions: Sequence[tuple[float, ...]],
        concern: Any,
        slow_propose: Callable[
            [str, RetryContext], tuple[Mapping[str, Any], Any | None]
        ],
    ) -> tuple[DualRateResult, Any]:
        """Advisory pre-screen first, then run the fast-checked dual-rate loop.

        The screen only ranks candidates; ``run`` still enforces GL-HONEST-06 and
        DT-CBF on whatever the slow loop returns, so advisory geometry can never
        bypass the deterministic gates.
        """
        screen_result = screen.screen_candidates(
            state_vec, candidate_actions, concern
        )
        result = self.run(prompt, slow_propose)
        return result, screen_result
