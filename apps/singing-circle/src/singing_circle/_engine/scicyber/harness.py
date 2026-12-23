"""Tier 1 harness: domain-neutral rules, truth gating and bounded retry."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from .steering import HyperspaceAlphaController, SteerableModelBackend
from .topology import TopologyState


class RejectionCode(StrEnum):
    """Why a candidate was refused."""

    MALFORMED = "malformed"
    SYMBOL = "symbol"
    MOTIF = "motif"
    DOMINANCE = "dominance"
    GROUNDING = "grounding"
    HONESTY = "honesty"
    TONE = "tone"
    BACKEND = "backend"


@dataclass(frozen=True)
class TruthContext:
    """Domain-neutral facts a truth validator may inspect."""

    resource_level: float = 0.0
    special_window: bool = False
    sealed_artifact: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.resource_level)):
            raise ValueError("resource_level must be finite")


@dataclass(frozen=True)
class TruthVerdict:
    """The validator's answer. A non-OK verdict defaults to honesty."""

    ok: bool
    reason: str = "ok"
    code: RejectionCode | None = None

    def __post_init__(self) -> None:
        if not self.ok and self.code is None:
            object.__setattr__(self, "code", RejectionCode.HONESTY)


TruthValidator = Callable[[Mapping[str, object], TruthContext], TruthVerdict]


@dataclass(frozen=True)
class ValidationResult:
    """The rule set's decision about one candidate string."""

    ok: bool
    code: RejectionCode | None
    reason: str
    canonical: str | None = None


@dataclass(frozen=True)
class ToneBounds:
    """Static motif bounds, domain-neutral and explicit."""

    min_count: int = 4
    max_count: int = 8
    low: int = 0
    high: int = 4

    def __post_init__(self) -> None:
        if self.min_count < 0 or self.max_count < self.min_count:
            raise ValueError("min_count must be non-negative and <= max_count")
        if self.low > self.high:
            raise ValueError("low must be <= high")


def _canonical(parsed: Mapping[str, object]) -> str:
    return json.dumps(
        parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


@dataclass(frozen=True)
class GlyphRuleSet:
    """Static candidate rules plus an optional bound truth validator.

    Tier 1 owns enforcement: a candidate is accepted only when the static rules
    pass and the bound validator returns OK. The validator is supplied by the
    caller, so Tier 1 never names a domain entity.
    """

    allowed_symbols: frozenset[str] | None = None
    tone_bounds: ToneBounds = ToneBounds()
    truth_context: TruthContext | None = None
    truth_validator: TruthValidator | None = None

    def validate(
        self,
        candidate: str,
        *,
        truth_context: TruthContext | None = None,
    ) -> ValidationResult:
        """Validate one candidate JSON object string."""
        context = truth_context
        if context is None:
            context = self.truth_context
        if context is None:
            context = TruthContext()
        if not isinstance(candidate, str):
            return ValidationResult(False, RejectionCode.MALFORMED, "candidate must be a string")
        try:
            parsed = json.loads(candidate)
        except (TypeError, json.JSONDecodeError):
            return ValidationResult(False, RejectionCode.MALFORMED, "candidate is not valid JSON")
        if not isinstance(parsed, dict):
            return ValidationResult(
                False, RejectionCode.MALFORMED, "candidate must be a JSON object"
            )
        canonical = _canonical(parsed)
        symbol = parsed.get("symbol")
        if not isinstance(symbol, str) or not symbol:
            return ValidationResult(
                False, RejectionCode.SYMBOL, "symbol must be a non-empty string", canonical
            )
        if self.allowed_symbols is not None and symbol not in self.allowed_symbols:
            return ValidationResult(
                False,
                RejectionCode.SYMBOL,
                f"symbol {symbol!r} is not allowed",
                canonical,
            )
        tones = parsed.get("tones")
        if not isinstance(tones, list) or not all(
            isinstance(tone, int) and not isinstance(tone, bool) for tone in tones
        ):
            return ValidationResult(
                False, RejectionCode.MOTIF, "tones must be a list of integers", canonical
            )
        bounds = self.tone_bounds
        if not bounds.min_count <= len(tones) <= bounds.max_count:
            return ValidationResult(
                False,
                RejectionCode.MOTIF,
                f"tones must contain {bounds.min_count} to {bounds.max_count} entries",
                canonical,
            )
        if any(tone < bounds.low or tone > bounds.high for tone in tones):
            return ValidationResult(
                False,
                RejectionCode.MOTIF,
                f"tones must be in {bounds.low}..{bounds.high}",
                canonical,
            )
        if self.truth_validator is not None:
            verdict = self.truth_validator(parsed, context)
            if not verdict.ok:
                return ValidationResult(
                    False,
                    verdict.code or RejectionCode.HONESTY,
                    verdict.reason,
                    canonical,
                )
        return ValidationResult(True, None, "ok", canonical)


@dataclass(frozen=True)
class RetryConfig:
    """Explicit bounded-retry constants; no wall-clock magic in the loop."""

    max_retries: int = 2
    base_delay_s: float = 0.25
    backoff_factor: float = 2.0
    max_delay_s: float = 4.0
    alpha_backoff: float = 0.65
    baseline_step_down: float = 0.10
    baseline_step_codes: frozenset[RejectionCode] = frozenset(
        {RejectionCode.TONE, RejectionCode.DOMINANCE}
    )

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        for name, value in (
            ("base_delay_s", self.base_delay_s),
            ("backoff_factor", self.backoff_factor),
            ("max_delay_s", self.max_delay_s),
            ("alpha_backoff", self.alpha_backoff),
            ("baseline_step_down", self.baseline_step_down),
        ):
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.backoff_factor < 1.0:
            raise ValueError("backoff_factor must be at least 1")
        if self.max_delay_s < self.base_delay_s:
            raise ValueError("max_delay_s must be >= base_delay_s")
        if self.alpha_backoff > 1.0:
            raise ValueError("alpha_backoff must be in [0, 1]")


@dataclass(frozen=True)
class StepTrace:
    """One canonical, replayable record of an attempt."""

    step: int
    attempt: int
    regime: str
    alpha: float
    technical_bypass: bool
    lambda_2: float
    d_eff: float
    coherence: float
    novelty: float
    strain: float
    resonance_window: bool
    candidate: str
    accepted: bool
    rejection_code: str | None
    reason: str

    def to_json_line(self) -> str:
        """Return canonical compact JSON for one JSONL line."""
        return json.dumps(
            asdict(self),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )


@dataclass(frozen=True)
class HarnessOutcome:
    """The structured result of one harness run."""

    step: int
    accepted: bool
    candidate: str | None
    final_alpha: float
    attempts: int
    traces: tuple[StepTrace, ...]
    rejection: StepTrace | None = None



@dataclass(frozen=True)
class Harness:
    """Generate, validate and retry with bounded exponential backoff."""

    backend: SteerableModelBackend
    controller: HyperspaceAlphaController
    rules: GlyphRuleSet
    retry: RetryConfig = RetryConfig()
    sleep_fn: Callable[[float], None] = time.sleep

    def run(
        self,
        prompt: str,
        *,
        step: int,
        topology: TopologyState,
        truth_context: TruthContext | None = None,
        is_technical_query: bool = False,
    ) -> HarnessOutcome:
        """Run one stepped generation with validation and bounded retries.

        A rejection never raises. Exhaustion returns an outcome with
        ``accepted=False`` and the final rejection trace. Backend exceptions are
        programming errors and propagate.
        """
        decision = self.controller.decide(
            topology, is_technical_query=is_technical_query
        )
        alpha = decision.alpha
        traces: list[StepTrace] = []
        previous_code: RejectionCode | None = None
        cfg = self.retry

        for attempt in range(cfg.max_retries + 1):
            raw = self.backend.generate(prompt, alpha=alpha, attempt=attempt)
            if not isinstance(raw, str):
                result = ValidationResult(
                    False,
                    RejectionCode.MALFORMED,
                    "backend output must be a string",
                    str(raw),
                )
            else:
                result = self.rules.validate(raw, truth_context=truth_context)
            code = result.code or RejectionCode.HONESTY
            candidate_text = result.canonical if result.canonical is not None else raw
            trace = StepTrace(
                step=step,
                attempt=attempt,
                regime=decision.regime.value,
                alpha=alpha,
                technical_bypass=decision.technical_bypass,
                lambda_2=topology.lambda_2,
                d_eff=topology.d_eff,
                coherence=topology.coherence,
                novelty=topology.novelty,
                strain=topology.strain,
                resonance_window=topology.resonance_window,
                candidate=candidate_text,
                accepted=result.ok,
                rejection_code=None if result.ok else code.value,
                reason=result.reason,
            )
            traces.append(trace)
            if result.ok:
                return HarnessOutcome(
                    step=step,
                    accepted=True,
                    candidate=trace.candidate,
                    final_alpha=alpha,
                    attempts=len(traces),
                    traces=tuple(traces),
                    rejection=None,
                )
            if attempt == cfg.max_retries:
                break

            delay = min(
                cfg.max_delay_s, cfg.base_delay_s * (cfg.backoff_factor**attempt)
            )
            alpha = max(0.0, alpha * cfg.alpha_backoff)
            if code in cfg.baseline_step_codes and previous_code == code:
                alpha = max(0.0, alpha - cfg.baseline_step_down)
            previous_code = code
            if delay > 0.0:
                self.sleep_fn(delay)

        return HarnessOutcome(
            step=step,
            accepted=False,
            candidate=None,
            final_alpha=alpha,
            attempts=len(traces),
            traces=tuple(traces),
            rejection=traces[-1],
        )


def write_step_trace(
    path: str | Path,
    traces: Iterable[StepTrace],
) -> None:
    """Write one canonical JSON object per line, newline terminated."""
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for trace in traces:
            handle.write(trace.to_json_line())
            handle.write("\n")


__all__ = [
    "GlyphRuleSet",
    "Harness",
    "HarnessOutcome",
    "RejectionCode",
    "RetryConfig",
    "StepTrace",
    "ToneBounds",
    "TruthContext",
    "TruthValidator",
    "TruthVerdict",
    "ValidationResult",
    "write_step_trace",
]

