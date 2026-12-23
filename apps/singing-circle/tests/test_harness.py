"""Tier 1 harness: rules, truth seam, bounded retry, and canonical traces."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import dataclasses
import json
from collections.abc import Mapping
from singing_circle._engine.scicyber.harness import (
    GlyphRuleSet,
    Harness,
    RejectionCode,
    RetryConfig,
    StepTrace,
    ToneBounds,
    TruthContext,
    TruthVerdict,
    ValidationResult,
    write_step_trace,
)
from singing_circle._engine.scicyber.steering import (
    ControllerConfig,
    HyperspaceAlphaController,
    SteerableModelBackend,
)
from singing_circle._engine.scicyber.topology import TopologyState

def topology(**over: object) -> TopologyState:
    base: dict[str, object] = {
        "lambda_2": 0.5,
        "d_eff": 2.5,
        "coherence": 0.9,
        "novelty": 0.0,
        "strain": 0.1,
        "resonance_window": False,
    }
    base.update(over)
    return TopologyState(**base)  # type: ignore[arg-type]

def candidate(
    symbol: str = "offer_relief",
    tones: tuple[int, ...] = (0, 2, 4, 1),
    **fields: object,
) -> str:
    return json.dumps(
        {"symbol": symbol, "tones": list(tones), "fields": fields},
        sort_keys=True,
        separators=(",", ":"),
    )

def context_validator(
    proposal: Mapping[str, object], context: TruthContext
) -> TruthVerdict:
    fields = proposal.get("fields", {})
    if (
        isinstance(fields, Mapping)
        and fields.get("requires_resource")
        and context.resource_level < 0.15
    ):
        return TruthVerdict(False, "insufficient resource", RejectionCode.HONESTY)
    return TruthVerdict(True, "ok")

class ScriptedBackend:
    """A test-only backend that returns responses by attempt index."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls: list[float] = []

    def generate(self, prompt: str, *, alpha: float, attempt: int) -> str:
        self.calls.append(alpha)
        index = min(attempt, len(self.responses) - 1)
        return self.responses[index]

class SequenceValidator:
    def __init__(self, verdicts: list[TruthVerdict]) -> None:
        self.verdicts = verdicts
        self.index = 0

    def __call__(
        self, proposal: Mapping[str, object], context: TruthContext
    ) -> TruthVerdict:
        index = min(self.index, len(self.verdicts) - 1)
        self.index += 1
        return self.verdicts[index]

def make_harness(
    responses: list[str],
    *,
    rules: GlyphRuleSet | None = None,
    retry: RetryConfig | None = None,
    sleep_fn=None,
) -> tuple[Harness, ScriptedBackend]:
    backend = ScriptedBackend(responses)
    rule_set = rules or GlyphRuleSet(
        allowed_symbols=frozenset({"offer_relief", "propose_compact", "gift_artifact"}),
        truth_validator=context_validator,
    )
    harness = Harness(
        backend=backend,  # type: ignore[arg-type]
        controller=HyperspaceAlphaController(ControllerConfig()),
        rules=rule_set,
        retry=retry or RetryConfig(base_delay_s=0.0),
        sleep_fn=sleep_fn or (lambda _delay: None),
    )
    return harness, backend

class ExplodingBackend:
    def generate(self, prompt: str, *, alpha: float, attempt: int) -> str:
        raise RuntimeError("backend exploded")

class TestPortedHarnessPy(unittest.TestCase):
    def test_rule_set_accepts_valid_candidate(self) -> None:
        result = GlyphRuleSet().validate(candidate())
        assert result.ok is True
        assert result.code is None
        assert result.reason == "ok"
        assert result.canonical is not None

    def test_rule_set_rejects_malformed_json(self) -> None:
        result = GlyphRuleSet().validate("{")
        assert result.ok is False
        assert result.code is RejectionCode.MALFORMED

    def test_rule_set_rejects_non_object_json(self) -> None:
        result = GlyphRuleSet().validate("[]")
        assert result.ok is False
        assert result.code is RejectionCode.MALFORMED

    def test_rule_set_rejects_missing_symbol(self) -> None:
        result = GlyphRuleSet().validate(json.dumps({"tones": [0, 1, 2, 3]}))
        assert result.ok is False
        assert result.code is RejectionCode.SYMBOL

    def test_rule_set_rejects_unknown_symbol(self) -> None:
        rules = GlyphRuleSet(allowed_symbols=frozenset({"offer_relief"}))
        result = rules.validate(candidate(symbol="other"))
        assert result.ok is False
        assert result.code is RejectionCode.SYMBOL

    def test_rule_set_none_symbols_accepts_any_nonempty(self) -> None:
        assert GlyphRuleSet(allowed_symbols=None).validate(candidate(symbol="north")).ok

    def test_rule_set_tone_count_bounds(self) -> None:
        for tones in [(0, 1, 2), (0, 1, 2, 3, 4, 0, 1, 2, 3)]:
            with self.subTest(tones=tones):
                result = GlyphRuleSet().validate(candidate(tones=tones))
                assert result.ok is False
                assert result.code is RejectionCode.MOTIF

    def test_rule_set_tone_range_bounds(self) -> None:
        for tones in [(-1, 0, 1, 2), (0, 1, 2, 5)]:
            with self.subTest(tones=tones):
                result = GlyphRuleSet().validate(candidate(tones=tones))
                assert result.ok is False
                assert result.code is RejectionCode.MOTIF

    def test_rule_set_rejects_bool_tones(self) -> None:
        raw = json.dumps({"symbol": "offer_relief", "tones": [True, 0, 1, 2]})
        result = GlyphRuleSet().validate(raw)
        assert result.ok is False
        assert result.code is RejectionCode.MOTIF

    def test_rule_set_calls_validator_with_context(self) -> None:
        seen: dict[str, object] = {}

        def validator(
            proposal: Mapping[str, object], context: TruthContext
        ) -> TruthVerdict:
            seen["proposal"] = proposal
            seen["context"] = context
            return TruthVerdict(True, "ok")

        rules = GlyphRuleSet(truth_validator=validator)
        result = rules.validate(candidate(), truth_context=TruthContext(resource_level=0.2))
        assert result.ok is True
        assert isinstance(seen["proposal"], dict)
        assert seen["context"] == TruthContext(resource_level=0.2)

    def test_rule_set_validator_rejection_becomes_honesty(self) -> None:
        def validator(
            proposal: Mapping[str, object], context: TruthContext
        ) -> TruthVerdict:
            return TruthVerdict(False, "not supported", RejectionCode.HONESTY)

        result = GlyphRuleSet(truth_validator=validator).validate(candidate())
        assert result.ok is False
        assert result.code is RejectionCode.HONESTY
        assert result.reason == "not supported"

    def test_rule_set_uses_default_context(self) -> None:
        def validator(
            proposal: Mapping[str, object], context: TruthContext
        ) -> TruthVerdict:
            assert context == TruthContext()
            return TruthVerdict(True)

        assert GlyphRuleSet(truth_validator=validator).validate(candidate()).ok is True

    def test_rule_set_canonical_candidate_is_sorted_and_compact(self) -> None:
        raw = (
            '{ "tones": [0, 2, 4, 1], "symbol": "offer_relief",'
            ' "fields": {"b": 2, "a": 1} }'
        )
        result = GlyphRuleSet().validate(raw)
        expected = json.dumps(
            json.loads(raw), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        assert result.canonical == expected

    def test_tone_bounds_validate_ordering(self) -> None:
        with self.assertRaisesRegex(ValueError, "min_count"):
            ToneBounds(min_count=9, max_count=4)
        with self.assertRaisesRegex(ValueError, "low"):
            ToneBounds(low=5, high=1)

    def test_success_first_attempt(self) -> None:
        sleeps: list[float] = []
        harness, backend = make_harness([candidate()], sleep_fn=sleeps.append)
        outcome = harness.run("prompt", step=1, topology=topology())
        assert outcome.accepted is True
        assert outcome.attempts == 1
        assert outcome.candidate is not None
        assert len(outcome.traces) == 1
        assert sleeps == []
        assert backend.calls == [approx(0.72)]

    def test_reject_then_success(self) -> None:
        sleeps: list[float] = []
        harness, backend = make_harness(
            [candidate(tones=(0, 1, 2)), candidate()],
            retry=RetryConfig(),
            sleep_fn=sleeps.append,
        )
        base = HyperspaceAlphaController(ControllerConfig()).alpha(topology())
        outcome = harness.run("prompt", step=1, topology=topology())
        assert outcome.accepted is True
        assert outcome.attempts == 2
        assert sleeps == [approx(0.25)]
        assert backend.calls[0] == approx(base)
        assert backend.calls[1] == approx(base * 0.65)
        assert outcome.traces[0].rejection_code == RejectionCode.MOTIF.value

    def test_retries_exhaust_cleanly(self) -> None:
        sleeps: list[float] = []
        harness, _backend = make_harness(
            [candidate(tones=(0, 1, 2))],
            retry=RetryConfig(),
            sleep_fn=sleeps.append,
        )
        outcome = harness.run("prompt", step=1, topology=topology())
        assert outcome.accepted is False
        assert outcome.candidate is None
        assert outcome.attempts == 3
        assert len(outcome.traces) == 3
        assert outcome.rejection is not None
        assert outcome.rejection.rejection_code == RejectionCode.MOTIF.value
        assert sleeps == [approx(0.25), approx(0.5)]

    def test_backoff_is_bounded(self) -> None:
        sleeps: list[float] = []
        retry = RetryConfig(
            max_retries=3, base_delay_s=1.0, backoff_factor=10.0, max_delay_s=2.0
        )
        harness, _backend = make_harness(
            [candidate(tones=(0, 1, 2))], retry=retry, sleep_fn=sleeps.append
        )
        outcome = harness.run("prompt", step=1, topology=topology())
        assert outcome.attempts == 4
        assert sleeps == [approx(1.0), approx(2.0), approx(2.0)]

    def test_zero_base_delay_skips_sleep(self) -> None:
        sleeps: list[float] = []
        harness, _backend = make_harness(
            [candidate(tones=(0, 1, 2))],
            retry=RetryConfig(base_delay_s=0.0),
            sleep_fn=sleeps.append,
        )
        harness.run("prompt", step=1, topology=topology())
        assert sleeps == []

    def test_alpha_backoff_is_multiplicative(self) -> None:
        harness, _backend = make_harness([candidate(tones=(0, 1, 2))])
        base = HyperspaceAlphaController(ControllerConfig()).alpha(topology())
        outcome = harness.run("prompt", step=1, topology=topology())
        assert [trace.alpha for trace in outcome.traces] == approx(
            [base, base * 0.65, base * 0.65 * 0.65]
        )

    def test_alpha_never_negative(self) -> None:
        harness, _backend = make_harness(
            [candidate(tones=(0, 1, 2))],
            retry=RetryConfig(base_delay_s=0.0, alpha_backoff=0.0),
        )
        outcome = harness.run("prompt", step=1, topology=topology())
        assert [trace.alpha for trace in outcome.traces] == [approx(0.72), 0.0, 0.0]

    def test_persistent_tone_steps_baseline_down(self) -> None:
        validator = SequenceValidator(
            [TruthVerdict(False, "tone", RejectionCode.TONE)] * 3
        )
        rules = GlyphRuleSet(truth_validator=validator)
        harness, _backend = make_harness(
            [candidate()], rules=rules, retry=RetryConfig(base_delay_s=0.0)
        )
        base = HyperspaceAlphaController(ControllerConfig()).alpha(topology())
        outcome = harness.run("prompt", step=1, topology=topology())
        expected = [base, base * 0.65, max(0.0, base * 0.65 * 0.65 - 0.10)]
        assert [trace.alpha for trace in outcome.traces] == approx(expected)

    def test_persistent_requires_same_consecutive_code(self) -> None:
        validator = SequenceValidator(
            [
                TruthVerdict(False, "tone", RejectionCode.TONE),
                TruthVerdict(False, "honesty", RejectionCode.HONESTY),
                TruthVerdict(False, "honesty", RejectionCode.HONESTY),
            ]
        )
        rules = GlyphRuleSet(truth_validator=validator)
        harness, _backend = make_harness(
            [candidate()], rules=rules, retry=RetryConfig(base_delay_s=0.0)
        )
        base = HyperspaceAlphaController(ControllerConfig()).alpha(topology())
        outcome = harness.run("prompt", step=1, topology=topology())
        assert [trace.alpha for trace in outcome.traces] == approx(
            [base, base * 0.65, base * 0.65 * 0.65]
        )

    def test_technical_query_alpha_zero_reaches_backend(self) -> None:
        harness, backend = make_harness([candidate()])
        outcome = harness.run(
            "prompt",
            step=1,
            topology=topology(novelty=0.9, coherence=0.9),
            is_technical_query=True,
        )
        assert outcome.accepted is True
        assert outcome.final_alpha == 0.0
        assert backend.calls == [0.0]
        assert outcome.traces[0].technical_bypass is True

    def test_technical_query_retries_stay_at_zero(self) -> None:
        harness, backend = make_harness([candidate(tones=(0, 1, 2))])
        outcome = harness.run(
            "prompt",
            step=1,
            topology=topology(novelty=0.9, coherence=0.9),
            is_technical_query=True,
        )
        assert outcome.accepted is False
        assert backend.calls == [0.0, 0.0, 0.0]
        assert all(trace.alpha == 0.0 for trace in outcome.traces)

    def test_malformed_backend_output_is_retried(self) -> None:
        harness, _backend = make_harness(["{"])
        outcome = harness.run("prompt", step=1, topology=topology())
        assert outcome.accepted is False
        assert outcome.attempts == 3
        assert outcome.traces[0].rejection_code == RejectionCode.MALFORMED.value

    def test_backend_exception_propagates(self) -> None:
        harness = Harness(
            backend=ExplodingBackend(),  # type: ignore[arg-type]
            controller=HyperspaceAlphaController(ControllerConfig()),
            rules=GlyphRuleSet(),
            retry=RetryConfig(base_delay_s=0.0),
            sleep_fn=lambda _delay: None,
        )
        with self.assertRaisesRegex(RuntimeError, "exploded"):
            harness.run("prompt", step=1, topology=topology())

    def test_trace_line_is_canonical(self) -> None:
        trace = StepTrace(
            step=3,
            attempt=1,
            regime="optimal",
            alpha=1.0,
            technical_bypass=False,
            lambda_2=0.5,
            d_eff=2.5,
            coherence=0.9,
            novelty=0.8,
            strain=0.1,
            resonance_window=False,
            candidate=candidate(),
            accepted=True,
            rejection_code=None,
            reason="ok",
        )
        expected = json.dumps(
            dataclasses.asdict(trace),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        assert trace.to_json_line() == expected

    def test_write_step_trace_writes_jsonl(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        harness, _backend = make_harness([candidate(tones=(0, 1, 2))])
        outcome = harness.run("prompt", step=1, topology=topology())
        path = tmp_path / "trace.jsonl"
        write_step_trace(path, outcome.traces)
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == outcome.attempts
        assert [line for line in lines] == [trace.to_json_line() for trace in outcome.traces]
        assert path.read_text(encoding="utf-8").endswith("\n")

    def test_outcome_traces_are_immutable_tuple(self) -> None:
        harness, _backend = make_harness([candidate()])
        outcome = harness.run("prompt", step=1, topology=topology())
        assert isinstance(outcome.traces, tuple)

    def test_harness_is_frozen(self) -> None:
        harness, _backend = make_harness([candidate()])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            harness.retry = RetryConfig()  # type: ignore[misc]

    def test_scripted_backend_satisfies_protocol(self) -> None:
        harness, backend = make_harness([candidate()])
        assert isinstance(backend, SteerableModelBackend)
        assert isinstance(harness, Harness)
        assert isinstance(GlyphRuleSet().validate(candidate()), ValidationResult)


if __name__ == "__main__":
    unittest.main()
