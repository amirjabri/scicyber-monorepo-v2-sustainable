"""M3 integration: canonical trace replay across two fresh interpreters."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import json
import random
import subprocess
import sys
from singing_circle._engine.scicyber import (
    ControllerConfig,
    GlyphRuleSet,
    Harness,
    HyperspaceAlphaController,
    MockSteerableBackend,
    RejectionCode,
    RetryConfig,
    TopologyState,
    TruthContext,
    TruthVerdict,
)

CHILD_TEMPLATE = r'''
import json, random
from singing_circle._engine.scicyber import (
    ControllerConfig, GlyphRuleSet, Harness, HyperspaceAlphaController,
    MockSteerableBackend, RejectionCode, RetryConfig, TopologyState,
    TruthContext, TruthVerdict,
)

def validator(proposal, context):
    fields = proposal.get("fields", {})
    if isinstance(fields, dict) and fields.get("requires_resource"):
        if context.resource_level < 0.15:
            return TruthVerdict(False, "insufficient resource", RejectionCode.HONESTY)
    return TruthVerdict(True, "ok")

def candidate(symbol, tones):
    return json.dumps({
        "symbol": symbol,
        "tones": list(tones),
        "fields": {
            "requires_resource": True,
            "sender": "a",
            "target": "b",
            "day": 1,
            "loom_seed": [1, 2, 3],
            "novelty": 0.5,
        },
    }, sort_keys=True, separators=(",", ":"))

responses = (
    candidate("offer_relief", (0, 2, 4, 1)),
    candidate("propose_compact", (0, 1, 2, 3)),
)
backend = MockSteerableBackend(responses, random.Random(__SEED__))
rules = GlyphRuleSet(
    allowed_symbols=frozenset({"offer_relief", "propose_compact"}),
    truth_validator=validator,
)
harness = Harness(
    backend=backend,
    controller=HyperspaceAlphaController(ControllerConfig()),
    rules=rules,
    retry=RetryConfig(base_delay_s=0.0),
    sleep_fn=lambda _delay: None,
)
states = [
    TopologyState(lambda_2=0.4, d_eff=2.2, coherence=0.9, novelty=0.1, strain=0.1),
    TopologyState(lambda_2=0.7, d_eff=3.0, coherence=0.8, novelty=0.8, strain=0.1),
    TopologyState(lambda_2=0.2, d_eff=1.5, coherence=0.2, novelty=0.5, strain=0.8),
]
contexts = [
    TruthContext(resource_level=0.30),
    TruthContext(resource_level=0.05),
    TruthContext(resource_level=0.30),
]
technical = [False, True, False]
before = random.getstate()
outcomes = []
for step, (state, context, tech) in enumerate(zip(states, contexts, technical)):
    outcomes.append(harness.run(
        "prompt", step=step, topology=state,
        truth_context=context, is_technical_query=tech,
    ))
after = random.getstate()
print(json.dumps({
    "lines": [trace.to_json_line() for outcome in outcomes for trace in outcome.traces],
    "rng_unchanged": before == after,
    "accepted": [outcome.accepted for outcome in outcomes],
    "attempts": [outcome.attempts for outcome in outcomes],
}, sort_keys=True, separators=(",", ":")))
'''

EXHAUST_CHILD = r'''
import json, random
from singing_circle._engine.scicyber import (
    ControllerConfig, GlyphRuleSet, Harness, HyperspaceAlphaController,
    MockSteerableBackend, RetryConfig, TopologyState, TruthContext,
)
backend = MockSteerableBackend(
    ('{"symbol":"offer_relief","tones":[0,1],"fields":{}}',),
    random.Random(0),
)
harness = Harness(
    backend=backend,
    controller=HyperspaceAlphaController(ControllerConfig()),
    rules=GlyphRuleSet(),
    retry=RetryConfig(base_delay_s=0.0),
    sleep_fn=lambda _delay: None,
)
outcome = harness.run(
    "prompt", step=0, topology=TopologyState(), truth_context=TruthContext()
)
print(json.dumps({
    "accepted": outcome.accepted,
    "attempts": outcome.attempts,
    "code": None if outcome.rejection is None else outcome.rejection.rejection_code,
}, sort_keys=True, separators=(",", ":")))
'''

def child(seed: int) -> dict:
    code = CHILD_TEMPLATE.replace("__SEED__", str(seed))
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)

def local(seed: int) -> dict:
    def validator(proposal, context):
        fields = proposal.get("fields", {})
        if (
            isinstance(fields, dict)
            and fields.get("requires_resource")
            and context.resource_level < 0.15
        ):
            return TruthVerdict(False, "insufficient resource", RejectionCode.HONESTY)
        return TruthVerdict(True, "ok")

    def candidate(symbol: str, tones: tuple[int, ...]) -> str:
        return json.dumps(
            {
                "symbol": symbol,
                "tones": list(tones),
                "fields": {
                    "requires_resource": True,
                    "sender": "a",
                    "target": "b",
                    "day": 1,
                    "loom_seed": [1, 2, 3],
                    "novelty": 0.5,
                },
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    backend = MockSteerableBackend(
        (
            candidate("offer_relief", (0, 2, 4, 1)),
            candidate("propose_compact", (0, 1, 2, 3)),
        ),
        random.Random(seed),
    )
    rules = GlyphRuleSet(
        allowed_symbols=frozenset({"offer_relief", "propose_compact"}),
        truth_validator=validator,
    )
    harness = Harness(
        backend=backend,
        controller=HyperspaceAlphaController(ControllerConfig()),
        rules=rules,
        retry=RetryConfig(base_delay_s=0.0),
        sleep_fn=lambda _delay: None,
    )
    states = [
        TopologyState(lambda_2=0.4, d_eff=2.2, coherence=0.9, novelty=0.1, strain=0.1),
        TopologyState(lambda_2=0.7, d_eff=3.0, coherence=0.8, novelty=0.8, strain=0.1),
        TopologyState(lambda_2=0.2, d_eff=1.5, coherence=0.2, novelty=0.5, strain=0.8),
    ]
    contexts = [
        TruthContext(resource_level=0.30),
        TruthContext(resource_level=0.05),
        TruthContext(resource_level=0.30),
    ]
    before = random.getstate()
    outcomes = []
    for step, (state, context, tech) in enumerate(
        zip(states, contexts, [False, True, False])
    ):
        outcomes.append(
            harness.run(
                "prompt", step=step, topology=state,
                truth_context=context, is_technical_query=tech,
            )
        )
    after = random.getstate()
    return {
        "lines": [trace.to_json_line() for outcome in outcomes for trace in outcome.traces],
        "rng_unchanged": before == after,
        "accepted": [outcome.accepted for outcome in outcomes],
        "attempts": [outcome.attempts for outcome in outcomes],
    }

class TestPortedHarnessReplayPy(unittest.TestCase):
    def test_two_interpreters_agree_byte_for_byte(self) -> None:
        first = child(7)
        second = child(7)
        assert first == second
        assert first["lines"] == second["lines"]
        assert len(first["lines"]) >= 3

    def test_in_process_matches_a_fresh_interpreter(self) -> None:
        assert local(7) == child(7)

    def test_global_rng_is_untouched(self) -> None:
        result = child(7)
        assert result["rng_unchanged"] is True

    def test_trace_contains_retry_and_technical_bypass(self) -> None:
        result = child(7)
        assert result["accepted"] == [True, False, True]
        assert result["attempts"] == [1, 3, 1]
        parsed = [json.loads(line) for line in result["lines"]]
        bypass = [line for line in parsed if line["technical_bypass"]]
        assert bypass
        assert all(line["alpha"] == 0.0 for line in bypass)
        assert any(line["rejection_code"] == "honesty" for line in parsed)

    def test_different_seeds_diverge(self) -> None:
        assert child(7)["lines"] != child(8)["lines"]

    def test_trace_lines_are_canonical(self) -> None:
        for line in child(7)["lines"]:
            assert line == json.dumps(
                json.loads(line), sort_keys=True, separators=(",", ":"), ensure_ascii=False
            )

    def test_exhaustion_outcome_is_structured(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-c", EXHAUST_CHILD],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        result = json.loads(proc.stdout)
        assert result == {"accepted": False, "attempts": 3, "code": "motif"}

    def test_trace_is_plain_json_lines(self) -> None:
        lines = child(7)["lines"]
        assert all("\n" not in line for line in lines)
        assert all(line.startswith("{") and line.endswith("}") for line in lines)


if __name__ == "__main__":
    unittest.main()
