import json
import tempfile
import unittest
from pathlib import Path

from dialectic_lab import (
    ABLATION_ARMS,
    DualRateWorker,
    LexiconProjectionCassette,
    RetryContext,
    RollingTelemetryQueue,
    build_schedule,
    fast_dt_cbf_check,
    fast_gl_honest_06_check,
    run_ablation,
    split_think_and_answer,
    summarize_ablation,
)
from dialectic_lab.dual_rate import FALLBACK_PROPOSAL
from dialectic_lab.ouro_ablation import (
    ABLATION_CASES,
    CARTRIDGE_INSTRUCTION,
    arm_prompt,
    deterministic_fallback_backend,
)
from glyphlang import LatentLoopTelemetry

VALID_PAYLOAD = {
    "source_domain": "kula_ring_exchange",
    "target_domain": "multi_agent_code_review",
    "shared_invariant": "Directed 3-cycle circulation prevents dyadic hoarding.",
    "variable_map": [["ring_flow", "review_routing"], ["dyadic_clique", "two_agent_loop"]],
    "falsifier": "If 3-cycle routing fails to reduce seeded defects over 20 trials, reject.",
}


class TestOuroThinkingTrace(unittest.TestCase):
    def test_split_think_and_answer_separates_reasoning(self) -> None:
        raw = "<think>step 1: map flow\nstep 2: check falsifier</think>\n{\"ok\": true}"
        thinking, answer = split_think_and_answer(raw)
        self.assertEqual(thinking, "step 1: map flow\nstep 2: check falsifier")
        self.assertEqual(answer, '{"ok": true}')
        plain_think, plain_answer = split_think_and_answer("just a payload")
        self.assertEqual(plain_think, "")
        self.assertEqual(plain_answer, "just a payload")
        many_thinking, many_answer = split_think_and_answer(
            "<think>a</think>middle<think>b</think>end"
        )
        self.assertEqual(many_thinking, "a\nb")
        self.assertEqual(many_answer, "middleend")

    def test_ouro_port_requires_torch_when_unavailable(self) -> None:
        try:
            import torch  # noqa: F401
        except ImportError:
            from dialectic_lab.ouro_loop_port import OuroPyTorchLoopPort

            with self.assertRaises(RuntimeError):
                OuroPyTorchLoopPort(model_id="ByteDance/Ouro-1.4B-Thinking")
        else:
            self.skipTest("torch present; runtime-guard path not exercised")


class TestDualRateWorker(unittest.TestCase):
    def test_rolling_queue_is_latest_wins(self) -> None:
        queue = RollingTelemetryQueue(maxsize=1)
        self.assertEqual(queue.maxsize, 1)
        self.assertIsNone(queue.latest())
        queue.push({"n": 1})
        queue.push({"n": 2})
        queue.push({"n": 3})
        self.assertEqual(queue.latest(), {"n": 3})
        self.assertEqual(queue.drain(), ({"n": 3},))
        self.assertIsNone(queue.latest())
        with self.assertRaises(ValueError):
            RollingTelemetryQueue(maxsize=0)

    def test_fast_deterministic_checks(self) -> None:
        ok, reason = fast_gl_honest_06_check(VALID_PAYLOAD)
        self.assertTrue(ok)
        self.assertEqual(reason, "gl_honest_06_ok")
        bad_ok, bad_reason = fast_gl_honest_06_check({"source_domain": "a"})
        self.assertFalse(bad_ok)
        self.assertTrue(bad_reason.startswith("gl_honest_06:"))
        self.assertTrue(fast_dt_cbf_check(7.0)[0])
        self.assertFalse(fast_dt_cbf_check(7.5)[0])
        self.assertFalse(fast_dt_cbf_check(float("nan"))[0])
        worker = DualRateWorker()
        self.assertTrue(worker.fast_check(VALID_PAYLOAD)[0])
        self.assertFalse(worker.fast_check({**VALID_PAYLOAD, "claimed_units": 9.0})[0])

    def test_retry_counterexamples_feed_back_then_admit(self) -> None:
        seen_contexts: list[RetryContext] = []

        def slow(prompt: str, context: RetryContext):
            seen_contexts.append(context)
            telemetry = LatentLoopTelemetry((0.4, 0.2, 0.1, 0.05), 3.0, 64)
            if len(seen_contexts) == 1:
                return {"source_domain": "a", "target_domain": "b"}, telemetry
            return dict(VALID_PAYLOAD), telemetry

        worker = DualRateWorker(max_retries=2)
        result = worker.run("prompt", slow)
        self.assertTrue(result.admitted)
        self.assertEqual(result.attempts, 2)
        self.assertFalse(result.used_fallback)
        self.assertEqual(len(result.counterexamples), 1)
        self.assertEqual(result.counterexamples[0].stage, "gl_honest_06")
        self.assertEqual(len(seen_contexts), 2)
        self.assertEqual(seen_contexts[0].counterexamples, ())
        self.assertEqual(len(seen_contexts[1].counterexamples), 1)
        self.assertIn("rejected by deterministic checks", seen_contexts[1].as_prompt_suffix())
        self.assertEqual(worker.telemetry_queue.latest(), result.telemetry)

    def test_exhausted_retries_fall_back_to_deterministic_baseline(self) -> None:
        calls = {"n": 0}

        def always_bad(prompt: str, context: RetryContext):
            calls["n"] += 1
            return {"claimed_units": 100.0}, None

        worker = DualRateWorker(max_retries=2)
        result = worker.run("prompt", always_bad)
        self.assertTrue(result.admitted)
        self.assertTrue(result.used_fallback)
        self.assertEqual(calls["n"], 3)
        self.assertEqual(result.attempts, 3)
        self.assertEqual(dict(result.proposal), FALLBACK_PROPOSAL)
        self.assertEqual(len(result.counterexamples), 3)
        self.assertTrue(result.verdict_reason.startswith("fallback:"))
        self.assertTrue(fast_gl_honest_06_check(result.proposal)[0])


class TestLexiconProjectionCassetteAndAblation(unittest.TestCase):
    def test_lexicon_projection_cassette_writes_canonical_jsonl(self) -> None:
        payloads = (
            VALID_PAYLOAD,
            {
                "source_domain": "firebreak_corridor",
                "target_domain": "immune_checkpoint_density",
                "shared_invariant": "Corridor culling slows front propagation.",
                "variable_map": [["fuel_gap", "checkpoint_density"], ["wind", "cytokine"]],
                "falsifier": "If checkpoint density fails to predict front speed in assays, reject.",
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            cassette = LexiconProjectionCassette(Path(tmp) / "lexicon.jsonl")
            projection = cassette.build_projection(payloads, kula_circulation_ratio=0.82)
            record = cassette.record(prompt="map kula", projection=projection, arm="steered")
            self.assertEqual(record["n_glyphs"], 6)
            self.assertEqual(record["n_bridges"], 4)
            self.assertEqual(record["n_myths"], 1)
            self.assertTrue(record["mirror_monolinear"])
            self.assertEqual(record["mirror_component_count"], 1)
            self.assertEqual(record["arm"], "steered")
            self.assertEqual(record["glyph_nodes"], sorted(record["glyph_nodes"]))
            self.assertEqual(cassette.read_all(), [record])
            raw = (Path(tmp) / "lexicon.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw), 1)
            self.assertEqual(raw[0], json.dumps(record, sort_keys=True, separators=(",", ":")))

    def test_ablation_arms_schedules_and_prompts(self) -> None:
        self.assertEqual(ABLATION_ARMS, ("unsteered", "prompt_only", "per_loop_steered"))
        self.assertEqual(len(ABLATION_CASES), 10)
        steered = build_schedule(arm="per_loop_steered")
        self.assertEqual(tuple(steered.loop_alphas), (0.35, 0.35, 0.0, 0.0))
        self.assertTrue(steered.loop_alphas[0] > 0.0 and steered.loop_alphas[1] > 0.0)
        self.assertEqual(steered.loop_alphas[2], 0.0)
        self.assertEqual(steered.loop_alphas[3], 0.0)
        for arm in ("unsteered", "prompt_only"):
            self.assertEqual(tuple(build_schedule(arm=arm).loop_alphas), (0.0,) * 4)
        case = ABLATION_CASES[0]
        self.assertNotIn(CARTRIDGE_INSTRUCTION, arm_prompt(case, "unsteered"))
        self.assertIn(CARTRIDGE_INSTRUCTION, arm_prompt(case, "prompt_only"))
        self.assertIn(CARTRIDGE_INSTRUCTION, arm_prompt(case, "per_loop_steered"))
        with self.assertRaises(ValueError):
            build_schedule(arm="not-an-arm")

    def test_fallback_backend_is_deterministic_and_labelled(self) -> None:
        case = ABLATION_CASES[0]
        left = deterministic_fallback_backend("per_loop_steered", case)
        right = deterministic_fallback_backend("per_loop_steered", case)
        self.assertEqual(left, right)
        self.assertTrue(fast_gl_honest_06_check(left[0])[0])
        self.assertFalse(fast_gl_honest_06_check(deterministic_fallback_backend("unsteered", case)[0])[0])

    def test_run_ablation_writes_thirty_records_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "ablation.jsonl"
            records = run_ablation(out_path=target)
            self.assertEqual(len(records), 30)
            lines = target.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 30)
            parsed = [json.loads(line) for line in lines]
            self.assertEqual(parsed[0]["backend"], "deterministic_fallback")
            self.assertEqual({row["backend"] for row in parsed}, {"deterministic_fallback"})
            summary = summarize_ablation(records)
            self.assertEqual(summary["unsteered"]["admitted"], 0)
            self.assertEqual(summary["prompt_only"]["admitted"], 0)
            self.assertEqual(summary["per_loop_steered"]["admitted"], 10)
            self.assertEqual(summary["per_loop_steered"]["pass_rate"], 1.0)
            self.assertLess(
                summary["per_loop_steered"]["mean_effective_depth"],
                summary["unsteered"]["mean_effective_depth"],
            )
            again = run_ablation(out_path=Path(tmp) / "ablation2.jsonl")
            self.assertEqual(records, again)
            with self.assertRaises(ValueError):
                run_ablation(backend="unknown", out_path=target)
            with self.assertRaises(ValueError):
                run_ablation(backend="ouro", out_path=target)


if __name__ == "__main__":
    unittest.main()
