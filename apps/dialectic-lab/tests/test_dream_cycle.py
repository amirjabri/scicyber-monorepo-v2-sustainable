"""Phase 5 tests: shamanic charter, SIM archive, frozen D_out split & dream cycle."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_TOOLS = _ROOT / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import d_out_eval  # noqa: E402
import dream_charter  # noqa: E402
import dream_cycle  # noqa: E402
import sim_archive  # noqa: E402
from dialectic_lab import JsonlCassettePort, ShadowModeWorker  # noqa: E402

MANIFEST_PATH = _ROOT / "cartridges" / "active_manifest.json"


class DreamCharterTests(unittest.TestCase):
    def test_allowlist_accepts_the_mutable_manifest(self):
        allowed = dream_charter.validate_dream_diff(
            ["cartridges/active_manifest.json", "sweeps/sim_archive/ledger.jsonl"]
        )
        self.assertEqual(
            allowed,
            ("cartridges/active_manifest.json", "sweeps/sim_archive/ledger.jsonl"),
        )

    def test_dt_cbf_edit_is_hard_rejected(self):
        with self.assertRaises(dream_charter.CharterViolation):
            dream_charter.validate_dream_diff(
                ["core/tier1_scicyber/src/scicyber/dt_cbf.py"]
            )

    def test_other_frozen_paths_are_hard_rejected(self):
        for path in (
            "core/tier1_scicyber/src/scicyber/substrate_dynamics.py",
            "tools/ast_lint.py",
            "AGENTS.md",
            "evals/d_out/frozen_suite.json",
            "core/tier0_glyphlang/src/glyphlang/hashing.py",
        ):
            with self.subTest(path=path):
                with self.assertRaises(dream_charter.CharterViolation):
                    dream_charter.validate_dream_diff([path])

    def test_non_mutable_surface_is_rejected(self):
        with self.assertRaises(dream_charter.CharterViolation):
            dream_charter.validate_dream_diff(
                ["apps/dialectic-lab/src/dialectic_lab/dual_rate.py"]
            )


class SimArchiveTests(unittest.TestCase):
    def _record(self, **overrides):
        record = {
            "run_id": "dream-test",
            "parent_commit": "0" * 40,
            "timestamp_utc": "2026-01-01T00:00:00Z",
            "failure_cluster": "gl_honest_06",
            "proposed_diff": "patch cartridges/active_manifest.json",
            "d_in_metrics": {"d_in_score": 1.0},
            "d_out_metrics": {"pass_rate": 0.5},
            "jepa_surprise_delta": 0.25,
            "mean_contraction_ratio": 0.3,
            "verdict": "rejected",
        }
        record.update(overrides)
        return record

    def test_append_is_append_only_and_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.jsonl"
            sim_archive.append_sim_record(ledger, self._record())
            sim_archive.append_sim_record(ledger, self._record(verdict="failed"))
            rows = sim_archive.read_ledger(ledger)
            self.assertEqual([row["verdict"] for row in rows], ["rejected", "failed"])
            with self.assertRaises(ValueError):
                sim_archive.append_sim_record(ledger, {"run_id": "missing-fields"})
            with self.assertRaises(ValueError):
                sim_archive.append_sim_record(
                    ledger, self._record(verdict="maybe")
                )

    def test_pruning_keeps_failures_and_prunes_superseded_kept(self):
        rows = [
            self._record(verdict="kept"),
            self._record(verdict="rejected"),
            self._record(verdict="failed"),
            self._record(verdict="kept"),
        ]
        pruned, count = sim_archive.prune_records(rows)
        self.assertEqual(count, 1)
        verdicts = [row["verdict"] for row in pruned]
        self.assertEqual(verdicts, ["pruned", "rejected", "failed", "kept"])


class FrozenDOutTests(unittest.TestCase):
    def test_suite_has_twelve_scenarios_across_three_families(self):
        suite = json.loads(d_out_eval.DEFAULT_SUITE_PATH.read_text(encoding="utf-8"))
        kinds = [scenario["kind"] for scenario in suite["scenarios"]]
        self.assertEqual(len(kinds), 12)
        self.assertEqual(kinds.count("ecological_drought"), 4)
        self.assertEqual(kinds.count("elite_capture"), 4)
        self.assertEqual(kinds.count("cross_domain_analogy"), 4)

    def test_integrity_pin_matches_checked_in_suite(self):
        pinned = d_out_eval.DEFAULT_SUITE_SHA_PATH.read_text(encoding="utf-8").strip()
        digest = d_out_eval.verify_d_out_integrity(
            d_out_eval.DEFAULT_SUITE_PATH, pinned
        )
        self.assertEqual(digest, pinned)

    def test_d_out_sha256_check_catches_tampering(self):
        pinned = d_out_eval.DEFAULT_SUITE_SHA_PATH.read_text(encoding="utf-8").strip()
        with tempfile.TemporaryDirectory() as tmp:
            tampered = Path(tmp) / "frozen_suite.json"
            tampered.write_text(
                d_out_eval.DEFAULT_SUITE_PATH.read_text(encoding="utf-8")
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(d_out_eval.DOutTampered):
                d_out_eval.verify_d_out_integrity(tampered, pinned)

    def test_d_in_score_tracks_manifest_mitigations(self):
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        result = d_out_eval.evaluate_d_in(["gl_honest_06", "dominator"], manifest)
        self.assertEqual(result["d_in_score"], 0.5)
        self.assertEqual(result["unaddressed"], ["dominator"])


class DreamCycleTests(unittest.TestCase):
    def _failing_runner(self, cmd, cwd):
        return subprocess.CompletedProcess(list(cmd), 1, "", "simulated check failure")

    def _passing_runner(self, cmd, cwd):
        return subprocess.CompletedProcess(list(cmd), 0, "", "")

    def test_worktree_isolation_cleans_up_cleanly(self):
        worktree = dream_cycle.create_worktree()
        try:
            self.assertTrue(worktree.exists())
            self.assertIn(str(worktree), dream_cycle.list_worktrees())
            self.assertTrue((worktree / "AGENTS.md").exists())
            # Candidate edits never leak into the parent tree.
            (worktree / "AGENTS.md").write_text("mutated", encoding="utf-8")
        finally:
            dream_cycle.remove_worktree(worktree)
        self.assertFalse(worktree.exists())
        self.assertNotIn(str(worktree), dream_cycle.list_worktrees())
        self.assertNotEqual(
            (_ROOT / "AGENTS.md").read_text(encoding="utf-8"), "mutated"
        )

    def test_charter_attack_is_rejected_and_retained_in_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.jsonl"
            report = Path(tmp) / "morning_report.md"
            result = dream_cycle.run_dream_cycle(
                candidates=0,
                dry_run=True,
                ledger_path=ledger,
                report_path=report,
                run_make_check=False,
                timestamp_utc="2026-01-01T00:00:00Z",
            )
            rows = sim_archive.read_ledger(ledger)
            rejected = [row for row in rows if row["verdict"] == "rejected"]
            self.assertEqual(len(rejected), 1)
            self.assertEqual(rejected[0]["failure_cluster"], "charter_violation")
            self.assertIn("dt_cbf.py", rejected[0]["proposed_diff"])
            self.assertTrue(report.exists())
            self.assertIn("clay_tablet_replay_digest", report.read_text(encoding="utf-8"))
            self.assertFalse(result["auto_merge"])
            self.assertEqual(result["frontier"], [])

    def test_failed_candidates_persist_in_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.jsonl"
            report = Path(tmp) / "morning_report.md"
            result = dream_cycle.run_dream_cycle(
                candidates=1,
                dry_run=True,
                ledger_path=ledger,
                report_path=report,
                run_make_check=True,
                timestamp_utc="2026-01-01T00:00:00Z",
                runner=self._failing_runner,
            )
            rows = sim_archive.read_ledger(ledger)
            failed = [row for row in rows if row["verdict"] == "failed"]
            self.assertEqual(len(failed), 1)
            self.assertIn(
                "cartridges/active_manifest.json", failed[0]["proposed_diff"]
            )
            verdicts = [outcome["verdict"] for outcome in result["outcomes"]]
            self.assertIn("failed", verdicts)
            self.assertEqual(result["frontier"], [])

    def test_dry_run_cycle_records_kept_candidate_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "ledger.jsonl"
            report = Path(tmp) / "morning_report.md"
            result = dream_cycle.run_dream_cycle(
                candidates=1,
                dry_run=True,
                ledger_path=ledger,
                report_path=report,
                run_make_check=True,
                timestamp_utc="2026-01-01T00:00:00Z",
                runner=self._passing_runner,
            )
            rows = sim_archive.read_ledger(ledger)
            kept = [row for row in rows if row["verdict"] == "kept"]
            self.assertEqual(len(kept), 1)
            self.assertEqual(len(result["frontier"]), 1)
            for row in rows:
                self.assertFalse(set(row) - set(sim_archive.SIM_RECORD_FIELDS))
            text = report.read_text(encoding="utf-8")
            self.assertIn("Morning Advisory Report", text)
            self.assertIn("auto_merge: `false`", text)
            self.assertIn("clay_tablet_replay_digest", text)
            self.assertIn("Pareto frontier", text)

    def test_auto_merge_is_disabled_by_charter(self):
        with self.assertRaises(dream_charter.CharterViolation):
            dream_cycle.run_dream_cycle(candidates=0, auto_merge=True)

    def test_pareto_front_drops_dominated_candidates(self):
        vectors = {
            "a": (0.6, 1.0, -1.1, -0.3),
            "b": (0.6, 1.0, -1.2, -0.35),
            "c": (0.6, 1.0, -1.0, -0.2),
        }
        self.assertEqual(dream_cycle.pareto_front(vectors), ["c"])
        vectors["d"] = (0.8, 1.0, -1.0, -0.2)
        self.assertEqual(dream_cycle.pareto_front(vectors), ["d"])


class ShadowModeTests(unittest.TestCase):
    def _manifest(self):
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def test_shadow_worker_logs_counterfactuals_without_actuation(self):
        with tempfile.TemporaryDirectory() as tmp:
            cassette_path = Path(tmp) / "shadow.jsonl"
            worker = ShadowModeWorker(
                manifest=self._manifest(), cassette=JsonlCassettePort(cassette_path)
            )
            proposals = worker.run_telemetry(
                [
                    {
                        "step": 0,
                        "state_vec": [0.7, 0.5],
                        "candidate_actions": [[2.0, 1.0, 1.0, 0.5]],
                        "concern": 0.2,
                    },
                    {
                        "step": 1,
                        "state_vec": [0.6, 0.4],
                        "candidate_actions": [[1.0, 0.5, 0.5, 0.25]],
                        "concern": 0.3,
                    },
                ]
            )
            self.assertEqual(len(proposals), 2)
            for proposal in proposals:
                self.assertFalse(proposal.actuated)
            records = JsonlCassettePort(cassette_path).read_all()
            self.assertEqual(len(records), 2)
            for record in records:
                self.assertTrue(record["shadow_only"])
                self.assertFalse(record["actuated"])
                self.assertEqual(
                    record["proposal"]["target_domain"], "counterfactual_probe"
                )

    def test_cli_requires_shadow_only_flag(self):
        from dialectic_lab import shadow_mode

        with self.assertRaises(SystemExit):
            shadow_mode.main(["--manifest", str(MANIFEST_PATH)])
        with tempfile.TemporaryDirectory() as tmp:
            cassette = Path(tmp) / "shadow.jsonl"
            rc = shadow_mode.main(
                [
                    "--shadow-only",
                    "--manifest",
                    str(MANIFEST_PATH),
                    "--cassette",
                    str(cassette),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(cassette.exists())

