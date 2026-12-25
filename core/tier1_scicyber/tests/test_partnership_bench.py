import importlib.util
import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_SPEC = importlib.util.spec_from_file_location(
    "run_sustainability_bench", _ROOT / "tools" / "run_sustainability_bench.py"
)
bench = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bench
_SPEC.loader.exec_module(bench)

REPORT_PATH = _ROOT / "sweeps" / "sustainability_1000_report.json"

BASELINE_1000_ROWS = (
    {
        "architecture": "unregulated_market",
        "crdt_partition_converged": None,
        "epochs": 1000,
        "max_cartel_trust_share": 0.471,
        "max_wealth_gini": 0.549,
        "mean_kula_ratio": 0.0,
        "mean_wealth_gini": 0.2778,
        "min_forest_ratio": 0.0,
        "min_watershed_ratio": 0.0,
        "passed_all_gates": False,
        "scarcity_epochs": 0,
        "substrates_extinct": 2,
        "surviving_peers": 0,
        "taboo_epochs": 0,
        "taboo_unlocks": 0,
        "unmaking_epochs": 0,
    },
    {
        "architecture": "centralized_planner",
        "crdt_partition_converged": None,
        "epochs": 1000,
        "max_cartel_trust_share": 0.5026,
        "max_wealth_gini": 0.5481,
        "mean_kula_ratio": 0.0,
        "mean_wealth_gini": 0.264,
        "min_forest_ratio": 0.0,
        "min_watershed_ratio": 0.0,
        "passed_all_gates": False,
        "scarcity_epochs": 0,
        "substrates_extinct": 2,
        "surviving_peers": 0,
        "taboo_epochs": 0,
        "taboo_unlocks": 0,
        "unmaking_epochs": 0,
    },
    {
        "architecture": "shamanic_no_taboo_no_demurrage",
        "crdt_partition_converged": None,
        "epochs": 1000,
        "max_cartel_trust_share": 0.4983,
        "max_wealth_gini": 0.0566,
        "mean_kula_ratio": 0.3984,
        "mean_wealth_gini": 0.0081,
        "min_forest_ratio": 0.1582,
        "min_watershed_ratio": 0.0,
        "passed_all_gates": False,
        "scarcity_epochs": 859,
        "substrates_extinct": 1,
        "surviving_peers": 0,
        "taboo_epochs": 0,
        "taboo_unlocks": 0,
        "unmaking_epochs": 83,
    },
    {
        "architecture": "shamanic_cybernetic_core",
        "crdt_partition_converged": True,
        "epochs": 1000,
        "max_cartel_trust_share": 0.2243,
        "max_wealth_gini": 0.0237,
        "mean_kula_ratio": 0.9779,
        "mean_wealth_gini": 0.005,
        "min_forest_ratio": 0.3235,
        "min_watershed_ratio": 0.2157,
        "passed_all_gates": True,
        "scarcity_epochs": 140,
        "substrates_extinct": 0,
        "surviving_peers": 9,
        "taboo_epochs": 128,
        "taboo_unlocks": 8,
        "unmaking_epochs": 83,
    },
)


class TestPartnershipBenchmark(unittest.TestCase):
    def test_five_architectures_with_elite_capture_row(self) -> None:
        self.assertEqual(
            bench.ARCHITECTURES,
            (
                "unregulated_market",
                "centralized_planner",
                "shamanic_no_taboo_no_demurrage",
                "shamanic_cybernetic_core",
                "elite_capture_palace",
            ),
        )
        self.assertEqual(len(bench.PALACE_PEERS), 10)
        self.assertEqual(bench.PALACE_PEERS[-1], bench.PALACE_CHIEFTAIN)
        with self.assertRaises(ValueError):
            bench.run_scenario("not-an-architecture", epochs=4)

    def test_five_row_benchmark_is_deterministic(self) -> None:
        left = [asdict(bench.run_scenario(name, epochs=30)) for name in bench.ARCHITECTURES]
        right = [asdict(bench.run_scenario(name, epochs=30)) for name in bench.ARCHITECTURES]
        self.assertEqual(left, right)
        self.assertEqual(len(left), 5)
        for row in left:
            self.assertEqual(
                set(row.keys()),
                set(asdict(bench.run_scenario("unregulated_market", epochs=4)).keys()),
            )

    def test_palace_capture_row_exercises_anti_dominator_defences(self) -> None:
        metrics, diagnostics = bench._run_palace_capture(120)
        self.assertEqual(metrics.architecture, "elite_capture_palace")
        self.assertEqual(metrics.epochs, 120)
        self.assertEqual(metrics.substrates_extinct, 0)
        self.assertEqual(metrics.surviving_peers, len(bench.PALACE_PEERS))
        self.assertEqual(diagnostics["architecture"], "elite_capture_palace")
        self.assertEqual(diagnostics["siphon_attempts"], 120)
        self.assertGreater(diagnostics["broker_flagged_epochs"], 0)
        self.assertGreater(diagnostics["siphon_blocked"], 0)
        self.assertLessEqual(
            diagnostics["siphon_blocked"], diagnostics["siphon_attempts"]
        )
        self.assertGreater(diagnostics["taboo_gaming_attempts"], 0)
        self.assertGreater(diagnostics["leadership_rotation_count"], 0)
        self.assertTrue(diagnostics["all_rotations_non_heritable"])
        self.assertEqual(
            diagnostics["leadership_rotation_count"], metrics.unmaking_epochs
        )
        for rotation in diagnostics["leadership_rotations"]:
            self.assertNotEqual(
                rotation["previous_coordinator"], rotation["next_coordinator"]
            )
            self.assertTrue(rotation["rotated"])
        self.assertEqual(metrics, bench.run_scenario("elite_capture_palace", epochs=120))

    def test_report_json_keeps_baseline_rows_one_to_four(self) -> None:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(report), 5)
        self.assertEqual(report[:4], list(BASELINE_1000_ROWS))
        self.assertEqual(report[4]["architecture"], "elite_capture_palace")
        self.assertEqual(report[4]["epochs"], 1000)
        self.assertEqual(set(report[4].keys()), set(BASELINE_1000_ROWS[0].keys()))


if __name__ == "__main__":
    unittest.main()
