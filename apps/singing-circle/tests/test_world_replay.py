"""M2 integration: determinism across interpreters, and observable transitions.

The replay proof compares the **per-day** digest list from two fresh processes,
not final totals: a divergence that later re-converges would slip past a
final-value comparison, and this is the bug class the milestone exists to close.
"""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import json
import random
import subprocess
import sys
from itertools import pairwise
from singing_circle._engine.tribe.world import WorldRunner

SEED = 7

DAYS = 30

CHILD = (
    "import json;"
    "from singing_circle._engine.tribe.world import WorldRunner;"
    f"r = WorldRunner.boot({SEED}).run({DAYS});"
    "print(json.dumps({'digest': r['digest'], 'per_day': r['per_day']}))"
)

def _child() -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", CHILD], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)

class TestPortedWorldReplayPy(unittest.TestCase):
    def test_two_interpreters_agree_byte_for_byte(self) -> None:
        first = _child()
        second = _child()
        assert first["digest"] == second["digest"]
        assert first["per_day"] == second["per_day"]
        assert len(first["per_day"]) == DAYS
        assert len(set(first["per_day"])) > 1, "per-day digests should differ across days"

    def test_in_process_matches_a_fresh_interpreter(self) -> None:
        local = WorldRunner.boot(SEED).run(DAYS)
        remote = _child()
        assert local["digest"] == remote["digest"]
        assert local["per_day"] == remote["per_day"]

    def test_the_global_rng_is_never_touched(self) -> None:
        before = random.getstate()
        WorldRunner.boot(SEED).run(DAYS)
        after = random.getstate()
        assert before == after

    def test_different_seeds_diverge(self) -> None:
        a = WorldRunner.boot(SEED).run(DAYS)
        b = WorldRunner.boot(SEED + 1).run(DAYS)
        assert a["digest"] != b["digest"]

    def test_no_nan_anywhere(self) -> None:
        runner = WorldRunner.boot(SEED)
        runner.run(DAYS)
        assert runner.all_finite()

    def test_transcript_contains_schism_then_healing(self) -> None:
        """At least one schismogenesis, and a feast that measurably heals after it."""
        result = WorldRunner.boot(SEED).run(DAYS)
        snaps = result["snapshots"]

        schisms = [s for s in snaps if s["trust"]["schism_depth"] > 0.10]
        assert schisms, "no schismogenesis observed in 30 days"
        first = schisms[0]
        assert first["hoarder"] is not None

        healing = [
            day
            for previous, day in pairwise(snaps)
            if day["feast"]
            and day["day"] > first["day"]
            and day["trust"]["mean"] > previous["trust"]["mean"]
        ]
        assert healing, "no feast raised mean trust after the first schism"

    def test_simplex_holds_on_every_snapshot(self) -> None:
        result = WorldRunner.boot(SEED).run(DAYS)
        for snapshot in result["snapshots"]:
            for biome, row in snapshot["memes"].items():
                assert all(v >= 0.0 for v in row["freqs"]), biome
                assert abs(sum(row["freqs"]) - 1.0) <= 1e-9, biome
                assert 1.0 - 1e-9 <= row["eff_dim"] <= 5.0 + 1e-9, biome


if __name__ == "__main__":
    unittest.main()
