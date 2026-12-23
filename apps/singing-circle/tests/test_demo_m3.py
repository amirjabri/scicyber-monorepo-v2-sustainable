"""The M3 demo runs end-to-end in a fresh interpreter."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import subprocess
import sys

class TestPortedDemoM3Py(unittest.TestCase):
    def test_demo_m3_runs(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "singing_circle.world.cli.demo_m3"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "act 1" in proc.stdout
        assert "jsonl" in proc.stdout.lower()
        assert "technical bypass" in proc.stdout.lower()


if __name__ == "__main__":
    unittest.main()
