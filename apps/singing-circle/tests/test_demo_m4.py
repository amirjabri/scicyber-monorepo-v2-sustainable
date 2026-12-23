"""The M4 demo runs headless in a fresh interpreter."""

from __future__ import annotations

import unittest
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

import subprocess
import sys

class TestPortedDemoM4Py(unittest.TestCase):
    def test_demo_m4_runs_and_fires_a_tablet(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "singing_circle.world.cli.demo_m4"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "act 1" in proc.stdout
        assert "trecena" in proc.stdout.lower()
        assert "verified" in proc.stdout.lower()
        assert "tablets        : 1" in proc.stdout


if __name__ == "__main__":
    unittest.main()
