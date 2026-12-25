#!/usr/bin/env python3
"""Run Phase-3 Experiment 1 (3-way Ouro ablation) and write sweeps/ouro_ablation_v1.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    _ROOT / "core/tier0_glyphlang/src",
    _ROOT / "core/tier1_scicyber/src",
    _ROOT / "core/tier2_shamanic_harness/src",
    _ROOT / "apps/dialectic-lab/src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dialectic_lab.ouro_ablation import (  # noqa: E402
    ABLATION_BACKENDS,
    run_ablation,
    summarize_ablation,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="deterministic_fallback", choices=ABLATION_BACKENDS)
    parser.add_argument(
        "--out", type=Path, default=_ROOT / "sweeps" / "ouro_ablation_v1.jsonl"
    )
    args = parser.parse_args()
    if args.backend == "ouro":
        print(
            json.dumps(
                {
                    "ok": False,
                    "reason": "backend='ouro' requires a caller-supplied slow_backend "
                    "(OuroPyTorchLoopPort); this CLI runs the deterministic fallback only.",
                },
                sort_keys=True,
            )
        )
        return 2
    records = run_ablation(backend=args.backend, out_path=args.out)
    summary = summarize_ablation(records)
    print(json.dumps({"backend": args.backend, "records": len(records), "summary": summary}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
