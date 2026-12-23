"""Milestone 2 evidence: thirty days of the coupled world, and a replay proof.

Run with::

    .venv/bin/python -m singing_circle.world.cli.demo_m2
"""

from __future__ import annotations

import json
import subprocess
import sys

from singing_circle._engine.tribe import NORMS, WorldRunner

SEED = 7
DAYS = 30


def _rule(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def main() -> int:
    runner = WorldRunner.boot(SEED)
    result = runner.run(DAYS)
    snaps = result["snapshots"]

    _rule(f"act 1 - {DAYS} days from seed {SEED}")
    print(f"digest        : {result['digest']}")
    print(f"per-day hashes: {len(result['per_day'])}")
    print(f"distinct days : {len(set(result['per_day']))}")
    first, last = snaps[0], snaps[-1]
    print(f"day 0  mean trust {first['trust']['mean']:.6f}  lam2 {first['trust']['lam2']:.6f}")
    print(f"day 30 mean trust {last['trust']['mean']:.6f}  lam2 {last['trust']['lam2']:.6f}")

    _rule("act 2 - the days worth looking at")
    for snap in snaps:
        if not (snap["hoarder"] or snap["feast"] or snap["wayeb"] or snap["covenants"]):
            continue
        marks = []
        if snap["hoarder"]:
            marks.append(f"hoard {snap['hoarder']}")
        if snap["feast"]:
            marks.append("feast")
        if snap["wayeb"]:
            marks.append("wayeb'")
        if snap["covenants"]:
            marks.append(f"covenants {snap['covenants']}")
        print(
            f"  day {snap['day']:>2}  schism {snap['trust']['schism_depth']:.4f}  "
            f"mean {snap['trust']['mean']:.4f}  phi {snap['phi']:.4f}  "
            + ", ".join(marks)
        )

    _rule("act 3 - the invariants held")
    worst = max(s["trust"]["schism_depth"] for s in snaps)
    print(f"max schism depth        : {worst:.6f}")
    print(f"feasts / hoards         : {sum(1 for s in snaps if s['feast'])} / "
          f"{sum(1 for s in snaps if s['hoarder'])}")
    print(f"all numerics finite     : {runner.all_finite()}")
    worst_dim = max(row["eff_dim"] for s in snaps for row in s["memes"].values())
    smallest_dim = min(row["eff_dim"] for s in snaps for row in s["memes"].values())
    print(f"norm_eff_dim range      : [{smallest_dim:.6f}, {worst_dim:.6f}] (bounds 1..{len(NORMS)})")
    simplex_ok = all(
        abs(sum(row["freqs"]) - 1.0) <= 1e-9
        for s in snaps
        for row in s["memes"].values()
    )
    print(f"simplex invariant       : {simplex_ok}")

    _rule("act 4 - replay in two fresh interpreters")
    child = (
        "import json;"
        "from shamanic_engine import WorldRunner;"
        f"r = WorldRunner.boot({SEED}).run({DAYS});"
        "print(json.dumps({'digest': r['digest'], 'per_day': r['per_day']}))"
    )
    runs = []
    for _ in range(2):
        proc = subprocess.run(
            [sys.executable, "-c", child], capture_output=True, text=True, check=False
        )
        runs.append(json.loads(proc.stdout))
    print(f"two interpreters agree  : {runs[0] == runs[1]}")
    print(f"in-process agrees       : {runs[0]['digest'] == result['digest']}")
    print("per-day digests compared, not final totals: a mid-run divergence")
    print("that later re-converges would still show up here.")

    _rule("act 5 - where the world stands after a lunar month")
    edge = snaps[-1]["trust"]["weakest_cut"]
    print(f"weakest cut             : {edge[0]} <-> {edge[1]} at {edge[2]:.6f}")
    for biome in snaps[-1]["biomes"]:
        print(f"  {biome['name']:<12} eco {biome['eco']:.6f}  surplus {biome['surplus']:.6f}")
    print(f"class clash friction    : {snaps[-1]['phi']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
