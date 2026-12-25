#!/usr/bin/env python3
"""Harvest fixed-width normalized ``(s_t, a_t, s_{t+1}, healthy_goal_mask)`` episodes.

Runs all five `run_sustainability_bench.py` rows (including Elite Capture /
Palace Crystallization) across multiple deterministic weather phase offsets and
exports `sweeps/jepa_dataset.npz` plus a canonical JSON schema with
normalization stats locked by `canonical_sha256`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    _ROOT / "core/tier0_glyphlang/src",
    _ROOT / "core/tier1_scicyber/src",
    _ROOT / "core/tier2_shamanic_harness/src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from glyphlang import canonical_sha256  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "run_sustainability_bench", _ROOT / "tools" / "run_sustainability_bench.py"
)
bench = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bench
_SPEC.loader.exec_module(bench)

#: Initial normalized state shared by all bench architectures (760 K watershed
#: and forest, equal reserves, zero gini, zero cartel share, no taboos).
INITIAL_STATE: tuple[float, ...] = (0.76, 0.76, 1.0, 0.0, 0.0, 0.0, 0.0)
DEFAULT_SEEDS: tuple[int, ...] = (0, 1000)
DEFAULT_EPOCHS = 120


def harvest_episodes(
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
) -> dict[str, Any]:
    state_dim = len(bench.JEPA_STATE_FIELDS)
    action_dim = len(bench.JEPA_ACTION_FIELDS)
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    episode_meta: list[dict[str, Any]] = []
    for architecture in bench.ARCHITECTURES:
        for seed_offset in seeds:
            transitions: list[dict[str, Any]] = []
            bench.run_scenario(
                architecture,
                epochs=epochs,
                transitions=transitions,
                seed_offset=seed_offset,
            )
            if len(transitions) != epochs:
                raise RuntimeError(
                    f"{architecture} seed={seed_offset} produced "
                    f"{len(transitions)} transitions"
                )
            s = np.zeros((epochs + 1, state_dim), dtype=np.float32)
            a = np.zeros((epochs, action_dim), dtype=np.float32)
            m = np.zeros((epochs,), dtype=np.float32)
            s[0] = np.asarray(INITIAL_STATE, dtype=np.float32)
            for idx, record in enumerate(transitions):
                a[idx] = np.asarray(record["action"], dtype=np.float32)
                s[idx + 1] = np.asarray(record["next_state"], dtype=np.float32)
                m[idx] = np.float32(record["healthy_goal_mask"])
            states.append(s)
            actions.append(a)
            masks.append(m)
            episode_meta.append(
                {
                    "architecture": architecture,
                    "seed_offset": int(seed_offset),
                    "healthy_fraction": round(float(m.mean()), 6),
                }
            )
    return {
        "states": np.stack(states),
        "actions": np.stack(actions),
        "healthy_goal_mask": np.stack(masks),
        "episode_meta": episode_meta,
    }


def normalization_stats(
    states: np.ndarray, actions: np.ndarray
) -> dict[str, list[float]]:
    flat_s = states.reshape(-1, states.shape[-1])
    flat_a = actions.reshape(-1, actions.shape[-1])
    s_std = np.maximum(flat_s.std(axis=0), 1e-6)
    a_std = np.maximum(flat_a.std(axis=0), 1e-6)
    return {
        "state_mean": [round(float(v), 6) for v in flat_s.mean(axis=0)],
        "state_std": [round(float(v), 6) for v in s_std],
        "action_mean": [round(float(v), 6) for v in flat_a.mean(axis=0)],
        "action_std": [round(float(v), 6) for v in a_std],
    }


def scan_cassette_runs(sweeps_dir: Path) -> list[dict[str, Any]]:
    """Summarize any ``JsonlCassettePort``-style JSONL runs found in ``sweeps/``."""
    runs: list[dict[str, Any]] = []
    for path in sorted(sweeps_dir.rglob("*.jsonl")):
        lines = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not lines:
            continue
        try:
            keys = sorted(json.loads(lines[0]).keys())
        except json.JSONDecodeError:
            keys = []
        runs.append(
            {
                "path": str(path.relative_to(_ROOT)),
                "records": len(lines),
                "first_record_keys": keys,
            }
        )
    return runs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=_ROOT / "sweeps" / "jepa_dataset.npz"
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=_ROOT / "sweeps" / "jepa_dataset_schema.json",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    args = parser.parse_args()

    harvested = harvest_episodes(epochs=args.epochs)
    states = harvested["states"]
    actions = harvested["actions"]
    masks = harvested["healthy_goal_mask"]
    stats = normalization_stats(states, actions)

    array_digest = hashlib.sha256()
    for array in (states, actions, masks):
        array_digest.update(np.ascontiguousarray(array).tobytes())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, states=states, actions=actions, healthy_goal_mask=masks)

    schema = {
        "format_version": 1,
        "state_fields": list(bench.JEPA_STATE_FIELDS),
        "action_fields": list(bench.JEPA_ACTION_FIELDS),
        "shapes": {
            "states": list(states.shape),
            "actions": list(actions.shape),
            "healthy_goal_mask": list(masks.shape),
        },
        "episodes": harvested["episode_meta"],
        "normalization": stats,
        "healthy_fraction": round(float(masks.mean()), 6),
        "arrays_sha256": array_digest.hexdigest(),
        "cassette_runs": scan_cassette_runs(_ROOT / "sweeps"),
    }
    schema["dataset_digest"] = canonical_sha256(
        {
            "arrays_sha256": schema["arrays_sha256"],
            "shapes": schema["shapes"],
            "normalization": stats,
            "state_fields": schema["state_fields"],
            "action_fields": schema["action_fields"],
        }
    )
    args.schema.write_text(
        json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "schema": str(args.schema),
                "shapes": schema["shapes"],
                "healthy_fraction": schema["healthy_fraction"],
                "dataset_digest": schema["dataset_digest"],
                "cassette_runs": len(schema["cassette_runs"]),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
