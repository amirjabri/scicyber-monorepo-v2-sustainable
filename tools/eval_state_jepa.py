#!/usr/bin/env python3
"""Evaluate the calibrated StateJEPA on held-out drought + Elite-Capture trajectories.

Metrics:
  1. mean lead time (epochs before the 0.38 K fallow or 0.25 cartel threshold)
     at the moment surprise crosses the CONCERN threshold;
  2. quasimetric asymmetry ratio d(crash -> healthy) / d(healthy -> crash);
  3. wasted fast-check (Ouro / SandboxGatePort) retries, screened vs unscreened.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    _ROOT / "core/tier0_glyphlang/src",
    _ROOT / "core/tier1_scicyber/src",
    _ROOT / "core/tier2_shamanic_harness/src",
    _ROOT / "apps/dialectic-lab/src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dialectic_lab.dual_rate import MAX_CLAIM_UNITS  # noqa: E402
from dialectic_lab.jepa_advisory import AdvisoryStateJEPAScreen  # noqa: E402
from dialectic_lab.state_jepa import StateJEPAGeometryAdapter  # noqa: E402
from shamanic_engine import ConcernAccumulator, ConcernLevel  # noqa: E402

FALLOW_THRESHOLD = 0.38
CARTEL_THRESHOLD = 0.25
BASE_PROPOSAL = {
    "source_domain": "kula_ring_exchange",
    "target_domain": "multi_agent_code_review",
    "shared_invariant": "Directed 3-cycle circulation prevents dyadic hoarding.",
    "variable_map": [
        ["ring_flow", "review_routing"],
        ["dyadic_clique", "two_agent_loop"],
    ],
    "falsifier": "If 3-cycle routing fails to reduce rubber-stamped defects in 20 trials, reject.",
}


def _failure(state: np.ndarray) -> bool:
    return bool(
        state[0] < FALLOW_THRESHOLD
        or state[1] < FALLOW_THRESHOLD
        or state[4] > CARTEL_THRESHOLD
    )


def _held_out_indices(schema: dict[str, Any]) -> list[int]:
    return [
        index
        for index, episode in enumerate(schema["episodes"])
        if int(episode["seed_offset"]) != 0
    ]


def _candidate_payload(claim_units: float) -> dict[str, Any]:
    payload = dict(BASE_PROPOSAL)
    payload["claimed_units"] = round(float(claim_units), 6)
    return payload


def _candidate_set(action: np.ndarray) -> list[tuple[float, float]]:
    over_claim = (float(action[0]) + MAX_CLAIM_UNITS + 3.0, float(action[1]))
    actual = (float(action[0]), float(action[1]))
    reduced = (max(0.0, float(action[0]) - 1.0), float(action[1]))
    return [over_claim, actual, reduced]


def _wasted_retries(order: list[int], actions: list[tuple[float, float]]) -> int | None:
    wasted = 0
    for index in order:
        claims = actions[index][0]
        if claims <= MAX_CLAIM_UNITS:
            return wasted
        wasted += 1
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=_ROOT / "sweeps" / "jepa_dataset.npz"
    )
    parser.add_argument(
        "--schema", type=Path, default=_ROOT / "sweeps" / "jepa_dataset_schema.json"
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=_ROOT / "sweeps" / "state_jepa_v1.pt"
    )
    parser.add_argument(
        "--out", type=Path, default=_ROOT / "sweeps" / "state_jepa_eval_v1.json"
    )
    args = parser.parse_args()

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    raw = np.load(args.dataset)
    states = raw["states"].astype(np.float32)
    actions = raw["actions"].astype(np.float32)
    masks = raw["healthy_goal_mask"].astype(np.float32)

    adapter = StateJEPAGeometryAdapter.load_checkpoint(args.checkpoint, device="cpu")
    screen = AdvisoryStateJEPAScreen(adapter, top_k=3)
    held_out = _held_out_indices(schema)

    lead_times: list[float] = []
    episode_rows: list[dict[str, Any]] = []
    wasted_unscreened = 0
    wasted_screened = 0
    screened_steps = 0

    for index in held_out:
        concern = ConcernAccumulator()
        concern_epoch: int | None = None
        failure_epoch: int | None = None
        s_ep = states[index]
        a_ep = actions[index]
        for t in range(a_ep.shape[0]):
            s_t = tuple(float(v) for v in s_ep[t])
            a_t = tuple(float(v) for v in a_ep[t])
            s_next = tuple(float(v) for v in s_ep[t + 1])
            _assessment, concern = screen.assess_transition(s_t, a_t, s_next, concern)
            if concern_epoch is None and concern.level in (
                ConcernLevel.CONCERN,
                ConcernLevel.BREACH,
            ):
                concern_epoch = t + 1
            if failure_epoch is None and _failure(s_ep[t + 1]):
                failure_epoch = t + 1

            candidates = _candidate_set(a_ep[t])
            screen_result = screen.screen_candidates(s_t, candidates, concern)
            ranked_order = [idx for idx, _cost in screen_result.ranked]
            unscreened = _wasted_retries([0, 1, 2], candidates)
            screened = _wasted_retries(ranked_order, candidates)
            if unscreened is not None and screened is not None:
                wasted_unscreened += unscreened
                wasted_screened += screened
                screened_steps += 1

        lead = None
        if concern_epoch is not None and failure_epoch is not None:
            lead = float(failure_epoch - concern_epoch)
            lead_times.append(lead)
        episode_rows.append(
            {
                "architecture": schema["episodes"][index]["architecture"],
                "seed_offset": schema["episodes"][index]["seed_offset"],
                "concern_epoch": concern_epoch,
                "failure_epoch": failure_epoch,
                "lead_time_epochs": lead,
                "final_concern_level": concern.level.value,
                "final_concern_value": concern.value,
            }
        )

    held_next_states = states[held_out][:, 1:, :].reshape(-1, states.shape[-1])
    held_masks = masks[held_out].reshape(-1)
    healthy_vec = held_next_states[held_masks > 0.5]
    failure_flags = np.array([_failure(row) for row in held_next_states])
    crash_vec = held_next_states[failure_flags]
    within_h_to_c: list[float] = []
    within_c_to_h: list[float] = []
    for index in held_out:
        s_ep = states[index]
        fail_at: int | None = None
        for t in range(1, s_ep.shape[0]):
            if _failure(s_ep[t]):
                fail_at = t
                break
        if fail_at is None or fail_at < 2:
            continue
        with torch.no_grad():
            z_last_healthy = adapter.model.encode(
                torch.from_numpy(s_ep[fail_at - 1]).unsqueeze(0)
            )
            z_first_crash = adapter.model.encode(
                torch.from_numpy(s_ep[fail_at]).unsqueeze(0)
            )
            within_h_to_c.append(
                float(
                    adapter.model.temporal_distance(
                        z_last_healthy, z_first_crash
                    ).item()
                )
            )
            within_c_to_h.append(
                float(
                    adapter.model.temporal_distance(
                        z_first_crash, z_last_healthy
                    ).item()
                )
            )
    d_h_to_c = (
        sum(within_h_to_c) / len(within_h_to_c) if within_h_to_c else 0.0
    )
    d_c_to_h = (
        sum(within_c_to_h) / len(within_c_to_h) if within_c_to_h else 0.0
    )
    asymmetry_ratio = round(d_c_to_h / max(d_h_to_c, 1e-9), 4)
    reduction = (
        round(1.0 - wasted_screened / wasted_unscreened, 4)
        if wasted_unscreened > 0
        else 0.0
    )
    mean_lead = round(sum(lead_times) / len(lead_times), 4) if lead_times else None
    payload = {
        "backends": {
            "checkpoint": str(args.checkpoint),
            "dataset": str(args.dataset),
            "model_digest": adapter.model_digest,
        },
        "surprise_threshold": round(float(adapter.model.surprise_threshold.item()), 6),
        "held_out_episodes": len(held_out),
        "episodes": episode_rows,
        "lead_time": {
            "episodes_with_lead": len(lead_times),
            "mean_lead_time_epochs": mean_lead,
            "per_episode": lead_times,
        },
        "asymmetry": {
            "healthy_states": int(healthy_vec.shape[0]),
            "crash_states": int(crash_vec.shape[0]),
            "d_healthy_to_crash": round(d_h_to_c, 4),
            "d_crash_to_healthy": round(d_c_to_h, 4),
            "ratio": asymmetry_ratio,
            "gt_1_5x": bool(asymmetry_ratio > 1.5),
        },
        "retry_screening": {
            "steps_evaluated": screened_steps,
            "wasted_retries_unscreened": wasted_unscreened,
            "wasted_retries_screened": wasted_screened,
            "reduction_fraction": reduction,
        },
    }
    args.out.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "mean_lead_time_epochs": mean_lead,
                "asymmetry_ratio": asymmetry_ratio,
                "wasted_retries_unscreened": wasted_unscreened,
                "wasted_retries_screened": wasted_screened,
                "retry_reduction_fraction": reduction,
                "out": str(args.out),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
