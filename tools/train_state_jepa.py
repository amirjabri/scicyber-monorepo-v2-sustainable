#!/usr/bin/env python3
"""Train StateJEPA (latent_dim=64, hidden_dim=256, IQE) on sweeps/jepa_dataset.npz.

Zero-EMA-teacher LeWorldModel loss (`EppsPulleySIGReg` + multi-step rollout MSE
+ asymmetric Temporal-Distance quasimetric), healthy_goal_z anchor from viable
states and `calibrate_surprise_threshold(quantile=0.95)` on nominal held-in
transitions.  Saves `sweeps/state_jepa_v1.pt` plus a training-curve JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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

from dialectic_lab.state_jepa import (  # noqa: E402
    StateJEPA,
    StateJEPAConfig,
    StateJEPAGeometryAdapter,
    StateJEPALoss,
)


def _split_indices(schema: dict[str, Any]) -> tuple[list[int], list[int]]:
    train: list[int] = []
    held_out: list[int] = []
    for index, episode in enumerate(schema["episodes"]):
        if int(episode["seed_offset"]) == 0:
            train.append(index)
        else:
            held_out.append(index)
    return train, held_out


def _window(
    states: torch.Tensor,
    actions: torch.Tensor,
    episodes: list[int],
    *,
    batch: int,
    seq_len: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    t_max = states.shape[1] - seq_len - 1
    picks = torch.randint(0, len(episodes), (batch,), generator=generator)
    starts = torch.randint(0, max(1, t_max + 1), (batch,), generator=generator)
    s_list: list[torch.Tensor] = []
    a_list: list[torch.Tensor] = []
    for pick, start in zip(picks.tolist(), starts.tolist()):
        ep = episodes[pick]
        s_list.append(states[ep, start : start + seq_len + 1])
        a_list.append(actions[ep, start : start + seq_len])
    return torch.stack(s_list), torch.stack(a_list)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=_ROOT / "sweeps" / "jepa_dataset.npz"
    )
    parser.add_argument(
        "--schema",
        type=Path,
        default=_ROOT / "sweeps" / "jepa_dataset_schema.json",
    )
    parser.add_argument(
        "--out", type=Path, default=_ROOT / "sweeps" / "state_jepa_v1.pt"
    )
    parser.add_argument(
        "--log", type=Path, default=_ROOT / "sweeps" / "state_jepa_training_v1.json"
    )
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--sigreg-weight", type=float, default=0.05)
    parser.add_argument("--quasimetric-weight", type=float, default=0.25)
    parser.add_argument("--local-bound-weight", type=float, default=0.10)
    args = parser.parse_args()

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    raw = np.load(args.dataset)
    states = torch.from_numpy(raw["states"].astype(np.float32))
    actions = torch.from_numpy(raw["actions"].astype(np.float32))
    masks = torch.from_numpy(raw["healthy_goal_mask"].astype(np.float32))
    train_idx, held_out_idx = _split_indices(schema)

    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)

    config = StateJEPAConfig(
        state_dim=int(states.shape[-1]),
        action_dim=int(actions.shape[-1]),
        latent_dim=64,
        hidden_dim=256,
        quasimetric_type="iqe",
    )
    model = StateJEPA(config)
    criterion = StateJEPALoss(
        config,
        sigreg_weight=args.sigreg_weight,
        quasimetric_weight=args.quasimetric_weight,
        local_bound_weight=args.local_bound_weight,
        rollout_horizon=4,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    train_states = states[train_idx]
    train_actions = actions[train_idx]
    flat_s = train_states.reshape(-1, states.shape[-1])
    flat_a = train_actions.reshape(-1, actions.shape[-1])
    model.set_normalization(
        flat_s.mean(dim=0),
        flat_s.std(dim=0).clamp_min(1e-6),
        flat_a.mean(dim=0),
        flat_a.std(dim=0).clamp_min(1e-6),
    )

    curve: list[dict[str, float]] = []
    started = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        s_b, a_b = _window(
            states,
            actions,
            train_idx,
            batch=args.batch,
            seq_len=args.seq_len,
            generator=generator,
        )
        optimizer.zero_grad(set_to_none=True)
        out = criterion(model, s_b, a_b, normalize=True)
        out.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        curve.append(
            {
                "step": step,
                "total": round(float(out.total.item()), 6),
                "pred": round(float(out.pred.item()), 6),
                "sigreg": round(float(out.sigreg.item()), 6),
                "quasimetric": round(float(out.quasimetric.item()), 6),
                "local_bound": round(float(out.local_bound.item()), 6),
                "latent_std_mean": round(float(out.latent_std_mean.item()), 6),
            }
        )
        if step % 25 == 0 or step == 1:
            print(json.dumps(curve[-1], sort_keys=True), flush=True)

    model.eval()
    healthy_mask = masks[train_idx] > 0.5
    healthy_states = train_states[:, 1:, :][healthy_mask]
    if healthy_states.shape[0] == 0:
        raise RuntimeError("dataset has no healthy states to anchor healthy_goal_z")
    model.set_healthy_goal_from_states(healthy_states)

    adapter = StateJEPAGeometryAdapter(model, device="cpu")
    nominal_s = train_states[:, :-1, :].reshape(-1, states.shape[-1])
    nominal_a = train_actions.reshape(-1, actions.shape[-1])
    nominal_next = train_states[:, 1:, :].reshape(-1, states.shape[-1])
    threshold = adapter.calibrate_surprise_threshold(
        nominal_s, nominal_a, nominal_next, quantile=0.95
    )
    digest = adapter.save_checkpoint(args.out)

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / 1e9, 3)
        if torch.cuda.is_available()
        else 0.0
    )
    log = {
        "config": config.to_dict(),
        "steps": args.steps,
        "batch": args.batch,
        "seq_len": args.seq_len,
        "train_episodes": train_idx,
        "held_out_episodes": held_out_idx,
        "healthy_states": int(healthy_states.shape[0]),
        "surprise_threshold": round(float(threshold), 6),
        "model_digest": digest,
        "parameter_count": model.parameter_count(),
        "peak_vram_gb": peak_vram_gb,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "wall_seconds": round(time.perf_counter() - started, 2),
        "final_latent_std_mean": curve[-1]["latent_std_mean"],
        "final_total": curve[-1]["total"],
        "curve": curve,
    }
    args.log.write_text(json.dumps(log, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: log[k]
                for k in (
                    "steps",
                    "surprise_threshold",
                    "model_digest",
                    "parameter_count",
                    "peak_vram_gb",
                    "device",
                    "wall_seconds",
                    "final_latent_std_mean",
                    "final_total",
                )
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
