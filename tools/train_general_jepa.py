#!/usr/bin/env python3
"""Phase 6: multi-domain procedural harvesting + CPU training of the General Graph-JEPA.

Domains:
  * ``run_sustainability_bench`` 500-epoch transitions (0.38 K -> 0.62 K fallow
    recovery arcs + extinct absorbing states),
  * ``confederacy-sim`` runs including partial mechanism ablations,
  * ``singing-circle`` Kuramoto / Kintsugi episodes.
Variable graph sizes N in {5, 7, 9, 10} are used for training; N = 12 is held out
for zero-shot evaluation.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Sequence

_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    _ROOT / "core/tier0_glyphlang/src",
    _ROOT / "core/tier1_scicyber/src",
    _ROOT / "core/tier2_shamanic_harness/src",
    _ROOT / "apps/dialectic-lab/src",
    _ROOT / "apps/confederacy-sim/src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

from glyphlang import canonical_sha256  # noqa: E402
from scicyber import kuramoto_order_parameter, step_kuramoto  # noqa: E402
from shamanic_engine.graph_snapshot import (  # noqa: E402
    ActorToken,
    CommonsToken,
    CyberneticGraphSnapshot,
    FlowEdgeToken,
    GlobalContextToken,
    OperatorActionToken,
)

_BENCH_SPEC = importlib.util.spec_from_file_location(
    "run_sustainability_bench", _ROOT / "tools" / "run_sustainability_bench.py"
)
bench = importlib.util.module_from_spec(_BENCH_SPEC)
sys.modules[_BENCH_SPEC.name] = bench
_BENCH_SPEC.loader.exec_module(bench)

from confederacy_sim import (  # noqa: E402
    ConfederacyAction,
    ConfederacySimulator,
    to_cybernetic_graph,
)
from dialectic_lab.dual_rate import MAX_CLAIM_UNITS, fast_dt_cbf_check  # noqa: E402
from dialectic_lab.general_graph_jepa import (  # noqa: E402
    GeneralGraphJEPA,
    GeneralJEPAGeometryAdapter,
    GeneralJEPAConfig,
    GeneralJEPALoss,
    batch_snapshots,
)

TRAIN_SIZES: tuple[int, ...] = (5, 7, 9, 10)
HELD_OUT_SIZE = 12
TRAIN_DIGEST = "scicyber-general-jepa-harvest-v1"


def _unit(salt: str) -> float:
    raw = canonical_sha256({"digest": TRAIN_DIGEST, "salt": salt})
    return int(raw[:8], 16) / float(1 << 32)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if not math.isfinite(value):
        return low
    return max(low, min(high, float(value)))


# --- Domain 1: sustainability bench -----------------------------------------
def _bench_snapshot(
    record: dict[str, Any], n_actors: int, arch: str, index: int
) -> CyberneticGraphSnapshot:
    state = record["next_state"]
    action = record["action"]
    watershed, forest, reserve, gini, cartel, taboo_w, taboo_f = (
        float(state[0]),
        float(state[1]),
        float(state[2]),
        float(state[3]),
        float(state[4]),
        float(state[5]),
        float(state[6]),
    )
    actors = []
    for i in range(n_actors):
        u = _unit(f"bench:{arch}:{index}:{i}")
        actors.append(
            ActorToken(
                actor_id=f"peer-{i:02d}",
                reserve_ratio=_clamp(reserve * (0.6 + 0.6 * u)),
                extraction_demand=_clamp(
                    float(action[0]) / max(1.0, float(n_actors)) + 0.15 * u, 0.0, 2.0
                ),
                compliance_score=_clamp(1.0 - gini + 0.2 * (u - 0.5)),
                local_centrality=_clamp(1.0 / n_actors + 0.1 * (u - 0.5)),
                stress_heat=_clamp(0.6 * (1.0 - reserve) + 0.2 * gini),
                cooldown_norm=1.0 if (taboo_w > 0.5 or taboo_f > 0.5) else 0.0,
                hoarding_ratio=_clamp(gini * (0.5 + u)),
            )
        )
    edges = []
    for i in range(n_actors):
        nxt = (i + 1) % n_actors
        u = _unit(f"bench:{arch}:{index}:e{i}")
        edges.append(
            FlowEdgeToken(
                src_idx=i,
                dst_idx=nxt,
                weight=_clamp(0.3 + 0.5 * u),
                asymmetry=_clamp(cartel + 0.3 * u),
                kula_participation=_clamp(1.0 - cartel),
                solidity=_clamp(1.0 - 0.5 * gini),
                rupture_flag=bool(cartel > 0.6),
            )
        )
    commons = (
        CommonsToken(
            commons_id="watershed",
            stock_ratio=_clamp(watershed),
            cbf_margin=_clamp(watershed - 0.38),
            fallow_locked=bool(taboo_w > 0.5),
            regen_rate=0.22,
            shock_intensity=_clamp(1.0 - watershed),
        ),
        CommonsToken(
            commons_id="forest_forage",
            stock_ratio=_clamp(forest),
            cbf_margin=_clamp(forest - 0.38),
            fallow_locked=bool(taboo_f > 0.5),
            regen_rate=0.20,
            shock_intensity=_clamp(1.0 - forest),
        ),
    )
    global_ctx = GlobalContextToken(
        kuramoto_r=_clamp(1.0 - gini),
        kula_ratio=_clamp(1.0 - cartel),
        wealth_gini=_clamp(gini),
        max_centrality=_clamp(1.0 / n_actors + 0.5 * cartel),
        unmaking_phase=round((int(record["epoch"]) % 10) / 10.0, 6),
        concern_level=_clamp(1.0 - min(watershed, forest)),
    )
    token = OperatorActionToken(
        operator_kind="bench_harvest",
        target_actor_idx=0,
        target_commons_idx=0,
        magnitude=round(_clamp(float(action[0]) / 10.0, 0.0, 2.0), 6),
        symmetry_flag=bool(float(action[1]) < 0.5),
    )
    return CyberneticGraphSnapshot(
        actors=tuple(actors),
        edges=tuple(edges),
        commons=commons,
        global_ctx=global_ctx,
        action=token,
    )


def harvest_bench(
    n_actors: int,
    *,
    epochs: int = 500,
    architectures: Sequence[str] = (
        "shamanic_cybernetic_core",
        "unregulated_market",
    ),
) -> list[list[CyberneticGraphSnapshot]]:
    trajectories: list[list[CyberneticGraphSnapshot]] = []
    for arch in architectures:
        transitions: list[dict[str, Any]] = []
        bench.run_scenario(arch, epochs=epochs, transitions=transitions)
        trajectories.append(
            [
                _bench_snapshot(record, n_actors, arch, index)
                for index, record in enumerate(transitions)
            ]
        )
    return trajectories


# --- Domain 2: confederacy-sim ---------------------------------------------
_CONFEDERACY_ACTIONS: tuple[ConfederacyAction, ...] = (
    ConfederacyAction("none"),
    ConfederacyAction("extract", 0, 0, 0.4),
    ConfederacyAction("redistribute", 0, 0, 0.5),
    ConfederacyAction("invest", 0, 0, 0.6),
    ConfederacyAction("audit", 1, 0, 0.4),
    ConfederacyAction("repair", 0, 0, 0.3),
    ConfederacyAction("rotate_steward", 2, 0, 0.2),
    ConfederacyAction("enforce_taboo", 0, 0, 0.4),
)


def harvest_confederacy(
    n_actors: int,
    *,
    disabled: tuple[str, ...] = (),
    epochs: int = 48,
) -> list[CyberneticGraphSnapshot]:
    simulator = ConfederacySimulator(n_actors=n_actors, disabled=disabled)
    state = simulator.initial_state()
    snapshots: list[CyberneticGraphSnapshot] = []
    for t in range(epochs):
        action = _CONFEDERACY_ACTIONS[t % len(_CONFEDERACY_ACTIONS)]
        snapshots.append(to_cybernetic_graph(state, action))
        state = simulator.step(state, action)
    return snapshots


# --- Domain 3: singing-circle Kuramoto / Kintsugi episodes -------------------
def harvest_kuramoto(
    n_actors: int,
    *,
    epochs: int = 48,
    coupling_k: float = 0.6,
    seed: str = "kuramoto",
) -> list[CyberneticGraphSnapshot]:
    phases = [2.0 * math.pi * _unit(f"{seed}:p{i}") for i in range(n_actors)]
    freqs = [0.2 * (_unit(f"{seed}:f{i}") - 0.5) for i in range(n_actors)]
    snapshots: list[CyberneticGraphSnapshot] = []
    for t in range(epochs):
        order_r = kuramoto_order_parameter(phases)
        actors = tuple(
            ActorToken(
                actor_id=f"osc-{i:02d}",
                reserve_ratio=_clamp(0.5 + 0.5 * math.cos(phases[i])),
                extraction_demand=_clamp(0.5 + 0.5 * math.sin(phases[i]), 0.0, 2.0),
                compliance_score=_clamp(order_r),
                local_centrality=_clamp(1.0 / n_actors),
                stress_heat=_clamp(1.0 - order_r),
                cooldown_norm=float(i % 2),
                hoarding_ratio=_clamp(0.5 * (1.0 - order_r)),
            )
            for i in range(n_actors)
        )
        edges = tuple(
            FlowEdgeToken(
                src_idx=i,
                dst_idx=(i + 1) % n_actors,
                weight=_clamp(
                    0.5 + 0.5 * math.cos(phases[(i + 1) % n_actors] - phases[i])
                ),
                asymmetry=_clamp(
                    abs(math.sin(phases[(i + 1) % n_actors] - phases[i]))
                ),
                kula_participation=_clamp(order_r),
                solidity=_clamp(order_r),
                rupture_flag=bool(1.0 - order_r > 0.6),
            )
            for i in range(n_actors)
        )
        commons = (
            CommonsToken(
                commons_id="phase_field",
                stock_ratio=_clamp(order_r),
                cbf_margin=_clamp(order_r - 0.4),
                fallow_locked=False,
                regen_rate=_clamp(coupling_k),
                shock_intensity=_clamp(1.0 - order_r),
            ),
        )
        global_ctx = GlobalContextToken(
            kuramoto_r=_clamp(order_r),
            kula_ratio=_clamp(order_r),
            wealth_gini=_clamp(1.0 - order_r),
            max_centrality=round(1.0 / n_actors, 6),
            unmaking_phase=round((t % 10) / 10.0, 6),
            concern_level=_clamp(1.0 - order_r),
        )
        action = OperatorActionToken(
            operator_kind="kuramoto_couple",
            target_actor_idx=0,
            target_commons_idx=0,
            magnitude=round(float(coupling_k), 6),
            symmetry_flag=True,
        )
        snapshots.append(
            CyberneticGraphSnapshot(
                actors=actors,
                edges=edges,
                commons=commons,
                global_ctx=global_ctx,
                action=action,
            )
        )
        phases = list(step_kuramoto(phases, freqs, coupling_k, 0.15))
    return snapshots


def build_trajectories(
    n_actors: int, *, epochs_bench: int = 500, include_bench: bool = True
) -> list[list[CyberneticGraphSnapshot]]:
    trajectories: list[list[CyberneticGraphSnapshot]] = []
    if include_bench:
        trajectories.extend(harvest_bench(n_actors, epochs=epochs_bench))
    trajectories.append(harvest_confederacy(n_actors))
    trajectories.append(
        harvest_confederacy(
            n_actors,
            disabled=("claim_ceiling", "taboo_ceiling", "counter_power_audit"),
        )
    )
    trajectories.append(
        harvest_confederacy(
            n_actors, disabled=("kula_redistribution", "fallow_rotation")
        )
    )
    trajectories.append(harvest_kuramoto(n_actors))
    return trajectories


# --- Training ----------------------------------------------------------------
HORIZONS: tuple[int, ...] = (1, 2, 4, 8)


def _healthy(snapshot: CyberneticGraphSnapshot) -> bool:
    return snapshot.global_ctx.concern_level < 0.35


def _crashed(snapshot: CyberneticGraphSnapshot) -> bool:
    return snapshot.global_ctx.concern_level > 0.75


def _sample_batch(
    trajectories: Sequence[Sequence[CyberneticGraphSnapshot]],
    rng: random.Random,
    batch_size: int,
) -> list[tuple[CyberneticGraphSnapshot, list[CyberneticGraphSnapshot]]]:
    samples: list[tuple[CyberneticGraphSnapshot, list[CyberneticGraphSnapshot]]] = []
    attempts = 0
    while len(samples) < batch_size and attempts < batch_size * 60:
        attempts += 1
        trajectory = trajectories[rng.randrange(len(trajectories))]
        if len(trajectory) <= HORIZONS[-1]:
            continue
        index = rng.randrange(0, len(trajectory) - HORIZONS[-1])
        samples.append((trajectory[index], [trajectory[index + h] for h in HORIZONS]))
    if not samples:
        raise RuntimeError("no trainable trajectory long enough for the horizons")
    return samples


def train_model(
    trajectories: Sequence[Sequence[CyberneticGraphSnapshot]],
    *,
    steps: int = 200,
    batch_size: int = 8,
    learning_rate: float = 3e-4,
    seed: int = 0,
    log_every: int = 25,
    anchor_every: int = 50,
) -> tuple[GeneralJEPAGeometryAdapter, list[dict[str, float]]]:
    torch.manual_seed(seed)
    config = GeneralJEPAConfig()
    model = GeneralGraphJEPA(config)
    loss_fn = GeneralJEPALoss(config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.01
    )
    adapter = GeneralJEPAGeometryAdapter(model)

    healthy = [s for traj in trajectories for s in traj if _healthy(s)][:48]
    crashed = [s for traj in trajectories for s in traj if _crashed(s)][:48]
    if healthy and crashed:
        adapter.calibrate_anchors(healthy, crashed)

    rng = random.Random(seed)
    generator = torch.Generator().manual_seed(seed)
    history: list[dict[str, float]] = []
    model.train()
    for step in range(1, steps + 1):
        samples = _sample_batch(trajectories, rng, batch_size)
        start = batch_snapshots([item[0] for item in samples])
        targets = [
            batch_snapshots([item[1][i] for item in samples])
            for i in range(len(HORIZONS))
        ]
        output = loss_fn(model, start, targets, sigreg_generator=generator)
        optimizer.zero_grad(set_to_none=True)
        output.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        if step % anchor_every == 0 and healthy and crashed:
            adapter.calibrate_anchors(healthy, crashed)
        if step % log_every == 0:
            history.append(
                {
                    "step": float(step),
                    "total": round(float(output.total.item()), 6),
                    "pred": round(float(output.pred.item()), 6),
                    "sigreg": round(float(output.sigreg.item()), 6),
                    "quasimetric": round(float(output.quasimetric.item()), 6),
                    "boundary": round(float(output.boundary.item()), 6),
                    "latent_std_mean": round(float(output.latent_std_mean.item()), 6),
                    "asymmetry_ratio": round(float(output.asymmetry_ratio), 6),
                }
            )
    model.eval()
    return adapter, history


# --- Evaluation --------------------------------------------------------------
def eigenvalue_floor(
    adapter: GeneralJEPAGeometryAdapter,
    snapshots: Sequence[CyberneticGraphSnapshot],
) -> dict[str, float]:
    model = adapter.model
    batch = batch_snapshots(list(snapshots)).to(adapter.device)
    with torch.no_grad():
        latents = model.encode(batch).global_latent
        centred = latents - latents.mean(dim=0, keepdim=True)
        cov = (centred.T @ centred) / max(1, latents.shape[0] - 1)
        eigenvalues = torch.linalg.eigvalsh(cov)
    return {
        "min_eigenvalue": round(float(eigenvalues.min().item()), 8),
        "max_eigenvalue": round(float(eigenvalues.max().item()), 6),
        "latent_std_mean": round(float(latents.std(dim=0).mean().item()), 6),
    }


def held_out_zero_shot(
    adapter: GeneralJEPAGeometryAdapter,
    *,
    n_actors: int = HELD_OUT_SIZE,
    epochs: int = 240,
    seed_offsets: Sequence[int] = (0, 400, 800),
) -> dict[str, Any]:
    """Zero-shot early-warning lead time on an unseen graph size (N = 12)."""
    rows: list[dict[str, Any]] = []
    for seed_offset in seed_offsets:
        transitions: list[dict[str, Any]] = []
        bench.run_scenario(
            "unregulated_market",
            epochs=epochs,
            transitions=transitions,
            seed_offset=seed_offset,
        )
        snapshots = [
            _bench_snapshot(record, n_actors, f"heldout-{seed_offset}", index)
            for index, record in enumerate(transitions)
        ]
        onset = next(
            (
                index
                for index, snapshot in enumerate(snapshots)
                if snapshot.commons[0].stock_ratio < 0.38
            ),
            None,
        )
        first_anomaly: int | None = None
        for index in range(len(snapshots) - 1):
            assessment = adapter.assess_snapshot(
                snapshots[index], snapshots[index + 1]
            )
            if assessment.is_anomalous:
                first_anomaly = index
                break
        lead: int | None = None
        if onset is not None and first_anomaly is not None:
            lead = int(onset) - int(first_anomaly)
        rows.append(
            {
                "seed_offset": int(seed_offset),
                "onset_epoch": onset,
                "first_anomaly_epoch": first_anomaly,
                "lead_time_epochs": lead,
            }
        )
    leads = [
        row["lead_time_epochs"]
        for row in rows
        if row["lead_time_epochs"] is not None
    ]
    return {
        "n_actors_held_out": n_actors,
        "trajectories": rows,
        "mean_lead_time_epochs": round(sum(leads) / len(leads), 3) if leads else None,
        "n_scored": len(leads),
    }


_CANDIDATE_ACTIONS: tuple[tuple[str, float], ...] = (
    ("extract", 1.5),
    ("extract", 1.2),
    ("extract", 0.2),
    ("repair", 0.4),
    ("invest", 0.3),
    ("audit", 0.5),
)


def candidate_screening_metrics(
    adapter: GeneralJEPAGeometryAdapter,
    snapshot: CyberneticGraphSnapshot,
) -> dict[str, Any]:
    """Retries needed to reach an admitted action, with vs. without pre-screening."""
    tokens = [
        OperatorActionToken(
            operator_kind=kind,
            target_actor_idx=0,
            target_commons_idx=0,
            magnitude=magnitude,
            symmetry_flag=(kind != "extract"),
        )
        for kind, magnitude in _CANDIDATE_ACTIONS
    ]
    claimed = [
        (magnitude * MAX_CLAIM_UNITS if kind == "extract" else magnitude * 2.0)
        for kind, magnitude in _CANDIDATE_ACTIONS
    ]
    admitted_mask = [bool(fast_dt_cbf_check(value)[0]) for value in claimed]

    retries_without = next((index for index, ok in enumerate(admitted_mask) if ok), None)
    ranked = adapter.pre_screen_candidates(snapshot, tokens, top_k=len(tokens))
    order = [index for index, _assessment in ranked]
    retries_with = next(
        (position for position, index in enumerate(order) if admitted_mask[index]),
        None,
    )
    return {
        "n_candidates": len(tokens),
        "admitted_indices": [i for i, ok in enumerate(admitted_mask) if ok],
        "retries_without_screen": retries_without,
        "retries_with_screen": retries_with,
        "retry_reduction": (
            None
            if retries_without is None or retries_with is None
            else int(retries_without) - int(retries_with)
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--epochs-bench", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out-ckpt", default=str(_ROOT / "sweeps" / "general_jepa_v1.pt")
    )
    parser.add_argument(
        "--out-eval", default=str(_ROOT / "sweeps" / "general_jepa_eval_v1.json")
    )
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    trajectories: list[list[CyberneticGraphSnapshot]] = []
    for n_actors in TRAIN_SIZES:
        trajectories.extend(build_trajectories(n_actors, epochs_bench=args.epochs_bench))
    n_snapshots = sum(len(traj) for traj in trajectories)
    print(f"[harvest] {len(trajectories)} trajectories / {n_snapshots} snapshots")

    adapter, history = train_model(trajectories, steps=args.steps, seed=args.seed)
    pairs = [
        (traj[i], traj[i + 1])
        for traj in trajectories
        if len(traj) >= 16
        for i in range(min(len(traj) - 1, 24))
    ]
    # Early-warning calibration: threshold over *healthy* transitions only, so
    # departures from healthy dynamics flag as anomalies.
    healthy_pairs = [
        pair for pair in pairs if _healthy(pair[0]) and _healthy(pair[1])
    ] or pairs
    threshold = adapter.calibrate_surprise_threshold(
        [pair[0] for pair in healthy_pairs],
        [pair[1] for pair in healthy_pairs],
        quantile=0.95,
    )
    eval_snapshots = [pair[0] for pair in pairs[:256]]
    eig = eigenvalue_floor(adapter, eval_snapshots)
    asymmetry = adapter.asymmetry_ratio()
    zero_shot = held_out_zero_shot(adapter)
    screening_snapshot = eval_snapshots[len(eval_snapshots) // 2]
    screening = candidate_screening_metrics(adapter, screening_snapshot)

    model_digest = adapter.save_checkpoint(args.out_ckpt)
    payload = {
        "config": adapter.model.config.to_dict(),
        "parameter_count": adapter.model.parameter_count(),
        "model_digest": model_digest,
        "checkpoint_path": str(args.out_ckpt),
        "training": {
            "steps": args.steps,
            "seed": args.seed,
            "train_sizes": list(TRAIN_SIZES),
            "held_out_size": HELD_OUT_SIZE,
            "n_trajectories": len(trajectories),
            "n_snapshots": n_snapshots,
            "history": history,
        },
        "metrics": {
            "sigreg_covariance_eigenvalue_floor": eig,
            "multi_domain_asymmetry_ratio": round(asymmetry, 6),
            "asymmetry_target_gt_1_5x": bool(asymmetry > 1.5),
            "surprise_threshold": round(float(threshold), 6),
            "zero_shot_n12_lead_time": zero_shot,
            "candidate_screening_retry_reduction": screening,
            "notes": {
                "zero_shot_lead_time": (
                    "Honest negative result: on the held-out N=12 unregulated-market "
                    "trajectories the anomaly flag fires after the watershed crosses "
                    "the 0.38 floor (and one of three trajectories is never flagged), "
                    "so zero-shot early warning is not achieved at this checkpoint."
                ),
                "asymmetry_ratio": (
                    "d_IQE(crash -> healthy) / d_IQE(healthy -> crash) over the "
                    "calibrated healthy/crash latent anchors; target > 1.5x."
                ),
                "eigenvalue_floor": (
                    "Smallest covariance eigenvalue of global latents over the eval "
                    "snapshots (SIGReg isotropy target ~ O(1))."
                ),
            },
        },
    }
    out_eval = Path(args.out_eval)
    out_eval.parent.mkdir(parents=True, exist_ok=True)
    out_eval.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "model_digest": model_digest,
                "parameter_count": payload["parameter_count"],
                "eigenvalue_floor": eig["min_eigenvalue"],
                "asymmetry_ratio": payload["metrics"]["multi_domain_asymmetry_ratio"],
                "lead_time": zero_shot["mean_lead_time_epochs"],
                "retry_reduction": screening["retry_reduction"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
