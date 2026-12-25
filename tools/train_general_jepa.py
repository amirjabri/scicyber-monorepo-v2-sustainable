#!/usr/bin/env python3
"""Phase 6A: multi-domain procedural harvesting + CPU training of the General Graph-JEPA.

Three domain families (all lifted to the pure-stdlib ``CyberneticGraphSnapshot``):

* **Domain A (sustainability_bench)**: 500-epoch trajectories across all five
  bench architectures (full 0.38 K -> 0.62 K fallow-recovery arcs plus extinct
  absorbing states), N in {9, 10}.
* **Domain B (polycentric commons / multipolar procedural generator)**:
  deterministic sweeps over N in {5, 7, 10} actors, M in {2, 3} commons, partial
  mechanism ablations (demurrage / fallow / rotation), droughts and hub capture.
* **Domain C (phase-coherence / rupture-kintsugi)**: compact Kuramoto phase
  locking, negative-coupling disruption and recovery, N in {6, 7}.

The held-out zero-shot split is an unseen graph size **N = 12**, unseen seed
offsets, mixed drought + broker-capture shocks.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

_ROOT = Path(__file__).resolve().parent.parent
for _p in (
    _ROOT / "core/tier0_glyphlang/src",
    _ROOT / "core/tier1_scicyber/src",
    _ROOT / "core/tier2_shamanic_harness/src",
    _ROOT / "apps/dialectic-lab/src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

from glyphlang import canonical_sha256  # noqa: E402
from scicyber import kuramoto_order_parameter, step_kuramoto  # noqa: E402
from shamanic_engine import gini_coefficient  # noqa: E402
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

from dialectic_lab.dual_rate import MAX_CLAIM_UNITS, fast_dt_cbf_check  # noqa: E402
from dialectic_lab.general_graph_jepa import (  # noqa: E402
    GeneralGraphJEPA,
    GeneralJEPAGeometryAdapter,
    GeneralJEPAConfig,
    GeneralJEPALoss,
    batch_snapshots,
)

TRAIN_SIZES: tuple[int, ...] = (5, 6, 7, 9, 10)
HELD_OUT_SIZE = 12
TRAIN_DIGEST = "scicyber-general-jepa-harvest-v1"
DOMAIN_A_ARCHITECTURES: tuple[str, ...] = tuple(bench.ARCHITECTURES)
HORIZONS: tuple[int, ...] = (1, 2, 4, 8)
FAR_OFFSET = 16


def _unit(salt: str) -> float:
    raw = canonical_sha256({"digest": TRAIN_DIGEST, "salt": salt})
    return int(raw[:8], 16) / float(1 << 32)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if not math.isfinite(value):
        return low
    return max(low, min(high, float(value)))


# --- Domain A: sustainability bench -----------------------------------------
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
                rupture_flag=_clamp(cartel),
            )
        )
    commons = (
        CommonsToken(
            commons_id="watershed",
            stock_ratio=_clamp(watershed),
            cbf_margin=_clamp(watershed - 0.38),
            fallow_locked=1.0 if taboo_w > 0.5 else 0.0,
            regen_rate=0.22,
            shock_intensity=_clamp(1.0 - watershed),
        ),
        CommonsToken(
            commons_id="forest_forage",
            stock_ratio=_clamp(forest),
            cbf_margin=_clamp(forest - 0.38),
            fallow_locked=1.0 if taboo_f > 0.5 else 0.0,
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
        symmetry_flag=1.0 if float(action[1]) < 0.5 else 0.0,
    )
    return CyberneticGraphSnapshot(
        actors=tuple(actors),
        edges=tuple(edges),
        commons=commons,
        global_ctx=global_ctx,
        action=token,
        domain_tag="sustainability_bench",
        epoch=int(index),
    )


def harvest_bench(
    n_actors: int,
    *,
    epochs: int = 500,
    architectures: Sequence[str] = DOMAIN_A_ARCHITECTURES,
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


# --- Domain B: polycentric commons / multipolar procedural generator ---------
POLYCENTRIC_MECHANISMS: tuple[str, ...] = (
    "demurrage",
    "fallow",
    "rotation",
    "claim_ceiling",
)


def _polycentric_snapshot(
    *,
    t: int,
    n_actors: int,
    n_commons: int,
    reserves: Sequence[float],
    demands: Sequence[float],
    compliance: Sequence[float],
    hoarding: Sequence[float],
    stocks: Sequence[float],
    regen: Sequence[float],
    shock: Sequence[float],
    fallow: Sequence[float],
    active: Sequence[str],
    hub_actor: int | None,
    domain_tag: str,
) -> CyberneticGraphSnapshot:
    actors = []
    for i in range(n_actors):
        centrality = 1.0 / n_actors + (0.25 if hub_actor == i else 0.0)
        actors.append(
            ActorToken(
                actor_id=f"a{i:02d}",
                reserve_ratio=_clamp(reserves[i]),
                extraction_demand=_clamp(demands[i], 0.0, 2.0),
                compliance_score=_clamp(compliance[i]),
                local_centrality=_clamp(centrality),
                stress_heat=_clamp(1.0 - reserves[i]),
                cooldown_norm=_clamp(fallow[i % n_commons]),
                hoarding_ratio=_clamp(hoarding[i]),
            )
        )
    edges = []
    for i in range(n_actors):
        nxt = (i + 1) % n_actors
        asymmetry = _clamp(
            abs(reserves[i] - reserves[nxt]) / max(0.05, reserves[i] + reserves[nxt])
        )
        edges.append(
            FlowEdgeToken(
                src_idx=i,
                dst_idx=nxt,
                weight=_clamp(0.3 + 0.5 * reserves[i]),
                asymmetry=asymmetry,
                kula_participation=_clamp(1.0 - hoarding[i]),
                solidity=_clamp(1.0 - 0.5 * hoarding[i]),
                rupture_flag=asymmetry,
            )
        )
    if hub_actor is not None:
        edges.append(
            FlowEdgeToken(
                src_idx=hub_actor,
                dst_idx=(hub_actor + n_actors // 2) % n_actors,
                weight=_clamp(0.6 + 0.3 * hoarding[hub_actor]),
                asymmetry=_clamp(0.5 + 0.5 * hoarding[hub_actor]),
                kula_participation=_clamp(1.0 - hoarding[hub_actor]),
                solidity=0.8,
                rupture_flag=_clamp(0.4 + 0.6 * hoarding[hub_actor]),
            )
        )
    commons = tuple(
        CommonsToken(
            commons_id=f"commons-{j}",
            stock_ratio=_clamp(stocks[j]),
            cbf_margin=_clamp(stocks[j] - 0.38),
            fallow_locked=_clamp(fallow[j]),
            regen_rate=_clamp(regen[j]),
            shock_intensity=_clamp(shock[j]),
        )
        for j in range(n_commons)
    )
    phases = [2.0 * math.pi * _clamp(value) for value in reserves]
    global_ctx = GlobalContextToken(
        kuramoto_r=_clamp(kuramoto_order_parameter(phases)),
        kula_ratio=_clamp(1.0 - max(hoarding)),
        wealth_gini=_clamp(gini_coefficient(list(reserves))),
        max_centrality=_clamp(1.0 / n_actors + (0.25 if hub_actor is not None else 0.0)),
        unmaking_phase=round((t % 10) / 10.0, 6),
        concern_level=_clamp(1.0 - sum(stocks) / max(1, n_commons)),
    )
    action_kind = (
        "demurrage"
        if "demurrage" in active
        else ("fallow_turn" if "fallow" in active else "extraction")
    )
    action = OperatorActionToken(
        operator_kind=action_kind,
        target_actor_idx=0 if hub_actor is None else hub_actor,
        target_commons_idx=t % n_commons,
        magnitude=round(_clamp(demands[0]), 6),
        symmetry_flag=1.0 if "claim_ceiling" in active else 0.0,
    )
    return CyberneticGraphSnapshot(
        actors=tuple(actors),
        edges=tuple(edges),
        commons=commons,
        global_ctx=global_ctx,
        action=action,
        domain_tag=domain_tag,
        epoch=int(t),
    )


def harvest_polycentric(
    n_actors: int,
    n_commons: int = 2,
    *,
    disabled: tuple[str, ...] = (),
    epochs: int = 48,
    seed: str = "polycentric",
    drought_at: int | None = None,
    hub_capture: bool = False,
) -> list[CyberneticGraphSnapshot]:
    """Deterministic multipolar commons world with optional mechanism ablations."""
    active = tuple(key for key in POLYCENTRIC_MECHANISMS if key not in set(disabled))
    reserves = [_clamp(0.30 + 0.35 * _unit(f"{seed}:r{i}")) for i in range(n_actors)]
    demands = [0.35 + 0.35 * _unit(f"{seed}:d{i}") for i in range(n_actors)]
    compliance = [0.5 + 0.2 * _unit(f"{seed}:c{i}") for i in range(n_actors)]
    hoarding = [0.1 + 0.1 * _unit(f"{seed}:h{i}") for i in range(n_actors)]
    stocks = [_clamp(0.60 + 0.2 * _unit(f"{seed}:k{j}")) for j in range(n_commons)]
    regen = [0.06 + 0.04 * _unit(f"{seed}:g{j}") for j in range(n_commons)]
    shock = [0.05 + 0.05 * _unit(f"{seed}:s{j}") for j in range(n_commons)]
    fallow = [0.0] * n_commons
    hub_actor = 0 if hub_capture else None
    snapshots: list[CyberneticGraphSnapshot] = []
    for t in range(epochs):
        snapshots.append(
            _polycentric_snapshot(
                t=t,
                n_actors=n_actors,
                n_commons=n_commons,
                reserves=reserves,
                demands=demands,
                compliance=compliance,
                hoarding=hoarding,
                stocks=stocks,
                regen=regen,
                shock=shock,
                fallow=fallow,
                active=active,
                hub_actor=hub_actor,
                domain_tag="polycentric_commons",
            )
        )
        drought = 1.3 if (drought_at is not None and t >= drought_at) else 1.0
        pressure = [0.0] * n_commons
        for i in range(n_actors):
            demand = demands[i]
            if "claim_ceiling" in active:
                demand = min(demand, 1.0)
            pressure[i % n_commons] += demand
        new_fallow = [0.0] * n_commons
        for j in range(n_commons):
            if "fallow" in active and t % 5 == 0:
                new_fallow[j] = 1.0
                stocks[j] = _clamp(stocks[j] + 0.05)
            stocks[j] = _clamp(
                stocks[j]
                + regen[j] * (1.0 - stocks[j])
                - pressure[j] * 0.02 * drought
                - shock[j] * 0.04
            )
        fallow = new_fallow
        for i in range(n_actors):
            stock = stocks[i % n_commons]
            reserve = reserves[i] + demands[i] * 0.15 * stock - 0.06
            if "demurrage" in active:
                reserve -= 0.02 * hoarding[i]
            if hub_actor == i:
                demands[i] = _clamp(demands[i] * 1.08, 0.0, 2.0)
                hoarding[i] = _clamp(hoarding[i] + 0.05)
                reserve += 0.03
            else:
                reserve -= 0.01 if hub_capture else 0.0
                hoarding[i] = _clamp(hoarding[i] * 0.99)
            compliance[i] = _clamp(
                compliance[i] + 0.01 * (1.0 if "rotation" in active else -0.5)
            )
            reserves[i] = _clamp(reserve)
    return snapshots


# --- Domain C: phase-coherence / rupture-kintsugi ---------------------------
def harvest_phase_coherence(
    n_actors: int,
    *,
    epochs: int = 48,
    coupling_k: float = 0.6,
    rupture_at: int | None = None,
    rupture_window: int = 6,
    seed: str = "phase",
) -> list[CyberneticGraphSnapshot]:
    """Kuramoto phase locking with a negative-coupling rupture and recovery."""
    phases = [2.0 * math.pi * _unit(f"{seed}:p{i}") for i in range(n_actors)]
    freqs = [0.2 * (_unit(f"{seed}:f{i}") - 0.5) for i in range(n_actors)]
    snapshots: list[CyberneticGraphSnapshot] = []
    for t in range(epochs):
        ruptured = rupture_at is not None and rupture_at <= t < rupture_at + rupture_window
        k_eff = -abs(coupling_k) if ruptured else coupling_k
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
                asymmetry=_clamp(abs(math.sin(phases[(i + 1) % n_actors] - phases[i]))),
                kula_participation=_clamp(order_r),
                solidity=_clamp(order_r),
                rupture_flag=_clamp(1.0 if ruptured else (1.0 - order_r)),
            )
            for i in range(n_actors)
        )
        commons = (
            CommonsToken(
                commons_id="phase_field",
                stock_ratio=_clamp(order_r),
                cbf_margin=_clamp(order_r - 0.4),
                fallow_locked=1.0 if ruptured else 0.0,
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
            magnitude=round(float(k_eff), 6),
            symmetry_flag=1.0,
        )
        snapshots.append(
            CyberneticGraphSnapshot(
                actors=actors,
                edges=edges,
                commons=commons,
                global_ctx=global_ctx,
                action=action,
                domain_tag="phase_coherence",
                epoch=int(t),
            )
        )
        phases = list(step_kuramoto(phases, freqs, k_eff, 0.15))
    return snapshots


# --- Dataset assembly ---------------------------------------------------------
def build_trajectories(
    n_actors: int,
    *,
    epochs_bench: int = 500,
    epochs_procedural: int = 48,
) -> list[list[CyberneticGraphSnapshot]]:
    trajectories: list[list[CyberneticGraphSnapshot]] = []
    if n_actors in (9, 10):
        trajectories.extend(harvest_bench(n_actors, epochs=epochs_bench))
    trajectories.append(
        harvest_polycentric(n_actors, 2, epochs=epochs_procedural, seed=f"b2-{n_actors}")
    )
    trajectories.append(
        harvest_polycentric(
            n_actors,
            3,
            disabled=("demurrage",),
            drought_at=20,
            epochs=epochs_procedural,
            seed=f"b3-{n_actors}",
        )
    )
    trajectories.append(
        harvest_polycentric(
            n_actors,
            2,
            disabled=("fallow", "rotation"),
            hub_capture=True,
            epochs=epochs_procedural,
            seed=f"bh-{n_actors}",
        )
    )
    trajectories.append(
        harvest_phase_coherence(n_actors, epochs=epochs_procedural, seed=f"c-{n_actors}")
    )
    trajectories.append(
        harvest_phase_coherence(
            n_actors,
            epochs=epochs_procedural,
            rupture_at=16,
            coupling_k=0.2,
            seed=f"cr-{n_actors}",
        )
    )
    return trajectories


# --- Training ----------------------------------------------------------------
def _healthy(snapshot: CyberneticGraphSnapshot) -> bool:
    return snapshot.global_ctx.concern_level < 0.35


def _crashed(snapshot: CyberneticGraphSnapshot) -> bool:
    return snapshot.global_ctx.concern_level > 0.75


def _sample_indices(
    trajectories: Sequence[Sequence[CyberneticGraphSnapshot]],
    rng: random.Random,
    batch_size: int,
) -> list[tuple[Sequence[CyberneticGraphSnapshot], int]]:
    samples: list[tuple[Sequence[CyberneticGraphSnapshot], int]] = []
    attempts = 0
    while len(samples) < batch_size and attempts < batch_size * 60:
        attempts += 1
        trajectory = trajectories[rng.randrange(len(trajectories))]
        if len(trajectory) <= FAR_OFFSET:
            continue
        samples.append((trajectory, rng.randrange(0, len(trajectory) - FAR_OFFSET)))
    if not samples:
        raise RuntimeError("no trainable trajectory long enough for the horizons")
    return samples


def train_model(
    trajectories: Sequence[Sequence[CyberneticGraphSnapshot]],
    *,
    steps: int = 180,
    batch_size: int = 8,
    learning_rate: float = 3e-4,
    seed: int = 0,
    log_every: int = 20,
    anchor_every: int = 40,
) -> tuple[GeneralJEPAGeometryAdapter, list[dict[str, float]], float]:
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
    started = time.perf_counter()
    for step in range(1, steps + 1):
        samples = _sample_indices(trajectories, rng, batch_size)
        start = batch_snapshots([traj[index] for traj, index in samples])
        targets = [
            batch_snapshots([traj[index + h] for traj, index in samples])
            for h in HORIZONS
        ]
        far = batch_snapshots([traj[index + FAR_OFFSET] for traj, index in samples])
        output = loss_fn(
            model, start, targets, far_batch=far, sigreg_generator=generator
        )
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
                    "tc_sigreg": round(float(output.sigreg.item()), 6),
                    "quasimetric": round(float(output.quasimetric.item()), 6),
                    "deep_supervision": round(float(output.deep_supervision.item()), 6),
                    "boundary": round(float(output.boundary.item()), 6),
                    "latent_std_mean": round(float(output.latent_std_mean.item()), 6),
                    "asymmetry_ratio": round(float(output.asymmetry_ratio), 6),
                }
            )
    wall_time_s = time.perf_counter() - started
    model.eval()
    return adapter, history, wall_time_s


# --- Evaluation --------------------------------------------------------------
WINDOW_OFFSETS: tuple[int, ...] = (0, 1, 2, 4, 8, FAR_OFFSET)


def tc_residual_spectrum(
    adapter: GeneralJEPAGeometryAdapter,
    trajectories: Sequence[Sequence[CyberneticGraphSnapshot]],
    *,
    windows: int = 64,
) -> dict[str, float]:
    """Covariance eigenvalue spectrum of the temporally centered residuals."""
    residuals: list[torch.Tensor] = []
    for index in range(windows):
        trajectory = trajectories[index % len(trajectories)]
        if len(trajectory) <= FAR_OFFSET + 4:
            continue
        start = 4 + (index * 5) % max(1, len(trajectory) - FAR_OFFSET - 4)
        snaps = [trajectory[start + offset] for offset in WINDOW_OFFSETS]
        with torch.no_grad():
            batch = batch_snapshots(snaps).to(adapter.device)
            latents = adapter.model.encode(batch).global_latent
            residuals.append((latents - latents.mean(dim=0, keepdim=True)).cpu())
    if not residuals:
        return {"min": 0.0, "median": 0.0, "max": 0.0, "n_residuals": 0.0}
    stacked = torch.cat(residuals, dim=0)
    centred = stacked - stacked.mean(dim=0, keepdim=True)
    cov = (centred.T @ centred) / max(1, centred.shape[0] - 1)
    eigenvalues = torch.linalg.eigvalsh(cov)
    values = sorted(float(value) for value in eigenvalues)
    return {
        "min": round(values[0], 8),
        "median": round(values[len(values) // 2], 8),
        "max": round(values[-1], 6),
        "n_residuals": float(stacked.shape[0]),
    }


def held_out_zero_shot(
    adapter: GeneralJEPAGeometryAdapter,
    *,
    n_actors: int = HELD_OUT_SIZE,
    seeds: Sequence[str] = ("heldout-0", "heldout-1", "heldout-2"),
    epochs: int = 48,
    drought_at: int = 20,
) -> dict[str, Any]:
    """Zero-shot early warning on unseen size N=12 with drought + hub capture."""
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        trajectory = harvest_polycentric(
            n_actors,
            3,
            drought_at=drought_at,
            hub_capture=True,
            epochs=epochs,
            seed=seed,
        )
        onset = next(
            (
                t
                for t, snapshot in enumerate(trajectory)
                if sum(c.stock_ratio for c in snapshot.commons)
                / max(1, len(snapshot.commons))
                < 0.38
            ),
            None,
        )
        first_anomaly: int | None = None
        for t in range(len(trajectory) - 1):
            if adapter.assess_snapshot(trajectory[t], trajectory[t + 1]).is_anomalous:
                first_anomaly = t
                break
        lead = (
            None
            if (onset is None or first_anomaly is None)
            else int(onset) - int(first_anomaly)
        )
        rows.append(
            {
                "seed": seed,
                "onset_epoch": onset,
                "first_anomaly_epoch": first_anomaly,
                "lead_time_epochs": lead,
            }
        )
    leads = [
        row["lead_time_epochs"] for row in rows if row["lead_time_epochs"] is not None
    ]
    return {
        "n_actors_held_out": n_actors,
        "trajectories": rows,
        "mean_lead_time_epochs": round(sum(leads) / len(leads), 3) if leads else None,
        "n_scored": len(leads),
    }


def node_attribution_accuracy(
    adapter: GeneralJEPAGeometryAdapter,
    *,
    n_actors: int = HELD_OUT_SIZE,
    seeds: Sequence[str] = ("heldout-0", "heldout-1", "heldout-2"),
    epochs: int = 48,
) -> dict[str, Any]:
    """Top-1 node-surprise accuracy on held-out hub-capture trajectories."""
    hits = 0
    total = 0
    for seed in seeds:
        trajectory = harvest_polycentric(
            n_actors,
            2,
            disabled=("fallow", "rotation"),
            hub_capture=True,
            epochs=epochs,
            seed=seed,
        )
        for t in range(6, len(trajectory) - 1):
            assessment = adapter.assess_snapshot(trajectory[t], trajectory[t + 1])
            if not assessment.node_surprises:
                continue
            top_id = max(assessment.node_surprises, key=lambda item: item[1])[0]
            total += 1
            hits += 1 if top_id == "a00" else 0
    return {
        "target_actor": "a00",
        "hits": hits,
        "total": total,
        "top1_accuracy": round(hits / total, 4) if total else 0.0,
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
    """Wasted retries to reach an admitted action, with vs. without pre-screening."""
    tokens = [
        OperatorActionToken(
            operator_kind=kind,
            target_actor_idx=0,
            target_commons_idx=0,
            magnitude=magnitude,
            symmetry_flag=0.0 if kind == "extract" else 1.0,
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
        (position for position, index in enumerate(order) if admitted_mask[index]), None
    )
    reduction = (
        None
        if retries_without is None or retries_with is None
        else int(retries_without) - int(retries_with)
    )
    return {
        "n_candidates": len(tokens),
        "admitted_indices": [i for i, ok in enumerate(admitted_mask) if ok],
        "retries_without_screen": retries_without,
        "retries_with_screen": retries_with,
        "wasted_retry_reduction": reduction,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=180)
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
    harvest_started = time.perf_counter()
    trajectories: list[list[CyberneticGraphSnapshot]] = []
    for n_actors in TRAIN_SIZES:
        trajectories.extend(
            build_trajectories(n_actors, epochs_bench=args.epochs_bench)
        )
    harvest_s = time.perf_counter() - harvest_started
    n_snapshots = sum(len(traj) for traj in trajectories)
    print(
        f"[harvest] {len(trajectories)} trajectories / {n_snapshots} snapshots "
        f"in {harvest_s:.1f}s"
    )

    adapter, history, train_s = train_model(
        trajectories, steps=args.steps, seed=args.seed
    )
    pairs = [
        (traj[i], traj[i + 1])
        for traj in trajectories
        if len(traj) >= 16
        for i in range(min(len(traj) - 1, 16))
    ]
    healthy_pairs = [pair for pair in pairs if _healthy(pair[0]) and _healthy(pair[1])]
    calibration_pairs = healthy_pairs or pairs
    threshold = adapter.calibrate_surprise_threshold(
        [pair[0] for pair in calibration_pairs],
        [pair[1] for pair in calibration_pairs],
        quantile=0.95,
    )
    spectrum = tc_residual_spectrum(adapter, trajectories)
    asymmetry = adapter.asymmetry_ratio()
    zero_shot = held_out_zero_shot(adapter)
    attribution = node_attribution_accuracy(adapter)
    screening_snapshot = harvest_polycentric(
        HELD_OUT_SIZE, 3, drought_at=18, epochs=24, seed="heldout-screen"
    )[12]
    screening = candidate_screening_metrics(adapter, screening_snapshot)

    model_digest = adapter.save_checkpoint(args.out_ckpt)
    payload = {
        "phase": "6A",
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
            "wall_time_harvest_s": round(harvest_s, 2),
            "wall_time_train_s": round(train_s, 2),
            "loss_curve": history,
        },
        "metrics": {
            "tc_sigreg_residual_eigenvalue_floor": spectrum,
            "multi_domain_quasimetric_asymmetry_ratio": round(asymmetry, 6),
            "asymmetry_target_gt_1_5x": bool(asymmetry > 1.5),
            "surprise_threshold": round(float(threshold), 6),
            "held_out_n12_zero_shot_lead_time": zero_shot,
            "node_surprise_top1_accuracy": attribution,
            "candidate_screening_wasted_retry_reduction": screening,
            "notes": {
                "asymmetry_ratio": (
                    "d_IQE(collapsed -> healthy) / d_IQE(healthy -> collapsed) over "
                    "the calibrated healthy/crash latent anchors; target > 1.5x."
                ),
                "tc_sigreg_residual_eigenvalue_floor": (
                    "Eigenvalues of the covariance of temporally centered residuals "
                    "r_t = z_t - mean_window(z) (window offsets 0,1,2,4,8,16)."
                ),
                "node_top1": (
                    "Fraction of held-out N=12 hub-capture transitions where the "
                    "highest per-node surprise belongs to the monopolizing actor a00."
                ),
                "zero_shot_lead_time": (
                    "Held-out N=12 trajectories with drought at epoch 20 plus hub "
                    "capture; onset = first epoch with mean commons stock < 0.38."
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
                "asymmetry_ratio": payload["metrics"][
                    "multi_domain_quasimetric_asymmetry_ratio"
                ],
                "tc_sigreg_eigenvalue_min": spectrum["min"],
                "lead_time": zero_shot["mean_lead_time_epochs"],
                "node_top1": attribution["top1_accuracy"],
                "wasted_retry_reduction": screening["wasted_retry_reduction"],
                "wall_time_train_s": round(train_s, 2),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
