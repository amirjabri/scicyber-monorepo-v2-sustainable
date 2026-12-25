#!/usr/bin/env python3
"""Phase 6: reproducible latent-manifold diagnostics for the General Graph-JEPA.

Produces a JSON bundle (and optional SVG) with:
  * 2D PCA latent trajectory map,
  * SIGReg eigenvalue spectrum,
  * V-JEPA-style 2D action energy-landscape grid over
    ``(extraction_magnitude, kula_redistribution)`` from a stressed state.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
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

from confederacy_sim import (  # noqa: E402
    ConfederacyAction,
    ConfederacySimulator,
    to_cybernetic_graph,
)
from dialectic_lab.general_graph_jepa import (  # noqa: E402
    GeneralJEPAGeometryAdapter,
    batch_snapshots,
)

DEFAULT_CHECKPOINT = _ROOT / "sweeps" / "general_jepa_v1.pt"
DEFAULT_OUT = _ROOT / "sweeps" / "general_jepa_manifold_v1.json"
DEFAULT_SVG = _ROOT / "sweeps" / "general_jepa_manifold_v1.svg"

ENERGY_GRID_SIZE = 7
ENERGY_MAGNITUDES: tuple[float, ...] = tuple(
    round(0.0 + 0.25 * i, 6) for i in range(ENERGY_GRID_SIZE)
)
ENERGY_REDISTRIBUTION: tuple[float, ...] = tuple(
    round(0.0 + 0.25 * i, 6) for i in range(ENERGY_GRID_SIZE)
)


def _stressed_state() -> Any:
    """Deterministic stressed confederacy state (after a few extraction epochs)."""
    simulator = ConfederacySimulator(disabled=("claim_ceiling", "taboo_ceiling"))
    state = simulator.initial_state()
    for _ in range(6):
        state = simulator.step(state, ConfederacyAction("extract", 0, 0, 1.2))
    return simulator, state


def trajectory_map(adapter: GeneralJEPAGeometryAdapter) -> dict[str, Any]:
    """2D PCA map of the latent trajectory from a stressed state."""
    simulator, state = _stressed_state()
    points: list[dict[str, float]] = []
    for step in range(16):
        snapshot = to_cybernetic_graph(state, ConfederacyAction("extract", 0, 0, 0.5))
        assessment = adapter.assess_snapshot(snapshot)
        points.append(
            {
                "epoch": float(state.epoch),
                "manifold_x": round(assessment.manifold_x, 6),
                "manifold_y": round(assessment.manifold_y, 6),
                "directed_goal_cost": round(assessment.directed_goal_cost, 6),
                "surprise_score": round(assessment.surprise_score, 6),
            }
        )
        state = simulator.step(state, ConfederacyAction("extract", 0, 0, 0.5))
    return {"points": points, "n_points": len(points)}


def eigenvalue_spectrum(adapter: GeneralJEPAGeometryAdapter) -> dict[str, Any]:
    """SIGReg covariance eigenvalue spectrum of the global latents."""
    simulator, state = _stressed_state()
    snapshots = []
    for step in range(24):
        snapshots.append(
            to_cybernetic_graph(state, ConfederacyAction("extract", 0, 0, 0.4))
        )
        state = simulator.step(state, ConfederacyAction("extract", 0, 0, 0.4))
    batch = batch_snapshots(snapshots).to(adapter.device)
    with torch.no_grad():
        latents = adapter.model.encode(batch).global_latent
        centred = latents - latents.mean(dim=0, keepdim=True)
        cov = (centred.T @ centred) / max(1, latents.shape[0] - 1)
        eigenvalues = torch.linalg.eigvalsh(cov).flip(0)
    values = [round(float(value), 8) for value in eigenvalues]
    return {
        "eigenvalues": values,
        "min_eigenvalue": min(values),
        "max_eigenvalue": max(values),
        "trace": round(sum(values), 6),
    }


def energy_landscape(
    adapter: GeneralJEPAGeometryAdapter, *, rollout_steps: int = 4
) -> dict[str, Any]:
    """V-JEPA-style 2D action energy landscape over extraction x redistribution."""
    from shamanic_engine.graph_snapshot import OperatorActionToken

    _simulator, state = _stressed_state()
    base = to_cybernetic_graph(state)
    model = adapter.model
    goal = model.healthy_goal_z.unsqueeze(0)
    grid: list[list[float]] = []
    for magnitude in ENERGY_MAGNITUDES:
        row: list[float] = []
        for redistribution in ENERGY_REDISTRIBUTION:
            token = OperatorActionToken(
                operator_kind=(
                    "kula_redistribution" if redistribution >= 0.5 else "extraction"
                ),
                target_actor_idx=0,
                target_commons_idx=0,
                magnitude=round(max(0.0, magnitude * (1.0 - 0.5 * redistribution)), 6),
                symmetry_flag=bool(redistribution >= 0.5),
            )
            candidate = dataclasses.replace(base, action=token)
            with torch.no_grad():
                batch = batch_snapshots([candidate]).to(adapter.device)
                encoding = model.encode(batch)
                cond = model.encode_action(batch, encoding)
                latent = model.fuse_latent(encoding)
                for _ in range(rollout_steps):
                    latent, _ = model.predictor.step(latent, cond)
                energy = float(model.temporal_distance(latent, goal).item())
            row.append(round(energy, 6))
        grid.append(row)
    values = [value for row in grid for value in row]
    return {
        "extraction_magnitudes": list(ENERGY_MAGNITUDES),
        "kula_redistribution": list(ENERGY_REDISTRIBUTION),
        "energy_grid": grid,
        "min_energy": min(values),
        "max_energy": max(values),
    }


def render_svg(payload: dict[str, Any]) -> str:
    """Render a compact 3-panel SVG (trajectory map, spectrum, energy grid)."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="780" height="300">',
        '<rect width="100%" height="100%" fill="#0c1115"/>',
        '<text x="22" y="24" fill="#9dc4d8" font-size="13">2D PCA trajectory map</text>',
    ]
    points = payload["trajectory_map"]["points"]
    for index, point in enumerate(points):
        cx = 115 + point["manifold_x"] * 80
        cy = 160 - point["manifold_y"] * 80
        if index > 0:
            prev = points[index - 1]
            parts.append(
                '<line x1="{:.1f}" y1="{:.1f}" x2="{:.1f}" y2="{:.1f}" stroke="#22303c"/>'.format(
                    115 + prev["manifold_x"] * 80,
                    160 - prev["manifold_y"] * 80,
                    cx,
                    cy,
                )
            )
        parts.append(
            '<circle cx="{:.1f}" cy="{:.1f}" r="4" fill="#3aa0ff"/>'.format(cx, cy)
        )
    parts.append(
        '<text x="290" y="24" fill="#9dc4d8" font-size="13">SIGReg eigenvalue spectrum</text>'
    )
    eigenvalues = payload["eigenvalue_spectrum"]["eigenvalues"][:32]
    peak = max(eigenvalues) if eigenvalues and max(eigenvalues) > 0 else 1.0
    for index, value in enumerate(eigenvalues):
        bar_height = max(1.0, 110.0 * max(0.0, value) / peak)
        parts.append(
            '<rect x="{}" y="{:.1f}" width="6" height="{:.1f}" fill="#4f8fd0"/>'.format(
                290 + index * 8, 250 - bar_height, bar_height
            )
        )
    parts.append(
        '<text x="560" y="24" fill="#9dc4d8" font-size="13">Action energy landscape</text>'
    )
    grid = payload["energy_landscape"]["energy_grid"]
    low = payload["energy_landscape"]["min_energy"]
    high = payload["energy_landscape"]["max_energy"]
    span = max(1e-6, high - low)
    for row_index, row in enumerate(grid):
        for col_index, value in enumerate(row):
            intensity = max(0.0, min(1.0, (value - low) / span))
            red = int(60 + 180 * intensity)
            green = int(160 * (1.0 - intensity))
            parts.append(
                '<rect x="{}" y="{}" width="24" height="22" fill="rgb({},{},90)"/>'.format(
                    560 + col_index * 26, 60 + row_index * 24, red, green
                )
            )
    parts.append("</svg>")
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--svg", default=str(DEFAULT_SVG))
    args = parser.parse_args(argv)

    adapter = GeneralJEPAGeometryAdapter.load_checkpoint(args.checkpoint)
    payload = {
        "checkpoint": str(args.checkpoint),
        "model_digest": adapter.model_digest,
        "trajectory_map": trajectory_map(adapter),
        "eigenvalue_spectrum": eigenvalue_spectrum(adapter),
        "energy_landscape": energy_landscape(adapter),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    svg_path = Path(args.svg)
    svg_path.write_text(render_svg(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(out),
                "svg": str(svg_path),
                "n_points": payload["trajectory_map"]["n_points"],
                "min_eigenvalue": payload["eigenvalue_spectrum"]["min_eigenvalue"],
                "energy_min": payload["energy_landscape"]["min_energy"],
                "energy_max": payload["energy_landscape"]["max_energy"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
