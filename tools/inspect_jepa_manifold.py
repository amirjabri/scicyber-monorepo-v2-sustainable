#!/usr/bin/env python3
"""Phase 6A: latent-manifold, asymmetry-field and action energy-landscape inspector.

Supports both ``sweeps/general_jepa_v1.pt`` (General Graph-JEPA) and
``sweeps/state_jepa_v1.pt`` (Phase 4 StateJEPA).  Writes a JSON bundle to
``sweeps/jepa_diagnostics/general_jepa_manifold_v1.json`` plus an optional
pure-Python SVG (no matplotlib dependency).
"""

from __future__ import annotations

import argparse
import dataclasses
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
    _ROOT / "tools",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

from shamanic_engine.graph_snapshot import (  # noqa: E402
    CyberneticGraphSnapshot,
    OperatorActionToken,
)

DEFAULT_CHECKPOINT = _ROOT / "sweeps" / "general_jepa_v1.pt"
DEFAULT_OUT = _ROOT / "sweeps" / "jepa_diagnostics" / "general_jepa_manifold_v1.json"
DEFAULT_SVG = _ROOT / "sweeps" / "jepa_diagnostics" / "general_jepa_manifold_v1.svg"

GRID_SIZE = 16
ASYMMETRY_GRID = 9
GRID_MAX = 2.0


def _linspace(max_value: float, count: int) -> list[float]:
    return [round(max_value * index / (count - 1), 6) for index in range(count)]


class _GeneralBackend:
    """Diagnostics backend for the General Graph-JEPA checkpoint."""

    name = "general_graph_jepa"

    def __init__(self, checkpoint: Path) -> None:
        from dialectic_lab.general_graph_jepa import (
            GeneralJEPAGeometryAdapter,
            batch_snapshots,
        )

        self.adapter = GeneralJEPAGeometryAdapter.load_checkpoint(checkpoint)
        self.model = self.adapter.model
        self._batch_snapshots = batch_snapshots
        self.latent_dim = self.model.config.latent_dim

    def trajectory(self) -> list[CyberneticGraphSnapshot]:
        from train_general_jepa import harvest_polycentric

        return harvest_polycentric(
            12, 3, drought_at=14, hub_capture=True, epochs=48, seed="inspect-n12"
        )

    def regime(self, snapshot: CyberneticGraphSnapshot) -> str:
        concern = snapshot.global_ctx.concern_level
        if concern < 0.35:
            return "healthy_attractor"
        if concern > 0.6:
            return "crash_basin"
        return "transition"

    def epoch(self, snapshot: CyberneticGraphSnapshot) -> int:
        return int(snapshot.epoch)

    def encode(self, items: Sequence[CyberneticGraphSnapshot]) -> torch.Tensor:
        batch = self._batch_snapshots(list(items))
        with torch.no_grad():
            encoding = self.model.encode(batch)
            return self.model.fuse_latent(encoding)

    def goal(self) -> torch.Tensor:
        return self.model.healthy_goal_z.unsqueeze(0)

    def probe(self) -> CyberneticGraphSnapshot:
        from train_general_jepa import harvest_polycentric

        trajectory = harvest_polycentric(
            12, 3, drought_at=0, epochs=16, seed="inspect-probe"
        )
        return trajectory[-1]

    def rollout(
        self,
        base: CyberneticGraphSnapshot,
        extraction: float,
        redistribution: float,
        steps: int,
    ) -> torch.Tensor:
        token = OperatorActionToken(
            operator_kind=(
                "kula_redistribution" if redistribution >= 1.0 else "extraction"
            ),
            target_actor_idx=0,
            target_commons_idx=0,
            magnitude=round(float(extraction), 6),
            symmetry_flag=round(float(redistribution), 6),
        )
        candidate = dataclasses.replace(base, action=token)
        batch = self._batch_snapshots([candidate])
        with torch.no_grad():
            encoding = self.model.encode(batch)
            cond = self.model.encode_action(batch, encoding)
            latent = self.model.fuse_latent(encoding)
            for _ in range(max(1, steps)):
                latent, _ = self.model.predictor.step(latent, cond)
        return latent

    def temporal_distance(
        self, z_src: torch.Tensor, z_dst: torch.Tensor
    ) -> torch.Tensor:
        return self.model.temporal_distance(z_src, z_dst)


class _StateBackend:
    """Diagnostics backend for the Phase 4 StateJEPA checkpoint."""

    name = "state_jepa"

    def __init__(self, checkpoint: Path) -> None:
        from dialectic_lab.state_jepa import StateJEPAGeometryAdapter

        self.adapter = StateJEPAGeometryAdapter.load_checkpoint(checkpoint)
        self.model = self.adapter.model
        self.latent_dim = self.model.config.latent_dim
        self._action_dim = self.model.config.action_dim

    def _states(self) -> torch.Tensor:
        npz_path = _ROOT / "sweeps" / "jepa_dataset.npz"
        if npz_path.exists():
            import numpy as np

            with np.load(npz_path) as data:
                states = data["states"][0].astype("float32")
            return torch.tensor(states, dtype=torch.float32)
        ramp = torch.linspace(0.76, 0.20, 28)
        return torch.stack(
            [
                ramp,
                ramp * 0.95,
                torch.linspace(1.2, 0.2, 28),
                torch.linspace(0.05, 0.6, 28),
                torch.linspace(0.0, 0.5, 28),
                torch.zeros(28),
                torch.zeros(28),
            ],
            dim=-1,
        )

    def trajectory(self) -> list[torch.Tensor]:
        states = self._states()
        return [states[index] for index in range(states.shape[0])]

    def regime(self, item: torch.Tensor) -> str:
        ratio = float(item[0])
        if ratio < 0.38:
            return "crash_basin"
        if ratio > 0.62:
            return "healthy_attractor"
        return "transition"

    def epoch(self, item: torch.Tensor) -> int:
        return 0

    def encode(self, items: Sequence[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(list(items), dim=0)
        with torch.no_grad():
            return self.model.encode(stacked)

    def goal(self) -> torch.Tensor:
        return self.model.healthy_goal_z.unsqueeze(0)

    def probe(self) -> torch.Tensor:
        return self.trajectory()[-1]

    def rollout(
        self,
        base: torch.Tensor,
        extraction: float,
        redistribution: float,
        steps: int,
    ) -> torch.Tensor:
        action = torch.zeros(1, self._action_dim, dtype=torch.float32)
        action[0, 0] = float(extraction)
        if self._action_dim > 1:
            action[0, 1] = float(redistribution)
        with torch.no_grad():
            latent = self.model.encode(base.unsqueeze(0))
            for _ in range(max(1, steps)):
                latent = self.model.predict_next(latent, action)
        return latent

    def temporal_distance(
        self, z_src: torch.Tensor, z_dst: torch.Tensor
    ) -> torch.Tensor:
        return self.model.temporal_distance(z_src, z_dst)


def load_backend(checkpoint: str | Path) -> Any:
    path = Path(checkpoint)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload.get("config", {})
    if "token_dim" in config:
        return _GeneralBackend(path)
    return _StateBackend(path)


# --- Diagnostics ------------------------------------------------------------
def _pca_2d(latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[float]]:
    mean = latents.mean(dim=0, keepdim=True)
    centred = latents - mean
    _, singular_values, vh = torch.linalg.svd(centred, full_matrices=False)
    basis = vh[:2].T  # (L, 2)
    coords = centred @ basis
    energy = singular_values.square()
    total = float(energy.sum().item()) or 1.0
    explained = [
        round(float(energy[0].item()) / total, 6) if energy.numel() else 0.0,
        round(float(energy[1].item()) / total, 6) if energy.numel() > 1 else 0.0,
    ]
    return coords, basis, mean, explained


def _residual_spectrum(latents: torch.Tensor, window: int = 6) -> dict[str, Any]:
    rows = latents.shape[0]
    residual_chunks: list[torch.Tensor] = []
    step = max(1, window // 2)
    for start in range(0, max(1, rows - window + 1), step):
        chunk = latents[start : start + window]
        if chunk.shape[0] < 2:
            continue
        residual_chunks.append(chunk - chunk.mean(dim=0, keepdim=True))
    residuals = (
        torch.cat(residual_chunks, dim=0)
        if residual_chunks
        else latents - latents.mean(dim=0, keepdim=True)
    )
    centred = residuals - residuals.mean(dim=0, keepdim=True)
    cov = (centred.T @ centred) / max(1, centred.shape[0] - 1)
    values = sorted((float(v) for v in torch.linalg.eigvalsh(cov)), reverse=True)
    return {
        "eigenvalues": [round(v, 8) for v in values],
        "min": round(values[-1], 8),
        "max": round(values[0], 6),
        "trace": round(sum(values), 6),
        "n_dimensions": len(values),
    }


def asymmetry_field(
    backend: Any, mean: torch.Tensor, basis: torch.Tensor, spread: float
) -> dict[str, Any]:
    goal = backend.goal()
    axes = [-2.0 + 4.0 * index / (ASYMMETRY_GRID - 1) for index in range(ASYMMETRY_GRID)]
    grid: list[list[float]] = []
    for u in axes:
        row: list[float] = []
        for v in axes:
            z = mean + basis[:, 0] * (u * spread) + basis[:, 1] * (v * spread)
            forward = float(backend.temporal_distance(z, goal).item())
            backward = float(backend.temporal_distance(goal, z).item())
            row.append(round(forward - backward, 6))
        grid.append(row)
    flat = [value for row in grid for value in row]
    return {
        "axes": [round(axis, 6) for axis in axes],
        "delta_asym": grid,
        "min": min(flat),
        "max": max(flat),
        "definition": "d_IQE(z -> z_goal) - d_IQE(z_goal -> z)",
    }


def energy_landscape(backend: Any) -> dict[str, Any]:
    probe = backend.probe()
    goal = backend.goal()
    magnitudes = _linspace(GRID_MAX, GRID_SIZE)
    redistributions = _linspace(GRID_MAX, GRID_SIZE)
    one_step: list[list[float]] = []
    four_step: list[list[float]] = []
    for magnitude in magnitudes:
        row1: list[float] = []
        row4: list[float] = []
        for redistribution in redistributions:
            latent_1 = backend.rollout(probe, magnitude, redistribution, 1)
            latent_4 = backend.rollout(probe, magnitude, redistribution, 4)
            row1.append(round(float(backend.temporal_distance(latent_1, goal).item()), 6))
            row4.append(round(float(backend.temporal_distance(latent_4, goal).item()), 6))
        one_step.append(row1)
        four_step.append(row4)

    def _argmin(grid: list[list[float]]) -> list[int]:
        best = (0, 0)
        value = float("inf")
        for i, row in enumerate(grid):
            for j, candidate in enumerate(row):
                if candidate < value:
                    value = candidate
                    best = (i, j)
        return [best[0], best[1]]

    flat_one = [value for row in one_step for value in row]
    flat_four = [value for row in four_step for value in row]
    return {
        "extraction_magnitudes": magnitudes,
        "kula_redistribution_magnitudes": redistributions,
        "one_step_energy": one_step,
        "four_step_energy": four_step,
        "one_step_min": min(flat_one),
        "one_step_argmin": _argmin(one_step),
        "four_step_min": min(flat_four),
        "four_step_argmin": _argmin(four_step),
    }


def run_diagnostics(checkpoint: str | Path) -> dict[str, Any]:
    backend = load_backend(checkpoint)
    items = backend.trajectory()
    latents = backend.encode(items)
    coords, basis, mean, explained = _pca_2d(latents)
    spread = float(coords.std(dim=0).mean().item()) or 1.0
    goal = backend.goal()
    trajectory = []
    for index, item in enumerate(items):
        goal_cost = float(backend.temporal_distance(latents[index : index + 1], goal).item())
        trajectory.append(
            {
                "index": index,
                "epoch": backend.epoch(item),
                "x": round(float(coords[index, 0].item()), 6),
                "y": round(float(coords[index, 1].item()), 6),
                "regime": backend.regime(item),
                "goal_cost": round(goal_cost, 6),
            }
        )
    payload = {
        "backend": backend.name,
        "checkpoint": str(checkpoint),
        "latent_dim": int(backend.latent_dim),
        "pca": {"explained_variance_ratio": explained, "spread": round(spread, 6)},
        "trajectory": trajectory,
        "asymmetry_field": asymmetry_field(backend, mean, basis, spread * 2.5),
        "eigenvalue_spectrum": _residual_spectrum(latents),
        "action_energy_landscape": energy_landscape(backend),
    }
    return payload


REGIME_COLOURS = {
    "healthy_attractor": "#3aa0ff",
    "transition": "#f0c36a",
    "crash_basin": "#ff5b5b",
}


def render_svg(payload: dict[str, Any]) -> str:
    """Render a compact 3-panel SVG (trajectory map, spectrum, energy heatmap)."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="300">',
        '<rect width="100%" height="100%" fill="#0c1115"/>',
        '<text x="20" y="22" fill="#9dc4d8" font-size="13">2D PCA latent trajectory</text>',
    ]
    for point in payload["trajectory"]:
        cx = 110 + point["x"] * 70
        cy = 160 - point["y"] * 70
        colour = REGIME_COLOURS.get(point["regime"], "#3aa0ff")
        parts.append(
            '<circle cx="{:.1f}" cy="{:.1f}" r="4" fill="{}"/>'.format(cx, cy, colour)
        )
    parts.append(
        '<text x="290" y="22" fill="#9dc4d8" font-size="13">Residual eigenvalue spectrum</text>'
    )
    eigenvalues = payload["eigenvalue_spectrum"]["eigenvalues"][:32]
    peak = max(eigenvalues) if eigenvalues and max(eigenvalues) > 0 else 1.0
    for index, value in enumerate(eigenvalues):
        height = max(1.0, 110.0 * max(0.0, value) / peak)
        parts.append(
            '<rect x="{}" y="{:.1f}" width="6" height="{:.1f}" fill="#4f8fd0"/>'.format(
                290 + index * 8, 250 - height, height
            )
        )
    parts.append(
        '<text x="560" y="22" fill="#9dc4d8" font-size="13">Action energy landscape (4-step)</text>'
    )
    grid = payload["action_energy_landscape"]["four_step_energy"]
    flat = [value for row in grid for value in row]
    low, high = min(flat), max(flat)
    span = max(1e-6, high - low)
    for row_index, row in enumerate(grid):
        for col_index, value in enumerate(row):
            intensity = max(0.0, min(1.0, (value - low) / span))
            red = int(60 + 180 * intensity)
            green = int(160 * (1.0 - intensity))
            parts.append(
                '<rect x="{}" y="{}" width="13" height="13" fill="rgb({},{},90)"/>'.format(
                    560 + col_index * 14, 50 + row_index * 14, red, green
                )
            )
    parts.append("</svg>")
    return "\n".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--svg", nargs="?", const=str(DEFAULT_SVG), default=None)
    args = parser.parse_args(argv)

    payload = run_diagnostics(args.checkpoint)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    svg_written: str | None = None
    if args.svg:
        svg_path = Path(args.svg)
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path.write_text(render_svg(payload), encoding="utf-8")
        svg_written = str(svg_path)
    landscape = payload["action_energy_landscape"]
    spectrum = payload["eigenvalue_spectrum"]
    print(
        json.dumps(
            {
                "backend": payload["backend"],
                "out": str(out),
                "svg": svg_written,
                "n_trajectory_points": len(payload["trajectory"]),
                "eigenvalue_min": spectrum["min"],
                "eigenvalue_max": spectrum["max"],
                "asymmetry_field_min": payload["asymmetry_field"]["min"],
                "asymmetry_field_max": payload["asymmetry_field"]["max"],
                "one_step_energy_min": landscape["one_step_min"],
                "four_step_energy_min": landscape["four_step_min"],
                "four_step_argmin": landscape["four_step_argmin"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
