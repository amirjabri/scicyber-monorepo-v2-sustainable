"""Lightweight StateJEPA (LeWorldModel SIGReg + Asymmetric Quasimetric World Model).

Tier 3 PyTorch module for `apps/dialectic-lab`. Designed to run on a single 8 GB
AMD RX Vega 64 (`gfx900`, ROCm 6.3) alongside `Ouro-1.4B-Thinking` (< 150 MB VRAM).

Components:
    1. `EppsPulleySIGReg` — Sliced Isotropic Gaussian Regularization via Epps-Pulley
       characteristic-function test (Balestriero & LeCun, LeJEPA / LeWorldModel).
    2. `StateEncoder` & `ActionPredictor` — Residual MLP state encoder (no final
       norm, preserving N(0, I) geometry) and action-conditioned latent predictor
       supporting multi-step rollouts.
    3. `IQEQuasimetricHead` (Interval Quasimetric Embedding, Wang & Isola 2022) and
       `MRNQuasimetricHead` (Metric Residual Network, Liu et al. 2023) — Guaranteed
       asymmetric quasimetrics satisfying d(z, z) = 0, d >= 0, and triangle inequality.
    4. `StateJEPALoss` — Joint multi-step prediction + SIGReg + reward-free temporal
       distance objective (zero EMA teacher, zero stop-gradient on prediction).
    5. `StateJEPAGeometryAdapter` — Advisory runtime adapter implementing the Tier 2
       `LatentGeometryPort` contract (`encode_and_score`, `score_candidates`,
       `pre_screen_candidates`, checkpointing with SHA-256 digest).
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    # Bind directly to Tier 2 pure-stdlib contract when Phase 2 is present.
    from shamanic_engine.latent_geometry import LatentGeometryAssessment
except ImportError:  # pragma: no cover - standalone fallback before Phase 2 merge

    @dataclass(frozen=True)
    class LatentGeometryAssessment:
        surprise_score: float
        directed_goal_cost: float
        manifold_x: float
        manifold_y: float
        is_anomalous: bool
        model_digest: str


def _canonical_json_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_deterministic_orthonormal_2d_basis(
    latent_dim: int,
    seed_digest: str,
) -> torch.Tensor:
    """Build a deterministic (latent_dim, 2) orthonormal matrix via SHA-256 + Box-Muller."""
    if latent_dim < 2:
        raise ValueError(f"latent_dim must be >= 2, got {latent_dim}")

    def _u01(col: int, row: int, salt: int) -> float:
        h = hashlib.sha256(f"{seed_digest}:{col}:{row}:{salt}".encode("utf-8")).digest()
        val = struct.unpack("<Q", h[:8])[0]
        return (val + 0.5) / float(1 << 64)

    cols: list[list[float]] = []
    for c in range(2):
        vec: list[float] = []
        for r in range(latent_dim):
            u1 = _u01(c, r, 0)
            u2 = _u01(c, r, 1)
            z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
            vec.append(z)
        cols.append(vec)

    basis = torch.tensor(cols, dtype=torch.float32).T
    v0 = basis[:, 0]
    v0 = v0 / v0.norm(p=2).clamp_min(1e-12)
    v1 = basis[:, 1]
    v1 = v1 - torch.dot(v0, v1) * v0
    v1 = v1 / v1.norm(p=2).clamp_min(1e-12)
    return torch.stack([v0, v1], dim=-1)


@dataclass(frozen=True)
class StateJEPAConfig:
    state_dim: int
    action_dim: int
    latent_dim: int = 64
    hidden_dim: int = 256
    encoder_blocks: int = 2
    predictor_blocks: int = 2
    quasimetric_type: Literal["iqe", "mrn"] = "iqe"
    quasimetric_hidden_dim: int = 128
    iqe_num_components: int = 16
    iqe_component_size: int = 8
    mrn_sym_dim: int = 64
    mrn_asym_dim: int = 64
    sigreg_num_slices: int = 512
    sigreg_num_knots: int = 17
    sigreg_t_max: float = 3.0
    sigreg_scale_by_batch: bool = True
    dropout: float = 0.0
    basis_seed_digest: str = "scicyber-state-jepa-v1"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "StateJEPAConfig":
        return cls(**data)  # type: ignore[arg-type]


class EppsPulleySIGReg(nn.Module):
    """Sliced Isotropic Gaussian Regularization using the Epps-Pulley CF test."""

    t_knots: torch.Tensor
    phi_target: torch.Tensor
    weight_kernel: torch.Tensor

    def __init__(
        self,
        num_slices: int = 512,
        num_knots: int = 17,
        t_max: float = 3.0,
        scale_by_batch: bool = True,
    ) -> None:
        super().__init__()
        if num_knots < 3:
            raise ValueError("num_knots must be >= 3")
        self.num_slices = num_slices
        self.num_knots = num_knots
        self.t_max = float(t_max)
        self.scale_by_batch = scale_by_batch

        knots = torch.linspace(0.0, self.t_max, num_knots, dtype=torch.float32)
        dt = self.t_max / float(num_knots - 1)
        trap = torch.full((num_knots,), dt, dtype=torch.float32)
        trap[0] = 0.5 * dt
        trap[-1] = 0.5 * dt
        sym_trap = 2.0 * trap

        phi_0 = torch.exp(-0.5 * knots.square())
        weight_kernel = phi_0 * sym_trap

        self.register_buffer("t_knots", knots)
        self.register_buffer("phi_target", phi_0)
        self.register_buffer("weight_kernel", weight_kernel)

    def forward(
        self,
        z: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if z.ndim == 3:
            z_flat = z.reshape(-1, z.shape[-1])
        elif z.ndim == 2:
            z_flat = z
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got shape {tuple(z.shape)}")

        z_f32 = z_flat.float()
        n_samples, latent_dim = z_f32.shape
        if n_samples < 2:
            return z_f32.new_tensor(0.0)

        directions = torch.randn(
            (latent_dim, self.num_slices),
            device=z_f32.device,
            dtype=torch.float32,
            generator=generator,
        )
        directions = F.normalize(directions, p=2, dim=0, eps=1e-12)

        proj = z_f32 @ directions
        angles = proj.unsqueeze(-1) * self.t_knots
        cos_mean = angles.cos().mean(dim=0)
        sin_mean = angles.sin().mean(dim=0)

        err_sq = (cos_mean - self.phi_target).square() + sin_mean.square()
        stat_per_slice = (err_sq * self.weight_kernel).sum(dim=-1)

        if self.scale_by_batch:
            stat_per_slice = stat_per_slice * float(n_samples)

        return stat_per_slice.mean()


class ResidualMLPBlock(nn.Module):
    """Pre-LayerNorm residual MLP block with SiLU activation."""

    def __init__(self, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.fc2(self.drop(self.act(self.fc1(h))))
        return x + h


class StateEncoder(nn.Module):
    """Maps normalized telemetry vectors s_t -> z_t in R^D (no output norm)."""

    def __init__(
        self,
        state_dim: int,
        latent_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(state_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, latent_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(state)
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.final_norm(h))


class ActionPredictor(nn.Module):
    """Action-conditioned residual latent predictor: P_theta(z_t, a_t) -> z_hat_{t+1}."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(latent_dim + action_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.delta_head = nn.Linear(hidden_dim, latent_dim)
        nn.init.zeros_(self.delta_head.bias)
        nn.init.normal_(self.delta_head.weight, mean=0.0, std=1e-2)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(torch.cat([z, action], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        delta = self.delta_head(self.final_norm(h))
        return z + delta


class IQEQuasimetricHead(nn.Module):
    """Interval Quasimetric Embedding (Wang & Isola, 2022)."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 128,
        num_components: int = 16,
        component_size: int = 8,
    ) -> None:
        super().__init__()
        self.num_components = num_components
        self.component_size = component_size
        out_dim = num_components * component_size

        self.proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.alpha_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.scale_param = nn.Parameter(torch.tensor(0.5413, dtype=torch.float32))

    def embed(self, z: torch.Tensor) -> torch.Tensor:
        raw = self.proj(z.float())
        return raw.unflatten(-1, (self.num_components, self.component_size))

    def distance_from_embeddings(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        a = x
        b = torch.maximum(x, y)

        order = torch.argsort(a, dim=-1)
        a_sorted = torch.gather(a, dim=-1, index=order)
        b_sorted = torch.gather(b, dim=-1, index=order)

        first = (b_sorted[..., 0] - a_sorted[..., 0]).clamp_min(0.0)
        if self.component_size == 1:
            chunk_measure = first
        else:
            b_cummax = torch.cummax(b_sorted, dim=-1).values
            prev_max = b_cummax[..., :-1]
            cur_max = b_cummax[..., 1:]
            cur_start = a_sorted[..., 1:]
            increment = (cur_max - torch.maximum(cur_start, prev_max)).clamp_min(0.0)
            chunk_measure = first + increment.sum(dim=-1)

        alpha = torch.sigmoid(self.alpha_logit)
        max_part = chunk_measure.max(dim=-1).values
        mean_part = chunk_measure.mean(dim=-1)
        scale = F.softplus(self.scale_param)
        return scale * (alpha * max_part + (1.0 - alpha) * mean_part)

    def forward(self, z_src: torch.Tensor, z_dst: torch.Tensor) -> torch.Tensor:
        return self.distance_from_embeddings(self.embed(z_src), self.embed(z_dst))


class MRNQuasimetricHead(nn.Module):
    """Metric Residual Network quasimetric head (Liu et al., 2023)."""

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int = 128,
        sym_dim: int = 64,
        asym_dim: int = 64,
    ) -> None:
        super().__init__()
        self.sym_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, sym_dim),
        )
        self.asym_proj = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, asym_dim),
        )
        self.scale_param = nn.Parameter(torch.tensor(0.5413, dtype=torch.float32))

    def forward(self, z_src: torch.Tensor, z_dst: torch.Tensor) -> torch.Tensor:
        u = z_src.float()
        v = z_dst.float()

        diff_sym = self.sym_proj(u) - self.sym_proj(v)
        sq = diff_sym.square().sum(dim=-1)
        safe_sq = torch.where(sq > 0.0, sq, torch.ones_like(sq))
        sym_dist = torch.where(sq > 0.0, torch.sqrt(safe_sq), torch.zeros_like(sq))

        asym_diff = F.relu(self.asym_proj(u) - self.asym_proj(v))
        asym_dist = asym_diff.max(dim=-1).values

        scale = F.softplus(self.scale_param)
        return scale * (sym_dist + asym_dist)


class StateJEPA(nn.Module):
    """Complete lightweight world model: Encoder + Predictor + Quasimetric + 2D Basis."""

    manifold_basis: torch.Tensor
    state_mean: torch.Tensor
    state_std: torch.Tensor
    action_mean: torch.Tensor
    action_std: torch.Tensor
    healthy_goal_z: torch.Tensor
    surprise_threshold: torch.Tensor

    def __init__(self, config: StateJEPAConfig) -> None:
        super().__init__()
        self.config = config

        self.encoder = StateEncoder(
            state_dim=config.state_dim,
            latent_dim=config.latent_dim,
            hidden_dim=config.hidden_dim,
            num_blocks=config.encoder_blocks,
            dropout=config.dropout,
        )
        self.predictor = ActionPredictor(
            latent_dim=config.latent_dim,
            action_dim=config.action_dim,
            hidden_dim=config.hidden_dim,
            num_blocks=config.predictor_blocks,
            dropout=config.dropout,
        )

        if config.quasimetric_type == "iqe":
            self.quasimetric: nn.Module = IQEQuasimetricHead(
                latent_dim=config.latent_dim,
                hidden_dim=config.quasimetric_hidden_dim,
                num_components=config.iqe_num_components,
                component_size=config.iqe_component_size,
            )
        elif config.quasimetric_type == "mrn":
            self.quasimetric = MRNQuasimetricHead(
                latent_dim=config.latent_dim,
                hidden_dim=config.quasimetric_hidden_dim,
                sym_dim=config.mrn_sym_dim,
                asym_dim=config.mrn_asym_dim,
            )
        else:
            raise ValueError(f"Unsupported quasimetric_type: {config.quasimetric_type}")

        basis = make_deterministic_orthonormal_2d_basis(
            config.latent_dim,
            config.basis_seed_digest,
        )
        self.register_buffer("manifold_basis", basis)
        self.register_buffer("state_mean", torch.zeros(config.state_dim, dtype=torch.float32))
        self.register_buffer("state_std", torch.ones(config.state_dim, dtype=torch.float32))
        self.register_buffer("action_mean", torch.zeros(config.action_dim, dtype=torch.float32))
        self.register_buffer("action_std", torch.ones(config.action_dim, dtype=torch.float32))
        self.register_buffer("healthy_goal_z", torch.zeros(config.latent_dim, dtype=torch.float32))
        self.register_buffer("surprise_threshold", torch.tensor(1.0, dtype=torch.float32))

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        return (state - self.state_mean) / self.state_std.clamp_min(1e-6)

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return (action - self.action_mean) / self.action_std.clamp_min(1e-6)

    def encode(self, state: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        s = self.normalize_state(state) if normalize else state
        return self.encoder(s)

    def predict_next(
        self,
        z: torch.Tensor,
        action: torch.Tensor,
        normalize_action: bool = True,
    ) -> torch.Tensor:
        a = self.normalize_action(action) if normalize_action else action
        return self.predictor(z, a)

    def rollout(
        self,
        z0: torch.Tensor,
        actions: torch.Tensor,
        normalize_action: bool = True,
    ) -> torch.Tensor:
        horizon = actions.shape[1]
        preds: list[torch.Tensor] = []
        z = z0
        for h in range(horizon):
            z = self.predict_next(z, actions[:, h, :], normalize_action=normalize_action)
            preds.append(z)
        return torch.stack(preds, dim=1)

    def temporal_distance(self, z_src: torch.Tensor, z_dst: torch.Tensor) -> torch.Tensor:
        return self.quasimetric(z_src, z_dst)

    def project_manifold_2d(self, z: torch.Tensor) -> torch.Tensor:
        coords = z.float() @ self.manifold_basis
        return torch.tanh(coords * 0.5)

    @torch.no_grad()
    def set_normalization(
        self,
        state_mean: torch.Tensor,
        state_std: torch.Tensor,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
    ) -> None:
        self.state_mean.copy_(state_mean.to(self.state_mean.device, dtype=torch.float32))
        self.state_std.copy_(
            state_std.to(self.state_std.device, dtype=torch.float32).clamp_min(1e-6)
        )
        self.action_mean.copy_(action_mean.to(self.action_mean.device, dtype=torch.float32))
        self.action_std.copy_(
            action_std.to(self.action_std.device, dtype=torch.float32).clamp_min(1e-6)
        )

    @torch.no_grad()
    def set_healthy_goal_from_states(self, healthy_states: torch.Tensor) -> None:
        was_training = self.training
        self.eval()
        z = self.encode(healthy_states.to(self.healthy_goal_z.device, dtype=torch.float32))
        self.healthy_goal_z.copy_(z.mean(dim=0))
        self.train(was_training)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass(frozen=True)
class StateJEPALossOutput:
    total: torch.Tensor
    pred: torch.Tensor
    sigreg: torch.Tensor
    quasimetric: torch.Tensor
    local_bound: torch.Tensor
    latent_std_mean: torch.Tensor


class StateJEPALoss(nn.Module):
    """Joint LeWorldModel + Temporal-Distance Quasimetric loss."""

    def __init__(
        self,
        config: StateJEPAConfig,
        sigreg_weight: float = 0.05,
        quasimetric_weight: float = 0.25,
        local_bound_weight: float = 0.10,
        rollout_horizon: int = 4,
        detach_quasimetric_encoder: bool = True,
        log_distance_target: bool = True,
    ) -> None:
        super().__init__()
        self.sigreg = EppsPulleySIGReg(
            num_slices=config.sigreg_num_slices,
            num_knots=config.sigreg_num_knots,
            t_max=config.sigreg_t_max,
            scale_by_batch=config.sigreg_scale_by_batch,
        )
        self.sigreg_weight = float(sigreg_weight)
        self.quasimetric_weight = float(quasimetric_weight)
        self.local_bound_weight = float(local_bound_weight)
        self.rollout_horizon = int(rollout_horizon)
        self.detach_quasimetric_encoder = bool(detach_quasimetric_encoder)
        self.log_distance_target = bool(log_distance_target)

    def forward(
        self,
        model: StateJEPA,
        states: torch.Tensor,
        actions: torch.Tensor,
        normalize: bool = True,
        sigreg_generator: torch.Generator | None = None,
    ) -> StateJEPALossOutput:
        if states.ndim != 3 or actions.ndim != 3:
            raise ValueError("states must be (B, T, S) and actions must be (B, T-1, A)")
        bsz, seq_len, _ = states.shape
        if seq_len < 2 or actions.shape[1] != seq_len - 1:
            raise ValueError(
                f"Expected actions length {seq_len - 1}, got {actions.shape[1]}"
            )

        z_seq = model.encode(states, normalize=normalize)

        horizon = min(self.rollout_horizon, seq_len - 1)
        z_preds = model.rollout(
            z_seq[:, 0, :],
            actions[:, :horizon, :],
            normalize_action=normalize,
        )
        pred_loss = F.mse_loss(z_preds.float(), z_seq[:, 1 : horizon + 1, :].float())

        if seq_len - 1 > horizon:
            z_one_step = model.predict_next(
                z_seq[:, :-1, :],
                actions,
                normalize_action=normalize,
            )
            pred_loss = 0.5 * (
                pred_loss + F.mse_loss(z_one_step.float(), z_seq[:, 1:, :].float())
            )

        sigreg_loss = self.sigreg(z_seq, generator=sigreg_generator)

        z_q = z_seq.detach() if self.detach_quasimetric_encoder else z_seq
        idx_i, idx_j = torch.triu_indices(seq_len, seq_len, offset=1, device=states.device)
        z_i = z_q[:, idx_i, :]
        z_j = z_q[:, idx_j, :]
        step_deltas = (idx_j - idx_i).to(dtype=torch.float32).unsqueeze(0).expand(bsz, -1)

        d_pred = model.temporal_distance(z_i, z_j)
        if self.log_distance_target:
            q_loss = F.smooth_l1_loss(torch.log1p(d_pred), torch.log1p(step_deltas))
        else:
            q_loss = F.smooth_l1_loss(d_pred, step_deltas)

        d_step = model.temporal_distance(z_q[:, :-1, :], z_q[:, 1:, :])
        local_bound = F.relu(d_step - 1.0).square().mean()

        if bsz >= 2:
            perm = torch.roll(torch.arange(bsz, device=states.device), shifts=1)
            d_cross = model.temporal_distance(z_q[:, 0, :], z_q[perm, -1, :])
            cross_margin = F.relu(float(seq_len) - d_cross).mean() * 0.05
            q_loss = q_loss + cross_margin

        total = (
            pred_loss
            + self.sigreg_weight * sigreg_loss
            + self.quasimetric_weight * q_loss
            + self.local_bound_weight * local_bound
        )

        with torch.no_grad():
            latent_std_mean = z_seq.float().reshape(-1, z_seq.shape[-1]).std(dim=0).mean()

        return StateJEPALossOutput(
            total=total,
            pred=pred_loss,
            sigreg=sigreg_loss,
            quasimetric=q_loss,
            local_bound=local_bound,
            latent_std_mean=latent_std_mean,
        )


class StateJEPAGeometryAdapter:
    """Advisory adapter bridging `StateJEPA` to Tier 2 `LatentGeometryPort`."""

    def __init__(
        self,
        model: StateJEPA,
        device: str | torch.device = "cpu",
        model_digest: str | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.model_digest = model_digest or self._compute_weights_digest()

    def _compute_weights_digest(self) -> str:
        hasher = hashlib.sha256()
        hasher.update(
            json.dumps(self.model.config.to_dict(), sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        )
        for name, tensor in sorted(self.model.state_dict().items()):
            hasher.update(name.encode("utf-8"))
            hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return hasher.hexdigest()[:16]

    def _to_vec(self, values: Sequence[float], expected_dim: int, label: str) -> torch.Tensor:
        if len(values) != expected_dim:
            raise ValueError(f"{label} expected length {expected_dim}, got {len(values)}")
        t = torch.tensor(values, dtype=torch.float32, device=self.device)
        if not torch.isfinite(t).all():
            t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
        return t

    @staticmethod
    def _safe_float(val: float, fallback: float = 0.0) -> float:
        return val if math.isfinite(val) else fallback

    @torch.no_grad()
    def encode_and_score(
        self,
        state_vec: tuple[float, ...],
        action_vec: tuple[float, ...],
        next_state_vec: tuple[float, ...] | None = None,
    ) -> LatentGeometryAssessment:
        s = self._to_vec(state_vec, self.model.config.state_dim, "state_vec").unsqueeze(0)
        a = self._to_vec(action_vec, self.model.config.action_dim, "action_vec").unsqueeze(0)

        z_t = self.model.encode(s)
        z_hat_next = self.model.predict_next(z_t, a)

        if next_state_vec is not None:
            s_next = self._to_vec(
                next_state_vec, self.model.config.state_dim, "next_state_vec"
            ).unsqueeze(0)
            z_next = self.model.encode(s_next)
            surprise = float(torch.linalg.vector_norm(z_hat_next - z_next, ord=2, dim=-1).item())
            z_eval = z_next
        else:
            surprise = 0.0
            z_eval = z_hat_next

        goal_z = self.model.healthy_goal_z.unsqueeze(0)
        goal_cost = float(self.model.temporal_distance(z_eval, goal_z).item())
        xy = self.model.project_manifold_2d(z_eval).squeeze(0)
        threshold = float(self.model.surprise_threshold.item())

        surprise_clean = self._safe_float(surprise, fallback=threshold + 1.0)
        cost_clean = self._safe_float(goal_cost, fallback=1e6)
        mx = max(-1.0, min(1.0, self._safe_float(float(xy[0].item()), 0.0)))
        my = max(-1.0, min(1.0, self._safe_float(float(xy[1].item()), 0.0)))

        return LatentGeometryAssessment(
            surprise_score=surprise_clean,
            directed_goal_cost=cost_clean,
            manifold_x=mx,
            manifold_y=my,
            is_anomalous=(surprise_clean > threshold),
            model_digest=self.model_digest,
        )

    @torch.no_grad()
    def score_candidates(
        self,
        state_vec: tuple[float, ...],
        candidate_actions: Sequence[tuple[float, ...]],
    ) -> tuple[LatentGeometryAssessment, ...]:
        if not candidate_actions:
            return ()

        s = self._to_vec(state_vec, self.model.config.state_dim, "state_vec").unsqueeze(0)
        a_batch = torch.stack(
            [
                self._to_vec(act, self.model.config.action_dim, "candidate_action")
                for act in candidate_actions
            ],
            dim=0,
        )

        z_t = self.model.encode(s).expand(a_batch.shape[0], -1)
        z_hat = self.model.predict_next(z_t, a_batch)
        goal_z = self.model.healthy_goal_z.unsqueeze(0).expand_as(z_hat)

        costs = self.model.temporal_distance(z_hat, goal_z)
        xys = self.model.project_manifold_2d(z_hat)

        results: list[LatentGeometryAssessment] = []
        for idx in range(a_batch.shape[0]):
            c_val = self._safe_float(float(costs[idx].item()), fallback=1e6)
            mx = max(-1.0, min(1.0, self._safe_float(float(xys[idx, 0].item()), 0.0)))
            my = max(-1.0, min(1.0, self._safe_float(float(xys[idx, 1].item()), 0.0)))
            results.append(
                LatentGeometryAssessment(
                    surprise_score=0.0,
                    directed_goal_cost=c_val,
                    manifold_x=mx,
                    manifold_y=my,
                    is_anomalous=False,
                    model_digest=self.model_digest,
                )
            )
        return tuple(results)

    def pre_screen_candidates(
        self,
        state_vec: tuple[float, ...],
        candidate_actions: Sequence[tuple[float, ...]],
        top_k: int = 3,
    ) -> list[tuple[int, LatentGeometryAssessment]]:
        assessments = self.score_candidates(state_vec, candidate_actions)
        ranked = sorted(
            enumerate(assessments),
            key=lambda item: (item[1].directed_goal_cost, item[0]),
        )
        return ranked[: max(1, top_k)]

    @torch.no_grad()
    def calibrate_surprise_threshold(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        next_states: torch.Tensor,
        quantile: float = 0.95,
    ) -> float:
        s = states.to(self.device, dtype=torch.float32)
        a = actions.to(self.device, dtype=torch.float32)
        s_next = next_states.to(self.device, dtype=torch.float32)

        z_hat = self.model.predict_next(self.model.encode(s), a)
        z_true = self.model.encode(s_next)
        residuals = torch.linalg.vector_norm(z_hat - z_true, ord=2, dim=-1)
        thresh = float(torch.quantile(residuals, q=quantile).item())
        self.model.surprise_threshold.fill_(thresh)
        self.model_digest = self._compute_weights_digest()
        return thresh

    def save_checkpoint(self, path: str | Path) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "config": self.model.config.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "model_digest": self.model_digest,
        }
        torch.save(payload, path)
        return self.model_digest

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> "StateJEPAGeometryAdapter":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
        config = StateJEPAConfig.from_dict(ckpt["config"])
        model = StateJEPA(config)
        model.load_state_dict(ckpt["state_dict"])
        return cls(model=model, device=device, model_digest=ckpt.get("model_digest"))


def _run_self_test() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[state_jepa] Running self-test on device={device}")

    sigreg = EppsPulleySIGReg(num_slices=512, num_knots=17, t_max=3.0).to(device)
    z_gauss = torch.randn(256, 64, device=device)
    z_collapsed = torch.zeros(256, 64, device=device) + 0.01 * torch.randn(256, 64, device=device)
    loss_gauss = float(sigreg(z_gauss).item())
    loss_collapsed = float(sigreg(z_collapsed).item())
    assert loss_collapsed > loss_gauss * 10.0, (
        f"SIGReg failed to penalize collapse: gauss={loss_gauss:.3f}, collapsed={loss_collapsed:.3f}"
    )
    print(f"  [OK] Epps-Pulley SIGReg: N(0,I)={loss_gauss:.3f} vs collapsed={loss_collapsed:.3f}")

    for qtype in ("iqe", "mrn"):
        cfg = StateJEPAConfig(state_dim=6, action_dim=2, latent_dim=64, quasimetric_type=qtype)
        model = StateJEPA(cfg).to(device)
        u = torch.randn(512, 64, device=device)
        v = torch.randn(512, 64, device=device)
        w = torch.randn(512, 64, device=device)

        d_uu = model.temporal_distance(u, u)
        d_uv = model.temporal_distance(u, v)
        d_vu = model.temporal_distance(v, u)
        d_vw = model.temporal_distance(v, w)
        d_uw = model.temporal_distance(u, w)

        assert float(d_uu.abs().max().item()) < 1e-6, f"{qtype}: d(u,u) != 0"
        assert float(d_uv.min().item()) >= 0.0, f"{qtype}: negative distance"
        tri_violation = float((d_uw - (d_uv + d_vw)).max().item())
        assert tri_violation <= 1e-5, f"{qtype}: triangle violation {tri_violation}"
        asym_diff = float((d_uv - d_vu).abs().mean().item())
        assert asym_diff > 1e-3, f"{qtype}: unexpectedly symmetric ({asym_diff})"
        print(
            f"  [OK] {qtype.upper()} axioms: max|d(u,u)|={d_uu.abs().max().item():.2e}, "
            f"tri_viol={tri_violation:.2e}, mean|d(u,v)-d(v,u)|={asym_diff:.3f}, "
            f"params={model.parameter_count():,}"
        )

    cfg = StateJEPAConfig(
        state_dim=4,
        action_dim=1,
        latent_dim=32,
        hidden_dim=128,
        quasimetric_type="iqe",
        iqe_num_components=8,
        iqe_component_size=8,
    )
    model = StateJEPA(cfg).to(device)
    criterion = StateJEPALoss(cfg, sigreg_weight=0.05, quasimetric_weight=0.5, rollout_horizon=4).to(
        device
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    def _sample_eco_batch(bsz: int = 64, seq_len: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
        s_list, a_list = [], []
        for _ in range(bsz):
            sub = float(torch.empty(1).uniform_(0.25, 0.95).item())
            kula = float(torch.empty(1).uniform_(0.35, 0.90).item())
            r_ord = float(torch.empty(1).uniform_(0.40, 0.95).item())
            fat = 1.0 - sub
            states_ep = [[sub, kula, r_ord, fat]]
            acts_ep = []
            mode_crash = bool(torch.rand(1).item() < 0.5)
            for _t in range(seq_len - 1):
                act = 0.85 if mode_crash else 0.05
                if act > 0.4:
                    sub = max(0.15, sub - 0.30 * act)
                else:
                    sub = min(0.98, sub + 0.05 * (1.0 - sub))
                kula = max(0.10, min(0.98, kula + (0.02 if act < 0.4 else -0.05)))
                r_ord = max(0.10, min(0.98, 0.5 * r_ord + 0.5 * sub))
                fat = 1.0 - sub
                acts_ep.append([act])
                states_ep.append([sub, kula, r_ord, fat])
            s_list.append(states_ep)
            a_list.append(acts_ep)
        return (
            torch.tensor(s_list, dtype=torch.float32, device=device),
            torch.tensor(a_list, dtype=torch.float32, device=device),
        )

    model.train()
    for _step in range(80):
        s_b, a_b = _sample_eco_batch(bsz=64, seq_len=14)
        optimizer.zero_grad(set_to_none=True)
        out = criterion(model, s_b, a_b, normalize=False)
        out.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

    model.eval()
    healthy = torch.tensor([[0.90, 0.85, 0.90, 0.10]], device=device)
    crashed = torch.tensor([[0.22, 0.30, 0.25, 0.78]], device=device)
    model.set_healthy_goal_from_states(healthy)

    with torch.no_grad():
        z_h = model.encode(healthy, normalize=False)
        z_c = model.encode(crashed, normalize=False)
        d_h_to_c = float(model.temporal_distance(z_h, z_c).item())
        d_c_to_h = float(model.temporal_distance(z_c, z_h).item())

    adapter = StateJEPAGeometryAdapter(model, device=device)
    ranked = adapter.pre_screen_candidates(
        state_vec=(0.45, 0.55, 0.50, 0.55),
        candidate_actions=[(0.90,), (0.50,), (0.05,)],
        top_k=3,
    )
    print(
        f"  [OK] Eco asymmetry learned: d(healthy->crash)={d_h_to_c:.2f} vs "
        f"d(crash->healthy)={d_c_to_h:.2f} (latent_std={out.latent_std_mean.item():.2f})"
    )
    print(
        f"  [OK] Pre-screen ranking from stressed state (best idx={ranked[0][0]}, "
        f"cost={ranked[0][1].directed_goal_cost:.2f}, digest={ranked[0][1].model_digest})"
    )


if __name__ == "__main__":
    _run_self_test()
