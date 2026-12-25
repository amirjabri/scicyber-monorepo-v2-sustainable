"""Phase 6: General Graph-JEPA — edge-biased graph-transformer world model.

Tier 3 PyTorch module for `apps/dialectic-lab` (CPU or single-GPU, < 3M params).
Zero EMA teacher, zero stop-gradient.  Operates on variable-size
``CyberneticGraphSnapshot`` graphs (N in [3, 16] actors, M in [1, 6] commons):

    1. Modality linear projectors into a shared D=128 token space.
    2. 4-layer edge-biased Transformer encoder: directed ``FlowEdgeToken``
       embeddings are injected as attention-logit biases (no positional
       embeddings, so the global read-out is permutation invariant).
    3. ``AdaLN-Zero`` operator-conditioned predictor rolling forward multi-horizon
       latent targets k in {1, 2, 4, 8} with intermediate-layer deep supervision.
    4. Zero-EMA ``EppsPulleySIGReg`` on global + pooled node latents.
    5. Asymmetric ``IQE`` quasimetric head trained on multi-horizon step distances
       plus an absorbing-collapse boundary loss driving
       ``d(crash -> healthy) / d(healthy -> crash) > 1.5``.
    6. ``GeneralJEPAGeometryAdapter`` implementing Tier 2 ``LatentGeometryPort``
       with per-node surprise attribution and 2D PCA manifold coordinates.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from glyphlang import canonical_sha256
from shamanic_engine.graph_snapshot import (
    ACTOR_FEATURE_DIM,
    COMMONS_FEATURE_DIM,
    EDGE_FEATURE_DIM,
    GLOBAL_FEATURE_DIM,
    MAX_ACTORS,
    MAX_COMMONS,
    CyberneticGraphSnapshot,
    OperatorActionToken,
)
from shamanic_engine.latent_geometry import LatentGeometryAssessment

from dialectic_lab.state_jepa import EppsPulleySIGReg, IQEQuasimetricHead

ACTION_KIND_VOCAB = 32
ACTION_KIND_EMBED_DIM = 16


@dataclass(frozen=True)
class GeneralJEPAConfig:
    token_dim: int = 128
    latent_dim: int = 64
    num_layers: int = 4
    num_heads: int = 4
    mlp_ratio: int = 2
    max_actors: int = MAX_ACTORS
    max_commons: int = MAX_COMMONS
    horizons: tuple[int, ...] = (1, 2, 4, 8)
    predictor_blocks: int = 3
    predictor_hidden_dim: int = 128
    iqe_num_components: int = 16
    iqe_component_size: int = 8
    quasimetric_hidden_dim: int = 128
    sigreg_num_slices: int = 256
    sigreg_num_knots: int = 17
    sigreg_t_max: float = 3.0
    basis_seed_digest: str = "scicyber-general-graph-jepa-v1"

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["horizons"] = list(self.horizons)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "GeneralJEPAConfig":
        payload = dict(data)
        payload["horizons"] = tuple(int(v) for v in payload["horizons"])  # type: ignore[union-attr]
        return cls(**payload)  # type: ignore[arg-type]


def action_kind_index(operator_kind: str) -> int:
    digest = canonical_sha256({"operator_kind": operator_kind})
    return int(digest[:8], 16) % ACTION_KIND_VOCAB


@dataclass
class GraphTensorBatch:
    """Padded dense tensors for a batch of variable-size graph snapshots."""

    actor_features: torch.Tensor
    actor_mask: torch.Tensor
    commons_features: torch.Tensor
    commons_mask: torch.Tensor
    edge_src: torch.Tensor
    edge_dst: torch.Tensor
    edge_features: torch.Tensor
    edge_mask: torch.Tensor
    global_ctx: torch.Tensor
    action_kind: torch.Tensor
    action_target_actor: torch.Tensor
    action_target_commons: torch.Tensor
    action_magnitude: torch.Tensor
    action_symmetry: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.actor_features.shape[0])

    def to(self, device: torch.device | str) -> "GraphTensorBatch":
        return GraphTensorBatch(
            **{
                name: getattr(self, name).to(device)
                for name in self.__dataclass_fields__
            }
        )


def batch_snapshots(
    snapshots: Sequence[CyberneticGraphSnapshot],
    *,
    max_actors: int = MAX_ACTORS,
    max_commons: int = MAX_COMMONS,
) -> GraphTensorBatch:
    """Collate snapshots into padded tensors (deterministic, order-preserving)."""
    bsz = len(snapshots)
    if bsz == 0:
        raise ValueError("batch_snapshots requires at least one snapshot")
    n_cap = 1
    m_cap = 1
    e_cap = 1
    for snapshot in snapshots:
        n_cap = max(n_cap, len(snapshot.actors))
        m_cap = max(m_cap, len(snapshot.commons))
        e_cap = max(e_cap, len(snapshot.edges))

    actor_features = torch.zeros(bsz, n_cap, ACTOR_FEATURE_DIM, dtype=torch.float32)
    actor_mask = torch.zeros(bsz, n_cap, dtype=torch.bool)
    commons_features = torch.zeros(bsz, m_cap, COMMONS_FEATURE_DIM, dtype=torch.float32)
    commons_mask = torch.zeros(bsz, m_cap, dtype=torch.bool)
    edge_src = torch.zeros(bsz, e_cap, dtype=torch.long)
    edge_dst = torch.zeros(bsz, e_cap, dtype=torch.long)
    edge_features = torch.zeros(bsz, e_cap, EDGE_FEATURE_DIM, dtype=torch.float32)
    edge_mask = torch.zeros(bsz, e_cap, dtype=torch.bool)
    global_ctx = torch.zeros(bsz, GLOBAL_FEATURE_DIM, dtype=torch.float32)
    action_kind = torch.zeros(bsz, dtype=torch.long)
    action_target_actor = torch.full((bsz,), -1, dtype=torch.long)
    action_target_commons = torch.full((bsz,), -1, dtype=torch.long)
    action_magnitude = torch.zeros(bsz, 1, dtype=torch.float32)
    action_symmetry = torch.zeros(bsz, 1, dtype=torch.float32)

    for row, snapshot in enumerate(snapshots):
        n_actors = len(snapshot.actors)
        for index, actor in enumerate(snapshot.actors):
            actor_features[row, index] = torch.tensor(
                actor.features(), dtype=torch.float32
            )
        actor_mask[row, :n_actors] = True
        for index, commons in enumerate(snapshot.commons):
            commons_features[row, index] = torch.tensor(
                commons.features(), dtype=torch.float32
            )
        commons_mask[row, : len(snapshot.commons)] = True
        for index, edge in enumerate(snapshot.edges):
            edge_src[row, index] = edge.src_idx
            edge_dst[row, index] = edge.dst_idx
            edge_features[row, index] = torch.tensor(
                edge.features(), dtype=torch.float32
            )
            edge_mask[row, index] = True
        global_ctx[row] = torch.tensor(
            snapshot.global_ctx.features(), dtype=torch.float32
        )
        action = snapshot.action
        if action is not None:
            action_kind[row] = action_kind_index(action.operator_kind)
            if action.target_actor_idx < n_actors:
                action_target_actor[row] = action.target_actor_idx
            if action.target_commons_idx < len(snapshot.commons):
                action_target_commons[row] = action.target_commons_idx
            action_magnitude[row, 0] = float(action.magnitude)
            action_symmetry[row, 0] = 1.0 if action.symmetry_flag else 0.0

    return GraphTensorBatch(
        actor_features=actor_features,
        actor_mask=actor_mask,
        commons_features=commons_features,
        commons_mask=commons_mask,
        edge_src=edge_src,
        edge_dst=edge_dst,
        edge_features=edge_features,
        edge_mask=edge_mask,
        global_ctx=global_ctx,
        action_kind=action_kind,
        action_target_actor=action_target_actor,
        action_target_commons=action_target_commons,
        action_magnitude=action_magnitude,
        action_symmetry=action_symmetry,
    )


@dataclass
class GraphEncoding:
    """Latent read-out of one graph batch."""

    global_latent: torch.Tensor
    node_latents: torch.Tensor
    commons_latents: torch.Tensor
    pooled: torch.Tensor
    node_mask: torch.Tensor
    #: Intermediate encoder layer taps (global-latent space) for deep supervision.
    layer_taps: tuple[torch.Tensor, ...] = ()


class EdgeBiasedTransformerLayer(nn.Module):
    """Pre-LN transformer block with directed edge features as attention biases."""

    def __init__(
        self, dim: int, num_heads: int, edge_dim: int, mlp_ratio: int = 2
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = dim * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        key_mask: torch.Tensor,
        edge_bias: torch.Tensor,
    ) -> torch.Tensor:
        bsz, length, dim = x.shape
        h = self.norm1(x)
        qkv = (
            self.qkv(h)
            .reshape(bsz, length, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        query, key, value = qkv[0], qkv[1], qkv[2]
        logits = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits + edge_bias
        logits = logits.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        attended = (weights @ value).transpose(1, 2).reshape(bsz, length, dim)
        x = x + self.out_proj(attended)
        x = x + self.mlp(self.norm2(x))
        return x


class GraphEncoder(nn.Module):
    """Modality projectors + edge-biased Transformer -> global & per-node latents."""

    def __init__(self, config: GeneralJEPAConfig) -> None:
        super().__init__()
        dim = config.token_dim
        self.config = config
        self.num_heads = config.num_heads
        self.actor_proj = nn.Linear(ACTOR_FEATURE_DIM, dim)
        self.commons_proj = nn.Linear(COMMONS_FEATURE_DIM, dim)
        self.global_proj = nn.Linear(GLOBAL_FEATURE_DIM, dim)
        self.token_type = nn.Embedding(3, dim)
        self.edge_bias_proj = nn.Linear(EDGE_FEATURE_DIM, config.num_heads)
        self.layers = nn.ModuleList(
            [
                EdgeBiasedTransformerLayer(
                    dim, config.num_heads, EDGE_FEATURE_DIM, config.mlp_ratio
                )
                for _ in range(config.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(dim)
        self.global_head = nn.Linear(dim, config.latent_dim)
        self.node_head = nn.Linear(dim, config.latent_dim)
        self.commons_head = nn.Linear(dim, config.latent_dim)

    def _edge_bias(self, batch: GraphTensorBatch, length: int) -> torch.Tensor:
        bsz = batch.batch_size
        heads = self.num_heads
        per_edge = self.edge_bias_proj(batch.edge_features)  # (B, E, H)
        per_edge = per_edge * batch.edge_mask.unsqueeze(-1).to(per_edge.dtype)
        per_edge = per_edge.transpose(1, 2)  # (B, H, E)
        src = batch.edge_src + 1
        dst = batch.edge_dst + 1
        b_idx = (
            torch.arange(bsz, device=batch.edge_src.device)
            .unsqueeze(1)
            .expand_as(src)
        )
        h_idx = torch.arange(heads, device=src.device).view(1, heads, 1)
        rows = (b_idx.unsqueeze(1) * heads + h_idx).expand(bsz, heads, src.shape[1])
        cols = (src.unsqueeze(1) * length + dst.unsqueeze(1)).expand(
            bsz, heads, src.shape[1]
        )
        flat = per_edge.new_zeros(bsz * heads, length * length)
        flat = flat.index_put(
            (rows.reshape(-1), cols.reshape(-1)),
            per_edge.reshape(-1),
            accumulate=True,
        )
        return flat.view(bsz, heads, length, length)

    def forward(self, batch: GraphTensorBatch) -> GraphEncoding:
        n_actors = batch.actor_features.shape[1]
        n_commons = batch.commons_features.shape[1]
        length = 1 + n_actors + n_commons
        bsz = batch.batch_size
        device = batch.global_ctx.device

        global_token = self.global_proj(
            batch.global_ctx
        ).unsqueeze(1) + self.token_type(torch.zeros(bsz, 1, dtype=torch.long, device=device))
        actor_tokens = self.actor_proj(batch.actor_features) + self.token_type(
            torch.ones(bsz, n_actors, dtype=torch.long, device=device)
        )
        commons_tokens = self.commons_proj(batch.commons_features) + self.token_type(
            torch.full((bsz, n_commons), 2, dtype=torch.long, device=device)
        )
        x = torch.cat([global_token, actor_tokens, commons_tokens], dim=1)
        key_mask = torch.cat(
            [
                torch.ones(bsz, 1, dtype=torch.bool, device=device),
                batch.actor_mask,
                batch.commons_mask,
            ],
            dim=1,
        )
        edge_bias = self._edge_bias(batch, length)
        taps: list[torch.Tensor] = []
        for layer_index, layer in enumerate(self.layers):
            x = layer(x, key_mask, edge_bias)
            if layer_index < len(self.layers) - 1:
                taps.append(self.global_head(self.final_norm(x[:, 0, :])))
        x = self.final_norm(x)

        global_latent = self.global_head(x[:, 0, :])
        node_latents = self.node_head(x[:, 1 : 1 + n_actors, :])
        commons_latents = self.commons_head(x[:, 1 + n_actors :, :])
        mask_f = batch.actor_mask.unsqueeze(-1).to(node_latents.dtype)
        pooled = (node_latents * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)
        return GraphEncoding(
            global_latent=global_latent,
            node_latents=node_latents,
            commons_latents=commons_latents,
            pooled=pooled,
            node_mask=batch.actor_mask,
            layer_taps=tuple(taps),
        )


class AdaLNZeroBlock(nn.Module):
    """Operator-conditioned adaptive LayerNorm block with zero-initialised gates."""

    def __init__(
        self, latent_dim: int, cond_dim: int, hidden_dim: int = 128
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(latent_dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.ada = nn.Linear(cond_dim, 6 * latent_dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond).chunk(
            6, dim=-1
        )
        h = self.norm(x) * (1.0 + scale1) + shift1
        h = self.mlp(h)
        x = x + gate1 * h
        return x


class AdaLNZeroOperatorPredictor(nn.Module):
    """AdaLN-Zero operator-conditioned latent predictor with depth heads."""

    def __init__(self, config: GeneralJEPAConfig) -> None:
        super().__init__()
        self.latent_dim = config.latent_dim
        self.blocks = nn.ModuleList(
            [
                AdaLNZeroBlock(
                    config.latent_dim, config.token_dim, config.predictor_hidden_dim
                )
                for _ in range(config.predictor_blocks)
            ]
        )
        self.depth_heads = nn.ModuleList(
            [
                nn.Linear(config.latent_dim, config.latent_dim)
                for _ in range(config.predictor_blocks)
            ]
        )
        self.out_proj = nn.Linear(config.latent_dim, config.latent_dim)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.out_proj.bias)

    def step(
        self, z: torch.Tensor, cond: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = z
        depth_predictions: list[torch.Tensor] = []
        for block, head in zip(self.blocks, self.depth_heads):
            h = block(h, cond)
            depth_predictions.append(z + head(h))
        return z + self.out_proj(h), depth_predictions

    def rollout(
        self, z: torch.Tensor, cond: torch.Tensor, horizon: int
    ) -> list[torch.Tensor]:
        cur = z
        steps: list[torch.Tensor] = []
        for _ in range(horizon):
            cur, _ = self.step(cur, cond)
            steps.append(cur)
        return steps


class GeneralGraphJEPA(nn.Module):
    """Edge-biased graph-transformer JEPA with IQE quasimetric and SIGReg."""

    healthy_goal_z: torch.Tensor
    crash_anchor_z: torch.Tensor
    surprise_threshold: torch.Tensor
    manifold_basis: torch.Tensor

    def __init__(self, config: GeneralJEPAConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = GraphEncoder(config)
        self.predictor = AdaLNZeroOperatorPredictor(config)
        self.quasimetric = IQEQuasimetricHead(
            latent_dim=config.latent_dim,
            hidden_dim=config.quasimetric_hidden_dim,
            num_components=config.iqe_num_components,
            component_size=config.iqe_component_size,
        )
        self.action_kind_embedding = nn.Embedding(
            ACTION_KIND_VOCAB, ACTION_KIND_EMBED_DIM
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(
                ACTION_KIND_EMBED_DIM + 2 + 2 * config.latent_dim, config.token_dim
            ),
            nn.SiLU(),
            nn.Linear(config.token_dim, config.token_dim),
        )
        self.fuse = nn.Linear(2 * config.latent_dim, config.latent_dim)
        from dialectic_lab.state_jepa import make_deterministic_orthonormal_2d_basis

        basis = make_deterministic_orthonormal_2d_basis(
            config.latent_dim, config.basis_seed_digest
        )
        self.register_buffer("manifold_basis", basis)
        self.register_buffer(
            "healthy_goal_z", torch.zeros(config.latent_dim, dtype=torch.float32)
        )
        self.register_buffer(
            "crash_anchor_z", torch.zeros(config.latent_dim, dtype=torch.float32)
        )
        self.register_buffer(
            "surprise_threshold", torch.tensor(1.0, dtype=torch.float32)
        )

    def encode(self, batch: GraphTensorBatch) -> GraphEncoding:
        return self.encoder(batch)

    def encode_action(
        self, batch: GraphTensorBatch, encoding: GraphEncoding
    ) -> torch.Tensor:
        kind = self.action_kind_embedding(batch.action_kind)
        bsz = batch.batch_size
        latent_dim = self.config.latent_dim
        actor_index = batch.action_target_actor.clamp_min(0).view(bsz, 1, 1)
        actor_index = actor_index.expand(bsz, 1, latent_dim)
        actor_token = torch.gather(
            encoding.node_latents, 1, actor_index
        ).squeeze(1)
        actor_token = torch.where(
            (batch.action_target_actor >= 0).unsqueeze(-1),
            actor_token,
            torch.zeros_like(actor_token),
        )
        commons_index = batch.action_target_commons.clamp_min(0).view(bsz, 1, 1)
        commons_index = commons_index.expand(bsz, 1, latent_dim)
        commons_token = torch.gather(
            encoding.commons_latents, 1, commons_index
        ).squeeze(1)
        commons_token = torch.where(
            (batch.action_target_commons >= 0).unsqueeze(-1),
            commons_token,
            torch.zeros_like(commons_token),
        )
        features = torch.cat(
            [
                kind,
                batch.action_magnitude,
                batch.action_symmetry,
                actor_token,
                commons_token,
            ],
            dim=-1,
        )
        return self.action_encoder(features)

    def fuse_latent(self, encoding: GraphEncoding) -> torch.Tensor:
        return self.fuse(
            torch.cat([encoding.global_latent, encoding.pooled], dim=-1)
        )

    def temporal_distance(
        self, z_src: torch.Tensor, z_dst: torch.Tensor
    ) -> torch.Tensor:
        return self.quasimetric(z_src, z_dst)

    def project_manifold_2d(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh((z.float() @ self.manifold_basis) * 0.5)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass(frozen=True)
class GeneralJEPALossOutput:
    total: torch.Tensor
    pred: torch.Tensor
    sigreg: torch.Tensor
    quasimetric: torch.Tensor
    deep_supervision: torch.Tensor
    boundary: torch.Tensor
    latent_std_mean: torch.Tensor
    asymmetry_ratio: float


class GeneralJEPALoss(nn.Module):
    """Multi-horizon prediction + TC-SIGReg + IQE quasimetric + collapse boundary."""

    def __init__(
        self,
        config: GeneralJEPAConfig,
        *,
        sigreg_weight: float = 0.05,
        quasimetric_weight: float = 0.25,
        deep_supervision_weight: float = 0.10,
        boundary_weight: float = 0.50,
        boundary_margin: float = 0.10,
        target_asymmetry_ratio: float = 1.5,
    ) -> None:
        super().__init__()
        self.config = config
        self.sigreg = EppsPulleySIGReg(
            num_slices=config.sigreg_num_slices,
            num_knots=config.sigreg_num_knots,
            t_max=config.sigreg_t_max,
            scale_by_batch=True,
        )
        self.sigreg_weight = float(sigreg_weight)
        self.quasimetric_weight = float(quasimetric_weight)
        self.deep_supervision_weight = float(deep_supervision_weight)
        self.boundary_weight = float(boundary_weight)
        self.boundary_margin = float(boundary_margin)
        self.target_asymmetry_ratio = float(target_asymmetry_ratio)

    def forward(
        self,
        model: GeneralGraphJEPA,
        start_batch: GraphTensorBatch,
        target_batches: Sequence[GraphTensorBatch],
        *,
        far_batch: GraphTensorBatch | None = None,
        sigreg_generator: torch.Generator | None = None,
    ) -> GeneralJEPALossOutput:
        horizons = self.config.horizons
        if len(target_batches) != len(horizons):
            raise ValueError(
                f"expected {len(horizons)} target batches, got {len(target_batches)}"
            )
        enc0 = model.encode(start_batch)
        cond = model.encode_action(start_batch, enc0)
        z0 = model.fuse_latent(enc0)
        max_horizon = max(horizons)
        fused_steps = model.predictor.rollout(z0, cond, max_horizon)
        node_steps = model.predictor.rollout(
            enc0.node_latents, cond.unsqueeze(1), max_horizon
        )

        pred_terms: list[torch.Tensor] = []
        step_deltas: list[torch.Tensor] = []
        target_globals: list[torch.Tensor] = []
        window_globals: list[torch.Tensor] = [enc0.global_latent]
        window_pooled: list[torch.Tensor] = [enc0.pooled]
        for index, horizon in enumerate(horizons):
            enc_target = model.encode(target_batches[index])
            target_fused = model.fuse_latent(enc_target)
            pred_terms.append(
                F.mse_loss(fused_steps[horizon - 1], target_fused.detach())
            )
            mask = enc_target.node_mask.unsqueeze(-1).to(node_steps[0].dtype)
            node_pred = node_steps[horizon - 1]
            node_err = (
                (node_pred - enc_target.node_latents.detach()) ** 2 * mask
            ).sum()
            pred_terms.append(
                node_err / (mask.sum() * node_pred.shape[-1]).clamp_min(1.0)
            )
            step_deltas.append(
                torch.full(
                    (z0.shape[0],), float(horizon), dtype=torch.float32, device=z0.device
                )
            )
            target_globals.append(enc_target.global_latent.detach())
            window_globals.append(enc_target.global_latent)
            window_pooled.append(enc_target.pooled)
        if far_batch is not None:
            enc_far = model.encode(far_batch)
            window_globals.append(enc_far.global_latent)
            window_pooled.append(enc_far.pooled)
        pred_loss = torch.stack(pred_terms).mean()

        deep_terms = [
            F.mse_loss(tap, target_globals[0]) for tap in enc0.layer_taps
        ]
        deep_loss = (
            torch.stack(deep_terms).mean() if deep_terms else z0.new_tensor(0.0)
        )

        global_window = torch.stack(window_globals, dim=1)
        global_resid = global_window - global_window.mean(dim=1, keepdim=True)
        pooled_window = torch.stack(window_pooled, dim=1)
        pooled_resid = pooled_window - pooled_window.mean(dim=1, keepdim=True)
        sigreg_loss = 0.5 * (
            self.sigreg(global_resid, generator=sigreg_generator)
            + self.sigreg(pooled_resid, generator=sigreg_generator)
        )

        q_terms: list[torch.Tensor] = []
        for index, delta in enumerate(step_deltas):
            d_pred = model.temporal_distance(
                enc0.global_latent, target_globals[index]
            )
            q_terms.append(F.smooth_l1_loss(torch.log1p(d_pred), torch.log1p(delta)))
        q_loss = torch.stack(q_terms).mean()

        z_healthy = model.healthy_goal_z.unsqueeze(0)
        z_crash = model.crash_anchor_z.unsqueeze(0)
        d_collapsed_to_healthy = model.temporal_distance(z_crash, z_healthy)
        d_healthy_to_collapsed = model.temporal_distance(z_healthy, z_crash)
        boundary_loss = F.relu(
            self.target_asymmetry_ratio * d_healthy_to_collapsed
            + self.boundary_margin
            - d_collapsed_to_healthy
        ).square().mean()
        asymmetry_ratio = float(
            (d_collapsed_to_healthy / d_healthy_to_collapsed.clamp_min(1e-6))
            .detach()
            .item()
        )

        total = (
            pred_loss
            + self.sigreg_weight * sigreg_loss
            + self.quasimetric_weight * q_loss
            + self.deep_supervision_weight * deep_loss
            + self.boundary_weight * boundary_loss
        )
        with torch.no_grad():
            latent_std_mean = (
                enc0.global_latent.float().std(dim=0).mean()
                if enc0.global_latent.shape[0] > 1
                else z0.new_tensor(0.0)
            )
        return GeneralJEPALossOutput(
            total=total,
            pred=pred_loss,
            sigreg=sigreg_loss,
            quasimetric=q_loss,
            deep_supervision=deep_loss,
            boundary=boundary_loss,
            latent_std_mean=latent_std_mean,
            asymmetry_ratio=asymmetry_ratio,
        )


class GeneralJEPAGeometryAdapter:
    """Advisory adapter bridging `GeneralGraphJEPA` to Tier 2 `LatentGeometryPort`."""

    def __init__(
        self,
        model: GeneralGraphJEPA,
        device: str | torch.device = "cpu",
        model_digest: str | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.model_digest = model_digest or self._compute_weights_digest()

    def _compute_weights_digest(self) -> str:
        hasher = hashlib.sha256()
        hasher.update(
            json.dumps(
                self.model.config.to_dict(), sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        )
        for name, tensor in sorted(self.model.state_dict().items()):
            hasher.update(name.encode("utf-8"))
            hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return hasher.hexdigest()[:16]

    @staticmethod
    def _safe_float(value: float, fallback: float = 0.0) -> float:
        return value if math.isfinite(value) else fallback

    @torch.no_grad()
    def assess_snapshot(
        self,
        snapshot: CyberneticGraphSnapshot,
        next_snapshot: CyberneticGraphSnapshot | None = None,
    ) -> LatentGeometryAssessment:
        """Score a graph transition with per-node surprise attribution."""
        batch = batch_snapshots([snapshot]).to(self.device)
        encoding = self.model.encode(batch)
        cond = self.model.encode_action(batch, encoding)
        z_t = self.model.fuse_latent(encoding)
        z_pred, _ = self.model.predictor.step(z_t, cond)
        node_pred = self.model.predictor.rollout(
            encoding.node_latents, cond.unsqueeze(1), 1
        )[0]

        node_surprises: list[tuple[str, float]] = []
        if next_snapshot is not None:
            next_batch = batch_snapshots([next_snapshot]).to(self.device)
            next_enc = self.model.encode(next_batch)
            z_next = self.model.fuse_latent(next_enc)
            surprise = float(
                torch.linalg.vector_norm(z_pred - z_next, ord=2, dim=-1).item()
            )
            next_index = {
                actor_id: index
                for index, actor_id in enumerate(next_snapshot.actor_ids)
            }
            for index, actor in enumerate(snapshot.actors):
                other = next_index.get(actor.actor_id)
                if other is None:
                    continue
                delta = node_pred[0, index] - next_enc.node_latents[0, other]
                value = float(torch.linalg.vector_norm(delta, ord=2).item())
                node_surprises.append((actor.actor_id, round(value, 6)))
            z_eval = z_next
        else:
            surprise = 0.0
            z_eval = z_pred

        goal_cost = float(
            self.model.temporal_distance(
                z_eval, self.model.healthy_goal_z.unsqueeze(0)
            ).item()
        )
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
            node_surprises=tuple(sorted(node_surprises)),
        )

    @torch.no_grad()
    def encode_graph_and_score(
        self,
        snapshot: CyberneticGraphSnapshot,
        next_snapshot: CyberneticGraphSnapshot | None = None,
    ) -> LatentGeometryAssessment:
        """Graph-facing entry point: identical to :meth:`assess_snapshot`."""
        return self.assess_snapshot(snapshot, next_snapshot)

    @torch.no_grad()
    def encode_and_score(
        self,
        state_vec: CyberneticGraphSnapshot,
        action_vec: OperatorActionToken | None = None,
        next_state_vec: CyberneticGraphSnapshot | None = None,
    ) -> LatentGeometryAssessment:
        """Tier 2 port method: ``state_vec`` is a ``CyberneticGraphSnapshot``."""
        if not isinstance(state_vec, CyberneticGraphSnapshot):
            raise TypeError(
                "GeneralJEPAGeometryAdapter.encode_and_score expects a "
                "CyberneticGraphSnapshot as state_vec"
            )
        snapshot = state_vec
        if action_vec is not None:
            snapshot = replace(snapshot, action=action_vec)
        return self.assess_snapshot(snapshot, next_state_vec)

    @torch.no_grad()
    def score_candidates(
        self,
        state_vec: CyberneticGraphSnapshot,
        candidate_actions: Sequence[OperatorActionToken],
    ) -> tuple[LatentGeometryAssessment, ...]:
        if not isinstance(state_vec, CyberneticGraphSnapshot):
            raise TypeError(
                "GeneralJEPAGeometryAdapter.score_candidates expects a "
                "CyberneticGraphSnapshot as state_vec"
            )
        results: list[LatentGeometryAssessment] = []
        for action in candidate_actions:
            candidate = replace(state_vec, action=action)
            results.append(self.assess_snapshot(candidate))
        return tuple(results)

    def pre_screen_candidates(
        self,
        state_vec: CyberneticGraphSnapshot,
        candidate_actions: Sequence[OperatorActionToken],
        top_k: int = 3,
    ) -> list[tuple[int, LatentGeometryAssessment]]:
        assessments = self.score_candidates(state_vec, candidate_actions)
        ranked = sorted(
            enumerate(assessments),
            key=lambda item: (item[1].directed_goal_cost, item[0]),
        )
        return ranked[: max(1, top_k)]

    @torch.no_grad()
    def calibrate_anchors(
        self,
        healthy_snapshots: Sequence[CyberneticGraphSnapshot],
        crash_snapshots: Sequence[CyberneticGraphSnapshot],
    ) -> tuple[float, float]:
        """Set healthy/crash latent anchors used by the collapse boundary loss."""

        def _mean_global(snapshots: Sequence[CyberneticGraphSnapshot]) -> torch.Tensor:
            batch = batch_snapshots(list(snapshots)).to(self.device)
            return self.model.encode(batch).global_latent.mean(dim=0)

        healthy = _mean_global(healthy_snapshots)
        crash = _mean_global(crash_snapshots)
        self.model.healthy_goal_z.copy_(healthy)
        self.model.crash_anchor_z.copy_(crash)
        d_up = float(
            self.model.temporal_distance(
                crash.unsqueeze(0), healthy.unsqueeze(0)
            ).item()
        )
        d_down = float(
            self.model.temporal_distance(
                healthy.unsqueeze(0), crash.unsqueeze(0)
            ).item()
        )
        return d_up, d_down

    @torch.no_grad()
    def asymmetry_ratio(self) -> float:
        d_up = self.model.temporal_distance(
            self.model.crash_anchor_z.unsqueeze(0),
            self.model.healthy_goal_z.unsqueeze(0),
        )
        d_down = self.model.temporal_distance(
            self.model.healthy_goal_z.unsqueeze(0),
            self.model.crash_anchor_z.unsqueeze(0),
        )
        return float((d_up / d_down.clamp_min(1e-6)).item())

    @torch.no_grad()
    def calibrate_surprise_threshold(
        self,
        snapshots: Sequence[CyberneticGraphSnapshot],
        next_snapshots: Sequence[CyberneticGraphSnapshot],
        quantile: float = 0.95,
    ) -> float:
        if len(snapshots) != len(next_snapshots):
            raise ValueError("snapshots and next_snapshots must align")
        residuals: list[float] = []
        for snapshot, next_snapshot in zip(snapshots, next_snapshots):
            batch = batch_snapshots([snapshot]).to(self.device)
            enc = self.model.encode(batch)
            cond = self.model.encode_action(batch, enc)
            z_pred, _ = self.model.predictor.step(self.model.fuse_latent(enc), cond)
            next_batch = batch_snapshots([next_snapshot]).to(self.device)
            z_next = self.model.fuse_latent(self.model.encode(next_batch))
            residuals.append(
                float(torch.linalg.vector_norm(z_pred - z_next, ord=2, dim=-1).item())
            )
        tensor = torch.tensor(residuals, dtype=torch.float32)
        thresh = float(torch.quantile(tensor, q=float(quantile)).item())
        self.model.surprise_threshold.fill_(thresh)
        return thresh

    def save_checkpoint(self, path: str | Path) -> str:
        path = Path(path)
        self.model_digest = self._compute_weights_digest()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "config": self.model.config.to_dict(),
            "state_dict": {
                k: v.detach().cpu() for k, v in self.model.state_dict().items()
            },
            "model_digest": self.model_digest,
        }
        torch.save(payload, path)
        return self.model_digest

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
    ) -> "GeneralJEPAGeometryAdapter":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
        config = GeneralJEPAConfig.from_dict(ckpt["config"])
        model = GeneralGraphJEPA(config)
        model.load_state_dict(ckpt["state_dict"])
        return cls(model=model, device=device, model_digest=ckpt.get("model_digest"))


GraphJEPAEncoder = GraphEncoder
GeneralGraphPredictor = AdaLNZeroOperatorPredictor

__all__ = [
    "ACTION_KIND_EMBED_DIM",
    "ACTION_KIND_VOCAB",
    "AdaLNZeroBlock",
    "AdaLNZeroOperatorPredictor",
    "EdgeBiasedTransformerLayer",
    "GeneralGraphJEPA",
    "GraphJEPAEncoder",
    "GeneralJEPAGeometryAdapter",
    "GeneralJEPAConfig",
    "GeneralJEPALoss",
    "GeneralJEPALossOutput",
    "GraphEncoder",
    "GraphEncoding",
    "GraphTensorBatch",
    "action_kind_index",
    "batch_snapshots",
]
