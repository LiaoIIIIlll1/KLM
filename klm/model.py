"""KLM3D models for unified text/semantic trajectories and pure 3D physical dynamics."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import KLM3DBlock
from .config import KLMConfig


def make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Upper-triangular boolean mask where True indicates masked (future) positions."""
    return torch.triu(
        torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1
    )


def causal_diff(x: torch.Tensor) -> torch.Tensor:
    """Compute out-of-place first-order causal finite difference along dim=1."""
    if x.size(1) <= 1:
        return torch.zeros_like(x)
    return F.pad(x[:, 1:, :] - x[:, :-1, :], (0, 0, 1, 0))


class MinimalKLM3D(nn.Module):
    """Kinematic Language Model with 3D orthogonal decoupling, looped refinement, and manifold snapping."""

    def __init__(self, config: KLMConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config

        # Low-rank factorized coordinate table split into orthogonal semantic + syntax axes
        self.emb_low = nn.Embedding(config.vocab_size, config.rank)
        self.emb_sem = nn.Linear(config.rank, config.d_sem, bias=False)
        self.emb_syn = nn.Linear(config.rank, config.d_syn, bias=False)

        # Shared looped KLM3DBlock for minimal parameter footprint
        self.shared_block = KLM3DBlock(
            d_sem=config.d_sem,
            d_syn=config.d_syn,
            n_heads=config.n_heads,
            kernel_size=config.kernel_size,
            dropout=config.dropout,
            detach_inertia_for_attn=config.detach_inertia_for_attn,
        )
        self.tau = nn.Parameter(torch.tensor(float(config.init_temperature)))

        # Optional 3D projection head for routing into an external Octree3DStarMap
        self.starmap_proj = nn.Linear(config.d_sem, 3)

    def get_coord_table(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (sem_table, syn_table, full_table) for all vocabulary entries."""
        sem = self.emb_sem(self.emb_low.weight)
        syn = self.emb_syn(self.emb_low.weight)
        full = torch.cat([sem, syn], dim=-1)
        return sem, syn, full

    def distance_logits(self, pred_full: torch.Tensor, coord_table: torch.Tensor) -> torch.Tensor:
        """Compute -||pred - E||^2 / tau efficiently via matmul without expanding [B, V, D]."""
        pred_sq = (pred_full ** 2).sum(dim=-1, keepdim=True)            # [B, T, 1]
        table_sq = (coord_table ** 2).sum(dim=-1).view(1, 1, -1)        # [1, 1, V]
        sq_dists = (pred_sq + table_sq - 2.0 * torch.matmul(pred_full, coord_table.T)).clamp_min(0.0)
        return -sq_dists / (F.softplus(self.tau) + 1e-4)

    def forward(
        self,
        input_ids: torch.Tensor,
        coord_noise_std: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass returning logits, coarse inertia predictions, and diagnostic tensors."""
        B, T = input_ids.shape
        low = self.emb_low(input_ids)
        p_sem = self.emb_sem(low)  # [B, T, d_sem]
        h_syn = self.emb_syn(low)  # [B, T, d_syn]

        if self.training and coord_noise_std > 0.0:
            p_sem_in = p_sem + torch.randn_like(p_sem) * coord_noise_std
        else:
            p_sem_in = p_sem

        # Out-of-place parallel initial velocity via first-order finite difference
        v_sem = causal_diff(p_sem_in)

        causal_mask = make_causal_mask(T, input_ids.device)
        prev_err = torch.zeros_like(p_sem_in)

        cur_p, cur_v, cur_syn = p_sem_in, v_sem, h_syn
        p_hat_last = p_sem_in
        last_gate = None

        for _ in range(self.config.n_loops):
            cur_p, cur_v, cur_syn, p_hat_last, aux = self.shared_block(
                cur_p, cur_v, cur_syn, prev_err, causal_mask
            )
            last_gate = aux["reflection_gate"]
            # Strictly causal historical error (out-of-place for autograd safety)
            if T > 1:
                prev_err = F.pad(p_sem[:, 1:, :] - p_hat_last[:, :-1, :].detach(), (0, 0, 1, 0))
            else:
                prev_err = torch.zeros_like(p_sem_in)

        _, _, coord_table = self.get_coord_table()
        pred_full = torch.cat([cur_p, cur_syn], dim=-1)
        logits = self.distance_logits(pred_full, coord_table)

        return {
            "logits": logits,
            "p_pred": cur_p,
            "p_hat": p_hat_last,
            "p_sem": p_sem,
            "h_syn": cur_syn,
            "reflection_gate": last_gate,
            "starmap_coord_3d": self.starmap_proj(cur_p),
        }

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        snap_manifold: bool = True,
    ) -> torch.Tensor:
        """Autoregressive generation with per-step manifold snapping (error zeroing)."""
        self.eval()
        ids = prompt_ids.clone()
        for _ in range(max_new_tokens):
            out = self.forward(ids)
            next_logits = out["logits"][:, -1, :]
            if snap_manifold and temperature <= 0.0:
                next_id = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / max(temperature, 1e-5), dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            # Appending the snapped discrete token ID re-anchors the next step onto the exact manifold
            ids = torch.cat([ids, next_id], dim=1)
        return ids


class KLM3DPhysics(nn.Module):
    """Pure 3D physical dynamics engine using KLM3DBlock + symplectic boundary projection.

    Designed for Stage 1 MVP: 3D free-fall, gravity, floor/wall elastic collisions,
    and long-horizon autoregressive rollouts with minimal parameters.
    """

    def __init__(
        self,
        d_hidden: int = 16,
        n_heads: int = 4,
        n_loops: int = 2,
        kernel_size: int = 3,
        floor_z: Optional[float] = 0.0,
        box_xy: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.d_hidden = d_hidden
        self.n_loops = n_loops
        self.floor_z = floor_z
        self.box_xy = box_xy

        # Input features per step: (x, y, z) + (dist_floor, dist_x_pos, dist_x_neg) -> 6 dims
        self.in_proj = nn.Linear(6, d_hidden)
        self.shared_block = KLM3DBlock(
            d_sem=d_hidden,
            d_syn=0,
            n_heads=n_heads,
            kernel_size=kernel_size,
            detach_inertia_for_attn=True,
        )
        # Decode latent velocity directly to 3D displacement (dx, dy, dz) for symplectic update
        self.vel_out = nn.Linear(d_hidden, 3)
        self.coarse_vel_out = nn.Linear(d_hidden, 3)

    def _build_features(self, pos: torch.Tensor) -> torch.Tensor:
        """Augment 3D position [B, T, 3] with relative boundary distances."""
        z_floor = self.floor_z if self.floor_z is not None else 0.0
        d_floor = pos[..., 2:3] - z_floor
        if self.box_xy is not None:
            d_xpos = self.box_xy - pos[..., 0:1]
            d_xneg = pos[..., 0:1] + self.box_xy
        else:
            d_xpos = torch.zeros_like(d_floor)
            d_xneg = torch.zeros_like(d_floor)
        return torch.cat([pos, d_floor, d_xpos, d_xneg], dim=-1)

    def _project_bounds(self, pos: torch.Tensor) -> torch.Tensor:
        """Hard symplectic boundary projection (100% out-of-place for PyTorch autograd)."""
        x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
        if self.box_xy is not None:
            x = x.clamp(-self.box_xy, self.box_xy)
            y = y.clamp(-self.box_xy, self.box_xy)
        if self.floor_z is not None:
            z = z.clamp_min(self.floor_z)
        return torch.stack([x, y, z], dim=-1)

    def forward(
        self,
        pos_seq: torch.Tensor,
        noise_std: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Predict next-step 3D positions for every step in pos_seq [B, T, 3]."""
        B, T, _ = pos_seq.shape
        pos_in = pos_seq + torch.randn_like(pos_seq) * noise_std if (self.training and noise_std > 0.0) else pos_seq

        feats = self._build_features(pos_in)
        p_lat = self.in_proj(feats)
        v_lat = causal_diff(p_lat)

        causal_mask = make_causal_mask(T, pos_seq.device)
        empty_syn = torch.empty(B, T, 0, device=pos_seq.device, dtype=pos_seq.dtype)
        prev_err = torch.zeros_like(p_lat)

        cur_p, cur_v = p_lat, v_lat
        p_hat_last = p_lat
        last_v_hat = v_lat
        last_gate = None

        for _ in range(self.n_loops):
            cur_p, cur_v, _, p_hat_last, aux = self.shared_block(
                cur_p, cur_v, empty_syn, prev_err, causal_mask
            )
            last_v_hat = aux["v_hat"]
            last_gate = aux["reflection_gate"]
            if T > 1:
                prev_err = F.pad(p_lat[:, 1:, :] - p_hat_last[:, :-1, :].detach(), (0, 0, 1, 0))
            else:
                prev_err = torch.zeros_like(p_lat)

        # Symplectic coordinate update in physical 3D space (100% out-of-place)
        obs_vel = causal_diff(pos_in)

        v_coarse_3d = obs_vel + self.coarse_vel_out(last_v_hat)
        pos_coarse = pos_in + v_coarse_3d

        v_final_3d = obs_vel + self.vel_out(cur_v)
        pos_pred = self._project_bounds(pos_in + v_final_3d)

        return {
            "pos_pred": pos_pred,
            "pos_coarse": pos_coarse,
            "vel_pred": v_final_3d,
            "reflection_gate": last_gate,
        }

    @torch.no_grad()
    def rollout(self, init_pos: torch.Tensor, steps: int, max_context: int = 32) -> torch.Tensor:
        """Autoregressive 3D trajectory rollout starting from init_pos [B, T0, 3]."""
        self.eval()
        traj = init_pos.clone()
        for _ in range(steps):
            ctx = traj[:, -max_context:, :]
            out = self.forward(ctx)
            next_p = out["pos_pred"][:, -1:, :]
            traj = torch.cat([traj, next_p], dim=1)
        return traj