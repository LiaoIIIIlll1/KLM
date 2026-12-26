"""KLM3D models for unified text/semantic trajectories and pure 3D physical dynamics."""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import KLM3DBlock, householder_reflect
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
        self.max_pos = 128
        self.pos_syn = nn.Embedding(self.max_pos, config.d_syn) if config.d_syn > 0 else None
        if self.pos_syn is not None:
            nn.init.normal_(self.pos_syn.weight, std=0.02)

        self.out_norm_sem = nn.LayerNorm(config.d_sem)
        self.out_norm_syn = nn.LayerNorm(config.d_syn) if config.d_syn > 0 else nn.Identity()
        self.tau = nn.Parameter(torch.tensor(float(config.init_temperature)))
        # Gravitational basin bias (unigram capture radius) per vocabulary node
        self.vocab_bias = nn.Parameter(torch.zeros(config.vocab_size))

        # Optional 3D projection head for routing into an external Octree3DStarMap
        self.starmap_proj = nn.Linear(config.d_sem, 3)

    def get_coord_table(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (sem_table, syn_table, full_table) for all vocabulary entries."""
        sem = self.emb_sem(self.emb_low.weight)
        syn = self.emb_syn(self.emb_low.weight)
        full = torch.cat([sem, syn], dim=-1)
        return sem, syn, full

    def distance_logits(self, pred_full: torch.Tensor, coord_table: torch.Tensor) -> torch.Tensor:
        """Compute -||pred - E||^2 / (sqrt(D) * tau) + b_v efficiently via matmul."""
        pred_sq = (pred_full ** 2).sum(dim=-1, keepdim=True)            # [B, T, 1]
        table_sq = (coord_table ** 2).sum(dim=-1).view(1, 1, -1)        # [1, 1, V]
        sq_dists = (pred_sq + table_sq - 2.0 * torch.matmul(pred_full, coord_table.T)).clamp_min(0.0)
        scale = math.sqrt(float(coord_table.size(-1)))
        return -sq_dists / (scale * (F.softplus(self.tau) + 1e-4)) + self.vocab_bias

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
        if self.pos_syn is not None:
            pos_ids = torch.arange(T, device=input_ids.device).clamp_max(self.max_pos - 1).unsqueeze(0)
            h_syn = h_syn + self.pos_syn(pos_ids)

        if self.training and coord_noise_std > 0.0:
            p_sem_in = p_sem + torch.randn_like(p_sem) * coord_noise_std
        else:
            p_sem_in = p_sem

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
            if T > 1:
                prev_err = F.pad(p_sem[:, 1:, :] - p_hat_last[:, :-1, :].detach(), (0, 0, 1, 0))
            else:
                prev_err = torch.zeros_like(p_sem_in)

        sem_table, syn_table, _ = self.get_coord_table()
        sem_table_n = self.out_norm_sem(sem_table)
        cur_p_n = self.out_norm_sem(cur_p)
        if self.config.d_syn > 0:
            syn_table_n = self.out_norm_syn(syn_table)
            cur_syn_n = self.out_norm_syn(cur_syn)
            coord_table = torch.cat([sem_table_n, syn_table_n], dim=-1)
            pred_full = torch.cat([cur_p_n, cur_syn_n], dim=-1)
        else:
            coord_table = sem_table_n
            pred_full = cur_p_n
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
            ids = torch.cat([ids, next_id], dim=1)
        return ids


class KLM3DPhysics(nn.Module):
    """Pure 3D physical dynamics engine with unblocked collision gradients & 3D Householder reflection.

    Fixes:
      - Uses Straight-Through boundary projection (or eval-only clamp) so floor/wall penetration
        never zeroes out autograd gradients on collision frames.
      - Neutral gate bias (0.0) prevents chicken-and-egg dead-gate collapse when learning normals.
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

        # 11 features per step: pos(3) + vel(3) + 5 clearances (floor, +x, -x, +y, -y)
        self.in_proj = nn.Linear(11, d_hidden)
        self.shared_block = KLM3DBlock(
            d_sem=d_hidden,
            d_syn=0,
            n_heads=n_heads,
            kernel_size=kernel_size,
            detach_inertia_for_attn=True,
        )

        # Smooth 3D inertia acceleration head (learns continuous forces like gravity)
        self.coarse_acc_head = nn.Linear(d_hidden, 3)

        # Nonlinear 2-layer collision & reflection MLP:
        # Input: cur_v (d_hidden) + coarse_clearances (5) + penetrations ReLU(-c) (5) + v_coarse_3d (3)
        phys_in = d_hidden + 13
        phys_mid = 24
        self.phys_mlp = nn.Sequential(
            nn.Linear(phys_in, phys_mid),
            nn.SiLU(),
            nn.Linear(phys_mid, phys_mid),
            nn.SiLU(),
        )
        self.phys_gate_head = nn.Linear(phys_mid, 1)
        self.phys_normal_head = nn.Linear(phys_mid, 3)
        self.phys_restitution_head = nn.Linear(phys_mid, 1)
        self.phys_delta_head = nn.Linear(phys_mid, 3)
        self.alpha_phys = nn.Parameter(torch.zeros(1))

        # Neutral gate init (0.0 -> g=0.5) so normal_head gets immediate gradient on bounce frames
        nn.init.constant_(self.phys_gate_head.bias, 0.0)
        nn.init.constant_(self.phys_restitution_head.bias, 2.2)

    def _boundary_clearances(self, pos: torch.Tensor) -> torch.Tensor:
        """Compute signed clearances to all 5 boundaries: (floor_z, +x, -x, +y, -y)."""
        z_floor = self.floor_z if self.floor_z is not None else 0.0
        d_floor = pos[..., 2:3] - z_floor
        if self.box_xy is not None:
            d_xpos = self.box_xy - pos[..., 0:1]
            d_xneg = pos[..., 0:1] + self.box_xy
            d_ypos = self.box_xy - pos[..., 1:2]
            d_yneg = pos[..., 1:2] + self.box_xy
        else:
            zeros = torch.zeros_like(d_floor)
            d_xpos, d_xneg, d_ypos, d_yneg = zeros, zeros, zeros, zeros
        return torch.cat([d_floor, d_xpos, d_xneg, d_ypos, d_yneg], dim=-1)

    def _build_features(self, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
        """Build 11-dim physical state feature: (pos, vel, 5 boundary clearances)."""
        clearances = self._boundary_clearances(pos)
        return torch.cat([pos, vel, clearances], dim=-1)

    def _project_bounds(self, pos: torch.Tensor) -> torch.Tensor:
        """Hard symplectic boundary projection (eval only; never zeroes training gradients)."""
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
        obs_vel = causal_diff(pos_in)

        feats = self._build_features(pos_in, obs_vel)
        p_lat = self.in_proj(feats)
        v_lat = causal_diff(p_lat)

        causal_mask = make_causal_mask(T, pos_seq.device)
        empty_syn = torch.empty(B, T, 0, device=pos_seq.device, dtype=pos_seq.dtype)
        prev_err = torch.zeros_like(p_lat)

        cur_p, cur_v = p_lat, v_lat
        p_hat_last = p_lat
        last_v_hat = v_lat

        for _ in range(self.n_loops):
            cur_p, cur_v, _, p_hat_last, aux = self.shared_block(
                cur_p, cur_v, empty_syn, prev_err, causal_mask
            )
            last_v_hat = aux["v_hat"]
            if T > 1:
                prev_err = F.pad(p_lat[:, 1:, :] - p_hat_last[:, :-1, :].detach(), (0, 0, 1, 0))
            else:
                prev_err = torch.zeros_like(p_lat)

        # Step 1: Smooth 3D inertia prediction (gravity / continuous acceleration)
        a_coarse_3d = self.coarse_acc_head(last_v_hat)
        v_coarse_3d = obs_vel + a_coarse_3d
        pos_coarse = pos_in + v_coarse_3d

        # Step 2: Nonlinear 5-surface penetration detection + direct 3D Householder reflection
        coarse_clearances = self._boundary_clearances(pos_coarse.detach())
        penetrations = F.relu(-coarse_clearances)  # 0 in free-fall, >0 on impact surface
        phys_ctx = torch.cat([cur_v, coarse_clearances, penetrations, v_coarse_3d.detach()], dim=-1)
        phys_h = self.phys_mlp(phys_ctx)

        g_phys = torch.sigmoid(self.phys_gate_head(phys_h))           # [B, T, 1]
        n_phys = self.phys_normal_head(phys_h)                        # [B, T, 3]
        r_phys = torch.sigmoid(self.phys_restitution_head(phys_h))    # [B, T, 1]
        delta_phys = self.phys_delta_head(phys_h)                     # [B, T, 3]

        v_ref_3d = r_phys * householder_reflect(v_coarse_3d, n_phys)
        v_final_3d = (1.0 - g_phys) * v_coarse_3d + g_phys * v_ref_3d + self.alpha_phys * delta_phys

        # Step 3: Symplectic position update
        # Only hard-clamp during eval/rollout; during training leave unclamped so z < 0 keeps full gradient!
        pos_raw = pos_in + v_final_3d
        pos_pred = pos_raw if self.training else self._project_bounds(pos_raw)

        return {
            "pos_pred": pos_pred,
            "pos_coarse": pos_coarse,
            "vel_pred": v_final_3d,
            "reflection_gate": g_phys,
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