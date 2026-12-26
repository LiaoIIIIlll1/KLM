"""Core KLM3DBlock: Nonlinear InertiaNet + Error-Correction Attention + Householder Reflection + Symplectic Integrator."""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def householder_reflect(v: torch.Tensor, normal: torch.Tensor) -> torch.Tensor:
    """Reflect velocity vector v across the hyperplane defined by unit normal.

    Mathematically preserves ||v||_2 exactly: v_ref = v - 2 (v . n) n.
    """
    n = F.normalize(normal, dim=-1, eps=1e-6)
    dot = (v * n).sum(dim=-1, keepdim=True)
    return v - 2.0 * dot * n


class KLM3DBlock(nn.Module):
    """Single Trajectory-Correction Block with 3D orthogonal decoupling.

    Pipeline per step (100% causal-parallel during training):
      1. Nonlinear InertiaNet: causal depthwise conv + SiLU extrapolates coarse velocity & position.
      2. Error-Correction Attention: queries history anchors & known past errors using coarse state.
      3. Nonlinear Kinematic Adapter + Householder Reflection Impulse: crisp velocity rebound + smooth drift fix.
      4. Symplectic Update: velocity updated first, then position advances via new velocity.
    """

    def __init__(
        self,
        d_sem: int,
        d_syn: int,
        n_heads: int,
        kernel_size: int = 3,
        dropout: float = 0.0,
        detach_inertia_for_attn: bool = True,
    ) -> None:
        super().__init__()
        self.d_sem = d_sem
        self.d_syn = d_syn
        self.d_total = d_sem + d_syn
        self.pad = kernel_size - 1
        self.detach_inertia_for_attn = detach_inertia_for_attn

        if self.d_total % n_heads != 0:
            raise ValueError(
                f"d_sem + d_syn ({self.d_total}) must be divisible by n_heads ({n_heads})."
            )

        # 1. Lightweight Nonlinear Inertia Predictor (replaces heavy 8*d^2 FFN)
        self.inertia_conv = nn.Conv1d(
            d_sem, d_sem, kernel_size=kernel_size, groups=d_sem
        )
        self.inertia_proj = nn.Linear(d_sem, d_sem)

        # 2. Error-Correction Attention (Query = coarse prediction, Value = [history, past_error])
        self.norm_q = nn.LayerNorm(self.d_total)
        self.norm_kv = nn.LayerNorm(self.d_total)
        self.err_proj = nn.Linear(self.d_total + d_sem, self.d_total)
        self.error_attn = nn.MultiheadAttention(
            embed_dim=self.d_total,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        # 3. Compact Nonlinear Kinematic Adapter feeding Reflection & Smooth Correction Heads
        d_mid = max(16, (3 * self.d_total) // 4)
        self.corr_mlp = nn.Sequential(
            nn.LayerNorm(self.d_total),
            nn.Linear(self.d_total, d_mid),
            nn.SiLU(),
        )
        self.gate_head = nn.Linear(d_mid, 1)
        self.normal_head = nn.Linear(d_mid, d_sem)
        self.delta_head = nn.Linear(d_mid, d_sem)
        self.syn_head = nn.Linear(d_mid, d_syn) if d_syn > 0 else None

        # Non-zero init so semantic axis receives immediate nonlinear correction alongside syntax axis
        self.alpha = nn.Parameter(torch.full((1,), 0.2))
        # Initialize reflection gate bias negative so collisions/turns fire sparsely at start
        nn.init.constant_(self.gate_head.bias, -2.0)

    def forward(
        self,
        p_sem: torch.Tensor,
        v_sem: torch.Tensor,
        h_syn: torch.Tensor,
        prev_err: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Run one parallel trajectory-correction round.

        Args:
            p_sem: [B, T, d_sem] main semantic or 3D spatial coordinates.
            v_sem: [B, T, d_sem] current local velocities.
            h_syn: [B, T, d_syn] orthogonal syntax/context channel (can have d_syn=0).
            prev_err: [B, T, d_sem] known historical error p_t - p_hat_t (strictly causal).
            causal_mask: [T, T] bool upper-triangular mask (True = masked out).
        """
        # Step A: Lightweight causal nonlinear inertia extrapolation on main trajectory
        v_in = F.pad(v_sem.transpose(1, 2), (self.pad, 0))
        a_inertia = self.inertia_proj(F.silu(self.inertia_conv(v_in).transpose(1, 2)))
        v_hat = v_sem + a_inertia
        p_hat = p_sem + v_hat

        # Step B: Error-Correction Attention
        p_for_q = p_hat.detach() if self.detach_inertia_for_attn else p_hat
        if self.d_syn > 0:
            q_state = torch.cat([p_for_q, h_syn], dim=-1)
            k_state = torch.cat([p_sem, h_syn], dim=-1)
        else:
            q_state = p_for_q
            k_state = p_sem

        v_state = self.err_proj(torch.cat([k_state, prev_err], dim=-1))

        corr_feat, _ = self.error_attn(
            self.norm_q(q_state),
            self.norm_kv(k_state),
            v_state,
            attn_mask=causal_mask,
            need_weights=False,
        )

        # Step C: Nonlinear Kinematic Adapter + Householder Reflection Impulse + continuous drift fix
        corr_h = self.corr_mlp(corr_feat)
        g_t = torch.sigmoid(self.gate_head(corr_h))  # [B, T, 1]
        n_t = self.normal_head(corr_h)               # [B, T, d_sem]
        v_ref = householder_reflect(v_hat, n_t)
        delta_v = self.delta_head(corr_h)

        v_next = (1.0 - g_t) * v_hat + g_t * v_ref + self.alpha * delta_v

        # Step D: Symplectic Integrator (position advances using updated velocity)
        p_next = p_sem + v_next

        if self.syn_head is not None:
            h_syn_next = h_syn + self.syn_head(corr_h)
        else:
            h_syn_next = h_syn

        aux = {
            "reflection_gate": g_t,
            "v_hat": v_hat,
            "v_ref": v_ref,
        }
        return p_next, v_next, h_syn_next, p_hat, aux