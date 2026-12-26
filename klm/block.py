"""Core KLM3DBlock v3: Substep Symplectic Integration + Intra-Block Causal Error + Householder Reflection."""

from typing import Dict, Optional, Tuple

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


def inelastic_householder_reflect(
    v: torch.Tensor,
    normal: torch.Tensor,
    restitution: torch.Tensor,
) -> torch.Tensor:
    """Generalized Newtonian Householder reflection with normal restitution r in [0, 1].

    Preserves tangential velocity exactly while reversing the normal component by -r:
      v_ref = v - (1 + r) (v . n) n.
    Reduces identically to exact norm-preserving Householder reflection when r = 1.
    """
    n = F.normalize(normal, dim=-1, eps=1e-6)
    dot = (v * n).sum(dim=-1, keepdim=True)
    return v - (1.0 + restitution) * dot * n


class KLM3DBlock(nn.Module):
    """Single Trajectory-Correction Block with 3D orthogonal decoupling (v3).

    Architectural upgrades over v2:
      1. Substep symplectic scaling (dt = 1 / n_loops) prevents multi-loop velocity overshoot.
      2. Strictly causal intra-block inertia error e_t = p_obs[t] - p_hat[t-1] is available
         from Loop 1 (zero future leakage).
      3. Residual fusion (q_state + corr_feat) feeds the kinematic adapter so gate, normal,
         and drift correction see both the current landing state and retrieved context.
      4. Optional learnable per-dimension velocity damping (use_vel_decay) smoothly adapts
         between lossless physics and dissipative semantic trajectories.
      5. Fused output projection head minimizes Python/kernel dispatch overhead.
    """

    def __init__(
        self,
        d_sem: int,
        d_syn: int,
        n_heads: int,
        kernel_size: int = 3,
        dropout: float = 0.0,
        detach_inertia_for_attn: bool = True,
        use_vel_decay: bool = True,
    ) -> None:
        super().__init__()
        self.d_sem = d_sem
        self.d_syn = d_syn
        self.d_total = d_sem + d_syn
        self.pad = kernel_size - 1
        self.detach_inertia_for_attn = detach_inertia_for_attn
        self.use_vel_decay = use_vel_decay

        if self.d_total % n_heads != 0:
            raise ValueError(
                f"d_sem + d_syn ({self.d_total}) must be divisible by n_heads ({n_heads})."
            )

        # 1. Lightweight Nonlinear Inertia Predictor (replaces heavy 8*d^2 FFN)
        self.inertia_conv = nn.Conv1d(
            d_sem, d_sem, kernel_size=kernel_size, groups=d_sem
        )
        self.inertia_proj = nn.Linear(d_sem, d_sem)
        if use_vel_decay:
            # Initialize decay around sigmoid(1.0) ≈ 0.73 to preserve smooth momentum
            self.vel_decay_logit = nn.Parameter(torch.ones(d_sem))
        else:
            self.register_parameter("vel_decay_logit", None)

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

        # 3. Compact Nonlinear Kinematic Adapter + Fused Reflection/Correction Heads
        d_mid = max(16, (3 * self.d_total) // 4)
        self.corr_mlp = nn.Sequential(
            nn.LayerNorm(self.d_total),
            nn.Linear(self.d_total, d_mid),
            nn.SiLU(),
        )
        out_dim = 1 + 2 * d_sem + d_syn
        self.out_heads = nn.Linear(d_mid, out_dim)
        # Initialize reflection gate bias negative so collisions/turns fire sparsely at start
        nn.init.constant_(self.out_heads.bias[0], -2.0)

        # Per-dimension learnable drift correction gain
        self.alpha = nn.Parameter(torch.full((d_sem,), 0.2))

    def forward(
        self,
        p_sem: torch.Tensor,
        v_sem: torch.Tensor,
        h_syn: torch.Tensor,
        prev_err: Optional[torch.Tensor],
        causal_mask: torch.Tensor,
        dt: float = 1.0,
        p_obs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Run one parallel trajectory-correction substep.

        Args:
            p_sem: [B, T, d_sem] current main semantic or 3D latent coordinates.
            v_sem: [B, T, d_sem] current local velocities.
            h_syn: [B, T, d_syn] orthogonal syntax/context channel (can have d_syn=0).
            prev_err: Optional [B, T, d_sem] historical error. If None, computed strictly
                causally inside the block as e_t = p_obs[t] - p_hat[t-1] (e_0 = 0).
            causal_mask: [T, T] bool upper-triangular mask (True = masked out).
            dt: Substep integration size (typically 1.0 / n_loops).
            p_obs: Optional [B, T, d_sem] ground-truth observed coordinates at input layer
                used for intra-block causal error computation. Defaults to p_sem.
        """
        T = p_sem.size(1)

        # Step A: Lightweight causal nonlinear inertia extrapolation on main trajectory
        v_in = F.pad(v_sem.transpose(1, 2), (self.pad, 0))
        a_inertia = self.inertia_proj(F.silu(self.inertia_conv(v_in).transpose(1, 2)))
        if self.vel_decay_logit is not None:
            decay = torch.sigmoid(self.vel_decay_logit)
            v_hat = decay * v_sem + dt * a_inertia
        else:
            v_hat = v_sem + dt * a_inertia
        p_hat = p_sem + dt * v_hat

        # Strictly causal historical inertia error available on Loop 1
        if prev_err is None:
            ref_obs = p_obs if p_obs is not None else p_sem
            if T > 1:
                prev_err = F.pad(ref_obs[:, 1:, :] - p_hat[:, :-1, :].detach(), (0, 0, 1, 0))
            else:
                prev_err = torch.zeros_like(p_sem)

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

        # Step C: Residual-fused Nonlinear Kinematic Adapter + Householder Reflection Impulse
        corr_h = self.corr_mlp(q_state + corr_feat)
        packed = self.out_heads(corr_h)

        g_t = torch.sigmoid(packed[..., :1])
        n_t = packed[..., 1 : 1 + self.d_sem]
        delta_v = packed[..., 1 + self.d_sem : 1 + 2 * self.d_sem]
        syn_upd = packed[..., 1 + 2 * self.d_sem :]

        v_ref = householder_reflect(v_hat, n_t)
        v_next = (1.0 - g_t) * v_hat + g_t * v_ref + self.alpha * delta_v

        # Step D: Substep Symplectic Integrator (position advances using updated velocity)
        p_next = p_sem + dt * v_next

        if self.d_syn > 0:
            h_syn_next = h_syn + syn_upd
        else:
            h_syn_next = h_syn

        aux = {
            "reflection_gate": g_t,
            "v_hat": v_hat,
            "v_ref": v_ref,
        }
        return p_next, v_next, h_syn_next, p_hat, aux
