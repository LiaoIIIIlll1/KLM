"""Core KLM3DBlock v4: CausalSDPA + Incremental KV/Conv Cache + Causal Surprise Gate + Symplectic Substepping."""

from dataclasses import dataclass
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


@dataclass
class KLMBlockCache:
    """Per-loop incremental inference state for exact O(1)-step KLM3DBlock decoding."""

    conv_v_hist: torch.Tensor                       # [B, pad, d_sem]
    prev_p_hat: torch.Tensor                        # [B, 1, d_sem]
    kv: Tuple[torch.Tensor, torch.Tensor]           # ([B, H, T_past, Dh], [B, H, T_past, Dh])


class CausalSDPA(nn.Module):
    """Lightweight multi-head attention using native PyTorch SDPA (FlashAttention / fused CPU) + KV-cache."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads}).")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        max_cache_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T_q, D = q.shape
        T_k = k.size(1)

        qh = self.q_proj(q).view(B, T_q, self.num_heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(k).view(B, T_k, self.num_heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(v).view(B, T_k, self.num_heads, self.head_dim).transpose(1, 2)

        drop_p = self.dropout if self.training else 0.0

        if past_kv is None:
            out = F.scaled_dot_product_attention(qh, kh, vh, dropout_p=drop_p, is_causal=True)
            k_all, v_all = kh, vh
        else:
            past_k, past_v = past_kv
            k_all = torch.cat([past_k, kh], dim=2)
            v_all = torch.cat([past_v, vh], dim=2)
            if max_cache_len is not None and k_all.size(2) > max_cache_len:
                k_all = k_all[:, :, -max_cache_len:, :]
                v_all = v_all[:, :, -max_cache_len:, :]

            if T_q == 1:
                out = F.scaled_dot_product_attention(qh, k_all, v_all, dropout_p=drop_p, is_causal=False)
            else:
                total_k = k_all.size(2)
                past_len = total_k - T_q
                q_pos = torch.arange(past_len, total_k, device=q.device).unsqueeze(1)
                k_pos = torch.arange(total_k, device=q.device).unsqueeze(0)
                attn_mask = k_pos <= q_pos  # True = attend (PyTorch SDPA bool mask convention)
                out = F.scaled_dot_product_attention(qh, k_all, v_all, attn_mask=attn_mask, dropout_p=drop_p)

        out = out.transpose(1, 2).contiguous().view(B, T_q, D)
        return self.out_proj(out), (k_all, v_all)


class KLM3DBlock(nn.Module):
    """Single Trajectory-Correction Block with 3D orthogonal decoupling (v4).

    Upgrades in v4:
      1. Native CausalSDPA (zero O(T^2) mask allocation, FlashAttention-2 / fused SDPA ready).
      2. Exact incremental KV-cache + Conv-window state cache for O(1)-step generation & rollout.
      3. Strictly causal current-step surprise pathway (2 scalar params) driving event-aware
         semantic turn reflection gating: s_t = 1 - cos(p_obs[t], p_hat[t-1]).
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
        use_surprise_gate: bool = True,
    ) -> None:
        super().__init__()
        self.d_sem = d_sem
        self.d_syn = d_syn
        self.d_total = d_sem + d_syn
        self.pad = kernel_size - 1
        self.detach_inertia_for_attn = detach_inertia_for_attn
        self.use_vel_decay = use_vel_decay
        self.use_surprise_gate = use_surprise_gate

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
            self.vel_decay_logit = nn.Parameter(torch.ones(d_sem))
        else:
            self.register_parameter("vel_decay_logit", None)

        # 2. Error-Correction Attention via native CausalSDPA + KV-cache support
        self.norm_q = nn.LayerNorm(self.d_total)
        self.norm_kv = nn.LayerNorm(self.d_total)
        self.err_proj = nn.Linear(self.d_total + d_sem, self.d_total)
        self.error_attn = CausalSDPA(
            embed_dim=self.d_total,
            num_heads=n_heads,
            dropout=dropout,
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
        nn.init.constant_(self.out_heads.bias[0], -2.0)

        # 2-parameter strictly causal surprise-to-gate shortcut for semantic turn selectivity
        if use_surprise_gate:
            self.surprise_gate_gain = nn.Parameter(torch.tensor(1.5))
            self.surprise_threshold = nn.Parameter(torch.tensor(0.25))
        else:
            self.register_parameter("surprise_gate_gain", None)
            self.register_parameter("surprise_threshold", None)

        self.alpha = nn.Parameter(torch.full((d_sem,), 0.2))

    def forward(
        self,
        p_sem: torch.Tensor,
        v_sem: torch.Tensor,
        h_syn: torch.Tensor,
        prev_err: Optional[torch.Tensor] = None,
        causal_mask: Optional[torch.Tensor] = None,
        dt: float = 1.0,
        p_obs: Optional[torch.Tensor] = None,
        cache: Optional[KLMBlockCache] = None,
        return_cache: bool = False,
        max_cache_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, object]]:
        """Run one parallel or incremental trajectory-correction substep.

        Args:
            p_sem: [B, T, d_sem] current main semantic or 3D latent coordinates.
            v_sem: [B, T, d_sem] current local velocities.
            h_syn: [B, T, d_syn] orthogonal syntax/context channel (can have d_syn=0).
            prev_err: Optional [B, T, d_sem] historical error. If None, computed strictly
                causally inside the block as e_t = p_obs[t] - p_hat[t-1] (e_0 = 0).
            causal_mask: Kept for backward API compatibility (CausalSDPA handles causality natively).
            dt: Substep integration size (typically 1.0 / n_loops).
            p_obs: Optional [B, T, d_sem] observed input coordinates for causal error calculation.
            cache: Optional KLMBlockCache from previous step for O(1)-step incremental decoding.
            return_cache: If True, returns updated KLMBlockCache in aux["cache"].
            max_cache_len: Optional sliding window limit for KV-cache length.
        """
        _ = causal_mask
        B, T, _ = p_sem.shape

        # Step A: Lightweight causal nonlinear inertia extrapolation (with exact conv-state cache)
        if self.pad > 0:
            if cache is not None:
                v_cat = torch.cat([cache.conv_v_hist, v_sem], dim=1)  # [B, pad + T, d_sem]
            else:
                v_cat = F.pad(v_sem, (0, 0, self.pad, 0))
            v_in = v_cat.transpose(1, 2)
            next_conv_hist = v_cat[:, -self.pad :, :].detach()
        else:
            v_in = v_sem.transpose(1, 2)
            next_conv_hist = v_sem[:, :0, :].detach()

        a_inertia = self.inertia_proj(F.silu(self.inertia_conv(v_in).transpose(1, 2)))
        if self.vel_decay_logit is not None:
            decay = torch.sigmoid(self.vel_decay_logit)
            v_hat = decay * v_sem + dt * a_inertia
        else:
            v_hat = v_sem + dt * a_inertia
        p_hat = p_sem + dt * v_hat

        # Strictly causal past inertia error e_t = p_obs[t] - p_hat[t-1] & cosine surprise
        ref_obs = p_obs if p_obs is not None else p_sem
        if cache is not None:
            p_hat_prev_all = torch.cat([cache.prev_p_hat, p_hat[:, :-1, :].detach()], dim=1)
            if prev_err is None:
                prev_err = ref_obs - p_hat_prev_all
            if self.surprise_gate_gain is not None:
                obs_n = F.normalize(ref_obs.detach(), dim=-1, eps=1e-6)
                hat_n = F.normalize(p_hat_prev_all, dim=-1, eps=1e-6)
                surprise = 1.0 - (obs_n * hat_n).sum(dim=-1, keepdim=True)
            else:
                surprise = None
        else:
            if prev_err is None:
                if T > 1:
                    prev_err = F.pad(ref_obs[:, 1:, :] - p_hat[:, :-1, :].detach(), (0, 0, 1, 0))
                else:
                    prev_err = torch.zeros_like(p_sem)
            if self.surprise_gate_gain is not None:
                if T > 1:
                    obs_n = F.normalize(ref_obs[:, 1:, :].detach(), dim=-1, eps=1e-6)
                    hat_n = F.normalize(p_hat[:, :-1, :].detach(), dim=-1, eps=1e-6)
                    surprise = F.pad(1.0 - (obs_n * hat_n).sum(dim=-1, keepdim=True), (0, 0, 1, 0))
                else:
                    surprise = torch.zeros(B, T, 1, device=p_sem.device, dtype=p_sem.dtype)
            else:
                surprise = None

        # Step B: Error-Correction Attention (native CausalSDPA + optional KV-cache)
        p_for_q = p_hat.detach() if self.detach_inertia_for_attn else p_hat
        if self.d_syn > 0:
            q_state = torch.cat([p_for_q, h_syn], dim=-1)
            k_state = torch.cat([p_sem, h_syn], dim=-1)
        else:
            q_state = p_for_q
            k_state = p_sem

        v_state = self.err_proj(torch.cat([k_state, prev_err], dim=-1))
        past_kv = cache.kv if cache is not None else None
        corr_feat, new_kv = self.error_attn(
            self.norm_q(q_state),
            self.norm_kv(k_state),
            v_state,
            past_kv=past_kv,
            max_cache_len=max_cache_len,
        )

        # Step C: Residual-fused Nonlinear Kinematic Adapter + Surprise-Aware Householder Reflection
        corr_h = self.corr_mlp(q_state + corr_feat)
        packed = self.out_heads(corr_h)

        g_logit = packed[..., :1]
        if self.surprise_gate_gain is not None and surprise is not None and self.surprise_threshold is not None:
            g_logit = g_logit + self.surprise_gate_gain * (surprise - self.surprise_threshold)
        g_t = torch.sigmoid(g_logit)

        n_t = packed[..., 1 : 1 + self.d_sem]
        delta_v = packed[..., 1 + self.d_sem : 1 + 2 * self.d_sem]
        syn_upd = packed[..., 1 + 2 * self.d_sem :]

        v_ref = householder_reflect(v_hat, n_t)
        v_next = (1.0 - g_t) * v_hat + g_t * v_ref + self.alpha * delta_v

        # Step D: Substep Symplectic Integrator (position advances using updated velocity)
        p_next = p_sem + dt * v_next
        h_syn_next = h_syn + syn_upd if self.d_syn > 0 else h_syn

        aux: Dict[str, object] = {
            "reflection_gate": g_t,
            "v_hat": v_hat,
            "v_ref": v_ref,
        }
        if return_cache:
            aux["cache"] = KLMBlockCache(
                conv_v_hist=next_conv_hist,
                prev_p_hat=p_hat[:, -1:, :].detach(),
                kv=(new_kv[0].detach(), new_kv[1].detach()),
            )
        return p_next, v_next, h_syn_next, p_hat, aux
