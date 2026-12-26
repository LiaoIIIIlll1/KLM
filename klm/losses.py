"""Loss functions for KLM: dual-stage Boosting supervision, orthogonality, and bounce-weighted physics loss."""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class KLMTextLoss(nn.Module):
    """Dual-stage Boosting loss + orthogonal decoupling + manifold smoothness for MinimalKLM3D."""

    def __init__(
        self,
        w_inertia: float = 0.25,
        w_ortho: float = 0.05,
        w_smooth: float = 0.01,
    ) -> None:
        super().__init__()
        self.w_inertia = w_inertia
        self.w_ortho = w_ortho
        self.w_smooth = w_smooth

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target_ids: torch.Tensor,
        emb_sem_weight: torch.Tensor,
        emb_syn_weight: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        logits = outputs["logits"]      # [B, T, V]
        p_hat = outputs["p_hat"]        # [B, T, d_sem]
        p_sem = outputs["p_sem"]        # [B, T, d_sem]

        # 1. Final token prediction loss (Error-Correction Attention + Reflection)
        loss_final = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_ids.reshape(-1),
        )

        # 2. Inertia supervision: coarse prediction at t should match real coordinate at t+1
        if p_hat.size(1) > 1:
            loss_inertia = F.mse_loss(p_hat[:, :-1, :], p_sem[:, 1:, :].detach())
        else:
            loss_inertia = torch.zeros_like(loss_final)

        # 3. Orthogonality penalty between semantic and syntax projection subspaces
        if emb_syn_weight.numel() > 0:
            sem_norm = F.normalize(emb_sem_weight, dim=-1, eps=1e-6)
            syn_norm = F.normalize(emb_syn_weight, dim=-1, eps=1e-6)
            gram = torch.matmul(sem_norm, syn_norm.T)  # [d_sem, d_syn]
            loss_ortho = (gram ** 2).mean()
        else:
            loss_ortho = torch.zeros_like(loss_final)

        # 4. Mild second-order trajectory smoothness on semantic coordinates
        if p_sem.size(1) > 2:
            v = p_sem[:, 1:, :] - p_sem[:, :-1, :]
            a = v[:, 1:, :] - v[:, :-1, :]
            loss_smooth = (a ** 2).mean()
        else:
            loss_smooth = torch.zeros_like(loss_final)

        total = (
            loss_final
            + self.w_inertia * loss_inertia
            + self.w_ortho * loss_ortho
            + self.w_smooth * loss_smooth
        )
        return {
            "loss": total,
            "loss_final": loss_final.detach(),
            "loss_inertia": loss_inertia.detach(),
            "loss_ortho": loss_ortho.detach(),
            "loss_smooth": loss_smooth.detach(),
        }


class KLMPhysicsLoss(nn.Module):
    """Dual-stage 3D trajectory loss with automatic bounce-frame upweighting.

    Free-fall frames make up >90% of a trajectory; upweighting high-acceleration
    collision frames forces the Householder reflection gate to fire cleanly on bounces.
    """

    def __init__(self, w_inertia: float = 0.25, bounce_boost: float = 1.5) -> None:
        super().__init__()
        self.w_inertia = w_inertia
        self.bounce_boost = bounce_boost

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target_pos: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # Skip index 0 where initial finite-difference velocity is zero
        pred = outputs["pos_pred"][:, 1:, :]
        coarse = outputs["pos_coarse"][:, 1:, :]
        tgt = target_pos[:, 1:, :]

        sq_err = (pred - tgt) ** 2  # [B, T-1, 3]
        if tgt.size(1) > 2 and self.bounce_boost > 0.0:
            dv = tgt[:, 1:, :] - tgt[:, :-1, :]
            acc = F.pad(dv[:, 1:, :] - dv[:, :-1, :], (0, 0, 1, 1))
            acc_mag = acc.norm(dim=-1, keepdim=True)
            med = acc_mag.median().clamp_min(1e-4)
            # Smooth gravity frames have ratio ~1.0 (weight=1.0); bounces spike >3x (weight up to 16x)
            bounce_weight = 1.0 + self.bounce_boost * F.relu(acc_mag / med - 2.0).clamp_max(10.0)
            loss_final = (sq_err * bounce_weight).mean()
        else:
            loss_final = sq_err.mean()

        # Keep inertia supervision unweighted so coarse branch focuses purely on smooth gravity
        loss_inertia = F.mse_loss(coarse, tgt)
        total = loss_final + self.w_inertia * loss_inertia
        return {
            "loss": total,
            "loss_final": loss_final.detach(),
            "loss_inertia": loss_inertia.detach(),
        }