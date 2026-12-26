"""Loss functions for KLM: scale-invariant Boosting supervision, orthogonality, and sparse-gate physics loss."""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class KLMTextLoss(nn.Module):
    """Scale-invariant dual-stage Boosting loss + orthogonal decoupling + manifold smoothness.

    Using unit-normalized cosine inertia and unit-sphere curvature prevents the optimizer
    from shrinking the semantic subspace norm (||p_sem|| -> 0) to cheat auxiliary losses.
    """

    def __init__(
        self,
        w_inertia: float = 0.10,
        w_ortho: float = 0.05,
        w_smooth: float = 0.005,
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

        loss_final = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_ids.reshape(-1),
        )

        # Scale-invariant cosine inertia loss (blocks ||p_sem|| shrinkage shortcut)
        if p_hat.size(1) > 1:
            p_hat_n = F.normalize(p_hat[:, :-1, :], dim=-1, eps=1e-6)
            p_tgt_n = F.normalize(p_sem[:, 1:, :].detach(), dim=-1, eps=1e-6)
            loss_inertia = (1.0 - (p_hat_n * p_tgt_n).sum(dim=-1)).mean()
        else:
            loss_inertia = torch.zeros_like(loss_final)

        if emb_syn_weight.numel() > 0:
            sem_norm = F.normalize(emb_sem_weight, dim=-1, eps=1e-6)
            syn_norm = F.normalize(emb_syn_weight, dim=-1, eps=1e-6)
            gram = torch.matmul(sem_norm, syn_norm.T)
            loss_ortho = (gram ** 2).mean()
        else:
            loss_ortho = torch.zeros_like(loss_final)

        # Scale-invariant unit-sphere trajectory curvature smoothness
        if p_sem.size(1) > 2:
            u = F.normalize(p_sem, dim=-1, eps=1e-6)
            v = u[:, 1:, :] - u[:, :-1, :]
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
    """Dual-stage 3D trajectory loss with bounce upweighting & gentle free-fall gate sparsity."""

    def __init__(
        self,
        w_inertia: float = 0.25,
        bounce_boost: float = 2.0,
        w_gate_sparse: float = 0.001,
    ) -> None:
        super().__init__()
        self.w_inertia = w_inertia
        self.bounce_boost = bounce_boost
        self.w_gate_sparse = w_gate_sparse

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target_pos: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        pred = outputs["pos_pred"][:, 1:, :]
        coarse = outputs["pos_coarse"][:, 1:, :]
        tgt = target_pos[:, 1:, :]

        sq_err = (pred - tgt) ** 2  # [B, T-1, 3]
        if tgt.size(1) > 2 and self.bounce_boost > 0.0:
            dv = tgt[:, 1:, :] - tgt[:, :-1, :]
            acc = F.pad(dv[:, 1:, :] - dv[:, :-1, :], (0, 0, 1, 1))
            acc_mag = acc.norm(dim=-1, keepdim=True)
            med = acc_mag.median().clamp_min(1e-4)
            ratio = acc_mag / med
            bounce_weight = 1.0 + self.bounce_boost * F.relu(ratio - 2.0).clamp_max(10.0)
            is_smooth = (ratio < 2.0).to(pred.dtype)
            loss_final = (sq_err * bounce_weight).mean()
        else:
            is_smooth = torch.ones_like(pred[..., :1])
            loss_final = sq_err.mean()

        # Gentle sparsity on smooth free-fall frames without crushing bounce-frame reflection
        gate = outputs.get("reflection_gate")
        if gate is not None and self.w_gate_sparse > 0.0:
            loss_gate = (gate[:, 1:, :] * is_smooth).mean()
        else:
            loss_gate = torch.zeros_like(loss_final)

        loss_inertia = F.mse_loss(coarse, tgt)
        total = loss_final + self.w_inertia * loss_inertia + self.w_gate_sparse * loss_gate
        return {
            "loss": total,
            "loss_final": loss_final.detach(),
            "loss_inertia": loss_inertia.detach(),
            "loss_gate": loss_gate.detach(),
        }