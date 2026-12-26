"""First-class Multi-Token Patch KLM architectures (Parallel MTP & Hierarchical Local-AR).

Bundling K consecutive tokens into one phrase-level kinematic patch absorbs high-frequency
function-word jitter inside the patch, reduces global backbone sequence length by Kx
(K^2x cheaper global attention), and restores smooth phrase-level semantic momentum.
"""

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import KLM3DBlock
from .config import PatchKLMConfig
from .model import causal_diff, make_causal_mask


def _sinusoidal_pos(seq_len: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(dim, 2))
    )
    pe = torch.zeros(seq_len, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].size(1)])
    return (0.1 * pe).to(dtype).unsqueeze(0)


class PatchKLMBackbone(nn.Module):
    """Shared phrase-level KLM3D backbone over K-token patches."""

    def __init__(self, config: PatchKLMConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        K = config.patch_size
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_tok)
        self.patch_sem = nn.Linear(K * config.d_tok, config.d_sem, bias=False)
        self.patch_syn = nn.Linear(K * config.d_tok, config.d_syn, bias=False)

        self.shared_block = KLM3DBlock(
            d_sem=config.d_sem,
            d_syn=config.d_syn,
            n_heads=config.n_heads,
            kernel_size=config.kernel_size,
            dropout=config.dropout,
            detach_inertia_for_attn=config.detach_inertia_for_attn,
            use_vel_decay=config.use_vel_decay,
        )
        self.out_norm = nn.LayerNorm(config.d_total)

    def forward(
        self, patch_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode patch sequence [B, N, K] into next-patch kinematic context [B, N, d_total]."""
        B, N, K = patch_ids.shape
        flat = self.tok_emb(patch_ids).reshape(B, N, K * self.config.d_tok)
        p_sem = self.patch_sem(flat)
        h_syn = self.patch_syn(flat) + _sinusoidal_pos(N, self.config.d_syn, patch_ids.device, p_sem.dtype)

        v_sem = causal_diff(p_sem)
        mask = make_causal_mask(N, patch_ids.device)
        cur_p, cur_v, cur_syn = p_sem, v_sem, h_syn
        p_hat_first = p_sem
        last_gate = None
        dt = 1.0 / self.config.n_loops

        for loop_idx in range(self.config.n_loops):
            cur_p, cur_v, cur_syn, p_hat, aux = self.shared_block(
                cur_p, cur_v, cur_syn, prev_err=None, causal_mask=mask, dt=dt, p_obs=p_sem
            )
            if loop_idx == 0:
                p_hat_first = p_hat
            last_gate = aux["reflection_gate"]

        ctx = self.out_norm(torch.cat([cur_p, cur_syn], dim=-1))
        return ctx, p_sem, p_hat_first, last_gate


class ParallelPatchKLM(nn.Module):
    """Mode 1: Parallel Multi-Token Prediction (predicts all K next tokens in one pass)."""

    def __init__(self, config: PatchKLMConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = PatchKLMBackbone(config)
        self.out_proj = nn.Linear(config.d_total, config.patch_size * config.d_tok)
        self.vocab_bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, patch_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        B, N, _ = patch_ids.shape
        K = self.config.patch_size
        ctx, p_sem, p_hat, gate = self.backbone(patch_ids)
        pred_tok = self.out_proj(ctx).reshape(B, N, K, self.config.d_tok)
        logits = torch.matmul(pred_tok, self.backbone.tok_emb.weight.T) + self.vocab_bias
        return {"logits": logits, "p_sem": p_sem, "p_hat": p_hat, "gate": gate}

    @torch.no_grad()
    def generate(
        self,
        prompt_patches: torch.Tensor,
        max_new_patches: int = 8,
        temperature: float = 0.8,
    ) -> torch.Tensor:
        """Generate K tokens in parallel per backbone step."""
        self.eval()
        patches = prompt_patches.clone()  # [B, N0, K]
        for _ in range(max_new_patches):
            out = self.forward(patches[:, -self.config.max_patches :, :])
            next_logits = out["logits"][:, -1, :, :]  # [B, K, V]
            if temperature <= 0.0:
                next_patch = next_logits.argmax(dim=-1)
            else:
                B, K, V = next_logits.shape
                probs = F.softmax(next_logits / max(temperature, 1e-5), dim=-1)
                next_patch = torch.multinomial(probs.reshape(B * K, V), num_samples=1).reshape(B, K)
            patches = torch.cat([patches, next_patch.unsqueeze(1)], dim=1)
        return patches.reshape(patches.size(0), -1)


class HierarchicalPatchKLM(nn.Module):
    """Mode 2: Hierarchical Patch-KLM with strictly causal boundary-lookback local decoder.

    Architecture:
      - Global Backbone: PatchKLMBackbone runs KLM3DBlock v3 over K-token patches (K^2x cheaper attention).
      - Local Decoder: Lightweight causal self-attention + FFN over window length K+1:
          [in_{K-2}, in_{K-1}, tgt_0, ..., tgt_{K-2}] -> predicts [tgt_0 .. tgt_{K-1}].
        Using the last 2 tokens of the preceding patch preserves exact trigram continuity
        across patch boundaries with 100% strict causality (zero future leakage).
    """

    def __init__(self, config: PatchKLMConfig) -> None:
        super().__init__()
        self.config = config
        K = config.patch_size
        d_tok = config.d_tok

        self.backbone = PatchKLMBackbone(config)
        self.ctx_proj = nn.Linear(config.d_total, d_tok)
        self.slot_emb = nn.Embedding(K, d_tok)
        nn.init.normal_(self.slot_emb.weight, std=0.02)

        self.local_norm1 = nn.LayerNorm(d_tok)
        self.local_attn = nn.MultiheadAttention(
            d_tok, num_heads=config.local_heads, dropout=config.dropout, batch_first=True
        )
        self.local_norm2 = nn.LayerNorm(d_tok)
        self.local_ffn = nn.Sequential(
            nn.Linear(d_tok, d_tok * 2),
            nn.SiLU(),
            nn.Linear(d_tok * 2, d_tok),
        )
        self.final_norm = nn.LayerNorm(d_tok)
        self.head = nn.Linear(d_tok, config.vocab_size)

    def _decode_local(self, ctx: torch.Tensor, local_ids: torch.Tensor) -> torch.Tensor:
        """Run strictly causal local attention decoder over [B, N, L] token ids."""
        B, N, L = local_ids.shape
        K = self.config.patch_size
        tok_h = self.backbone.tok_emb(local_ids)  # [B, N, L, d_tok]
        ctx_tok = self.ctx_proj(ctx).unsqueeze(2)  # [B, N, 1, d_tok]

        # Slot embedding for prediction positions [1..L-1] (0 for lookback token at index 0)
        n_pred = L - 1
        slot_ids = torch.arange(n_pred, device=local_ids.device).clamp_max(K - 1)
        slot_h = F.pad(self.slot_emb(slot_ids), (0, 0, 1, 0)).view(1, 1, L, -1)

        h = (tok_h + ctx_tok + slot_h).reshape(B * N, L, -1)
        lmask = make_causal_mask(L, local_ids.device)
        hn = self.local_norm1(h)
        attn_out, _ = self.local_attn(hn, hn, hn, attn_mask=lmask, need_weights=False)
        h = h + attn_out
        h = h + self.local_ffn(self.local_norm2(h))
        return self.head(self.final_norm(h[:, 1:, :])).reshape(B, N, n_pred, -1)

    def forward(
        self, in_patches: torch.Tensor, tgt_patches: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Parallel teacher-forced forward pass.

        Args:
            in_patches:  [B, N, K] patches P_0 .. P_{N-1}
            tgt_patches: [B, N, K] patches P_1 .. P_N
        """
        ctx, p_sem, p_hat, gate = self.backbone(in_patches)
        boundary = in_patches[:, :, -2:]      # [B, N, 2] strictly from preceding patch
        prev_tgt = tgt_patches[:, :, :-1]     # [B, N, K-1] strictly preceding intra-patch tokens
        local_ids = torch.cat([boundary, prev_tgt], dim=2)  # [B, N, K+1]
        logits = self._decode_local(ctx, local_ids)
        return {"logits": logits, "p_sem": p_sem, "p_hat": p_hat, "gate": gate}

    @torch.no_grad()
    def generate(
        self,
        prompt_patches: torch.Tensor,
        max_new_patches: int = 8,
        temperature: float = 0.8,
    ) -> torch.Tensor:
        """Hierarchical autoregressive generation: 1 backbone step per K locally decoded tokens."""
        self.eval()
        K = self.config.patch_size
        patches = prompt_patches.clone()  # [B, N0, K]
        for _ in range(max_new_patches):
            ctx_all, _, _, _ = self.backbone(patches[:, -self.config.max_patches :, :])
            ctx_last = ctx_all[:, -1:, :]  # [B, 1, d_total]
            # Start local decode from the last 2 tokens of the preceding patch
            local_ids = patches[:, -1:, -2:]  # [B, 1, 2]
            gen_slots = []
            for _slot in range(K):
                step_logits = self._decode_local(ctx_last, local_ids)[:, 0, -1, :]  # [B, V]
                if temperature <= 0.0:
                    nxt = step_logits.argmax(dim=-1, keepdim=True)
                else:
                    probs = F.softmax(step_logits / max(temperature, 1e-5), dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                gen_slots.append(nxt)
                local_ids = torch.cat([local_ids, nxt.unsqueeze(1)], dim=2)
            new_patch = torch.cat(gen_slots, dim=1).unsqueeze(1)  # [B, 1, K]
            patches = torch.cat([patches, new_patch], dim=1)
        return patches.reshape(patches.size(0), -1)
