"""Configuration dataclasses for KLM (Kinematic Language Model)."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class KLMConfig:
    """Configuration for MinimalKLM3D, KLMLatentTrajectory, and KLM3DPhysics."""

    vocab_size: int = 256
    d_sem: int = 96          # Main semantic / 3D spatial trajectory dimension
    d_syn: int = 32          # Orthogonal syntax / function-word channel dimension
    rank: int = 32           # Low-rank factorized embedding bottleneck
    n_heads: int = 4         # Heads for Error-Correction Attention
    n_loops: int = 2         # Looped substep symplectic refinement rounds
    kernel_size: int = 3     # Local causal depthwise conv window for InertiaNet
    dropout: float = 0.0
    detach_inertia_for_attn: bool = True  # Lock Boosting role separation
    use_vel_decay: bool = True            # Learnable per-dim kinematic damping
    use_surprise_gate: bool = True        # Strictly causal current-step surprise gate
    max_pos: int = 256
    init_temperature: float = 0.5

    @property
    def d_total(self) -> int:
        return self.d_sem + self.d_syn

    def validate(self) -> None:
        if self.d_total % self.n_heads != 0:
            raise ValueError(
                f"d_sem + d_syn ({self.d_total}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.kernel_size < 1:
            raise ValueError("kernel_size must be >= 1.")
        if self.n_loops < 1:
            raise ValueError("n_loops must be >= 1.")


@dataclass
class PatchKLMConfig:
    """Configuration for Multi-Token Patch KLM models (Parallel & Hierarchical)."""

    vocab_size: int = 512
    patch_size: int = 4
    d_tok: int = 40
    d_sem: int = 36
    d_syn: int = 12
    n_heads: int = 4
    local_heads: int = 4
    n_loops: int = 2
    kernel_size: int = 3
    dropout: float = 0.05
    max_patches: int = 256
    detach_inertia_for_attn: bool = True
    use_vel_decay: bool = True
    use_surprise_gate: bool = True
    local_ffn_dim: Optional[int] = None

    @property
    def d_total(self) -> int:
        return self.d_sem + self.d_syn

    @property
    def resolved_local_ffn_dim(self) -> int:
        return self.local_ffn_dim if self.local_ffn_dim is not None else self.d_tok * 3

    def validate(self) -> None:
        if self.patch_size < 2:
            raise ValueError("patch_size must be >= 2.")
        if self.d_total % self.n_heads != 0:
            raise ValueError(
                f"d_sem + d_syn ({self.d_total}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.d_tok % self.local_heads != 0:
            raise ValueError(
                f"d_tok ({self.d_tok}) must be divisible by local_heads ({self.local_heads})."
            )
        if self.n_loops < 1:
            raise ValueError("n_loops must be >= 1.")
