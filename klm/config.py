"""Configuration dataclasses for KLM (Kinematic Language Model)."""

from dataclasses import dataclass


@dataclass
class KLMConfig:
    """Configuration for MinimalKLM3D and KLM3DPhysics."""

    vocab_size: int = 256
    d_sem: int = 96          # Main semantic / 3D spatial trajectory dimension
    d_syn: int = 32          # Orthogonal syntax / function-word channel dimension
    rank: int = 32           # Low-rank factorized embedding bottleneck
    n_heads: int = 4         # Heads for Error-Correction Attention
    n_loops: int = 4         # Looped weight-sharing refinement rounds
    kernel_size: int = 3     # Local causal depthwise conv window for InertiaNet
    dropout: float = 0.0
    detach_inertia_for_attn: bool = True  # Lock Boosting role separation
    init_temperature: float = 1.0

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
