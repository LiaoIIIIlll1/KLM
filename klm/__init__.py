"""KLM (Kinematic Language Model) package."""

from .config import KLMConfig, PatchKLMConfig
from .octree_starmap import Octree3DStarMap, StarMapEntry, StarMapNode

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "KLMConfig",
    "PatchKLMConfig",
    "Octree3DStarMap",
    "StarMapEntry",
    "StarMapNode",
]

try:
    from .block import (
        CausalSDPA,
        KLM3DBlock,
        KLMBlockCache,
        householder_reflect,
        inelastic_householder_reflect,
    )
    from .losses import KLMPhysicsLoss, KLMTextLoss
    from .model import KLM3DPhysics, KLMLatentTrajectory, MinimalKLM3D
    from .patch import HierarchicalPatchKLM, ParallelPatchKLM, PatchKLMBackbone
    from .starmap_model import DualOctreeStarMap, KLMUnifiedStarMap

    __all__.extend([
        "CausalSDPA",
        "KLM3DBlock",
        "KLMBlockCache",
        "householder_reflect",
        "inelastic_householder_reflect",
        "MinimalKLM3D",
        "KLMLatentTrajectory",
        "KLM3DPhysics",
        "KLMTextLoss",
        "KLMPhysicsLoss",
        "PatchKLMBackbone",
        "ParallelPatchKLM",
        "HierarchicalPatchKLM",
        "DualOctreeStarMap",
        "KLMUnifiedStarMap",
    ])
except ImportError:
    # Allow importing pure-NumPy Octree3DStarMap even when PyTorch is not installed.
    pass
