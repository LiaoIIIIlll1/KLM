"""KLM (Kinematic Language Model) package."""

from .config import KLMConfig
from .octree_starmap import Octree3DStarMap, StarMapNode

__all__ = [
    "KLMConfig",
    "Octree3DStarMap",
    "StarMapNode",
]

try:
    from .block import KLM3DBlock
    from .model import MinimalKLM3D, KLM3DPhysics
    from .losses import KLMTextLoss, KLMPhysicsLoss

    __all__.extend([
        "KLM3DBlock",
        "MinimalKLM3D",
        "KLM3DPhysics",
        "KLMTextLoss",
        "KLMPhysicsLoss",
    ])
except ImportError:
    # Allow importing pure-NumPy Octree3DStarMap even when PyTorch is not installed.
    pass
