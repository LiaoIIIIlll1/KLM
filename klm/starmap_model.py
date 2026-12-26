"""Unified Stage 3 KLM-StarMap model: continuous kinematic trajectory -> 3D Octree retrieval."""

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import KLMLatentTrajectory
from .octree_starmap import Octree3DStarMap, StarMapEntry


class KLMUnifiedStarMap(nn.Module):
    """End-to-end KLM navigator coupled with an external zero-parameter Octree3DStarMap.

    The model weights store 0% cold facts: they only learn continuous trajectory kinematics
    and a metric-aligned 3D landing projector. External facts live inside an arbitrarily
    scalable Octree3DStarMap and can be inserted or hot-swapped at inference time without
    touching a single neural weight.
    """

    def __init__(
        self,
        d_sem: int = 24,
        d_syn: int = 8,
        n_heads: int = 4,
        n_loops: int = 2,
        starmap_scale: float = 9.0,
    ) -> None:
        super().__init__()
        self.navigator = KLMLatentTrajectory(
            d_sem=d_sem,
            d_syn=d_syn,
            n_heads=n_heads,
            n_loops=n_loops,
            starmap_scale=starmap_scale,
        )
        # Direct encoder projecting any semantic coordinate onto the shared 3D StarMap space
        self.coord_encoder_3d = nn.Sequential(
            nn.Linear(d_sem, d_sem),
            nn.SiLU(),
            nn.Linear(d_sem, 3),
        )
        self.starmap_scale = starmap_scale

    def encode_3d(self, p_sem: torch.Tensor) -> torch.Tensor:
        """Project semantic vectors [..., d_sem] into bounded 3D StarMap coordinates."""
        return self.starmap_scale * torch.tanh(self.coord_encoder_3d(p_sem))

    def forward(self, p_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run kinematic trajectory prediction and map landing coordinates into 3D StarMap."""
        nav = self.navigator(p_seq)
        pred_3d = self.encode_3d(nav["p_pred"])
        return {
            "p_pred": nav["p_pred"],
            "p_hat": nav["p_hat"],
            "reflection_gate": nav["reflection_gate"],
            "pred_3d": pred_3d,
        }

    @torch.no_grad()
    def index_latents(
        self,
        starmap: Octree3DStarMap,
        latents: torch.Tensor,
        keys: List[str],
        payloads: List[object],
    ) -> np.ndarray:
        """Project semantic vectors to 3D and index them into an external Octree3DStarMap."""
        self.eval()
        coords_3d = self.encode_3d(latents).cpu().numpy()
        for coord, key, payload in zip(coords_3d, keys, payloads):
            starmap.insert(tuple(coord.tolist()), key, payload)
        return coords_3d

    @torch.no_grad()
    def navigate_and_retrieve(
        self,
        context_seq: torch.Tensor,
        starmap: Octree3DStarMap,
        k: int = 5,
    ) -> Tuple[np.ndarray, List[List[Tuple[float, StarMapEntry]]]]:
        """Predict next 3D landing coordinates from context trajectories and query Octree."""
        self.eval()
        out = self.forward(context_seq)
        landing_3d = out["pred_3d"][:, -1, :].cpu().numpy()
        hits = starmap.batch_query_nearest(landing_3d, k=k)
        return landing_3d, hits
