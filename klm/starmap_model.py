"""Unified Stage 3 KLM-StarMap models: continuous kinematic trajectory -> 3D / Dual-3D Octree retrieval."""

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from .model import KLMLatentTrajectory
from .octree_starmap import Octree3DStarMap, StarMapEntry


class DualOctreeStarMap:
    """Two orthogonal 3D Octree Star-Maps forming a 6D (3D + 3D) spatial union index.

    Doubles spatial indexing dimensionality while keeping exact O(log N) 3D Octree pruning
    (~110 us per tree at N=10,000) and zero-parameter scaling.
    """

    def __init__(
        self,
        half_size: float = 10.0,
        capacity: int = 8,
        max_depth: int = 12,
    ) -> None:
        self.map_a = Octree3DStarMap(half_size=half_size, capacity=capacity, max_depth=max_depth)
        self.map_b = Octree3DStarMap(half_size=half_size, capacity=capacity, max_depth=max_depth)

    def __len__(self) -> int:
        return len(self.map_a)

    def insert(
        self,
        coord_a: Tuple[float, float, float],
        coord_b: Tuple[float, float, float],
        key: str,
        payload: object,
    ) -> bool:
        ok_a = self.map_a.insert(coord_a, key, payload)
        ok_b = self.map_b.insert(coord_b, key, payload)
        return ok_a and ok_b

    def query_union(
        self,
        query_a: Tuple[float, float, float],
        query_b: Tuple[float, float, float],
        k_each: int = 48,
    ) -> List[Tuple[float, StarMapEntry]]:
        """Retrieve union of nearest stars from both orthogonal 3D Star-Maps, ranked by combined distance."""
        hits_a = self.map_a.query_nearest(query_a, k=k_each)
        hits_b = self.map_b.query_nearest(query_b, k=k_each)
        merged: Dict[str, Tuple[float, StarMapEntry]] = {}
        for dist, entry in hits_a:
            merged[entry.key] = (dist, entry)
        for dist, entry in hits_b:
            if entry.key in merged:
                # Stars close in BOTH orthogonal 3D subspaces get boosted!
                merged[entry.key] = (0.5 * (merged[entry.key][0] + dist), entry)
            else:
                merged[entry.key] = (dist * 1.15, entry)
        out = list(merged.values())
        out.sort(key=lambda item: item[0])
        return out


class KLMUnifiedStarMap(nn.Module):
    """End-to-end KLM navigator coupled with an external zero-parameter Octree3DStarMap (single or dual 3D).

    Model weights store 0% cold facts: they only learn continuous trajectory kinematics
    and metric-aligned 3D landing projectors. External facts live inside arbitrarily
    scalable Octree3DStarMaps supporting live zero-retraining hot-swaps and persistence.
    """

    def __init__(
        self,
        d_sem: int = 24,
        d_syn: int = 8,
        n_heads: int = 4,
        n_loops: int = 2,
        starmap_scale: float = 9.0,
        n_maps: int = 1,
    ) -> None:
        super().__init__()
        if n_maps < 1:
            raise ValueError("n_maps must be >= 1.")
        self.n_maps = n_maps
        self.starmap_scale = starmap_scale

        self.navigator = KLMLatentTrajectory(
            d_sem=d_sem,
            d_syn=d_syn,
            n_heads=n_heads,
            n_loops=n_loops,
            starmap_scale=starmap_scale,
        )
        self.coord_encoder_3d = nn.Sequential(
            nn.Linear(d_sem, d_sem),
            nn.SiLU(),
            nn.Linear(d_sem, 3 * n_maps),
        )

    def encode_3d(self, p_sem: torch.Tensor) -> torch.Tensor:
        """Project semantic vectors [..., d_sem] into primary 3D StarMap coordinates [..., 3]."""
        raw = self.starmap_scale * torch.tanh(self.coord_encoder_3d(p_sem))
        return raw[..., :3]

    def encode_all_maps(self, p_sem: torch.Tensor) -> torch.Tensor:
        """Project semantic vectors [..., d_sem] into [..., n_maps, 3] orthogonal 3D coordinates."""
        raw = self.starmap_scale * torch.tanh(self.coord_encoder_3d(p_sem))
        return raw.reshape(*p_sem.shape[:-1], self.n_maps, 3)

    def forward(self, p_seq: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Run kinematic trajectory prediction and map landing coordinates into 3D StarMap(s)."""
        nav = self.navigator(p_seq)
        p_pred: torch.Tensor = nav["p_pred"]  # type: ignore[assignment]
        pred_maps = self.encode_all_maps(p_pred)
        return {
            "p_pred": p_pred,
            "p_hat": nav["p_hat"],                  # type: ignore[dict-item]
            "reflection_gate": nav["reflection_gate"],  # type: ignore[dict-item]
            "pred_3d": pred_maps[..., 0, :],
            "pred_maps": pred_maps,
        }

    @torch.no_grad()
    def index_latents(
        self,
        starmap: Octree3DStarMap,
        latents: torch.Tensor,
        keys: List[str],
        payloads: List[object],
    ) -> np.ndarray:
        """Project semantic vectors to primary 3D coords and index into an Octree3DStarMap."""
        self.eval()
        coords_3d = self.encode_3d(latents).cpu().numpy()
        for coord, key, payload in zip(coords_3d, keys, payloads, strict=True):
            starmap.insert((float(coord[0]), float(coord[1]), float(coord[2])), key, payload)
        return coords_3d

    @torch.no_grad()
    def index_dual_latents(
        self,
        dual_map: DualOctreeStarMap,
        latents: torch.Tensor,
        keys: List[str],
        payloads: List[object],
    ) -> np.ndarray:
        """Project semantic vectors into dual orthogonal 3D coordinates and index both Octrees."""
        if self.n_maps < 2:
            raise ValueError("index_dual_latents requires n_maps >= 2.")
        self.eval()
        coords = self.encode_all_maps(latents).cpu().numpy()  # [N, n_maps, 3]
        for c, key, payload in zip(coords, keys, payloads, strict=True):
            ca = (float(c[0, 0]), float(c[0, 1]), float(c[0, 2]))
            cb = (float(c[1, 0]), float(c[1, 1]), float(c[1, 2]))
            dual_map.insert(ca, cb, key, payload)
        return coords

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
