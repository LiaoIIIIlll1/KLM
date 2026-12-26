"""External 3D Semantic Star-Map backed by an Octree spatial index.

Allows KLM to store 0% cold facts in model weights and instead route 3D coordinates
into an arbitrarily large external knowledge index with O(log N) branch-and-bound pruning
and instant zero-retraining runtime fact insertion/updates.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class StarMapEntry:
    coord: np.ndarray  # shape (3,)
    key: str
    payload: Any


class StarMapNode:
    """Internal or leaf node of a 3D Octree."""

    def __init__(
        self,
        center: np.ndarray,
        half_size: float,
        capacity: int = 8,
        max_depth: int = 12,
        depth: int = 0,
    ) -> None:
        self.center = np.asarray(center, dtype=np.float64)
        self.half_size = float(half_size)
        self.capacity = capacity
        self.max_depth = max_depth
        self.depth = depth
        self.entries: List[StarMapEntry] = []
        self.children: Optional[List["StarMapNode"]] = None

    def contains(self, point: np.ndarray) -> bool:
        return bool(np.all(np.abs(point - self.center) <= self.half_size + 1e-12))

    def min_dist_sq_to_box(self, point: np.ndarray) -> float:
        """Minimum squared Euclidean distance from point to this node's AABB."""
        lo = self.center - self.half_size
        hi = self.center + self.half_size
        clamped = np.clip(point, lo, hi)
        diff = point - clamped
        return float(np.dot(diff, diff))

    def _octant_index(self, point: np.ndarray) -> int:
        idx = 0
        if point[0] >= self.center[0]:
            idx |= 1
        if point[1] >= self.center[1]:
            idx |= 2
        if point[2] >= self.center[2]:
            idx |= 4
        return idx

    def _subdivide(self) -> None:
        quarter = self.half_size * 0.5
        self.children = []
        for idx in range(8):
            offset = np.array(
                [
                    quarter if (idx & 1) else -quarter,
                    quarter if (idx & 2) else -quarter,
                    quarter if (idx & 4) else -quarter,
                ],
                dtype=np.float64,
            )
            self.children.append(
                StarMapNode(
                    center=self.center + offset,
                    half_size=quarter,
                    capacity=self.capacity,
                    max_depth=self.max_depth,
                    depth=self.depth + 1,
                )
            )
        old_entries = self.entries
        self.entries = []
        for entry in old_entries:
            self.children[self._octant_index(entry.coord)].insert(entry)

    def insert(self, entry: StarMapEntry) -> bool:
        if not self.contains(entry.coord):
            return False
        if self.children is None:
            if len(self.entries) < self.capacity or self.depth >= self.max_depth:
                self.entries.append(entry)
                return True
            self._subdivide()
        return self.children[self._octant_index(entry.coord)].insert(entry)


class Octree3DStarMap:
    """3D Octree Semantic Star-Map for zero-weight-bloat external knowledge lookup."""

    def __init__(
        self,
        center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        half_size: float = 10.0,
        capacity: int = 8,
        max_depth: int = 12,
    ) -> None:
        self.root = StarMapNode(
            center=np.array(center, dtype=np.float64),
            half_size=half_size,
            capacity=capacity,
            max_depth=max_depth,
        )
        self._size = 0
        self._key_index: Dict[str, StarMapEntry] = {}

    def __len__(self) -> int:
        return self._size

    def insert(self, coord: Tuple[float, float, float], key: str, payload: Any) -> bool:
        arr = np.asarray(coord, dtype=np.float64)
        if arr.shape != (3,):
            raise ValueError(f"Expected 3D coordinate of shape (3,), got {arr.shape}.")
        entry = StarMapEntry(coord=arr, key=key, payload=payload)
        ok = self.root.insert(entry)
        if ok:
            self._size += 1
            self._key_index[key] = entry
        return ok

    def update_payload(self, key: str, new_payload: Any) -> bool:
        """Hot-swap an existing fact payload in-place with zero model retraining."""
        entry = self._key_index.get(key)
        if entry is None:
            return False
        entry.payload = new_payload
        return True

    def query_nearest_with_stats(
        self, query_coord: Tuple[float, float, float], k: int = 1
    ) -> Tuple[List[Tuple[float, StarMapEntry]], Dict[str, int]]:
        """Exact kNN search returning both hits and branch-and-bound pruning telemetry."""
        q = np.asarray(query_coord, dtype=np.float64)
        if q.shape != (3,):
            raise ValueError(f"Expected 3D query of shape (3,), got {q.shape}.")
        stats = {"nodes_visited": 0, "dist_evals": 0}
        if k <= 0 or self._size == 0:
            return [], stats

        best: List[Tuple[float, StarMapEntry]] = []  # sorted ascending by dist_sq

        def _search(node: StarMapNode) -> None:
            worst_sq = best[-1][0] if len(best) >= k else float("inf")
            if node.min_dist_sq_to_box(q) > worst_sq:
                return
            stats["nodes_visited"] += 1

            if node.children is None:
                for entry in node.entries:
                    stats["dist_evals"] += 1
                    diff = entry.coord - q
                    d_sq = float(np.dot(diff, diff))
                    if len(best) < k or d_sq < best[-1][0]:
                        best.append((d_sq, entry))
                        best.sort(key=lambda item: item[0])
                        if len(best) > k:
                            best.pop()
            else:
                ordered = sorted(
                    node.children, key=lambda child: child.min_dist_sq_to_box(q)
                )
                for child in ordered:
                    _search(child)

        _search(self.root)
        return [(float(np.sqrt(d_sq)), entry) for d_sq, entry in best], stats

    def query_nearest(
        self, query_coord: Tuple[float, float, float], k: int = 1
    ) -> List[Tuple[float, StarMapEntry]]:
        """Exact k-nearest-neighbor search in 3D using branch-and-bound AABB pruning."""
        hits, _ = self.query_nearest_with_stats(query_coord, k=k)
        return hits

    def batch_query_nearest(
        self, query_coords: np.ndarray, k: int = 1
    ) -> List[List[Tuple[float, StarMapEntry]]]:
        """Run exact kNN queries for a batch of [N, 3] 3D coordinates."""
        arr = np.asarray(query_coords, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Expected shape (N, 3), got {arr.shape}.")
        return [self.query_nearest(tuple(pt.tolist()), k=k) for pt in arr]

    def query_radius(
        self, query_coord: Tuple[float, float, float], radius: float
    ) -> List[Tuple[float, StarMapEntry]]:
        """Return all entries within Euclidean distance <= radius."""
        q = np.asarray(query_coord, dtype=np.float64)
        r_sq = float(radius) ** 2
        hits: List[Tuple[float, StarMapEntry]] = []

        def _search(node: StarMapNode) -> None:
            if node.min_dist_sq_to_box(q) > r_sq:
                return
            if node.children is None:
                for entry in node.entries:
                    diff = entry.coord - q
                    d_sq = float(np.dot(diff, diff))
                    if d_sq <= r_sq:
                        hits.append((float(np.sqrt(d_sq)), entry))
            else:
                for child in node.children:
                    _search(child)

        _search(self.root)
        hits.sort(key=lambda item: item[0])
        return hits

    def stats(self) -> Dict[str, int]:
        """Return structural statistics of the Octree index."""
        total_nodes = 0
        leaf_nodes = 0
        max_depth = 0

        def _walk(node: StarMapNode) -> None:
            nonlocal total_nodes, leaf_nodes, max_depth
            total_nodes += 1
            if node.depth > max_depth:
                max_depth = node.depth
            if node.children is None:
                leaf_nodes += 1
            else:
                for child in node.children:
                    _walk(child)

        _walk(self.root)
        return {
            "entries": self._size,
            "total_nodes": total_nodes,
            "leaf_nodes": leaf_nodes,
            "max_depth": max_depth,
        }
