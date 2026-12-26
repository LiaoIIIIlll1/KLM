"""External 3D Semantic Star-Map backed by an ultra-fast Octree spatial index.

Allows KLM to store 0% cold facts in model weights and instead route 3D coordinates
into an arbitrarily large external knowledge index with O(log N) branch-and-bound pruning,
zero-allocation scalar AABB arithmetic, zero-retraining live updates/removals, and JSON
persistence.
"""

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class StarMapEntry:
    coord: np.ndarray  # shape (3,)
    key: str
    payload: Any
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __post_init__(self) -> None:
        self.x = float(self.coord[0])
        self.y = float(self.coord[1])
        self.z = float(self.coord[2])


class StarMapNode:
    """Internal or leaf node of a 3D Octree with precomputed scalar AABB bounds."""

    __slots__ = (
        "center",
        "cx",
        "cy",
        "cz",
        "half_size",
        "min_x",
        "max_x",
        "min_y",
        "max_y",
        "min_z",
        "max_z",
        "capacity",
        "max_depth",
        "depth",
        "entries",
        "children",
    )

    def __init__(
        self,
        center: np.ndarray,
        half_size: float,
        capacity: int = 8,
        max_depth: int = 12,
        depth: int = 0,
    ) -> None:
        self.center = np.asarray(center, dtype=np.float64)
        self.cx = float(self.center[0])
        self.cy = float(self.center[1])
        self.cz = float(self.center[2])
        hs = float(half_size)
        self.half_size = hs
        self.min_x = self.cx - hs
        self.max_x = self.cx + hs
        self.min_y = self.cy - hs
        self.max_y = self.cy + hs
        self.min_z = self.cz - hs
        self.max_z = self.cz + hs
        self.capacity = capacity
        self.max_depth = max_depth
        self.depth = depth
        self.entries: List[StarMapEntry] = []
        self.children: Optional[List["StarMapNode"]] = None

    def contains_xyz(self, x: float, y: float, z: float) -> bool:
        eps = 1e-12
        return (
            self.min_x - eps <= x <= self.max_x + eps
            and self.min_y - eps <= y <= self.max_y + eps
            and self.min_z - eps <= z <= self.max_z + eps
        )

    def contains(self, point: np.ndarray) -> bool:
        return self.contains_xyz(float(point[0]), float(point[1]), float(point[2]))

    def min_dist_sq_xyz(self, qx: float, qy: float, qz: float) -> float:
        """Allocation-free scalar squared Euclidean distance from (qx, qy, qz) to this AABB."""
        dx = self.min_x - qx if qx < self.min_x else (qx - self.max_x if qx > self.max_x else 0.0)
        dy = self.min_y - qy if qy < self.min_y else (qy - self.max_y if qy > self.max_y else 0.0)
        dz = self.min_z - qz if qz < self.min_z else (qz - self.max_z if qz > self.max_z else 0.0)
        return dx * dx + dy * dy + dz * dz

    def min_dist_sq_to_box(self, point: np.ndarray) -> float:
        """Minimum squared Euclidean distance from point to this node's AABB."""
        return self.min_dist_sq_xyz(float(point[0]), float(point[1]), float(point[2]))

    def _octant_index_xyz(self, x: float, y: float, z: float) -> int:
        return (1 if x >= self.cx else 0) | (2 if y >= self.cy else 0) | (4 if z >= self.cz else 0)

    def _subdivide(self) -> None:
        quarter = self.half_size * 0.5
        cx, cy, cz = self.cx, self.cy, self.cz
        next_depth = self.depth + 1
        self.children = [
            StarMapNode(
                center=np.array(
                    [
                        cx + (quarter if (idx & 1) else -quarter),
                        cy + (quarter if (idx & 2) else -quarter),
                        cz + (quarter if (idx & 4) else -quarter),
                    ],
                    dtype=np.float64,
                ),
                half_size=quarter,
                capacity=self.capacity,
                max_depth=self.max_depth,
                depth=next_depth,
            )
            for idx in range(8)
        ]
        old_entries = self.entries
        self.entries = []
        for entry in old_entries:
            self.children[self._octant_index_xyz(entry.x, entry.y, entry.z)].insert(entry)

    def insert(self, entry: StarMapEntry) -> bool:
        if not self.contains_xyz(entry.x, entry.y, entry.z):
            return False
        if self.children is None:
            if len(self.entries) < self.capacity or self.depth >= self.max_depth:
                self.entries.append(entry)
                return True
            self._subdivide()
        assert self.children is not None
        return self.children[self._octant_index_xyz(entry.x, entry.y, entry.z)].insert(entry)

    def remove(self, key: str, x: float, y: float, z: float) -> bool:
        if not self.contains_xyz(x, y, z):
            return False
        if self.children is None:
            for idx, entry in enumerate(self.entries):
                if entry.key == key:
                    self.entries.pop(idx)
                    return True
            return False
        child = self.children[self._octant_index_xyz(x, y, z)]
        removed = child.remove(key, x, y, z)
        if removed:
            # Collapse empty internal subtrees cleanly to keep traversal shallow
            if all(c.children is None and len(c.entries) == 0 for c in self.children):
                self.children = None
        return removed


class Octree3DStarMap:
    """3D Octree Semantic Star-Map for zero-weight-bloat external knowledge lookup."""

    def __init__(
        self,
        center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        half_size: float = 10.0,
        capacity: int = 8,
        max_depth: int = 12,
    ) -> None:
        self.center_tuple = (float(center[0]), float(center[1]), float(center[2]))
        self.half_size = float(half_size)
        self.capacity = int(capacity)
        self.max_depth = int(max_depth)
        self.root = StarMapNode(
            center=np.array(self.center_tuple, dtype=np.float64),
            half_size=self.half_size,
            capacity=self.capacity,
            max_depth=self.max_depth,
        )
        self._size = 0
        self._key_index: Dict[str, StarMapEntry] = {}

    def __len__(self) -> int:
        return self._size

    def insert(self, coord: Tuple[float, float, float], key: str, payload: Any) -> bool:
        arr = np.asarray(coord, dtype=np.float64)
        if arr.shape != (3,):
            raise ValueError(f"Expected 3D coordinate of shape (3,), got {arr.shape}.")
        if key in self._key_index:
            self.remove(key)
        entry = StarMapEntry(coord=arr, key=key, payload=payload)
        ok = self.root.insert(entry)
        if ok:
            self._size += 1
            self._key_index[key] = entry
        return ok

    def remove(self, key: str) -> bool:
        """Delete an existing fact by key with zero model retraining."""
        entry = self._key_index.get(key)
        if entry is None:
            return False
        ok = self.root.remove(key, entry.x, entry.y, entry.z)
        if ok:
            del self._key_index[key]
            self._size -= 1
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
        if len(query_coord) != 3:
            raise ValueError(f"Expected 3D query of length 3, got {len(query_coord)}.")
        qx = float(query_coord[0])
        qy = float(query_coord[1])
        qz = float(query_coord[2])

        nodes_visited = 0
        dist_evals = 0
        if k <= 0 or self._size == 0:
            return [], {"nodes_visited": 0, "dist_evals": 0}

        best: List[Tuple[float, StarMapEntry]] = []  # kept sorted ascending by d_sq
        worst_sq = float("inf")

        def _search(node: StarMapNode) -> None:
            nonlocal nodes_visited, dist_evals, worst_sq
            nodes_visited += 1

            children = node.children
            if children is None:
                for entry in node.entries:
                    dist_evals += 1
                    dx = entry.x - qx
                    dy = entry.y - qy
                    dz = entry.z - qz
                    d_sq = dx * dx + dy * dy + dz * dz
                    if len(best) < k:
                        best.append((d_sq, entry))
                        if len(best) == k:
                            best.sort(key=lambda item: item[0])
                            worst_sq = best[-1][0]
                    elif d_sq < worst_sq:
                        # Insertion into small sorted k-list without full re-sort overhead
                        best[-1] = (d_sq, entry)
                        idx = k - 1
                        while idx > 0 and best[idx][0] < best[idx - 1][0]:
                            best[idx], best[idx - 1] = best[idx - 1], best[idx]
                            idx -= 1
                        worst_sq = best[-1][0]
            else:
                # Compute scalar AABB distances inline and skip pruned octants before sorting
                cand: List[Tuple[float, StarMapNode]] = []
                for child in children:
                    if child.children is None and not child.entries:
                        continue
                    dx = child.min_x - qx if qx < child.min_x else (qx - child.max_x if qx > child.max_x else 0.0)
                    dy = child.min_y - qy if qy < child.min_y else (qy - child.max_y if qy > child.max_y else 0.0)
                    dz = child.min_z - qz if qz < child.min_z else (qz - child.max_z if qz > child.max_z else 0.0)
                    box_sq = dx * dx + dy * dy + dz * dz
                    if box_sq <= worst_sq:
                        cand.append((box_sq, child))
                if len(cand) > 1:
                    cand.sort(key=lambda item: item[0])
                for box_sq, child in cand:
                    if box_sq <= worst_sq:
                        _search(child)

        if self.root.min_dist_sq_xyz(qx, qy, qz) <= worst_sq:
            _search(self.root)

        if len(best) < k:
            best.sort(key=lambda item: item[0])
        return (
            [(math.sqrt(d_sq), entry) for d_sq, entry in best],
            {"nodes_visited": nodes_visited, "dist_evals": dist_evals},
        )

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
        return [self.query_nearest((float(pt[0]), float(pt[1]), float(pt[2])), k=k) for pt in arr]

    def query_radius(
        self, query_coord: Tuple[float, float, float], radius: float
    ) -> List[Tuple[float, StarMapEntry]]:
        """Return all entries within Euclidean distance <= radius."""
        qx = float(query_coord[0])
        qy = float(query_coord[1])
        qz = float(query_coord[2])
        r_sq = float(radius) ** 2
        hits: List[Tuple[float, StarMapEntry]] = []

        def _search(node: StarMapNode) -> None:
            if node.min_dist_sq_xyz(qx, qy, qz) > r_sq:
                return
            if node.children is None:
                for entry in node.entries:
                    dx = entry.x - qx
                    dy = entry.y - qy
                    dz = entry.z - qz
                    d_sq = dx * dx + dy * dy + dz * dz
                    if d_sq <= r_sq:
                        hits.append((math.sqrt(d_sq), entry))
            else:
                for child in node.children:
                    _search(child)

        _search(self.root)
        hits.sort(key=lambda item: item[0])
        return hits

    def save(self, path: str) -> None:
        """Persist the entire Octree Star-Map (bounds + all entries) to a JSON file."""
        data = {
            "center": list(self.center_tuple),
            "half_size": self.half_size,
            "capacity": self.capacity,
            "max_depth": self.max_depth,
            "entries": [
                {"coord": [e.x, e.y, e.z], "key": e.key, "payload": e.payload}
                for e in self._key_index.values()
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Octree3DStarMap":
        """Restore an Octree3DStarMap previously saved with .save(path)."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        c = data["center"]
        starmap = cls(
            center=(float(c[0]), float(c[1]), float(c[2])),
            half_size=float(data["half_size"]),
            capacity=int(data["capacity"]),
            max_depth=int(data["max_depth"]),
        )
        for item in data["entries"]:
            pt = item["coord"]
            starmap.insert((float(pt[0]), float(pt[1]), float(pt[2])), str(item["key"]), item["payload"])
        return starmap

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
