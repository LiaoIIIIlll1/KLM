"""Unit tests for KLM (Octree3DStarMap, 3D physics sim, and PyTorch KLM modules)."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.stage1_physics_3d import simulate_3d_bouncing_trajectories
from klm.octree_starmap import Octree3DStarMap

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestOctreeStarMap(unittest.TestCase):
    def test_exact_knn_matches_bruteforce(self) -> None:
        rng = np.random.default_rng(123)
        starmap = Octree3DStarMap(center=(0.0, 0.0, 0.0), half_size=10.0, capacity=4)
        pts = rng.uniform(-9.0, 9.0, size=(200, 3))
        for i, p in enumerate(pts):
            ok = starmap.insert(tuple(p.tolist()), f"node_{i}", i)
            self.assertTrue(ok)
        self.assertEqual(len(starmap), 200)

        for _ in range(20):
            q = rng.uniform(-9.0, 9.0, size=(3,))
            res = starmap.query_nearest(tuple(q.tolist()), k=5)
            got_ids = [entry.payload for _, entry in res]

            dists = np.linalg.norm(pts - q, axis=-1)
            expected_ids = np.argsort(dists)[:5].tolist()
            self.assertEqual(got_ids, expected_ids)

    def test_radius_query(self) -> None:
        starmap = Octree3DStarMap(half_size=5.0, capacity=2)
        starmap.insert((0.0, 0.0, 0.0), "origin", "O")
        starmap.insert((0.5, 0.0, 0.0), "near", "N")
        starmap.insert((3.0, 3.0, 3.0), "far", "F")
        hits = starmap.query_radius((0.0, 0.0, 0.0), radius=1.0)
        keys = [e.key for _, e in hits]
        self.assertEqual(keys, ["origin", "near"])


class TestPhysicsSimulator(unittest.TestCase):
    def test_3d_bounds_respected(self) -> None:
        trajs = simulate_3d_bouncing_trajectories(n_trajs=16, steps=60, box_xy=2.0)
        self.assertEqual(trajs.shape, (16, 60, 3))
        self.assertTrue(np.all(trajs[..., 2] >= -1e-5))
        self.assertTrue(np.all(np.abs(trajs[..., 0]) <= 2.0 + 1e-4))
        self.assertTrue(np.all(np.abs(trajs[..., 1]) <= 2.0 + 1e-4))


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestKLMPyTorch(unittest.TestCase):
    def test_householder_norm_preservation(self) -> None:
        from klm.block import householder_reflect

        torch.manual_seed(0)
        v = torch.randn(4, 10, 16)
        n = torch.randn(4, 10, 16)
        v_ref = householder_reflect(v, n)
        self.assertTrue(torch.allclose(v.norm(dim=-1), v_ref.norm(dim=-1), atol=1e-5))

    def test_minimal_klm3d_strict_causality(self) -> None:
        """Verify modifying future tokens produces 0.0 change in past outputs."""
        from klm.config import KLMConfig
        from klm.model import MinimalKLM3D

        torch.manual_seed(0)
        cfg = KLMConfig(vocab_size=32, d_sem=24, d_syn=8, rank=12, n_heads=4, n_loops=3)
        model = MinimalKLM3D(cfg).eval()

        x1 = torch.randint(0, 32, (2, 12))
        x2 = x1.clone()
        x2[:, 6:] = (x2[:, 6:] + 1) % 32

        with torch.no_grad():
            o1 = model(x1)["logits"]
            o2 = model(x2)["logits"]

        max_diff = (o1[:, :6, :] - o2[:, :6, :]).abs().max().item()
        self.assertLess(max_diff, 1e-5)

    def test_klm3d_backward_and_physics(self) -> None:
        from klm.config import KLMConfig
        from klm.losses import KLMPhysicsLoss, KLMTextLoss
        from klm.model import KLM3DPhysics, MinimalKLM3D

        cfg = KLMConfig(vocab_size=32, d_sem=24, d_syn=8, rank=12, n_heads=4, n_loops=2)
        model = MinimalKLM3D(cfg)
        x = torch.randint(0, 32, (2, 10))
        y = torch.randint(0, 32, (2, 10))
        out = model(x)
        loss = KLMTextLoss()(out, y, model.emb_sem.weight, model.emb_syn.weight)["loss"]
        loss.backward()
        self.assertIsNotNone(model.shared_block.alpha.grad)

        phys = KLM3DPhysics(d_hidden=12, n_heads=4, n_loops=2)
        pos = torch.randn(2, 10, 3).abs()
        pout = phys(pos)
        ploss = KLMPhysicsLoss()(pout, pos)["loss"]
        ploss.backward()
        self.assertIsNotNone(phys.shared_block.alpha.grad)


if __name__ == "__main__":
    unittest.main()
