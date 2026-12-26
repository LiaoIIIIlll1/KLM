"""Comprehensive unit tests for KLM v3 (Octree3DStarMap, 3D physics, strict causality, PatchKLM, StarMap)."""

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
            res, stats = starmap.query_nearest_with_stats(tuple(q.tolist()), k=5)
            got_ids = [entry.payload for _, entry in res]
            dists = np.linalg.norm(pts - q, axis=-1)
            expected_ids = np.argsort(dists)[:5].tolist()
            self.assertEqual(got_ids, expected_ids)
            self.assertLessEqual(stats["dist_evals"], 200)

    def test_radius_query_and_hotswap(self) -> None:
        starmap = Octree3DStarMap(half_size=5.0, capacity=2)
        starmap.insert((0.0, 0.0, 0.0), "origin", "O")
        starmap.insert((0.5, 0.0, 0.0), "near", "N")
        starmap.insert((3.0, 3.0, 3.0), "far", "F")
        hits = starmap.query_radius((0.0, 0.0, 0.0), radius=1.0)
        self.assertEqual([e.key for _, e in hits], ["origin", "near"])

        self.assertTrue(starmap.update_payload("near", "N_updated"))
        self.assertFalse(starmap.update_payload("missing", "X"))
        top = starmap.query_nearest((0.49, 0.0, 0.0), k=1)[0][1]
        self.assertEqual(top.payload, "N_updated")


class TestPhysicsSimulator(unittest.TestCase):
    def test_3d_bounds_respected(self) -> None:
        trajs = simulate_3d_bouncing_trajectories(n_trajs=16, steps=60, box_xy=2.0)
        self.assertEqual(trajs.shape, (16, 60, 3))
        self.assertTrue(np.all(trajs[..., 2] >= -1e-5))
        self.assertTrue(np.all(np.abs(trajs[..., 0]) <= 2.0 + 1e-4))
        self.assertTrue(np.all(np.abs(trajs[..., 1]) <= 2.0 + 1e-4))


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestKLMPyTorch(unittest.TestCase):
    def test_householder_and_inelastic_reflection(self) -> None:
        from klm.block import householder_reflect, inelastic_householder_reflect

        torch.manual_seed(0)
        v = torch.randn(4, 10, 16)
        n = torch.randn(4, 10, 16)
        v_ref = householder_reflect(v, n)
        self.assertTrue(torch.allclose(v.norm(dim=-1), v_ref.norm(dim=-1), atol=1e-5))

        # Restitution = 1.0 must match exact Householder reflection identically
        v_el = inelastic_householder_reflect(v, n, torch.ones(4, 10, 1))
        self.assertTrue(torch.allclose(v_ref, v_el, atol=1e-5))

        # Tangential component must be preserved exactly for r < 1
        r = torch.full((4, 10, 1), 0.85)
        v_inel = inelastic_householder_reflect(v, n, r)
        n_u = torch.nn.functional.normalize(n, dim=-1, eps=1e-6)
        v_tan = v - (v * n_u).sum(dim=-1, keepdim=True) * n_u
        v_inel_tan = v_inel - (v_inel * n_u).sum(dim=-1, keepdim=True) * n_u
        self.assertTrue(torch.allclose(v_tan, v_inel_tan, atol=1e-5))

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

    def test_latent_trajectory_strict_causality(self) -> None:
        """Verify KLMLatentTrajectory has zero future leakage across multi-loop substeps."""
        from klm.model import KLMLatentTrajectory

        torch.manual_seed(1)
        model = KLMLatentTrajectory(d_sem=16, d_syn=8, n_heads=4, n_loops=2).eval()
        p1 = torch.nn.functional.normalize(torch.randn(2, 12, 16), dim=-1)
        p2 = p1.clone()
        p2[:, 6:, :] = torch.nn.functional.normalize(torch.randn(2, 6, 16), dim=-1)

        with torch.no_grad():
            o1 = model(p1)["p_pred"]
            o2 = model(p2)["p_pred"]

        self.assertLess((o1[:, :6, :] - o2[:, :6, :]).abs().max().item(), 1e-5)

    def test_patch_klm_strict_causality_and_generation(self) -> None:
        """Verify ParallelPatchKLM and HierarchicalPatchKLM have strict causality (patch & intra-patch)."""
        from klm.config import PatchKLMConfig
        from klm.patch import HierarchicalPatchKLM, ParallelPatchKLM

        torch.manual_seed(2)
        cfg = PatchKLMConfig(vocab_size=32, patch_size=4, d_tok=16, d_sem=16, d_syn=8, n_heads=4, local_heads=4, n_loops=2)
        par = ParallelPatchKLM(cfg).eval()
        hier = HierarchicalPatchKLM(cfg).eval()

        seq1 = torch.randint(0, 32, (2, 20))  # 5 patches of K=4
        seq2 = seq1.clone()
        # Mutate patch 3 onward -> predictions for patches 0..2 (in_patches[:, :3]) must match!
        seq2[:, 12:] = (seq2[:, 12:] + 1) % 32

        in1, tgt1 = seq1[:, :-4].reshape(2, 4, 4), seq1[:, 4:].reshape(2, 4, 4)
        in2, tgt2 = seq2[:, :-4].reshape(2, 4, 4), seq2[:, 4:].reshape(2, 4, 4)

        with torch.no_grad():
            p1 = par(in1)["logits"]
            p2 = par(in2)["logits"]
            self.assertLess((p1[:, :3, :, :] - p2[:, :3, :, :]).abs().max().item(), 1e-5)

            # For HierarchicalPatchKLM: mutating tgt_patches[:, :, 2:] must NOT change logits for slots 0..1!
            tgt_mut = tgt1.clone()
            tgt_mut[:, :, 2:] = (tgt_mut[:, :, 2:] + 1) % 32
            h1 = hier(in1, tgt1)["logits"]
            h2 = hier(in1, tgt_mut)["logits"]
            self.assertLess((h1[:, :, :2, :] - h2[:, :, :2, :]).abs().max().item(), 1e-5)

            # Verify autoregressive generate shapes
            gen_p = par.generate(in1[:, :2, :], max_new_patches=3, temperature=0.0)
            gen_h = hier.generate(in1[:, :2, :], max_new_patches=3, temperature=0.0)
            self.assertEqual(gen_p.shape, (2, 20))
            self.assertEqual(gen_h.shape, (2, 20))

    def test_klm3d_backward_physics_and_starmap(self) -> None:
        from klm.config import KLMConfig
        from klm.losses import KLMPhysicsLoss, KLMTextLoss
        from klm.model import KLM3DPhysics, MinimalKLM3D
        from klm.starmap_model import KLMUnifiedStarMap

        cfg = KLMConfig(vocab_size=32, d_sem=24, d_syn=8, rank=12, n_heads=4, n_loops=2)
        model = MinimalKLM3D(cfg)
        x = torch.randint(0, 32, (2, 10))
        y = torch.randint(0, 32, (2, 10))
        out = model(x)
        loss = KLMTextLoss()(out, y, model.emb_sem.weight, model.emb_syn.weight)["loss"]
        loss.backward()
        self.assertIsNotNone(model.shared_block.alpha.grad)

        phys = KLM3DPhysics(d_hidden=12, n_heads=4, n_loops=2, floor_z=0.0, box_xy=2.0)
        pos = torch.randn(2, 10, 3).abs()
        pout = phys(pos)
        ploss = KLMPhysicsLoss()(pout, pos, input_pos=pos)["loss"]
        ploss.backward()
        self.assertIsNotNone(phys.base_acc.grad)
        self.assertIsNotNone(phys.shared_block.alpha.grad)

        # Phase-space rollout bounds check
        roll = phys.rollout(pos[:, :4, :], steps=8)
        self.assertEqual(roll.shape, (2, 12, 3))
        self.assertTrue(torch.all(roll[:, 4:, 2] >= -1e-5))

        # End-to-end Stage 3 StarMap forward + retrieval smoke test
        sm_model = KLMUnifiedStarMap(d_sem=16, d_syn=8, n_heads=4, n_loops=2)
        lat = torch.nn.functional.normalize(torch.randn(10, 16), dim=-1)
        tree = Octree3DStarMap(half_size=10.0, capacity=4)
        sm_model.index_latents(tree, lat, [f"k_{i}" for i in range(10)], list(range(10)))
        coords, hits = sm_model.navigate_and_retrieve(lat[:5].unsqueeze(0), tree, k=3)
        self.assertEqual(coords.shape, (1, 3))
        self.assertEqual(len(hits[0]), 3)


if __name__ == "__main__":
    unittest.main()
