"""Comprehensive unit tests for KLM v0.4.0 (Octree, persistence, causality, KV-cache equivalence, physics, StarMap)."""

import os
import sys
import tempfile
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
        pts = rng.uniform(-9.0, 9.0, size=(250, 3))
        for i, p in enumerate(pts):
            ok = starmap.insert((float(p[0]), float(p[1]), float(p[2])), f"node_{i}", i)
            self.assertTrue(ok)
        self.assertEqual(len(starmap), 250)

        for _ in range(25):
            q = rng.uniform(-9.0, 9.0, size=(3,))
            res, stats = starmap.query_nearest_with_stats((float(q[0]), float(q[1]), float(q[2])), k=5)
            got_ids = [entry.payload for _, entry in res]
            dists = np.linalg.norm(pts - q, axis=-1)
            expected_ids = np.argsort(dists)[:5].tolist()
            self.assertEqual(got_ids, expected_ids)
            self.assertLessEqual(stats["dist_evals"], 250)

    def test_radius_hotswap_remove_and_persistence(self) -> None:
        starmap = Octree3DStarMap(half_size=5.0, capacity=2)
        starmap.insert((0.0, 0.0, 0.0), "origin", "O")
        starmap.insert((0.5, 0.0, 0.0), "near", "N")
        starmap.insert((3.0, 3.0, 3.0), "far", "F")
        hits = starmap.query_radius((0.0, 0.0, 0.0), radius=1.0)
        self.assertEqual([e.key for _, e in hits], ["origin", "near"])

        self.assertTrue(starmap.update_payload("near", "N_updated"))
        self.assertFalse(starmap.update_payload("missing", "X"))

        with tempfile.NamedTemporaryFile(suffix=".json") as tmpf:
            starmap.save(tmpf.name)
            reloaded = Octree3DStarMap.load(tmpf.name)
        self.assertEqual(len(reloaded), 3)
        top = reloaded.query_nearest((0.49, 0.0, 0.0), k=1)[0][1]
        self.assertEqual(top.payload, "N_updated")

        self.assertTrue(reloaded.remove("near"))
        self.assertFalse(reloaded.remove("near"))
        self.assertEqual(len(reloaded), 2)
        top2 = reloaded.query_nearest((0.49, 0.0, 0.0), k=1)[0][1]
        self.assertEqual(top2.key, "origin")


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

        v_el = inelastic_householder_reflect(v, n, torch.ones(4, 10, 1))
        self.assertTrue(torch.allclose(v_ref, v_el, atol=1e-5))

        r = torch.full((4, 10, 1), 0.85)
        v_inel = inelastic_householder_reflect(v, n, r)
        n_u = torch.nn.functional.normalize(n, dim=-1, eps=1e-6)
        v_tan = v - (v * n_u).sum(dim=-1, keepdim=True) * n_u
        v_inel_tan = v_inel - (v_inel * n_u).sum(dim=-1, keepdim=True) * n_u
        self.assertTrue(torch.allclose(v_tan, v_inel_tan, atol=1e-5))

    def test_minimal_klm3d_strict_causality(self) -> None:
        """Verify modifying future tokens produces 0.0 change in past outputs (including surprise gate)."""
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
        """Verify KLMLatentTrajectory has zero future leakage across multi-loop substeps & surprise gate."""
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
        cfg = PatchKLMConfig(
            vocab_size=32, patch_size=4, d_tok=16, d_sem=16, d_syn=8, n_heads=4, local_heads=4, n_loops=2
        )
        par = ParallelPatchKLM(cfg).eval()
        hier = HierarchicalPatchKLM(cfg).eval()

        seq1 = torch.randint(0, 32, (2, 20))
        seq2 = seq1.clone()
        seq2[:, 12:] = (seq2[:, 12:] + 1) % 32

        in1, tgt1 = seq1[:, :-4].reshape(2, 4, 4), seq1[:, 4:].reshape(2, 4, 4)
        in2 = seq2[:, :-4].reshape(2, 4, 4)

        with torch.no_grad():
            p1 = par(in1)["logits"]
            p2 = par(in2)["logits"]
            self.assertLess((p1[:, :3, :, :] - p2[:, :3, :, :]).abs().max().item(), 1e-5)

            tgt_mut = tgt1.clone()
            tgt_mut[:, :, 2:] = (tgt_mut[:, :, 2:] + 1) % 32
            h1 = hier(in1, tgt1)["logits"]
            h2 = hier(in1, tgt_mut)["logits"]
            self.assertLess((h1[:, :, :2, :] - h2[:, :, :2, :]).abs().max().item(), 1e-5)

            gen_p = par.generate(in1[:, :2, :], max_new_patches=3, temperature=0.0)
            gen_h = hier.generate(in1[:, :2, :], max_new_patches=3, temperature=0.0)
            self.assertEqual(gen_p.shape, (2, 20))
            self.assertEqual(gen_h.shape, (2, 20))

    def test_incremental_kv_cache_exact_equivalence(self) -> None:
        """Verify KV/Conv-cached incremental stepping matches full-sequence forward to float32 precision."""
        from klm.config import KLMConfig, PatchKLMConfig
        from klm.model import KLMLatentTrajectory, MinimalKLM3D
        from klm.patch import ParallelPatchKLM

        torch.manual_seed(7)
        # 1. MinimalKLM3D
        m_cfg = KLMConfig(vocab_size=32, d_sem=24, d_syn=8, rank=12, n_heads=4, n_loops=2)
        m = MinimalKLM3D(m_cfg).eval()
        x = torch.randint(0, 32, (2, 10))
        with torch.no_grad():
            full_logits = m(x)["logits"]
            out = m(x[:, :6], return_caches=True)
            caches, prev_p = out["caches"], out["last_p_sem"]
            step_outs = [out["logits"]]
            for t in range(6, 10):
                out = m(x[:, t : t + 1], caches=caches, prev_p_sem=prev_p, start_pos=t, return_caches=True)
                caches, prev_p = out["caches"], out["last_p_sem"]
                step_outs.append(out["logits"])
            inc_logits = torch.cat(step_outs, dim=1)
        self.assertLess((full_logits - inc_logits).abs().max().item(), 1e-5)

        # 2. KLMLatentTrajectory
        lat_m = KLMLatentTrajectory(d_sem=16, d_syn=8, n_heads=4, n_loops=2).eval()
        p_seq = torch.nn.functional.normalize(torch.randn(2, 10, 16), dim=-1)
        with torch.no_grad():
            full_p = lat_m(p_seq)["p_pred"]
            lo = lat_m(p_seq[:, :6], return_caches=True)
            lc, lp = lo["caches"], lo["last_p"]
            p_steps = [lo["p_pred"]]
            for t in range(6, 10):
                lo = lat_m(p_seq[:, t : t + 1], caches=lc, prev_p=lp, start_pos=t, return_caches=True)
                lc, lp = lo["caches"], lo["last_p"]
                p_steps.append(lo["p_pred"])
            inc_p = torch.cat(p_steps, dim=1)
        self.assertLess((full_p - inc_p).abs().max().item(), 1e-5)

        # 3. ParallelPatchKLM & HierarchicalPatchKLM
        pcfg = PatchKLMConfig(vocab_size=32, patch_size=4, d_tok=16, d_sem=16, d_syn=8, n_heads=4, local_heads=4, n_loops=2)
        pm = ParallelPatchKLM(pcfg).eval()
        patches = torch.randint(0, 32, (2, 8, 4))
        with torch.no_grad():
            full_pl = pm(patches)["logits"]
            po = pm(patches[:, :5], return_caches=True)
            pc, pp = po["caches"], po["last_p_sem"]
            pl_steps = [po["logits"]]
            for n in range(5, 8):
                po = pm(patches[:, n : n + 1], caches=pc, prev_p_sem=pp, start_pos=n, return_caches=True)
                pc, pp = po["caches"], po["last_p_sem"]
                pl_steps.append(po["logits"])
            inc_pl = torch.cat(pl_steps, dim=1)
        self.assertLess((full_pl - inc_pl).abs().max().item(), 1e-5)

        # 4. HierarchicalPatchKLM greedy generate cached vs uncached exact match
        from klm.patch import HierarchicalPatchKLM

        hm = HierarchicalPatchKLM(pcfg).eval()
        prompt_p = patches[:1, :4, :]
        with torch.no_grad():
            gen_cached = hm.generate(prompt_p, max_new_patches=3, temperature=0.0)
            # Manual uncached reference
            ref_p = prompt_p.clone()
            for _ in range(3):
                ctx_last = hm.backbone(ref_p)[0][:, -1:, :]
                loc = ref_p[:, -1:, -2:]
                slots = []
                for _s in range(4):
                    nxt = hm._decode_local(ctx_last, loc)[:, 0, -1, :].argmax(dim=-1, keepdim=True)
                    slots.append(nxt)
                    loc = torch.cat([loc, nxt.unsqueeze(1)], dim=2)
                ref_p = torch.cat([ref_p, torch.cat(slots, dim=1).unsqueeze(1)], dim=1)
        self.assertTrue(torch.equal(gen_cached, ref_p.reshape(1, -1)))

        # 5. KLM3DPhysics KV-cached rollout vs uncached rollout exact match (within max_context)
        from klm.model import KLM3DPhysics, causal_diff

        phys = KLM3DPhysics(d_hidden=12, n_heads=4, n_loops=2, floor_z=0.0, box_xy=2.0).eval()
        init_pos = torch.randn(2, 4, 3).abs() + 0.5
        with torch.no_grad():
            roll_cached = phys.rollout(init_pos, steps=6, max_context=16)
            traj_ref = init_pos.clone()
            vel_ref = causal_diff(init_pos)
            for _ in range(6):
                ro = phys(traj_ref, vel_seq=vel_ref)
                traj_ref = torch.cat([traj_ref, ro["pos_pred"][:, -1:, :]], dim=1)
                vel_ref = torch.cat([vel_ref, ro["vel_pred"][:, -1:, :]], dim=1)
        self.assertLess((roll_cached - traj_ref).abs().max().item(), 1e-5)

    def test_klm3d_backward_physics_and_dual_starmap(self) -> None:
        from klm.config import KLMConfig
        from klm.losses import KLMPhysicsLoss, KLMTextLoss
        from klm.model import KLM3DPhysics, MinimalKLM3D
        from klm.starmap_model import DualOctreeStarMap, KLMUnifiedStarMap

        cfg = KLMConfig(vocab_size=32, d_sem=24, d_syn=8, rank=12, n_heads=4, n_loops=2)
        model = MinimalKLM3D(cfg)
        x = torch.randint(0, 32, (2, 10))
        y = torch.randint(0, 32, (2, 10))
        out = model(x)
        loss = KLMTextLoss()(out, y, model.emb_sem.weight, model.emb_syn.weight)["loss"]
        loss.backward()
        self.assertIsNotNone(model.shared_block.alpha.grad)
        self.assertIsNotNone(model.shared_block.surprise_gate_gain.grad)

        phys = KLM3DPhysics(d_hidden=12, n_heads=4, n_loops=2, floor_z=0.0, box_xy=2.0)
        pos = torch.randn(2, 10, 3).abs()
        pout = phys(pos)
        ploss = KLMPhysicsLoss()(pout, pos, input_pos=pos)["loss"]
        ploss.backward()
        self.assertIsNotNone(phys.base_acc.grad)
        self.assertIsNotNone(phys.shared_block.alpha.grad)

        roll = phys.rollout(pos[:, :4, :], steps=8)
        self.assertEqual(roll.shape, (2, 12, 3))
        self.assertTrue(torch.all(roll[:, 4:, 2] >= -1e-5))

        # End-to-end Dual-3D StarMap forward + retrieval smoke test
        sm_model = KLMUnifiedStarMap(d_sem=16, d_syn=8, n_heads=4, n_loops=2, n_maps=2)
        lat = torch.nn.functional.normalize(torch.randn(12, 16), dim=-1)
        dmap = DualOctreeStarMap(half_size=10.0, capacity=4)
        coords = sm_model.index_dual_latents(dmap, lat, [f"k_{i}" for i in range(12)], list(range(12)))
        self.assertEqual(coords.shape, (12, 2, 3))
        self.assertEqual(len(dmap), 12)
        hits = dmap.query_union(
            (float(coords[0, 0, 0]), float(coords[0, 0, 1]), float(coords[0, 0, 2])),
            (float(coords[0, 1, 0]), float(coords[0, 1, 1]), float(coords[0, 1, 2])),
            k_each=4,
        )
        self.assertEqual(hits[0][1].key, "k_0")


if __name__ == "__main__":
    unittest.main()
