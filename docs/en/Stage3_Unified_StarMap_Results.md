# KLM Stage 3 Results: Continuous Semantic Evolution + Dual-3D Scalar Octree Star-Map

<p align="right">
  <strong>English</strong> | <a href="../Stage3_Unified_StarMap_Results.md">简体中文</a>
</p>

**Objective**: Connect `KLMUnifiedStarMap` (`KLMLatentTrajectory` v4 + metric-aligned single/dual 3D projectors) end-to-end with the allocation-free scalar `Octree3DStarMap` / `DualOctreeStarMap` to verify KLM's fourth core claim—**0% cold facts stored in weights, 100% continuous dynamics & 3D spatial routing**—across real text retrieval, 100 $\to$ 10,000 cold-fact scaling, live hot-swaps, JSON persistence, and real wall-clock speedup over NumPy brute-force.

---

## 1. Stage 3A: Real TinyShakespeare Unseen Scene Evolution + Dual-3D Octree Retrieval

All **2,099 strictly held-out unseen validation scenes** are indexed into `DualOctreeStarMap` ($6\text{D} = 3\text{D} \oplus 3\text{D}$ dual-Octree union index) with **0 added model parameters**. Parameter-matched `KLMUnifiedStarMap` (`11,177` params) and `TransformerStarMapBaseline` (`10,710` params) are trained identically with joint 1-step cosine kinematics + pairwise 6D MDS metric preservation + in-batch negative-distance InfoNCE loss.

| Model (External 2,099-Scene Octree, 0 Extra Params) | 1-Step Latent Cos | Pure 3D / Dual-3D R@20 | Coarse-to-Fine R@5 | Coarse-to-Fine R@20 | Coarse-to-Fine MRR | Mean Gate $g_t$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `KLMUnifiedStarMap + Single-3D` (v0.3.0) | 0.6060 | 8.6% | 12.5% | — | 0.0649 | 0.109 |
| **`KLMUnifiedStarMap + Dual-3D` (v0.4.0)** | **0.6068** | **6.2%** | **14.1%** | **18.8%** | **0.0879** | **0.124** |
| `TransformerStarMap + Dual-3D` | 0.4844 | 3.1% | 12.5% | 16.4% | 0.0448 | — |
| `Copy-Last + Dual-3D` | — | 3.9% | 11.7% | 18.0% | 0.0516 | — |

**Finding**: Upgrading from Single-3D to Dual-3D union indexing (~77 extra projection weights) lifts `KLMUnifiedStarMap` coarse-to-fine **MRR by `+35.4%`** (`0.0649 -> 0.0879`, **`1.96×`** parameter-matched Transformer `0.0448`) and Recall@5 to **`14.1%`**, while preserving **`0.6068`** 1-step cosine (`+0.1224` over Transformer) and a spontaneously sparse gate (`0.124`).

---

## 2. Stage 3B: Zero-Weight-Bloat Cold-Fact Scaling (100 $\to$ 10,000) vs Parametric Wall

A tiny `3,030`-parameter `KLMStarNavigator3D` is trained *strictly* on smooth 3D homing kinematics (never seeing any cold facts during training). Without adding a single parameter or taking a single gradient step, the external `Octree3DStarMap` is scaled across 8 semantic domain octants from `100` to `1,000` to `10,000` cold facts, compared against an equal-budget (`3,012` params) `FixedParamMemorizerMLP` trained specifically at each scale:

| External Cold-Fact Scale $N$ | `KLM + Octree` (Fixed `3,030` params, **0 retraining**) Top-5 | `Parametric MLP` (Fixed `3,012` params, trained) Top-5 | Interpretation |
| :---: | :---: | :---: | :--- |
| **100 facts** | **100.0%** | 98.0% | 800 payload bits fit inside ~3k weights (~6k-bit ceiling), confirming a well-trained baseline |
| **1,000 facts** | **100.0%** | 28.5% | 8,000 bits exceed the ~2 bit/param storage ceiling; parametric accuracy collapses |
| **10,000 facts** | **100.0%** | 10.5% | External Star-Map scales losslessly at zero parameter cost while dense memorization hits the wall |

### Zero-Retraining Live Injection, Hot-Swap & JSON Persistence Verification (10,001 Stars)

Injecting an unseen fact `brand_new_fact` into the 10,000-entry Octree at runtime, mutating it in-place via `update_payload(...)` (0 gradient updates), and round-tripping through `.save(path)` / `Octree3DStarMap.load(path)`:
- **Before hot-swap (instant Top-1 hit)**: `[brand_new_fact] Original Payload: KLM v0.4 launched!`
- **After hot-swap & JSON disk reload (instant Top-1 hit)**: `[brand_new_fact] Hot-Swapped Payload: 0 gradient steps needed! (reloaded_len=10,001)`

---

## 3. Stage 3C: Scalar `Octree3DStarMap` Pruning & Wall-Clock Speedup vs NumPy Brute-Force ($k=5$)

In v0.4.0, `Octree3DStarMap`'s AABB pruning and squared-distance inner loops are rewritten in **allocation-free pure Python float scalars** with empty-leaf skipping, preserving 100% exact kNN equivalence while delivering an order-of-magnitude real wall-clock leap:

| Star-Map Size $N$ | Exact kNN Mean Evals | Space Pruned | v0.3.0 Latency | **v0.4.0 Scalar Octree** | Vectorized NumPy Brute-Force $O(N)$ | **Real Wall-Clock Speedup vs NumPy** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 100 | 23.5 / 100 | 76.5% | 542.8 µs/q | **41.9 µs/q** | 36.3 µs/q | 0.87× |
| 500 | 31.8 / 500 | 93.7% | 927.3 µs/q | **73.1 µs/q** | 44.7 µs/q | 0.61× |
| 2,000 | 40.2 / 2,000 | 98.0% | 1,059.5 µs/q | **71.7 µs/q** | 119.5 µs/q | **1.67× faster** |
| **10,000** | **35.8 / 10,000** | **99.6%** | 1,456.4 µs/q | **106.9 µs/q (`13.6×` faster)** | 388.5 µs/q | **`3.63× faster`** |

Scaling the Star-Map **100×** (`100 -> 10,000`) increases distance evaluations only from `23.5` to `35.8` (**`99.6%`** pruned). The pure-Python scalar Octree crosses over vectorized NumPy brute-force before `N = 2,000` and reaches **`106.9 µs/q`** at `N = 10,000`—**`13.6×` faster** than v0.3.0 and **`3.63×` faster** in real wall-clock time than C-backed NumPy brute-force scanning.
