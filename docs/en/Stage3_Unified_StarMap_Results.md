# KLM Stage 3 Results: Continuous Semantic Evolution + External 3D Octree Star-Map

<p align="right">
  <strong>English</strong> | <a href="../Stage3_Unified_StarMap_Results.md">简体中文</a>
</p>

**Objective**: Connect `KLMUnifiedStarMap` (`KLMLatentTrajectory` + metric-aligned 3D projector) end-to-end with `Octree3DStarMap` to empirically verify KLM's fourth core claim—**0% cold facts stored in weights, 100% continuous dynamics & 3D spatial routing**—across real text retrieval, 100 $\to$ 10,000 cold-fact scaling, live zero-retraining hot-swaps, and $O(\log N)$ spatial pruning.

---

## 1. Stage 3A: Real TinyShakespeare Unseen Scene Evolution + Octree Retrieval

All **2,099 strictly held-out unseen validation scenes** are indexed into `Octree3DStarMap` with **0 added model parameters**. Parameter-matched `KLMUnifiedStarMap` (`11,100` params) and `TransformerStarMapBaseline` (`10,635` params) are trained identically with joint 1-step cosine kinematics + pairwise 3D MDS metric preservation + in-batch negative-distance InfoNCE loss.

| Model (External 2,099-Scene Octree, 0 Extra Params) | 1-Step Latent Cos | Pure 3D Octree R@20 | Octree Coarse-to-Fine (Top-64) R@5 | Coarse-to-Fine MRR | Mean Gate $g_t$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`KLMUnifiedStarMap + Octree`** | **0.6060** | **8.6%** | **12.5%** | **0.0649** | **0.109** |
| `TransformerStarMap + Octree` | 0.4789 | 3.9% | 9.4% | 0.0453 | — |
| `Copy-Last + Octree` | — | 3.9% | 12.5% | 0.0493 | — |

**Finding**: Under joint trajectory + 3D spatial alignment training, KLM widens its lead over Transformer by **`+0.1271`** in 1-step continuous cosine, achieves **`2.2×`** pure-3D Octree Recall@20, and outperforms by **`+43%`** in coarse-to-fine MRR with a spontaneously sparse gate (`0.109`).

---

## 2. Stage 3B: Zero-Weight-Bloat Cold-Fact Scaling (100 $\to$ 10,000) vs Parametric Wall

A tiny `3,028`-parameter `KLMStarNavigator3D` is trained *strictly* on smooth 3D homing kinematics (never seeing any cold facts during training). Without adding a single parameter or taking a single gradient step, the external `Octree3DStarMap` is scaled across 8 semantic domain octants from `100` to `1,000` to `10,000` cold facts, compared against an equal-budget (`3,012` params) `FixedParamMemorizerMLP` trained specifically at each scale:

| External Cold-Fact Scale $N$ | `KLM + Octree` (Fixed `3,028` params, **0 retraining**) Top-5 | `Parametric MLP` (Fixed `3,012` params, trained) Top-5 | Interpretation |
| :---: | :---: | :---: | :--- |
| **100 facts** | **100.0%** | 97.0% | 800 payload bits fit inside ~3k weights (~6k-bit ceiling), confirming a well-trained baseline |
| **1,000 facts** | **100.0%** | 22.0% | 8,000 bits exceed the ~2 bit/param storage ceiling; parametric accuracy collapses |
| **10,000 facts** | **100.0%** | 14.0% | External Star-Map scales losslessly at zero parameter cost while dense memorization hits the wall |

### Zero-Retraining Live Injection & Hot-Swap Verification (10,001 Stars)

Injecting an unseen fact `brand_new_fact` into the 10,000-entry Octree at runtime and mutating it in-place via `update_payload(...)` (0 gradient updates):
- **Before hot-swap (instant Top-1 hit)**: `[brand_new_fact] Original Payload: KLM v3 launched!`
- **After hot-swap (instant Top-1 hit)**: `[brand_new_fact] Hot-Swapped Payload: 0 gradient steps needed!`

---

## 3. Stage 3C: Exact `Octree3DStarMap` Branch-and-Bound Pruning ($k=5$)

| Star-Map Size $N$ | Brute-Force Distance Evals $O(N)$ | Octree Exact kNN Mean Evals | Space Pruned | Tree Depth | Mean Latency (Pure Python) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 100 | 100 | 24.5 | 75.5% | 2 | 542.8 µs |
| 500 | 500 | 30.0 | 94.0% | 3 | 927.3 µs |
| 2,000 | 2,000 | 39.4 | 98.0% | 4 | 1,059.5 µs |
| **10,000** | 10,000 | **37.2** | **99.6%** | 5 | 1,456.4 µs |

While remaining **100% mathematically identical to exact brute-force kNN** (verified by unit tests), scaling the Star-Map **100×** (`100 -> 10,000`) increases distance evaluations only from `24.5` to `37.2`, pruning **`99.6%`** of the 3D search space.
