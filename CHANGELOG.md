# Changelog

All notable changes to **KLM (Kinematic Language Model)** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/).

## [0.4.0] - 2026-12-26

### Added
- **Flash/SDPA Attention & Exact Incremental KV/Conv Caching** (`klm/block.py`, `klm/model.py`, `klm/patch.py`): replaced $O(T^2)$ `nn.MultiheadAttention` masks with `CausalSDPA` (`F.scaled_dot_product_attention(..., is_causal=True)`) and added `KLMBlockCache` (`conv_v_hist`, `prev_p_hat`, `kv`) across `MinimalKLM3D`, `KLMLatentTrajectory`, `KLM3DPhysics`, `ParallelPatchKLM`, and `HierarchicalPatchKLM`, verified to `< 1e-5` exact float32 equivalence against full-sequence forward passes in `tests/test_klm.py`.
- **Causal Surprise Gate Pathway** (`klm/block.py`, `klm/config.py`): added a 2-parameter strictly causal surprise gate driven by $s_t = 1 - \cos(p_{\text{obs}}[t], \hat{p}[t-1])$ (`use_surprise_gate=True`), resolving Stage 2B flat turn gating (`0.148` smooth vs `0.182` sharp semantic turn, `+23%`, zero penalty).
- **FiLM Boundary-Lookback Local Decoder** (`klm/patch.py`, `klm/config.py`): upgraded `HierarchicalPatchKLM` with FiLM context modulation (`ctx_film`), `CausalSDPA` local attention, `1/sqrt(d_tok)` embedding scaling, and configurable `local_ffn_dim` for exact 1:1 parameter parity (`86,883` vs `86,884`).
- **Dual-3D Star-Map Index & Octree Persistence/Deletion** (`klm/octree_starmap.py`, `klm/starmap_model.py`): added `Octree3DStarMap.remove(key)` (with subtree collapse), JSON `.save(path)` / `.load(path)`, `DualOctreeStarMap` ($3\text{D} \oplus 3\text{D}$ union index), and multi-map `KLMUnifiedStarMap(n_maps=2)`.
- **Shared Leak-Free Data Utilities** (`experiments/_data.py`): deduplicated dataset loading, tokenization, vocabulary building, and train-only TF-IDF/SVD manifold construction across Stage 2A/2B/2C/3 scripts.

### Changed
- **Allocation-Free Scalar `Octree3DStarMap`** (`klm/octree_starmap.py`): rewrote AABB pruning and squared-distance inner loops in scalar Python float arithmetic with empty-leaf skipping, achieving **`13.6×` faster queries** at `N=10,000` (`1,456.4 µs -> 106.9 µs/q`) and **`3.63×` real wall-clock speedup** over vectorized NumPy brute-force (`388.5 µs/q`).
- **Embedding Initialization & Fair Baselines** (`klm/model.py`, `klm/patch.py`, `experiments/stage2_text_tiny.py`, `experiments/stage2c_multitoken_klm.py`): applied `1/sqrt(d)` embedding scaling consistently across both KLM models and Transformer baselines; `MinimalKLM3D` v4 drops Stage 2A PPL by **-17.03** (`72.88 -> 55.85`, vs fair-init TF `54.22`) with sparse gates (`0.102`), and `HierarchicalPatchKLM` v4 drops Stage 2C PPL by **-9.19** (`65.56 -> 56.37`, vs fair-init 1T-TF `54.77`) while sustaining **`3.00×`–`3.24×`** throughput at `T=512` and `47.8 ms` / `90.8 ms` KV-cached 64-token generation.
- **Stage 3A Dual-3D Retrieval Gains**: `KLMUnifiedStarMap` (Dual-3D) raises Stage 3A coarse-to-fine Recall@5 from `12.5%` to **`14.1%`** and MRR from `0.0649` to **`0.0879`** (**`+35.4%`**, `1.96×` Transformer).
- **Stage 1 Physics 120-Step Rollout & Optional Gravity Purity**: `KLM3DPhysics` v4.2 lowers 120-step MSE from `0.2585` to **`0.2018`** (`6.2×` vs MLP, `0.00%` penetration, `22.0×` bounce gate) and exposes optional `w_acc_resid` in `KLMPhysicsLoss` (default `0.0` per ablation).

## [0.3.0] - 2026-12-26

### Added
- **First-class Multi-Token Patch library** (`klm/patch.py`): `PatchKLMBackbone`, `ParallelPatchKLM` (Mode 1), and `HierarchicalPatchKLM` (Mode 2) with strictly causal boundary-lookback local attention decoding and sinusoidal positional encoding.
- **First-class Continuous Manifold & Stage 3 Star-Map library** (`klm/model.py`, `klm/starmap_model.py`): promoted `KLMLatentTrajectory` into `klm` and added `KLMUnifiedStarMap`.
- **Enhanced `Octree3DStarMap`** (`klm/octree_starmap.py`): zero-retraining `update_payload()` hot-swap, `batch_query_nearest()`, `query_nearest_with_stats()` branch-and-bound pruning telemetry, and `stats()`.
- **End-to-end Stage 3 benchmark** (`experiments/stage3_unified_starmap.py` & `docs/Stage3_Unified_StarMap_Results.md`): TinyShakespeare 2,099-scene Octree retrieval (3A), 100 → 10,000 cold-fact zero-parameter scaling vs parametric memorizer wall + live hot-swap (3B), and 99.6% Octree pruning benchmark (3C).
- **Project engineering standards**: `pyproject.toml` (PEP 621 packaging + `ruff`/`pytest`), `klm/py.typed`, `.editorconfig`, `CONTRIBUTING.md`, `CHANGELOG.md`, `CITATION.cff`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, and GitHub PR/Issue templates.

### Fixed
- **CI YAML parse failure** (`.github/workflows/ci.yml`): quoted step names containing `: `, added `concurrency` cancellation, least-privilege `permissions`, and split fast `lint-and-test` from `benchmarks`.
- **Multi-loop velocity overshoot & gate saturation** (`klm/block.py`): upgraded `KLM3DBlock` to v3 with substep symplectic integration (`dt = 1 / n_loops`), intra-block strictly causal inertia error on Loop 1, residual fusion (`q_state + corr_feat`), learnable velocity damping, and fused output heads.
- **Stage 1 dead reflection gate & hover limit cycle** (`klm/model.py`, `klm/losses.py`): decoupled smooth velocity inertia from wall clearances, masked `loss_inertia` to smooth frames, introduced scale-invariant TOI penetration fraction, learnable 5-surface normal basis, and 2-pass inelastic Householder reflection (23.5× gate selectivity; 20/120/1000-step MSE beats parameter-matched MLP).
- **Stage 2B 2–5 step rollout dip**: eliminated V-shaped momentum overshoot; `KLMLatentTrajectory` now beats Transformer across 1-, 8-, and 16-step horizons with 14% fewer parameters.
- **Stage 2C Hierarchical cross-patch discontinuity**: replaced blind `<bos>` with exact preceding boundary tokens (`in_patches[:, :, -2:]`), dropping held-out PPL from `84.23` to `65.56` with `3.13×–4.04×` throughput at `T=512`.

## [0.2.0] - 2026-12-26

### Added
- Stage 2A real-text TinyShakespeare word benchmark (`experiments/stage2_text_tiny.py`).
- Stage 2B leak-free 24D continuous semantic manifold benchmark (`experiments/stage2b_latent_trajectory.py`).
- Initial Stage 2C Multi-Token Patch (`K=4`) experiment (`experiments/stage2c_multitoken_klm.py`).

## [0.1.0] - 2026-12-25

### Added
- Initial `KLMConfig`, `KLM3DBlock`, `MinimalKLM3D`, `KLM3DPhysics`, `KLMTextLoss`, `KLMPhysicsLoss`, and `Octree3DStarMap`.
- Stage 1 3D bouncing physics benchmark (`experiments/stage1_physics_3d.py`), Stage 3 Octree demo stub, unit tests, and architecture design doc.
