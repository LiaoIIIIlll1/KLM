# Changelog

All notable changes to **KLM (Kinematic Language Model)** are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/).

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
