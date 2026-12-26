# KLM (Kinematic Language Model)

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/LiaoIIIIlll1/KLM/actions/workflows/ci.yml"><img src="https://github.com/LiaoIIIIlll1/KLM/actions/workflows/ci.yml/badge.svg" alt="CI & Benchmarks"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License: MIT"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/badge/code%20style-ruff-000000.svg" alt="Code style: ruff"></a>
</p>

**KLM (Kinematic Language Model)** is a lightweight PyTorch architecture that unifies **text/semantic generation** and **3D physical dynamics** as continuous-space kinematic trajectory prediction.

Instead of relying on heavy $8d^2$ feed-forward layers to memorize static token patterns and cold facts, KLM explicitly separates **smooth inertial extrapolation**, **sharp collision/turn reflection**, **drift-free symplectic integration**, and **external 3D spatial memory**:

1. **High-Frequency Function-Word Jitter $\to$ 3D Orthogonal Decoupling + Multi-Token Patching**:
   Substantive semantics / 3D positions evolve along a smooth main manifold (`d_sem`), while function words and syntax act on an orthogonal channel (`d_syn`). Bundling $K=4$ consecutive tokens into phrase-level patches absorbs intra-phrase jitter and cuts global attention cost by $K^2 = 16\times$.
2. **Blurry Collisions & Logical Turns $\to$ Generalized Householder Reflection Impulse**:
   Error-Correction Attention outputs a reflection gate $g_t \in [0, 1]$ and unit normal $n_t$, executing $v_{\text{ref}} = v - (1 + r)(v \cdot n)n$ for crisp single-step rebounds while preserving tangential momentum (and exact $\|v\|_2$ norm when $r = 1$).
3. **Autoregressive Rollout Drift $\to$ Substep Symplectic Integration + Manifold Snapping**:
   `KLM3DBlock` v3 uses substep symplectic integration ($\Delta t = 1/L$) with strictly causal Loop-1 inertia error $e_t = p_t - \hat{p}_{t-1}$ and learnable velocity damping, paired with phase-space TOI bounce physics in 3D and per-step manifold snapping in text.
4. **Information-Theoretic ~2 bit/param Cold-Fact Wall $\to$ External `Octree3DStarMap`**:
   Model weights store **0% cold facts** and 100% dynamics + 3D navigation. Cold knowledge lives in an external, exact-kNN 3D Octree Star-Map supporting unbounded zero-parameter scaling and live zero-retraining hot-swaps.

## Architecture Overview

```mermaid
flowchart LR
    In["Input Sequence (3D Coords / Latent Chunks / K=4 Patches)"] --> Split["Orthogonal Split: p_sem + h_syn"]
    Split --> Inertia["Step A: Causal InertiaNet + Velocity Damping"]
    Inertia --> Err["Causal Past Error e_t = p_obs[t] - p_hat[t-1]"]
    Err --> Attn["Step B: Error-Correction Attention + Residual Skip"]
    Attn --> Ref["Step C: Householder Reflection v' = v - (1+r)(v·n)n"]
    Ref --> Symp["Step D: Substep Symplectic Update p_next = p + dt * v_next"]
    Symp --> Out1["3D Physics Rollout / Patch Local Decoder"]
    Symp --> Out2["3D StarMap Projector -> Octree3DStarMap (0-Param Memory)"]
```

## Benchmark Summary (KLM v0.3.0)

All comparisons use strictly aligned parameter budgets, zero validation leakage, and automated CI verification:

| Stage | Task & Baseline | Params (KLM vs Baseline) | Key Empirical Results | Detailed Report |
| :--- | :--- | :---: | :--- | :---: |
| **Stage 1 (v4.1)** | 3D Gravity + 5-Wall Bounce (1,000-step rollout) | `2,756` vs `2,870` (MLP) | Beats MLP at 20 / 120 / 1,000 steps (`0.038 / 0.259 / 1.496` vs `0.322 / 1.451 / 1.793`), `0.00%` floor penetration, **`23.5×`** Dirac-like bounce gate (`0.038` vs `0.889`), learns all 5 surface normals to `~0.999` from scratch | [EN](docs/en/Stage1_Physics_Results.md) / [中文](docs/Stage1_Physics_Results.md) |
| **Stage 2A (v3)** | TinyShakespeare Single-Token LM (512 vocab) | `81,473` vs `80,240` (TF) | Cuts single-token PPL from `92.76` to **`72.88`** (vs TF `60.53`), with monotonic gate ordering (`content 0.871 < function 0.918 < turn 0.961`) | [EN](docs/en/Stage2_Text_and_Latent_Results.md) / [中文](docs/Stage2_Text_and_Latent_Results.md) |
| **Stage 2B (v2)** | TinyShakespeare 24D Continuous Semantic Manifold | `9,913` vs `11,496` (TF) | **Beats Transformer across every horizon with 14% fewer params**: 1-step `0.6025` vs `0.5550`, 8-step `0.1577` vs `0.1510`, 16-step `0.1172` vs `0.1027`; spontaneous gate **`0.117`** (zero penalty) | [EN](docs/en/Stage2_Text_and_Latent_Results.md) / [中文](docs/Stage2_Text_and_Latent_Results.md) |
| **Stage 2C (v2.1)** | Multi-Token Patch ($K=4$: Parallel & Hierarchical) | M1: `64.9k` vs `71.1k`<br>M2: `84.9k` vs `86.9k` | M1 matches `ParallelPatchTF` (`99.47` vs `98.36`) with 9% fewer params; M2 slashes PPL from `84.23` to **`65.56`**; reaches **`3.13×` (Hierarchical) / `4.04×` (Parallel)** throughput vs 1-token TF at `T=512` | [EN](docs/en/Stage2_Text_and_Latent_Results.md) / [中文](docs/Stage2_Text_and_Latent_Results.md) |
| **Stage 3 (v1.1)** | Continuous Evolution + External `Octree3DStarMap` | 3A: `11.1k` vs `10.6k`<br>3B: `3.03k` vs `3.01k` | 3A unseen-scene 1-step cos `0.6060` vs `0.4789` (`2.2×` pure-3D R@20); 3B holds **`100.0%`** Top-5 across `100 → 10,000` cold facts with **0 added weights** (MLP drops `97% → 14%`) + live hot-swap; 3C prunes **`99.6%`** of 3D space at 10k nodes | [EN](docs/en/Stage3_Unified_StarMap_Results.md) / [中文](docs/Stage3_Unified_StarMap_Results.md) |

## Repository Structure

```text
KLM/
├── .github/
│   ├── workflows/ci.yml                        # Fast Lint/Test gate + Stage 1–3 benchmark CI
│   ├── PULL_REQUEST_TEMPLATE.md                # Standard PR verification checklist
│   └── ISSUE_TEMPLATE/                         # Bug report & experiment proposal templates
├── klm/
│   ├── __init__.py                             # Public API exports & package version
│   ├── py.typed                                # PEP 561 typed package marker
│   ├── config.py                               # KLMConfig & PatchKLMConfig dataclasses
│   ├── block.py                                # KLM3DBlock v3 (substep symplectic + causal error + Householder)
│   ├── model.py                                # MinimalKLM3D, KLMLatentTrajectory, KLM3DPhysics v4
│   ├── patch.py                                # PatchKLMBackbone, ParallelPatchKLM, HierarchicalPatchKLM
│   ├── starmap_model.py                        # KLMUnifiedStarMap (continuous evolution + 3D Octree routing)
│   ├── losses.py                               # KLMTextLoss & smooth-masked KLMPhysicsLoss
│   └── octree_starmap.py                       # Octree3DStarMap (exact kNN, hot-swap, pruning telemetry)
├── experiments/
│   ├── stage1_physics_3d.py                    # Stage 1: 3D gravity + 5-wall bounce 1,000-step benchmark
│   ├── stage2_text_tiny.py                     # Stage 2A: Single-token TinyShakespeare LM benchmark
│   ├── stage2b_latent_trajectory.py            # Stage 2B: 24D continuous semantic manifold benchmark
│   ├── stage2c_multitoken_klm.py               # Stage 2C: K=4 Parallel & Hierarchical Patch-KLM benchmark
│   └── stage3_unified_starmap.py               # Stage 3: End-to-end 3D Star-Map scaling & hot-swap benchmark
├── docs/
│   ├── en/                                     # Complete English architecture & Stage 1–3 reports
│   ├── KLM_Architecture_Design.md              # Architecture design specification (Chinese)
│   ├── Stage1_Physics_Results.md               # Stage 1 experimental report (Chinese)
│   ├── Stage2_Text_and_Latent_Results.md       # Stage 2A/2B/2C experimental report (Chinese)
│   └── Stage3_Unified_StarMap_Results.md       # Stage 3 Star-Map experimental report (Chinese)
├── tests/
│   └── test_klm.py                             # 8 unit tests (strict causality, Householder, physics, Octree, StarMap)
├── pyproject.toml                              # PEP 621 packaging, pytest, and ruff configuration
├── CONTRIBUTING.md                             # Scientific rigor rules & contributor guide
├── CHANGELOG.md                                # Semantic version changelog
├── CITATION.cff                                # Native GitHub citation metadata
├── CODE_OF_CONDUCT.md                          # Research community guidelines
└── SECURITY.md                                 # Security disclosure policy
```

## Quick Start

### 1. Installation

```bash
# Editable install with plotting and dev/lint tooling
pip install -e ".[plot,dev]"

# Or core runtime dependencies only
pip install -r requirements.txt
```

### 2. Quality Checks & Unit Tests

```bash
# Static lint (Ruff) and workflow YAML validation
ruff check klm experiments tests
python -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"

# Run all 8 unit tests (causality, Householder invariants, Octree, PatchKLM, StarMap)
pytest -v
```

### 3. Reproduce All Benchmark Stages

```bash
# Stage 1: 3D free-fall + 5-wall bounce (1,000-step rollout)
python experiments/stage1_physics_3d.py --epochs 100 --rollout-steps 1000

# Stage 2A: Single-token real text (MinimalKLM3D v3 vs TinyTransformer)
python experiments/stage2_text_tiny.py --steps 250

# Stage 2B: 24D continuous semantic manifold (KLMLatentTrajectory vs Transformer)
python experiments/stage2b_latent_trajectory.py --steps 200

# Stage 2C: Multi-Token Patch KLM (K=4 Parallel/Hierarchical + T=48..512 throughput)
python experiments/stage2c_multitoken_klm.py --steps 250

# Stage 3: Unified continuous evolution + 3D Octree Star-Map (100 -> 10,000 facts + hot-swap)
python experiments/stage3_unified_starmap.py --steps 200
```

## Documentation

| Document | English | 简体中文 |
| :--- | :---: | :---: |
| Architecture Design (v2 · 3D Dynamics) | [docs/en/KLM_Architecture_Design.md](docs/en/KLM_Architecture_Design.md) | [docs/KLM_Architecture_Design.md](docs/KLM_Architecture_Design.md) |
| Stage 1: 3D Physics Dynamics | [docs/en/Stage1_Physics_Results.md](docs/en/Stage1_Physics_Results.md) | [docs/Stage1_Physics_Results.md](docs/Stage1_Physics_Results.md) |
| Stage 2: Text, Latent Manifold & Multi-Token | [docs/en/Stage2_Text_and_Latent_Results.md](docs/en/Stage2_Text_and_Latent_Results.md) | [docs/Stage2_Text_and_Latent_Results.md](docs/Stage2_Text_and_Latent_Results.md) |
| Stage 3: Unified 3D Octree Star-Map | [docs/en/Stage3_Unified_StarMap_Results.md](docs/en/Stage3_Unified_StarMap_Results.md) | [docs/Stage3_Unified_StarMap_Results.md](docs/Stage3_Unified_StarMap_Results.md) |

## Contributing & Citation

- Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a PR (covering strict causality tests, 1:1 parameter parity, and leak-free evaluation).
- Version history is tracked in [CHANGELOG.md](CHANGELOG.md); security issues follow [SECURITY.md](SECURITY.md).
- To cite this project, use GitHub's **Cite this repository** button powered by [CITATION.cff](CITATION.cff).

## License

MIT License — see [LICENSE](LICENSE).
