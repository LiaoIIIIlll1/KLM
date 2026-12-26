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
3. **Autoregressive Rollout Drift $\to$ Substep Symplectic Integration + CausalSDPA & KV-Cache**:
   `KLM3DBlock` v4 uses substep symplectic integration ($\Delta t = 1/L$), strictly causal Loop-1 inertia error $e_t = p_t - \hat{p}_{t-1}$, a 2-parameter causal surprise gate, zero-mask-allocation `CausalSDPA`, and exact incremental `KLMBlockCache` ($O(1)$-step decoding verified to `< 1e-5` float32 precision).
4. **Information-Theoretic ~2 bit/param Cold-Fact Wall $\to$ External Scalar `Octree3DStarMap` & `DualOctreeStarMap`**:
   Model weights store **0% cold facts** and 100% dynamics + 3D navigation. Cold knowledge lives in an allocation-free exact-kNN 3D / Dual-3D Octree Star-Map supporting unbounded zero-parameter scaling, live hot-swaps, `remove()`, JSON `.save()`/`.load()`, and **`3.63×` wall-clock speedup** over vectorized NumPy brute-force at 10k nodes.

## Architecture Overview

```mermaid
flowchart LR
    In["Input Sequence (3D Coords / Latent Chunks / K=4 Patches)"] --> Split["Orthogonal Split: p_sem + h_syn"]
    Split --> Inertia["Step A: Causal InertiaNet + Velocity Damping"]
    Inertia --> Err["Causal Past Error e_t + Surprise Gate s_t"]
    Err --> Attn["Step B: CausalSDPA Error-Correction + KLMBlockCache"]
    Attn --> Ref["Step C: Householder Reflection v' = v - (1+r)(v·n)n"]
    Ref --> Symp["Step D: Substep Symplectic Update p_next = p + dt * v_next"]
    Symp --> Out1["3D Physics Rollout / FiLM Patch Local Decoder"]
    Symp --> Out2["Dual-3D StarMap Projector -> Octree3DStarMap (0-Param Memory)"]
```

## Benchmark Summary (KLM v0.4.0)

All comparisons use strictly aligned parameter budgets, fair `1/sqrt(d)` initialization on both KLM and Transformer baselines, zero validation leakage, and automated CI verification:

| Stage | Task & Baseline | Params (KLM vs Baseline) | Key Empirical Results | Detailed Report |
| :--- | :--- | :---: | :--- | :---: |
| **Stage 1 (v4.2)** | 3D Gravity + 5-Wall Bounce (1,000-step KV-cached rollout) | `2,756` vs `2,870` (MLP) | Beats MLP at 20 / 120 / 1,000 steps (`0.040 / 0.202 / 1.603` vs `0.304 / 1.249 / 1.766`), `0.00%` floor pen, **`22.0×`** Dirac-like bounce gate (`0.040` vs `0.887`), learns all 5 surface normals to `~0.999` from scratch | [EN](docs/en/Stage1_Physics_Results.md) / [中文](docs/Stage1_Physics_Results.md) |
| **Stage 2A (v4)** | TinyShakespeare Single-Token LM (512 vocab) | `81,475` vs `80,240` (TF) | Slashes single-token PPL by **-17.03** (`72.88 -> 55.85`, within `1.63` PPL of fair-init TF `54.22`) while unsaturating gate from `0.908 -> 0.102` | [EN](docs/en/Stage2_Text_and_Latent_Results.md) / [中文](docs/Stage2_Text_and_Latent_Results.md) |
| **Stage 2B (v3)** | TinyShakespeare 24D Continuous Semantic Manifold | `9,915` vs `11,496` (TF) | **Beats Transformer across every horizon with 14% fewer params**: 1-step `0.6025` vs `0.5573`, 8-step `0.1581` vs `0.1479`, 16-step `0.1176` vs `0.1037`; zero-penalty causal surprise gate fires **`+23%`** higher on sharp turns (`0.182` vs `0.148`) | [EN](docs/en/Stage2_Text_and_Latent_Results.md) / [中文](docs/Stage2_Text_and_Latent_Results.md) |
| **Stage 2C (v3)** | Multi-Token Patch ($K=4$: FiLM Hierarchical & Parallel) | M1: `64.98k` vs `71.09k`<br>M2: `86,883` vs `86,884` | M2 slashes PPL by **-9.19** (`65.56 -> 56.37`, within `1.60` PPL of fair-init 1T-TF `54.77`, active gate `g=0.09`); **`3.00×` (Hier) / `3.24×` (Par)** throughput @ `T=512`; KV-cached 64-tok gen `47.8 ms` / `90.8 ms` | [EN](docs/en/Stage2_Text_and_Latent_Results.md) / [中文](docs/Stage2_Text_and_Latent_Results.md) |
| **Stage 3 (v2)** | Continuous Evolution + Dual-3D Scalar Octree Star-Map | 3A: `11.18k` vs `10.71k`<br>3B: `3.03k` vs `3.01k` | 3A Dual-3D boosts MRR **`+35.4%`** (`0.0649 -> 0.0879`, `1.96×` TF) & C2F R@5 **`14.1%`**; 3B holds **`100.0%`** Top-5 across `100 -> 10,000` facts (MLP drops `98% -> 10.5%`) + hot-swap & JSON persistence; 3C scalar Octree hits **`106.9 µs/q`** (`13.6×` faster, **`3.63×`** vs NumPy brute-force) | [EN](docs/en/Stage3_Unified_StarMap_Results.md) / [中文](docs/Stage3_Unified_StarMap_Results.md) |

## Repository Structure

```text
KLM/
├── .github/
│   ├── workflows/ci.yml                        # Fast Lint/Test gate + Stage 1–3 benchmark CI
│   ├── PULL_REQUEST_TEMPLATE.md                # Standard PR verification checklist
│   └── ISSUE_TEMPLATE/                         # Bug report & experiment proposal templates
├── klm/
│   ├── __init__.py                             # Public API exports & package version (0.4.0)
│   ├── py.typed                                # PEP 561 typed package marker
│   ├── config.py                               # KLMConfig & PatchKLMConfig dataclasses
│   ├── block.py                                # KLM3DBlock v4 (CausalSDPA, KLMBlockCache, causal surprise gate, Householder)
│   ├── model.py                                # MinimalKLM3D, KLMLatentTrajectory, KLM3DPhysics v4.2 (KV-cached rollout)
│   ├── patch.py                                # PatchKLMBackbone, ParallelPatchKLM, FiLM HierarchicalPatchKLM v4
│   ├── starmap_model.py                        # KLMUnifiedStarMap (single/dual 3D Star-Map) & DualOctreeStarMap
│   ├── losses.py                               # KLMTextLoss & smooth-masked KLMPhysicsLoss
│   └── octree_starmap.py                       # Scalar Octree3DStarMap (exact kNN, hot-swap, remove, JSON save/load)
├── experiments/
│   ├── _data.py                                # Shared leak-free dataset loader, word tokenizer, & TF-IDF/SVD manifold utils
│   ├── stage1_physics_3d.py                    # Stage 1: 3D gravity + 5-wall bounce 1,000-step benchmark
│   ├── stage2_text_tiny.py                     # Stage 2A: Single-token TinyShakespeare LM benchmark
│   ├── stage2b_latent_trajectory.py            # Stage 2B: 24D continuous semantic manifold benchmark
│   ├── stage2c_multitoken_klm.py               # Stage 2C: K=4 FiLM Hierarchical/Parallel Patch-KLM & KV-cache benchmark
│   └── stage3_unified_starmap.py               # Stage 3: Dual-3D Star-Map scaling, JSON persistence & NumPy speedup benchmark
├── docs/
│   ├── en/                                     # Complete English architecture & Stage 1–3 reports
│   ├── KLM_Architecture_Design.md              # Architecture design specification (Chinese)
│   ├── Stage1_Physics_Results.md               # Stage 1 experimental report (Chinese)
│   ├── Stage2_Text_and_Latent_Results.md       # Stage 2A/2B/2C experimental report (Chinese)
│   └── Stage3_Unified_StarMap_Results.md       # Stage 3 Star-Map experimental report (Chinese)
├── tests/
│   └── test_klm.py                             # 9 unit tests (causality, Householder, exact KV-cache, Octree persistence, Dual-3D)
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

# Run all 9 unit tests (causality, exact KV-cache equivalence, Householder, Octree, PatchKLM, Dual-3D StarMap)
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
