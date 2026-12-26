# KLM Stage 2 Results: Single-Token Leap, Causal Surprise Gate & FiLM Multi-Token Patching

<p align="right">
  <strong>English</strong> | <a href="../Stage2_Text_and_Latent_Results.md">简体中文</a>
</p>

**Objective**: Evaluate KLM v0.4.0 systematically across three escalating abstraction levels on real non-repeating TinyShakespeare text with strict chronological held-out validation splits, fair `1/sqrt(d)` initialization across both KLM and causal Transformer baselines, and exact 1:1 parameter parity:

- **Stage 2A (Discrete Single-Token)**: `MinimalKLM3D` v4 vs `TinyTransformer` (~80k params)
- **Stage 2B (24D Continuous Semantic Manifold)**: `KLMLatentTrajectory` v4 vs `TransformerLatentBaseline` (~10k params)
- **Stage 2C ($K=4$ FiLM Multi-Token Patch)**: `ParallelPatchKLM` / `HierarchicalPatchKLM` v4 vs `ParallelPatchTF` / `SingleTokenTF` (~65k–87k params)

---

## 1. Stage 2A: Discrete Single-Token LM (TinyShakespeare, 512 Vocab)

- **Split**: First 120,000 word+punctuation tokens, Top-512 vocabulary (`<unk>` = `20.4%`), strict 90% train / 10% unseen validation split.

| Version | Key Changes | Params (KLM / TF) | KLM val_CE (PPL) | TF val_CE (PPL) | Mean Gate $g_t$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| v2.0 | Word-level TinyShakespeare, `w_gate_sparse=0.04` | 73,142 / 80,240 | 4.4672 (87.11) | 4.1288 (62.10) | 0.021 (over-suppressed) |
| v2.1 | Scale-invariant cosine inertia & unit-sphere curvature, `w_gate_sparse=0.002` | 77,878 / 80,240 | 4.4899 (89.11) | 4.1658 (64.44) | 0.237 |
| v2.3 | Scaled distance head + `vocab_bias` + syntax pos (3-loop velocity overshoot) | 80,350 / 80,240 | 4.5300 (92.76) | 4.1522 (63.57) | 0.951 (saturated) |
| v3 | `KLM3DBlock` v3 ($\Delta t=1/L$ substep + Loop-1 causal error + velocity damping) + residual readout | 81,473 / 80,240 | 4.2888 (72.88) | 4.1032 (60.53) | 0.908 (`content < function < turn`) |
| **v4 (Current)** | **`KLM3DBlock` v4 (`CausalSDPA` + causal surprise gate + KV-cache) + fair `1/sqrt(d)` init** | **81,475 / 80,240** | **4.0227 (55.85)** | **3.9930 (54.22)** | **0.102 (unsaturated sparse cruising)** |

**Takeaway**: Proper `1/sqrt(rank)` embedding scaling + `KLM3DBlock` v4 slashes single-token `MinimalKLM3D` PPL by **-17.03** (`72.88 -> 55.85`). Even after giving `TinyTransformer` the same fair `1/sqrt(d)` initialization (`60.53 -> 54.22`), the gap collapses from `+12.35` PPL down to just **`+1.63` PPL**, while the reflection gate unsaturates from `0.908` down to a genuinely sparse **`0.102`**.

---

## 2. Stage 2B: 24D Continuous Semantic Manifold Trajectory

TinyShakespeare is segmented into 16-word semantic chunks (stride 8; 15,399 train / 2,099 strictly unseen val chunks) and projected onto a 24D unit sphere using TF-IDF + SVD fit **strictly on the training split** (zero validation leakage).

| Held-Out Metric (Unseen Scenes) | KLMLatent v2 (Old)<br>`9,866` params | KLMLatent v3<br>`9,913` params | **KLMLatent v4 (Current)**<br>**`9,915` core params** | TransformerLatent<br>`11,496` params | Copy-Last Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Step 40 · 1-Step Cosine Sim | 0.5726 | 0.6000 | **0.5992** (gate=0.104) | 0.5471 | — |
| Step 120 · 1-Step Cosine Sim | 0.5805 | 0.6008 | **0.6008** (gate=0.142) | 0.5549 | — |
| Step 200 · 1-Step Cosine Sim | 0.5854 | 0.6025 | **0.6025** (gate=0.162) | 0.5573 | — |
| **8-Step Rollout (Cos / MSE)** | 0.1271 / 0.07274 | 0.1577 / 0.07019 | **0.1581 / 0.07016** | 0.1479 / 0.07101 | 0.1291 |
| **16-Step Rollout (Cos / MSE)** | 0.0964 / 0.07530 | 0.1172 / 0.07357 | **0.1176 / 0.07354** | 0.1037 / 0.07470 | 0.0798 |
| **Gate Turn Selectivity (Smooth / Sharp, Zero Penalty)** | — | 0.118 / 0.115 (flat) | **0.148 / 0.182 (`+23%` on sharp turns)** | — | — |

**Takeaway**: While continuing to **outperform Transformer at every horizon (1/8/16 steps: `0.6025 / 0.1581 / 0.1176`) with 14% fewer parameters (`9,915` vs `11,496`)**, adding the 2-parameter strictly causal surprise gate ($s_t = 1 - \cos(p_{\text{obs}}[t], \hat{p}[t-1])$) induces clean emergent semantic turn selectivity (**`+23%` higher gate on sharp turns**: `0.182` vs `0.148`) with zero auxiliary gate supervision.

---

## 3. Stage 2C: Multi-Token Patch KLM ($K=4$ FiLM Phrase Patches)

Bundling $K=4$ consecutive tokens into one kinematic phrase patch absorbs intra-phrase function-word jitter, compresses backbone sequence length by $4\times$, and cuts global attention cost by $16\times$. In v4, the local decoder adds **FiLM context modulation (`ctx_film`) + `CausalSDPA` + incremental KV-caching** under exact parameter parity:
- **Mode 1 (Parallel MTP)**: `ParallelPatchKLM` (`64,980` params) vs `ParallelPatchTransformer` (`71,089` params)
- **Mode 2 (FiLM Hierarchical Local-AR)**: `HierarchicalPatchKLM` (**`86,883` params**) vs `SingleTokenTransformer` (**`86,884` params**, exact 1-param parity)

### 3.1 Held-Out Validation Perplexity & KV-Cached Generation

| Model | Params | Step 250 Held-Out PPL | Gain over v0.3.0 | 64-Token KV-Cached Gen | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `ParallelPatchKLM` (v4, Mode 1) | **64,980** | **96.27** | `99.47 -> 96.27` (-3.20) | **47.8 ms** (~1,339 tok/s) | 9% fewer params, active gate `g=0.48` |
| `ParallelPatchTransformer` (Mode 1) | 71,089 | 93.96 | — | — | Fair-init $K=4$ parallel Transformer |
| `HierarchicalPatchKLM` (v4, Mode 2) | **86,883** | **56.37** | `65.56 -> 56.37` (**-9.19**) | **90.8 ms** (uncached `113.1 ms`) | FiLM local decoder; within `1.60` PPL of fair 1T-TF, active gate `g=0.09` |
| `SingleTokenTransformer` (Mode 2) | 86,884 | 54.77 | — | — | Fair-init full-length $O(T^2)$ attention baseline |

### 3.2 Long-Context Forward Throughput Scaling (CPU, tokens / sec)

| Context Length $T$ | `ParallelPatchKLM` ($K=4$) | `HierarchicalPatchKLM` ($K=4$) | `SingleTokenTransformer` | KLM Speedup vs 1-Token TF |
| :---: | :---: | :---: | :---: | :---: |
| $T = 48$ | 47,473 tok/s | 31,636 tok/s | 125,321 tok/s | 0.38× / 0.25× (short-seq dispatch overhead) |
| $T = 128$ | 119,742 tok/s | 91,157 tok/s | 191,227 tok/s | 0.63× / 0.48× |
| $T = 256$ | **193,913 tok/s** | 124,381 tok/s | 172,087 tok/s | **1.13×** / 0.72× (Parallel crossover) |
| **$T = 512$** | **255,667 tok/s** | **236,952 tok/s** | 78,875 tok/s | **`3.24×` (Parallel) / `3.00×` (Hierarchical)** |

**Takeaway**: FiLM context modulation + `CausalSDPA` drops `HierarchicalPatchKLM` PPL by another **-9.19** to **`56.37`** (within `1.60` PPL of parameter-matched fair-init `SingleTokenTransformer` `54.77`), while maintaining **`3.00×`–`3.24×`** long-context throughput at $T=512$ and exact `< 1e-5` KV-cached autoregressive decoding.
