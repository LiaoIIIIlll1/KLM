# KLM Stage 2 Results: Single-Token Boundary, Continuous Manifold Dominance & Multi-Token Patching

<p align="right">
  <strong>English</strong> | <a href="../Stage2_Text_and_Latent_Results.md">简体中文</a>
</p>

**Objective**: Evaluate KLM systematically across three escalating abstraction levels on real non-repeating TinyShakespeare text with strict chronological held-out validation splits and 1:1 parameter-matched causal Transformer baselines:

- **Stage 2A (Discrete Single-Token)**: `MinimalKLM3D` v3 vs `TinyTransformer` (~80k params)
- **Stage 2B (24D Continuous Semantic Manifold)**: `KLMLatentTrajectory` v3 vs `TransformerLatentBaseline` (~10k params)
- **Stage 2C ($K=4$ Multi-Token Patch)**: `ParallelPatchKLM` / `HierarchicalPatchKLM` vs `ParallelPatchTF` / `SingleTokenTF` (~65k–87k params)

---

## 1. Stage 2A: Discrete Single-Token LM (TinyShakespeare, 512 Vocab)

- **Split**: First 120,000 word+punctuation tokens, Top-512 vocabulary (`<unk>` = `20.4%`), strict 90% train / 10% unseen validation split.

| Version | Key Changes | Params (KLM / TF) | KLM val_CE (PPL) | TF val_CE (PPL) | Mean Gate $g_t$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| v2.0 | Word-level TinyShakespeare, `w_gate_sparse=0.04` | 73,142 / 80,240 | 4.4672 (87.11) | 4.1288 (62.10) | 0.021 (over-suppressed) |
| v2.1 | Scale-invariant cosine inertia & unit-sphere curvature, `w_gate_sparse=0.002` | 77,878 / 80,240 | 4.4899 (89.11) | 4.1658 (64.44) | 0.237 |
| v2.3 | Scaled distance head + `vocab_bias` + syntax pos (3-loop velocity overshoot) | 80,350 / 80,240 | 4.5300 (92.76) | 4.1522 (63.57) | 0.951 (saturated) |
| **v3 (Final)** | **`KLM3DBlock` v3 ($\Delta t=1/L$ substep + Loop-1 causal error + `q_state+corr_feat` residual + velocity damping) + residual readout** | **81,473 / 80,240** | **4.2888 (72.88)** | **4.1032 (60.53)** | **0.908** (`content 0.871 < function 0.918 < turn 0.961`) |

**Takeaway**: Fixing `KLM3DBlock` v3 slashes single-token PPL by **-19.88** (`92.76 -> 72.88`) and induces clean monotonic gate ordering across token classes (`content < function < turn/punct`), while confirming that discrete word-to-word jumps remain a structural headwind for continuous momentum—directly motivating Stage 2B and Stage 2C.

---

## 2. Stage 2B: 24D Continuous Semantic Manifold Trajectory

TinyShakespeare is segmented into 16-word semantic chunks (stride 8; 15,399 train / 2,099 strictly unseen val chunks) and projected onto a 24D unit sphere using TF-IDF + SVD fit **strictly on the training split** (zero validation leakage).

| Held-Out Metric (Unseen Scenes) | KLMLatent v2 (Old)<br>`9,866` params | **KLMLatent v3 (Final)**<br>**`9,913` core params** | TransformerLatent<br>`11,496` params | Copy-Last Baseline |
| :--- | :---: | :---: | :---: | :---: |
| Step 40 · 1-Step Cosine Sim | 0.5726 | **0.6000** (gate=0.102) | 0.5433 | — |
| Step 120 · 1-Step Cosine Sim | 0.5805 | **0.6008** (gate=0.117) | 0.5530 | — |
| Step 200 · 1-Step Cosine Sim | 0.5854 | **0.6025** (gate=0.117) | 0.5550 | — |
| **8-Step Rollout (Cos / MSE)** | 0.1271 / 0.07274 | **0.1577 / 0.07019** | 0.1510 / 0.07075 | 0.1291 |
| **16-Step Rollout (Cos / MSE)** | 0.0964 / 0.07530 | **0.1172 / 0.07357** | 0.1027 / 0.07477 | 0.0798 |
| Reflection Gate $g_t$ (Zero Penalty) | 0.151 | **0.117** | — | — |

**Takeaway**: Eliminating multi-loop velocity overshoot completely removes the v2 dip at rollout steps 2–5. With **14% fewer parameters** (`9,913` vs `11,496`), `KLMLatentTrajectory` v3 **beats Transformer across every rollout horizon (1-step `+0.0475`, 8-step `+0.0067`, 16-step `+0.0145`)**, while the reflection gate spontaneously settles at **`0.117`** with zero sparsity penalty (~88% inertial coasting).

---

## 3. Stage 2C: Multi-Token Patch KLM ($K=4$ Phrase Patches)

Bundling $K=4$ consecutive tokens into one kinematic phrase patch absorbs intra-phrase function-word jitter, compresses backbone sequence length by $4\times$, and cuts global attention cost by $16\times$:
- **Mode 1 (Parallel MTP)**: `ParallelPatchKLM` (`64,977` params) vs `ParallelPatchTransformer` (`71,088` params)
- **Mode 2 (Hierarchical Local-AR)**: `HierarchicalPatchKLM` (`84,921` params, KLM v3 patch backbone + strictly causal boundary-lookback local attention decoder) vs `SingleTokenTransformer` (`86,884` params, exact same target tokens)

### 3.1 Held-Out Validation Perplexity

| Model | Params | Step 250 Held-Out PPL | Gain over Stage 2C v1 | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `ParallelPatchKLM` (v2, Mode 1) | **64,977** | **99.47** | `101.44 -> 99.47` (-1.97) | 9% fewer params; beats TF on far horizon slots `t+3 / t+4` (`4.624/4.638` vs `4.635/4.649`) |
| `ParallelPatchTransformer` (Mode 1) | 71,088 | 98.36 | — | Matched $K=4$ parallel Transformer |
| `HierarchicalPatchKLM` (v2, Mode 2) | **84,921** | **65.56** | `84.23 -> 65.56` (**-18.67**) | Causal boundary lookback `[in_{K-2}, in_{K-1}]` eliminates cross-patch discontinuity |
| `SingleTokenTransformer` (Mode 2) | 86,884 | 58.05 | — | Full-length $O(T^2)$ attention baseline |

### 3.2 Long-Context Forward Throughput Scaling (CPU, tokens / sec)

| Context Length $T$ | `ParallelPatchKLM` ($K=4$) | `HierarchicalPatchKLM` ($K=4$) | `SingleTokenTransformer` | KLM Speedup vs 1-Token TF |
| :---: | :---: | :---: | :---: | :---: |
| $T = 48$ | 49,454 tok/s | 26,387 tok/s | 156,156 tok/s | 0.32× / 0.17× (short-seq dispatch overhead) |
| $T = 128$ | 134,803 tok/s | 100,624 tok/s | 215,670 tok/s | 0.63× / 0.47× |
| $T = 256$ | **225,338 tok/s** | 163,969 tok/s | 187,405 tok/s | **1.20×** / 0.87× (crossover point) |
| **$T = 512$** | **322,066 tok/s** | **249,419 tok/s** | 79,735 tok/s | **`4.04×` (Parallel) / `3.13×` (Hierarchical)** |

**Takeaway**: Once context length reaches $T \ge 256$, `SingleTokenTransformer` hits the quadratic $O(T^2)$ cliff (`79.7k tok/s` at $T=512$), whereas `PatchKLM` delivers **`3.13×`–`4.04×`** end-to-end speedup alongside competitive held-out PPL (`65.56`).
