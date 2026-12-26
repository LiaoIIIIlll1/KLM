# KLM Stage 1 Results: 3D Physical Space Dynamics Verification (v1 – v4.2)

<p align="right">
  <strong>English</strong> | <a href="../Stage1_Physics_Results.md">简体中文</a>
</p>

**Objective**: Validate KLM's core dynamical primitives—**substep symplectic integration + generalized 3D Householder reflection + incremental KV-cached rollout**—in a clean 3D bounded gravity environment (floor $z \ge 0$, side walls $x, y \in [-2, 2]$, restitution $r = 0.92$) over 1,000 autoregressive rollout steps against a strictly parameter-matched residual MLP baseline.

## 1. Benchmark Setup

- **Environment**: Linux / GitHub Actions CPU (`PyTorch CPU`, deterministic `seed=42`).
- **Parameter-Matched Models (v4.2)**:
  - `KLM3DPhysics` (v4.2, **2,756 params**): Velocity-blind smooth inertia branch (`base_acc` + `KLM3DBlock` v4 `CausalSDPA` + `KLMBlockCache` + `tanh`-bounded state residual force) + scale-invariant dimensionless TOI penetration fraction ($\text{pen\_frac} = \text{ReLU}(-c) / \|v\|$) + randomly initialized end-to-end learned 5-surface normal basis + 2-pass inelastic Householder reflection $v' = v - (1 + r)(v \cdot n)n$ + incremental KV-cached phase-space symplectic rollout.
  - `BaselineMLP` (**2,870 params**): Standard 3-frame residual MLP trained with identical multi-step rollout supervision.
- **Unit Tests**: All 9 tests in `tests/test_klm.py` pass (exact norm preservation at $r=1$, exact tangential momentum conservation for $r<1$, strict causality, gradient flow, phase-space bounds, and `< 1e-5` exact numerical equivalence of `KLM3DPhysics.rollout()` KV-caching).

## 2. Iteration History & Quantitative Comparison

| Version | Key Changes | Params (KLM / MLP) | 20-Step MSE (KLM / MLP) | 120-Step MSE (KLM / MLP) | 1,000-Step MSE (KLM / MLP) | Floor Pen (KLM) | Reflection Gate (Free-fall / Bounce) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1** | 60 epochs, 1-step supervision only | 2,792 / 1,803 | — | 2.7702 / 541.5982 | — | 0.00% | 0.125 (unbucketed) |
| **v2** | 100 epochs, 8-step rollout + 5-wall clearances | 3,022 / 1,803 | — | 1.7374 / 1.6442 | 2.5220 / 3.0664 | 0.00% | 0.195 / 0.186 |
| **v3** | Removed training `clamp_min` (unblocked bounce gradients), `w_gate_sparse=0.015` | 4,342 / 1,803 | — | 1.2429 / 1.3871 | 1.2572 / 2.5084 | 0.00% | 0.002 / 0.005 |
| **v3.1** | `w_gate_sparse=0.001`, 12-step rollout (trapped in fake `Z∈[0.45, 2.2]` limit cycle) | 4,646 / 1,803 | — | 1.5507 / 1.3673 | 1.7269 / 1.8829 | 0.00% | 0.230 / 0.227 (1.0× flatline) |
| **v4.1** | Inertia/collision decoupling + smooth-only `loss_inertia` + dimensionless TOI penetration + inelastic Householder + phase-space rollout | 2,756 / 2,870 | 0.0380 / 0.3222 | 0.2585 / 1.4509 | 1.4958 / 1.7934 | 0.00% | 0.0379 / 0.8888 (23.5× spikes) |
| **v4.2 (Current)** | **`KLM3DBlock` v4 `CausalSDPA` + incremental `KLMBlockCache` rollout + optional `residual_acc` purity knob** | **2,756 / 2,870** | **0.0402 / 0.3037** | **0.2018 / 1.2487** | **1.6029 / 1.7662** | **0.00%** | **0.0404 / 0.8867 (22.0× spikes)** |

## 3. Root-Cause Fixes & Scientific Findings

1. **Solving the Flatline Gate (`1.0×` $\to$ `22.0×` Dirac-Comb Impulse)**:
   - In v3.1, `KLMPhysicsLoss` supervised `pos_coarse` against post-bounce targets on *all* frames including collisions, forcing the inertia branch to pre-bounce before touching the floor—which made `ReLU(-clearance) == 0` everywhere and starved the reflection gate.
   - Isolating the inertia branch from wall clearances, masking `loss_inertia` strictly to smooth free-fall frames, and normalizing penetrations into the scale-invariant TOI fraction $\text{pen\_frac} = \text{ReLU}(-c)/\|v\|$ yields a razor-sharp **22.0× reflection gate** (`0.0404` free-fall vs `0.8867` bounce).
2. **End-to-End Discovery of All 5 3D Surface Normals (Zero Hardcoding)**:
   Trained strictly from random initialization via trajectory loss, `surface_normal_basis` converges to exact 3D plane normals:
   - `floor`: `[-0.001, +0.003, +1.000]` (true `[0, 0, +1]`)
   - `+x` wall: `[+1.000, +0.009, -0.016]` (true `[±1, 0, 0]`)
   - `-x` wall: `[+1.000, +0.024, -0.018]` (true `[±1, 0, 0]`)
   - `+y` wall: `[-0.001, -0.999, -0.032]` (true `[0, ±1, 0]`)
   - `-y` wall: `[+0.006, -0.999, -0.032]` (true `[0, ±1, 0]`)
3. **Outperforming Parameter-Matched MLP at Every Horizon + Incremental KV-Cached Rollout**:
   With fewer weights than `BaselineMLP` (`2,756` vs `2,870`), `KLM3DPhysics` v4.2 lowers 120-step MSE by another **22%** (`0.2585 -> 0.2018`, **6.2×** better than MLP), leads by **7.6×** at 20 steps, and maintains `0.00%` floor penetration over 1,000 steps (`1.6029` vs `1.7662`), executing 16 parallel 1,000-step KV-cached rollouts in `5.06 s` (`~0.32 ms / traj-step`).
