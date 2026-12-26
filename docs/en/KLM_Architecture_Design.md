# KLM (Kinematic Language Model) Architecture Design (v2 · 3D Dynamics Edition)

<p align="right">
  <strong>English</strong> | <a href="../KLM_Architecture_Design.md">简体中文</a>
</p>

> **Core Positioning**: Grounded in a **3D orthogonally decoupled coordinate space**, KLM redesigns the Transformer using *lightweight inertial extrapolation + error-correction attention with Householder reflection impulses + symplectic integration & manifold snapping + an external 3D Octree Semantic Star-Map*. It unifies text/semantic generation and 3D physical simulation as continuous-space kinematic trajectory prediction, achieving high reasoning and knowledge density with minimal weights.

## 1. Motivation & Root Bottlenecks of Conventional LLMs

Traditional Transformers require hundreds of millions to tens of billions of parameters primarily for three reasons:

1. **Quadratic Parameter Inflation**: A standard Transformer layer costs roughly $12d^2$ parameters ($\sim 4d^2$ in attention, $\sim 8d^2$ in the FFN); doubling width and depth multiplies parameter count by $8\times$.
2. **Training Scaffolding Redundancy**: A large fraction of weights act as optimization scaffolding during training, exhibiting severe low-rank and sparse redundancy at inference.
3. **Information-Theoretic Storage Ceiling**: Forcing weights to memorize incompressible random facts runs into a hard physical limit ($\sim 2\text{ bit/parameter}$), whereas **dynamical equations and spatial routing laws** compress infinitely many future trajectories into very few weights.

**KLM's Structural Solution**: Instead of treating language as static probability sampling over a discrete vocabulary memorized by giant $8d^2$ FFNs, KLM decouples **smooth inertia**, **sharp collision/turn reflection**, **anti-drift integration**, and **external 3D Star-Map lookup**, turning the tiny neural backbone into a pure *3D kinematic & routing engine*.

## 2. Core Philosophy: 3D Orthogonal Trajectories

Rather than fitting raw integer token IDs (which form high-frequency sawtooth noise), KLM maps each token or semantic chunk onto a continuous **orthogonally decoupled coordinate manifold** where language evolution and 3D physical motion obey the exact same kinematics:

$$v_t = p_t - p_{t-1} \quad (\text{local velocity / semantic displacement})$$

$$a_t = v_t - v_{t-1} \quad (\text{acceleration / semantic turn})$$

To eliminate high-frequency function-word jitter geometrically, coordinates are explicitly split into two orthogonal subspaces:
- **Main Trajectory Subspace (`d_sem`)**: Carries substantive semantics or 3D object coordinates $(x, y, z)$, evolving smoothly.
- **Orthogonal Syntax Channel (`d_syn`)**: Absorbs high-frequency function words (*"the", "of", "to", "in"*) via lightweight orthogonal impulses without pulling the main trajectory off course.

| Concept | 3D Physical Space (Gravity & Bounces) | Language / Semantic Space |
| :--- | :--- | :--- |
| **Position $p_t$** | 3D spatial coordinate $(x, y, z)$ | Coordinate on decoupled semantic manifold |
| **Velocity $v_t$** | 3D displacement between frames | Semantic momentum between content units / phrases |
| **Inertial Extrapolation** | Free-fall / ballistic coasting | Smooth contextual continuation |
| **Sharp Turn / Reflection** | Floor or wall impact instant rebound | Logical turn (*"but", "however"*) or constraint boundary |
| **Output Readout** | Next exact 3D coordinate $p_{t+1}$ | Manifold snapping / external 3D Octree Star-Map retrieval |

## 3. Overall Architecture (100% Training-Parallel)

To retain full sequence-level GPU/CPU parallelism during training, KLM avoids serial RNNs in its global backbone and introduces four structural upgrades over causal Transformers:

### 3.1 Input Layer: Low-Rank Decoupled Coordinates + Parallel Finite-Difference Kinematics
- Factorizes vocabulary embeddings from $V \times d$ into $V \times r$ and $r \times d$ ($r \ll d$), split into semantic (`d_sem`) and orthogonal syntax (`d_syn`) axes (or $K$-token phrase patches in `klm/patch.py`).
- Computes causal velocities $v_t = p_t - p_{t-1}$ in parallel across the entire sequence.

### 3.2 Core Compute Unit: `KLM3DBlock` (Substep Symplectic Integration + Reflection Error Attention)
1. **Lightweight Nonlinear InertiaNet (replaces heavy $8d^2$ FFN)**:
   A causal depthwise 1D convolution + SiLU + learnable velocity damping $\gamma = \sigma(\text{vel\_decay})$ extrapolates coarse velocity and position:
   $$\hat{v}_{t+1} = \gamma \odot v_t + \Delta t \cdot \text{InertiaNet}(v_{t-2:t}), \qquad \hat{p}_{t+1} = p_t + \Delta t \cdot \hat{v}_{t+1}$$
2. **Error-Correction Attention + Generalized Householder Reflection Impulse**:
   - **Query**: Coarse extrapolated landing state $[\hat{p}_{t+1}.\text{detach}(), h_{\text{syn}}]$.
   - **Key / Value**: Historical states paired with strictly causal past inertia error $e_t = p_{\text{obs}}[t] - \hat{p}[t-1]$ (zero future leakage, available from Loop 1).
   - **Residual Kinematic Adapter & Reflection**: Fuses `q_state + corr_feat` to predict a collision/turn gate $g_t \in [0, 1]$, unit normal $n_t$, and smooth drift correction $\delta_t$:
     $$v_{\text{ref}} = \hat{v}_{t+1} - (1 + r)(\hat{v}_{t+1} \cdot n_t)n_t$$
     $$v_{t+1} = (1 - g_t)\hat{v}_{t+1} + g_t v_{\text{ref}} + \alpha \odot \delta_t$$
3. **Substep Symplectic Integrator**:
   Updates velocity *first*, then advances coordinates using the updated velocity with substep $\Delta t = 1/L$ across $L$ weight-shared refinement loops (preventing multi-loop overshoot):
   $$p^{(l)} = p^{(l-1)} + \frac{1}{L} v^{(l)}$$

### 3.3 Output Layer: Manifold Snapping + External `Octree3DStarMap`
- **Manifold Snapping**: Like digital logic restoring `0.96V -> 1.00V` at every gate, snapping predicted text coordinates to the nearest valid vocabulary anchor clears floating-point drift at each step.
- **External 3D Octree Star-Map**: Model weights store **0% cold facts**; cold facts are indexed in a 3D Octree queried by exact branch-and-bound kNN, enabling unbounded zero-parameter scaling and live zero-retraining hot-swaps.

## 4. Training Strategy & Anti-Collapse Safeguards

1. **Scale-Invariant Dual-Stage Boosting Loss**:
   - **Inertia Loss** ($\mathcal{L}_{\text{inertia}}$): Supervises coarse extrapolation $\hat{p}$ via scale-invariant unit-sphere cosine loss in text (or smooth-frame-masked MSE in 3D physics so `pos_coarse` never pre-bounces before walls).
   - **Final Correction Loss** ($\mathcal{L}_{\text{final}}$): Detaches $\hat{p}$ entering attention so Error-Correction Attention and Householder reflection focus purely on residual turns, collisions, and long-range constraints.
2. **Multi-Step Rollout + Coordinate Noise**: Interleaves multi-step autoregressive rollout loss with gentle coordinate noise to harden drift correction.
3. **Orthogonality & Curvature Regularization**: Applies Frobenius orthogonality regularization $\|W_{\text{sem}}^\top W_{\text{syn}}\|_F^2$ and unit-sphere smoothness on `p_sem`.

## 5. Structural Resolution of the Four Core Pain Points

| Original Pain Point | Limitation of Naive Fixes | KLM Structural Solution |
| :--- | :--- | :--- |
| **Function-word sawtooth jitter** | Smoothness penalties alone still fight content axes | **3D Orthogonal Decoupling + $K=4$ Multi-Token Patching** |
| **Blurry collisions / logical turns** | Pure additive residuals smear sharp impulses | **Generalized Householder Reflection Impulse** ($g_t, n_t, r$) |
| **Autoregressive rollout drift** | Noise/rollout only delays divergence | **Substep Symplectic Integrator + Manifold Snapping** |
| **~2 bit/param cold-fact wall** | Scaling dense weights hits information-theoretic limits | **External `Octree3DStarMap`** (0% cold facts in weights) |

> For the production v3 implementation, see [`klm/block.py`](../../klm/block.py), [`klm/model.py`](../../klm/model.py), [`klm/patch.py`](../../klm/patch.py), [`klm/starmap_model.py`](../../klm/starmap_model.py), and [`klm/octree_starmap.py`](../../klm/octree_starmap.py).
