"""Stage 1 MVP (v4): 3D Free-Fall + 5-Wall Bounce with Phase-Space Symplectic KLM3DPhysics.

Compares parameter-matched (~2.8k params):
  - KLM3DPhysics (v4): Velocity-blind KLM3DBlock v3 inertia + dimensionless TOI penetration
    detector + learned 5-surface normal basis + 2-pass inelastic Householder reflection.
  - BaselineMLP: Parameter-matched residual MLP trained with identical multi-step rollout loss.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def simulate_3d_bouncing_trajectories(
    n_trajs: int = 128,
    steps: int = 64,
    dt: float = 0.05,
    gravity: float = 9.81,
    box_xy: float = 2.0,
    restitution: float = 0.92,
    seed: int = 42,
) -> np.ndarray:
    """Generate exact 3D bouncing-ball trajectories inside [-box_xy, box_xy]^2 x [0, +inf)."""
    rng = np.random.default_rng(seed)
    trajs = np.zeros((n_trajs, steps, 3), dtype=np.float32)

    pos = np.stack(
        [
            rng.uniform(-box_xy * 0.7, box_xy * 0.7, size=n_trajs),
            rng.uniform(-box_xy * 0.7, box_xy * 0.7, size=n_trajs),
            rng.uniform(0.8, 3.5, size=n_trajs),
        ],
        axis=-1,
    )
    vel = np.stack(
        [
            rng.uniform(-2.0, 2.0, size=n_trajs),
            rng.uniform(-2.0, 2.0, size=n_trajs),
            rng.uniform(-1.0, 2.0, size=n_trajs),
        ],
        axis=-1,
    )

    for t in range(steps):
        trajs[:, t, :] = pos
        vel[:, 2] -= gravity * dt
        pos = pos + vel * dt

        hit_floor = pos[:, 2] < 0.0
        pos[hit_floor, 2] = -pos[hit_floor, 2] * restitution
        vel[hit_floor, 2] = -vel[hit_floor, 2] * restitution

        for axis in (0, 1):
            hit_pos = pos[:, axis] > box_xy
            pos[hit_pos, axis] = box_xy - (pos[hit_pos, axis] - box_xy) * restitution
            vel[hit_pos, axis] = -vel[hit_pos, axis] * restitution

            hit_neg = pos[:, axis] < -box_xy
            pos[hit_neg, axis] = -box_xy - (pos[hit_neg, axis] + box_xy) * restitution
            vel[hit_neg, axis] = -vel[hit_neg, axis] * restitution

    return trajs


def save_rollout_plot(
    gt: np.ndarray,
    klm_pred: np.ndarray,
    mlp_pred: np.ndarray,
    gate_trace: np.ndarray,
    plot_path: str,
    box_xy: float = 2.0,
) -> None:
    """Save a 3-panel visualization (3D path, Z-height over 1000 steps, reflection gate spikes)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [Plot skipped: matplotlib not installed]")
        return

    T = gt.shape[0]
    t_axis = np.arange(T)

    fig = plt.figure(figsize=(15.5, 4.8), dpi=140)
    fig.suptitle(f"KLM3DPhysics (v4) vs BaselineMLP — {T}-Step Autoregressive 3D Rollout", fontsize=12)

    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    vis_n = min(250, T)
    ax1.plot(gt[:vis_n, 0], gt[:vis_n, 1], gt[:vis_n, 2], label="Ground Truth", color="#1f77b4", lw=1.8)
    ax1.plot(klm_pred[:vis_n, 0], klm_pred[:vis_n, 1], klm_pred[:vis_n, 2], label="KLM3DPhysics v4", color="#2ca02c", lw=1.5, ls="--")
    mlp_clip = np.clip(mlp_pred[:vis_n], -box_xy * 2.0, box_xy * 2.0)
    ax1.plot(mlp_clip[:, 0], mlp_clip[:, 1], mlp_clip[:, 2], label="BaselineMLP (clipped)", color="#d62728", lw=1.0, alpha=0.65)
    ax1.set_title(f"3D Path (first {vis_n} steps)")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z (Height)")
    ax1.set_xlim(-box_xy * 1.1, box_xy * 1.1)
    ax1.set_ylim(-box_xy * 1.1, box_xy * 1.1)
    ax1.set_zlim(-0.2, max(2.0, float(gt[:vis_n, 2].max()) + 0.5))
    ax1.legend(fontsize=8, loc="upper right")

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(t_axis, gt[:, 2], label="Ground Truth Z", color="#1f77b4", lw=1.3)
    ax2.plot(t_axis, klm_pred[:, 2], label="KLM3DPhysics v4 Z", color="#2ca02c", lw=1.2, ls="--")
    ax2.plot(t_axis, np.clip(mlp_pred[:, 2], -1.0, 5.0), label="BaselineMLP Z (clipped)", color="#d62728", lw=0.9, alpha=0.6)
    ax2.axhline(0.0, color="black", lw=0.8, ls=":")
    ax2.set_title(f"Height Z(t) over {T} Steps")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Z")
    ax2.set_ylim(-0.2, max(1.5, float(gt[:, 2].max()) + 0.4))
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    ax3 = fig.add_subplot(1, 3, 3)
    g_n = min(150, len(gate_trace), T)
    ax3.plot(np.arange(g_n), gt[:g_n, 2], label="GT Height Z", color="#1f77b4", lw=1.4)
    ax3.set_xlabel("Step")
    ax3.set_ylabel("Z", color="#1f77b4")
    ax3_r = ax3.twinx()
    ax3_r.plot(np.arange(g_n), gate_trace[:g_n], label="Reflection Gate g_t", color="#ff7f0e", lw=1.3, alpha=0.9)
    ax3_r.set_ylabel("g_t", color="#ff7f0e")
    ax3_r.set_ylim(-0.02, 1.05)
    ax3.set_title(f"Reflection Gate g_t vs Bounces (0-{g_n})")
    ax3.grid(alpha=0.25)

    plt.tight_layout()
    out_dir = os.path.dirname(os.path.abspath(plot_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved 3D trajectory plot -> {plot_path}]")


def run_experiment(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from klm.losses import KLMPhysicsLoss
    from klm.model import KLM3DPhysics, causal_diff

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_np = simulate_3d_bouncing_trajectories(
        n_trajs=args.n_train, steps=args.seq_len + 1, seed=args.seed
    )
    val_np = simulate_3d_bouncing_trajectories(
        n_trajs=16, steps=args.rollout_steps + 4, seed=args.seed + 1
    )

    train_t = torch.from_numpy(train_np).to(device)
    val_t = torch.from_numpy(val_np).to(device)

    klm = KLM3DPhysics(d_hidden=12, n_heads=4, n_loops=2, floor_z=0.0, box_xy=2.0).to(device)
    klm_params = sum(p.numel() for p in klm.parameters())

    class BaselineMLP(nn.Module):
        def __init__(self, hidden: int = 47) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(9, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, 3),
            )

        def forward(self, pos_seq: torch.Tensor) -> torch.Tensor:
            p0 = pos_seq
            p1 = torch.cat([pos_seq[:, :1, :], pos_seq[:, :-1, :]], dim=1)
            p2 = torch.cat([pos_seq[:, :2, :], pos_seq[:, :-2, :]], dim=1)
            inp = torch.cat([p0, p1, p2], dim=-1)
            return p0 + self.net(inp)

        @torch.no_grad()
        def rollout(self, init_pos: torch.Tensor, steps: int) -> torch.Tensor:
            self.eval()
            traj = init_pos.clone()
            for _ in range(steps):
                nxt = self.forward(traj[:, -4:, :])[:, -1:, :]
                traj = torch.cat([traj, nxt], dim=1)
            return traj

    mlp = BaselineMLP().to(device)
    mlp_params = sum(p.numel() for p in mlp.parameters())

    batch_size = min(args.batch_size, args.n_train)
    steps_per_epoch = max(1, args.n_train // batch_size)
    total_steps = args.epochs * steps_per_epoch

    print(f"[Stage 1 v4: Phase-Space Symplectic KLM3DPhysics vs Parameter-Matched MLP] Device={device}")
    print(f"  KLM3DPhysics params: {klm_params:,} | Total Adam steps: {total_steps}")
    print(f"  BaselineMLP  params: {mlp_params:,}")

    opt_klm = torch.optim.AdamW(
        [
            {"params": [klm.base_acc, klm.surface_normal_basis.weight], "lr": 1.5e-2, "weight_decay": 0.0},
            {
                "params": [
                    p
                    for n, p in klm.named_parameters()
                    if n not in ("base_acc", "surface_normal_basis.weight")
                ],
                "lr": 6e-3,
                "weight_decay": 1e-4,
            },
        ]
    )
    opt_mlp = torch.optim.AdamW(mlp.parameters(), lr=5e-3, weight_decay=1e-4)
    sched_klm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_klm, T_max=total_steps, eta_min=1e-4)
    sched_mlp = torch.optim.lr_scheduler.CosineAnnealingLR(opt_mlp, T_max=total_steps, eta_min=1e-4)

    criterion = KLMPhysicsLoss(w_inertia=2.0, bounce_boost=10.0, w_gate_sparse=0.02)

    roll_ctx = 6
    roll_k = args.train_rollout_k
    warmup_epochs = max(1, args.epochs // 4)

    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(args.n_train, device=device)
        use_rollout = (epoch > warmup_epochs) and (roll_k > 0) and (args.seq_len >= roll_ctx + roll_k)

        last_klm_1s = 0.0
        last_klm_roll = 0.0
        last_gate = 0.0
        last_mlp_1s = 0.0

        for b_idx in range(steps_per_epoch):
            idx = perm[b_idx * batch_size : (b_idx + 1) * batch_size]
            batch = train_t[idx]
            xb, yb = batch[:, :-1, :], batch[:, 1:, :]

            if use_rollout:
                max_start = args.seq_len - roll_ctx - roll_k
                s0 = int(torch.randint(0, max_start + 1, (1,)).item())
                sub = batch[:, s0 : s0 + roll_ctx + roll_k, :]
                roll_tgt = sub[:, roll_ctx:, :]
            else:
                sub = None
                roll_tgt = None

            # --- Train KLM3DPhysics ---
            klm.train()
            opt_klm.zero_grad()
            out_klm = klm(xb, noise_std=0.0005)
            loss_dict = criterion(out_klm, yb, input_pos=xb)
            total_klm = loss_dict["loss"]

            if use_rollout and sub is not None:
                ctx_p = sub[:, :roll_ctx, :]
                ctx_v = causal_diff(ctx_p)
                preds = []
                for _ in range(roll_k):
                    ro = klm(ctx_p[:, -8:, :], vel_seq=ctx_v[:, -8:, :])
                    nxt_p = ro["pos_pred"][:, -1:, :]
                    nxt_v = ro["vel_pred"][:, -1:, :]
                    preds.append(nxt_p)
                    ctx_p = torch.cat([ctx_p, nxt_p], dim=1)
                    ctx_v = torch.cat([ctx_v, nxt_v], dim=1)
                loss_klm_roll = F.mse_loss(torch.cat(preds, dim=1), roll_tgt)
                total_klm = total_klm + args.w_rollout * loss_klm_roll
            else:
                loss_klm_roll = torch.tensor(0.0, device=device)

            total_klm.backward()
            torch.nn.utils.clip_grad_norm_(klm.parameters(), 1.0)
            opt_klm.step()
            sched_klm.step()

            # --- Train BaselineMLP ---
            mlp.train()
            opt_mlp.zero_grad()
            pred_mlp = mlp(xb + torch.randn_like(xb) * 0.0005)
            loss_mlp = F.mse_loss(pred_mlp[:, 1:, :], yb[:, 1:, :])
            total_mlp = loss_mlp

            if use_rollout and sub is not None:
                m_ctx = sub[:, :roll_ctx, :]
                m_preds = []
                for _ in range(roll_k):
                    nxt_m = mlp(m_ctx[:, -4:, :])[:, -1:, :]
                    m_preds.append(nxt_m)
                    m_ctx = torch.cat([m_ctx, nxt_m], dim=1)
                total_mlp = total_mlp + args.w_rollout * F.mse_loss(torch.cat(m_preds, dim=1), roll_tgt)

            total_mlp.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
            opt_mlp.step()
            sched_mlp.step()

            last_klm_1s = loss_dict["loss_final"].item()
            last_klm_roll = loss_klm_roll.item()
            last_gate = out_klm["reflection_gate"].mean().item()
            last_mlp_1s = loss_mlp.item()

        if epoch % max(1, args.epochs // 5) == 0 or epoch == args.epochs:
            print(
                f"  Epoch {epoch:3d}/{args.epochs} | "
                f"KLM 1-step={last_klm_1s:.5f} roll={last_klm_roll:.5f} "
                f"(gate={last_gate:.3f}) | MLP 1-step={last_mlp_1s:.5f}"
            )

    klm.eval()
    with torch.no_grad():
        val_out = klm(val_t[:, :160, :])
        gates = val_out["reflection_gate"].squeeze(-1).cpu().numpy()
        dv = np.diff(val_np[:, :161, :], axis=1)
        bounce_mask = np.zeros((val_np.shape[0], 160), dtype=bool)
        bounce_mask[:, 1:] = (
            ((dv[:, :-1, 2] < 0.0) & (dv[:, 1:, 2] > 0.0))
            | ((dv[:, :-1, 0] * dv[:, 1:, 0]) < 0.0)
            | ((dv[:, :-1, 1] * dv[:, 1:, 1]) < 0.0)
        )
        gate_bounce = float(gates[bounce_mask].mean()) if bounce_mask.any() else 0.0
        gate_free = float(gates[~bounce_mask].mean())
        learned_normals = F.normalize(klm.surface_normal_basis.weight.T, dim=-1).cpu().numpy()

    init_ctx = val_t[:, :4, :]
    gt_future = val_t[:, 4 : 4 + args.rollout_steps, :]
    import time

    t0 = time.perf_counter()
    klm_roll = klm.rollout(init_ctx, steps=args.rollout_steps, max_context=16)[:, 4:, :]
    klm_roll_ms = (time.perf_counter() - t0) * 1000.0
    mlp_roll = mlp.rollout(init_ctx, steps=args.rollout_steps)[:, 4:, :]

    def report_horizon(h: int) -> None:
        if h > args.rollout_steps:
            return
        k_mse = F.mse_loss(klm_roll[:, :h, :], gt_future[:, :h, :]).item()
        m_mse = F.mse_loss(mlp_roll[:, :h, :], gt_future[:, :h, :]).item()
        k_pen = (klm_roll[:, :h, 2] < -1e-4).float().mean().item() * 100.0
        m_pen = (mlp_roll[:, :h, 2] < -1e-4).float().mean().item() * 100.0
        print(f"  [{h:4d}-Step Rollout]")
        print(f"    KLM3DPhysics -> MSE: {k_mse:10.5f} | Floor Penetration: {k_pen:.2f}%")
        print(f"    BaselineMLP  -> MSE: {m_mse:10.5f} | Floor Penetration: {m_pen:.2f}%")

    print("\n[Long-Horizon Rollout Evaluation]")
    for horizon in (20, 120):
        report_horizon(horizon)
    if args.rollout_steps not in (20, 120):
        report_horizon(args.rollout_steps)
    print(f"  [KV-Cached Rollout Latency] {args.rollout_steps} steps x {val_t.size(0)} trajs: {klm_roll_ms:.1f} ms")
    print(f"  [Reflection Gate Sparsity] Free-fall mean={gate_free:.4f} | Bounce mean={gate_bounce:.4f} (ratio={gate_bounce/max(gate_free,1e-6):.1f}x)")
    g_acc = klm.base_acc.detach().cpu().tolist()
    free_resid = val_out["residual_acc"].detach().cpu().numpy()[~bounce_mask].mean(axis=0)
    eff_g = [g_acc[i] + float(free_resid[i]) for i in range(3)]
    print(
        f"  [Learned Free-Fall Gravity] base_acc=[{g_acc[0]:+.5f}, {g_acc[1]:+.5f}, {g_acc[2]:+.5f}] | "
        f"effective=[{eff_g[0]:+.5f}, {eff_g[1]:+.5f}, {eff_g[2]:+.5f}] (exact: [0.00000, 0.00000, -0.02452])"
    )
    print("  [Learned 5-Surface Unit Normals (floor, +x, -x, +y, -y)]:")
    for name, vec in zip(("floor", "+x", "-x", "+y", "-y"), learned_normals, strict=True):
        print(f"    {name:5s}: [{vec[0]:+.3f}, {vec[1]:+.3f}, {vec[2]:+.3f}]")

    if args.plot_path:
        save_rollout_plot(
            gt=gt_future[0].cpu().numpy(),
            klm_pred=klm_roll[0].cpu().numpy(),
            mlp_pred=mlp_roll[0].cpu().numpy(),
            gate_trace=gates[0, 4 : 4 + 150],
            plot_path=args.plot_path,
            box_xy=2.0,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 v4: Phase-Space Symplectic 3D Physics Benchmark")
    p.add_argument("--n-train", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--train-rollout-k", type=int, default=10)
    p.add_argument("--w-rollout", type=float, default=1.5)
    p.add_argument("--rollout-steps", type=int, default=1000)
    p.add_argument("--plot-path", type=str, default="stage1_3d_rollout.png")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
