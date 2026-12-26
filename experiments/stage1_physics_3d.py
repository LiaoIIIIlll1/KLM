"""Stage 1 MVP: 3D Free-Fall + Floor/Wall Elastic Bounce Benchmark.

Compares KLM3DPhysics (Householder Reflection + Symplectic Integrator) against a
parameter-matched Baseline MLP on long-horizon 3D autoregressive rollouts.
"""

import argparse
import os
import sys
from typing import Tuple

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
        # Symplectic Euler ground truth
        vel[:, 2] -= gravity * dt
        pos = pos + vel * dt

        # Floor bounce at z = 0
        hit_floor = pos[:, 2] < 0.0
        pos[hit_floor, 2] = -pos[hit_floor, 2] * restitution
        vel[hit_floor, 2] = -vel[hit_floor, 2] * restitution

        # Wall bounces at x, y = +-box_xy
        for axis in (0, 1):
            hit_pos = pos[:, axis] > box_xy
            pos[hit_pos, axis] = box_xy - (pos[hit_pos, axis] - box_xy) * restitution
            vel[hit_pos, axis] = -vel[hit_pos, axis] * restitution

            hit_neg = pos[:, axis] < -box_xy
            pos[hit_neg, axis] = -box_xy - (pos[hit_neg, axis] + box_xy) * restitution
            vel[hit_neg, axis] = -vel[hit_neg, axis] * restitution

    return trajs


def run_experiment(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from klm.losses import KLMPhysicsLoss
    from klm.model import KLM3DPhysics

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_np = simulate_3d_bouncing_trajectories(
        n_trajs=args.n_train, steps=args.seq_len + 1, seed=args.seed
    )
    val_np = simulate_3d_bouncing_trajectories(
        n_trajs=32, steps=args.rollout_steps + 4, seed=args.seed + 1
    )

    train_t = torch.from_numpy(train_np).to(device)
    val_t = torch.from_numpy(val_np).to(device)

    # 1. KLM3DPhysics
    klm = KLM3DPhysics(d_hidden=16, n_heads=4, n_loops=2, floor_z=0.0, box_xy=2.0).to(device)
    klm_params = sum(p.numel() for p in klm.parameters())

    # 2. Parameter-matched Baseline MLP (predicts next position from last 3 coordinates)
    class BaselineMLP(nn.Module):
        def __init__(self, hidden: int = 36) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(9, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, 3),
            )

        def forward(self, pos_seq: torch.Tensor) -> torch.Tensor:
            B, T, _ = pos_seq.shape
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

    print(f"[Stage 1: 3D Physics] Device={device}")
    print(f"  KLM3DPhysics params: {klm_params:,}")
    print(f"  BaselineMLP  params: {mlp_params:,}")

    opt_klm = torch.optim.AdamW(klm.parameters(), lr=3e-3, weight_decay=1e-4)
    opt_mlp = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-4)
    criterion = KLMPhysicsLoss(w_inertia=0.25)

    x_train = train_t[:, :-1, :]
    y_train = train_t[:, 1:, :]

    for epoch in range(1, args.epochs + 1):
        klm.train()
        opt_klm.zero_grad()
        out_klm = klm(x_train, noise_std=0.005)
        loss_dict = criterion(out_klm, y_train)
        loss_dict["loss"].backward()
        torch.nn.utils.clip_grad_norm_(klm.parameters(), 1.0)
        opt_klm.step()

        mlp.train()
        opt_mlp.zero_grad()
        pred_mlp = mlp(x_train + torch.randn_like(x_train) * 0.005)
        loss_mlp = F.mse_loss(pred_mlp[:, 1:, :], y_train[:, 1:, :])
        loss_mlp.backward()
        torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
        opt_mlp.step()

        if epoch % max(1, args.epochs // 4) == 0 or epoch == args.epochs:
            print(
                f"  Epoch {epoch:3d}/{args.epochs} | "
                f"KLM loss={loss_dict['loss_final'].item():.5f} "
                f"(gate={out_klm['reflection_gate'].mean().item():.3f}) | "
                f"MLP loss={loss_mlp.item():.5f}"
            )

    # Long-horizon rollout evaluation
    init_ctx = val_t[:, :4, :]
    gt_future = val_t[:, 4 : 4 + args.rollout_steps, :]

    klm_roll = klm.rollout(init_ctx, steps=args.rollout_steps)[:, 4:, :]
    mlp_roll = mlp.rollout(init_ctx, steps=args.rollout_steps)[:, 4:, :]

    klm_mse = F.mse_loss(klm_roll, gt_future).item()
    mlp_mse = F.mse_loss(mlp_roll, gt_future).item()
    klm_pen = (klm_roll[..., 2] < -1e-4).float().mean().item() * 100.0
    mlp_pen = (mlp_roll[..., 2] < -1e-4).float().mean().item() * 100.0

    print(f"\n[Rollout Evaluation ({args.rollout_steps} autoregressive steps)]")
    print(f"  KLM3DPhysics -> MSE: {klm_mse:.5f} | Floor Penetration: {klm_pen:.2f}%")
    print(f"  BaselineMLP  -> MSE: {mlp_mse:.5f} | Floor Penetration: {mlp_pen:.2f}%")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1: 3D Physics KLM Benchmark")
    p.add_argument("--n-train", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=48)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--rollout-steps", type=int, default=120)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
