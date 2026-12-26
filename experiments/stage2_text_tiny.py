"""Stage 2 MVP: MinimalKLM3D vs Parameter-Matched TinyTransformer on Text Modeling.

Supports passing any local UTF-8 text file via --data-path, or runs immediately
on a built-in bilingual logic & physics narrative corpus for smoke benchmarking.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BUILTIN_CORPUS = (
    "The apple falls down because gravity pulls every mass toward the earth. "
    "However, when the apple hits the floor, the velocity reverses suddenly. "
    "A smooth trajectory follows inertia, but a sudden turn requires correction. "
    "苹果向下掉落，因为重力吸引所有物体。但是当苹果撞到地面时，速度瞬间反向。"
    "平滑的轨迹遵循惯性，然而遇到转折与碰撞时，偏差注意力会把方向拉回正轨。"
) * 40


def run_experiment(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from klm.config import KLMConfig
    from klm.losses import KLMTextLoss
    from klm.model import MinimalKLM3D, make_causal_mask

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.data_path:
        with open(args.data_path, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        text = BUILTIN_CORPUS

    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[ch] for ch in text], dtype=torch.long)

    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    def get_batch(src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ix = torch.randint(0, len(src) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([src[i : i + args.block_size] for i in ix]).to(device)
        y = torch.stack([src[i + 1 : i + args.block_size + 1] for i in ix]).to(device)
        return x, y

    # 1. MinimalKLM3D
    cfg = KLMConfig(
        vocab_size=len(chars),
        d_sem=48,
        d_syn=16,
        rank=24,
        n_heads=4,
        n_loops=3,
    )
    klm = MinimalKLM3D(cfg).to(device)
    klm_params = sum(p.numel() for p in klm.parameters())

    # 2. Parameter-matched TinyTransformer baseline
    class TinyTransformer(nn.Module):
        def __init__(self, vocab_size: int, d_model: int = 48, n_heads: int = 4) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, d_model)
            self.pos = nn.Embedding(args.block_size, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                batch_first=True,
                norm_first=True,
            )
            self.enc = nn.TransformerEncoder(layer, num_layers=1)
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            B, T = ids.shape
            pos = torch.arange(T, device=ids.device).unsqueeze(0)
            h = self.emb(ids) + self.pos(pos)
            mask = make_causal_mask(T, ids.device)
            h = self.enc(h, mask=mask)
            return self.head(h)

    tf = TinyTransformer(len(chars)).to(device)
    tf_params = sum(p.numel() for p in tf.parameters())

    print(f"[Stage 2: Tiny Text Benchmark] Vocab={len(chars)} | Device={device}")
    print(f"  MinimalKLM3D    params: {klm_params:,}")
    print(f"  TinyTransformer params: {tf_params:,}")

    opt_klm = torch.optim.AdamW(klm.parameters(), lr=3e-3)
    opt_tf = torch.optim.AdamW(tf.parameters(), lr=3e-3)
    klm_loss_fn = KLMTextLoss(w_inertia=0.25, w_ortho=0.05, w_smooth=0.01)

    for step in range(1, args.steps + 1):
        xb, yb = get_batch(train_data)

        klm.train()
        opt_klm.zero_grad()
        out = klm(xb, coord_noise_std=0.02)
        ld = klm_loss_fn(out, yb, klm.emb_sem.weight, klm.emb_syn.weight)
        ld["loss"].backward()
        torch.nn.utils.clip_grad_norm_(klm.parameters(), 1.0)
        opt_klm.step()

        tf.train()
        opt_tf.zero_grad()
        tf_logits = tf(xb)
        tf_loss = F.cross_entropy(tf_logits.reshape(-1, len(chars)), yb.reshape(-1))
        tf_loss.backward()
        torch.nn.utils.clip_grad_norm_(tf.parameters(), 1.0)
        opt_tf.step()

        if step % max(1, args.steps // 5) == 0 or step == args.steps:
            klm.eval()
            tf.eval()
            with torch.no_grad():
                xv, yv = get_batch(val_data)
                v_out = klm(xv)
                v_klm = F.cross_entropy(v_out["logits"].reshape(-1, len(chars)), yv.reshape(-1)).item()
                v_tf = F.cross_entropy(tf(xv).reshape(-1, len(chars)), yv.reshape(-1)).item()
                mean_g = v_out["reflection_gate"].mean().item()
            print(
                f"  Step {step:4d}/{args.steps} | "
                f"KLM val_CE={v_klm:.4f} (gate={mean_g:.3f}, ortho={ld['loss_ortho'].item():.4f}) | "
                f"TF val_CE={v_tf:.4f}"
            )

    # Sample generation with manifold snapping
    prompt = torch.tensor([[stoi[c] for c in text[:8]]], dtype=torch.long, device=device)
    gen = klm.generate(prompt, max_new_tokens=48, temperature=0.0, snap_manifold=True)
    decoded = "".join(itos[i] for i in gen[0].tolist())
    print(f"\n[KLM Manifold-Snapped Generation]\n  {decoded}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2: Tiny Text KLM Benchmark")
    p.add_argument("--data-path", type=str, default="")
    p.add_argument("--block-size", type=int, default=48)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
