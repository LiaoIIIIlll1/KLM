"""Stage 2C (v3): Multi-Token Patch KLM v4 (K=4) — Parallel MTP & FiLM Hierarchical Local-AR.

Evaluates KLM v0.4.0 Multi-Token Patch architectures on TinyShakespeare (512 vocab):
  - Mode 1: ParallelPatchKLM v4 vs ParallelPatchTransformer (parameter-matched)
  - Mode 2: HierarchicalPatchKLM v4 (FiLM + CausalSDPA + 1/sqrt(d) init) vs SingleTokenTransformer
            (strictly parameter-matched ~86k params, exact same held-out targets!)
  - Benchmarks BOTH long-context forward throughput (T=48..512) AND incremental KV-cached generation!
"""

import argparse
import math
import os
import re
import sys
import time
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments._data import build_vocab, load_text, tokenize_words


def save_stage2c_plot(
    plot_path: str,
    eval_steps: List[int],
    m1_klm_ppl: List[float],
    m1_tf_ppl: List[float],
    m2_klm_ppl: List[float],
    m2_tf_ppl: List[float],
    m1_klm_slots: List[float],
    m1_tf_slots: List[float],
    seq_lens: List[int],
    tps_par_klm: List[float],
    tps_hier_klm: List[float],
    tps_st_tf: List[float],
    gate_m1: float,
    gate_m2: float,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [Skip plot] matplotlib not installed.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))

    ax1 = axes[0, 0]
    ax1.plot(eval_steps, m1_klm_ppl, marker="o", lw=2.0, label=f"ParallelPatchKLM v4 (g={gate_m1:.2f})", color="tab:green")
    ax1.plot(eval_steps, m1_tf_ppl, marker="s", lw=2.0, ls="--", label="ParallelPatchTransformer", color="tab:blue")
    ax1.set_title("Mode 1: Parallel K=4 Patch PPL")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Held-Out PPL (lower is better)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2 = axes[0, 1]
    ax2.plot(eval_steps, m2_klm_ppl, marker="o", lw=2.0, label=f"HierarchicalPatchKLM v4 (g={gate_m2:.2f})", color="tab:green")
    ax2.plot(eval_steps, m2_tf_ppl, marker="s", lw=2.0, ls="--", label="SingleTokenTransformer", color="tab:blue")
    ax2.set_title("Mode 2: FiLM Hierarchical Patch-KLM vs 1-Token TF")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Held-Out PPL (lower is better)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    ax3 = axes[1, 0]
    slots = [f"t+{i + 1}" for i in range(len(m1_klm_slots))]
    x = list(range(len(slots)))
    w = 0.35
    ax3.bar([i - w / 2 for i in x], m1_klm_slots, width=w, label="ParallelPatchKLM v4", color="tab:green", alpha=0.85)
    ax3.bar([i + w / 2 for i in x], m1_tf_slots, width=w, label="ParallelPatchTF", color="tab:blue", alpha=0.85)
    ax3.set_xticks(x)
    ax3.set_xticklabels(slots)
    ax3.set_ylabel("Held-Out Cross-Entropy")
    ax3.set_ylim(0.0, 5.6)
    ax3.set_title("Mode 1 Per-Slot Horizon CE (K=4)")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(fontsize=8.5, loc="upper right")

    ax4 = axes[1, 1]
    ax4.plot(seq_lens, [v / 1000.0 for v in tps_par_klm], marker="^", lw=2.0, label="ParallelPatchKLM v4 (K=4)", color="tab:olive")
    ax4.plot(seq_lens, [v / 1000.0 for v in tps_hier_klm], marker="o", lw=2.0, label="HierarchicalPatchKLM v4 (K=4)", color="tab:green")
    ax4.plot(seq_lens, [v / 1000.0 for v in tps_st_tf], marker="s", lw=2.0, ls="--", label="SingleTokenTransformer", color="tab:blue")
    ax4.set_title("Long-Context Forward Throughput Scaling (CPU)")
    ax4.set_xlabel("Context Length T (tokens)")
    ax4.set_ylabel("Throughput (k tokens / sec)")
    ax4.grid(True, alpha=0.3)
    ax4.legend(fontsize=8.5)

    fig.suptitle("KLM Stage 2C (v3) — Multi-Token Patch (K=4): FiLM CausalSDPA & 16x Attention Scaling", fontsize=12.5)
    plt.tight_layout()
    out_dir = os.path.dirname(os.path.abspath(plot_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(plot_path, dpi=140)
    plt.close(fig)
    print(f"  [Saved Stage 2C multi-token plot -> {plot_path}]")


def run_experiment(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from klm.config import PatchKLMConfig
    from klm.model import make_causal_mask
    from klm.patch import HierarchicalPatchKLM, ParallelPatchKLM

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    K = args.patch_size
    assert args.block_size % K == 0, "block_size must be divisible by patch_size"
    n_patches = args.block_size // K

    text, source_name = load_text(args.data_path, args.cache_path, args.offline)
    tokens = tokenize_words(text)
    if args.max_tokens > 0 and len(tokens) > args.max_tokens:
        tokens = tokens[: args.max_tokens]

    stoi, itos = build_vocab(tokens, args.max_vocab)
    vocab_size = len(stoi)
    data = torch.tensor([stoi.get(t, 0) for t in tokens], dtype=torch.long)

    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    def get_batch(src: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
        win_len = args.block_size + K
        max_start = len(src) - win_len - 1
        ix = torch.randint(0, max_start, (args.batch_size,), generator=gen)
        return torch.stack([src[i : i + win_len] for i in ix]).to(device)

    def sinusoidal_pos_emb(seq_len: int, d_model: int, dev: torch.device) -> torch.Tensor:
        pos = torch.arange(seq_len, device=dev, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, device=dev, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(seq_len, d_model, device=dev, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].size(1)])
        return (0.1 * pe).unsqueeze(0)

    class ParallelPatchTransformer(nn.Module):
        def __init__(self, v_size: int) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(v_size, 28)
            nn.init.normal_(self.tok_emb.weight, std=1.0 / math.sqrt(28))
            self.in_proj = nn.Linear(K * 28, 64)
            layer = nn.TransformerEncoderLayer(
                d_model=64, nhead=4, dim_feedforward=192, dropout=0.05, batch_first=True, norm_first=True
            )
            self.enc = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
            self.out_proj = nn.Linear(64, K * 28)
            self.logit_scale = nn.Parameter(torch.tensor(1.0))
            self.vocab_bias = nn.Parameter(torch.zeros(v_size))

        def forward(self, patch_ids: torch.Tensor) -> torch.Tensor:
            B, N, _ = patch_ids.shape
            flat = self.tok_emb(patch_ids).reshape(B, N, K * 28)
            h = self.in_proj(flat) + sinusoidal_pos_emb(N, 64, patch_ids.device)
            h = self.enc(h, mask=make_causal_mask(N, patch_ids.device))
            pred_tok = self.out_proj(h).reshape(B, N, K, 28)
            return self.logit_scale * torch.matmul(pred_tok, self.tok_emb.weight.T) + self.vocab_bias

    class SingleTokenTransformer(nn.Module):
        def __init__(self, v_size: int, d_model: int = 52) -> None:
            super().__init__()
            self.d_model = d_model
            self.emb = nn.Embedding(v_size, d_model)
            nn.init.normal_(self.emb.weight, std=1.0 / math.sqrt(d_model))
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 4, dropout=0.05, batch_first=True, norm_first=True
            )
            self.enc = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
            self.head = nn.Linear(d_model, v_size)

        def forward(self, x_ids: torch.Tensor) -> torch.Tensor:
            _, T = x_ids.shape
            h = self.emb(x_ids) + sinusoidal_pos_emb(T, self.d_model, x_ids.device)
            h = self.enc(h, mask=make_causal_mask(T, x_ids.device))
            return self.head(h)

    cfg_m1 = PatchKLMConfig(
        vocab_size=vocab_size, patch_size=K, d_tok=28, d_sem=48, d_syn=16,
        n_heads=4, local_heads=4, n_loops=2, max_patches=256,
    )
    # Strictly parameter-matched (~86.7k vs SingleTokenTransformer d_model=52 ~86.9k)
    cfg_m2 = PatchKLMConfig(
        vocab_size=vocab_size, patch_size=K, d_tok=40, d_sem=36, d_syn=12,
        n_heads=4, local_heads=4, n_loops=2, max_patches=256, local_ffn_dim=80,
    )

    m1_klm = ParallelPatchKLM(cfg_m1).to(device)
    m1_tf = ParallelPatchTransformer(vocab_size).to(device)
    m2_klm = HierarchicalPatchKLM(cfg_m2).to(device)
    m2_tf = SingleTokenTransformer(vocab_size, d_model=52).to(device)

    def nparams(m: nn.Module) -> int:
        return sum(p.numel() for p in m.parameters())

    print(f"[Stage 2C v3: FiLM CausalSDPA Patch KLM (K={K})] Source={source_name} | Vocab={vocab_size} | Device={device}")
    print(f"  Mode 1 (Parallel K={K}):     ParallelPatchKLM={nparams(m1_klm):,} | ParallelPatchTF={nparams(m1_tf):,}")
    print(f"  Mode 2 (Hierarchical vs 1T): HierarchicalPatchKLM={nparams(m2_klm):,} | SingleTokenTF={nparams(m2_tf):,}")

    opts = [
        torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-2)
        for m in (m1_klm, m1_tf, m2_klm, m2_tf)
    ]
    scheds = [
        torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=args.steps, eta_min=args.lr * 0.1)
        for o in opts
    ]

    val_gen = torch.Generator().manual_seed(args.seed + 555)
    val_batches = [get_batch(val_data, gen=val_gen) for _ in range(12)]

    def cosine_inertia(p_hat: torch.Tensor, p_sem: torch.Tensor) -> torch.Tensor:
        if p_hat.size(1) <= 1:
            return torch.zeros((), device=p_hat.device)
        a = F.normalize(p_hat[:, :-1, :], dim=-1, eps=1e-6)
        b = F.normalize(p_sem[:, 1:, :].detach(), dim=-1, eps=1e-6)
        return (1.0 - (a * b).sum(dim=-1)).mean()

    eval_steps: List[int] = []
    m1_klm_ppls, m1_tf_ppls = [], []
    m2_klm_ppls, m2_tf_ppls = [], []
    m1_klm_slots_final, m1_tf_slots_final = [0.0] * K, [0.0] * K
    gate_m1_final, gate_m2_final = 0.0, 0.0

    log_every = max(1, args.steps // 5)

    for step in range(1, args.steps + 1):
        win = get_batch(train_data)
        in_p = win[:, :-K].reshape(args.batch_size, n_patches, K)
        tgt_p = win[:, K:].reshape(args.batch_size, n_patches, K)
        st_in = win[:, :-1]
        st_tgt = win[:, 1:]

        # 1. ParallelPatchKLM
        m1_klm.train()
        opts[0].zero_grad()
        o1 = m1_klm(in_p)
        loss1 = F.cross_entropy(o1["logits"].reshape(-1, vocab_size), tgt_p.reshape(-1))
        loss1 = loss1 + 0.05 * cosine_inertia(o1["p_hat"], o1["p_sem"])
        loss1.backward()
        torch.nn.utils.clip_grad_norm_(m1_klm.parameters(), 1.0)
        opts[0].step()
        scheds[0].step()

        # 2. ParallelPatchTransformer
        m1_tf.train()
        opts[1].zero_grad()
        l1_tf = F.cross_entropy(m1_tf(in_p).reshape(-1, vocab_size), tgt_p.reshape(-1))
        l1_tf.backward()
        torch.nn.utils.clip_grad_norm_(m1_tf.parameters(), 1.0)
        opts[1].step()
        scheds[1].step()

        # 3. HierarchicalPatchKLM
        m2_klm.train()
        opts[2].zero_grad()
        o2 = m2_klm(in_p, tgt_p)
        loss2 = F.cross_entropy(o2["logits"].reshape(-1, vocab_size), tgt_p.reshape(-1))
        loss2 = loss2 + 0.05 * cosine_inertia(o2["p_hat"], o2["p_sem"])
        if args.w_gate_sparse > 0.0:
            loss2 = loss2 + args.w_gate_sparse * o2["gate"].mean()
        loss2.backward()
        torch.nn.utils.clip_grad_norm_(m2_klm.parameters(), 1.0)
        opts[2].step()
        scheds[2].step()

        # 4. SingleTokenTransformer
        m2_tf.train()
        opts[3].zero_grad()
        l2_tf = F.cross_entropy(m2_tf(st_in).reshape(-1, vocab_size), st_tgt.reshape(-1))
        l2_tf.backward()
        torch.nn.utils.clip_grad_norm_(m2_tf.parameters(), 1.0)
        opts[3].step()
        scheds[3].step()

        if step % log_every == 0 or step == args.steps:
            for m in (m1_klm, m1_tf, m2_klm, m2_tf):
                m.eval()
            c1k = c1t = c2k = c2t = g1 = g2 = 0.0
            slot_k = [0.0] * K
            slot_t = [0.0] * K
            with torch.no_grad():
                for vw in val_batches:
                    B = vw.size(0)
                    vin = vw[:, :-K].reshape(B, n_patches, K)
                    vtgt = vw[:, K:].reshape(B, n_patches, K)

                    vo1k = m1_klm(vin)
                    vo1t = m1_tf(vin)
                    vo2k = m2_klm(vin, vtgt)
                    vo2t_logits = m2_tf(vw[:, :-1])[:, K - 1 :, :]
                    vo2t_tgt = vw[:, K:]

                    c1k += F.cross_entropy(vo1k["logits"].reshape(-1, vocab_size), vtgt.reshape(-1)).item()
                    c1t += F.cross_entropy(vo1t.reshape(-1, vocab_size), vtgt.reshape(-1)).item()
                    c2k += F.cross_entropy(vo2k["logits"].reshape(-1, vocab_size), vtgt.reshape(-1)).item()
                    c2t += F.cross_entropy(vo2t_logits.reshape(-1, vocab_size), vo2t_tgt.reshape(-1)).item()
                    g1 += vo1k["gate"].mean().item()
                    g2 += vo2k["gate"].mean().item()

                    for s in range(K):
                        slot_k[s] += F.cross_entropy(
                            vo1k["logits"][:, :, s, :].reshape(-1, vocab_size),
                            vtgt[:, :, s].reshape(-1),
                        ).item()
                        slot_t[s] += F.cross_entropy(
                            vo1t[:, :, s, :].reshape(-1, vocab_size),
                            vtgt[:, :, s].reshape(-1),
                        ).item()

            nb = len(val_batches)
            c1k, c1t, c2k, c2t = c1k / nb, c1t / nb, c2k / nb, c2t / nb
            g1, g2 = g1 / nb, g2 / nb
            m1_klm_slots_final = [v / nb for v in slot_k]
            m1_tf_slots_final = [v / nb for v in slot_t]
            gate_m1_final, gate_m2_final = g1, g2

            p1k, p1t = math.exp(min(c1k, 20.0)), math.exp(min(c1t, 20.0))
            p2k, p2t = math.exp(min(c2k, 20.0)), math.exp(min(c2t, 20.0))
            eval_steps.append(step)
            m1_klm_ppls.append(p1k)
            m1_tf_ppls.append(p1t)
            m2_klm_ppls.append(p2k)
            m2_tf_ppls.append(p2t)

            print(
                f"  Step {step:4d}/{args.steps} | "
                f"[M1 K={K}] KLM PPL={p1k:6.2f} (g={g1:.2f}) vs TF PPL={p1t:6.2f} | "
                f"[M2 AR] HierKLM PPL={p2k:6.2f} (g={g2:.2f}) vs 1T-TF PPL={p2t:6.2f}"
            )

    # Benchmark forward throughput scaling (T=48..512) + KV-cached autoregressive generation
    seq_lens = [48, 128, 256, 512]
    tps_par_klm, tps_hier_klm, tps_st_tf = [], [], []
    with torch.no_grad():
        for T in seq_lens:
            N = T // K
            B_bench = 4
            reps = 15 if T <= 128 else 8
            x_tok = torch.randint(0, vocab_size, (B_bench, T + K), device=device)
            xp = x_tok[:, :-K].reshape(B_bench, N, K)
            yp = x_tok[:, K:].reshape(B_bench, N, K)
            m1_klm(xp)
            m2_klm(xp, yp)
            m2_tf(x_tok[:, :-1])

            t0 = time.perf_counter()
            for _ in range(reps):
                m1_klm(xp)
            tps_par_klm.append((B_bench * T * reps) / max(1e-6, time.perf_counter() - t0))

            t0 = time.perf_counter()
            for _ in range(reps):
                m2_klm(xp, yp)
            tps_hier_klm.append((B_bench * T * reps) / max(1e-6, time.perf_counter() - t0))

            t0 = time.perf_counter()
            for _ in range(reps):
                m2_tf(x_tok[:, :-1])
            tps_st_tf.append((B_bench * T * reps) / max(1e-6, time.perf_counter() - t0))

        # KV-cached 64-token generation speed (warmed up, averaged over 5 runs)
        prompt_gen = val_data[: 8 * K].reshape(1, 8, K).to(device)
        m1_klm.generate(prompt_gen, max_new_patches=4, temperature=0.0)
        m2_klm.generate(prompt_gen, max_new_patches=4, temperature=0.0)
        gen_reps = 5
        t0 = time.perf_counter()
        for _ in range(gen_reps):
            m1_klm.generate(prompt_gen, max_new_patches=16, temperature=0.0)
        ms_gen_par = (time.perf_counter() - t0) * 1000.0 / gen_reps

        t0 = time.perf_counter()
        for _ in range(gen_reps):
            m2_klm.generate(prompt_gen, max_new_patches=16, temperature=0.0)
        ms_gen_hier = (time.perf_counter() - t0) * 1000.0 / gen_reps

    print("\n[Stage 2C Summary: Per-Slot Horizon CE, Long-Context Scaling & KV-Cached Generation]")
    print("  Mode 1 ParallelPatchKLM slots (t+1..t+4): " + " | ".join(f"{v:.3f}" for v in m1_klm_slots_final))
    print("  Mode 1 ParallelPatchTF  slots (t+1..t+4): " + " | ".join(f"{v:.3f}" for v in m1_tf_slots_final))
    for T, tp, th, tt in zip(seq_lens, tps_par_klm, tps_hier_klm, tps_st_tf, strict=True):
        print(
            f"  Throughput @ T={T:3d} -> ParallelKLM: {tp:9,.0f} tok/s | "
            f"HierKLM: {th:9,.0f} tok/s ({th / tt:.2f}x vs 1T-TF) | 1T-TF: {tt:9,.0f} tok/s"
        )
    print(f"  KV-Cached Generate (64 new tokens) -> ParallelKLM: {ms_gen_par:.1f} ms | HierKLM: {ms_gen_hier:.1f} ms")

    prompt_p = val_data[: 2 * K].reshape(1, 2, K).to(device)
    gen_ids = m2_klm.generate(prompt_p, max_new_patches=6, temperature=0.8)
    decoded = " ".join(itos[i] for i in gen_ids[0].tolist())
    decoded = re.sub(r"\s+([.,!?;:])", r"\1", decoded)
    print(f"\n[HierarchicalPatchKLM KV-Cached Generation (unseen val prompt)]\n  {decoded}")

    if args.plot_path:
        save_stage2c_plot(
            args.plot_path,
            eval_steps,
            m1_klm_ppls,
            m1_tf_ppls,
            m2_klm_ppls,
            m2_tf_ppls,
            m1_klm_slots_final,
            m1_tf_slots_final,
            seq_lens,
            tps_par_klm,
            tps_hier_klm,
            tps_st_tf,
            gate_m1_final,
            gate_m2_final,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2C v3: FiLM CausalSDPA Multi-Token Patch KLM (K=4)")
    p.add_argument("--data-path", type=str, default="")
    p.add_argument("--cache-path", type=str, default="data/tinyshakespeare.txt")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--max-tokens", type=int, default=120000)
    p.add_argument("--max-vocab", type=int, default=512)
    p.add_argument("--patch-size", type=int, default=4)
    p.add_argument("--block-size", type=int, default=48)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--lr", type=float, default=3.5e-3)
    p.add_argument("--w-gate-sparse", type=float, default=0.0)
    p.add_argument("--plot-path", type=str, default="stage2c_multitoken_klm.png")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
