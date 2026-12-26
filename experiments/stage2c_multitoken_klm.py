"""Stage 2C: Multi-Token Patch KLM (K=4) — Both Parallel MTP & Hierarchical Local-AR Modes.

Tests the user's Multi-Token Patch hypothesis on real TinyShakespeare (512 vocab, held-out val):
Bundling K=4 consecutive tokens into one phrase-level kinematic patch absorbs intra-phrase
function-word jitter and reduces backbone sequence length by 4x (16x cheaper attention).

Mode 1 — Parallel Multi-Token Prediction (K=4 tokens predicted simultaneously):
  - ParallelPatchKLM         vs  ParallelPatchTransformer (parameter-matched)
  - Evaluates joint 4-token PPL, per-slot CE (t+1..t+4), reflection gate g_t, and throughput.

Mode 2 — Hierarchical Patch-KLM (K=4 KLM backbone + tiny local causal GRU decoder):
  - HierarchicalPatchKLM     vs  SingleTokenTransformer   (parameter-matched, exact same targets)
  - Evaluates direct apples-to-apples single-token held-out PPL, gate g_t, and throughput.
"""

import argparse
import math
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

FALLBACK_CORPUS = (
    "Before we proceed any further, hear me speak. You are all resolved rather to die than to famish. "
    "First, you know Caius Marcius is chief enemy to the people. Let us kill him, and we will have corn at our own price. "
    "The noble senate guards the granary while the hungry citizens gather in the square with staves and clubs. "
    "However, Menenius steps forward with calm words, telling the fable of the belly and the rebellious limbs. "
    "Meanwhile, messengers arrive from the frontier announcing that the Volscians are in arms and marching toward Rome. "
    "Caius Marcius welcomes the war with fierce pride, eager to meet Aufidius on the bloody field of Corioli. "
) * 50


def load_text(data_path: str, cache_path: str, offline: bool) -> Tuple[str, str]:
    if data_path:
        with open(data_path, "r", encoding="utf-8") as f:
            return f.read(), f"local:{data_path}"
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 10_000:
        with open(cache_path, "r", encoding="utf-8") as f:
            return f.read(), f"cached:{cache_path}"
    if not offline:
        try:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            req = urllib.request.Request(
                TINYSHAKESPEARE_URL,
                headers={"User-Agent": "KLM-Stage2C-MultiToken/1.0"},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read().decode("utf-8")
            with open(cache_path, "w", encoding="utf-8") as f:
                f.write(raw)
            return raw, "tinyshakespeare"
        except Exception as exc:
            print(f"  [Info] TinyShakespeare download skipped ({exc}); using offline fallback.")
    return FALLBACK_CORPUS, "offline_fallback"


def tokenize_words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z']+|[.,!?;:]", text.lower())


def build_vocab(tokens: List[str], max_vocab: int) -> Tuple[Dict[str, int], Dict[int, str]]:
    counts = Counter(tokens)
    vocab = ["<unk>"] + [tok for tok, _ in counts.most_common(max_vocab - 1)]
    stoi = {tok: i for i, tok in enumerate(vocab)}
    itos = {i: tok for i, tok in enumerate(vocab)}
    return stoi, itos


def save_stage2c_plot(
    plot_path: str,
    eval_steps: List[int],
    m1_klm_ppl: List[float],
    m1_tf_ppl: List[float],
    m2_klm_ppl: List[float],
    m2_tf_ppl: List[float],
    m1_klm_slots: List[float],
    m1_tf_slots: List[float],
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

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Mode 1 — Parallel K=4 Patch PPL
    ax1 = axes[0]
    ax1.plot(eval_steps, m1_klm_ppl, marker="o", lw=2.0, label=f"ParallelPatchKLM (g={gate_m1:.2f})", color="tab:green")
    ax1.plot(eval_steps, m1_tf_ppl, marker="s", lw=2.0, ls="--", label="ParallelPatchTransformer", color="tab:blue")
    ax1.set_title("Mode 1: Parallel K=4 Patch PPL")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Held-Out PPL (lower is better)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    # Panel 2: Mode 2 — Hierarchical Patch-KLM vs Single-Token Transformer
    ax2 = axes[1]
    ax2.plot(eval_steps, m2_klm_ppl, marker="o", lw=2.0, label=f"HierarchicalPatchKLM (g={gate_m2:.2f})", color="tab:green")
    ax2.plot(eval_steps, m2_tf_ppl, marker="s", lw=2.0, ls="--", label="SingleTokenTransformer", color="tab:blue")
    ax2.set_title("Mode 2: Hierarchical KLM vs 1-Tok TF")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Held-Out PPL (lower is better)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5)

    # Panel 3: Mode 1 Per-Slot CE Breakdown (t+1 .. t+4)
    ax3 = axes[2]
    slots = [f"t+{i+1}" for i in range(len(m1_klm_slots))]
    x = list(range(len(slots)))
    w = 0.35
    ax3.bar([i - w / 2 for i in x], m1_klm_slots, width=w, label="ParallelPatchKLM", color="tab:green", alpha=0.85)
    ax3.bar([i + w / 2 for i in x], m1_tf_slots, width=w, label="ParallelPatchTF", color="tab:blue", alpha=0.85)
    ax3.set_xticks(x)
    ax3.set_xticklabels(slots)
    ax3.set_ylabel("Held-Out Cross-Entropy")
    ax3.set_title("Mode 1 Per-Slot Horizon CE (K=4)")
    ax3.grid(True, axis="y", alpha=0.3)
    ax3.legend(fontsize=8.5)

    fig.suptitle("KLM Stage 2C — Multi-Token Patch (K=4): Parallel MTP & Hierarchical Local-AR", fontsize=12)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=140)
    plt.close(fig)
    print(f"  [Saved Stage 2C multi-token plot -> {plot_path}]")


def run_experiment(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from klm.block import KLM3DBlock
    from klm.model import causal_diff, make_causal_mask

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
        # Return contiguous windows of length block_size + K (= 52 tokens = 13 patches)
        win_len = args.block_size + K
        max_start = len(src) - win_len - 1
        ix = torch.randint(0, max_start, (args.batch_size,), generator=gen)
        return torch.stack([src[i : i + win_len] for i in ix]).to(device)

    # =========================================================================
    # Shared Patch-KLM Backbone Helper
    # =========================================================================
    class PatchKLMBackbone(nn.Module):
        def __init__(self, v_size: int, d_tok: int = 24, d_sem: int = 48, d_syn: int = 16, n_loops: int = 2) -> None:
            super().__init__()
            self.d_tok = d_tok
            self.d_sem = d_sem
            self.d_syn = d_syn
            self.n_loops = n_loops
            self.tok_emb = nn.Embedding(v_size, d_tok)
            self.patch_sem = nn.Linear(K * d_tok, d_sem, bias=False)
            self.patch_syn = nn.Linear(K * d_tok, d_syn, bias=False)
            self.pos_syn = nn.Embedding(64, d_syn)
            nn.init.normal_(self.pos_syn.weight, std=0.02)
            self.shared_block = KLM3DBlock(
                d_sem=d_sem,
                d_syn=d_syn,
                n_heads=4,
                kernel_size=3,
                dropout=0.05,
                detach_inertia_for_attn=True,
            )
            self.out_norm = nn.LayerNorm(d_sem + d_syn)

        def forward(self, patch_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            # patch_ids: [B, N, K]
            B, N, _ = patch_ids.shape
            flat = self.tok_emb(patch_ids).reshape(B, N, K * self.d_tok)
            p_sem = self.patch_sem(flat)
            pos_ids = torch.arange(N, device=patch_ids.device).clamp_max(63).unsqueeze(0)
            h_syn = self.patch_syn(flat) + self.pos_syn(pos_ids)
            v_sem = causal_diff(p_sem)
            mask = make_causal_mask(N, patch_ids.device)
            prev_err = torch.zeros_like(p_sem)

            cur_p, cur_v, cur_syn = p_sem, v_sem, h_syn
            p_hat_last = p_sem
            last_gate = None
            for _ in range(self.n_loops):
                cur_p, cur_v, cur_syn, p_hat_last, aux = self.shared_block(
                    cur_p, cur_v, cur_syn, prev_err, mask
                )
                last_gate = aux["reflection_gate"]
                if N > 1:
                    prev_err = F.pad(p_sem[:, 1:, :] - p_hat_last[:, :-1, :].detach(), (0, 0, 1, 0))
            ctx = self.out_norm(torch.cat([cur_p, cur_syn], dim=-1))
            return ctx, p_sem, p_hat_last, last_gate

    # =========================================================================
    # Mode 1A: ParallelPatchKLM (K=4 parallel tokens from phrase KLM state)
    # =========================================================================
    class ParallelPatchKLM(nn.Module):
        def __init__(self, v_size: int) -> None:
            super().__init__()
            self.backbone = PatchKLMBackbone(v_size, d_tok=24, d_sem=48, d_syn=16, n_loops=2)
            self.out_proj = nn.Linear(64, K * 24)
            self.vocab_bias = nn.Parameter(torch.zeros(v_size))

        def forward(self, patch_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
            B, N, _ = patch_ids.shape
            ctx, p_sem, p_hat, gate = self.backbone(patch_ids)
            pred_tok = self.out_proj(ctx).reshape(B, N, K, 24)
            logits = torch.matmul(pred_tok, self.backbone.tok_emb.weight.T) + self.vocab_bias
            return {"logits": logits, "p_sem": p_sem, "p_hat": p_hat, "gate": gate}

    # =========================================================================
    # Mode 1B: ParallelPatchTransformer (Parameter-matched K=4 baseline)
    # =========================================================================
    class ParallelPatchTransformer(nn.Module):
        def __init__(self, v_size: int) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(v_size, 24)
            self.in_proj = nn.Linear(K * 24, 64)
            self.pos = nn.Embedding(64, 64)
            layer = nn.TransformerEncoderLayer(
                d_model=64, nhead=4, dim_feedforward=192, dropout=0.05, batch_first=True, norm_first=True
            )
            self.enc = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
            self.out_proj = nn.Linear(64, K * 24)
            self.vocab_bias = nn.Parameter(torch.zeros(v_size))

        def forward(self, patch_ids: torch.Tensor) -> torch.Tensor:
            B, N, _ = patch_ids.shape
            flat = self.tok_emb(patch_ids).reshape(B, N, K * 24)
            pos_ids = torch.arange(N, device=patch_ids.device).clamp_max(63).unsqueeze(0)
            h = self.in_proj(flat) + self.pos(pos_ids)
            h = self.enc(h, mask=make_causal_mask(N, patch_ids.device))
            pred_tok = self.out_proj(h).reshape(B, N, K, 24)
            return torch.matmul(pred_tok, self.tok_emb.weight.T) + self.vocab_bias

    # =========================================================================
    # Mode 2A: HierarchicalPatchKLM (K=4 KLM backbone + Tiny Local Causal GRU)
    # =========================================================================
    class HierarchicalPatchKLM(nn.Module):
        def __init__(self, v_size: int) -> None:
            super().__init__()
            self.backbone = PatchKLMBackbone(v_size, d_tok=24, d_sem=48, d_syn=16, n_loops=2)
            self.bos_emb = nn.Parameter(torch.zeros(1, 1, 24))
            self.local_init = nn.Linear(64, 48)
            self.local_gru = nn.GRU(input_size=24, hidden_size=48, batch_first=True)
            self.local_out = nn.Linear(48, 24)
            self.vocab_bias = nn.Parameter(torch.zeros(v_size))

        def forward(self, in_patches: torch.Tensor, tgt_patches: torch.Tensor) -> Dict[str, torch.Tensor]:
            # in_patches: [B, N, K] = P_0..P_{N-1}; tgt_patches: [B, N, K] = P_1..P_N
            B, N, _ = in_patches.shape
            ctx, p_sem, p_hat, gate = self.backbone(in_patches)  # [B, N, 64]

            # Strictly causal teacher-forced local inputs: [<bos>, tgt_0, tgt_1, ..., tgt_{K-2}]
            tgt_emb = self.backbone.tok_emb(tgt_patches[:, :, :-1])  # [B, N, K-1, 24]
            bos = self.bos_emb.expand(B, N, 1, 24)
            local_in = torch.cat([bos, tgt_emb], dim=2).reshape(B * N, K, 24)
            h0 = torch.tanh(self.local_init(ctx)).reshape(1, B * N, 48)

            local_h, _ = self.local_gru(local_in, h0)  # [B*N, K, 48]
            pred_tok = self.local_out(local_h).reshape(B, N, K, 24)
            logits = torch.matmul(pred_tok, self.backbone.tok_emb.weight.T) + self.vocab_bias
            return {"logits": logits, "p_sem": p_sem, "p_hat": p_hat, "gate": gate}

    # =========================================================================
    # Mode 2B: SingleTokenTransformer (Standard 1-token causal Transformer)
    # =========================================================================
    class SingleTokenTransformer(nn.Module):
        def __init__(self, v_size: int, d_model: int = 44) -> None:
            super().__init__()
            self.emb = nn.Embedding(v_size, d_model)
            self.pos = nn.Embedding(args.block_size + K, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=4, dim_feedforward=d_model * 4, dropout=0.05, batch_first=True, norm_first=True
            )
            self.enc = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
            self.head = nn.Linear(d_model, v_size)

        def forward(self, x_ids: torch.Tensor) -> torch.Tensor:
            _, T = x_ids.shape
            pos_ids = torch.arange(T, device=x_ids.device).unsqueeze(0)
            h = self.emb(x_ids) + self.pos(pos_ids)
            h = self.enc(h, mask=make_causal_mask(T, x_ids.device))
            return self.head(h)

    m1_klm = ParallelPatchKLM(vocab_size).to(device)
    m1_tf = ParallelPatchTransformer(vocab_size).to(device)
    m2_klm = HierarchicalPatchKLM(vocab_size).to(device)
    m2_tf = SingleTokenTransformer(vocab_size, d_model=44).to(device)

    def nparams(m: nn.Module) -> int:
        return sum(p.numel() for p in m.parameters())

    print(f"[Stage 2C: Multi-Token Patch KLM (K={K})] Source={source_name} | Vocab={vocab_size} | Device={device}")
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
        win = get_batch(train_data)  # [B, block_size + K]
        # Patch views: P_0..P_{N-1} -> P_1..P_N (exact targets: tokens K .. block_size+K-1)
        in_p = win[:, :-K].reshape(args.batch_size, n_patches, K)
        tgt_p = win[:, K:].reshape(args.batch_size, n_patches, K)

        # Single-token view for Mode 2B (predicts tokens 1..block_size+K-1; slice [K-1:] matches tgt_p exactly!)
        st_in = win[:, :-1]
        st_tgt = win[:, 1:]

        # 1. ParallelPatchKLM
        m1_klm.train()
        opts[0].zero_grad()
        o1 = m1_klm(in_p)
        loss1 = F.cross_entropy(o1["logits"].reshape(-1, vocab_size), tgt_p.reshape(-1))
        loss1 = loss1 + 0.10 * cosine_inertia(o1["p_hat"], o1["p_sem"])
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
        loss2 = loss2 + 0.10 * cosine_inertia(o2["p_hat"], o2["p_sem"])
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
                    # Evaluate SingleTokenTransformer on the EXACT same target tokens [K:] (indices K-1: in st_tgt)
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

    # Benchmark forward throughput (tokens/sec on CPU)
    with torch.no_grad():
        bench_w = val_batches[0]
        B = bench_w.size(0)
        bin_p = bench_w[:, :-K].reshape(B, n_patches, K)
        btgt_p = bench_w[:, K:].reshape(B, n_patches, K)
        total_toks = B * args.block_size * 20

        t0 = time.perf_counter()
        for _ in range(20):
            m1_klm(bin_p)
        tps_m1_klm = total_toks / max(1e-6, time.perf_counter() - t0)

        t0 = time.perf_counter()
        for _ in range(20):
            m2_klm(bin_p, btgt_p)
        tps_m2_klm = total_toks / max(1e-6, time.perf_counter() - t0)

        t0 = time.perf_counter()
        for _ in range(20):
            m2_tf(bench_w[:, :-1])
        tps_m2_tf = total_toks / max(1e-6, time.perf_counter() - t0)

    print("\n[Stage 2C Summary: Per-Slot Horizon CE & Forward Throughput]")
    print("  Mode 1 ParallelPatchKLM slots (t+1..t+4): " + " | ".join(f"{v:.3f}" for v in m1_klm_slots_final))
    print("  Mode 1 ParallelPatchTF  slots (t+1..t+4): " + " | ".join(f"{v:.3f}" for v in m1_tf_slots_final))
    print(
        f"  Forward Throughput -> ParallelPatchKLM: {tps_m1_klm:,.0f} tok/s | "
        f"HierarchicalPatchKLM: {tps_m2_klm:,.0f} tok/s | "
        f"SingleTokenTF: {tps_m2_tf:,.0f} tok/s"
    )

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
            gate_m1_final,
            gate_m2_final,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2C: Multi-Token Patch KLM (K=4) Benchmark")
    p.add_argument("--data-path", type=str, default="")
    p.add_argument("--cache-path", type=str, default="data/tinyshakespeare.txt")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--max-tokens", type=int, default=120000)
    p.add_argument("--max-vocab", type=int, default=512)
    p.add_argument("--patch-size", type=int, default=4)
    p.add_argument("--block-size", type=int, default=48)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--plot-path", type=str, default="stage2c_multitoken_klm.png")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())