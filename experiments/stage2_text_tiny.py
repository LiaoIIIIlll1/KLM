"""Stage 2A (v3): MinimalKLM3D v3 vs Parameter-Matched TinyTransformer on Real Text.

Demonstrates both the massive PPL jump from KLM3DBlock v3 (substep symplectic integration,
intra-block causal error, residual adapter fusion, readout projection) and the residual
structural limitation of single-token discrete trajectories that motivates Stage 2B/2C.
"""

import argparse
import math
import os
import re
import sys
import urllib.request
from collections import Counter
from typing import Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

FUNCTION_WORDS = {
    "the", "a", "an", "of", "to", "in", "is", "are", "was", "were", "be", "been",
    "and", "or", "that", "this", "these", "those", "with", "for", "on", "at", "by",
    "as", "from", "it", "its", "i", "you", "your", "he", "him", "his", "she", "her",
    "we", "us", "our", "they", "them", "their", "my", "me", "not", "do", "does",
    "did", "have", "has", "had", "will", "would", "shall", "should", "may", "might",
    "can", "could", "all", "no", "so", "what", "which", "who", "whom", "there",
    "here", "thy", "thou", "thee", "hath", "doth", "art",
}

TURN_TOKENS = {
    "but", "yet", "however", "though", "although", "because", "if", "then", "unless",
    "while", "whereas", "nevertheless", "therefore", "nay", "nor",
    ".", "!", "?", ";", ":",
}

FALLBACK_CORPUS = (
    "Before we proceed any further, hear me speak. "
    "You are all resolved rather to die than to famish. "
    "First, you know Caius Marcius is chief enemy to the people. "
    "We know it, we know it. Let us kill him, and we will have corn at our own price. "
    "No more talking on it; let it be done: away, away! "
    "One word, good citizens. We are accounted poor citizens, the patricians good. "
    "What authority surfeits on would relieve us: if they would yield us but the superfluity, "
    "while it were wholesome, we might guess they relieved us humanely; "
    "but they think we are too dear: the leanness that afflicts us is as an inventory to particularize their abundance. "
    "However, patience must be measured against necessity, because hunger breaks stone walls. "
    "The noble senate cares for order, yet the common crowd cries for bread in the square. "
    "A smooth argument moves forward by habit, but a sharp objection turns the whole debate around. "
    "When winter arrives, the river slows under ice; therefore the boats stay tied along the wooden pier. "
    "The watchman climbs the tower every evening, although the fog hides the distant hills from sight. "
    "If the messenger reaches the gate before dawn, the council will open the eastern road at once. "
    "Otherwise, the riders must wait until the storm passes over the valley and clears the ridge. "
) * 35


def load_text(data_path: str, cache_path: str, offline: bool) -> Tuple[str, str]:
    """Load local file, cached TinyShakespeare, downloaded TinyShakespeare, or offline fallback."""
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
                headers={"User-Agent": "KLM-Stage2-Benchmark/1.0"},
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
    """Split text into lowercase words and standalone punctuation marks."""
    return re.findall(r"[A-Za-z']+|[.,!?;:]", text.lower())


def build_vocab(tokens: List[str], max_vocab: int) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Build top-K word vocabulary with <unk> at index 0."""
    counts = Counter(tokens)
    vocab = ["<unk>"] + [tok for tok, _ in counts.most_common(max_vocab - 1)]
    stoi = {tok: i for i, tok in enumerate(vocab)}
    itos = {i: tok for i, tok in enumerate(vocab)}
    return stoi, itos


def classify_token(tok: str) -> str:
    """Classify a token into 'turn', 'function', or 'content'."""
    if tok in TURN_TOKENS:
        return "turn"
    if tok in FUNCTION_WORDS or tok == "<unk>":
        return "function"
    return "content"


def save_stage2_plot(
    plot_path: str,
    eval_steps: List[int],
    klm_ppls: List[float],
    tf_ppls: List[float],
    subspace_stats: Dict[str, Tuple[float, float]],
    sample_tokens: List[str],
    sample_gates: List[float],
) -> None:
    """Generate a 3-panel Stage 2A diagnostic plot for CI artifacts."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [Skip plot] matplotlib not installed.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    ax1 = axes[0]
    ax1.plot(eval_steps, klm_ppls, marker="o", lw=2.0, label="MinimalKLM3D v3", color="tab:green")
    ax1.plot(eval_steps, tf_ppls, marker="s", lw=2.0, ls="--", label="TinyTransformer", color="tab:blue")
    ax1.set_title("Held-Out Validation Perplexity")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Validation PPL (lower is better)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2 = axes[1]
    cats = ["content", "function", "turn"]
    labels = ["Content\nWords", "Function\nWords", "Turns &\nPunct"]
    sem_vals = [subspace_stats[c][0] * 100.0 for c in cats]
    syn_vals = [subspace_stats[c][1] * 100.0 for c in cats]
    x = list(range(len(cats)))
    ax2.bar(x, sem_vals, width=0.5, label="Semantic Axis (d_sem)", color="tab:blue", alpha=0.85)
    ax2.bar(x, syn_vals, width=0.5, bottom=sem_vals, label="Syntax Axis (d_syn)", color="tab:orange", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Energy Share (%)")
    ax2.set_title("Orthogonal Subspace Energy Split")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8)

    ax3 = axes[2]
    n_show = min(28, len(sample_tokens))
    toks = sample_tokens[:n_show]
    gates = sample_gates[:n_show]
    colors = ["tab:red" if classify_token(t) == "turn" else "tab:blue" for t in toks]
    ax3.bar(range(n_show), gates, color=colors, alpha=0.85)
    ax3.set_xticks(range(n_show))
    ax3.set_xticklabels(toks, rotation=60, ha="right", fontsize=7.5)
    ax3.set_ylim(0.0, 1.05)
    ax3.set_ylabel("Reflection Gate g_t")
    ax3.set_title("Gate Profile (Red = Turn/Punct)")
    ax3.grid(True, axis="y", alpha=0.3)

    fig.suptitle("KLM Stage 2A (v3) — Single-Token Text Benchmark & Diagnostic Boundary", fontsize=12)
    plt.tight_layout()
    out_dir = os.path.dirname(os.path.abspath(plot_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(plot_path, dpi=140)
    plt.close(fig)
    print(f"  [Saved Stage 2A analysis plot -> {plot_path}]")


def run_experiment(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from klm.config import KLMConfig
    from klm.losses import KLMTextLoss
    from klm.model import MinimalKLM3D, make_causal_mask

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    text, source_name = load_text(args.data_path, args.cache_path, args.offline)
    tokens = tokenize_words(text)
    if args.max_tokens > 0 and len(tokens) > args.max_tokens:
        tokens = tokens[: args.max_tokens]

    stoi, itos = build_vocab(tokens, args.max_vocab)
    vocab_size = len(stoi)
    ids = [stoi.get(tok, 0) for tok in tokens]
    unk_rate = ids.count(0) / max(1, len(ids))
    data = torch.tensor(ids, dtype=torch.long)

    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]

    def get_batch(src: torch.Tensor, gen: torch.Generator | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        max_start = len(src) - args.block_size - 1
        ix = torch.randint(0, max_start, (args.batch_size,), generator=gen)
        x = torch.stack([src[i : i + args.block_size] for i in ix]).to(device)
        y = torch.stack([src[i + 1 : i + args.block_size + 1] for i in ix]).to(device)
        return x, y

    # 1. MinimalKLM3D v3 (~79k params)
    cfg = KLMConfig(
        vocab_size=vocab_size,
        d_sem=56,
        d_syn=16,
        rank=48,
        n_heads=4,
        n_loops=2,
        dropout=0.05,
        max_pos=128,
        init_temperature=0.5,
    )
    klm = MinimalKLM3D(cfg).to(device)
    klm_params = sum(p.numel() for p in klm.parameters())

    # 2. Parameter-matched TinyTransformer baseline (~80k params)
    class TinyTransformer(nn.Module):
        def __init__(self, vocab_size: int, d_model: int = 48, n_heads: int = 4) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, d_model)
            self.pos = nn.Embedding(args.block_size, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 4,
                dropout=0.05,
                batch_first=True,
                norm_first=True,
            )
            self.enc = nn.TransformerEncoder(
                layer, num_layers=1, enable_nested_tensor=False
            )
            self.head = nn.Linear(d_model, vocab_size)

        def forward(self, x_ids: torch.Tensor) -> torch.Tensor:
            _, seq_len = x_ids.shape
            pos = torch.arange(seq_len, device=x_ids.device).unsqueeze(0)
            h = self.emb(x_ids) + self.pos(pos)
            mask = make_causal_mask(seq_len, x_ids.device)
            h = self.enc(h, mask=mask)
            return self.head(h)

    tf = TinyTransformer(vocab_size=vocab_size, d_model=48, n_heads=4).to(device)
    tf_params = sum(p.numel() for p in tf.parameters())

    print(
        f"[Stage 2A v3: KLM3DBlock v3 Substep + Readout Transition] Source={source_name} | "
        f"Tokens={len(tokens):,} | Vocab={vocab_size} (unk={unk_rate * 100:.1f}%) | Device={device}"
    )
    print(f"  MinimalKLM3D v3 params: {klm_params:,}")
    print(f"  TinyTransformer params: {tf_params:,}")

    opt_klm = torch.optim.AdamW(klm.parameters(), lr=args.lr, weight_decay=1e-2)
    opt_tf = torch.optim.AdamW(tf.parameters(), lr=args.lr, weight_decay=1e-2)
    sched_klm = torch.optim.lr_scheduler.CosineAnnealingLR(opt_klm, T_max=args.steps, eta_min=args.lr * 0.1)
    sched_tf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_tf, T_max=args.steps, eta_min=args.lr * 0.1)

    klm_loss_fn = KLMTextLoss(w_inertia=0.05, w_ortho=0.05, w_smooth=0.005)
    turn_id_set = {idx for tok, idx in stoi.items() if tok in TURN_TOKENS}

    val_gen = torch.Generator().manual_seed(args.seed + 999)
    val_batches = [get_batch(val_data, gen=val_gen) for _ in range(12)]

    def evaluate() -> Tuple[float, float, float]:
        klm.eval()
        tf.eval()
        klm_ce_sum, tf_ce_sum, gate_sum = 0.0, 0.0, 0.0
        with torch.no_grad():
            for xv, yv in val_batches:
                v_out = klm(xv)
                klm_ce_sum += F.cross_entropy(
                    v_out["logits"].reshape(-1, vocab_size), yv.reshape(-1)
                ).item()
                tf_ce_sum += F.cross_entropy(
                    tf(xv).reshape(-1, vocab_size), yv.reshape(-1)
                ).item()
                gate_sum += v_out["reflection_gate"].mean().item()
        n = len(val_batches)
        return klm_ce_sum / n, tf_ce_sum / n, gate_sum / n

    eval_steps: List[int] = []
    klm_ppls: List[float] = []
    tf_ppls: List[float] = []

    log_every = max(1, args.steps // 5)
    for step in range(1, args.steps + 1):
        xb, yb = get_batch(train_data)

        klm.train()
        opt_klm.zero_grad()
        out = klm(xb, coord_noise_std=0.01)
        ld = klm_loss_fn(out, yb, klm.emb_sem.weight, klm.emb_syn.weight)

        is_smooth = torch.ones_like(xb, dtype=out["reflection_gate"].dtype)
        for tid in turn_id_set:
            is_smooth = is_smooth * (xb != tid).to(is_smooth.dtype)
        gate_sparse_loss = (out["reflection_gate"].squeeze(-1) * is_smooth).mean()
        total_klm_loss = ld["loss"] + args.w_gate_sparse * gate_sparse_loss

        total_klm_loss.backward()
        torch.nn.utils.clip_grad_norm_(klm.parameters(), 1.0)
        opt_klm.step()
        sched_klm.step()

        tf.train()
        opt_tf.zero_grad()
        tf_logits = tf(xb)
        tf_loss = F.cross_entropy(tf_logits.reshape(-1, vocab_size), yb.reshape(-1))
        tf_loss.backward()
        torch.nn.utils.clip_grad_norm_(tf.parameters(), 1.0)
        opt_tf.step()
        sched_tf.step()

        if step % log_every == 0 or step == args.steps:
            v_klm, v_tf, mean_g = evaluate()
            ppl_klm = math.exp(min(v_klm, 20.0))
            ppl_tf = math.exp(min(v_tf, 20.0))
            eval_steps.append(step)
            klm_ppls.append(ppl_klm)
            tf_ppls.append(ppl_tf)
            print(
                f"  Step {step:4d}/{args.steps} | "
                f"KLM val_CE={v_klm:.4f} (PPL={ppl_klm:6.2f}, gate={mean_g:.3f}, ortho={ld['loss_ortho'].item():.4f}) | "
                f"TF val_CE={v_tf:.4f} (PPL={ppl_tf:6.2f})"
            )

    klm.eval()
    gate_by_cat: Dict[str, List[float]] = {"content": [], "function": [], "turn": []}
    sem_share_by_cat: Dict[str, List[float]] = {"content": [], "function": [], "turn": []}

    with torch.no_grad():
        for xv, _ in val_batches:
            v_out = klm(xv)
            p_sem = v_out["p_pred"]
            h_syn = v_out["h_syn"]
            gates = v_out["reflection_gate"].squeeze(-1)

            sem_rms = p_sem.norm(dim=-1) / math.sqrt(cfg.d_sem)
            syn_rms = h_syn.norm(dim=-1) / math.sqrt(cfg.d_syn)
            sem_frac = sem_rms / (sem_rms + syn_rms + 1e-8)

            B, T = xv.shape
            for b in range(B):
                for t in range(T):
                    tok_str = itos[int(xv[b, t].item())]
                    cat = classify_token(tok_str)
                    gate_by_cat[cat].append(float(gates[b, t].item()))
                    sem_share_by_cat[cat].append(float(sem_frac[b, t].item()))

        sample_x = val_batches[0][0][0:1]
        sample_out = klm(sample_x)
        sample_tokens = [itos[int(i)] for i in sample_x[0].tolist()]
        sample_gates = sample_out["reflection_gate"][0, :, 0].cpu().tolist()

    subspace_stats: Dict[str, Tuple[float, float]] = {}
    print("\n[Orthogonal Subspace & Reflection Gate Diagnostics (Held-Out Val)]")
    for cat in ("content", "function", "turn"):
        g_list = gate_by_cat[cat]
        s_list = sem_share_by_cat[cat]
        g_mean = sum(g_list) / max(1, len(g_list))
        sem_mean = sum(s_list) / max(1, len(s_list))
        syn_mean = 1.0 - sem_mean
        subspace_stats[cat] = (sem_mean, syn_mean)
        print(
            f"  {cat:8s} (n={len(g_list):4d}) -> "
            f"d_sem share={sem_mean * 100:5.1f}% | d_syn share={syn_mean * 100:5.1f}% | "
            f"mean gate g_t={g_mean:.3f}"
        )

    prompt = val_data[:8].unsqueeze(0).to(device)
    gen = klm.generate(prompt, max_new_tokens=28, temperature=0.8, snap_manifold=True)
    decoded = " ".join(itos[i] for i in gen[0].tolist())
    decoded = re.sub(r"\s+([.,!?;:])", r"\1", decoded)
    print(f"\n[KLM Manifold-Snapped Generation (from unseen val prompt)]\n  {decoded}")

    if args.plot_path:
        save_stage2_plot(
            args.plot_path,
            eval_steps,
            klm_ppls,
            tf_ppls,
            subspace_stats,
            sample_tokens,
            sample_gates,
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2A v3: Real Text Single-Token KLM Benchmark")
    p.add_argument("--data-path", type=str, default="")
    p.add_argument("--cache-path", type=str, default="data/tinyshakespeare.txt")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--max-tokens", type=int, default=120000)
    p.add_argument("--max-vocab", type=int, default=512)
    p.add_argument("--block-size", type=int, default=48)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--lr", type=float, default=4e-3)
    p.add_argument("--w-gate-sparse", type=float, default=0.002)
    p.add_argument("--plot-path", type=str, default="stage2_text_analysis.png")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())