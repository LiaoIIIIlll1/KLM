"""Shared leak-free dataset loading, word tokenization, and TF-IDF/SVD manifold utilities."""

import os
import re
import urllib.request
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)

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
    "Meanwhile, messengers arrive from the frontier announcing that the Volscians are in arms and marching toward Rome. "
    "Caius Marcius welcomes the war with fierce pride, eager to meet Aufidius on the bloody field of Corioli. "
) * 45


def load_text(data_path: str, cache_path: str, offline: bool) -> Tuple[str, str]:
    """Load local file, cached TinyShakespeare, downloaded TinyShakespeare, or offline fallback."""
    if data_path:
        with open(data_path, encoding="utf-8") as f:
            return f.read(), f"local:{data_path}"

    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 10_000:
        with open(cache_path, encoding="utf-8") as f:
            return f.read(), f"cached:{cache_path}"

    if not offline:
        try:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            req = urllib.request.Request(
                TINYSHAKESPEARE_URL,
                headers={"User-Agent": "KLM-Benchmark/0.4"},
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


def build_latent_manifold_with_chunks(
    text: str,
    chunk_size: int = 16,
    stride: int = 8,
    max_words: int = 140000,
    tfidf_vocab: int = 1200,
    d_sem: int = 24,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """Project real text chunks into a leak-free continuous semantic manifold via Train-only TF-IDF + SVD."""
    words = re.findall(r"[A-Za-z']+", text.lower())
    if max_words > 0 and len(words) > max_words:
        words = words[:max_words]

    split_word = int(0.88 * len(words))
    train_words, val_words = words[:split_word], words[split_word:]

    def make_chunks(w_list: List[str]) -> List[List[str]]:
        return [
            w_list[i : i + chunk_size]
            for i in range(0, len(w_list) - chunk_size + 1, stride)
        ]

    train_chunks = make_chunks(train_words)
    val_chunks = make_chunks(val_words)

    counts = Counter(train_words)
    vocab = [w for w, _ in counts.most_common(tfidf_vocab)]
    w2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)

    df = np.zeros(V, dtype=np.float64)
    for ch in train_chunks:
        for w in set(ch):
            idx = w2i.get(w)
            if idx is not None:
                df[idx] += 1.0
    idf = np.log((len(train_chunks) + 1.0) / (df + 1.0)) + 1.0

    def chunks_to_tfidf(chunks: List[List[str]]) -> np.ndarray:
        mat = np.zeros((len(chunks), V), dtype=np.float32)
        for r, ch in enumerate(chunks):
            for w in ch:
                idx = w2i.get(w)
                if idx is not None:
                    mat[r, idx] += 1.0
        mat *= idf.astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
        return mat / norms

    X_train = chunks_to_tfidf(train_chunks)
    X_val = chunks_to_tfidf(val_chunks)

    mean_vec = X_train.mean(axis=0, keepdims=True)
    Xc_train = X_train - mean_vec
    cov = (Xc_train.T @ Xc_train) / max(1, len(Xc_train))
    eigvals, eigvecs = np.linalg.eigh(cov)
    top_idx = np.argsort(eigvals)[::-1][:d_sem]
    basis = eigvecs[:, top_idx].astype(np.float32)

    def project_unit(X: np.ndarray) -> np.ndarray:
        Z = (X - mean_vec) @ basis
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
        return Z.astype(np.float32)

    train_texts = [" ".join(ch) for ch in train_chunks]
    val_texts = [" ".join(ch) for ch in val_chunks]
    return project_unit(X_train), project_unit(X_val), train_texts, val_texts


def build_latent_manifold(
    text: str,
    chunk_size: int = 16,
    stride: int = 8,
    max_words: int = 140000,
    tfidf_vocab: int = 1200,
    d_sem: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    train_lat, val_lat, _, _ = build_latent_manifold_with_chunks(
        text, chunk_size, stride, max_words, tfidf_vocab, d_sem
    )
    return train_lat, val_lat
