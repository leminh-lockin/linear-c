"""Strings, pages, CER and the paired bootstrap."""
import hashlib, random
import numpy as np
import torch

ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
INDEX = {c: i for i, c in enumerate(ALPHABET)}
COLS, ROWS = 32, 8


def page_rows(split, i, rows=ROWS, cols=COLS):
    """Random page number i of a split. The seed depends on (split, i) only."""
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    seed = int.from_bytes(hashlib.sha256(f"linear-c/{split}/{i}".encode()).digest()[:8], "big")
    rng = random.Random(seed)
    return ["".join(rng.choice(ALPHABET) for _ in range(cols)) for _ in range(rows)]


def pad32(n):
    return (n + 31) // 32 * 32


def compose(atlas, pages, shift=(0, 0)):
    """atlas (36,h,w), gray in [0,1], 1 = white. pages: list of row lists. Returns (B,H,W); differentiable."""
    _, h, w = atlas.shape
    idx = torch.tensor([[[INDEX[c] for c in r] for r in p] for p in pages], device=atlas.device)
    b, rows, cols = idx.shape
    body = atlas[idx].permute(0, 1, 3, 2, 4).reshape(b, rows * h, cols * w)
    dy, dx = shift
    out = body.new_ones(b, pad32(rows * h + dy), pad32(cols * w + dx))
    out[:, dy:dy + rows * h, dx:dx + cols * w] = body
    return out


def strip(s):
    return "".join(s.split())


def edit_distance(a, b):
    if not a or not b:
        return len(a) + len(b)
    b_arr = np.frombuffer(b.encode("utf-32-le"), dtype=np.uint32)
    ramp = np.arange(len(b) + 1)
    prev = ramp.copy()
    for i, ch in enumerate(a, 1):
        cur = np.empty_like(prev)
        cur[0] = i
        cur[1:] = np.minimum(prev[1:] + 1, prev[:-1] + (b_arr != ord(ch)))
        prev = np.minimum.accumulate(cur - ramp) + ramp  # insertions
    return int(prev[-1])


def cer(ref, hyp):
    ref, hyp = strip(ref), strip(hyp)
    if not ref: raise ValueError("empty reference")
    return edit_distance(ref, hyp) / len(ref)


def bootstrap(a, b=None, n=10000, seed=0):
    """Mean of per-page CER (capped at 1), or of the paired difference a-b, with a 95% interval over pages."""
    x = np.minimum(np.asarray(a, float), 1)
    if b is not None:
        y = np.minimum(np.asarray(b, float), 1)
        assert x.shape == y.shape
        x = x - y
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))
