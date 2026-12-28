"""Strings, pages, CER and the paired bootstrap."""
import hashlib, random
import numpy as np
import torch

ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
INDEX = {c: i for i, c in enumerate(ALPHABET)} | {" ": 36}  # 36 = empty cell, only in English pages
COLS, ROWS = 32, 8


def page_rows(split, i, rows=ROWS, cols=COLS):
    """Random page number i of a split. The seed depends on (split, i) only."""
    if split not in ("train", "val", "test"):
        raise ValueError(split)
    seed = int.from_bytes(hashlib.sha256(f"linear-c/{split}/{i}".encode()).digest()[:8], "big")
    rng = random.Random(seed)
    return ["".join(rng.choice(ALPHABET) for _ in range(cols)) for _ in range(rows)]


WORDS = ("the of and to in is that for it as was with be by on not he his but at are this have from or had an they which one you were all her she "
         "there would their we him been has when who will no more if out so up said what its about than into them can only other time new some could these two "
         "may first then do any like my now over such our man me even most made after also did many before must through years where much way well down should "
         "because each just those people how too little state good very make world still see own work long here get both between life being under never day same "
         "another know while last might us great old year off come since against go came right used take three house water found school night small letters").split()


def text_rows(kind, split, i, rows=ROWS, cols=COLS):
    """kind: random, uuid (32 hex digits per row, no dashes) or english (common words, single spaces)."""
    if kind == "random": return page_rows(split, i, rows, cols)
    rng = random.Random(int.from_bytes(hashlib.sha256(f"linear-c/{kind}/{split}/{i}".encode()).digest()[:8], "big"))
    if kind == "uuid": return ["".join(rng.choice("0123456789abcdef") for _ in range(cols)) for _ in range(rows)]
    out = []
    for _ in range(rows):
        line = rng.choice(WORDS)
        while len(line) < cols - 1:
            fit = [w for w in WORDS if len(line) + 1 + len(w) <= cols]
            if not fit: break
            line += " " + rng.choice(fit)
        out.append(line.ljust(cols))
    return out


def pad32(n):
    return (n + 31) // 32 * 32


def compose(atlas, pages, shift=(0, 0)):
    """atlas (36,h,w), gray in [0,1], 1 = white. pages: list of row lists. Returns (B,H,W); differentiable."""
    _, h, w = atlas.shape
    idx = torch.tensor([[[INDEX[c] for c in r] for r in p] for p in pages], device=atlas.device)
    b, rows, cols = idx.shape
    if (idx == 36).any(): atlas = torch.cat([atlas, atlas.new_ones(1, h, w)])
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


MERGE = str.maketrans("li0", "11o")  # secondary score only: lookalikes l=1=i and 0=o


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
