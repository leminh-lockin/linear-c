"""Run 002, phase B: the sign set, the passages and the pages. python -m lc.signs builds data/signs_{95,256,512}.json and prints the numbers.

A sign is a string of one or more characters. Set 95 is printable ASCII; larger sets add merges of the most frequent neighbours in training text.
"""
import functools, hashlib, json, random, re
from collections import Counter
import numpy as np
import torch
from .runs import ROOT

ASCII = [chr(c) for c in range(32, 127)]
CELLS, MAX_CHARS = 256, 512  # a page of 32 x 8 signs; 64 x 8 letters of 8x16 px must hold the same passage
CELL = {"L": (16, 8), "S256": (16, 16), "S512": (16, 16)}  # h, w
SIZE = {"L": 95, "S256": 256, "S512": 512}
SEED = "linear-c/002"


def rng(*key): return random.Random(int.from_bytes(hashlib.sha256("/".join(map(str, (SEED, *key))).encode()).digest()[:8], "big"))


@functools.lru_cache(None)
def texts(split): return [json.loads(l)["text"] for l in open(ROOT / f"data/arxiv_{split}.jsonl")]


def chunks(text): return re.findall(r" ?[^ ]+| ", text)  # a leading space belongs to its word; merges stay inside one chunk


def learn(train, size):
    """Byte-pair style merges on characters. Ties go to the pair that sorts first, so the result is reproducible."""
    words = Counter(c for t in train for c in chunks(t)); parts = {w: list(w) for w in words}
    pairs, where = Counter(), {}
    for w, n in words.items():
        for p in zip(parts[w], parts[w][1:]): pairs[p] += n; where.setdefault(p, set()).add(w)
    signs, merges = list(ASCII), []
    while len(signs) < size:
        best = min(pairs, key=lambda p: (-pairs[p], p)); merges.append(best); signs.append(best[0] + best[1])
        for w in where.pop(best):
            s, n = parts[w], words[w]
            for p in zip(s, s[1:]): pairs[p] -= n
            new, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and (s[i], s[i + 1]) == best: new.append(s[i] + s[i + 1]); i += 2
                else: new.append(s[i]); i += 1
            parts[w] = new
            for p in zip(new, new[1:]): pairs[p] += n; where.setdefault(p, set()).add(w)
        del pairs[best]
    return signs, merges


class Signs:
    def __init__(self, size):
        d = json.loads((ROOT / f"data/signs_{size}.json").read_text()); self.signs, self.sha = d["signs"], d["sha256"]
        assert hashlib.sha256(json.dumps([d["signs"], d["merges"]]).encode()).hexdigest() == self.sha
        self.index, self.rank = {s: i for i, s in enumerate(self.signs)}, {tuple(p): i for i, p in enumerate(d["merges"])}
        self.word = functools.lru_cache(200_000)(self._word)

    def _word(self, w):
        s = list(w)
        while len(s) > 1:
            r, i = min((self.rank.get(p, 1 << 30), i) for i, p in enumerate(zip(s, s[1:])))
            if r == 1 << 30: break
            p = (s[i], s[i + 1]); new, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and (s[i], s[i + 1]) == p: new.append(s[i] + s[i + 1]); i += 2
                else: new.append(s[i]); i += 1
            s = new
        return tuple(s)

    def encode(self, text): return [self.index[s] for c in chunks(text) for s in self.word(c)]
    def decode(self, ids): return "".join(self.signs[i] for i in ids)


@functools.lru_cache(None)
def sign_set(size): return Signs(size)


def cut(text, fit=256):
    """The longest prefix that ends at a word end, needs at most 256 signs of the given set and has at most 512 characters (no limit for the 512-sign set)."""
    s, n, out = sign_set(fit), 0, ""
    for c in chunks(text):
        k = len(s.word(c))
        if n + k > CELLS or (fit == 256 and len(out) + len(c) > MAX_CHARS): break
        n += k; out += c
    return out.rstrip()


def passage(split, i, fit=256):
    """Validation and test: passage i is the start of abstract i in a fixed shuffled order. Training: a random abstract from a random word on."""
    t = texts(split)
    if split != "train":
        order = list(range(len(t))); rng(split, "order").shuffle(order); return cut(t[order[i]], fit)
    r = rng("train", i); s = r.choice(t); starts = [0] + [m.end() for m in re.finditer(" ", s) if len(s) - m.end() >= 640]
    return cut(s[r.choice(starts):], fit)


def random_page(size, split, i, cells=CELLS):
    """Uniformly random signs. The lone space may not touch another space or an edge, because repeated spaces cannot be scored."""
    s, r, out = sign_set(size), rng("random", size, split, i), []
    while len(out) < cells:
        k = r.randrange(size); g = s.signs[k]; last = s.signs[out[-1]] if out else " "
        if (g[0] == " " and last[-1] == " ") or (g == " " and len(out) == cells - 1): continue
        out.append(k)
    return out


def tidy(s): return re.sub(r"\s+", " ", s).strip()


def compose(atlas, pages, W=512, H=128):
    """atlas (V,h,w); pages: lists of sign numbers, filled row by row; the rest of the page stays white. Differentiable."""
    v, h, w = atlas.shape; cols, rows = W // w, H // h
    idx = torch.full((len(pages), rows * cols), v, device=atlas.device)
    for b, p in enumerate(pages): assert len(p) <= rows * cols; idx[b, :len(p)] = torch.tensor(p, device=atlas.device)
    a = torch.cat([atlas, atlas.new_ones(1, h, w)])
    return a[idx.view(-1, rows, cols)].permute(0, 1, 3, 2, 4).reshape(len(pages), H, W)


def main():
    from .vlm import Qwen
    tok = Qwen("cpu", load=False).tok; train = texts("train")
    for size in (95, 256, 512):
        signs, merges = learn(train, size)
        (ROOT / f"data/signs_{size}.json").write_text(json.dumps(dict(signs=signs, merges=merges, sha256=hashlib.sha256(json.dumps([signs, merges]).encode()).hexdigest())))
    for size in (256, 512):
        ps = [passage("val", i, size) for i in range(300)]; n = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in ps]; s = sign_set(size)
        print(size, "sha", s.sha[:12], "longest", max(map(len, s.signs)), "| characters", np.mean([len(p) for p in ps]).round(1), "tokens", np.mean(n).round(1), "GAIN", (np.mean(n) / 64).round(3),
              "letters/sign", round(sum(map(len, ps)) / sum(len(s.encode(p)) for p in ps), 3), "char-limited", sum(len(p) > 505 for p in ps))
        assert all(s.decode(s.encode(p)) == p for p in ps)
    print("first merges", sign_set(256).signs[95:135]); print("chars per text token", sum(map(len, ps)) / sum(n), "| texts", {k: len(texts(k)) for k in ("train", "val", "test")})


if __name__ == "__main__": main()
