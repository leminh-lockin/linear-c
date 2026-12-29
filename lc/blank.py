"""Run 002, after 4.1: where does the blank strip help the human font? python -m lc.blank [pages]

Same glyph pixels in every condition. T: tight 512x128 page (64 visual tokens). S: the same page with a white strip right and below, 544x160 (85 tokens).
2 x 2: the letters' features come from T or S (does the vision encoder profit from blank patches?) x the language model sees the 21 blank tokens or not.
Then: the learned position embeddings of the other grid, and a strip on one side only. Fresh validation pages 240 on.
python -m lc.blank 60 whose: the strip page as it is, but its 21 blank tokens come from another page or from an empty page. Do they carry something about this page?
python -m lc.blank 60 parts: right column, bottom row and corner of the strip from three different pages, or only one of them from another page.
python -m lc.blank 60 parts 300 1: the same on fresh pages from 300 on with the second human font, to repeat the finding.
"""
import sys
import numpy as np
import torch
from transformers.models.qwen3_vl import modeling_qwen3_vl as M
from . import glyphs, pages as P
from .compare2 import ONE_DRAW
from .phase import place
from .plans import HUMAN
from .read import CAP, png
from .runs import ROOT, Run
from .vlm import Qwen, patchify, to_png_image

TIGHT, STRIP = (512, 128), (544, 160)
# name: (canvas the language model is told, canvas that gives the letters' features, grid of the position embeddings of the letters or None)
COND = {"tight": (TIGHT, TIGHT, None), "strip": (STRIP, STRIP, None), "strip_in_encoder_only": (TIGHT, STRIP, None), "strip_in_language_model_only": (STRIP, TIGHT, None),
        "tight_with_strip_positions": (TIGHT, TIGHT, STRIP), "strip_with_tight_positions": (STRIP, STRIP, TIGHT), "right_only": ((640, 128), (640, 128), None), "below_only": ((512, 160), (512, 160), None)}
WHOSE = {"strip": None, "blank_tokens_of_another_page": "other", "blank_tokens_of_an_empty_page": "empty"}
PARTS = {"three_donors": (1, 2, 3), "right_from_another": (1, 0, 0), "bottom_from_another": (0, 1, 0), "corner_from_another": (0, 0, 1)}  # how many pages back in the batch
taps = M.get_vision_interpolation_indices_and_weights


def rolled(x, b, back):
    """Tokens of b strip pages (17 x 5 tokens each), with the right column, bottom row and corner taken from pages `back` places earlier in the batch."""
    z = x.clone().view(b, 5, 17, -1); y = z.clone(); y[:, :4, 16] = z.roll(back[0], 0)[:, :4, 16]; y[:, 4, :16] = z.roll(back[1], 0)[:, 4, :16]; y[:, 4, 16] = z.roll(back[2], 0)[:, 4, 16]; return y.view(x.shape)


def corner(size, unit):
    """Flat numbers, in the model's order, of the tokens (unit 1) or patches (unit 4) that lie in the 512x128 top left corner of a page."""
    W, H = size[0] // 32, size[1] // 32
    return torch.tensor([(r * W + c) * unit + k for r in range(4) for c in range(16) for k in range(unit)])


def mixed_taps(own, other):
    """Position embeddings of the page `own`, but the letters' patches get those of a page of size `other`."""
    def f(grid, *a, **k):
        i, w = taps(grid, *a, **k); n = len(grid); g = grid.new_tensor([[1, other[1] // 16, other[0] // 16]]); i2, w2 = taps(g, *a, **k); per = len(i) // n; i, w = i.clone(), w.clone()
        for b in range(n): at = (b * per + corner(own, 4)).to(i.device); i[at], w[at] = i2[corner(other, 4).to(i.device)], w2[corner(other, 4).to(i.device)]
        return i, w
    return f


class Swap:
    """Replaces the vision encoder's answer: the letters' tokens come from the page `source`, blank tokens (if the language model has any) from the strip page."""
    def __init__(self, q, told, source, positions, whose=None):
        self.whose = whose; self.v, self.told, self.source, self.positions = q.model.model.visual, told, source, positions; self.old = self.v.forward

    def encode(self, atlas_pages, size):
        W, H = size; b = len(atlas_pages); im = atlas_pages.new_ones(b, H, W); im[:, :128, :512] = atlas_pages
        return self.old(patchify(im).to(self.v.dtype), grid_thw=torch.tensor([[1, H // 16, W // 16]] * b, device=im.device), return_dict=True)

    def pages(self, p): self.p = torch.round(p.cuda() * 255) / 255; return self

    def __enter__(self):
        M.get_vision_interpolation_indices_and_weights = mixed_taps(self.source, self.positions) if self.positions else taps
        if self.told != self.source or self.whose: self.v.forward = self.forward
        return self

    def __exit__(self, *a): M.get_vision_interpolation_indices_and_weights = taps; self.v.__dict__.pop("forward", None)

    def forward(self, hidden_states, grid_thw=None, **kw):
        b = len(self.p)
        if isinstance(self.whose, tuple): full = self.encode(self.p, STRIP); full.pooler_output = rolled(full.pooler_output, b, self.whose); full.deepstack_features = [rolled(x, b, self.whose) for x in full.deepstack_features]; return full
        src = self.encode(self.p, self.source); full = self.encode({None: self.p, "other": self.p.roll(1, 0), "empty": torch.ones_like(self.p)}[self.whose], self.told); n = self.told[0] * self.told[1] // 1024
        s, t = corner(self.source, 1).cuda(), corner(self.told, 1).cuda(); per = self.source[0] * self.source[1] // 1024

        def mix(a, z):
            z = z.clone().view(b, n, -1); z[:, t] = a.view(b, per, -1)[:, s]; return z.view(b * n, -1)
        full.pooler_output = mix(src.pooler_output, full.pooler_output); full.deepstack_features = [mix(x, y) for x, y in zip(src.deepstack_features, full.deepstack_features)]; return full


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60; first_page = int(sys.argv[3]) if len(sys.argv) > 3 else 240; font = int(sys.argv[4]) if len(sys.argv) > 4 else 0; ids = list(range(first_page, first_page + n)); h = HUMAN["16x16"][font]; atlas = torch.tensor(glyphs.atlas(h[0], 16, 16, *h[1:]))
    mode = sys.argv[2] if len(sys.argv) > 2 else ""; table = {"": None, "whose": WHOSE, "parts": PARTS}[mode]; cond = {k: (STRIP, STRIP, None, w) for k, w in table.items()} if table else {k: (*v, None) for k, v in COND.items()}
    run, q, m, got = Run("blank" + mode, conditions=cond, pages=n, first_page=first_page, font=h), Qwen(), {}, {}; first = next(iter(cond))
    for name, (told, source, positions, w) in cond.items():
        rows = []
        for k in range(0, n, 8):
            run.check_stop(); refs = [P.page_rows("val", i) for i in ids[k:k + 8]]; body = place(atlas, refs, *TIGHT, 0, 0)
            with Swap(q, told, source, positions, w).pages(body): out = q.generate([png(to_png_image(p)) for p in place(atlas, refs, *told, 0, 0)], CAP)
            for i, r, g in zip(ids[k:k + 8], refs, out): rec = dict(split="val", page=i, check=name, arm="human", ref="\n".join(r), **g, cer=P.cer("".join(r), g["text"])); run.row(**rec); rows.append(rec)
        got[name] = np.minimum(1, [r["cer"] for r in rows]); d = got[name] - got[first]; bs = d[np.random.default_rng(0).integers(0, n, (ONE_DRAW, n))].mean(1)
        m[name] = dict(cer=float(got[name].mean()), **{"minus_" + first: [float(d.mean()), *map(float, np.percentile(bs, [2.5, 97.5]))]}, runaways=sum(r["runaway"] for r in rows), median=float(np.median(got[name])), tokens=rows[0]["visual_tokens"])
        print(name, {k: v if isinstance(v, int) else np.round(v, 4).tolist() for k, v in m[name].items()}, flush=True); run.finish(m, "running")
    run.finish(m)


if __name__ == "__main__": main()
