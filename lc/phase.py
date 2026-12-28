"""Run 002, 4.1: blank tokens or patch phase? python -m lc.phase conditions|map

Every condition puts the same text on a fixed canvas at an exact offset. Validation pages only.
"""
import sys
import torch
from . import glyphs, pages as P
from .plans import HUMAN
from .read import CAP, png
from .runs import ROOT, Run
from .vlm import Qwen, to_png_image

S0 = "results/20261228_021737_e3_shapes_16x16_UbuntuSansMono-300_s0_n1200/g_01000.npy"
PAGES = range(200, 240)
# name: (canvas width, canvas height, px right, px down, columns)
COND = {"A_grid_64": (512, 128, 0, 0, 32), "B_grid_blank_85": (544, 160, 0, 0, 32), "C_moved4_85": (544, 160, 4, 4, 32), "D_moved4right_31col_64": (512, 128, 4, 0, 31),
        "D0_grid_31col_64": (512, 128, 0, 0, 31), "E_moved16_85": (544, 160, 16, 16, 32), "E_moved32_85": (544, 160, 32, 32, 32)}


def place(atlas, refs, W, H, dx, dy):
    body = P.compose(atlas, refs); h, w = len(refs[0]) * atlas.shape[1], len(refs[0][0]) * atlas.shape[2]
    out = body.new_ones(len(refs), H, W); assert dy + h <= H and dx + w <= W
    out[:, dy:dy + h, dx:dx + w] = body[:, :h, :w]
    return out


def read(q, run, atlas, cond, idx=PAGES, split="val", batch=8, **tags):
    W, H, dx, dy, cols = cond; out = []; idx = list(idx)
    for k in range(0, len(idx), batch):
        run.check_stop(); refs = [[r[:cols] for r in P.page_rows(split, i)] for i in idx[k:k + batch]]
        for i, r, g in zip(idx[k:k + batch], refs, q.generate([png(to_png_image(p)) for p in place(torch.as_tensor(atlas), refs, W, H, dx, dy)], CAP)):
            rec = dict(split=split, page=i, **tags, ref="\n".join(r), **g, cer=P.cer("".join(r), g["text"])); run.row(**rec); out.append(rec)
    return out


def main():
    import numpy as np
    what = sys.argv[1]; h, h2 = HUMAN["16x16"]
    arms = {"human": glyphs.atlas(h[0], 16, 16, *h[1:]), "human2": glyphs.atlas(h2[0], 16, 16, *h2[1:])}
    if what == "conditions": arms["s0"] = np.load(ROOT / S0)
    conds = COND if what == "conditions" else {f"x{x}_y{y}": (544, 160, x, y, 32) for y in (0, 4, 8, 12) for x in (0, 4, 8, 12)}
    run, q, m = Run(f"phase_{what}", conditions=conds), Qwen(), {}
    for c, v in conds.items():
        for k, a in arms.items():
            r = read(q, run, a, v, check=c, arm=k); m[f"{c}/{k}"] = dict(cer=P.bootstrap([x["cer"] for x in r]), tokens=r[0]["visual_tokens"], runaways=sum(x["runaway"] for x in r))
            print(c, k, m[f"{c}/{k}"]["tokens"], [round(x, 4) for x in m[f"{c}/{k}"]["cer"]], m[f"{c}/{k}"]["runaways"], flush=True); run.finish(m, "running")
    run.finish(m)


if __name__ == "__main__": main()
