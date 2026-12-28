"""One string, several alphabets, the model's own answers. python -m lc.picture E4_RUN OUT.png CHECK:ARM[:label] ...

The page is the one whose CER gap between the first two panels is the median gap, so the example is typical, not picked.
Green = read correctly, red = wrong, missing or added (edit alignment). The first 3 of 8 rows are drawn.
"""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, torch
from . import pages as P
from .confusion import align
from .e4 import CHECKS
from .final import load

run, out, *panels = sys.argv[1:]; run = Path(run); data = load(run); panels = [(p + ":").split(":")[:3] for p in panels]
a, b = (data[c, k] for c, k, _ in panels[:2]); ids = sorted(a, key=lambda i: (min(1, a[i]["cer"]) - min(1, b[i]["cer"]), i)); page = ids[len(ids) // 2]
ROWS, W, H = 3, 32, None
fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.75 * len(panels)))
for ax, (check, arm, label) in zip(np.atleast_1d(axes), panels):
    r = data[check, arm][page]; atlas = np.load(run / f"arm_{arm}.npy"); h, w = atlas.shape[1:]; rows = r["ref"].split("\n")
    dy, dx = CHECKS[check].get("shift", (0, 0)); im = P.compose(torch.as_tensor(atlas), [rows], (dy, dx))[0].numpy()[:ROWS * h + dy]
    ax.imshow(im, cmap="gray", vmin=0, vmax=1, extent=(-dx / w, im.shape[1] / w - dx / w, ROWS, -dy / h), interpolation="nearest", aspect="auto")
    k = -1
    for x, y in align(P.strip(r["ref"]), P.strip(r["text"])):
        k += bool(x)
        if k >= ROWS * W: break
        if x: ax.text(k % W + .5, ROWS + .45 + .75 * (k // W), y or "_", color="#1a7f37" if x == y else "#c62828", ha="center", va="center", family="monospace", fontsize=11, weight="normal" if x == y else "bold")
    ax.set(xlim=(-.4, W + .4), ylim=(ROWS + 2.4, -.5), xticks=[], yticks=[]); ax.set_title(f"{label or arm} ({check}): {100 * min(1, r['cer']):.1f}% error on this page; first {ROWS} of {len(rows)} rows, model's answer below", fontsize=10, loc="left")
    for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(); fig.savefig(out, dpi=130); print("page", page)
