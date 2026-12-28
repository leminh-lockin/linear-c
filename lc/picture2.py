"""Run 002 figures from a finished test2_clean run. python -m lc.picture2 RUN_FOLDER PASSAGES.png SIGNS.png

Passages: one test passage in H, L and S with the model's answers. It is the passage whose mean CER over the three arms is the median, so it is typical, not picked.
Signs: the 40 most used signs on the training text, before and after training.
"""
import json, sys
from collections import Counter
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from . import signs as S
from .compare2 import load
from .confusion import align
from .test2 import pictures

GOOD, BAD = "#1a7f37", "#c62828"


def passages(folder, out, arms=("H", "L_s0", "S256_s0")):
    folder = Path(folder); rows = load(folder); cfg = json.loads((folder / "config.json").read_text()); at = {a: np.load(folder / f"arm_{a}.npy") for a in arms if a != "H"}
    ids = sorted(rows["H"], key=lambda i: (np.mean([min(1, rows[a][i]["cer"]) for a in arms]), i)); page = ids[(len(ids) - 1) // 2]; ref = rows["H"][page]["ref"]
    name = {"H": "Human font", "L": "Learned letters", "S256": "Learned signs"}; N = 105; al = {a: align(S.tidy(ref), S.tidy(rows[a][page]["text"])) for a in arms}; lines = max(-(-len(v) // N) for v in al.values())
    fig, axes = plt.subplots(2 * len(arms), 1, figsize=(10, 4.0 * len(arms)), gridspec_kw=dict(height_ratios=[2.5, .22 * lines + .1] * len(arms)))
    for k, arm in enumerate(arms):
        im = pictures(arm, [ref], at, cfg["H"], cfg["H512"])[0]; ax, tx = axes[2 * k], axes[2 * k + 1]; r = rows[arm][page]
        if im.shape == (256, 256): im = np.concatenate([im[:128], np.ones((128, 8)) * .8, im[128:]], 1)  # square pages are drawn as two halves
        ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{name[arm.split('_')[0]]}: {100 * min(1, r['cer']):.1f}% error on this passage, 64 visual tokens", loc="left", fontsize=10)
        cells = [(y or "_", x == y) for x, y in al[arm]]; tx.set(xlim=(0, N), ylim=(lines, 0)); tx.axis("off")
        for ok, color in ((True, GOOD), (False, BAD)):  # one string per line and colour; the font is monospaced
            for j in range(0, len(cells), N): 
                for i, (c, good) in enumerate(cells[j:j + N]):
                    if good == ok: tx.text(i + .5, j // N + .5, c if ok or c != " " else "·", color=color, fontsize=7.6, family="monospace", ha="center", va="center", weight="normal" if ok else "bold")
    fig.tight_layout(h_pad=.3); fig.savefig(out, dpi=140); plt.close(fig); return page


def chart(before, after, signs, out, n=40):
    s = S.sign_set(len(signs)); c = Counter(k for i in range(3000) for k in s.encode(S.passage("train", f"chart-{i}"))); top = [i for i, _ in c.most_common(n)]
    fig, axes = plt.subplots(4, 1, figsize=(10, 6.2))
    for r, ax in enumerate(axes):
        part = top[r * 10:(r + 1) * 10]; gap = np.ones((16, 4)); im = np.concatenate([np.concatenate([before[i], np.ones((16, 1)) * .8, after[i], gap], 1) for i in part], 1)
        ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); ax.set_yticks([]); ax.set_xticks([16 + 37 * k for k in range(len(part))], ["“" + signs[i].replace(" ", "␣") + "”" for i in part], fontsize=11); ax.tick_params(length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.suptitle("The 40 most used signs: before training (left) and after (right). ␣ is a space", fontsize=11); fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)


def main():
    folder, a, b = sys.argv[1:]; print("page", passages(folder, a)); cfg = json.loads((Path(folder) / "config.json").read_text()); path = Path(cfg["arms"]["S256_s0"])
    chart(np.load(path.parent / "g_00000.npy"), np.load(Path(folder) / "arm_S256_s0.npy"), S.sign_set(256).signs, b)


if __name__ == "__main__": main()
