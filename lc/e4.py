"""E4: try to kill the gain. python -m lc.e4 PLAN.json

PLAN: {"split": "test", "pages": 120, "cell": "16x16", "arms": {"human": ["UbuntuSansMono","stretch","plain"], "s0": "results/<run>/g_00800.npy", ...},
       "noise_like": {"noise0": ["human", "s0", 0]}, "checks": ["clean","shift4","english","uuid","jpeg80","resize95"]}
All pages are 8-bit PNG read by the official processor. "noise_like": human letters plus noise of the same norm per letter as the learned change.
"""
import datetime as dt, io, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from . import glyphs, pages as P
from .runs import ROOT, Run


def noise_like(human, learned, seed):
    n = np.random.default_rng(seed).normal(size=human.shape)
    want = np.sqrt(((learned - human) ** 2).sum((1, 2)))
    lo, hi, unit = np.zeros(36), np.full(36, 1e4), n / np.sqrt((n ** 2).sum((1, 2), keepdims=True))
    for _ in range(60):  # clipping to [0,1] shrinks the change, so search the scale letter by letter
        mid = (lo + hi) / 2
        got = np.sqrt(((np.clip(human + mid[:, None, None] * unit, 0, 1) - human) ** 2).sum((1, 2)))
        lo, hi = np.where(got < want, mid, lo), np.where(got < want, hi, mid)
    return (np.round(np.clip(human + hi[:, None, None] * unit, 0, 1) * 255) / 255).astype(np.float32)


def shuffle_like(human, learned, seed):
    """The learned pixel values, shuffled within each letter among pixels that had the same gray level in the human font.
    Same norm and same histogram as the learned change, but no spatial pattern (review of Codex, finding 6)."""
    rng, out = np.random.default_rng(seed), learned.copy()
    for h, l, o in zip(human.reshape(36, -1), learned.reshape(36, -1), out.reshape(36, -1)):
        for v in np.unique(h): i = np.flatnonzero(h == v); o[i] = l[rng.permutation(i)]
    return out


def jpeg80(im):
    b = io.BytesIO(); im.save(b, "JPEG", quality=80); b.seek(0)
    return Image.open(b).convert("RGB")


def resize95(im):
    """5% smaller and back to the same size, so the token count does not change."""
    return im.resize((round(im.width * 0.95), round(im.height * 0.95)), Image.Resampling.BICUBIC).resize(im.size, Image.Resampling.BICUBIC)


CHECKS = {"clean": {}, "shift4": dict(shift=(4, 4)), "shift9x6": dict(shift=(9, 6)), "english": dict(kind_of_text="english"), "uuid": dict(kind_of_text="uuid"),
          "jpeg80": dict(edit=jpeg80), "resize95": dict(edit=resize95)}


def build(plan):
    w, h = map(int, plan["cell"].split("x"))
    arms = {k: glyphs.atlas(v[0], h, w, *v[1:]) if isinstance(v, list) else np.load(ROOT / v) for k, v in plan["arms"].items()}
    for k, (a, b, seed) in plan.get("noise_like", {}).items(): arms[k] = noise_like(arms[a], arms[b], seed)
    for k, (a, b, seed) in plan.get("shuffle_like", {}).items(): arms[k] = shuffle_like(arms[a], arms[b], seed)
    assert all(a.shape == (36, h, w) for a in arms.values())
    return arms


def wanted(plan):
    """Every (check, arm) the plan asks for. "only" limits an arm to some checks."""
    arms = [*plan["arms"], *plan.get("noise_like", {}), *plan.get("shuffle_like", {})]
    return [(c, a) for c in plan["checks"] for a in arms if c in plan.get("only", {}).get(a, plan["checks"])]


def main():
    plan = json.loads(Path(sys.argv[1]).read_text()); arms = build(plan)
    run = Run(f"e4_{plan['split']}_{plan['cell']}", plan=plan)
    for k, a in arms.items(): np.save(run.dir / f"arm_{k}.npy", a)
    if plan["split"] == "test":
        with open(ROOT / "results/test_access.log", "a") as f: f.write(f"{dt.datetime.now():%F %T} {run.dir.name} {sorted(arms)} {plan['checks']} pages={plan['pages']}\n")
    from .read import read_pages
    from .vlm import Qwen
    q, m = Qwen(), {}
    for c, k in wanted(plan):
            r = read_pages(q, run, arms[k], plan["split"], range(plan["pages"]), check=c, arm=k, **CHECKS[c]); assert len(r) == plan["pages"]
            m[f"{c}/{k}"] = dict(cer=P.bootstrap([x["cer"] for x in r]), merged=P.bootstrap([x["cer_merged"] for x in r]), runaways=sum(x["runaway"] for x in r), tokens=r[0]["visual_tokens"])
            print(c, k, [round(v, 4) for v in m[f"{c}/{k}"]["cer"]], flush=True); run.finish(m, "running")
    run.finish(m)


if __name__ == "__main__": main()
