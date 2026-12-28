"""Write the test plans from finished training runs. python -m lc.plans   (CPU only, no choices left to a person)

The checkpoint of each run is metrics["best"]: the lowest validation CER, earliest on ties. Baselines are the ones frozen in docs/PROTOCOL.md.
"""
import hashlib, json, sys
import numpy as np
from . import glyphs
from .runs import ROOT

HUMAN = {"16x16": (["UbuntuSansMono-300", "stretch2", "plain"], ["UbuntuSansMono", "stretch", "plain"]),
         "12x16": (["UbuntuSansMono-500", "stretch", "plain"], ["TrebuchetMS", "tall2", "plain"])}
ALL = ["clean", "shift4", "shift9x6", "english", "uuid", "jpeg80", "resize95"]


def runs(cell, steps=1200):
    """{arm: checkpoint} (s20 = trained on randomly shifted pages, lc/e3_shift.py) for complete main runs. shapes: lr 0.03 only, and two runs of one seed is an error, not a choice.
    style: the learning rate (0.03, 0.01, 0.003) with the lowest validation CER, which can only help the control."""
    out, low_style = {}, None
    for d in sorted((ROOT / "results").glob("*_e3_*")):
        c, m = json.loads((d / "config.json").read_text()), json.loads((d / "metrics.json").read_text())
        if (c["cell"], c["steps"]) != (cell, steps) or m.get("status") != "complete" or (c["mode"] == "shapes" and c["lr"] != 0.03): continue
        low = min(m["val"], key=lambda v: (v[1], v[0])); assert list(m["best"]) == list(low), "best is not the lowest validation CER"
        path = str((d / f"g_{low[0]:05d}.npy").relative_to(ROOT))
        if c["mode"] == "style":
            if low_style is None or low[1] < low_style: low_style, out["style"] = low[1], path
            continue
        arm = f"s{c['seed']}"; assert arm not in out, f"two complete runs for {cell} {arm}"
        out[arm] = path
    return out


def test_plan(cell, need, checks=ALL, pages=120):
    a = runs(cell); assert set(need) <= set(a), f"{cell}: missing {set(need) - set(a)}"
    h, h2 = HUMAN[cell]; use = {k: a[k] for k in need}
    return dict(split="test", pages=pages, cell=cell, arms={"human": h, "human2": h2} | use, noise_like={"noise0": ["human", "s0", 0]},
                shuffle_like={"shuffle0": ["human", "s0", 0]}, only={"noise0": ["clean"], "shuffle0": ["clean"]}, checks=checks,
                sha256={k: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for k, p in use.items()})


def smol_plan(cell="16x16"):
    """SmolVLM2 with a shortlist of human fonts frozen before any learned letter was shown to it."""
    human = [["UbuntuSansMono-300", "stretch2"], ["UbuntuSansMono", "stretch"], ["CourierNewBold", "stretch"], ["NotoSans", "native"], ["Verdana", "native"], ["MesloLGS", "stretch2"]]
    a = runs(cell)
    return dict(cell=cell, human=[[*h, "plain"] for h in human], learned={k: a[k] for k in ("s0", "s1", "s2")}, choose=24, pages=60)


def diagnosis(cell="16x16", pages=48):
    """Validation only: is the gain in the strokes or in the paper around them, and does it survive black-and-white letters?"""
    h = glyphs.atlas(HUMAN[cell][0][0], *map(int, cell.split("x")[::-1]), *HUMAN[cell][0][1:]); a = runs(cell); l = np.load(ROOT / a["s0"]); ink = h < 1
    arms = {"ink_only": np.where(ink, l, h), "paper_only": np.where(ink, h, l), "learned_bw": (l >= .5), "human_bw": (h >= .5)}
    for k, v in arms.items(): np.save(ROOT / f"plans/diag_{k}.npy", v.astype(np.float32))
    return dict(split="val", pages=pages, cell=cell, arms={"human": HUMAN[cell][0], "s0": a["s0"]} | {k: f"plans/diag_{k}.npy" for k in arms}, checks=["clean"])


if __name__ == "__main__":
    (ROOT / "plans").mkdir(exist_ok=True)
    make = {"diag": diagnosis, "e5": smol_plan, "test16": lambda: test_plan("16x16", ["style", "s0", "s1", "s2", "s20"]),
            "test12": lambda: test_plan("12x16", ["s0"], ["clean", "shift4", "jpeg80"])}
    for name in sys.argv[1:] or make:
        (ROOT / f"plans/{name}.json").write_text(json.dumps(make[name](), indent=1)); print("wrote", name)
