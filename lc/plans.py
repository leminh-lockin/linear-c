"""Write the test plans from finished training runs. python -m lc.plans   (CPU only, no choices left to a person)

The checkpoint of each run is metrics["best"]: the lowest validation CER, earliest on ties. Baselines are the ones frozen in docs/PROTOCOL.md.
"""
import json, sys
import numpy as np
from . import glyphs
from .runs import ROOT

HUMAN = {"16x16": (["UbuntuSansMono-300", "stretch2", "plain"], ["UbuntuSansMono", "stretch", "plain"]),
         "12x16": (["UbuntuSansMono-500", "stretch", "plain"], ["TrebuchetMS", "tall2", "plain"])}
ALL = ["clean", "shift4", "english", "uuid", "jpeg80", "resize95"]


def runs(cell, steps=1200, lr=0.03):
    """{arm name: checkpoint path} for complete main runs; two complete runs of one arm is an error, not a choice."""
    out = {}
    for d in sorted((ROOT / "results").glob("*_e3_*")):
        c, m = json.loads((d / "config.json").read_text()), json.loads((d / "metrics.json").read_text())
        if (c["cell"], c["steps"], c["lr"]) != (cell, steps, lr) or m.get("status") != "complete": continue
        arm = f"s{c['seed']}" if c["mode"] == "shapes" else "style" + (f"_s{c['seed']}" if c["seed"] else "")
        assert arm not in out, f"two complete runs for {cell} {arm}"
        low = min(m["val"], key=lambda v: (v[1], v[0])); assert list(m["best"]) == list(low), "best is not the lowest validation CER"
        out[arm] = str((d / f"g_{low[0]:05d}.npy").relative_to(ROOT))
    return out


def test_plan(cell, need, checks=ALL, pages=120):
    a = runs(cell); assert set(need) <= set(a), f"{cell}: missing {set(need) - set(a)}"
    h, h2 = HUMAN[cell]
    return dict(split="test", pages=pages, cell=cell, arms={"human": h, "human2": h2} | {k: a[k] for k in need},
                noise_like={"noise0": ["human", "s0", 0]}, checks=checks)


def diagnosis(cell="16x16", pages=48):
    """Validation only: is the gain in the strokes or in the paper around them, and does it survive black-and-white letters?"""
    h = glyphs.atlas(HUMAN[cell][0][0], *map(int, cell.split("x")[::-1]), *HUMAN[cell][0][1:]); a = runs(cell); l = np.load(ROOT / a["s0"]); ink = h < 1
    arms = {"ink_only": np.where(ink, l, h), "paper_only": np.where(ink, h, l), "learned_bw": (l >= .5), "human_bw": (h >= .5)}
    for k, v in arms.items(): np.save(ROOT / f"plans/diag_{k}.npy", v.astype(np.float32))
    return dict(split="val", pages=pages, cell=cell, arms={"human": HUMAN[cell][0], "s0": a["s0"]} | {k: f"plans/diag_{k}.npy" for k in arms}, checks=["clean"])


if __name__ == "__main__":
    (ROOT / "plans").mkdir(exist_ok=True)
    make = {"diag": diagnosis, "test16": lambda: test_plan("16x16", ["style", "s0", "s1", "s2"]),
            "test12": lambda: test_plan("12x16", ["style", "s0"], ["clean", "shift4", "jpeg80"])}
    for name in sys.argv[1:] or make:
        (ROOT / f"plans/{name}.json").write_text(json.dumps(make[name](), indent=1)); print("wrote", name)
