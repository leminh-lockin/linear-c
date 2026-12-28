"""Fill the report templates with numbers recomputed from raw pages.jsonl. python -m lc.report [val: rehearse run 002 with validation runs]

reports/src/*.md hold {{ expression }}; only the functions below are available in them. No number of an experiment is typed by hand.
"""
import json, re, sys
import numpy as np
from . import pages as P
from .confusion import table
from .final import against_best, compare, complete, load
from .matched import matched
from .report2 import env2
from .runs import ROOT


def newest(pattern):
    ok = [d for d in sorted((ROOT / "results").glob(pattern)) if json.loads((d / "metrics.json").read_text()).get("status") == "complete"]
    return ok[-1] if ok else None


class Test:
    def __init__(self, run, humans):
        self.dir, self.name, self.data = run, f"results/{run.name}", load(run)
        self.config = json.loads((run / "config.json").read_text())
        if "checks" in self.config["plan"]: complete(self.data, self.config["plan"])
        self.c = compare(self.data, humans, sorted({a for _, a in self.data} - set(humans)))
    def r(self, check, arm, key="cer"): return self.c[f"{check}/{arm}/{key}"]
    def human(self, check="clean", key="cer"): return pct(next(v for k, v in self.c.items() if k.startswith(check + "/") and k.endswith("/" + key))["base"])
    def cer(self, arm, check="clean", key="cer"): return pct(self.r(check, arm, key)["arm"])
    def gain(self, arm, check="clean", key="cer"):
        r = self.r(check, arm, key); return f"{100 * r['gain']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"
    def rel(self, arm, check="clean", key="cer"): return f"{100 * self.r(check, arm, key)['relative']:.0f}%"
    def runaways(self, arm, check="clean"): return sum(r["runaway"] for r in self.data[check, arm].values())
    def tokens(self, arm="s0", check="clean"): return next(iter(self.data[check, arm].values()))["visual_tokens"]
    def wrong(self, arm, a, b): return next((n for x, y, n in table(self.data["clean", arm].values())["top"] if (x, y) == (a, b)), 0)


def off_grid(t, arm):
    """Post hoc: learned letters on the grid against the best human reading of the same strings on the grid or at either offset, ignoring the extra padding tokens."""
    h = {f"{c}/{k}": t.data[c, k] for c in ("clean", "shift4", "shift9x6") for k in ("human", "human2")}
    return against_best(h, t.data["clean", arm], tokens=False)


def pct(x): return f"{100 * x:.1f}%"


def raw_mean(run, **where):
    """Mean capped CER of the raw rows that match, e.g. raw_mean(run, arm='human')."""
    v = [min(1, P.cer(r["ref"], r["text"])) for r in map(json.loads, open(run / "pages.jsonl")) if "ref" in r and all(r.get(k) == x for k, x in where.items())]
    assert v, where; return float(np.mean(v))


def env():
    # the two test runs of night 001; later runs of the same name are repeats
    t16, t12 = (ROOT / "results" / d for d in ("20261228_045735_e4_test_16x16", "20261228_061117_e4_test_12x16")); bill, smol = newest("*_bill_16x16"), newest("*_e5_smolvlm2_16x16"); e = dict(pct=pct, raw_mean=raw_mean, ROOT=ROOT)
    if t16: e["T"] = Test(t16, ["human", "human2"]); e["O"] = {k: off_grid(e["T"], k) for k in ("s0", "s1", "s2")}
    if t12: e["S"] = Test(t12, ["human", "human2"])
    if t16 and t12: e["M"] = matched(t12, "s0", t16, ["human", "human2"])
    if t16 and t12: e["MO"] = against_best({f"{c}/{k}": e["T"].data[c, k] for c in ("clean", "shift4", "shift9x6") for k in ("human", "human2")}, e["S"].data["clean", "s0"], tokens=False)
    if smol: e["V"] = Test.__new__(Test); v = e["V"]; v.dir, v.name = smol, f"results/{smol.name}"; d = load(smol); v.data = {k: x for k, x in d.items() if k[0] == "clean"}; v.c = compare(v.data, ["human"], sorted({a for _, a in v.data} - {"human"})); v.best = json.loads((smol / "metrics.json").read_text())["best_human"]
    if bill:
        rows = [json.loads(l) for l in open(bill / "pages.jsonl")]; e["bill_name"] = f"results/{bill.name}"
        e["B"] = lambda arm, key: float(np.mean([min(1, P.cer(r["ref"], r["text"])) if key == "cer" else r[key] for r in rows if r["arm"] == arm]))
    curve = json.loads((ROOT / "results/reading_curve.json").read_text()); e["curve"] = curve
    return e | env2(newest, sys.argv[1] if len(sys.argv) > 1 else "test")


def main():
    e = env(); out = {"MORNING.md": ROOT / "reports", "MORNING-002.md": ROOT / "reports", "HOC.md": ROOT / "docs"}
    for src in sorted((ROOT / "reports/src").glob("*.md")):
        n = 0
        def fill(m):
            nonlocal n; n += 1; return str(eval(m[1].strip(), {"__builtins__": {"round": round, "min": min, "max": max, "len": len}}, e))
        text = re.sub(r"\{\{(.+?)\}\}", fill, src.read_text()); (out[src.name] / src.name).write_text(text); print(src.name, n, "numbers filled,", len(text.split()), "words")


if __name__ == "__main__": main()
