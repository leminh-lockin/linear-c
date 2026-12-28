"""Numbers of run 002 for the report templates, recomputed from raw pages.jsonl. Used by lc.report. CPU only."""
import json, math
from collections import defaultdict
import numpy as np
from . import pages as P, read2
from .compare2 import ONE_DRAW, paired, verdict
from .runs import ROOT


def num(x, d=1): return f"{100 * x:.{d}f}"
def span(t, d=1): return f"{100 * t[0]:+.{d}f} [{100 * t[1]:+.{d}f}, {100 * t[2]:+.{d}f}]"


class Rows:
    """Raw rows of one run: {(check, arm): {page: row}}, CER computed again (english: run 002's scoring, otherwise night 001's)."""
    def __init__(self, folder, english=True):
        self.dir, self.name = folder, f"results/{folder.name}"; self.data = defaultdict(dict); self.metrics = json.loads((folder / "metrics.json").read_text())
        for l in open(folder / "pages.jsonl"):
            r = json.loads(l); k = (r["check"], r["arm"]); assert r["page"] not in self.data[k], (folder, k, r["page"])
            self.data[k][r["page"]] = r | (read2.score(r["ref"], r["text"]) if english else dict(cer=P.cer("".join(r["ref"].split()), r["text"])))
    def raw(self, check, arm, key="cer"):
        assert (check, arm) in self.data, (self.name, check, arm); v = self.data[check, arm]; return np.array([min(1, v[i][key]) if key.startswith("cer") else v[i][key] for i in sorted(v)])
    def mean(self, check, arm, key="cer"): return math.fsum(self.raw(check, arm, key)) / len(self.raw(check, arm, key))
    def cer(self, check, arm, d=1): return num(self.mean(check, arm), d) + "%"
    def ci(self, check, arm):  # mean and a bootstrap interval over pages
        x = self.raw(check, arm); m = x[np.random.default_rng(0).integers(0, len(x), (ONE_DRAW, len(x)))].mean(1); lo, hi = np.percentile(m, [2.5, 97.5]); return f"{num(x.mean())}% [{num(lo)}, {num(hi)}]"
    def median(self, check, arm): return num(float(np.median(self.raw(check, arm)))) + "%"
    def lost(self, check, arm): return int((self.raw(check, arm) > .5).sum())  # protocol addition of 15:36
    def diff(self, check, a, b, check_b=None): return span(paired(self.data[check, a], self.data[check_b or check, b]))
    def runaways(self, check, arm): return sum(bool(r["runaway"]) for r in self.data[check, arm].values())
    def pages(self, check, arm): return len(self.data[check, arm])
    def tokens(self, check, arm): t = {r["visual_tokens"] for r in self.data[check, arm].values()}; assert len(t) == 1; return t.pop()


class Bill:
    def __init__(self, folder): self.name = f"results/{folder.name}"; self.rows = [json.loads(l) for l in open(folder / "pages.jsonl")]; self.arms = sorted({r["arm"] for r in self.rows})
    def arm(self, start): return next(a for a in self.arms if a.startswith(start))
    def mean(self, arm, key): v = [min(1, read2.score(r["ref"], r["text"])["cer"]) if key == "cer" else r[key] for r in self.rows if r["arm"] == self.arm(arm)]; return float(np.mean(v))


def tokenizer():
    from transformers import AutoTokenizer
    from .vlm import MODEL, REV
    t = AutoTokenizer.from_pretrained(MODEL, revision=REV); return lambda s: len(t(s, add_special_tokens=False)["input_ids"])


def env2(newest, split="test"):
    e = dict(num=num, span=span); run = lambda name, english=True: (lambda d: Rows(d, english) if d else None)(newest(name))
    e["PC"], e["PM"], e["BL"] = run("*_phase_conditions", False), run("*_phase_map", False), run("*_blank", False); e["LA"] = {k: run(f"*_ladder_{k}", False) for k in ("2b4bit", "thinking", "4b")}
    for k, stage in dict(C="clean", RO="robust", FB="fourbit", OT="other", K="capacity").items(): e[k] = run(f"*_test2_{stage}_{split}")
    b = newest(f"*_test2_bill_{split}"); e["BI"] = Bill(b) if b else None
    if e["PM"]: e["best_offset"] = lambda arm: min((e["PM"].mean(c, a), c) for c, a in e["PM"].data if a == arm)
    if e["C"]:
        C = e["C"]; count = tokenizer(); refs = {a: [r["ref"] for r in v.values()] for (c, a), v in C.data.items()}
        gain = {a: float(np.mean([count(t) for t in v])) / C.tokens("clean", a) for a, v in refs.items()}; e["gain"] = lambda a: gain[a]; e["density"] = lambda a: float(np.mean([len(t) for t in refs[a]])) / C.tokens("clean", a)
        pairs = [(a, b) for a in gain if a.startswith("S256") for b in ("H", "L" + a[4:])]; e["verdict"], e["settle"] = verdict({a: C.mean("clean", a) for a in gain}, gain, {(a, b): paired(C.data["clean", a], C.data["clean", b]) for a, b in pairs})
    return e
