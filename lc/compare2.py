"""Run 002: paired comparisons and the verdict of the protocol. python -m lc.compare2 RUN_FOLDER   (a test2_clean folder). CPU only. Everything is recomputed from pages.jsonl."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from . import signs as S
from .read2 import score
from .runs import ROOT

ONE_DRAW = 10_000


def load(folder, check="clean"):
    """{arm: {page: row}} with CER recomputed from the raw text."""
    out = defaultdict(dict)
    for l in open(Path(folder) / "pages.jsonl"):
        r = json.loads(l)
        if r.get("check") != check: continue
        assert r["page"] not in out[r["arm"]]; out[r["arm"]][r["page"]] = r | score(r["ref"], r["text"])
    return dict(out)


def paired(a, b, seed=0):
    """Mean difference a - b of capped CER with a 95% paired bootstrap over pages."""
    assert sorted(a) == sorted(b) and all(a[i]["ref"] == b[i]["ref"] for i in a), "different pages"
    d = np.array([min(1, a[i]["cer"]) - min(1, b[i]["cer"]) for i in sorted(a)]); m = d[np.random.default_rng(seed).integers(0, len(d), (ONE_DRAW, len(d)))].mean(1)
    return float(d.mean()), *map(float, np.percentile(m, [2.5, 97.5]))


def verdict(cer, gain, diff):
    """cer, gain: {arm: value}; diff: {(x, y): (mean, low, high)} of x - y. The table of docs/PROTOCOL.md, in its order."""
    S_, L_ = [a for a in cer if a.startswith("S256")], [a for a in cer if a.startswith("L_")]
    wins = len(S_) == 2 and all(gain[s] >= 1.5 and cer[s] <= .05 and diff[s, "H"][2] < 0 and diff[s, "L" + s[4:]][2] < 0 for s in S_)
    ok = lambda k: cer[k] <= .05 and gain[k] > 1
    if wins: return "SIGNS WIN"
    if L_ and all(ok(l) for l in L_) and all(diff["S256" + l[1:], l][0] >= 0 for l in L_ if ("S256" + l[1:], l) in diff): return "LETTERS SUFFICE"
    if not any(ok(k) for k in cer if k not in ("H", "H512", "blank", "other")): return "STOP COMPRESSION"
    return "INCONCLUSIVE"


def main():
    folder = Path(sys.argv[1]); rows = load(folder); m = json.loads((folder / "metrics.json").read_text())
    cer = {a: float(np.mean([min(1, r["cer"]) for r in v.values()])) for a, v in rows.items()}; gain = {a: m[f"clean/{a}"]["gain"] for a in rows}
    for a in cer: assert abs(cer[a] - m[f"clean/{a}"]["cer"][0]) < 1e-9
    pairs = [(s, x) for s in rows if s.startswith("S256") for x in ("H", "L" + s[4:])] + [(l, "H") for l in rows if l.startswith("L_")] + [(s, "H512") for s in rows if s.startswith("S512")]
    diff = {(x, y): paired(rows[x], rows[y]) for x, y in pairs if x in rows and y in rows}
    out = dict(cer=cer, gain=gain, differences={f"{x} - {y}": d for (x, y), d in diff.items()}, verdict=verdict(cer, gain, diff)); (folder / "compare.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__": main()
