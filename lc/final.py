"""Recompute every comparison from raw pages.jsonl, pairing pages by (page, reference text).

python -m lc.final RUN_DIR HUMAN[,HUMAN2] ARM [ARM ...]   -> results/<run>/comparison.json and a table
With two human arms the better one (lower mean CER in that check) is the base, and the bootstrap repeats that choice in every resample.
"""
import json, sys
from pathlib import Path
import numpy as np
from . import pages as P


def load(run):
    """{(check, arm): {page: record}} with CER recomputed from the raw text."""
    out = {}
    for line in open(Path(run) / "pages.jsonl"):
        r = json.loads(line)
        if "ref" not in r: continue
        r["cer"] = P.cer(r["ref"], r["text"]); r["cer_merged"] = P.cer(r["ref"].translate(P.MERGE), r["text"].translate(P.MERGE))
        d = out.setdefault((r.get("check"), r["arm"]), {})
        assert r["page"] not in d, "a page was scored twice"
        d[r["page"]] = r
    return out


def complete(data, plan):
    """Every planned check x arm holds exactly the planned pages, split and strings, or nothing is scored."""
    from .e4 import CHECKS, wanted
    assert set(data) == set(wanted(plan)), "planned and recorded arms differ"
    for (check, arm), d in data.items():
        assert set(d) == set(range(plan["pages"])), f"{check}/{arm}: pages missing"
        for i, r in d.items(): assert r["split"] == plan["split"] and r["ref"] == "\n".join(P.text_rows(CHECKS[check].get("kind_of_text", "random"), plan["split"], i)), "wrong page text"


def capped(d, ids, key="cer"): return np.array([min(1, d[i][key]) for i in ids])


def against_best(humans, b, key="cer", tokens=True, n=10000, seed=0):
    """Best human mean minus arm mean; the best human is chosen again in each resample of the pages."""
    ids = sorted(b)
    for a in humans.values():
        assert a.keys() == b.keys() and all(a[i]["ref"] == b[i]["ref"] and a[i]["split"] == b[i]["split"] for i in ids), "arms do not hold the same pages"
        assert not tokens or all(a[i]["visual_tokens"] == b[i]["visual_tokens"] for i in ids), "arms cost different token counts"
    if not ids: return dict(pages=0, undefined="no page left")
    h, y = np.stack([capped(a, ids, key) for a in humans.values()]), capped(b, ids, key)
    pick = np.random.default_rng(seed).integers(0, len(ids), (n, len(ids)))
    d = h[:, pick].mean(2).min(0) - y[pick].mean(1); base = float(h.mean(1).min()); gain = base - float(y.mean())
    return dict(pages=len(ids), human=list(humans)[int(h.mean(1).argmin())], base=base, arm=float(y.mean()), gain=gain, lo=float(np.quantile(d, .025)), hi=float(np.quantile(d, .975)), relative=gain / base if base else None)


def without_runaways(a, b):
    ok = [i for i in a if not a[i]["runaway"] and not b[i]["runaway"]]
    return {i: a[i] for i in ok}, {i: b[i] for i in ok}


def compare(data, humans, arms):
    out = {}
    for check in dict.fromkeys(c for c, _ in data):
        for arm in arms:
            if (check, arm) not in data: continue
            hs, y = {h: data[check, h] for h in humans}, data[check, arm]
            r = out[f"{check}/{arm}/cer"] = against_best(hs, y)
            win = r["human"]  # secondary scores keep the human font that won on the main score
            out[f"{check}/{arm}/cer_merged"] = against_best({win: hs[win]}, y, "cer_merged")
            a, b = without_runaways(hs[win], y); out[f"{check}/{arm}/no_runaway"] = against_best({win: a}, b)
    return out


def main():
    run, humans, *arms = sys.argv[1:]; run = Path(run); data = load(run); c = json.loads((run / "config.json").read_text())
    if "checks" in c.get("plan", {}): complete(data, c["plan"])
    out = compare(data, humans.split(","), arms)
    for k, r in out.items():
        print(f"{k:28}", "undefined" if "undefined" in r else f"{r['human']} {r['base']:.4f} -> {r['arm']:.4f}  gain {r['gain']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]  relative {100 * (r['relative'] or 0):+.1f}%  n={r['pages']}")
    (run / "comparison.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main()
