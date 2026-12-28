"""Recompute every comparison from raw pages.jsonl, pairing pages by (page, reference text).

python -m lc.final RUN_DIR BASE_ARM ARM [ARM ...]   -> results/<run>/comparison.json and a table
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


def paired(a, b, key="cer"):
    """Mean of a-b over pages with interval, and the relative change against a. Pages must match exactly."""
    assert a.keys() == b.keys() and all(a[i]["ref"] == b[i]["ref"] for i in a), "arms do not hold the same pages"
    assert all(a[i]["visual_tokens"] == b[i]["visual_tokens"] for i in a), "arms cost different token counts"
    ids = sorted(a); x, y = [a[i][key] for i in ids], [b[i][key] for i in ids]
    d, lo, hi = P.bootstrap(x, y)
    base = float(np.minimum(x, 1).mean())
    return dict(pages=len(ids), base=base, arm=float(np.minimum(y, 1).mean()), gain=d, lo=lo, hi=hi, relative=d / base)


def without_runaways(a, b):
    ok = [i for i in a if not a[i]["runaway"] and not b[i]["runaway"]]
    return {i: a[i] for i in ok}, {i: b[i] for i in ok}


def main():
    run, base, *arms = sys.argv[1:]; data = load(run); out = {}
    for check in dict.fromkeys(c for c, _ in data):
        for arm in arms:
            for key in ("cer", "cer_merged", "no_runaway"):
                if (check, arm) in data:
                    x, y = data[check, base], data[check, arm]
                    if key == "no_runaway": x, y = without_runaways(x, y)
                    c = out[f"{check}/{arm}/{key}"] = paired(x, y, "cer" if key == "no_runaway" else key)
                    print(f"{check:9} {arm:10} {key:10} {base} {c['base']:.4f} -> {c['arm']:.4f}  gain {c['gain']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]  relative {100 * c['relative']:+.1f}%  n={c['pages']}")
    (Path(run) / "comparison.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main()
