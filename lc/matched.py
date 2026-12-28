"""Pixels at matched CER: learned letters at a small cell against the best human font at a larger one, same test strings.

python -m lc.matched SMALL_RUN LEARNED_ARM LARGE_RUN HUMAN_ARM [HUMAN_ARM ...]   (the best human arm counts)
"""
import json, sys
import numpy as np
from . import pages as P
from .final import load
from .runs import ROOT


def matched(small, arm, large, humans, check="clean"):
    a, b = load(small), load(large); y = a[check, arm]
    x = min((b[check, h] for h in humans), key=lambda d: np.mean([min(1, r["cer"]) for r in d.values()]))
    assert x.keys() == y.keys() and all(x[i]["ref"] == y[i]["ref"] and x[i]["split"] == y[i]["split"] for i in x)
    area = lambda run: np.prod([int(v) for v in json.loads((run / "config.json").read_text())["plan"]["cell"].split("x")])
    ids = sorted(x); d, lo, hi = P.bootstrap([x[i]["cer"] for i in ids], [y[i]["cer"] for i in ids]); m = lambda d_: float(np.mean([min(1, d_[i]["cer"]) for i in ids]))
    return dict(pages=len(ids), human_arm=x[ids[0]]["arm"], human_large=m(x), learned_small=m(y), gain=d, lo=lo, hi=hi, pixels_saved=float(1 - area(small) / area(large)), at_least_as_good=m(y) <= m(x))


if __name__ == "__main__":
    small, arm, large, *humans = sys.argv[1:]
    r = matched(ROOT / small, arm, ROOT / large, humans); print(json.dumps(r, indent=1)); (ROOT / small / f"matched_{arm}.json").write_text(json.dumps(r | dict(large=large), indent=1))
