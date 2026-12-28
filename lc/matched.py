"""Pixels at matched CER: learned letters at a small cell against the best human font at a larger one, same test strings.

python -m lc.matched SMALL_RUN LEARNED_ARM LARGE_RUN HUMAN[,HUMAN2]
"""
import json, sys
import numpy as np
from .final import against_best, load
from .runs import ROOT


def matched(small, arm, large, humans, check="clean"):
    a, b = load(small), load(large); r = against_best({h: b[check, h] for h in humans}, a[check, arm], tokens=False)
    area = lambda run: np.prod([int(v) for v in json.loads((run / "config.json").read_text())["plan"]["cell"].split("x")])
    fewer = float(1 - area(small) / area(large)); ok = r["arm"] <= r["base"]
    return r | dict(nominal_fewer_pixels=fewer, learned_is_at_least_as_good=ok, pixels_saved_at_matched_cer=fewer if ok else None)


if __name__ == "__main__":
    small, arm, large, humans = sys.argv[1:]
    r = matched(ROOT / small, arm, ROOT / large, humans.split(",")); print(json.dumps(r, indent=1)); (ROOT / small / f"matched_{arm}.json").write_text(json.dumps(r | dict(large=large), indent=1))
