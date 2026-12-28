"""Run 002, arm H, second round (ideas of the Kiro review): letter spacing, baselines on whole pixels, darkness; for the shared passages and for the longer S512 passages.

python -m lc.human3 [CONFIG_JSON ...]   Extra settings, for example from audit 1, join the final round. Validation passages 0-99 only. Writes data/human_final.json: {"H": ..., "H512": ...}.
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from . import read2, signs as S
from .human2 import draw
from .runs import ROOT, Run
from .vlm import Qwen


def main():
    extra = [json.loads(x) for x in sys.argv[1:]]; first = json.loads((ROOT / "data/human2.json").read_text()); m2 = json.loads((ROOT / "results" / first["run"] / "metrics.json").read_text())
    seeds = [c for _, c in m2["choose60"]] + [c for _, c in m2["choose24"]]; seeds = [c for i, c in enumerate(seeds) if c not in seeds[:i]][:6]
    run, q, out, m = Run("human3", extra=extra, prompt=read2.PROMPT), read2.set_prompt(Qwen()), {"runs": [first["run"]]}, {}
    for arm, fit in (("H", 256), ("H512", 512)):
        ps = [S.passage("val", i, fit) for i in range(100)]; screened = []
        for c in seeds:
            for t in (0.0, 0.04, 0.08):
                for snap in (False, True):
                    for dark, by in ((c.get("dark", 1.0), "word"), (1.3, "word"), (c.get("dark", 1.0), "char")):
                        run.check_stop(); k = dict(c, track=t, snap=snap, dark=dark, by=by); im = [draw(k, p)[0] for p in ps[:16]]
                        if any(x is None for x in im): continue
                        with torch.no_grad(): v = float(np.mean([z for j in (0, 8) for z in read2.loss(q, torch.tensor(np.stack(im[j:j + 8])).cuda(), ps[j:j + 8]).tolist()]))
                        screened.append((v, k)); run.row(stage="screen", arm=arm, config=k, loss=v)
        screened.sort(key=lambda z: z[0]); print(arm, "screen", [(round(v, 4), k) for v, k in screened[:3]], flush=True)
        def gen(cs, ids, stage):
            res = []
            for c in cs:
                r = read2.read(q, run, [draw(c, ps[i])[0] for i in ids], [ps[i] for i in ids], list(ids), stage=stage, arm=arm, config=c); res.append((read2.mean(r), c)); print(arm, stage, round(res[-1][0], 4), "runaways", sum(x["runaway"] for x in r), c, flush=True)
            return sorted(res, key=lambda z: z[0])
        a = gen([k for _, k in screened[:8]], range(16, 40), "choose24"); last = [c for _, c in a[:4]] + seeds[:2] + extra
        m[arm] = gen([c for i, c in enumerate(last) if c not in last[:i]], range(40, 100), "choose60"); out[arm] = m[arm][0][1]; run.finish(m, "running")
    out["runs"].append(run.dir.name); run.finish(m); (ROOT / "data/human_final.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main()
