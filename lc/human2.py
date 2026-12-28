"""Run 002, arm H: search for the best human setting on 64 tokens, on validation only. python -m lc.human2

1. every face x letter width, by teacher-forced loss on passages 0-15; 2. the best 8 of those x page shape, line distance, darkness, blank strip;
3. free generation for the best 12 on passages 16-39; 4. the best 4 on passages 40-99. The lowest CER in step 4 is arm H.
Also: the best face for one-letter cells at 8x16 (start of arm L) and 16x16 (start of the single letters in arm S), by loss.
"""
import json
import numpy as np
import torch
from . import read2, render, signs as S
from .glyphs import EXTRA, OUTLINE
from .runs import ROOT, Run
from .vlm import Qwen


def draw(cfg, text):
    c = dict(cfg); blank = c.pop("blank", 0); W, H = c.pop("W", 512), c.pop("H", 128)
    p, size = render.page(text, W=W, H=H - blank, **c)
    return (None if p is None else np.concatenate([p, np.ones((blank, W), np.float32)])), size


def main():
    run, q, m = Run("human2", prompt=read2.PROMPT), read2.set_prompt(Qwen()), {}
    passages = [S.passage("val", i) for i in range(100)]

    @torch.no_grad()
    def loss(cfg, n=16):
        ps = [draw(cfg, t)[0] for t in passages[:n]]
        if any(p is None for p in ps): return 99.0
        return float(np.mean([v for k in range(0, n, 8) for v in read2.loss(q, torch.tensor(np.stack(ps[k:k + 8])).cuda(), passages[k:k + 8]).tolist()]))

    def rank(cfgs, name):
        out = []
        for c in cfgs:
            run.check_stop(); v = loss(c); out.append((v, c)); run.row(stage=name, config=c, loss=v)
        out.sort(key=lambda t: t[0]); print(name, [(round(v, 4), c) for v, c in out[:4]], flush=True); return out
    faces = [*OUTLINE, *EXTRA]
    one = rank([dict(font=f, squeeze=s) for f in faces for s in (1.0, 0.85, 0.7)], "faces")
    top = []
    for v, c in one:  # at most two widths of one face, so the second stage sees several faces
        if sum(t["font"] == c["font"] for t in top) < 2 and len(top) < 8: top.append(c)
    two = rank([dict(c, W=W, H=H, pitch=p, dark=d, blank=b) for c in top for W, H in ((512, 128), (256, 256), (1024, 64)) for p in (1.0, 0.85) for d in (1.0, 1.6) for b in (0, 32) if H > 64 or not b], "layout")
    pool = [c for _, c in two[:9]] + [c for _, c in one[:3]]; got = {}
    def generate(cfgs, ids, stage):
        res = []
        for c in cfgs:
            r = read2.read(q, run, [draw(c, passages[i])[0] for i in ids], [passages[i] for i in ids], list(ids), stage=stage, config=c)
            res.append((read2.mean(r), c)); print(stage, round(res[-1][0], 4), "runaways", sum(x["runaway"] for x in r), c, flush=True)
        return sorted(res, key=lambda t: t[0])
    three = generate(pool, range(16, 40), "choose24"); four = generate([c for _, c in three[:4]], range(40, 100), "choose60")
    m["H"], m["H_cer"], m["choose60"], m["choose24"] = four[0][1], four[0][0], four, three
    for name, size, (h, w) in (("L", 95, (16, 8)), ("S", 95, (16, 16))):  # one letter per cell on the grid
        s, res = S.sign_set(size), []
        cap = S.CELLS if name == "S" else 512
        for f in faces:
            for d in (1.0, 1.6):
                a = torch.tensor(render.atlas(s.signs, f, h, w, d)).cuda(); t = [S.tidy(p[:cap]) for p in passages[:16]]
                with torch.no_grad(): v = float(np.mean([x for k in (0, 8) for x in read2.loss(q, S.compose(a, [s.encode(p) for p in t[k:k + 8]]), t[k:k + 8]).tolist()]))
                res.append((v, [f, d]))
        res.sort(key=lambda t: t[0]); print("cells", name, res[:4], flush=True); best = []
        for v, (f, d) in res[:4]:
            a = torch.tensor(render.atlas(s.signs, f, h, w, d)); t = [S.tidy(p[:cap]) for p in passages[16:40]]
            r = read2.read(q, run, list(S.compose(a, [s.encode(p) for p in t]).numpy()), t, list(range(16, 40)), stage="cells" + name, config=[f, d]); best.append((read2.mean(r), [f, d])); print(name, best[-1], flush=True)
        m["cells" + name] = sorted(best)
    run.finish(m); (ROOT / "data/human2.json").write_text(json.dumps(dict(run=run.dir.name, H=m["H"], L=m["cellsL"][0][1], S=m["cellsS"][0][1]), indent=1))


if __name__ == "__main__": main()
