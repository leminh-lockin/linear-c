"""E1: reading curve with human fonts. python -m lc.e1 WxH [WxH ...]; one run folder per cell."""
import json, statistics as st, sys, time
import torch
from . import glyphs, pages as P
from .read import read_pages
from .runs import ROOT, Run
from .vlm import PROMPT, Qwen


def losses(q, a, idx, batch=10):
    a, out = torch.tensor(a, device="cuda"), []
    for k in range(0, len(idx), batch):
        refs = [P.page_rows("val", i) for i in idx[k:k + batch]]
        with torch.no_grad(): out += q.forced(P.compose(a, refs), refs)[0].tolist()
    return out


def cell(q, w, h, quick=False, deep=False):
    choose = range(100, 180) if deep else range(100, 140)
    t0, run = time.time(), Run(f"e1{'deep' if deep else ''}_{w}x{h}", w=w, h=h, prompt=PROMPT, batch=8, quick=quick, deep=deep, screen="val 0-19", choose=f"val 100-{choose[-1]}", measure="val 200-279")
    get = lambda v: glyphs.atlas(v[0], h, w, *v[1:])
    vs = glyphs.variants(h, w, deep)
    L = {}
    for v in vs:
        run.check_stop(); L[v] = losses(q, get(v), list(range(5)))
    for v in sorted(vs, key=lambda v: st.mean(L[v]))[:20 if quick else 100 if deep else 50]:
        run.check_stop(); L[v] += losses(q, get(v), list(range(5, 20)))
    full = sorted((v for v in vs if len(L[v]) == 20), key=lambda v: st.mean(L[v]))
    for v in vs: run.row(kind="loss", font=v[0], fit=v[1], contrast=v[2], loss=L[v])
    top, seen = [], []
    for v in full:  # five different fonts, each with its best fit and contrast (deep: 10 candidates, up to 2 per font)
        if seen.count(v[0]) < (2 if deep else 1) and len(top) < (2 if quick else 10 if deep else 5): seen.append(v[0]); top.append(v)
    score = {}
    for v in top:
        r = read_pages(q, run, get(v), "val", choose, kind="choose", font=v[0], fit=v[1], contrast=v[2])
        score[v] = st.mean(min(x["cer"], 1) for x in r); print(w, h, v, round(st.mean(L[v]), 4), round(score[v], 4), flush=True)
    best = min(top, key=score.get)
    r = read_pages(q, run, get(best), "val", range(200, 280), kind="measure", font=best[0], fit=best[1], contrast=best[2])
    m, lo, hi = P.bootstrap([x["cer"] for x in r])
    run.finish(dict(cell=[w, h], best=best, cer=m, lo=lo, hi=hi, visual_tokens=r[0]["visual_tokens"], chars_per_token=256 / r[0]["visual_tokens"],
                    chars_per_token_unpadded=1024 / (w * h), runaways=sum(x["runaway"] for x in r), variants=len(vs), fonts=len({v[0] for v in vs}),
                    top5=[dict(v=v, loss=st.mean(L[v]), cer=score[v]) for v in top], minutes=round((time.time() - t0) / 60, 1)))
    print("BEST", w, h, best, round(m, 4), round(lo, 4), round(hi, 4), "min", round((time.time() - t0) / 60, 1), flush=True)


def gap(q, w, h, source):
    """Wider side gaps for the 12 best faces of a deep run, on the same choice pages, so that spacing alone cannot be a learned win."""
    run = Run(f"e1gap_{w}x{h}", w=w, h=h, source=source, prompt=PROMPT)
    rows = [json.loads(l) for l in open(ROOT / source / "pages.jsonl")]
    rank = sorted((r for r in rows if r["kind"] == "loss" and len(r["loss"]) == 20), key=lambda r: st.mean(r["loss"]))
    faces, L = list(dict.fromkeys(r["font"] for r in rank))[:12], {}
    for f in faces:
        for fit in ("stretch2", "stretch3", "stretch4", "stretch5", "tall2", "tall3", "tall4"):
            for c in glyphs.CONTRASTS:
                run.check_stop(); L[f, fit, c] = losses(q, glyphs.atlas(f, h, w, fit, c), list(range(20)))
                run.row(kind="loss", font=f, fit=fit, contrast=c, loss=L[f, fit, c])
    score = {}
    for v in sorted(L, key=lambda v: st.mean(L[v]))[:8]:
        r = read_pages(q, run, glyphs.atlas(v[0], h, w, *v[1:]), "val", range(100, 180), kind="choose", font=v[0], fit=v[1], contrast=v[2])
        score[v] = st.mean(min(x["cer"], 1) for x in r); print(w, h, v, round(st.mean(L[v]), 4), round(score[v], 4), flush=True)
    best = min(score, key=score.get)
    r = read_pages(q, run, glyphs.atlas(best[0], h, w, *best[1:]), "val", range(200, 280), kind="measure", font=best[0], fit=best[1], contrast=best[2])
    m, lo, hi = P.bootstrap([x["cer"] for x in r])
    run.finish(dict(cell=[w, h], best=best, choose_cer=score[best], cer=m, lo=lo, hi=hi, visual_tokens=r[0]["visual_tokens"], chars_per_token=256 / r[0]["visual_tokens"],
                    runaways=sum(x["runaway"] for x in r), top=[dict(v=v, loss=st.mean(L[v]), cer=score[v]) for v in score]))
    print("BEST", w, h, best, round(m, 4), round(lo, 4), round(hi, 4), flush=True)


if __name__ == "__main__":
    q = Qwen()
    quick, deep = "--quick" in sys.argv, "--deep" in sys.argv  # for cells expected to be unreadable: 2 fonts are generated instead of 5
    if sys.argv[1] == "--gap":
        for c in sys.argv[2:]: gap(q, *map(int, c.split("x")), sorted(p.parent.relative_to(ROOT).as_posix() for p in (ROOT / "results").glob(f"*_e1deep_{c}/metrics.json"))[-1])
        sys.exit()
    for c in sys.argv[1:]:
        if c[0] != "-": cell(q, *map(int, c.split("x")), quick=quick, deep=deep)
