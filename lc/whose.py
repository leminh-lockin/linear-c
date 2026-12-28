"""Run 002: do the blank tokens of a page carry its letters? python -m lc.whose   (CPU, reads the newest *_blankwhose run)

In "blank_tokens_of_another_page" the letters' 64 tokens come from page i and the 21 blank tokens from page j (the page before i in its batch of 8).
If a wrongly read letter equals the letter that page j has at the same place far more often than a page that was not involved does, the model read it from the blank tokens.
"""
import json, sys
from collections import defaultdict
import numpy as np
from .confusion import align
from .runs import ROOT

FIRST, BATCH, NAME = 240, 8, "blank_tokens_of_another_page"


def donor(i, ids, back=1): b = [j for j in ids if (j - FIRST) // BATCH == (i - FIRST) // BATCH]; return b[(b.index(i) - back) % len(b)]


def counts(ref, text, other):
    """(wrong letters, how many of them equal the letter of `other` at the same place)."""
    p = wrong = hit = 0
    for x, y in align(ref, text):
        if not x: continue
        if y and y != x: wrong += 1; hit += y == other[p]
        p += 1
    return wrong, hit


def table(folder):
    d = defaultdict(dict); clean = lambda s: "".join(s.split())
    for l in open(folder / "pages.jsonl"): r = json.loads(l); d[r["check"]][r["page"]] = r
    ids = sorted(d["strip"]); refs = {i: clean(d["strip"][i]["ref"]) for i in ids}; draw = np.random.default_rng(0).integers(0, len(ids), (10_000, len(ids))); out = {}
    for name, rows in d.items():
        for who, f in (("page_the_blank_tokens_came_from", lambda i: donor(i, ids)), ("page_not_involved", lambda i: ids[(ids.index(i) + 20) % len(ids)])):
            c = np.array([counts(refs[i], clean(rows[i]["text"]), refs[f(i)]) for i in ids]); s = c[draw].sum(1); r = s[:, 1] / s[:, 0]
            out[f"{name}/{who}"] = dict(share=float(c[:, 1].sum() / c[:, 0].sum()), interval=[float(x) for x in np.percentile(r, [2.5, 97.5])], wrong=int(c[:, 0].sum()))
    return out


def by_row(folder, check):
    """For the runs of `lc.blank parts`: share of wrong letters equal to the page 1, 2 or 3 places back in the batch, or to a page not involved, for each of the 8 text rows (32 letters each)."""
    clean = lambda s: "".join(s.split()); rows = {r["page"]: r for r in map(json.loads, open(folder / "pages.jsonl")) if r["check"] == check}; ids = sorted(rows); refs = {i: clean(rows[i]["ref"]) for i in ids}; n = np.zeros(8, int); hit = np.zeros((4, 8), int)
    for i in ids:
        others = [refs[donor(i, ids, b)] for b in (1, 2, 3)] + [refs[ids[(ids.index(i) + 20) % len(ids)]]]; p = 0
        for x, y in align(refs[i], clean(rows[i]["text"])):
            if not x: continue
            if y and x != y: n[p // 32] += 1; hit[:, p // 32] += [y == o[p] for o in others]
            p += 1
    return dict(wrong=n.tolist(), **{k: h.tolist() for k, h in zip(("back1", "back2", "back3", "not_involved"), hit)})


def main():
    if sys.argv[1:] == ["parts"]:
        folder = sorted((ROOT / "results").glob("*_blankparts"))[-1]; t = {c: by_row(folder, c) for c in json.loads((folder / "metrics.json").read_text()) if c != "status"}; (folder / "whose.json").write_text(json.dumps(t, indent=1))
        for c, v in t.items(): print(c); [print("  ", k, x) for k, x in v.items()]
        return
    folder = sorted((ROOT / "results").glob("*_blankwhose"))[-1]; t = table(folder); (folder / "whose.json").write_text(json.dumps(t, indent=1)); [print(k, v) for k, v in t.items()]


if __name__ == "__main__": main()
