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


def donor(i, ids): b = [j for j in ids if (j - FIRST) // BATCH == (i - FIRST) // BATCH]; return b[(b.index(i) - 1) % len(b)]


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


def main(): folder = sorted((ROOT / "results").glob("*_blankwhose"))[-1]; t = table(folder); (folder / "whose.json").write_text(json.dumps(t, indent=1)); [print(k, v) for k, v in t.items()]


if __name__ == "__main__": main()
