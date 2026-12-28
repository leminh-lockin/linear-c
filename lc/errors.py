"""Run 002, 4.3: what kind of errors, where on the page, and how many bits a visual token carries. CPU only. python -m lc.errors

Bits: mutual information of the shown and the read character, from the aligned confusion matrix ("missed" is one output symbol), Miller-Madow corrected,
times characters per visual token, times the share of pages without a runaway (a runaway page counts as nothing read).
"""
import json, math
from collections import Counter
import numpy as np
from .confusion import align
from .final import load
from .runs import ROOT, Run

T16, T12 = "results/20261228_045735_e4_test_16x16", "results/20261228_061117_e4_test_12x16"


def bits(pairs):
    """pairs: Counter of (shown, read). Returns bits per shown character."""
    n = sum(pairs.values()); a, b = Counter(), Counter()
    for (x, y), v in pairs.items(): a[x] += v; b[y] += v
    mi = sum(v / n * math.log2(v * n / (a[x] * b[y])) for (x, y), v in pairs.items())
    return mi - (len(pairs) - len(a) - len(b) + 1) / (2 * n * math.log(2))


def analyse(records, cols=32):
    pairs, extra, ok, kinds = Counter(), 0, 0, dict(substituted=np.zeros((8, cols)), missed=np.zeros((8, cols)))
    for r in records:
        if r["runaway"]: continue
        ok += 1; k = -1
        for x, y in align("".join(r["ref"].split()), "".join(r["text"].split())):
            if not x: extra += 1; continue
            k += 1; pairs[x, y] += 1
            if x != y: kinds["missed" if not y else "substituted"][k // cols, k % cols] += 1
    n = sum(pairs.values()); wrong = sum(kinds.values()); per = records[0]["ref"].replace("\n", "").__len__() / records[0]["visual_tokens"]; b = bits(pairs)
    return dict(pages=len(records), pages_without_runaway=ok, substituted=kinds["substituted"].sum() / n, missed=kinds["missed"].sum() / n, extra=extra / n, bits_per_character=b,
                characters_per_token=per, bits_per_token=b * per * ok / len(records), bits_per_token_no_runaway=b * per,
                by_row=(wrong.sum(1) / (n / 8)).round(4).tolist(), by_column=(wrong.sum(0) / (n / cols)).round(4).tolist())


def main():
    run, m = Run("errors", sources=[T16, T12]), {}
    for name, path, check, arm in (("human 16x16 on grid", T16, "clean", "human"), ("human 16x16 moved 4,4", T16, "shift4", "human"), ("learned 16x16 s0", T16, "clean", "s0"), ("learned 16x16 s1", T16, "clean", "s1"),
                                   ("learned 16x16 s2", T16, "clean", "s2"), ("human 12x16", T12, "clean", "human"), ("learned 12x16 s0", T12, "clean", "s0")):
        r = m[name] = analyse(list(load(ROOT / path)[check, arm].values()))
        print(f"{name:24} sub {r['substituted']:.3f} missed {r['missed']:.3f} extra {r['extra']:.3f} bits/char {r['bits_per_character']:.2f} bits/token {r['bits_per_token']:.1f} rows {r['by_row']}\n   cols {r['by_column']}")
    run.finish(m)


if __name__ == "__main__": main()
