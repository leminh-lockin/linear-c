"""Which letters are misread, from raw pages.jsonl. python -m lc.confusion RUN_DIR ARM [ARM ...] [--check clean]

Characters are aligned by edit distance; pages where an arm ran away are left out for that arm.
"""
import argparse, json
from collections import Counter
from pathlib import Path
from .final import load


def align(ref, out):
    """Pairs (ref char or '', output char or '') of one cheapest edit path."""
    n, m = len(ref), len(out); d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1): d[i][j] = min(d[i-1][j-1] + (ref[i-1] != out[j-1]), d[i-1][j] + 1, d[i][j-1] + 1)
    i, j, pairs = n, m, []
    while i or j:
        if i and j and d[i][j] == d[i-1][j-1] + (ref[i-1] != out[j-1]): i, j = i - 1, j - 1; pairs.append((ref[i], out[j]))
        elif i and d[i][j] == d[i-1][j] + 1: i -= 1; pairs.append((ref[i], ""))
        else: j -= 1; pairs.append(("", out[j]))
    return pairs[::-1]


def table(records):
    pairs, seen, pages = Counter(), Counter(), 0
    for r in records:
        if r["runaway"]: continue
        pages += 1
        for a, b in align("".join(r["ref"].split()), "".join(r["text"].split())): pairs[a, b] += 1; seen[a] += 1
    wrong = {k: v for k, v in pairs.items() if k[0] != k[1]}; n = sum(v for k, v in seen.items() if k)
    kind = lambda f: sum(v for k, v in wrong.items() if f(k)) / n
    return dict(pages=pages, characters=n, substituted=kind(lambda k: k[0] and k[1]), missed=kind(lambda k: not k[1]), added=kind(lambda k: not k[0]),
                top=[[a or "(added)", b or "(missed)", v] for (a, b), v in sorted(wrong.items(), key=lambda x: -x[1])[:12]],
                worst={a: round(sum(v for k, v in wrong.items() if k[0] == a) / seen[a], 3) for a in sorted(filter(None, seen), key=lambda a: -sum(v for k, v in wrong.items() if k[0] == a) / seen[a])[:8]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("arms", nargs="+"); ap.add_argument("--check", default="clean"); a = ap.parse_args()
    data = load(a.run); out = {k: table(data[a.check, k].values()) for k in a.arms}
    for k, t in out.items(): print(k, json.dumps(t))
    (Path(a.run) / f"confusion_{a.check}.json").write_text(json.dumps(out, indent=1))
