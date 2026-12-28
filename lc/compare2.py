"""Run 002: paired comparisons and the verdict of the protocol. python -m lc.compare2 RUN_FOLDER   (a test2_clean folder). CPU only. Everything is recomputed from pages.jsonl."""
import json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from . import signs as S
from .read2 import score
from .runs import ROOT

ONE_DRAW = 10_000


def load(folder, check="clean"):
    """{arm: {page: row}} with CER recomputed from the raw text."""
    out = defaultdict(dict)
    for l in open(Path(folder) / "pages.jsonl"):
        r = json.loads(l)
        if r.get("check") != check: continue
        assert r["page"] not in out[r["arm"]]; out[r["arm"]][r["page"]] = r | score(r["ref"], r["text"])
    return dict(out)


def paired(a, b, seed=0):
    """Mean difference a - b of capped CER with a 95% paired bootstrap over pages."""
    assert sorted(a) == sorted(b) and all(a[i]["ref"] == b[i]["ref"] for i in a), "different pages"
    d = np.array([min(1, a[i]["cer"]) - min(1, b[i]["cer"]) for i in sorted(a)]); m = d[np.random.default_rng(seed).integers(0, len(d), (ONE_DRAW, len(d)))].mean(1)
    return tuple(round(float(x), 12) for x in (math.fsum(d) / len(d), *np.percentile(m, [2.5, 97.5])))


def verdict(cer, gain, diff, arms=("L_s0", "L_s1", "S256_s0", "S256_s1")):
    """cer, gain: {arm: value}; diff: {(x, y): (mean, low, high)} of x - y. The table of docs/PROTOCOL.md, in its order. Returns (verdict, what would settle it)."""
    learned = [a for a in cer if a not in ("H", "H512", "blank", "other")]; assert set(arms) <= set(cer) and set(learned) <= {*arms, "S512_s0"} and "H" in cer, sorted(cer)
    ok = lambda k: round(cer[k], 12) <= .05 and gain[k] > 1
    S_, L_ = ("S256_s0", "S256_s1"), ("L_s0", "L_s1")
    if all(gain[s] >= 1.5 and round(cer[s], 12) <= .05 and diff[s, "H"][2] < 0 and diff[s, "L" + s[4:]][2] < 0 for s in S_): return "SIGNS WIN", ""
    if all(ok(l) and diff["S256" + l[1:], l][0] >= 0 for l in L_): return "LETTERS SUFFICE", ""
    if not any(ok(k) for k in learned): return "STOP COMPRESSION", ""
    if all(round(cer[s], 12) <= .05 for s in S_) and all(diff[s, "L" + s[4:]][0] < 0 for s in S_) and not all(gain[s] >= 1.5 for s in S_): return "INCONCLUSIVE", "S512 (gain above 1.5) with a second seed: does it stay below 5% and beat human text on the same longer passages?"
    return "INCONCLUSIVE", "a third seed of L and S256, because the seeds disagree or an arm sits at the 5% line"


def main():
    folder = Path(sys.argv[1]); rows = load(folder); m, cfg = (json.loads((folder / f).read_text()) for f in ("metrics.json", "config.json"))
    assert m["status"] == "complete" and (cfg["stage"], cfg["first"]) == ("clean", 0) and {"H", "H512", "blank", "other", *cfg["arms"]} == set(rows) and (cfg["split"] == "val" or cfg["pages"] == 120)
    for a, v in rows.items(): assert sorted(v) == list(range(cfg["pages"])) and {r["visual_tokens"] for r in v.values()} == {64}, a
    cer = {a: math.fsum(min(1, r["cer"]) for r in v.values()) / len(v) for a, v in rows.items()}; gain = {a: m[f"clean/{a}"]["gain"] for a in rows}
    for a in cer: assert abs(cer[a] - m[f"clean/{a}"]["cer"][0]) < 1e-9
    pairs = [(s, x) for s in rows if s.startswith("S256") for x in ("H", "L" + s[4:])] + [(l, "H") for l in rows if l.startswith("L_")] + [(s, "H512") for s in rows if s.startswith("S512")]
    diff = {(x, y): paired(rows[x], rows[y]) for x, y in pairs}; v, settle = verdict(cer, gain, diff)
    out = dict(split=cfg["split"], cer=cer, gain=gain, differences={f"{x} - {y}": d for (x, y), d in diff.items()}, **{"verdict" if cfg["split"] == "test" else "rehearsal_not_a_verdict": v}, settled_by=settle); (folder / "compare.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__": main()
