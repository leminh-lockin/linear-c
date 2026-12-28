"""Run 002, arm H, last round: the settings proposed by audit 1 and the distinct finalists that duplicates had pushed out, against the winners so far. python -m lc.human4
Validation passages 40-99, the same as before. Rewrites data/human_final.json."""
import json
from .human2 import draw
from . import read2, signs as S
from .runs import ROOT, Run
from .vlm import Qwen

FULL = dict(font=None, squeeze=1.0, W=512, H=128, pitch=1.0, by="word", dark=1.0, blank=0, track=0.0, snap=False)
AUDIT = [json.loads(l) for l in (ROOT / "docs/agent_reports/AUDIT_1_codex.md").read_text().splitlines() if l.startswith('{"font"')]
LEFT = {"H": [], "H512": [dict(font="Lato", squeeze=.85, track=.04, snap=True), dict(font="Verdana", W=1024, H=64)]}


def main():
    out = json.loads((ROOT / "data/human_final.json").read_text()); assert len(AUDIT) == 6; ids = list(range(40, 100)); run, q, m = Run("human4", audit=AUDIT, prompt=read2.PROMPT), read2.set_prompt(Qwen()), {}
    for arm, fit in (("H", 256), ("H512", 512)):
        ps = [S.passage("val", i, fit) for i in ids]; res = []
        for c in [FULL | c for c in (out[arm], *AUDIT, *LEFT[arm])]:
            r = read2.read(q, run, [draw(c, p)[0] for p in ps], ps, ids, stage="choose60", arm=arm, config=c); res.append((read2.mean(r), c)); print(arm, round(res[-1][0], 4), "runaways", sum(x["runaway"] for x in r), c, flush=True)
        m[arm] = sorted(res, key=lambda z: z[0]); out[arm] = m[arm][0][1]; run.finish(m, "running")
    out["runs"].append(run.dir.name); run.finish(m); (ROOT / "data/human_final.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__": main()
