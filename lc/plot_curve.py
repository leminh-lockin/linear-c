"""results/reading_curve.png from the newest complete e1 run of every cell. Lists the run folders it used."""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .runs import ROOT
from .vlm import Qwen
from . import pages as P

ENGLISH = ("The library opens at nine in the morning and closes late in the evening. Students often meet there to read, "
           "compare their notes and prepare for the next exam. On rainy days every seat near the window is taken.")
runs = {}
for f in [*sorted((ROOT / "results").glob("*_e1_*/metrics.json")), *sorted((ROOT / "results").glob("*_e1deep_*/metrics.json"))]:  # deep wins
    m = json.loads(f.read_text())
    if m["status"] == "complete": runs[tuple(m["cell"])] = (m, f.parent.name)
tok = Qwen("cpu", load=False).tok
count = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
strings = ["\n".join(P.page_rows("val", i)) for i in range(100)]
text = {"random strings as text": sum(len(P.strip(s)) for s in strings) / sum(map(count, strings)), "English as text": len(ENGLISH) / count(ENGLISH)}
pts = sorted(((m["chars_per_token"], m, d) for m, d in runs.values()), key=lambda t: (t[0], -t[1]["cell"][0]))
fig, ax = plt.subplots(figsize=(9, 5.2))
x = [p[0] for p in pts]; y = [100 * p[1]["cer"] for p in pts]
ax.errorbar(x, y, yerr=[[100 * (p[1]["cer"] - p[1]["lo"]) for p in pts], [100 * (p[1]["hi"] - p[1]["cer"]) for p in pts]], fmt="o-", color="#2a6fbb", capsize=3)
for a, m, _ in pts:
    low = m["cer"] < 0.9  # unreadable cells sit together at the top: slanted labels under the points
    twin = low is False and [p[0] for p in pts].count(a) > 1 and m["cell"] == [4, 6]
    ax.annotate(f"{m['cell'][0]}x{m['cell'][1]} {m['best'][0]}", (a, 100 * m["cer"]), xytext=(9, -11) if low else (14 if twin else 0, -9), textcoords="offset points",
                fontsize=8, rotation=0 if low else 60, ha="left" if low else "right", va="center" if low else "top", rotation_mode="default")
for (n, v), s in zip(text.items(), (":", "--")): ax.axvline(v, color="#777", ls=s, label=f"{n}: {v:.2f}")
ax.set(xscale="log", xlabel="characters per visual token (log scale)", ylabel="character error rate, %", ylim=(0, 103), xlim=(1, 40), title="Qwen3-VL-2B reading random strings: best human font per cell")
ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"]); ax.legend(fontsize=8, loc="upper left"); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(ROOT / "results/reading_curve.png", dpi=150)
json.dump(dict(text=text, cells=[dict(cell=m["cell"], best=m["best"], cer=m["cer"], lo=m["lo"], hi=m["hi"], chars_per_token=a, run=d) for a, m, d in pts]), open(ROOT / "results/reading_curve.json", "w"), indent=1)
print(text); [print(m["cell"], m["best"], round(m["cer"], 4), d) for _, m, d in pts]
