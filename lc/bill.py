"""5.8 The honest bill: human font, learned glyphs and plain text on the same strings, batch 1.

python -m lc.bill CELL FONT FIT CONTRAST LEARNED.npy [PAGES]
Plain text gives the model the characters themselves with a copy instruction; it is the cost and accuracy to beat.
"""
import statistics as st, sys, time
import numpy as np
import torch
from . import glyphs, pages as P
from .read import CAP, png
from .runs import Run
from .vlm import PROMPT, Qwen, to_png_image

cell, font, fit, contrast, path = sys.argv[1:6]; n = int(sys.argv[6]) if len(sys.argv) > 6 else 24
w, h = map(int, cell.split("x")); q = Qwen()
arms = {"human": glyphs.atlas(font, h, w, fit, contrast), "learned": np.load(path), "text": None}
TEXT = "Copy the following rows of random lowercase letters and digits exactly, one line per row. Output only the characters.\n\n"
run = Run(f"bill_{cell}", argv_arms=sys.argv[1:], text_prompt=TEXT, prompt=PROMPT); m = {}


def inputs(arm, rows):
    if arms[arm] is not None:
        x, k = q.inputs([png(to_png_image(P.compose(torch.as_tensor(arms[arm]), [rows])[0]))]); return x, k[0]
    s = q.proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": TEXT + "\n".join(rows)}]}], add_generation_prompt=True, tokenize=False)
    return q.tok(s, return_tensors="pt", add_special_tokens=False).to("cuda"), 0


@torch.no_grad()
def timed(x, new):
    torch.cuda.synchronize(); t = time.perf_counter()
    y = q.model.generate(**x, max_new_tokens=new, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)
    torch.cuda.synchronize(); return time.perf_counter() - t, y[0, x["input_ids"].shape[1]:].tolist()


for i in range(-2, n):  # two warm-up pages are not recorded
    rows = P.page_rows("val", 500 + i)
    for arm in arms:
        run.check_stop(); x, k = inputs(arm, rows); first, _ = timed(x, 1); total, ids = timed(x, CAP); text = q.tok.decode(ids, skip_special_tokens=True)
        if i >= 0: run.row(page=i, arm=arm, input_tokens=x["input_ids"].shape[1], visual_tokens=k, content_tokens=k or len(q.answer_ids(rows)) - 1, out_tokens=len(ids), prefill_s=first, total_s=total, ref="\n".join(rows), text=text, cer=P.cer("".join(rows), text), rec=1); m.setdefault(arm, []).append((x["input_ids"].shape[1], k, len(ids), first, total, min(1, P.cer("".join(rows), text))))
out = {a: dict(zip(("input_tokens", "visual_tokens", "out_tokens", "prefill_s", "total_s", "cer"), (round(st.mean(c), 4) for c in zip(*v)))) for a, v in m.items()}
run.finish(dict(pages=n, arms=out)); print(out)
