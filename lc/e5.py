"""E5: the same PNG pages on SmolVLM2-2.2B, zero-shot, against that model's own best human font.

python -m lc.e5 PLAN.json   plan: {"cell": "16x16", "human": [[font, fit, contrast], ...], "learned": {"s0": path.npy, ...}, "choose": 24, "pages": 60}
Human fonts are chosen on validation with this model; then the best one and the learned glyphs are read once on test pages.
"""
import datetime as dt, json, statistics as st, sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from . import glyphs, pages as P
from .read import CAP, png
from .runs import ROOT, Run
from .vlm import PROMPT, to_png_image

MODEL, REV = "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "be92141c8d0ceb98596a923c308ac2bbb4a7c466"


class Smol:
    def __init__(self):
        self.proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
        self.model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
        self.head = self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}], add_generation_prompt=True, tokenize=False)

    @torch.no_grad()
    def generate(self, images):
        x = self.proc(text=[self.head] * len(images), images=[[i] for i in images], return_tensors="pt", padding=True, padding_side="left").to("cuda", torch.bfloat16)
        n = (x["input_ids"] == self.model.config.image_token_id).sum(1).tolist()
        y = self.model.generate(**x, max_new_tokens=CAP, do_sample=False, num_beams=1, repetition_penalty=1.0)[:, x["input_ids"].shape[1]:]
        eos = self.model.generation_config.eos_token_id; eos = set(eos if isinstance(eos, list) else [eos])
        out = []
        for row, k in zip(y.tolist(), n):
            cut = next((i for i, t in enumerate(row) if t in eos), None); ids = row if cut is None else row[:cut]
            out.append(dict(text=self.proc.tokenizer.decode(ids, skip_special_tokens=True), out_tokens=len(ids), runaway=cut is None, visual_tokens=k))
        return out


def read(q, run, atlas, split, idx, batch=4, **tags):
    out, idx = [], list(idx)
    for k in range(0, len(idx), batch):
        run.check_stop(); refs = [P.page_rows(split, i) for i in idx[k:k + batch]]
        for i, r, g in zip(idx[k:k + batch], refs, q.generate([png(to_png_image(p)) for p in P.compose(torch.as_tensor(atlas), refs)])):
            rec = dict(split=split, page=i, **tags, ref="\n".join(r), **g, cer=P.cer("".join(r), g["text"])); run.row(**rec); out.append(rec)
    assert len(out) == len(idx); return out


def main():
    plan = json.loads(Path(sys.argv[1]).read_text()); w, h = map(int, plan["cell"].split("x"))
    run, q = Run(f"e5_smolvlm2_{plan['cell']}", plan=plan, second_model=MODEL, second_revision=REV), Smol()
    mean = lambda rs: st.mean(min(r["cer"], 1) for r in rs); score = {}
    for v in plan["human"]:
        score["/".join(v)] = mean(read(q, run, glyphs.atlas(v[0], h, w, *v[1:]), "val", range(400, 400 + plan["choose"]), check="choose", arm="/".join(v)))
        print(v, round(score["/".join(v)], 4), flush=True)
    best = min(score, key=score.get); f = best.split("/")
    arms = {"human": glyphs.atlas(f[0], h, w, *f[1:])} | {k: np.load(ROOT / p) for k, p in plan["learned"].items()}
    with open(ROOT / "results/test_access.log", "a") as log: log.write(f"{dt.datetime.now():%F %T} {run.dir.name} {sorted(arms)} second model pages={plan['pages']}\n")
    m = dict(choose=score, best_human=best)
    assert all(a.shape == (36, h, w) for a in arms.values())
    run.finish(m, "running")
    for k, a in arms.items():
        r = read(q, run, a, "test", range(plan["pages"]), check="clean", arm=k)
        m[k] = dict(cer=P.bootstrap([x["cer"] for x in r]), tokens=r[0]["visual_tokens"], runaways=sum(x["runaway"] for x in r)); print(k, m[k], flush=True)
    run.finish(m)


if __name__ == "__main__": main()
