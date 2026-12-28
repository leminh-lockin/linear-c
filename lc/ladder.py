"""Run 002, 4.2: do the learned 16x16 letters work on other Qwen3-VL checkpoints? python -m lc.ladder 2b4bit|thinking|4b

Each model gets its own best human font, on the grid and moved by (4,4), chosen on validation pages 400-423. Then 60 pages of night 001's test set.
"""
import sys
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from . import glyphs, pages as P, vlm
from .phase import COND, read
from .plans import runs, smol_plan
from .runs import ROOT, Run

MODELS = {"2b4bit": (vlm.MODEL, vlm.REV), "thinking": ("Qwen/Qwen3-VL-2B-Thinking", "33e0ad94c327808ebc7d3bbc97e78e600f1eeecd"),
          "4b": ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17")}


def bnb(skip):  # nf4, the usual setting; skip: parts that stay in 16 bits
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=skip)


class Other(vlm.Qwen):
    def __init__(self, key):
        name, rev = MODELS[key]
        self.proc = AutoProcessor.from_pretrained(name, revision=rev); self.tok, self.device = self.proc.tokenizer, "cuda"
        self.head = self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": vlm.PROMPT}]}], add_generation_prompt=True, tokenize=False)
        if key == "thinking": self.head = self.head.removesuffix("<think>\n") + "<think>\n\n</think>\n\n"  # reasoning closed before it starts
        self.image_id = self.tok.convert_tokens_to_ids("<|image_pad|>")
        kw = {"2b4bit": dict(quantization_config=bnb(["lm_head"])), "thinking": {}, "4b": dict(quantization_config=bnb(["lm_head", "visual"]))}[key]
        self.model = AutoModelForImageTextToText.from_pretrained(name, revision=rev, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}, **kw).eval()
        self.model.requires_grad_(False)
        print(key, "4-bit layers:", sum("4bit" in type(x).__name__ for x in self.model.modules()), "vision 4-bit:", sum("4bit" in type(x).__name__ for x in self.model.model.visual.modules()),
              "vision dtype:", next(self.model.model.visual.parameters()).dtype, "GiB:", round(torch.cuda.memory_allocated() / 2**30, 2), flush=True)


def main():
    key = sys.argv[1]; q = Other(key); run = Run(f"ladder_{key}", other_model=MODELS[key], head=q.head); m, best = {}, {}
    score = lambda r: float(np.mean([min(1, x["cer"]) for x in r]))
    fonts = {"/".join(v): glyphs.atlas(v[0], 16, 16, *v[1:]) for v in smol_plan()["human"]}
    for c in ("A_grid_64", "C_moved4_85"):
        s = {k: score(read(q, run, a, COND[c], range(400, 424), check="choose_" + c, arm=k)) for k, a in fonts.items()}
        best[c] = min(s, key=s.get); m["choose_" + c] = s; print(c, {k: round(v, 3) for k, v in s.items()}, flush=True)
    arms = [("A_grid_64", "human", fonts[best["A_grid_64"]]), ("C_moved4_85", "human_moved", fonts[best["C_moved4_85"]])] + [("A_grid_64", k, np.load(ROOT / v)) for k, v in runs("16x16").items() if k in ("s0", "s1", "s2")]
    for c, k, a in arms:
        r = read(q, run, a, COND[c], range(60), split="test", check="clean", arm=k)
        m[k] = dict(cer=P.bootstrap([x["cer"] for x in r]), runaways=sum(x["runaway"] for x in r), tokens=r[0]["visual_tokens"]); print(k, m[k], flush=True); run.finish(m | dict(best=best), "running")
    run.finish(m | dict(best=best))


if __name__ == "__main__": main()
