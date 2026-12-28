"""A 15-minute experiment: python -m lc.mix WEIGHT   (0 = human font, 1 = learned letters), then python -m lc.e4 plans/mix.json"""
import json, sys
import numpy as np
from . import glyphs, plans
from .runs import ROOT

weight = float(sys.argv[1]); font = plans.HUMAN["16x16"][0]; learned = plans.runs("16x16")["s0"]
human = glyphs.atlas(font[0], 16, 16, *font[1:])
mixed = weight * np.load(ROOT / learned) + (1 - weight) * human
np.save(ROOT / "plans/mix.npy", (np.round(mixed * 255) / 255).astype(np.float32))
(ROOT / "plans/mix.json").write_text(json.dumps(dict(split="val", pages=40, cell="16x16", arms={"human": font, "learned": learned, "mixed": "plans/mix.npy"}, checks=["clean"]), indent=1))
print("wrote plans/mix.json")
