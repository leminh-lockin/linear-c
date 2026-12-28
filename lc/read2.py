"""Run 002: reading English passages. One prompt for every arm; CER on text with single spaces."""
import numpy as np
import torch
from . import pages as P
from .read import png
from .signs import tidy
from .vlm import Qwen, to_png_image

PROMPT = "The image shows a passage of English text. Transcribe it exactly on one line. Output only the text."
CAP, CAP_RANDOM = 410, 1100


def set_prompt(q):
    q.head = q.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}], add_generation_prompt=True, tokenize=False)
    return q


def score(ref, out):
    ref, out = tidy(ref), tidy(out); a, b = P.strip(ref), P.strip(out)
    return dict(cer=P.edit_distance(ref, out) / len(ref), cer_nospace=P.edit_distance(a, b) / len(a))


def read(q, run, images, refs, ids, cap=CAP, batch=8, edit=None, **tags):
    """images: gray arrays in [0,1]. Everything goes through an 8-bit PNG and the official processor."""
    rows = []
    for k in range(0, len(refs), batch):
        run.check_stop(); ims = [png(to_png_image(p)) for p in images[k:k + batch]]
        if edit: ims = [edit(i) for i in ims]
        for i, r, g in zip(ids[k:k + batch], refs[k:k + batch], q.generate(ims, cap)):
            rec = dict(page=i, **tags, ref=r, **g, cap=cap, **score(r, g["text"])); run.row(**rec); rows.append(rec)
    assert len(rows) == len(refs); return rows


def mean(rows, key="cer"): return float(np.mean([min(1, r[key]) for r in rows]))


def loss(q, pages, texts):
    """Teacher-forced nats per character, one value per page; pages keep their graph."""
    return q.forced(pages, [[t] for t in texts])[0]
