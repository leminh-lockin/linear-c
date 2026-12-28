"""Generation on whole pages through 8-bit images and the official processor."""
import io
import torch
from PIL import Image
from . import pages as P
from .vlm import to_png_image


CAP = 410  # fixed output budget, about twice the tokens of a 256-character page; independent of the page shown


def png(im):
    b = io.BytesIO(); im.save(b, "PNG"); b.seek(0)
    return Image.open(b).convert("RGB")


def read_pages(q, run, atlas, split, idx, batch=8, rows=P.ROWS, edit=None, shift=(0, 0), kind_of_text="random", **tags):
    """Transcribe pages idx of a split. edit: optional image -> image (JPEG, resize ...). Returns per-page rows."""
    atlas, out = torch.as_tensor(atlas).cpu(), []
    idx = list(idx)
    for k in range(0, len(idx), batch):
        run.check_stop()
        refs = [P.text_rows(kind_of_text, split, i, rows) for i in idx[k:k + batch]]
        ims = [png(to_png_image(p)) for p in P.compose(atlas, refs, shift)]
        if edit: ims = [edit(im) for im in ims]
        for i, r, g in zip(idx[k:k + batch], refs, q.generate(ims, CAP)):
            rec = dict(split=split, page=i, **tags, ref="\n".join(r), **g, cap=CAP, cer=P.cer("".join(r), g["text"]),
                       cer_merged=P.cer("".join(r).translate(P.MERGE), g["text"].translate(P.MERGE)))
            run.row(**rec); out.append(rec)
    return out
