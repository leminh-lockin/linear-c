"""E0: is the ruler straight?"""
import statistics as st, time
import torch
from . import glyphs, pages as P
from .read import png, read_pages
from .runs import Run
from .vlm import PROMPT, Qwen, to_png_image

run, q, m = Run("e0", prompt=PROMPT), Qwen(), {}
mean = lambda rs: round(st.mean(min(r["cer"], 1) for r in rs), 4)

tokens = {}
for h, w in [(16, 16), (16, 8), (8, 8), (8, 5), (6, 4)]:  # inputs() asserts no resizing; the vision tower output is what the model consumes
    im = to_png_image(P.compose(torch.tensor(glyphs.atlas("DejaVuSansMono", h, w, "stretch")), [P.page_rows("val", 0)])[0])
    x, n = q.inputs([im])
    with torch.no_grad(): f = q.model.model.get_image_features(x["pixel_values"], x["image_grid_thw"]).pooler_output
    tokens[f"{w}x{h}"] = dict(page=im.size, processor=n[0], vision_tower=sum(t.shape[0] for t in f), chars_per_token=256 / n[0])
    assert n[0] == tokens[f"{w}x{h}"]["vision_tower"]
m["tokens"] = tokens; print(tokens, flush=True)

m["ceiling_fonts"] = {}
for name in ("DejaVuSansMono", "AndaleMono", "UbuntuMono", "Verdana", "AtkinsonHyperlegible", "Spleen-8x16"):
    r = read_pages(q, run, glyphs.atlas(name, 32, 16), "val", range(8), arm=f"ceiling_{name}")
    m["ceiling_fonts"][name] = mean(r); print("ceiling", name, mean(r), flush=True)
big = glyphs.atlas("DejaVuSansMono", 32, 16)
m["ceiling"] = {}
for rows in (8, 4, 2):
    r = read_pages(q, run, big, "val", range(8), rows=rows, arm=f"ceiling{rows}")
    m["ceiling"][rows] = mean(r); print("ceiling", rows, mean(r), flush=True)
    print(r[0]["ref"][:70], "|", r[0]["text"][:70], flush=True)

refs = [P.page_rows("val", i) for i in range(8)]
def floor(images, arm):
    out = []
    for i, (r, g) in enumerate(zip(refs, q.generate(images, 400))):
        rec = dict(split="val", page=i, arm=arm, ref="\n".join(r), **g, cer=P.cer("".join(r), g["text"])); run.row(**rec); out.append(rec)
    return mean(out)
m["blank"] = floor([to_png_image(torch.ones(256, 512))] * 8, "blank")
wrong = [to_png_image(p) for p in P.compose(torch.tensor(big), refs[1:] + refs[:1])]
m["wrong_page"] = floor(wrong, "wrong_page")

a, m["determinism"], m["batch_agreement"], m["timing"] = glyphs.atlas("DejaVuSansMono", 16, 8, "stretch"), None, None, {}
one = read_pages(q, run, a, "val", range(8), batch=1, arm="batch1")
for b in (8, 16):
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    r = read_pages(q, run, a, "val", range(16), batch=b, arm=f"batch{b}")
    m["timing"][b] = dict(pages_per_min=round(16 * 60 / (time.time() - t), 1), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), cer=mean(r))
    if b == 8:
        again = read_pages(q, run, a, "val", range(8), batch=8, arm="repeat")
        m["determinism"] = sum(x["text"] == y["text"] for x, y in zip(r, again)) / 8
        m["batch_agreement"] = sum(x["text"] == y["text"] for x, y in zip(r, one)) / 8
        m["batch1_cer"], m["batch8_cer"] = mean(one), mean(r[:8])

torch.cuda.empty_cache()
pg = P.compose(torch.tensor(a, device="cuda"), refs[:2])
with torch.no_grad():
    mine, l1b = q.forced(pg, refs[:2])
    off = torch.cat([q.inputs([png(to_png_image(p.cpu()))])[0]["pixel_values"] for p in pg])
    theirs, l2b = q.forced(pg, refs[:2], pixel_values=off)
    m["max_logit_diff"] = (l1b - l2b).abs().max().item()
    del l1b, l2b
    t = time.time(); q.forced(P.compose(torch.tensor(a, device="cuda"), refs), refs); torch.cuda.synchronize(); m["forced_8_pages_s"] = round(time.time() - t, 2)
m["forced_loss"] = mine.tolist()
m["plain_text_chars_per_token"] = 256 * 100 / sum(len(q.answer_ids(P.page_rows("val", i))) - 1 for i in range(100))
run.finish(m); print(m)
