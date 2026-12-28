"""E2: does the gradient reach the pixels? python -m lc.e2 WxH FONT FIT CONTRAST"""
import hashlib, statistics as st, sys, time
import torch
from . import glyphs, pages as P
from .learn import Glyphs, checkpointing
from .read import png, read_pages
from .runs import Run
from .vlm import Qwen, patchify, to_png_image

w, h = map(int, sys.argv[1].split("x")); font, fit, contrast = sys.argv[2:5]
run, q, m = Run(f"e2_{w}x{h}", w=w, h=h, font=font, fit=fit, contrast=contrast), Qwen(), {}
atlas = glyphs.atlas(font, h, w, fit, contrast)
A = torch.tensor(atlas, device="cuda")
refs = [P.page_rows("train", i) for i in range(5)]


def weights():
    s = hashlib.sha256()
    for n, t in sorted(q.model.state_dict().items()): s.update(n.encode()); s.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return s.hexdigest()


def save(): run.finish(m, "running")


# 1 preprocessing, 2 logits
m["pixel_diff"], m["logit_diff"], m["loss_batch1_vs_5"] = [], [], []
with torch.no_grad():
    pg = P.compose(A, refs); five = q.forced(pg, refs)[0]
    for i in range(5):
        off = q.inputs([png(to_png_image(pg[i].cpu()))])[0]["pixel_values"]
        m["pixel_diff"].append((patchify(pg[i:i + 1]) - off).abs().max().item())
        l1, a = q.forced(pg[i:i + 1], refs[i:i + 1]); _, b = q.forced(pg[i:i + 1], refs[i:i + 1], pixel_values=off)
        m["logit_diff"].append((a.float() - b.float()).abs().max().item()); m["loss_batch1_vs_5"].append([l1.item(), five[i].item()]); del a, b
save(); print(m, flush=True)

# checkpointing: same logits, less memory
one, m["checkpointing"] = refs[:1], {}
for on in (False, True):
    checkpointing(q.model, on); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    g = A.clone().requires_grad_(); t = time.time()
    try:
        loss, logits = q.forced(P.compose(g, one), one); loss.sum().backward(); torch.cuda.synchronize()
        m["checkpointing"][str(on)] = dict(loss=loss.item(), grad_norm=g.grad.norm().item(), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), s=round(time.time() - t, 2))
        del loss, logits
    except torch.OutOfMemoryError: m["checkpointing"][str(on)] = "out of memory"
    g = None
checkpointing(q.model, False); torch.cuda.empty_cache(); save(); print(m["checkpointing"], flush=True)

# 3 finite differences in float32 on a 1-row page, so that rounding noise does not hide the change
q.model.float(); r1 = [[refs[0][0]]]
base = (A * 0.8 + 0.1)
f = lambda a: q.forced(P.compose(a, r1), r1)[0].sum()
g = base.clone().requires_grad_(); f(g).backward(); G = g.grad
used = torch.tensor(sorted({P.INDEX[c] for c in r1[0][0]}), device="cuda")
order = G[used].abs().flatten().argsort(descending=True)
pick = [*order[:5].tolist(), *order[torch.randperm(len(order) // 2, generator=torch.Generator().manual_seed(0))[:5] + 5].tolist()]
m["finite_difference"] = []
for k in pick:
    c, y, x = used[k // (h * w)].item(), k % (h * w) // w, k % w
    with torch.no_grad():
        best = None
        for eps in (0.01, 0.003):
            u, d = base.clone(), base.clone(); u[c, y, x] += eps; d[c, y, x] -= eps
            fd = (f(u) - f(d)).item() / (2 * eps); best = best or []; best.append(fd)
    m["finite_difference"].append(dict(symbol=P.ALPHABET[c], y=y, x=x, autograd=G[c, y, x].item(), fd_001=best[0], fd_0003=best[1]))
# which parts of the vision features carry gradient
px = patchify(P.compose(base, r1)).detach().requires_grad_()
vo = q.model.model.get_image_features(px, torch.tensor([[1, P.pad32(h) // 16, P.pad32(32 * w) // 16]], device="cuda"))
m["feature_grads"] = [torch.autograd.grad(t.float().pow(2).sum(), px, retain_graph=True)[0].norm().item() for t in [torch.cat(list(vo.pooler_output)), *[torch.cat(list(d)) if isinstance(d, (list, tuple)) else d for d in vo.deepstack_features]]]
del vo, px; save(); print(*m["finite_difference"], m["feature_grads"], sep="\n", flush=True)
del q.model; torch.cuda.empty_cache(); q = Qwen()

# 4 frozen weights and 5 tiny overfit: 4 fixed strings of 2 rows
before, net = weights(), Glyphs(atlas).cuda()
opt = torch.optim.Adam(net.parameters(), lr=0.02)
m["optimizer_tensors"] = [list(p.shape) for gr in opt.param_groups for p in gr["params"]]
four = [P.page_rows("train", 100 + i, rows=2) for i in range(4)]
gen = lambda a, arm: st.mean(min(r["cer"], 1) for r in read_pages(q, run, a, "train", range(100, 104), rows=2, arm=arm))
m["overfit_cer_before"] = gen(net.final(), "before")
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); checkpointing(q.model); curve, t = [], time.time()
for s in range(60):
    opt.zero_grad(); tot = 0
    for r in four:
        l = q.forced(P.compose(net(), [r]), [r])[0].sum() / 4; l.backward(); tot += l.item()
    opt.step(); net.clamp(); curve.append(tot)
    if s == 19: m["weights_unchanged_20"] = weights() == before
    run.check_stop(m)
m["overfit_peak_gib"], m["overfit_s_per_step"] = round(torch.cuda.max_memory_allocated() / 2**30, 2), round((time.time() - t) / 60, 2)
checkpointing(q.model, False); m["overfit_loss"], m["overfit_cer_after"] = curve[::10] + curve[-1:], gen(net.final(), "after")
m["model_grads_none"] = all(p.grad is None and not p.requires_grad for p in q.model.parameters())

# 6 memory and time of a training step
m["step"] = {}
for rows, b in ((8, 1), (8, 2), (8, 4), (4, 4)):
    try:
        checkpointing(q.model); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        rs = [P.page_rows("train", 200 + i, rows=rows) for i in range(b)]
        for i in range(3):
            if i == 1: torch.cuda.synchronize(); t = time.time()
            q.forced(P.compose(net(), rs), rs)[0].mean().backward()
        torch.cuda.synchronize(); m["step"][f"{rows}rows_x{b}"] = dict(s=round((time.time() - t) / 2, 2), peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    except torch.OutOfMemoryError: m["step"][f"{rows}rows_x{b}"] = "out of memory"
run.finish(m); print({k: v for k, v in m.items() if k not in ("finite_difference", "checkpointing")})
