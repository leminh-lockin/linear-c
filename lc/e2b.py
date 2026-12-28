"""Is the checkpointing logit difference only bf16 rounding? Compare it with other harmless changes and with the gradient direction."""
import torch
from . import glyphs, pages as P
from .learn import checkpointing
from .runs import Run
from .vlm import Qwen

run, q = Run("e2b_16x16"), Qwen(); A = torch.tensor(glyphs.atlas("UbuntuSansMono", 16, 16, "stretch"), device="cuda")
refs = [P.page_rows("train", i) for i in range(4)]; out = {}


def grad(ck, batch):
    checkpointing(q.model, ck); g = A.clone().requires_grad_(); L = []; logits = None
    for k in range(0, 4, batch):
        loss, lo = q.forced(P.compose(g, refs[k:k + batch]), refs[k:k + batch]); (loss.sum() / 4).backward(); L += loss.tolist()
        if logits is None: logits = lo[0, :240].detach().float().cpu()
    return g.grad.flatten().cpu(), logits, L


base_g, base_l, base_L = grad(False, 1)
for name, (ck, b) in {"eval batch1 again": (False, 1), "checkpoint batch1": (True, 1), "checkpoint batch2": (True, 2), "checkpoint batch4": (True, 4)}.items():
    torch.cuda.empty_cache(); g, l, L = grad(ck, b); d = (l - base_l).abs(); top = base_l.argmax(-1)
    out[name] = dict(max=d.max().item(), mean=d.mean().item(), same_argmax=(l.argmax(-1) == top).float().mean().item(), top_logit_diff=d.gather(1, top[:, None]).mean().item(),
                     grad_cosine=torch.cosine_similarity(g, base_g, 0).item(), grad_ratio=(g.norm() / base_g.norm()).item(), loss=L)
    print(name, out[name], flush=True)
run.finish(dict(base_loss=base_L, compare=out))
