"""Is the checkpointing logit difference only bf16 rounding? Compare it with other harmless changes and with the gradient direction."""
import torch
from . import glyphs, pages as P
from .learn import checkpointing
from .runs import Run
from .vlm import Qwen

run, q = Run("e2b_16x16"), Qwen(); A = torch.tensor(glyphs.atlas("UbuntuSansMono", 16, 16, "stretch"), device="cuda")
refs = [P.page_rows("train", i) for i in range(4)]; out = {}; N = len(q.answer_ids(refs[0]))


def grad(ck, batch):
    checkpointing(q.model, ck != "eval") if ck != "train" else (checkpointing(q.model, False), q.model.train(), setattr(q.model.model.visual, "gradient_checkpointing", False), setattr(q.model.model.language_model, "gradient_checkpointing", False)); g = A.clone().requires_grad_(); L = []; logits = None
    for k in range(0, 4, batch):
        loss, lo = q.forced(P.compose(g, refs[k:k + batch]), refs[k:k + batch]); (loss.sum() / 4).backward(); L += loss.tolist()
        if logits is None: logits = lo[0, :N].detach().float().cpu()  # answer tokens of page 0 only
    return g.grad.flatten().cpu(), logits, L


base_g, base_l, base_L = grad("eval", 1)
for name, (ck, b) in {"eval batch1 again": ("eval", 1), "eval batch2": ("eval", 2), "checkpoint batch1": ("ckpt", 1), "checkpoint batch2": ("ckpt", 2), "checkpoint batch4": ("ckpt", 4),
                      "train no checkpoint batch1": ("train", 1), "eval batch1 last": ("eval", 1)}.items():
    torch.cuda.empty_cache(); g, l, L = grad(ck, b); d = (l - base_l).abs(); top = base_l.argmax(-1)
    lp = lambda z: torch.log_softmax(z, -1).gather(1, top[:, None])[:, 0]
    out[name] = dict(logprob_diff_mean=(lp(l) - lp(base_l)).abs().mean().item(), grad_rel_error=((g - base_g).norm() / base_g.norm()).item(), max=d.max().item(), mean=d.mean().item(), same_argmax=(l.argmax(-1) == top).float().mean().item(), top_logit_diff=d.gather(1, top[:, None]).mean().item(),
                     grad_cosine=torch.cosine_similarity(g, base_g, 0).item(), grad_ratio=(g.norm() / base_g.norm()).item(), loss=L)
    print(name, out[name], flush=True)
run.finish(dict(base_loss=base_L, compare=out))
