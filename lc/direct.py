"""Run 002, 5.4, a control and not a method: skip the vision encoder. python -m lc.direct --seed 0 --steps 3000   Resumable.

One image slot = the sum of its four signs' vectors (256 signs x 4 places x hidden size), placed where the image tokens stand, with the same positions and prompt.
The DeepStack inputs are zero. Same pages, texts, loss, steps, schedule and validation passages as arm S256 of the same seed. No jitter, because there are no pixels.
Start: what the vision encoder answers on average for a slot that holds the sign at that place. Step size: 0.03 of the vectors' spread, not tuned.
"""
import argparse, hashlib, json, math, time
import numpy as np
import torch
from . import read2, signs as S, train2
from .e3 import drive
from .runs import ROOT, Run
from .vlm import Qwen

FILES = ("direct.py", "train2.py", "signs.py", "read2.py", "vlm.py", "e3.py")


def quads(page):
    """64 x 4 sign numbers: slot by slot, cells in the order top left, top right, bottom left, bottom right. Unused cells hold sign 256 (white)."""
    p = torch.full((256,), 256); p[:len(page)] = torch.tensor(page); return p.view(8, 32).view(4, 2, 16, 2).permute(0, 2, 1, 3).reshape(64, 4)


def slots(vec, pages): return torch.cat([vec[quads(p).to(vec.device), torch.arange(4, device=vec.device)].sum(1) for p in pages])


class Direct:
    """While active, the vision encoder's answer is the given slots."""
    def __init__(self, q): self.v = q.model.model.visual; self.kind = None; self.dim = q.model.config.vision_config.out_hidden_size; self.layers = len(self.v.deepstack_visual_indexes); self.now = None
    def __enter__(self): self.v.forward = self.forward; return self
    def __exit__(self, *a): self.v.__dict__.pop("forward", None)

    def forward(self, hidden_states, grid_thw=None, **kw):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures as Out
        x = self.now.to(self.v.dtype); assert len(x) == int(grid_thw.prod(1).sum()) // 4
        return Out(last_hidden_state=x, pooler_output=x, deepstack_features=[torch.zeros_like(x) for _ in range(self.layers)])


@torch.no_grad()
def start(q, seed, n=192):
    """Ridge fit of the encoder's 64 slots by a sum of four vectors, on random and real training pages."""
    from .vlm import patchify
    a = torch.tensor(train2.start("S256")).cuda(); X, Y = [], []
    for i in range(0, n, 8):
        ps = [train2.item("S256", 1000 + seed, i, j)[0] for j in range(8)]
        Y.append(q.model.model.visual(patchify(S.compose(a, ps)).to(q.model.model.visual.dtype), grid_thw=torch.tensor([[1, 8, 32]] * 8, device="cuda"), return_dict=True).pooler_output.float())
        X.append(torch.cat([quads(p) for p in ps]))
    X, Y = torch.cat(X).cuda(), torch.cat(Y); k = X + 257 * torch.arange(4, device="cuda"); G = torch.zeros(1028, 1028, device="cuda"); B = torch.zeros(1028, Y.shape[1], device="cuda")
    for c in range(4): B.index_add_(0, k[:, c], Y); [G.index_put_((k[:, c], k[:, d]), torch.ones(len(k), device="cuda"), accumulate=True) for d in range(4)]
    w = torch.linalg.solve(G + torch.eye(1028, device="cuda"), B); fit = sum(w[k[:, c]] for c in range(4)); print("start explains", round(float(1 - (Y - fit).var() / Y.var()), 3), "of the encoder's slots; spread", round(float(Y.std()), 4), flush=True)
    return w.view(4, 257, -1).permute(1, 0, 2).contiguous(), float(Y.std())


def main():
    ap = argparse.ArgumentParser()
    for k, d in dict(seed=0, steps=3000, batch=4, val_every=250, val_pages=40).items(): ap.add_argument("--" + k, type=int, default=d)
    ap.add_argument("--lr", type=float, default=0.03); a = ap.parse_args(); a.arm = "D256"
    a.code_sha = hashlib.sha256(b"".join((ROOT / "lc" / f).read_bytes() for f in FILES)).hexdigest(); tag = f"direct_s{a.seed}_n{a.steps}"; old = []
    for d in sorted((ROOT / "results").glob(f"*_{tag}")):
        c = json.loads((d / "config.json").read_text())
        if (d / "last.pt").exists() and json.loads((d / "metrics.json").read_text())["status"] != "complete" and all(c.get(k) == v for k, v in vars(a).items()): old.append(d)
    q = read2.set_prompt(Qwen()); s = S.sign_set(256); step, vals, spent = 0, [], 0.0
    if old: z = torch.load(old[-1] / "last.pt", weights_only=True); vec, spread, step, vals, spent = z["vec"].cuda(), z["spread"], z["step"], z["vals"], z["spent"]
    else: vec, spread = start(q, a.seed)
    vec.requires_grad_(True); opt = torch.optim.Adam([vec], lr=a.lr * spread, eps=1e-8 * spread)
    if old: opt.load_state_dict(z["opt"])
    run = Run(tag, **vars(a), spread=spread, prompt=read2.PROMPT, resumed_from=old[-1].name if old else None); ids = list(range(100, 100 + a.val_pages)); val = [S.passage("val", i) for i in ids]; white = np.ones((128, 512), np.float32)

    def save(status="running"):
        tmp = run.dir / "last.tmp"; torch.save(dict(vec=vec.detach(), spread=spread, opt=opt.state_dict(), step=step, vals=vals, spent=spent), tmp); tmp.replace(run.dir / "last.pt")
        run.finish(dict(step=step, val=vals, best=min(vals, key=lambda v: v[1]) if vals else None, train_seconds=round(spent)), status)

    def validate():
        torch.cuda.empty_cache(); rows = []
        with torch.no_grad(), Direct(q) as d:
            for k in range(0, len(val), 8): d.now = slots(vec, [s.encode(t) for t in val[k:k + 8]]); rows += read2.read(q, run, [white] * len(val[k:k + 8]), val[k:k + 8], ids[k:k + 8], kind="val", step=step)
        vals.append([step, read2.mean(rows)]); print("VAL", step, round(vals[-1][1], 4), "runaways", sum(r["runaway"] for r in rows), flush=True); torch.cuda.empty_cache()

    def train():
        nonlocal step, spent
        t = time.time(); opt.zero_grad(); by = []
        for gr in opt.param_groups: gr["lr"] = a.lr * spread * min(1, (step + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        with Direct(q) as d:
            for j in range(a.batch): p, text = train2.item("S256", a.seed, step, j); d.now = slots(vec, [p]); loss = read2.loss(q, torch.ones(1, 128, 512, device="cuda"), [text]).sum() / a.batch; loss.backward(); by.append(loss.item() * a.batch)
        assert torch.isfinite(vec.grad).all(); opt.step(); step += 1; spent += time.time() - t; run.row(kind="train", step=step, loss=float(np.mean(by)))
        if step % 25 == 0: print(step, round(float(np.mean(by)), 4), round(spent), "s", flush=True)

    if drive(lambda: step, a.steps, a.val_every, vals, train, validate, save, lambda: (ROOT / ".night/STOP").exists()): print("DONE", vals, flush=True)


if __name__ == "__main__": main()
