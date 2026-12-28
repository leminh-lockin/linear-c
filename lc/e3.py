"""E3: learn the letters. Resumable: the same command continues from the last save.

python -m lc.e3 --cell 16x16 --font UbuntuSansMono --fit stretch --seed 0 --steps 800 [--mode shapes|style]
style = same-budget human font (E4.1): only contrast, offset, blur and stroke weight are trained.
"""
import argparse, hashlib, importlib.metadata as md, json, math, statistics as st, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from . import glyphs, pages as P
from .learn import Glyphs, jitter, quantize
from .read import read_pages
from .runs import ROOT, Run


class Style(torch.nn.Module):
    """Human letters with 4 global knobs, starting as the unchanged font."""
    def __init__(self, atlas):
        super().__init__()
        self.register_buffer("ink", 1 - torch.as_tensor(atlas, dtype=torch.float32))
        self.g = torch.nn.Parameter(torch.zeros(4))

    def soft(self):
        contrast, offset, blur, weight = self.g
        x = F.pad(self.ink[:, None], (1, 1, 1, 1))
        k = lambda d: torch.stack([d, 1 - 2 * d, d])
        b = blur / 4  # negative values sharpen
        x = F.conv2d(F.conv2d(x, k(b).view(1, 1, 3, 1), padding=(1, 0)), k(b).view(1, 1, 1, 3), padding=(0, 1))
        near = F.max_pool2d(F.pad(x, (1, 1, 1, 1)), 3, 1); thin = -F.max_pool2d(-F.pad(x, (1, 1, 1, 1)), 3, 1)
        x = x + weight * torch.where(weight >= 0, near - x, x - thin)  # slope defined at 0
        x = x[:, 0, 1:-1, 1:-1] * torch.exp(contrast) + offset * 0.5
        return 1 - x + (x - x.clamp(0, 1)).detach()

    def forward(self): return quantize(self.soft())
    def clamp(self): pass

    @torch.no_grad()
    def final(self): return (torch.round(self.soft().clamp(0, 1) * 255) / 255).cpu().numpy()


def drive(at, steps, val_every, vals, train, validate, save, stopped=lambda: False):
    """The whole schedule, the same for fresh and resumed runs: a due validation that is missing is always done first."""
    while True:
        step = at()
        if (step % val_every == 0 or step == steps) and (not vals or vals[-1][0] != step):
            save("running"); validate(); save("running")
        if step >= steps: save("complete"); return True
        if stopped(): save("stopped"); return False
        train()
        if at() % 50 == 0: save("running")


def main():
    ap = argparse.ArgumentParser()
    for k, d in dict(cell="16x16", font="UbuntuSansMono", fit="stretch", contrast="plain", mode="shapes").items(): ap.add_argument("--" + k, default=d)
    for k, d in dict(seed=0, steps=800, batch=4, micro=1, rows=8, val_every=100, val_pages=40).items(): ap.add_argument("--" + k, type=int, default=d)
    ap.add_argument("--lr", type=float, default=0.01)
    a = ap.parse_args(); w, h = map(int, a.cell.split("x"))
    start = glyphs.atlas(a.font, h, w, a.fit, a.contrast)
    a.start_sha = hashlib.sha256(start.tobytes()).hexdigest()  # the letters themselves are part of the settings
    # audit G2: resume only with the same training code, model revision and library versions
    a.code_sha = hashlib.sha256(b"".join((ROOT / "lc" / f).read_bytes() for f in ("e3.py", "learn.py", "vlm.py", "pages.py", "read.py"))
                                + " ".join(md.version(x) for x in ("torch", "transformers", "pillow", "numpy")).encode()).hexdigest()
    tag = f"e3_{a.mode}_{a.cell}_{a.font}_s{a.seed}_n{a.steps}"
    def matches(d):  # resume only an unfinished run with exactly the same settings
        c = json.loads((d / "config.json").read_text())
        return (d / "last.pt").exists() and json.loads((d / "metrics.json").read_text())["status"] != "complete" and all(c.get(k) == v for k, v in vars(a).items())
    old = [d for d in sorted((ROOT / "results").glob(f"*_{tag}")) if matches(d)]
    from .vlm import Qwen
    q = Qwen(); net = (Glyphs if a.mode == "shapes" else Style)(start).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr); gen = torch.Generator("cuda").manual_seed(a.seed)
    run = Run(tag, **vars(a), resumed_from=old[-1].name if old else None)
    step, vals, skipped = 0, [], 0
    if old:
        s = torch.load(old[-1] / "last.pt", weights_only=True)
        net.g.data.copy_(s["g"]); opt.load_state_dict(s["opt"]); gen.set_state(s["gen"].cpu()); step, vals, skipped = s["step"], s["vals"], s["skipped"]
        for f in old[-1].glob("g_*.npy"): (run.dir / f.name).write_bytes(f.read_bytes())

    def save(status="running"):
        tmp = run.dir / "last.tmp"
        torch.save(dict(g=net.g.data, opt=opt.state_dict(), gen=gen.get_state(), step=step, vals=vals, skipped=skipped), tmp); tmp.replace(run.dir / "last.pt")
        run.finish(dict(step=step, val=vals, best=min(vals, key=lambda v: v[1]) if vals else None), status)

    def validate():
        torch.cuda.empty_cache()
        g = net.final(); np.save(run.dir / f"g_{step:05d}.npy", g)
        r = read_pages(q, run, g, "val", range(300, 300 + a.val_pages), kind="val", step=step)
        vals.append([step, st.mean(min(x["cer"], 1) for x in r)]); print("VAL", step, round(vals[-1][1], 4), flush=True)
        torch.cuda.empty_cache()

    assert not q.model.training and not any(getattr(x, "gradient_checkpointing", False) for x in q.model.modules())  # audit G2: plain eval mode
    t = time.time()

    def train():
        nonlocal step, skipped
        for gr in opt.param_groups: gr["lr"] = a.lr * min(1, (step + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        opt.zero_grad(); tot = 0.0
        for k in range(0, a.batch, a.micro):
            refs = [P.page_rows("train", (a.seed + 1) * 10_000_000 + step * a.batch + k + j, rows=a.rows) for j in range(min(a.micro, a.batch - k))]
            loss = q.forced(jitter(P.compose(net(), refs), gen), refs)[0].sum() / a.batch
            loss.backward(); tot += loss.item()
        if torch.isfinite(net.g.grad).all(): opt.step(); net.clamp()
        else:
            skipped += 1
            if skipped > 5: raise RuntimeError("more than 5 steps without a finite gradient")
        step += 1
        run.row(kind="train", step=step, loss=tot, grad=net.g.grad.norm().item(), moved=float(np.abs(net.final() - start).mean()), skipped=skipped, s=round(time.time() - t, 1))
        if step % 25 == 0: print(step, round(tot, 4), round(time.time() - t), "s", flush=True)

    if not drive(lambda: step, a.steps, a.val_every, vals, train, validate, save, lambda: (ROOT / ".night/STOP").exists()): return
    print("DONE", vals, flush=True)


if __name__ == "__main__": main()
