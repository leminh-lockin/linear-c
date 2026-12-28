"""Run 002: learn the bitmaps of arm L or S. python -m lc.train2 --arm S256 --seed 0 --steps 3000   Resumable, same loop as lc.e3.

The only trainable tensor is one gray bitmap per sign. 70% English passages (the same ones for every arm of a seed), 30% uniformly random signs.
"""
import argparse, hashlib, json, math, time
from collections import Counter
import numpy as np
import torch
from . import read2, render, signs as S
from .e3 import drive
from .learn import Glyphs, jitter
from .runs import ROOT, Run

S0 = "results/20261228_021737_e3_shapes_16x16_UbuntuSansMono-300_s0_n1200/g_01000.npy"
FILES = ("train2.py", "signs.py", "render.py", "read2.py", "learn.py", "vlm.py", "e3.py")


def start(arm):
    """Best human cell font in which no two signs look the same (Inter draws I and l alike)."""
    best = json.loads((ROOT / "data/human2.json").read_text()); ranked = json.loads((ROOT / "results" / best["run"] / "metrics.json").read_text())["cells" + arm[0]]
    for _, (font, dark) in ranked:
        a = _start(arm, font, dark)
        if a is not None: print("start", arm, font, dark, flush=True); return a
    raise AssertionError(f"every font has identical signs for {arm}")


def _start(arm, font, dark):
    h, w = S.CELL[arm]; s = S.sign_set(S.SIZE[arm]); a = render.atlas(s.signs, font, h, w, dark)
    if arm != "L":  # single letters and digits start from night 001
        from .pages import ALPHABET
        for i, c in enumerate(ALPHABET): a[s.index[c]] = np.load(ROOT / S0)[i]
    flat = a.reshape(len(a), -1); d = ((flat[:, None] - flat[None]) ** 2).mean(-1) ** .5; d[np.arange(len(a)), np.arange(len(a))] = 9
    return a if d.min() > 0 else None


def item(arm, seed, step, j):
    """(signs, text) of one training page."""
    size = S.SIZE[arm]; s = S.sign_set(size)
    if S.rng("mix", seed, step, j).random() < 0.7:
        t = S.passage("train", f"{seed}-{step}-{j}", 512 if arm == "S512" else 256); return s.encode(t), t
    p = S.random_page(size, "train", f"{seed}-{step}-{j}", 512 if arm == "L" else S.CELLS); return p, s.decode(p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True)
    for k, d in dict(seed=0, steps=3000, batch=4, val_every=250, val_pages=40).items(): ap.add_argument("--" + k, type=int, default=d)
    ap.add_argument("--lr", type=float, default=0.03); a = ap.parse_args()
    s = S.sign_set(S.SIZE[a.arm]); init = start(a.arm)
    a.start_sha = hashlib.sha256(init.tobytes()).hexdigest(); a.sign_sha = s.sha; a.code_sha = hashlib.sha256(b"".join((ROOT / "lc" / f).read_bytes() for f in FILES)).hexdigest()
    tag = f"t2_{a.arm}_s{a.seed}_n{a.steps}"; old = []
    for d in sorted((ROOT / "results").glob(f"*_{tag}")):
        c = json.loads((d / "config.json").read_text())
        if (d / "last.pt").exists() and json.loads((d / "metrics.json").read_text())["status"] != "complete" and all(c.get(k) == v for k, v in vars(a).items()): old.append(d)
    from .vlm import Qwen
    q = read2.set_prompt(Qwen()); net = Glyphs(init).cuda(); opt = torch.optim.Adam(net.parameters(), lr=a.lr); gen = torch.Generator("cuda").manual_seed(a.seed)
    run = Run(tag, **vars(a), prompt=read2.PROMPT, resumed_from=old[-1].name if old else None); step, vals, seen, spent = 0, [], Counter(), 0.0
    if old:
        z = torch.load(old[-1] / "last.pt", weights_only=True); net.g.data.copy_(z["g"]); opt.load_state_dict(z["opt"]); gen.set_state(z["gen"].cpu())
        step, vals, seen, spent = z["step"], z["vals"], Counter(z["seen"]), z["spent"]
        for f in old[-1].glob("g_*.npy"): (run.dir / f.name).write_bytes(f.read_bytes())
    fit = 512 if a.arm == "S512" else 256; ids = list(range(100, 100 + a.val_pages)); val = [S.passage("val", i, fit) for i in ids]

    def save(status="running"):
        tmp = run.dir / "last.tmp"; torch.save(dict(g=net.g.data, opt=opt.state_dict(), gen=gen.get_state(), step=step, vals=vals, seen=dict(seen), spent=spent), tmp); tmp.replace(run.dir / "last.pt")
        n = [seen[i] for i in range(len(s.signs))]
        run.finish(dict(step=step, val=vals, best=min(vals, key=lambda v: v[1]) if vals else None, train_seconds=round(spent), least_seen=min(n), median_seen=float(np.median(n)), seen=n), status)

    def validate():
        torch.cuda.empty_cache(); g = net.final(); np.save(run.dir / f"g_{step:05d}.npy", g)
        r = read2.read(q, run, list(S.compose(torch.tensor(g), [s.encode(t) for t in val]).numpy()), val, ids, kind="val", step=step)
        vals.append([step, read2.mean(r)]); print("VAL", step, round(vals[-1][1], 4), "runaways", sum(x["runaway"] for x in r), flush=True); torch.cuda.empty_cache()

    def train():
        nonlocal step, spent
        if a.arm == "S256" and step == a.steps // 4 and vals[-1][1] > .6: save("early check"); raise SystemExit("EARLY CHECK: S256 above 60% CER at a quarter of the steps; decide before going on")
        t = time.time()
        for gr in opt.param_groups: gr["lr"] = a.lr * min(1, (step + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        opt.zero_grad(); by = {"text": [], "random": []}
        for j in range(a.batch):
            p, text = item(a.arm, a.seed, step, j); seen.update(p)
            loss = read2.loss(q, jitter(S.compose(net(), [p]), gen), [text]).sum() / a.batch; loss.backward()
            by["text" if S.rng("mix", a.seed, step, j).random() < 0.7 else "random"].append(loss.item() * a.batch)
        assert torch.isfinite(net.g.grad).all(); opt.step(); net.clamp(); step += 1; spent += time.time() - t
        run.row(kind="train", step=step, **{k: (float(np.mean(v)) if v else None) for k, v in by.items()}, moved=float((net.g.data - torch.tensor(init).cuda()).abs().mean()))
        if step % 25 == 0: print(step, {k: round(float(np.mean(v)), 4) for k, v in by.items() if v}, round(spent), "s", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GiB", flush=True)

    assert not q.model.training
    if drive(lambda: step, a.steps, a.val_every, vals, train, validate, save, lambda: (ROOT / ".night/STOP").exists()): print("DONE", vals, flush=True)


if __name__ == "__main__": main()
