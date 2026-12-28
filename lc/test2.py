"""Run 002, section 5.3. python -m lc.test2 clean|robust|fourbit|other|capacity|bill [--split test|val] [--pages 120]

Arms: H and the checkpoints with the lowest validation CER of the chosen training runs (docs/PROTOCOL.md, 16:59). Test runs are logged in results/test_access.log.
"""
import argparse, ast, datetime as dt, glob, hashlib, io, json, sysconfig, time, uuid
from pathlib import Path
import numpy as np
import torch
from . import pages as P, read2, signs as S
from .e4 import jpeg80, resize95
from .human2 import draw
from .runs import ROOT, Run
from .vlm import Qwen, to_png_image


SETTINGS = {.03: (3000, 250), .01: (2400, 200)}  # learning rate: steps, validation every


def choose(found, strict=True):
    """found: {(arm, seed, lr): best validation CER}. Protocol of 16:59: seed 0 with the lower validation CER fixes the arm's learning rate, seed 1 must use it. Returns {name: (arm, seed, lr)}."""
    out = {}
    for arm in sorted({k[0] for k in found}):
        tries = {lr: v for (x, seed, lr), v in found.items() if (x, seed) == (arm, 0)}; assert not strict or arm == "S512" or set(tries) == set(SETTINGS), f"{arm}: both learning rates must be tried"
        lr = min(tries, key=lambda z: (tries[z], z)); out[f"{arm}_s0"] = (arm, 0, lr)
        if (arm, 1, lr) in found: out[f"{arm}_s1"] = (arm, 1, lr)
    return out


def learned(strict=True):
    """Checkpoints with the lowest validation CER of the chosen complete runs."""
    found, path, codes = {}, {}, set()
    for d in sorted((ROOT / "results").glob("*_t2_*")):
        c, m = json.loads((d / "config.json").read_text()), json.loads((d / "metrics.json").read_text())
        if m["status"] != "complete" or SETTINGS.get(c["lr"], (0,))[0] != c["steps"]: continue
        steps, every = SETTINGS[c["lr"]]; assert m["step"] == steps and [v[0] for v in m["val"]] == [*range(0, steps, every), steps] and (c["val_pages"], c["batch"]) == (40, 4) and c["sign_sha"] == S.sign_set(S.SIZE[c["arm"]]).sha, f"{d.name}: not a full run"
        codes.add(c["code_sha"]); assert len(codes) == 1, "arms trained with different code"
        low = min(m["val"], key=lambda v: (v[1], v[0])); assert list(m["best"]) == low; k = (c["arm"], c["seed"], c["lr"]); assert k not in found, f"two complete runs of {k}"
        found[k], path[k] = low[1], str((d / f"g_{low[0]:05d}.npy").relative_to(ROOT))
    return {n: path[k] for n, k in choose(found, strict).items()}


def size_of(arm): return S.SIZE[arm.split("_")[0]]


def pictures(arm, texts, atlases, H, H512=None):
    """Page images of one arm. Text that does not fit an arm is an error, never silently cut."""
    if isinstance(texts[0], (list, tuple)): return list(S.compose(torch.tensor(atlases[arm]), texts).numpy())  # sign numbers, drawn as they are
    if arm == "blank": return [np.ones((128, 512), np.float32)] * len(texts)
    if arm == "H512": return pictures("H", texts, atlases, H512)
    if arm == "other": return pictures("H", texts[1:] + texts[:1], atlases, H)
    if arm == "H":
        out = [draw(H, t)[0] for t in texts]; assert all(p is not None and p.size == 65536 for p in out); return out
    s = S.sign_set(size_of(arm)); return list(S.compose(torch.tensor(atlases[arm]), [s.encode(t) for t in texts]).numpy())


def code_passages(n):
    """Python source of the standard library, white space collapsed; the start of n functions with at least 700 characters."""
    out = []
    for f in sorted(glob.glob(sysconfig.get_paths()["stdlib"] + "/*.py")):
        src = Path(f).read_text(errors="replace")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.FunctionDef):
                t = S.tidy(ast.get_source_segment(src, node) or "")
                if len(t) >= 700 and t.isascii() and t.isprintable(): out.append(t)
    S.rng("code").shuffle(out); return [S.cut(t) for t in out[:n]]


def uuid_passages(n): return [S.cut(" ".join(str(uuid.UUID(int=S.rng("uuid", i, k).getrandbits(128), version=4)) for k in range(16))) for i in range(n)]


def shuffled(texts):
    """The same words in random order: as dense as the passage, but nothing to guess from context."""
    out = []
    for i, t in enumerate(texts):
        for k in range(2000):  # another order when the merges no longer fit the page
            w = t.split(" "); S.rng("words", i, k).shuffle(w)
            if S.cut(" ".join(w)) == " ".join(w): break
        else: raise AssertionError(f"passage {i}: no order fits")
        out.append(" ".join(w))
    return out


def four_bit(q):
    from transformers import AutoModelForImageTextToText
    from .ladder import bnb
    from .vlm import MODEL, REV
    del q.model; torch.cuda.empty_cache()
    q.model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0}, quantization_config=bnb(["lm_head"])).eval(); return q


def fano(share_wrong, n):
    e = min(max(share_wrong, 1e-12), 1 - 1 / n); return max(0.0, np.log2(n) + e * np.log2(e / (n - 1)) + (1 - e) * np.log2(1 - e))


def sign_errors(ids, signs, text):
    """How many signs of a page have at least one wrong or missing character (extra characters count for the sign before them)."""
    from .confusion import align
    owner = [k for k, i in enumerate(ids) for _ in signs[i]]; bad, k = set(), -1
    for x, y in align("".join(signs[i] for i in ids), text):
        k += bool(x)
        if x != y: bad.add(owner[max(k, 0)])
    return len(bad)


def entropy(ids, signs):
    """Bits of one uniformly random page: log2 of the number of allowed signs at every place (see signs.random_page)."""
    lead, total = sum(g[0] == " " for g in signs), 0.0
    for k in range(len(ids)):
        after_space = k == 0 or signs[ids[k - 1]][-1] == " "; total += np.log2(len(signs) - (lead if after_space else (k == len(ids) - 1)))
    return float(total)


def fano_page(ids_pages, signs, share_wrong):
    """Bits per visual token that must have arrived, from the share of wrong signs: source entropy minus the Fano term."""
    n, per = len(signs), len(ids_pages[0]) / 64; return max(0.0, float(np.mean([entropy(p, signs) for p in ids_pages])) / 64 - per * (np.log2(n) - fano(share_wrong, n)))


PLAN = {"S256_s0", "S256_s1", "L_s0", "L_s1", "S512_s0"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["clean", "robust", "fourbit", "other", "capacity", "bill"]); ap.add_argument("--without", nargs="*", default=[], help="planned arms that were not trained"); ap.add_argument("--split", default="test", choices=["test", "val"]); ap.add_argument("--pages", type=int, default=120); ap.add_argument("--first", type=int, default=0); a = ap.parse_args()
    both = json.loads((ROOT / "data/human_final.json").read_text()); H = both["H"]; paths = learned(a.split == "test"); at = {k: np.load(ROOT / p) for k, p in paths.items()}
    assert a.pages > 1 and a.first >= 0 and set(a.without) <= {"S512_s0"}, "only S512 may be cut"
    if a.split == "test":  # everything that can fail is checked before the test split is opened for reading
        assert set(at) == PLAN - set(a.without), f"arms {sorted(at)}"; assert (a.first, a.pages) == (0, 120)
        if a.stage == "clean": open(ROOT / "results/test2_clean.reserved", "x").close()  # the clean test is read once
    for k, v in at.items(): assert v.shape == (size_of(k), *S.CELL[k.split("_")[0]]) and v.min() >= 0 and v.max() <= 1, k
    if a.split == "test" and a.stage in ("clean", "robust", "fourbit"):
        for arm in ("H", "H512", *at): pictures(arm, [S.passage(a.split, i, 512 if "512" in arm else 256) for i in range(a.first, a.first + a.pages)], at, H, both["H512"])
    run = Run(f"test2_{a.stage}_{a.split}", **vars(a), H=H, H512=both["H512"], arms=paths, sha256={k: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for k, p in paths.items()}, prompt=read2.PROMPT)
    for k, v in at.items(): np.save(run.dir / f"arm_{k}.npy", v)
    if a.split == "test":
        with open(ROOT / "results/test_access.log", "a") as f: f.write(f"{dt.datetime.now():%F %T} {run.dir.name} arms={sorted(at)} pages={a.first}+{a.pages}\n")
    q, m = read2.set_prompt(Qwen()), {}; ids = list(range(a.first, a.first + a.pages)); base = [S.passage(a.split, i) for i in ids]
    count = lambda t: len(q.tok(t, add_special_tokens=False)["input_ids"]); shared = [k for k in sorted(at) if not k.startswith("S512")]

    def go(check, arm, texts, cap=read2.CAP, edit=None, cells=None):
        r = read2.read(q, run, pictures(arm, cells or texts, at, H, both["H512"]), texts, ids[:len(texts)], cap=cap, edit=edit, check=check, arm=arm, text_tokens=None)
        assert len({x["visual_tokens"] for x in r}) == 1
        m[f"{check}/{arm}"] = dict(cer=P.bootstrap([x["cer"] for x in r]), cer_nospace=read2.mean(r, "cer_nospace"), gain=float(np.mean([count(t) for t in texts])) / r[0]["visual_tokens"], characters_per_token=float(np.mean([len(t) for t in texts])) / r[0]["visual_tokens"], runaways=sum(x["runaway"] for x in r), tokens=r[0]["visual_tokens"])
        print(check, arm, {k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v] if isinstance(v, tuple) else v) for k, v in m[f"{check}/{arm}"].items()}, flush=True); run.finish(m, "running"); return r

    if a.stage == "clean":
        for arm in ("H", *shared): go("clean", arm, base)
        for arm in ["H512", *[k for k in at if k.startswith("S512")]]: go("clean", arm, [S.passage(a.split, i, 512) for i in ids])
        for arm in ("blank", "other"): go("clean", arm, base)
    elif a.stage == "robust":
        for c, e in (("jpeg80", jpeg80), ("resize95", resize95)):
            for arm in ("H", *shared): go(c, arm, base, edit=e)
    elif a.stage == "fourbit":
        q = four_bit(q)
        for arm in ("H", *shared): go("fourbit", arm, base)
    elif a.stage == "other":
        for c, t in (("words", shuffled(base)), ("code", code_passages(min(60, a.pages))), ("uuid", uuid_passages(min(60, a.pages)))):
            for arm in ("H", *[k for k in shared if k.endswith("s0")]): go(c, arm, t)
    elif a.stage == "capacity":
        from .errors import bits
        from .confusion import align
        from collections import Counter
        for arm in sorted(at):
            n = size_of(arm); s = S.sign_set(n); ps = [S.random_page(n, a.split, i, 512 if arm[0] == "L" else 256) for i in ids]; ts = [s.decode(p) for p in ps]
            r = go("random", arm, ts, cap=read2.CAP_RANDOM, cells=ps); cells = sum(map(len, ps)); wrong = sum(sign_errors(p, s.signs, S.tidy(x["text"])) for p, x in zip(ps, r)); per = len(ps[0]) / 64
            d = m[f"random/{arm}"] | dict(signs_wrong=wrong / cells, bits_per_token_fano=fano_page(ps, s.signs, wrong / cells), bits_needed=float(np.mean([entropy(p, s.signs) for p in ps])) / 64)
            other = r[1:] + r[:1]; e = sum(sign_errors(p, s.signs, S.tidy(x["text"])) for p, x in zip(ps, other)) / cells; d["fano_of_unrelated_answers"] = fano_page(ps, s.signs, e)  # what the alignment alone invents
            if arm[0] == "L": d["bits_per_token_confusion"] = bits(Counter(z for t, x in zip(ts, r) for z in align(t, S.tidy(x["text"])) if z[0])) * per; d["bits_confusion_of_unrelated_answers"] = bits(Counter(z for t, x in zip(ts, other) for z in align(t, S.tidy(x["text"])) if z[0])) * per
            m[f"random/{arm}"] = d; print(arm, {k: round(v, 4) for k, v in d.items() if k.startswith(("signs", "bits", "fano"))}, flush=True)
    elif a.stage == "bill":
        from .read import png
        best = lambda x: min((k for k in at if k.startswith(x)), key=lambda k: json.loads((ROOT / paths[k]).parent.joinpath("metrics.json").read_text())["best"][1]); text_prompt = "Copy the following passage exactly on one line. Output only the text.\n\n"
        @torch.no_grad()
        def clock(f): torch.cuda.synchronize(); t = time.perf_counter(); y = f(); torch.cuda.synchronize(); return time.perf_counter() - t, y
        gen = lambda x, n: q.model.generate(**x, max_new_tokens=n, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None, top_k=None)[0, x["input_ids"].shape[1]:].tolist()
        rows = {}
        for i in range(-2, 24):  # two warm-up pages are not recorded; validation passages
            t = S.passage("val", 300 + i)
            for arm in ("H", best("L"), best("S256"), "text"):
                run.check_stop()
                if arm == "text": x = q.tok(q.proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": text_prompt + t}]}], add_generation_prompt=True, tokenize=False), return_tensors="pt", add_special_tokens=False).to("cuda"); enc = 0.0
                else: x, _ = q.inputs([png(to_png_image(pictures(arm, [t], at, H)[0]))]); enc, _ = clock(lambda: q.model.model.get_image_features(x["pixel_values"], x["image_grid_thw"]))
                first, _ = clock(lambda: gen(x, 1)); total, y = clock(lambda: gen(x, read2.CAP)); out = q.tok.decode(y, skip_special_tokens=True)
                if i >= 0: rec = dict(page=i, arm=arm, input_tokens=x["input_ids"].shape[1], content_tokens=count(t) if arm == "text" else 64, out_tokens=len(y), encoder_s=enc, prefill_s=first, total_s=total, **read2.score(t, out)); run.row(ref=t, text=out, check="bill", **rec); rows.setdefault(arm, []).append(rec)
        m = {k: {c: float(np.mean([r[c] for r in v])) for c in v[0] if c not in ("page", "arm")} for k, v in rows.items()}; print(m)
    run.finish(m)


if __name__ == "__main__": main()
