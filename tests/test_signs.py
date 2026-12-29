import hashlib, json
import numpy as np, pytest, torch
from lc import read2, render, signs as S

TEXT = ["the cat then thinks that the thing is the other thing " * 3, "we show that the method of the paper is strong " * 4]


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "ROOT", tmp_path); (tmp_path / "data").mkdir()
    for size in (95, 110):
        s, m = S.learn(TEXT, size); (tmp_path / f"data/signs_{size}.json").write_text(json.dumps(dict(signs=s, merges=m, sha256=hashlib.sha256(json.dumps([s, m]).encode()).hexdigest())))
    S.sign_set.cache_clear(); yield; S.sign_set.cache_clear()


def test_merges_are_the_most_frequent_pairs_and_stay_inside_words(tiny):
    s = S.sign_set(110); assert len(s.signs) == len(set(s.signs)) == 110 and all(" " not in x[1:] for x in s.signs)
    slow = S.Counter(p for t in TEXT for c in S.chunks(t) for p in zip(c, c[1:])); assert slow["".join(s.signs[95])[0], s.signs[95][1]] == max(slow.values())


def test_every_text_survives_the_round_trip(tiny):
    s = S.sign_set(110)
    for t in (*TEXT, "Zebra $x^2$ (never seen) {~}", " the", "a b"): assert s.decode(s.encode(t)) == t
    assert len(s.encode(TEXT[0])) < len(TEXT[0])


def test_random_pages_can_be_scored(tiny):
    for size in (95, 110):
        for i in range(30):
            p = S.random_page(size, "val", i); t = S.sign_set(size).decode(p); assert len(p) == 256 and S.tidy(t) == t


def test_page_layout_and_gradient():
    a = torch.rand(300, 16, 16, requires_grad=True); p = [list(range(256)), [299, 7]]; x = S.compose(a, p); assert x.shape == (2, 128, 512)
    assert torch.equal(x[0, 16:32, 32:48], a[34]) and torch.equal(x[1, :16, :16], a[299]) and (x[1, :, 32:] == 1).all()
    x.sum().backward(); assert a.grad[299].eq(1).all() and a.grad[7].eq(2).all() and a.grad[260].eq(0).all()


def test_human_page_holds_all_text_inside_the_canvas():
    t = "Quantum gjpq {codes} " * 20; p, s = render.page(t, "Verdana"); assert p.shape == (128, 512) and s > 5
    big, _ = render.page(t, "Verdana", W=544, H=160)
    assert (p[:, -1] == 1).mean() > .8 and p.min() < .3 and "".join(render.wrap(t, "Verdana", 512 / s, "word")) == t and render.page(t, "Verdana", W=256, H=256)[0].shape == (256, 256)


def test_start_letters_differ_and_space_signs_have_a_bar():
    a = render.atlas([" the", "the", "e", "c", "l", "1", "|", " "], "UbuntuSansMono", 16, 16); assert (a[0][:, :2] == 0).all() and not (a[1][:, :2] == 0).any(0).all() and (a[-1] == 1).all()
    assert min(np.abs(a[i] - a[j]).max() for i in range(8) for j in range(i)) > .1


def test_score_keeps_spaces_but_not_line_breaks():
    r = read2.score("ab cd ef", "ab\ncd  ef"); assert r["cer"] == 0
    r = read2.score("ab cd", "abcd"); assert r["cer"] == .2 and r["cer_nospace"] == 0


def test_tracking_and_snapping_keep_the_text_on_the_page():
    t = "Quantum gjpq {codes} " * 20
    for kw in (dict(track=.06), dict(snap=True), dict(track=.06, snap=True, by="char"), dict(H=96)):
        p, s = render.page(t, "Verdana", **kw); assert p is not None and s > 5 and p[-1].min() == 1 or p[-1].min() > .3
        assert p[:, 0].min() < 1 and (p[:, -2:] == 1).mean() > .9


def test_no_ink_is_cut_at_the_top_or_left():
    from lc.runs import ROOT
    if not (ROOT / "data/arxiv_val.jsonl").exists(): import pytest; pytest.skip("run python -m lc.arxiv first")
    from lc.signs import passage
    for font, kw in (("Lato-Medium", dict(W=1024, H=64, pitch=.85, snap=True)), ("Verdana", {})):
        for i in (2, 16, 58, 65):
            t = passage("val", i); p, s = render.page(t, font, **kw); q, z = render.page(t, font, **{**kw, "H": kw.get("H", 128) + 8, "dy": 8, "dx": 0}); assert p is not None
            if s == z: assert abs((1 - p).sum() - (1 - q).sum()) / (1 - p).sum() < .01, (font, i)
