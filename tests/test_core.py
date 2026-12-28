import random
import numpy as np, pytest, torch
from lc import glyphs, pages, vlm

CELLS = [(16, 16), (16, 8), (12, 8), (8, 8), (10, 6), (8, 5), (8, 4), (6, 4)]


def slow(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1): q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


def test_edit_distance():
    r = random.Random(1)
    for _ in range(200):
        a, b = ("".join(r.choice("abc") for _ in range(r.randint(0, 12))) for _ in range(2))
        assert pages.edit_distance(a, b) == slow(a, b)
    assert pages.cer("ab\ncd", " a bcx") == 0.25


def test_splits_are_disjoint_and_stable():
    s = {k: {"".join(pages.page_rows(k, i)) for i in range(2000)} for k in ("train", "val", "test")}
    assert all(len(v) == 2000 for v in s.values()) and not (s["train"] & s["val"] or s["train"] & s["test"] or s["val"] & s["test"])
    rows = {r for i in range(500) for r in pages.page_rows("val", i)}
    assert not rows & {r for i in range(500) for r in pages.page_rows("test", i)}
    assert pages.page_rows("val", 3) == pages.page_rows("val", 3)


@pytest.mark.parametrize("h,w", CELLS)
def test_every_font_gives_36_distinct_letters(h, w):
    v = glyphs.variants(h, w)
    assert len({n for n, _, _ in v}) >= 25
    weak = []
    for x in v:
        a = glyphs.atlas(*x[:1], h, w, *x[1:])
        assert a.shape == (36, h, w) and 0 <= a.min() and a.max() <= 1
        assert (a.min((1, 2)) < 0.95).all(), x
        if len({g.tobytes() for g in a}) < 36: weak.append(x)
    assert len(weak) < len(v) / 4, weak


def test_pixel_font_is_exact_in_its_own_cell():
    a = glyphs.atlas("misc-6x10", 10, 6)
    assert set(np.unique(a)) == {0.0, 1.0}


def test_pixel_fonts_keep_their_designed_spacing():
    """Audit G1: letters of Spleen 5x8 must not touch in a wider cell, as in the original font."""
    for n, h, w in (("Spleen-5x8", 16, 8), ("misc-5x7", 8, 6), ("Spleen-8x16", 16, 8)):
        a = glyphs.atlas(n, h, w); assert not ((a[:, :, -1] < 1).any(0) & (a[:, :, 0] < 1).any(0)).any() or n == "Spleen-8x16"
    ink = glyphs._bdf(glyphs.ROOT / "fonts/spleen/spleen-8x16.bdf"); adv, asc, desc = glyphs._metrics("Spleen-8x16")
    assert (adv, asc + desc) == (8, 16) and np.array_equal(1 - glyphs.atlas("Spleen-8x16", 16, 8), ink[:, 40 - asc:40 + desc, 16:24])


def test_deep_search_is_wider():
    v = glyphs.variants(16, 16, deep=True); assert len(v) > 1.5 * len(glyphs.variants(16, 16)) and len({n for n, _, _ in v}) > 45


def test_page_places_the_right_letter():
    a = torch.rand(36, 8, 5); rows = pages.page_rows("val", 0); p = pages.compose(a, [rows], (3, 2))[0]
    assert p.shape == (96, 192) and torch.equal(p[3 + 16:3 + 24, 2 + 35:2 + 40], a[pages.INDEX[rows[2][7]]]) and (p[:3] == 1).all()


@pytest.mark.parametrize("h,w", [(16, 16), (16, 8), (8, 5), (6, 4), (32, 16)])
def test_torch_preprocessing_matches_official(h, w):
    q = vlm.Qwen("cpu", load=False)
    a = torch.round(torch.rand(36, h, w) * 255) / 255
    p = pages.compose(a, [pages.page_rows("val", 1)])
    x, n = q.inputs([vlm.to_png_image(p[0])])
    assert n[0] == p.numel() // 1024
    assert (vlm.patchify(p) - x["pixel_values"]).abs().max() < 1e-3


def test_bootstrap():
    m, lo, hi = pages.bootstrap([0.5] * 10, [0.2] * 10)
    assert abs(m - 0.3) < 1e-9 and abs(lo - hi) < 1e-9
