import numpy as np, torch
from lc import e4, glyphs, pages as P, vlm


def test_noise_has_the_same_size_as_the_learned_change():
    h = glyphs.atlas("misc-6x10", 10, 6); l = np.clip(h + np.random.default_rng(1).normal(0, 0.2, h.shape), 0, 1)
    d = lambda a: np.sqrt(((a - h) ** 2).sum((1, 2)))
    assert np.allclose(d(e4.noise_like(h, l, 0)), d(l), rtol=0.03)


def test_english_and_uuid_pages():
    for kind in ("english", "uuid"):
        r = P.text_rows(kind, "test", 0)
        assert [len(x) for x in r] == [32] * 8 and r == P.text_rows(kind, "test", 0) != P.text_rows(kind, "val", 0)
    e = P.text_rows("english", "test", 0); a = torch.zeros(36, 16, 16); p = P.compose(a, [e])[0]
    j = e[0].index(" "); assert (p[:16, j * 16:j * 16 + 16] == 1).all() and (p[:16, :16] == 0).all()


def test_edits_keep_the_page_size():
    im = vlm.to_png_image(np.random.default_rng(0).random((128, 512)))
    assert e4.jpeg80(im).size == e4.resize95(im).size == im.size


def test_merged_score_ignores_lookalikes_only():
    f = lambda a, b: P.cer(a.translate(P.MERGE), b.translate(P.MERGE))
    assert f("li10oz", "11l00z") == 0 and f("ab", "ac") == 0.5


def test_shuffle_keeps_values_and_size_but_not_the_pattern():
    h = glyphs.atlas("UbuntuSansMono", 16, 16, "stretch"); l = np.clip(h + np.random.default_rng(1).normal(0, .1, h.shape), 0, 1).astype(np.float32)
    s = e4.shuffle_like(h, l, 0); d = lambda a: ((a - h) ** 2).sum((1, 2))
    assert np.allclose(d(s), d(l), rtol=1e-4) and np.allclose(np.sort(s.reshape(36, -1)), np.sort(l.reshape(36, -1))) and (s != l).mean() > .5
