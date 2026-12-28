import torch
from lc import e3_shift as S, glyphs, pages as P


def test_offsets_cover_the_grid_and_never_align():
    o = {S.offset(P.page_rows("train", i)) for i in range(400)}
    assert {y for y, _ in o} == {x for _, x in o} == set(range(1, 16))


def test_shifted_pages_have_one_size_and_carry_gradient():
    a = torch.tensor(glyphs.atlas("UbuntuSansMono", 16, 16, "stretch")).requires_grad_(); r = [P.page_rows("train", i) for i in range(3)]
    x = S.compose(a, r); assert x.shape == (3, 160, 544); x.sum().backward(); assert (a.grad > 0).all()
    y, z = S.offset(r[1]); assert torch.equal(x[1, y:y + 16, z:z + 16], a[P.INDEX[r[1][0][0]]])
