import torch
from lc import direct as D, signs as S


def test_slots_follow_the_image_layout():
    """Four signs of a slot are the ones whose pixels lie in that 32x32 token."""
    from lc.vlm import patchify
    page = list(range(200)); atlas = (torch.arange(256.) / 512)[:, None, None].expand(256, 16, 16); x = patchify(S.compose(atlas, [page]))
    shown = ((x[:, 0] * .5 + .5) * 512).round().long().view(64, 4); want = D.quads(page); assert torch.equal(torch.where(want == 256, 512, want), shown)


def test_slot_is_the_sum_of_its_signs():
    v = torch.randn(257, 4, 5); p = [3] * 256; assert torch.allclose(D.slots(v, [p])[7], v[3].sum(0))
