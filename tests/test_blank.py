import torch
from lc import blank as B


def test_corner_picks_the_letters_patches():
    """The patches of the strip page at the corner numbers are the patches of the tight page, in the same order."""
    from lc.vlm import patchify
    p = torch.rand(1, 128, 512); big = torch.ones(1, 160, 544); big[:, :128, :512] = p
    a, b = patchify(p), patchify(big); assert torch.equal(a[B.corner(B.TIGHT, 4)], b[B.corner(B.STRIP, 4)]) and len(B.corner(B.STRIP, 1)) == 64


def test_mixed_positions():
    g = lambda s: torch.tensor([[1, s[1] // 16, s[0] // 16]] * 2); kw = dict(num_grid_per_side=48, mode="bilinear", align_corners=True, spatial_merge_size=2)
    i, w = B.mixed_taps(B.STRIP, B.TIGHT)(g(B.STRIP), **kw); i1, w1 = B.taps(g(B.TIGHT), **kw); i0, w0 = B.taps(g(B.STRIP), **kw); c, t = B.corner(B.STRIP, 4), B.corner(B.TIGHT, 4)
    assert torch.equal(i[340 + c], i1[t]) and torch.equal(w[c], w1[t]) and not torch.equal(w[c], w0[c])
    rest = torch.tensor([k for k in range(340) if k not in set(c.tolist())]); assert torch.equal(w[rest], w0[rest])


def test_rolled_parts():
    b = 5; x = torch.arange(b).repeat_interleave(85).float()[:, None]; y = B.rolled(x, b, (1, 2, 3)).view(b, 5, 17)
    for i in range(b): assert (y[i, :4, :16] == i).all() and (y[i, :4, 16] == (i - 1) % b).all() and (y[i, 4, :16] == (i - 2) % b).all() and y[i, 4, 16] == (i - 3) % b
    assert torch.equal(B.rolled(x, b, (0, 0, 0)), x)
