import torch
from lc import learn, pages


def test_straight_through_and_clamp():
    n = learn.Glyphs(torch.full((36, 8, 5), 0.5003)); y = n()
    assert torch.allclose(y * 255, torch.round(y * 255), atol=1e-4)
    y.sum().backward(); assert torch.equal(n.g.grad, torch.ones(36, 8, 5))
    n.g.data += 2; n.clamp(); assert n.g.max() == 1 and len(list(n.parameters())) == 1


def test_letter_gradient_sums_over_its_places():
    a = torch.rand(36, 8, 5, requires_grad=True); rows = [["aab" + "c" * 29]]
    pages.compose(a, rows).sum().backward()
    assert (a.grad[0] == 2).all() and (a.grad[1] == 1).all() and (a.grad[2] == 29).all() and (a.grad[3:] == 0).all()


def test_jitter_is_seeded_and_bounded():
    p = torch.rand(2, 32, 64); f = lambda s: learn.jitter(p, torch.Generator().manual_seed(s))
    assert torch.equal(f(1), f(1)) and not torch.equal(f(1), f(2)) and 0 <= f(1).min() and f(1).max() <= 1


def test_style_starts_as_the_font_and_every_knob_gets_gradient():
    from lc import e3, glyphs
    a = glyphs.atlas("UbuntuSansMono", 16, 16, "stretch"); s = e3.Style(a)
    assert abs(s.final() - a).max() < 1e-6
    (s() * torch.rand(36, 16, 16)).sum().backward()
    assert (s.g.grad != 0).all()
    with torch.no_grad(): s.g[3] = 0.5
    assert s.final().mean() < a.mean()  # heavier strokes mean more ink


def test_optimizer_state_reloads_safely(tmp_path):
    import math
    n = learn.Glyphs(torch.rand(36, 8, 5)); o = torch.optim.Adam(n.parameters())
    for g in o.param_groups: g["lr"] = 0.01 * 0.5 * (1 + math.cos(math.pi * 3 / 8))
    n().sum().backward(); o.step(); torch.save(o.state_dict(), tmp_path / "o.pt")
    o.load_state_dict(torch.load(tmp_path / "o.pt", weights_only=True))
