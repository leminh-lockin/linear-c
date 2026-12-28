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


def run_schedule(steps, val_every, step=0, vals=(), cut=None):
    """Fake training. cut = (step) at which a STOP kills the validation. Returns the state a resume would see."""
    from lc import e3
    s = dict(step=step, vals=[list(v) for v in vals], disk=None, status=[])
    def save(x): s["disk"] = (s["step"], [list(v) for v in s["vals"]]); s["status"].append(x)
    def validate():
        if s["step"] == cut: raise SystemExit
        s["vals"].append([s["step"], 0.5])
    def train(): s["step"] += 1
    try: e3.drive(lambda: s["step"], steps, val_every, s["vals"], train, validate, save)
    except SystemExit: pass
    return s


def test_resume_never_loses_or_repeats_a_validation():
    """Audit G2: a STOP during the last validation used to lose it."""
    for steps, cut in ((800, 800), (825, 825), (800, 300), (800, 0)):
        full = run_schedule(steps, 100); a = run_schedule(steps, 100, cut=cut)
        assert a["status"][-1] == "running"
        b = run_schedule(steps, 100, *a["disk"])
        assert b["vals"] == full["vals"] and b["step"] == steps and b["status"][-1] == "complete"
