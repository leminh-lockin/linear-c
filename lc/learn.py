"""The learned alphabet: one gray bitmap per symbol, 8-bit in the forward pass, straight-through gradient."""
import torch


def quantize(g):
    """8-bit rounding forward, identity backward."""
    return g + (torch.round(g * 255) / 255 - g).detach()


class Glyphs(torch.nn.Module):
    """The only trainable tensor of the night: (36, h, w)."""
    def __init__(self, atlas):
        super().__init__()
        self.g = torch.nn.Parameter(torch.as_tensor(atlas, dtype=torch.float32).clone())

    def forward(self):
        return quantize(self.g)

    @torch.no_grad()
    def clamp(self):
        self.g.clamp_(0, 1)

    @torch.no_grad()
    def final(self):
        return (torch.round(self.g * 255) / 255).cpu().numpy()


def jitter(pages, gen, noise=0.02, bright=0.05):
    """Mild noise and brightness/contrast change, one draw per page."""
    b = pages.shape[0]
    u = lambda: torch.rand(b, 1, 1, generator=gen, device=pages.device) * 2 - 1
    x = 0.5 + (pages - 0.5) * (1 + bright * u()) + bright * u() / 2
    return (x + noise * torch.randn(pages.shape, generator=gen, device=pages.device)).clamp(0, 1)


def checkpointing(model, on=True):
    """Transformers only checkpoints in training mode, so after one enable, train()/eval() is the switch.
    (Enabling repeatedly piles up hooks.) e2 verifies that both modes give the same logits."""
    if on and not getattr(model, "_lc_ckpt", False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model._lc_ckpt = True
    model.train(on)
