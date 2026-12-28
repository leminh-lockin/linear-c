"""Frozen Qwen3-VL-2B: official image path for every reported number, torch path for gradients and screening."""
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL, REV = "Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"
SIZE = {"shortest_edge": 32 * 32, "longest_edge": 4096 * 4096}  # the default minimum upscales pages under 65,536 px
PROMPT = ("The image shows rows of random lowercase letters and digits. Transcribe them exactly, one line per row. "
          "Output only the characters.")


def to_png_image(page):
    """(H,W) in [0,1] -> 8-bit RGB image."""
    a = np.round(np.clip(np.asarray(page, np.float32), 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(a).convert("RGB")


def patchify(pages):
    """Differentiable copy of the official steps: gray (B,H,W) in [0,1] -> pixel_values."""
    b, H, W = pages.shape
    x = ((pages - 0.5) / 0.5)[:, None].expand(b, 3, H, W)
    x = x.reshape(b, 3, H // 32, 2, 16, W // 32, 2, 16).permute(0, 2, 5, 3, 6, 1, 4, 7)
    return x.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, 2, -1, -1).reshape(b * (H // 16) * (W // 16), 1536)


class Qwen:
    def __init__(self, device="cuda", dtype=torch.bfloat16, load=True):
        self.proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
        self.tok, self.device = self.proc.tokenizer, device
        self.head = self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
                                                  add_generation_prompt=True, tokenize=False)
        self.image_id = self.tok.convert_tokens_to_ids("<|image_pad|>")
        if load:
            self.model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REV, dtype=dtype, attn_implementation="sdpa").to(device).eval()
            self.model.requires_grad_(False)

    def inputs(self, images):
        """Official processor. Asserts that no image was resized. Returns (inputs, visual tokens per image)."""
        x = self.proc(text=[self.head] * len(images), images=images, return_tensors="pt", padding=True, padding_side="left", size=SIZE)
        for im, (_, gh, gw) in zip(images, x["image_grid_thw"].tolist()):
            assert (gw * 16, gh * 16) == im.size, f"image was resized: {im.size} -> {(gw * 16, gh * 16)}"
        n = (x["input_ids"] == self.image_id).sum(1).tolist()
        assert all(k == im.size[0] * im.size[1] // 1024 for k, im in zip(n, images))
        return x.to(self.device), n

    @torch.no_grad()
    def generate(self, images, max_new):
        x, n = self.inputs(images)
        y = self.model.generate(**x, max_new_tokens=max_new, do_sample=False, num_beams=1, repetition_penalty=1.0,
                                temperature=None, top_p=None, top_k=None)[:, x["input_ids"].shape[1]:]
        eos = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")}
        out = []
        for row, k in zip(y.tolist(), n):
            cut = next((i for i, t in enumerate(row) if t in eos), None)
            ids = row if cut is None else row[:cut]
            out.append(dict(text=self.tok.decode(ids, skip_special_tokens=True), out_tokens=len(ids), runaway=cut is None, visual_tokens=k))
        return out

    def answer_ids(self, rows):
        return self.tok("\n".join(rows) + "<|im_end|>", add_special_tokens=False)["input_ids"]

    def forced(self, pages, refs, pixel_values=None, **kw):
        """Teacher-forced per-page loss (nats per reference character). pages (B,H,W) keeps its graph."""
        b, H, W = pages.shape
        ids = self.tok(self.head.replace("<|image_pad|>", "<|image_pad|>" * (H * W // 1024)), add_special_tokens=False)["input_ids"]
        ans = [self.answer_ids(r) for r in refs]
        n = len(ids) + max(map(len, ans))
        inp = torch.full((b, n), self.tok.pad_token_id); lab = torch.full((b, n), -100); att = torch.zeros((b, n), dtype=torch.long)
        for i, a in enumerate(ans):
            s = torch.tensor(ids + a); inp[i, :len(s)] = s; att[i, :len(s)] = 1; lab[i, len(ids):len(s)] = torch.tensor(a)
        inp, lab, att = inp.to(self.device), lab.to(self.device), att.to(self.device)
        pv = patchify(pages) if pixel_values is None else pixel_values
        m = len(ids) - 1  # logits from here on predict the answer
        logits = self.model(input_ids=inp, attention_mask=att, mm_token_type_ids=(inp == self.image_id).long(), pixel_values=pv,
                            image_grid_thw=torch.tensor([[1, H // 16, W // 16]] * b, device=self.device), use_cache=False,
                            logits_to_keep=n - m, **kw).logits[:, :-1]
        ce = torch.stack([torch.nn.functional.cross_entropy(l.float(), t, ignore_index=-100, reduction="sum") for l, t in zip(logits, lab[:, m + 1:])])
        return ce / torch.tensor([len("".join(r)) for r in refs], device=self.device), logits
