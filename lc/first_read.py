"""Phase 0: one image in, one greedy transcription out, on the GPU."""
import random, time
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL, REV = "Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"
PROMPT = "Transcribe the characters in this image exactly, row by row. Output only the characters."
rng = random.Random(0)
rows = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(32)) for _ in range(4)]
img = Image.new("RGB", (512, 128), "white")
d, font = ImageDraw.Draw(img), ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 24)
for r, s in enumerate(rows):
    for c, ch in enumerate(s):
        d.text((c * 16 + 1, r * 32 + 1), ch, font=font, fill="black")
proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
t = time.time()
model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
print("load s", round(time.time() - t, 1))
msg = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}]
x = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
grid = x["image_grid_thw"][0].tolist()
n_vis = (x["input_ids"] == model.config.image_token_id).sum().item()
print("grid", grid, "pixels", grid[2] * 16, "x", grid[1] * 16, "visual tokens", n_vis, "expected", 512 * 128 // 1024)
t = time.time()
with torch.no_grad():
    y = model.generate(**x, max_new_tokens=300, do_sample=False, repetition_penalty=1.0)
out = proc.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
print("gen s", round(time.time() - t, 1), "peak GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
ref, hyp = "".join(rows), "".join(out.split())
p = list(range(len(hyp) + 1))
for i, a in enumerate(ref, 1):
    q = [i]
    for j, b in enumerate(hyp, 1):
        q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (a != b)))
    p = q
print("REF", *rows, sep="\n"); print("HYP", out, sep="\n"); print("CER", p[-1] / len(ref))
