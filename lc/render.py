"""Run 002: human text on a 64-token page, and the starting bitmaps of signs."""
import functools
import numpy as np
from PIL import Image, ImageDraw
from .glyphs import _face
from .signs import ASCII

K = 8  # supersampling
REF = 200  # px size at which widths are measured


@functools.lru_cache(None)
def width(font, ch): return _face(font, REF).getlength(ch) / REF


@functools.lru_cache(None)
def extent(font):
    f = _face(font, REF); b = [f.getbbox(c, anchor="ls") for c in ASCII[1:]]
    return -min(x[1] for x in b) / REF, max(x[3] for x in b) / REF  # above and below the baseline, in em


def wrap(text, font, room, by):
    """Lines no wider than room (in em, before squeezing)."""
    lines, cur, n = [], "", 0.0
    for part in (text.replace(" ", " \0").split("\0") if by == "word" else text):
        k = sum(width(font, c) for c in part); bare = k - (width(font, " ") if part.endswith(" ") else 0)
        if cur and n + bare > room: lines.append(cur); cur, n = "", 0.0
        cur += part; n += k
    return lines + [cur]


def page(text, font, W=512, H=128, squeeze=1.0, pitch=1.0, by="word", dark=1.0, dx=0, dy=0):
    """The passage at the largest size that fits a W x H page. squeeze: letter width factor. pitch: line distance over the font's own height."""
    up, down = extent(font); tall = up + down; best = None
    for s in np.arange(40, 5, -0.25):  # px per em
        lines = wrap(text, font, (W - dx) / (s * squeeze), by)
        if max(sum(width(font, c) for c in l.rstrip()) for l in lines) * s * squeeze <= W - dx and dy + s * tall * (1 + pitch * (len(lines) - 1)) <= H: best = s; break
    if best is None: return None, None
    s = best; f = _face(font, round(s * K)); im = Image.new("L", (round((W - dx) / squeeze * K) + 8 * K, H * K), 0); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines): d.text((0, (dy + s * (up + i * pitch * tall)) * K), l, font=f, fill=255, anchor="ls")
    ink = im.resize((W - dx, H), Image.Resampling.BOX, box=(0, 0, (W - dx) / squeeze * K, H * K))
    out = np.ones((H, W), np.float32); out[:, dx:] = 1 - np.clip(np.asarray(ink, np.float32) / 255 * dark, 0, 1)
    return np.round(out * 255) / 255, s


def cell(string, font, h, w, dark=1.0, gap=1):
    """A string squeezed into one cell with a shared baseline; single letters keep their relative widths."""
    text = string.strip(" "); size = 128; up, down = extent(font); bar = 3 if len(string) > 1 and string[0] == " " else 0  # 2 px bar and 1 px of air
    if not text: return np.ones((h, w), np.float32)
    f = _face(font, size); b = f.getbbox(text, anchor="ls"); full = max(f.getbbox(c, anchor="ls")[2] - f.getbbox(c, anchor="ls")[0] for c in "mwMW0")
    H, room = round((up + down) * size), w - gap - bar; bw = b[2] - b[0]; tw = min(room, room * bw / full) if len(text) == 1 else room
    im = Image.new("L", (bw + 2, H + 2), 0); ImageDraw.Draw(im).text((-b[0], up * size), text, font=f, fill=255, anchor="ls")
    pad = (room * bw / tw - bw) / 2; m = int(np.ceil(pad)) + 1; src = Image.fromarray(np.pad(np.asarray(im)[:, :bw], ((0, 0), (m, m))))
    ink = np.asarray(src.resize((room, h), Image.Resampling.BOX, box=(m - pad, 0, m + bw + pad, H)), np.float32) / 255
    out = np.zeros((h, w), np.float32); x = bar + gap // 2; out[:, x:x + room] = np.clip(ink * dark, 0, 1)
    if bar: out[:, :2] = 1
    return np.round((1 - out) * 255) / 255


def atlas(signs, font, h, w, dark=1.0, gap=1): return np.stack([cell(s, font, h, w, dark, gap) for s in signs]).astype(np.float32)
