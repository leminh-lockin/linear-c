"""Human fonts as 36 gray bitmaps of size h x w (1 = white paper, 0 = black ink)."""
import functools, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .pages import ALPHABET

ROOT = Path(__file__).resolve().parents[1]
T, L = "/usr/share/fonts/truetype/", str(Path.home() / ".local/share/fonts") + "/"
OUTLINE = {
    "DejaVuSansMono": T + "dejavu/DejaVuSansMono.ttf", "DejaVuSans": T + "dejavu/DejaVuSans.ttf",
    "DejaVuSansCondensed": T + "dejavu/DejaVuSansCondensed.ttf", "LiberationMono": T + "liberation/LiberationMono-Regular.ttf",
    "LiberationMonoBold": T + "liberation/LiberationMono-Bold.ttf", "LiberationSansNarrow": T + "liberation/LiberationSansNarrow-Regular.ttf",
    "NotoSansMono": T + "noto/NotoSansMono-Regular.ttf", "NotoSans": T + "noto/NotoSans-Regular.ttf",
    "UbuntuMono": T + "ubuntu/UbuntuMono[wght].ttf", "UbuntuSansMono": T + "ubuntu/UbuntuSansMono[wght].ttf",
    "FreeMono": T + "freefont/FreeMono.ttf", "NimbusMono": "/usr/share/fonts/opentype/urw-base35/NimbusMonoPS-Bold.otf",
    "NimbusSansNarrow": "/usr/share/fonts/opentype/urw-base35/NimbusSansNarrow-Regular.otf",
    "RobotoCondensed": T + "roboto/unhinted/RobotoCondensed-Regular.ttf", "Roboto": T + "roboto/unhinted/RobotoTTF/Roboto-Regular.ttf",
    "AndaleMono": T + "msttcorefonts/Andale_Mono.ttf", "CourierNewBold": T + "msttcorefonts/courbd.ttf",
    "Verdana": T + "msttcorefonts/Verdana.ttf", "Arial": T + "msttcorefonts/Arial.ttf", "TrebuchetMS": T + "msttcorefonts/trebuc.ttf",
    "ComicSans": T + "msttcorefonts/comic.ttf", "Lato": T + "lato/Lato-Regular.ttf", "Inter": L + "Inter-VariableFont_opsz,wght.ttf",
    "MesloLGS": L + "MesloLGS NF Regular.ttf", "AtkinsonHyperlegible": str(ROOT / "fonts/atkinson/AtkinsonHyperlegible-Regular.ttf"),
}
BITMAP = {
    "misc-4x6": "misc/4x6.bdf", "misc-5x7": "misc/5x7.bdf", "misc-5x8": "misc/5x8.bdf", "misc-6x9": "misc/6x9.bdf",
    "misc-6x10": "misc/6x10.bdf", "TomThumb": "tomthumb/tom-thumb.bdf", "Spleen-5x8": "spleen/spleen-5x8.bdf",
    "Spleen-6x12": "spleen/spleen-6x12.bdf", "Spleen-8x16": "spleen/spleen-8x16.bdf",
}
# Extra faces for the deep search at the training cells (audit G1). "path@700" = weight axis of a variable font.
EXTRA = {
    "DejaVuSansMono-Bold": T + "dejavu/DejaVuSansMono-Bold.ttf", "DejaVuSans-Bold": T + "dejavu/DejaVuSans-Bold.ttf",
    "NotoSansMono-Bold": T + "noto/NotoSansMono-Bold.ttf", "NotoSans-Bold": T + "noto/NotoSans-Bold.ttf",
    "RobotoCondensed-Medium": T + "roboto/unhinted/RobotoCondensed-Medium.ttf", "RobotoCondensed-Bold": T + "roboto/unhinted/RobotoCondensed-Bold.ttf",
    "RobotoCondensed-Light": T + "roboto/unhinted/RobotoCondensed-Light.ttf", "Roboto-Medium": T + "roboto/unhinted/RobotoTTF/Roboto-Medium.ttf",
    "Arial-Bold": T + "msttcorefonts/arialbd.ttf", "Verdana-Bold": T + "msttcorefonts/verdanab.ttf", "TrebuchetMS-Bold": T + "msttcorefonts/trebucbd.ttf",
    "CourierNew": T + "msttcorefonts/cour.ttf", "Lato-Medium": T + "lato/Lato-Medium.ttf",
    "UbuntuMono-300": T + "ubuntu/UbuntuMono[wght].ttf@300", "UbuntuMono-600": T + "ubuntu/UbuntuMono[wght].ttf@600",
    "UbuntuSansMono-300": T + "ubuntu/UbuntuSansMono[wght].ttf@300", "UbuntuSansMono-500": T + "ubuntu/UbuntuSansMono[wght].ttf@500",
    "UbuntuSansMono-700": T + "ubuntu/UbuntuSansMono[wght].ttf@700",
}
FONTS = [*OUTLINE, *BITMAP]
FITS, CONTRASTS = ("native", "stretch", "tall"), ("plain", "alt")
DEEP_FITS = (*FITS, "stretch0", "stretch2", "tall2")  # the digit is the gap in pixels; no digit = 1
BIG = 160


def _face(name, size):
    path, _, weight = (OUTLINE | EXTRA)[name].partition("@")
    f = ImageFont.truetype(path, size)
    if weight: f.set_variation_by_axes([int(weight)])
    return f


def _outline(name, size):
    """36 ink arrays on one shared canvas (same baseline, origin at the same x)."""
    font, out = _face(name, size), []
    for ch in ALPHABET:
        im = Image.new("L", (3 * size + 8, 3 * size + 8), 0)
        ImageDraw.Draw(im).text((size, 2 * size), ch, font=font, fill=255, anchor="ls")
        out.append(np.asarray(im, np.float32) / 255)
    return np.stack(out)


def _bdf(path):
    glyphs, code, bbx, bits = {}, None, None, None
    for line in Path(path).read_text(errors="replace").splitlines():
        k, *v = line.split() or [""]
        if k == "ENCODING": code = int(v[0])
        elif k == "BBX": bbx = [int(x) for x in v]
        elif k == "BITMAP": bits = []
        elif k == "ENDCHAR":
            if 0 <= code < 128 and chr(code) in ALPHABET: glyphs[chr(code)] = (bbx, bits)
            bits = None
        elif bits is not None: bits.append(k)
    out = np.zeros((36, 64, 64), np.float32)
    for i, ch in enumerate(ALPHABET):
        (w, h, x, y), rows = glyphs[ch]
        for r, hexa in enumerate(rows):
            for c, bit in enumerate(bin(int(hexa, 16))[2:].zfill(4 * len(hexa))[:w]):
                out[i, 40 - y - h + r, 16 + x + c] = bit == "1"
    return out


@functools.lru_cache(None)
def _metrics(name):
    t = (ROOT / "fonts" / BITMAP[name]).read_text(errors="replace").splitlines()
    get = lambda k: next((int(l.split()[1]) for l in t if l.startswith(k + " ")), None)
    _, h, _, y = map(int, next(l for l in t if l.startswith("FONTBOUNDINGBOX")).split()[1:])
    asc, desc = get("FONT_ASCENT"), get("FONT_DESCENT")
    return get("DWIDTH"), (h + y if asc is None else asc), (-y if desc is None else desc)


@functools.lru_cache(None)
def _ink(name, size):
    return _bdf(ROOT / "fonts" / BITMAP[name]) if name in BITMAP else _outline(name, size)


@functools.lru_cache(None)
def _big(name):
    ink = _ink(name, BIG)
    y0, y1, x0, x1 = _bbox(ink.max(0))
    ink = ink[:, y0:y1, x0:x1]
    return np.kron(ink, np.ones((1, 16, 16), np.float32)) if name in BITMAP else ink


def _bbox(a, thr=0.02):
    ys, xs = np.where(a > thr)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1


def _center(crop, h, w):
    out = np.zeros((h, w), np.float32)
    y, x = (h - crop.shape[0]) // 2, (w - crop.shape[1]) // 2
    out[y:y + crop.shape[0], x:x + crop.shape[1]] = crop
    return out


def _native(name, h, w):
    """Uniform scale, own rasterizer: the largest size at which every letter fits the cell."""
    if name in BITMAP:  # first choice: the designer's own cell, baseline and side bearings, whole pixels only
        adv, asc, desc = _metrics(name); k = min(w // adv, h // (asc + desc)); ink = _ink(name, 0)
        cell = ink[:, 40 - asc:40 + desc, 16:16 + adv]
        if k and cell.sum() == ink.sum(): return np.stack([_center(np.kron(g, np.ones((k, k), np.float32)), h, w) for g in cell])
    sizes = [0] if name in BITMAP else range(3 * h, 2, -1)
    for s in sizes:
        if s:  # cheap metric test first; it is generous, the exact test on pixels follows
            f = _face(name, s)
            bb = [f.getbbox(c, anchor="ls") for c in ALPHABET]
            if max(b[3] for b in bb) - min(b[1] for b in bb) > h + 2 or max(b[2] - b[0] for b in bb) > w + 2: continue
        ink = _ink(name, s)
        y0, y1, _, _ = _bbox(ink.max(0))
        boxes = [_bbox(g) for g in ink]
        gw = max(b[3] - b[2] for b in boxes)
        k = min(h // (y1 - y0), w // gw) if name in BITMAP else int(y1 - y0 <= h and gw <= w)
        if k:
            return np.stack([_center(np.kron(g[y0:y1, b[2]:b[3]], np.ones((k, k), np.float32)), h, w) for g, b in zip(ink, boxes)])
    return None


def _scaled(name, h, w, tall, gap=1):
    """Area-resampled to use the whole cell, with a 1 px gap where the cell allows it."""
    ink = _big(name)
    y0, y1, _, _ = _bbox(ink.max(0))
    boxes = [_bbox(g) for g in ink]
    H, W, sy = h - gap, w - gap, (h - gap) / (y1 - y0)
    gw = max(b[3] - b[2] for b in boxes)
    out = np.zeros((36, h, w), np.float32)
    for i, (g, b) in enumerate(zip(ink, boxes)):
        bw = b[3] - b[2]
        tw = min(W, bw * sy) if tall else W * bw / gw
        pad = (W * bw / tw - bw) / 2  # source pixels of margin, so the letter is centered at width tw
        m = math.ceil(pad)
        src = Image.fromarray(np.pad(g[y0:y1, b[2]:b[3]], ((0, 0), (m, m))))
        out[i, gap // 2:gap // 2 + H, gap // 2:gap // 2 + W] = np.asarray(src.resize((W, H), Image.Resampling.BOX, box=(m - pad, 0, m + bw + pad, y1 - y0)))
    return out


@functools.lru_cache(None)
def atlas(name, h, w, fit="native", contrast="plain"):
    """(36,h,w) float32 already on the 8-bit grid, or None if the font cannot fit that way."""
    ink = _native(name, h, w) if fit == "native" else _scaled(name, h, w, fit.startswith("tall"), int(fit[-1]) if fit[-1].isdigit() else 1)
    if ink is None: return None
    if contrast == "alt":  # bolder antialiasing for gray glyphs; lighter ink for pure black/white ones
        ink = ink * 0.6 if set(np.unique(ink)) <= {0.0, 1.0} else ink * 1.8
    return (np.round((1 - np.clip(ink, 0, 1)) * 255) / 255).astype(np.float32)


def variants(h, w, deep=False):
    """Every distinct (name, fit, contrast) at a cell. Exact duplicates are dropped."""
    seen, out = set(), []
    for n in FONTS + (list(EXTRA) if deep else []):
        for f in DEEP_FITS if deep else FITS:
            for c in CONTRASTS:
                a = atlas(n, h, w, f, c)
                if a is not None and a.tobytes() not in seen:
                    seen.add(a.tobytes()); out.append((n, f, c))
    return out
