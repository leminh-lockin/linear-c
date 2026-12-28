"""E3 on pages whose text starts at a random offset (1..15 px down and right), so a letter cannot rely on one position on the 16 px patch grid.

python -m lc.e3_shift <same options as lc.e3>. lc.e3 itself is unchanged; only the page placement in training and validation differs.
The offset is a function of the page text, so a resumed run repeats it.
"""
import zlib
from types import SimpleNamespace
import torch
from . import e3, pages as P, read


def offset(rows):
    k = zlib.crc32("".join(rows).encode()); return 1 + k % 15, 1 + (k // 15) % 15


def compose(atlas, refs, shift=(0, 0)):
    return torch.cat([P.compose(atlas, [r], offset(r)) for r in refs])


def read_pages(q, run, g, split, idx, **tags):
    """Batches of 8 pages; each batch gets the offset of its first page."""
    idx, out = list(idx), []
    for k in range(0, len(idx), 8):
        s = offset(P.page_rows(split, idx[k])); out += read.read_pages(q, run, g, split, idx[k:k + 8], shift=s, offset=list(s), **tags)
    return out


def main():
    e3.P = SimpleNamespace(page_rows=P.page_rows, compose=compose); e3.read_pages = read_pages
    base = e3.Run; e3.Run = lambda tag, **c: base("shift_" + tag, **c, random_offset="1..15 px, both directions")
    e3.main()


if __name__ == "__main__": main()
