import pytest
from lc import compare2 as C


def D(a): return {("S256_s0", "H"): a, ("S256_s0", "L_s0"): a, ("S256_s1", "H"): a, ("S256_s1", "L_s1"): a}


def V(s, l, g, d): return C.verdict({"H": .1, "L_s0": l, "L_s1": l, "S256_s0": s, "S256_s1": s}, dict.fromkeys(["H", "L_s0", "L_s1", "S256_s0", "S256_s1"], g), D(d))[0]


def test_verdict_table():
    assert V(.03, .2, 1.6, (-.1, -.2, -.05)) == "SIGNS WIN"
    assert V(.03, .2, 1.4, (-.1, -.2, -.05)) == "INCONCLUSIVE"
    assert V(.2, .04, 1.4, (.1, .05, .2)) == "LETTERS SUFFICE"
    assert V(.2, .2, 1.4, (0, -.1, .1)) == "STOP COMPRESSION"
    assert V(.03, .04, 1.4, (-.01, -.02, -.005)) == "INCONCLUSIVE"


def test_pairs_need_the_same_text():
    a, b = {0: dict(ref="x", cer=.1)}, {0: dict(ref="y", cer=.1)}
    with pytest.raises(AssertionError): C.paired(a, b)


def test_rounding_and_missing_arms():
    pages = {i: dict(ref="r", cer=20 / 400) for i in range(120)}; import math
    assert V(.2, math.fsum([.05] * 120) / 120 + 1e-17, 1.4, (.1, .05, .2)) == "LETTERS SUFFICE" and C.paired(pages, pages) == (0, 0, 0)
    with pytest.raises(AssertionError): C.verdict({"H": .1, "L_s0": 0}, {"H": 1.4, "L_s0": 1.4}, {})
    assert "S512" in C.verdict({"H": .1, "L_s0": .04, "L_s1": .04, "S256_s0": .03, "S256_s1": .03}, dict.fromkeys(["H", "L_s0", "L_s1", "S256_s0", "S256_s1"], 1.4), D((-.01, -.02, -.005)))[1]
