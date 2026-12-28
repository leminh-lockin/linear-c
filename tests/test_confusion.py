from lc import confusion as C


def test_alignment_and_rates():
    assert C.align("abc", "axc") == [("a", "a"), ("b", "x"), ("c", "c")] and ("b", "") in C.align("abc", "ac") and ("", "x") in C.align("ab", "axb")
    t = C.table([dict(ref="ab\ncd", text="ab c0", runaway=False), dict(ref="ab\ncd", text="zz", runaway=True)])
    assert t["pages"] == 1 and t["characters"] == 4 and t["substituted"] == .25 and t["missed"] == t["added"] == 0 and t["top"] == [["d", "0", 1]]
