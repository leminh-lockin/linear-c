import numpy as np
from lc import test2 as T


def test_fano_limits(): assert np.isclose(T.fano(0, 256), 8) and T.fano(1, 256) < .01 and 6 < T.fano(.1, 256) < 7.3


def test_sign_errors_count_signs_not_characters():
    s = ["ab", "c", " the"]; assert T.sign_errors([0, 1, 2], s, "abc the") == 0 and T.sign_errors([0, 1, 2], s, "xyc the") == 1 and T.sign_errors([0, 1, 2], s, "abc") == 1


def test_code_and_uuid_passages_fit_every_arm():
    from lc import signs as S
    for p in (T.code_passages(20), T.uuid_passages(5)):
        assert len(set(p)) == len(p) and all(len(t) <= 512 and len(S.sign_set(256).encode(t)) <= 256 and S.tidy(t) == t for t in p)


def test_entropy_counts_the_allowed_signs():
    from lc import signs as S
    s = S.sign_set(256).signs; lead = sum(g[0] == " " for g in s); ids = S.random_page(256, "val", 0); e = T.entropy(ids, s)
    assert T.entropy(ids[:1], s) <= np.log2(256 - lead) + 1e-9 and 255 * 7 < e < 256 * 8 and np.isclose(T.fano_page([ids], s, 0), e / 64)


def test_unknown_stage_is_refused():
    import pytest, sys
    sys.argv = ["test2", "cleen"]
    with pytest.raises(SystemExit): T.main()


def test_shuffled_words_keep_the_words():
    from lc.runs import ROOT
    if not (ROOT / "data/arxiv_val.jsonl").exists(): import pytest; pytest.skip("run python -m lc.arxiv first")
    from lc import signs as S
    p = [S.passage("val", i) for i in range(120)]; q = T.shuffled(p); assert all(a != b and sorted(a.split(" ")) == sorted(b.split(" ")) for a, b in zip(p, q))


def test_random_signs_are_drawn_as_they_are():
    """Audit 1: decoding and encoding again drew other signs."""
    import torch
    from lc import signs as S
    p = [S.random_page(256, "val", i) for i in range(2)]; a = np.random.rand(256, 16, 16).astype("float32"); assert np.array_equal(T.pictures("S256_s0", p, {"S256_s0": a}, None)[0][:16, 16:32], a[p[0][1]])


def test_the_clean_test_cannot_be_shortened():
    import pytest, sys
    for extra in (["--first", "-1"], ["--without", "L_s0"]):
        sys.argv = ["test2", "clean", *extra]
        with pytest.raises((AssertionError, FileNotFoundError)): T.main()


def test_learning_rate_is_chosen_on_seed_0():
    import pytest
    f = {("L", 0, .03): .055, ("L", 0, .01): .03, ("L", 1, .01): .04, ("S256", 0, .03): .036, ("S256", 0, .01): .05, ("S256", 1, .03): .04}
    assert T.choose(f) == {"L_s0": ("L", 0, .01), "L_s1": ("L", 1, .01), "S256_s0": ("S256", 0, .03), "S256_s1": ("S256", 1, .03)}
    assert "L_s1" not in T.choose({**{k: v for k, v in f.items() if k != ("L", 1, .01)}, ("L", 1, .03): .01})  # a second seed with the other rate does not count
    with pytest.raises(AssertionError): T.choose({k: v for k, v in f.items() if k != ("L", 0, .01)})


def test_runs_so_far():
    import pytest
    from lc.runs import ROOT
    if not list((ROOT / "results").glob("*_t2_L_s0_n3000")): pytest.skip("no runs here")
    assert {"L_s0", "S256_s0"} <= set(T.learned(strict=False))
