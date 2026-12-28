import numpy as np
from lc import test2 as T


def test_fano_limits(): assert np.isclose(T.fano(0, 256), 8) and T.fano(1, 256) < .01 and 6 < T.fano(.1, 256) < 7.3


def test_sign_errors_count_signs_not_characters():
    s = ["ab", "c", " the"]; assert T.sign_errors([0, 1, 2], s, "abc the") == 0 and T.sign_errors([0, 1, 2], s, "xyc the") == 1 and T.sign_errors([0, 1, 2], s, "abc") == 1


def test_code_and_uuid_passages_fit_every_arm():
    from lc import signs as S
    for p in (T.code_passages(20), T.uuid_passages(5)):
        assert len(set(p)) == len(p) and all(len(t) <= 512 and len(S.sign_set(256).encode(t)) <= 256 and S.tidy(t) == t for t in p)
