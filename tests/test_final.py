import json
import pytest
from lc import final


def write(tmp, rows):
    (tmp / "pages.jsonl").write_text("".join(json.dumps(dict(check="clean", visual_tokens=4) | r) + "\n" for r in rows))
    return final.load(tmp)


def test_pairs_by_page_not_by_order(tmp_path):
    d = write(tmp_path, [dict(arm="h", page=1, ref="abcd", text="abcd"), dict(arm="h", page=2, ref="efgh", text="xxxx"),
                         dict(arm="l", page=2, ref="efgh", text="xxxx"), dict(arm="l", page=1, ref="abcd", text="abcd")])
    c = final.paired(d["clean", "h"], d["clean", "l"]); assert c["gain"] == c["lo"] == c["hi"] == 0 and c["base"] == 0.5


def test_different_pages_fail_loudly(tmp_path):
    d = write(tmp_path, [dict(arm="h", page=1, ref="abcd", text=""), dict(arm="l", page=1, ref="abce", text="")])
    with pytest.raises(AssertionError): final.paired(d["clean", "h"], d["clean", "l"])
    with pytest.raises(AssertionError): write(tmp_path, [dict(arm="h", page=1, ref="a", text="a")] * 2)


def test_runaway_pages_leave_both_arms(tmp_path):
    d = write(tmp_path, [dict(arm=a, page=i, ref="abcd", text="abcd", runaway=(a, i) == ("l", 2)) for a in "hl" for i in (1, 2, 3)])
    x, y = final.without_runaways(d["clean", "h"], d["clean", "l"]); assert set(x) == set(y) == {1, 3}
