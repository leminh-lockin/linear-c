import json
import pytest
from lc import final


def write(tmp, rows):
    (tmp / "pages.jsonl").write_text("".join(json.dumps(dict(check="clean", split="test", visual_tokens=4) | r) + "\n" for r in rows))
    return final.load(tmp)


def test_pairs_by_page_not_by_order(tmp_path):
    d = write(tmp_path, [dict(arm="h", page=1, ref="abcd", text="abcd"), dict(arm="h", page=2, ref="efgh", text="xxxx"),
                         dict(arm="l", page=2, ref="efgh", text="xxxx"), dict(arm="l", page=1, ref="abcd", text="abcd")])
    c = final.against_best({"h": d["clean", "h"]}, d["clean", "l"]); assert c["gain"] == c["lo"] == c["hi"] == 0 and c["base"] == 0.5


def test_different_pages_fail_loudly(tmp_path):
    d = write(tmp_path, [dict(arm="h", page=1, ref="abcd", text=""), dict(arm="l", page=1, ref="abce", text="")])
    with pytest.raises(AssertionError): final.against_best({"h": d["clean", "h"]}, d["clean", "l"])
    with pytest.raises(AssertionError): write(tmp_path, [dict(arm="h", page=1, ref="a", text="a")] * 2)


def test_runaway_pages_leave_both_arms(tmp_path):
    d = write(tmp_path, [dict(arm=a, page=i, ref="abcd", text="abcd", runaway=(a, i) == ("l", 2)) for a in "hl" for i in (1, 2, 3)])
    x, y = final.without_runaways(d["clean", "h"], d["clean", "l"]); assert set(x) == set(y) == {1, 3}


def test_best_human_is_chosen_again_in_every_resample():
    rec = lambda bad: dict(ref="abcdefgh", split="test", visual_tokens=4, runaway=False, cer=bad)
    h1, h2 = ({i: rec(.25 * ((i + k) % 2)) for i in range(120)} for k in (0, 1)); l = {i: rec(0) for i in range(120)}
    r = final.against_best({"h1": h1, "h2": h2}, l); one = final.against_best({"h1": h1}, l)
    assert r["gain"] == one["gain"] == .125 and r["hi"] <= .1251 < one["hi"]  # the case from the Codex review
    assert final.against_best({"h1": {}}, {})["pages"] == 0 and final.against_best({"l": l}, l)["relative"] is None


def test_partial_test_run_is_refused():
    from lc import pages as P
    plan = dict(split="test", pages=2, checks=["clean", "uuid"], arms={"h": 0, "l": 0}, only={"l": ["clean"]})
    row = lambda kind, i: dict(split="test", ref="\n".join(P.text_rows(kind, "test", i)))
    data = {("clean", a): {i: row("random", i) for i in range(2)} for a in "hl"} | {("uuid", "h"): {i: row("uuid", i) for i in range(2)}}
    final.complete(data, plan); del data["uuid", "h"][1]
    with pytest.raises(AssertionError): final.complete(data, plan)
