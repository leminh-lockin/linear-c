import json, numpy as np
from lc import matched, plans


def test_checkpoint_rule_and_no_duplicate_arms(tmp_path, monkeypatch):
    monkeypatch.setattr(plans, "ROOT", tmp_path)
    def run(name, **c):
        d = tmp_path / "results" / name; d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps(dict(cell="16x16", steps=1200, lr=0.03, mode="shapes", seed=0) | c))
        (d / "metrics.json").write_text(json.dumps(dict(status="complete", val=[[0, .3], [100, .1], [200, .1]], best=[100, .1])))
    run("1_e3_a"); run("2_e3_b", mode="style"); run("3_e3_c", steps=200); run("3_e3_d", lr=.01)
    assert plans.runs("16x16") == {"s0": "results/1_e3_a/g_00100.npy", "style": "results/2_e3_b/g_00100.npy"}
    run("4_e3_d")
    try: plans.runs("16x16")
    except AssertionError: return
    raise SystemExit("a second complete run was accepted")


def test_matched_uses_the_better_human_and_the_cell_area(tmp_path):
    def run(name, cell, arms):
        d = tmp_path / name; d.mkdir(); (d / "config.json").write_text(json.dumps(dict(plan=dict(cell=cell))))
        with open(d / "pages.jsonl", "w") as f:
            for arm, wrong in arms.items():
                for p in range(4): f.write(json.dumps(dict(check="clean", arm=arm, page=p, split="test", ref="abcdefghij", text="z" * wrong + "abcdefghij"[wrong:], visual_tokens=4)) + "\n")
        return d
    r = matched.matched(run("s", "12x16", {"s0": 2}), "s0", run("l", "16x16", {"h1": 5, "h2": 3}), ["h1", "h2"])
    assert np.isclose(r["gain"], .1) and np.isclose(r["pixels_saved_at_matched_cer"], .25) and r["human"] == "h2"
