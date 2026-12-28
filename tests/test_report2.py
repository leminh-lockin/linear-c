import json
import pytest
from lc.report import newest
from lc.report2 import env2


def test_phase_a_numbers_match_the_runs():
    e = env2(newest); PC, BL = e["PC"], e["BL"]
    if not (PC and BL): pytest.skip("no runs here")
    assert PC.cer("A_grid_64", "human") == "20.6%" and PC.tokens("B_grid_blank_85", "human") == 85
    assert abs(BL.mean("strip", "human") - BL.metrics["strip"]["cer"]) < 1e-9 and BL.pages("tight", "human") == 60
    for k, la in e["LA"].items():
        for a in ("s0", "s1", "s2"): assert abs(la.mean("clean", a) - la.metrics[a]["cer"][0]) < 1e-9, (k, a)
