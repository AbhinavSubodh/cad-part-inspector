"""Smoke tests: `pytest -q` (about 15 s)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cad_inspect import ABSENT, NOT_VISIBLE, PRESENT, inspect  # noqa: E402
from cad_inspect.parts import part_kind  # noqa: E402

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "AI_sample_CAD")


def test_part_kind():
    assert part_kind("Bolts_M8_2") == "bolt"
    assert part_kind("M8_nuts_3") == "nut"
    assert part_kind("large_washer_4") == "large washer"
    assert part_kind("hex nut style 1 gradeab_iso-7_BRep_1.019") == "nut"


def test_testcase2_two_bolts_missing(tmp_path):
    rep = inspect(os.path.join(D, "TestCase2", "BG_00.png"), os.path.join(D, "TestCase2", "FG_00.png"),
                  os.path.join(D, "TestCase2", "Mask_00_00.bmp"), os.path.join(D, "TestCase2", "0000.json"),
                  str(tmp_path), verbose=False)
    status = {p["name"]: p["status"] for p in rep["parts"]}
    assert {n for n, s in status.items() if s == ABSENT} == {"Bolts_M8_1", "Bolts_M8_2"}
    assert status["Bolts_M8_3"] == PRESENT and status["Bolts_M8_4"] == PRESENT
    assert status["Side cover 2"] == NOT_VISIBLE          # 0 px in the mask
    assert os.path.exists(rep["files"]["summary"])
