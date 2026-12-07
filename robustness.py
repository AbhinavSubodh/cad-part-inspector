"""Stress tests on inputs the method was NOT tuned on (generated from the provided photos).

1. Majority missing: TestCase2 with a 3rd bolt removed (3 of 4 front bolts gone).  -> expect 3 ABSENT
2. Camera moved:     BG_00 rotated 1.5 deg, scaled 0.97, shifted (60, -40) px, 25 % darker. -> expect 0 ABSENT
3. Bad image:        TestImage blurred + saved as JPEG quality 40.               -> expect the same 2 ABSENT

    python robustness.py
"""
import os

import cv2
import numpy as np

from cad_inspect import ABSENT, inspect
from cad_inspect.io import load_sample
from cad_inspect.parts import clean_region

D = "data/AI_sample_CAD/"
OUT = "results/robustness"


def main():
    os.makedirs(OUT, exist_ok=True)
    tc2 = (D + "TestCase2/FG_00.png", D + "TestCase2/Mask_00_00.bmp", D + "TestCase2/0000.json")
    tc1 = (D + "FG_00.png", D + "Mask_00_00.bmp", D + "0000.json")

    s = load_sample(D + "TestCase2/BG_00.png", *tc2)
    bolt = next(p.stencil for p in s.parts if p.name == "Bolts_M8_4")
    m = cv2.dilate(clean_region(s.stencil, bolt, 500), np.ones((25, 25), np.uint8))
    cv2.imwrite(f"{OUT}/tc2_third_bolt_removed.png", cv2.inpaint(s.real, m, 9, cv2.INPAINT_TELEA))

    img = cv2.imread(D + "BG_00.png")[..., :3]
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 1.5, 0.97)
    M[:, 2] += (60, -40)
    moved = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    cv2.imwrite(f"{OUT}/bg00_moved_darker.png", np.clip(moved * 0.75, 0, 255).astype(np.uint8))

    img = cv2.GaussianBlur(cv2.imread(D + "BG_00_TestImage.png")[..., :3], (0, 0), 1.2)
    cv2.imwrite(f"{OUT}/test1_blur_jpeg40.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 40])

    cases = [("tc2_third_bolt_removed.png", tc2, {"Bolts_M8_1", "Bolts_M8_2", "Bolts_M8_4"}),
             ("bg00_moved_darker.png", tc1, set()),
             ("test1_blur_jpeg40.jpg", tc1, {"large_washer_1", "hex nut style 1 gradeab_iso-7_BRep_1.021"})]
    print("\n| Stress test | Expected missing | Predicted missing | Match |\n|---|---|---|---|")
    lines = []
    for fname, (cad, mask, js), expected in cases:
        rep = inspect(f"{OUT}/{fname}", cad, mask, js, OUT, verbose=False)
        pred = {p["name"] for p in rep["parts"] if p["status"] == ABSENT}
        line = f"| {fname} | {', '.join(sorted(expected)) or '-'} | {', '.join(sorted(pred)) or '-'} | " \
               f"{'yes' if pred == expected else 'NO'} |"
        lines.append(line)
        print(line)
    with open(f"{OUT}/robustness.md", "w") as f:
        f.write("| Stress test | Expected missing | Predicted missing | Match |\n|---|---|---|---|\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
