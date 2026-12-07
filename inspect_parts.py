"""Command-line entry point.

Examples
--------
# one real image, explicit files
python inspect_parts.py --real data/AI_sample_CAD/BG_00_TestImage.png --cad data/AI_sample_CAD/FG_00.png \
    --mask data/AI_sample_CAD/Mask_00_00.bmp --json data/AI_sample_CAD/0000.json --out results/

# a whole folder: finds the CAD render, mask and JSON, then checks every real image in it
python inspect_parts.py --folder data/AI_sample_CAD --out results/
"""
import argparse
import os

from cad_inspect import inspect
from cad_inspect.io import discover


def main():
    ap = argparse.ArgumentParser(description="Detect which CAD parts are present / absent in a real photo.")
    ap.add_argument("--folder", help="folder containing CAD render, mask, json and one or more real images")
    ap.add_argument("--real")
    ap.add_argument("--cad")
    ap.add_argument("--mask")
    ap.add_argument("--json")
    ap.add_argument("--out", default="results")
    ap.add_argument("--threshold", type=float, default=0.62, help="presence score threshold (0-1)")
    a = ap.parse_args()

    if a.folder:
        f = discover(a.folder)
        tag = os.path.basename(os.path.normpath(a.folder))
        for real in f["reals"]:
            name = f"{tag}__{os.path.splitext(os.path.basename(real))[0]}"
            inspect(real, f["cad"], f["mask"], f["json"], a.out, name=name, threshold=a.threshold)
    elif all([a.real, a.cad, a.mask, a.json]):
        inspect(a.real, a.cad, a.mask, a.json, a.out, threshold=a.threshold)
    else:
        ap.error("give either --folder or all of --real --cad --mask --json")


if __name__ == "__main__":
    main()
