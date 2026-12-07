"""Loading of a sample: real photo, CAD render, stencil mask and part-name JSON.

Two naming conventions are supported:

* the one in the assignment text:   <id>_Real.jpeg, <id>_CAD.png, <id>_Mask.png, <id>_PartNamesToPixelMap.json
* the one in the shared data folder: BG_00*.png (real), FG_00.png (CAD), Mask_00_00.bmp, 0000.json
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Part:
    name: str
    stencil: int


@dataclass
class Sample:
    real: np.ndarray            # BGR uint8, H x W x 3
    cad: np.ndarray             # BGR uint8, H x W x 3
    stencil: np.ndarray         # uint8 H x W, pixel value = StencilValue of the visible part (0 = background)
    parts: list[Part]
    paths: dict = field(default_factory=dict)


def _read_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:                       # drop alpha
        img = img[..., :3]
    return np.ascontiguousarray(img)


def read_parts(json_path: str) -> list[Part]:
    """The JSON maps a mask file name to a list of {Name, StencilValue}.
    The key name does not always match the mask file name (e.g. '0000_00.bmp'), so we just take every list."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    entries = []
    if isinstance(data, dict):
        for v in data.values():
            if isinstance(v, list):
                entries.extend(v)
    elif isinstance(data, list):
        entries = data
    parts = [Part(name=str(e["Name"]).strip(), stencil=int(e["StencilValue"])) for e in entries]
    if not parts:
        raise ValueError(f"No parts found in {json_path}")
    return parts


def decode_stencil(mask: np.ndarray, parts: list[Part]) -> np.ndarray:
    """Return a single-channel stencil image.

    The renderer writes the stencil value into one colour channel (red in the sample data). We pick the
    channel whose values best match the stencil values listed in the JSON instead of hard-coding it."""
    if mask.ndim == 2:
        return mask.astype(np.uint8)
    wanted = {p.stencil for p in parts}
    best, best_score = None, -1.0
    for c in range(mask.shape[2]):
        ch = mask[..., c]
        vals, counts = np.unique(ch[ch > 0], return_counts=True)
        if len(vals) == 0:
            continue
        score = counts[np.isin(vals, list(wanted))].sum() / counts.sum()
        if score > best_score:
            best, best_score = ch, score
    if best is None:
        raise ValueError("Mask is empty")
    return best.astype(np.uint8)


def load_sample(real: str, cad: str, mask: str, parts_json: str) -> Sample:
    parts = read_parts(parts_json)
    real_img, cad_img = _read_bgr(real), _read_bgr(cad)
    raw_mask = cv2.imread(mask, cv2.IMREAD_UNCHANGED)
    if raw_mask is None:
        raise FileNotFoundError(mask)
    if raw_mask.ndim == 3 and raw_mask.shape[2] == 4:
        raw_mask = raw_mask[..., :3]
    stencil = decode_stencil(raw_mask, parts)

    h, w = stencil.shape
    if cad_img.shape[:2] != (h, w):
        raise ValueError("CAD render and mask must have the same size (the mask is generated from the CAD view)")
    if real_img.shape[:2] != (h, w):
        # Different resolution but same viewpoint: bring the photo onto the CAD pixel grid.
        real_img = cv2.resize(real_img, (w, h), interpolation=cv2.INTER_AREA)
    return Sample(real_img, cad_img, stencil, parts,
                  dict(real=real, cad=cad, mask=mask, json=parts_json))


def discover(folder: str) -> dict:
    """Find the CAD render, mask, JSON and all real images in a folder (either naming convention)."""
    def first(patterns):
        for p in patterns:
            hits = sorted(glob.glob(os.path.join(folder, p)))
            if hits:
                return hits[0]
        return None

    cad = first(["*_CAD.*", "FG_*.*"])
    mask = first(["*_Mask.*", "Mask_*.*", "*mask*.*"])
    js = first(["*_PartNamesToPixelMap.json", "*.json"])
    reals = sorted(set(glob.glob(os.path.join(folder, "*_Real.*")) + glob.glob(os.path.join(folder, "BG_*.*"))))
    if not (cad and mask and js and reals):
        raise FileNotFoundError(f"Could not find CAD/mask/json/real images in {folder}")
    return dict(cad=cad, mask=mask, json=js, reals=reals)
