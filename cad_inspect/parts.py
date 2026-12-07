"""Turns the raw stencil mask into clean per-part regions and works out how the parts relate to each other.

Things this module handles that a naive `mask == value` would get wrong:

* Anti-aliasing noise: the renderer leaves stray 1-2 px lines of "wrong" stencil values along part edges.
  Some JSON parts exist in the mask *only* as such noise (they are hidden in this camera view).
  We remove it with a morphological opening and a minimum connected-component area.
* Visibility: a part listed in the JSON may be fully hidden in this viewpoint. We cannot judge it from
  the photo, so it gets its own status (NOT_VISIBLE) instead of a made-up present/absent answer.
* Context: every part sits on something (bolt head on a washer, washer on the box). That "support"
  surface is what you see when the part is missing, so we record it.
* Sibling groups: parts of the same kind and size (5 washers, 4 bolt heads...) should look alike in the
  photo. They give each other a data-driven reference for what a *present* part looks like.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import cv2
import numpy as np

from .io import Part

NOT_VISIBLE = "NOT_VISIBLE"


@dataclass
class PartRegion:
    part: Part
    mask: np.ndarray | None            # uint8 0/1 full-size mask of the visible region (None if not visible)
    area: int = 0
    bbox: tuple = (0, 0, 0, 0)          # x, y, w, h
    support: int = 0                     # stencil value of the surface it sits on (0 = background)
    kind: str = ""                       # normalised part type, e.g. "bolt", "large washer"
    is_root: bool = False                # the main body of the assembly (largest part)
    raw_pixels: int = 0                  # pixels before cleaning (for reporting)
    siblings: list[int] = field(default_factory=list)

    @property
    def visible(self) -> bool:
        return self.mask is not None and self.area > 0

    @property
    def size(self) -> int:
        return max(self.bbox[2], self.bbox[3])


def part_kind(name: str) -> str:
    """'Bolts_M8_2' -> 'bolt', 'large_washer_4' -> 'large washer', 'hex nut style 1 ... .017' -> 'nut'."""
    n = name.lower()
    n = re.sub(r"brep.*", "", n)
    n = re.sub(r"\bm\d+\b|m\d+_", " ", n)          # thread sizes M8 / M10
    n = re.sub(r"[^a-z]+", " ", n).strip()
    for key in ("washer", "bolt", "nut", "screw", "cover", "plate", "box", "bracket"):
        if key in n:
            if key == "washer":
                return ("small " if "small" in n else "large " if "large" in n else "") + key
            return key
    words = [w for w in n.split() if len(w) > 1]
    return " ".join(words[:2]) or "part"


def clean_region(stencil: np.ndarray, value: int, min_area: int) -> np.ndarray:
    """Binary mask of `value` without anti-aliasing debris."""
    m = (stencil == value).astype(np.uint8)
    if not m.any():
        return m
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels].astype(np.uint8)


def build_regions(stencil: np.ndarray, parts: list[Part], min_area_frac: float = 1e-4) -> dict[int, PartRegion]:
    h, w = stencil.shape
    min_area = max(50, int(min_area_frac * h * w))
    regions: dict[int, PartRegion] = {}
    for p in parts:
        raw = int((stencil == p.stencil).sum())
        m = clean_region(stencil, p.stencil, min_area)
        area = int(m.sum())
        r = PartRegion(part=p, mask=m if area else None, area=area, raw_pixels=raw, kind=part_kind(p.name))
        if area:
            r.bbox = cv2.boundingRect(m)
        regions[p.stencil] = r

    visible = [r for r in regions.values() if r.visible]
    if not visible:
        raise ValueError("No part is visible in the mask")
    root = max(visible, key=lambda r: r.area)
    root.is_root = True

    # Support surface = the most common non-background stencil value in a ring around the part.
    for r in visible:
        if r.is_root:
            continue
        k = max(7, int(0.35 * r.size)) | 1
        ring = (cv2.dilate(r.mask, np.ones((k, k), np.uint8)) > 0) & (r.mask == 0)
        vals, counts = np.unique(stencil[ring], return_counts=True)
        valid = (vals != 0) & (vals != r.part.stencil)
        r.support = int(vals[valid][np.argmax(counts[valid])]) if valid.any() else 0

    # Siblings: same kind and similar visible size (a bolt seen face-on and one seen edge-on look different).
    for r in visible:
        if r.is_root:
            continue
        r.siblings = [o.part.stencil for o in visible
                      if not o.is_root and o.kind == r.kind and 0.5 <= o.area / r.area <= 2.0]
    return regions
