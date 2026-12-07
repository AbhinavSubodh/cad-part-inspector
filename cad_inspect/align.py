"""Registration of the real photo onto the CAD render.

The CAD render is made from (roughly) the same camera pose as the photo, but never exactly: the phone
position, lens distortion and assembly tolerances all shift things by tens of pixels.

Photo and render look nothing alike in colour (grey paint vs. teal material, bright zinc vs. dark metal),
so we register on *edge structure*, which both share: ECC (Enhanced Correlation Coefficient, Evangelidis &
Psarakis 2008) on normalised gradient-magnitude images, coarse-to-fine, restricted to the object region.
A homography is used because the object is viewed in perspective; ECC is robust to the large photometric
differences because it is invariant to affine changes of intensity.
Small residual per-part offsets are absorbed later by a local search in `features.py`.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Alignment:
    warp: np.ndarray          # 3x3 homography, maps CAD pixel coords -> photo pixel coords
    score_before: float       # ECC correlation with the identity transform
    score_after: float        # ECC correlation after alignment
    used: bool                # False if ECC failed / made things worse and we kept the identity


def _edge_image(img: np.ndarray, scale: float) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.5)
    mag = np.sqrt(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)))
    return (mag - mag.mean()) / (mag.std() + 1e-6)


def _roi(obj_mask: np.ndarray, shape) -> np.ndarray:
    m = cv2.dilate(obj_mask.astype(np.uint8), np.ones((41, 41), np.uint8))
    return cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)


def _warp(img, warp, shape):
    h, w = shape
    return cv2.warpPerspective(img, warp, (w, h), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REFLECT)


def _ecc_value(cad, real, warp, obj_mask, scale=0.25) -> float:
    a, b = _edge_image(cad, scale), _edge_image(_warp(real, warp, obj_mask.shape), scale)
    return float(cv2.computeECC(a, b, _roi(obj_mask, a.shape)))


def align_real_to_cad(real: np.ndarray, cad: np.ndarray, obj_mask: np.ndarray,
                      scales=(0.125, 0.25)) -> Alignment:
    identity = np.eye(3, dtype=np.float32)
    warp = identity.copy()
    try:
        for s in scales:
            S = np.diag([s, s, 1.0]).astype(np.float32)
            w_s = (S @ warp @ np.linalg.inv(S)).astype(np.float32)
            a, b = _edge_image(cad, s), _edge_image(real, s)
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
            _, w_s = cv2.findTransformECC(a, b, w_s, cv2.MOTION_HOMOGRAPHY, criteria, _roi(obj_mask, a.shape), 5)
            warp = (np.linalg.inv(S) @ w_s @ S).astype(np.float32)
    except cv2.error:
        warp = identity

    before = _ecc_value(cad, real, identity, obj_mask)
    after = _ecc_value(cad, real, warp, obj_mask)
    # Safety net: never accept a transform that is implausibly large or that lowers the match.
    h, w = obj_mask.shape
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    moved = np.abs(cv2.perspectiveTransform(corners, warp) - corners).max()
    if after <= before or moved > 0.15 * max(h, w):
        return Alignment(identity, before, before, False)
    return Alignment(warp, before, after, True)


def warp_real(real: np.ndarray, alignment: Alignment, shape) -> np.ndarray:
    return _warp(real, alignment.warp, shape)


def to_photo_coords(alignment: Alignment, pts: np.ndarray) -> np.ndarray:
    """Map CAD-frame points (N x 2) into the original photo frame (for drawing on the untouched photo)."""
    pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, alignment.warp).reshape(-1, 2)
