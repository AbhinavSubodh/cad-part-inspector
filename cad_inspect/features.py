"""Per-part evidence measured in the (aligned) real photo.

Two complementary, colour-independent cues are used, because the photo and the CAD render have completely
different colours and materials:

1. Surface detail ("texture"): mean gradient energy inside the part, divided by the noise level of the plain
   painted body. A bolt head, nut or washer has facets, embossed letters, specular highlights and edges.
   When it is missing you see a flat painted surface (or a hole), so this drops sharply.

2. Outline evidence ("boundary SNR"): along the part's CAD outline we measure the image gradient
   perpendicular to the outline, again relative to the body noise. A present washer produces a crisp
   circular edge exactly where the CAD says it should be. The outline is searched over a small window of
   offsets to absorb the residual misalignment left after global registration.

Both are ratios to the scene's own noise level, so they do not depend on exposure or camera.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .parts import PartRegion


@dataclass
class PartEvidence:
    texture: float = 0.0        # surface detail in the photo (x body noise)
    boundary: float = 0.0       # median outline gradient SNR in the photo
    boundary_cov: float = 0.0   # fraction of the outline with a clear edge
    cad_texture: float = 0.0    # same texture measure on the CAD render (used when a part has no siblings)
    cad_boundary: float = 0.0
    offset: tuple = (0, 0)      # local (dx, dy) that best matched the outline, in CAD-frame pixels


def gradient_magnitude(gray: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    g = cv2.GaussianBlur(gray, (0, 0), sigma)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def body_noise(grad: np.ndarray, root_mask: np.ndarray) -> float:
    inner = cv2.erode(root_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    vals = grad[inner] if inner.sum() > 100 else grad
    return max(float(np.median(vals)), 0.5)


def texture_score(grad: np.ndarray, region: PartRegion, noise: float, offset=(0, 0)) -> float:
    e = max(3, int(0.08 * region.size)) | 1          # stay away from the outline (alignment slack)
    m = region.mask
    if offset != (0, 0):
        m = cv2.warpAffine(m, np.float32([[1, 0, offset[0]], [0, 1, offset[1]]]), m.shape[::-1],
                           flags=cv2.INTER_NEAREST)
    inner = cv2.erode(m, np.ones((e, e), np.uint8)) > 0
    if inner.sum() < 50:
        inner = m > 0
    return float(grad[inner].mean() / noise)


def boundary_score(gray: np.ndarray, stencil: np.ndarray, region: PartRegion,
                   shift_frac: float = 0.12, band: int = 3, edge_snr: float = 4.0, min_shift: int = 8):
    """Gradient SNR along the part's outline where it borders its support surface.
    Returns (median SNR, coverage, (dx, dy)); (0, 0, (0, 0)) if the outline is too short to measure."""
    h, w = stencil.shape
    x, y, bw, bh = region.bbox
    r = region.size
    mg = int(0.5 * r) + 20
    x0, y0, x1, y1 = max(0, x - mg), max(0, y - mg), min(w, x + bw + mg), min(h, y + bh + mg)

    m = region.mask[y0:y1, x0:x1].astype(np.float32)
    sup = (stencil[y0:y1, x0:x1] == region.support)
    g = cv2.GaussianBlur(gray[y0:y1, x0:x1], (0, 0), 1.5)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)

    # outline normals from the smoothed mask
    ms = cv2.GaussianBlur(m, (0, 0), 2)
    nx, ny = cv2.Sobel(ms, cv2.CV_32F, 1, 0), cv2.Sobel(ms, cv2.CV_32F, 0, 1)
    nn = np.hypot(nx, ny) + 1e-6
    nx, ny = nx / nn, ny / nn

    edge = (m > 0) & (cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    edge &= cv2.dilate(sup.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ys, xs = np.nonzero(edge)
    if len(xs) < 20:
        return 0.0, 0.0, (0, 0)

    far = sup & (cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
    gm = np.hypot(gx, gy)
    noise = max(float(np.median(gm[far])) if far.sum() > 50 else float(np.median(gm)), 1.0)

    hc, wc = g.shape
    nxs, nys = nx[ys, xs], ny[ys, xs]
    s = max(int(shift_frac * r), min_shift if shift_frac > 0 else 0)
    step = max(1, s // 5)
    best = (-1.0, 0.0, (0, 0))
    for dy in range(-s, s + 1, step):
        for dx in range(-s, s + 1, step):
            resp = np.zeros(len(xs), np.float32)
            for t in range(-band, band + 1):        # allow the edge to sit a few px off the outline
                X = np.clip(np.round(xs + dx + t * nxs).astype(int), 0, wc - 1)
                Y = np.clip(np.round(ys + dy + t * nys).astype(int), 0, hc - 1)
                resp = np.maximum(resp, np.abs(gx[Y, X] * nxs + gy[Y, X] * nys))
            snr = resp / noise
            cov = float((snr > edge_snr).mean())
            if cov > best[0]:
                best = (cov, float(np.median(snr)), (dx, dy))
    cov, med, off = best
    return med, cov, off


def measure(real_aligned: np.ndarray, cad: np.ndarray, stencil: np.ndarray,
            regions: dict[int, PartRegion]) -> dict[int, PartEvidence]:
    root = next(r for r in regions.values() if r.is_root)
    out: dict[int, PartEvidence] = {}
    imgs = {}
    for key, img in (("real", real_aligned), ("cad", cad)):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        grad = gradient_magnitude(gray)
        imgs[key] = (gray, grad, body_noise(grad, root.mask))

    gray, grad, noise = imgs["real"]
    cgray, cgrad, cnoise = imgs["cad"]
    # pass 1: outline evidence + local offset of every part
    for v, r in regions.items():
        if not r.visible or r.is_root:
            continue
        ev = PartEvidence()
        ev.boundary, ev.boundary_cov, ev.offset = boundary_score(gray, stencil, r)
        ev.cad_boundary = boundary_score(cgray, stencil, r, shift_frac=0.0)[0]
        out[v] = ev
    # pass 2: surface detail, measured where the part really is. A part with a weak outline of its own
    # (e.g. bolt head on a washer) inherits the offset of the part it sits on: they move together.
    for v, ev in out.items():
        r = regions[v]
        off = ev.offset if ev.boundary_cov >= 0.5 else (0, 0)
        sup = out.get(r.support)
        if ev.boundary_cov < 0.5 and sup is not None and sup.boundary_cov >= 0.5:
            off = sup.offset
        ev.offset = off
        ev.texture = texture_score(grad, r, noise, off)
        ev.cad_texture = texture_score(cgrad, r, cnoise)
    return out
