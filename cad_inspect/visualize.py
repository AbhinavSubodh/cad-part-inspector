"""Drawing of results: parts present (green) and absent (red) on both the real photo and the CAD render,
plus a one-page summary figure and close-up evidence crops for every missing part."""
from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .align import Alignment, to_photo_coords  # noqa: E402
from .decide import ABSENT, PRESENT, Decision  # noqa: E402
from .parts import NOT_VISIBLE, PartRegion  # noqa: E402

GREEN = (60, 200, 60)
RED = (40, 40, 235)
COLORS = {PRESENT: GREEN, ABSENT: RED}


def _contours(mask: np.ndarray):
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cs


def _draw_parts(img, regions, decisions, transform=None, offsets=None, root_outline=True):
    """Fill + outline every visible part with its status colour. `transform` maps CAD coords to image coords."""
    out = img.copy()
    overlay = img.copy()
    t = max(2, img.shape[1] // 700)
    order = sorted(decisions, key=lambda d: (d.status == ABSENT, regions[d.stencil].area * -1))
    drawn = []
    for d in order:
        r = regions[d.stencil]
        if not r.visible or d.status == NOT_VISIBLE:
            continue
        if r.is_root:
            if root_outline:
                cs = _contours(r.mask)
                cs = [_map(c, transform, (0, 0)) for c in cs]
                cv2.drawContours(out, cs, -1, (255, 200, 0), t)
            continue
        off = offsets.get(d.stencil, (0, 0)) if offsets else (0, 0)
        cs = [_map(c, transform, off) for c in _contours(r.mask)]
        col = COLORS[d.status]
        if r.area < 0.02 * r.mask.size:           # fill small parts; big plates only get an outline
            cv2.drawContours(overlay, cs, -1, col, -1)
        drawn.append((cs, col, d.status == ABSENT))
    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)
    for cs, col, absent in drawn:
        cv2.drawContours(out, cs, -1, col, t * (2 if absent else 1))
    return out


def _map(contour, transform, off):
    pts = contour.reshape(-1, 2).astype(np.float32) + np.float32(off)
    if transform is not None:
        pts = to_photo_coords(transform, pts)
    return np.round(pts).astype(np.int32).reshape(-1, 1, 2)


def _anchor(mask: np.ndarray):
    """Point deepest inside the part (pole of inaccessibility): lands on the ring of a washer, not its hole."""
    x, y, w, h = cv2.boundingRect(mask)
    sub = np.pad(mask[y:y + h, x:x + w], 1)
    dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
    yy, xx = np.unravel_index(np.argmax(dist), dist.shape)
    return x + xx - 1, y + yy - 1


def _label(img, regions, decisions, numbers, transform=None, offsets=None):
    s = img.shape[1] / 1600
    fs, th = 0.9 * s, max(1, int(2 * s))
    placed = []
    # big parts first so small ones get nudged, absent parts last so they are drawn on top
    order = sorted([d for d in decisions if d.stencil in numbers],
                   key=lambda d: (d.status == ABSENT, -regions[d.stencil].area))
    for d in order:
        r = regions[d.stencil]
        off = offsets.get(d.stencil, (0, 0)) if offsets else (0, 0)
        ax, ay = _anchor(r.mask)
        c = np.float32([[ax + off[0], ay + off[1]]])
        if transform is not None:
            c = to_photo_coords(transform, c)
        ax, ay = int(c[0, 0]), int(c[0, 1])
        txt = str(numbers[d.stencil])
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        rad = int(max(tw, tht) * 0.85) + 4
        cx, cy = ax, ay
        for k in range(1, 40):           # spiral outwards until the badge does not overlap another one
            if all(np.hypot(cx - px, cy - py) > rad + pr + 2 for px, py, pr in placed):
                break
            ang = k * 0.9
            cx, cy = int(ax + np.cos(ang) * rad * (1 + k * 0.35)), int(ay - abs(np.sin(ang)) * rad * (1 + k * 0.35))
        if (cx, cy) != (ax, ay):
            cv2.line(img, (ax, ay), (cx, cy), COLORS[d.status], max(1, th))
            cv2.circle(img, (ax, ay), max(2, th + 1), COLORS[d.status], -1)
        placed.append((cx, cy, rad))
        cv2.circle(img, (cx, cy), rad, (255, 255, 255), -1)
        cv2.circle(img, (cx, cy), rad, COLORS[d.status], max(2, th))
        cv2.putText(img, txt, (cx - tw // 2, cy + tht // 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), th, cv2.LINE_AA)


def short_name(name: str, n: int = 30) -> str:
    """Keep the distinguishing tail: 'hex nut style 1 gradeab_iso-7_BRep_1.021' -> 'hex nut style 1 ...BRep_1.021'."""
    if len(name) <= n:
        return name
    tail = name[-11:]
    return name[: n - len(tail) - 3].rstrip() + "..." + tail


def annotate(real_photo, cad, regions: dict[int, PartRegion], decisions: list[Decision],
             alignment: Alignment, offsets: dict):
    visible = [d for d in decisions if d.status != NOT_VISIBLE and not regions[d.stencil].is_root]
    numbers = {d.stencil: i + 1 for i, d in enumerate(sorted(visible, key=lambda d: d.stencil))}
    real_vis = _draw_parts(real_photo, regions, decisions, transform=alignment, offsets=offsets)
    cad_vis = _draw_parts(cad, regions, decisions)
    _label(real_vis, regions, decisions, numbers, transform=alignment, offsets=offsets)
    _label(cad_vis, regions, decisions, numbers)
    return real_vis, cad_vis, numbers


def summary_figure(real_vis, cad_vis, decisions, numbers, title, path):
    absent = [d for d in decisions if d.status == ABSENT]
    present = [d for d in decisions if d.status == PRESENT]
    hidden = [d for d in decisions if d.status == NOT_VISIBLE]

    ih, iw = real_vis.shape[:2]
    top = 9.0 * ih / iw
    fig = plt.figure(figsize=(18, top + 4.2), dpi=110)
    gs = fig.add_gridspec(2, 2, height_ratios=[top, 4.0], hspace=0.06, wspace=0.03,
                          left=0.01, right=0.99, top=1 - 0.95 / (top + 4.2), bottom=0.01)
    for i, (img, t) in enumerate([(real_vis, "Real image"), (cad_vis, "CAD render")]):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(t, fontsize=14, fontweight="bold")
        ax.axis("off")

    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    verdict = "ALL VISIBLE PARTS PRESENT" if not absent else f"{len(absent)} PART(S) MISSING"
    ax.text(0.0, 1.0, verdict, fontsize=16, fontweight="bold",
            color="#c62828" if absent else "#2e7d32", va="top", transform=ax.transAxes)

    def col(x, header, items, color):
        ax.text(x, 0.82, header, fontsize=11.5, fontweight="bold", color=color, va="top", transform=ax.transAxes)
        for k, line in enumerate(items[:14]):
            ax.text(x, 0.70 - k * 0.047, line, fontsize=9.6, va="top", family="monospace", transform=ax.transAxes)
        if len(items) > 14:
            ax.text(x, 0.70 - 14 * 0.047, f"... +{len(items) - 14} more (see report)", fontsize=9, va="top",
                    transform=ax.transAxes)

    def fmt(d):
        n = numbers.get(d.stencil)
        name = short_name(d.name)
        sc = f"{d.score:.2f}" if d.score is not None else "  - "
        return f"{n if n else '-':>2} {name:<30} {sc}"

    col(0.00, f"ABSENT in real image ({len(absent)})", [fmt(d) for d in absent] or ["none"], "#c62828")
    col(0.355, f"PRESENT in real + CAD ({len(present)})", [fmt(d) for d in present], "#2e7d32")
    col(0.71, f"Not visible in this CAD view ({len(hidden)})",
        [short_name(d.name, 36) for d in hidden] or ["none"], "#616161")
    fig.suptitle(title, fontsize=15, fontweight='bold', y=1 - 0.15 / (top + 4.2))
    fig.savefig(path)
    plt.close(fig)


def evidence_crops(real_aligned, cad, regions, decisions, offsets, path):
    """Close-ups (aligned photo vs CAD) of every absent part, so a reviewer can check the call at a glance."""
    absent = [d for d in decisions if d.status == ABSENT]
    if not absent:
        return None
    tiles = []
    for d in absent:
        r = regions[d.stencil]
        x, y, w, h = r.bbox
        off = offsets.get(d.stencil, (0, 0))
        mg = int(0.35 * max(w, h)) + 10
        H, W = cad.shape[:2]
        x0, y0, x1, y1 = max(0, x - mg), max(0, y - mg), min(W, x + w + mg), min(H, y + h + mg)
        pair = []
        for img, shift in ((real_aligned, off), (cad, (0, 0))):
            c = img[y0:y1, x0:x1].copy()
            cs = [cc + np.int32(shift) for cc in _contours(r.mask[y0:y1, x0:x1])]
            cv2.drawContours(c, cs, -1, RED, max(2, c.shape[1] // 150))
            pair.append(cv2.resize(c, (320, int(320 * c.shape[0] / c.shape[1]))))
        tile = np.hstack([pair[0], np.full((pair[0].shape[0], 6, 3), 255, np.uint8), pair[1]])
        bar = np.full((34, tile.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"MISSING: {d.name[:40]}", (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2, cv2.LINE_AA)
        tiles.append(np.vstack([bar, tile]))
    width = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 8, 0, width - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
             for t in tiles]
    cv2.imwrite(path, np.vstack(tiles))
    return path
