"""End-to-end: load -> clean parts -> register -> measure -> decide -> visualise -> report."""
from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict

import cv2

from .align import align_real_to_cad, warp_real
from .decide import ABSENT, PRESENT, decide
from .features import measure
from .io import load_sample
from .parts import NOT_VISIBLE, build_regions
from .visualize import annotate, evidence_crops, summary_figure


def inspect(real: str, cad: str, mask: str, parts_json: str, out_dir: str, name: str | None = None,
            threshold: float = 0.62, save_full_res: bool = True, verbose: bool = True) -> dict:
    t0 = time.time()
    name = name or os.path.splitext(os.path.basename(real))[0]
    os.makedirs(out_dir, exist_ok=True)

    s = load_sample(real, cad, mask, parts_json)
    regions = build_regions(s.stencil, s.parts)
    alignment = align_real_to_cad(s.real, s.cad, s.stencil > 0)
    real_aligned = warp_real(s.real, alignment, s.stencil.shape)
    evidence = measure(real_aligned, s.cad, s.stencil, regions)
    decisions = decide(regions, evidence, threshold=threshold, alignment_ok=alignment.score_after > 0.3)
    offsets = {k: e.offset for k, e in evidence.items()}

    real_vis, cad_vis, numbers = annotate(s.real, s.cad, regions, decisions, alignment, offsets)
    files = {}
    if save_full_res:
        files["real_annotated"] = os.path.join(out_dir, f"{name}_real_annotated.jpg")
        files["cad_annotated"] = os.path.join(out_dir, f"{name}_cad_annotated.jpg")
        cv2.imwrite(files["real_annotated"], real_vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(files["cad_annotated"], cad_vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    files["summary"] = os.path.join(out_dir, f"{name}_summary.png")
    summary_figure(real_vis, cad_vis, decisions, numbers, f"Part presence check: {name}", files["summary"])
    crops = evidence_crops(real_aligned, s.cad, regions, decisions, offsets,
                           os.path.join(out_dir, f"{name}_missing_parts_closeup.jpg"))
    if crops:
        files["missing_closeup"] = crops

    rows = []
    for d in decisions:
        e = evidence.get(d.stencil)
        row = asdict(d)
        row["label_no"] = numbers.get(d.stencil)
        row["visible_px"] = regions[d.stencil].area
        if e:
            row.update(texture=round(e.texture, 2), outline_snr=round(e.boundary, 2),
                       outline_coverage=round(e.boundary_cov, 2), local_offset_px=list(e.offset))
        rows.append(row)

    report = dict(
        sample=name, inputs=s.paths,
        registration=dict(used=alignment.used, ecc_before=round(alignment.score_before, 3),
                          ecc_after=round(alignment.score_after, 3),
                          homography_cad_to_photo=[[round(float(x), 6) for x in r] for r in alignment.warp]),
        counts={k: sum(d.status == k for d in decisions) for k in (PRESENT, ABSENT, NOT_VISIBLE)},
        absent=[d.name for d in decisions if d.status == ABSENT],
        parts=rows, files=files, runtime_s=round(time.time() - t0, 1), threshold=threshold)

    with open(os.path.join(out_dir, f"{name}_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(out_dir, f"{name}_report.csv"), "w", newline="", encoding="utf-8") as f:
        cols = ["label_no", "stencil", "name", "kind", "status", "score", "confidence", "reason",
                "visible_px", "texture", "outline_snr", "outline_coverage", "reference"]
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)

    if verbose:
        c = report["counts"]
        print(f"[{name}] present={c[PRESENT]} absent={c[ABSENT]} not_visible={c[NOT_VISIBLE]} "
              f"(registration ECC {alignment.score_before:.2f} -> {alignment.score_after:.2f}, {report['runtime_s']}s)")
        for d in decisions:
            if d.status == ABSENT:
                print(f"    MISSING  {d.name:<45} score={d.score:.2f}  {d.reason}")
    return report
