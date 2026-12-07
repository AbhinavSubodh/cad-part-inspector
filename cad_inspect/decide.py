"""Turns the measured evidence into PRESENT / ABSENT / NOT_VISIBLE with a score and a reason.

The key question is: compared with *what?* An absolute threshold doesn't work, because a flat cover
plate naturally has far less surface detail than a bolt head. So each part is compared with a reference
for what a *present* part of its kind looks like in this photo:

* Part has >= 3 siblings (same kind, similar size): the reference is the 75th percentile of the siblings'
  evidence. The siblings set the reference themselves, from this photo, under this lighting. It stays
  valid as long as at least a quarter of the siblings are present.
* Otherwise: the reference is predicted from the CAD render. The part's CAD texture is scaled by the
  photo/CAD gain, which is the median over all parts. A flat plate in CAD therefore expects a flat plate in
  the photo. The outline reference is a fixed "clearly visible edge" level.

Cues (each = min(1, evidence / reference)):
* If present parts of this kind show a clear outline against their support (washer on the box, bolt on a
  plate), the outline is the main cue: score = mean(outline strength, outline continuity). Surface detail
  can only veto: a flat painted patch has almost no detail and caps the score.
* If even present parts show no clear outline (a zinc bolt head on a zinc washer), the score is the
  surface-detail cue.
* With only the weaker CAD-predicted reference, the score is the max over cues. A part is called missing
  only when every cue says so, which trades a little sensitivity for fewer false alarms.
A part is PRESENT when score >= threshold (default 0.62).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import PartEvidence
from .parts import NOT_VISIBLE, PartRegion

PRESENT, ABSENT = "PRESENT", "ABSENT"
REF_PERCENTILE = 90   # "what a present part looks like" = near the best sibling; robust even if most are missing


@dataclass
class Decision:
    stencil: int
    name: str
    kind: str
    status: str
    score: float | None
    confidence: str
    reason: str
    ref_texture: float | None = None
    ref_boundary: float | None = None
    reference: str = ""


def _q75(xs):
    return float(np.percentile(xs, REF_PERCENTILE))


def decide(regions: dict[int, PartRegion], evidence: dict[int, PartEvidence],
           threshold: float = 0.62, min_siblings: int = 3, edge_ref: float = 12.0,
           min_informative_edge: float = 6.0, alignment_ok: bool = True) -> list[Decision]:
    # photo/CAD texture gain, robust to a minority of missing parts
    ratios = [e.texture / e.cad_texture for e in evidence.values() if e.cad_texture > 0.5]
    gain = float(np.median(ratios)) if ratios else 1.0

    out: list[Decision] = []
    for v, r in sorted(regions.items()):
        p = r.part
        if not r.visible:
            why = "no pixels in the CAD mask" if r.raw_pixels == 0 else \
                f"only {r.raw_pixels} px of anti-aliasing noise in the CAD mask"
            out.append(Decision(v, p.name, r.kind, NOT_VISIBLE, None, "-",
                                f"Hidden in this camera view ({why}); cannot be verified from this photo."))
            continue
        if r.is_root:
            st = PRESENT if alignment_ok else ABSENT
            out.append(Decision(v, p.name, r.kind, st, None, "high" if alignment_ok else "low",
                                "Main body of the assembly; the photo registered onto its CAD outline."
                                if alignment_ok else "Main body could not be registered to the CAD view."))
            continue

        e = evidence[v]
        sib = [s for s in r.siblings if s in evidence]
        if len(sib) >= min_siblings:
            ref_t = _q75([evidence[s].texture for s in sib])
            ref_b = _q75([evidence[s].boundary for s in sib])
            ref_c = _q75([evidence[s].boundary_cov for s in sib])
            reference = f"{len(sib)} '{r.kind}' siblings"
        else:
            ref_t = max(gain * e.cad_texture, 1.0)
            ref_b, ref_c = edge_ref, 0.9
            reference = "CAD-predicted"

        e_tex = min(1.0, e.texture / max(ref_t, 1e-6))
        if ref_b >= min_informative_edge:
            # The part normally shows a clear outline against what it sits on (washer on the box, bolt on a
            # plate). The outline is the most reliable cue: its strength and how continuous it is all round.
            cues = {"outline strength": min(1.0, e.boundary / ref_b),
                    "outline continuity": min(1.0, e.boundary_cov / max(ref_c, 1e-6))}
            # surface detail only vetoes: a flat painted patch has almost none
            if e_tex < 0.3:
                cues["surface detail"] = e_tex
        else:
            # No visible outline even when present (zinc bolt head on a zinc washer): judge by surface detail.
            cues = {"surface detail": e_tex}

        if len(sib) >= min_siblings:
            score = float(min(np.mean([c for k, c in cues.items() if k != "surface detail"] or [1.0]),
                              cues.get("surface detail", 1.0)))
        else:
            # Weaker CAD-predicted reference: call ABSENT only if every available cue is weak.
            cues["surface detail"] = e_tex
            score = float(max(cues.values()))
        status = PRESENT if score >= threshold else ABSENT
        margin = abs(score - threshold)
        confidence = "high" if margin >= 0.2 else "medium" if margin >= 0.08 else "low"

        weakest = min(cues, key=cues.get)
        if status == ABSENT:
            reason = f"{weakest} is only {cues[weakest]:.0%} of what a present {r.kind} shows ({reference})."
        else:
            reason = "matches a present " + r.kind + f" ({', '.join(f'{k} {c:.0%}' for k, c in cues.items())}; {reference})."
        out.append(Decision(v, p.name, r.kind, status, round(score, 3), confidence, reason,
                            round(ref_t, 2), round(ref_b, 2), reference))
    return out
