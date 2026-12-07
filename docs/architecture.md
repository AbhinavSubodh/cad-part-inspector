# Problem Statement 2: checking position and dimensions, not just presence

**Goal:** for every part in the CAD assembly, answer three questions from images of the physical assembly:

1. Is it there? (solved in PS1)
2. Is it in the right place, within tolerance (for example ±1 mm, ±2°)?
3. Does it have the right size (washer Ø, hex across-flats, plate length)?

![Architecture](architecture.png)

## Why PS1 alone is not enough

PS1 works in **pixels**. A part that sits 15 px from its CAD position could be:

- 1 mm out of place,
- correctly placed but slightly closer to the camera, or
- correctly placed with the photo taken from a slightly different angle.

A single uncalibrated photo can't tell these apart. Position and size are **metric** quantities, so the
architecture is built around one idea: **estimate the camera ↔ assembly geometry in millimetres first, then
measure each part relative to the CAD rendered from exactly that geometry.**

## The pipeline

| # | Stage | What it does | How (proposed) | Output |
|---|---|---|---|---|
| 0 | **Capture** | Fixed, calibrated camera (intrinsics + lens distortion from a checkerboard). Optional: an RGB-D or stereo camera, a second view, or ArUco markers on the fixture. | OpenCV calibration, rigid fixture | K, distortion, (depth) |
| 1 | **Assembly pose** | Find the 6-DoF pose of the whole assembly relative to the camera. | 2-D keypoints (learned, or CAD corners) + PnP/RANSAC, or render-and-compare (MegaPose / FoundationPose-style). Refine on edges with the same ECC alignment PS1 already uses, extended from a homography to a full pose. | R, t (mm), fit residual |
| 2 | **Render** | Render the CAD at that pose. | Same renderer that produced the sample masks (Unreal/Unity/Blender). | Part-ID mask (like `Mask_00_00.bmp`), **depth map**, normals, per-part visibility |
| 3a | **Presence** | Is the part there? | v1: the PS1 module. v2: an instance-segmentation model (YOLOv8-seg / Mask R-CNN, or SAM prompted with the rendered boxes) trained on synthetic renders. | present / absent + confidence |
| 3b | **Location** | How far is the part from its nominal pose? | Per-part local refinement: align the rendered part (edges/silhouette) to the photo in a small window. That gives a 2-D offset, which becomes a 3-D offset in mm using the rendered depth: Δx ≈ Δu · Z / f. Rotation-sensitive parts (brackets, plates) get a full 6-DoF refinement. Symmetric parts (bolts, washers) only use translation. | Δx, Δy, Δz (mm), Δθ (°) |
| 3c | **Dimensions** | Is the part the right size? | Sub-pixel edge fitting on the part's expected features: circle fit for washers and holes, hexagon fit for nuts and bolt heads, lines for plate edges. Convert px → mm using the depth at the part (or RGB-D points directly). | measured vs nominal dims (mm) |
| 4 | **Decide** | Compare with the tolerances from the CAD (GD&T). Propagate uncertainty from calibration, pose and edge fit so that each verdict carries a confidence. | Rules + uncertainty budget | PASS / FAIL / REVIEW per part |
| 5 | **Report** | Overlay like PS1's (green / red / amber), JSON for MES/QMS, image archive. | FastAPI service, ONNX/TensorRT on the line PC | per-assembly report |

## Key design decisions

**Render-and-compare as the backbone.** The CAD is the ground truth, so we render what the camera
*should* see and compare. This gives part masks, depth and visibility for any new product with no
retraining, exactly like the masks in the sample data.

**Synthetic data for the learned parts.** Real labelled defects are rare. Generate thousands of training
images from the CAD with randomised lighting, materials, background and *deliberately missing or shifted
parts* (BlenderProc / Unreal). Then fine-tune on a few dozen real photos. This plays to VizExperts' 3D and
simulation strengths.

**Depth where accuracy matters.** At 0.5 m with a 12 MP phone camera, one pixel is about 0.1–0.15 mm. With
sub-pixel edge fitting, ±0.5 mm is realistic in-plane. Out-of-plane (Z) errors are hard to see in one RGB
image. If Z tolerances matter, add a depth sensor or a second camera rather than relying on a learned model.

**Every verdict carries an uncertainty.** "Out of tolerance by 0.2 mm ± 0.4 mm" should go to human
review, not FAIL. Reviewed cases feed back into the training set (active learning).

**Visibility-aware.** Occluded parts are reported as *not verifiable from this view* (PS1 already does
this) and the system can request a second view.

## How it grows from the PS1 code

| PS1 already has | Extends to |
|---|---|
| ECC registration of photo → CAD (homography) | full 6-DoF pose with calibrated intrinsics |
| per-part local offset search (`local_offset_px` in every report) | Δx/Δy in mm via rendered depth: this is the location check |
| outline-edge evidence along CAD contours | sub-pixel circle / hex / line fits: the dimension check |
| sibling + CAD-predicted references | learned per-part classifiers trained on synthetic renders |
| PRESENT / ABSENT / NOT_VISIBLE + confidence | PASS / FAIL / REVIEW with an uncertainty budget |

## Rollout plan

1. **Week 1–2.** Calibrated fixed camera, PnP pose from fiducials, in-plane location check for fasteners using PS1 offsets + depth.
2. **Week 3–4.** Dimension check (circle/hex fitting) and a tolerance table from CAD metadata. Measure repeatability (gauge R&R) on known-good assemblies.
3. **Month 2.** Synthetic data pipeline + segmentation model to replace the hand-tuned presence cues. Render-and-compare pose without fiducials.
4. **Month 3.** RGB-D / multi-view for Z tolerances, MES integration, active-learning loop.
