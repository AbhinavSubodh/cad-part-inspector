# CAD vs Real: Part Presence Inspector

**VizExperts, AI Developer Intern assignment.**
Given a photo of a physical assembly, its CAD render, a part-ID mask and a part list, find out which CAD
parts are **present** and which are **missing** in the real assembly, and highlight both on the real
image and the CAD image.

- **Problem Statement 1:** working code in [`cad_inspect/`](cad_inspect). Results are below.
- **Problem Statement 2:** architecture for location and dimension checks in [`docs/architecture.md`](docs/architecture.md).

![Result](results/AI_sample_CAD__BG_00_TestImage_summary.png)
*Green = present in both real and CAD. Red = in the CAD but missing in the real image. Numbers match the list below the images.*

---

## Results on the provided data

All five real images in the shared folder: 64 part decisions, **100% correct, 6/6 missing parts found, 0 false alarms.**

| Real image | What was actually removed | Predicted missing | ✓ |
|---|---|---|---|
| `BG_00.png` | nothing | nothing | ✅ |
| `BG_00_TestImage.png` | top-right washer **and** bolt | `large_washer_1`, `hex nut … BRep_1.021` | ✅ |
| `BG_00_TestImage2.png` | top-right washer only (bolt still there) | `large_washer_1` | ✅ |
| `BG_00_TestImage3.png` | top-left bolt head (painted over, washer still there) | `hex nut … BRep_1.017` | ✅ |
| `TestCase2/BG_00.png` | two top bolts (holes visible) | `Bolts_M8_1`, `Bolts_M8_2` | ✅ |

The ground truth (`data/ground_truth.json`) was labelled by hand, by looking at each photo next to the CAD render.

**Stress tests on images the method was not tuned on** (`python robustness.py`):

| Test | Expected | Result |
|---|---|---|
| 3 of 4 bolts missing (most of the siblings gone) | 3 missing | ✅ 3 missing |
| Camera rotated 1.5°, scaled 0.97, shifted 60 px, 25% darker | 0 missing | ✅ 0 missing |
| Blurred + JPEG quality 40 | same 2 missing | ✅ same 2 missing |

| Washer + bolt removed | Bolts removed (holes left) | Close-up evidence for every missing part |
|---|---|---|
| ![](results/AI_sample_CAD__BG_00_TestImage_real_annotated.jpg) | ![](results/AI_sample_CAD__TestCase2__BG_00_real_annotated.jpg) | ![](results/AI_sample_CAD__BG_00_TestImage3_missing_parts_closeup.jpg) |

---

## How it works

```
 photo ─┐
        ├─► 1. clean mask ─► 2. register photo ─► 3. measure evidence ─► 4. compare with a ─► 5. draw + report
 CAD  ──┤      into parts       onto CAD view        per part               "present" reference
 mask ──┤
 json ──┘
```

**1. Turn the mask into parts** ([`parts.py`](cad_inspect/parts.py))
- The stencil value is read from whichever channel of the mask holds the JSON values (red in the sample data).
- The renderer leaves anti-aliasing debris: thin lines of "wrong" values along edges. Some JSON parts
  exist in the mask *only* as that debris, because they are hidden in this camera view. A morphological
  opening plus a minimum component area removes it.
- Parts with no real pixels are reported as **NOT_VISIBLE** ("can't be verified from this view")
  instead of being guessed. 18 of the 32 parts in the first dataset fall in this category (internal nuts, rear washers…).
- For each part we record what it **sits on** (bolt head → washer → box) and its **siblings**
  (same kind and size, e.g. 5 washers, 4 bolt heads), using its name and mask area.

**2. Register the photo onto the CAD view** ([`align.py`](cad_inspect/align.py))
The photo and the render look nothing alike in colour (grey paint vs teal material, bright zinc vs dark
steel), so we align on **edge structure**: ECC (enhanced correlation coefficient) homography on
gradient-magnitude images, coarse-to-fine, restricted to the object. Typical correlation goes 0.55 → 0.65.
A safety net rejects implausible warps. Each part then gets its own small offset search (step 3),
because real bolts never sit exactly where the CAD puts them.

**3. Measure evidence per part** ([`features.py`](cad_inspect/features.py)). Two colour-independent cues, both expressed relative to the noise level of the plain painted body:
- **Outline**: the image gradient *perpendicular* to the part's CAD outline, where it borders its
  support surface, searched over small offsets. We record its strength (SNR) and its **continuity** (the
  fraction of the outline that has a clear edge). A present washer gives a crisp, closed circle. A
  painted-over patch or a hole gives a weak or broken one.
- **Surface detail**: gradient energy inside the part. Bolt heads have facets, embossed letters and highlights; a missing one shows flat paint.
  A bolt head with a weak outline of its own (zinc on zinc) is measured at the offset of the washer it sits on, because they move together.

**4. Decide: compared with *what*?** ([`decide.py`](cad_inspect/decide.py))
A fixed threshold doesn't work, because a flat cover plate naturally has less detail than a bolt head.
Each part is compared with what a **present** part of the same kind looks like **in this photo**:
- With ≥ 3 siblings, the reference is the 90th percentile of the siblings. It stays valid even when
  most of them are missing (stress test 1).
- Otherwise the reference is **predicted from the CAD render** (CAD texture × photo/CAD gain). Because this
  reference is weaker, the part is only called missing when *every* cue agrees.
- If present parts of a kind show a clear outline (washers, bolts on a plate), the outline decides and surface
  detail can only veto. If they don't (bolt head on washer), surface detail decides.

Score ≥ 0.62 → PRESENT. Every decision comes with a score, a confidence and a plain-English reason, e.g.
*"surface detail is only 50% of what a present nut shows (5 'nut' siblings)."*

On the provided data, present parts score **≥ 0.66** and missing parts **≤ 0.52**. The threshold sits in that gap.

**5. Visualise and report** ([`visualize.py`](cad_inspect/visualize.py)): for each real image you get
- `*_summary.png`: real and CAD side by side, present = green, absent = red, numbered, with the lists below
- `*_real_annotated.jpg`, `*_cad_annotated.jpg`: full-resolution overlays (CAD contours are mapped back into the original photo)
- `*_missing_parts_closeup.jpg`: real vs CAD crop of every missing part, so a human can check the call in a second
- `*_report.json` / `.csv`: every part with status, score, confidence, reason, raw evidence and its local pixel offset

## Run it

```bash
pip install -r requirements.txt

# a whole folder (CAD render, mask and JSON found automatically; every real image is checked)
python inspect_parts.py --folder data/AI_sample_CAD --out results

# a single image with explicit files (also accepts the <id>_Real / _CAD / _Mask / _PartNamesToPixelMap naming)
python inspect_parts.py --real data/AI_sample_CAD/BG_00_TestImage.png --cad data/AI_sample_CAD/FG_00.png \
                        --mask data/AI_sample_CAD/Mask_00_00.bmp --json data/AI_sample_CAD/0000.json --out results

python evaluate.py      # scores all samples against data/ground_truth.json
python robustness.py    # stress tests
pytest -q               # smoke tests
```

Put the shared Drive folder in `data/AI_sample_CAD/`. Each image takes about 7 s on a laptop CPU (12 MP).
The only dependencies are OpenCV, NumPy and Matplotlib. There is also a walkthrough notebook: [`notebooks/demo.ipynb`](notebooks/demo.ipynb).

## Limitations

- **Calibrated on 5 images.** The cues are general, but the threshold (0.62) and the reference rules were
  chosen while looking at this data. The stress tests help, but a real deployment needs a labelled
  validation set. PS2 describes replacing the hand-made cues with a model trained on synthetic renders.
- **Assumes roughly the same viewpoint** as the CAD render (as in the assignment). Large viewpoint changes need the pose estimation stage from PS2.
- **Lowest-margin call:** the painted-over bolt head in `TestImage3` (score 0.50, threshold 0.62) is reported with *low* confidence. That is correct behaviour: it's the hardest case.
- **A part replaced by a different part** (e.g. a wrong-size washer) would show as present. That is a dimension check, covered in PS2.
- CAD part names are used as-is. In this CAD the front bolt heads are named "hex nut style 1 …".

## Repository layout

```
cad_inspect/        io.py · parts.py · align.py · features.py · decide.py · visualize.py · pipeline.py
inspect_parts.py    CLI
evaluate.py         accuracy on the provided samples
robustness.py       stress tests
tests/              pytest smoke tests
notebooks/demo.ipynb
docs/architecture.md (+ .png/.svg/.mmd)   ← Problem Statement 2
data/ground_truth.json                     (sample images go in data/AI_sample_CAD/)
results/            generated outputs (committed so they can be viewed without running anything)
```
