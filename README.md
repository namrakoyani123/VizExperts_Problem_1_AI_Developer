# CAD vs Real: Part Presence Detection (Problem Statement 1)

For every part listed in the JSON, the tool decides whether it is **present** or **absent** in the real photo. It then highlights the present parts (green) and the absent parts (red) on both the CAD image and the real image.

![result](output/case1_BG_00_TestImage_result.png)

## Run

```
pip install -r requirements.txt          (opencv-python, numpy)
python part_presence.py --real <real.png> --cad <cad.png> --mask <mask.bmp> --json <parts.json> --out output/name
run_all.bat                              (runs all provided test images)
```

Outputs for each run:
- `*_result.png`: 2×2 panel (CAD/Real × present/absent) plus a status table
- `*_overlay.png`: CAD and Real side by side
- `*_report.json`: per-part status, score and evidence values
- `output/console_log.txt`: console output for all runs

## Results on the provided data

| Real image | Ground truth (what was edited) | Detected ABSENT |
|---|---|---|
| `BG_00.png` | unmodified, all parts present | none |
| `BG_00_TestImage.png` | top-right bolt and washer painted out | `large_washer_1`, `hex nut …1.021` |
| `BG_00_TestImage2.png` | top-right bolt **moved** but still present | none (the move itself is a Problem 2 case) |
| `BG_00_TestImage3.png` | top-left bolt head scribbled over | `hex nut …1.017` |
| `TestCase2/BG_00.png` | two top bolts missing (the holes are visible) | `Bolts_M8_2`, `Bolts_M8_1` |

All 5 images are classified correctly. In the four case-1 images, the nut on the inner top-left wall is also reported as **EXTRA (not in CAD)**. It is in the photo but not in the CAD model or mask. JSON parts with fewer than about 500 px in the mask (for example nuts hidden behind the box) are reported as **NOT_VISIBLE_IN_CAD**. They are occluded in this view, so a single image cannot verify them.

## Method (classical CV, no training needed)

1. **Mask clean-up.** The stencil mask is anti-aliased, so pixels on part boundaries carry in-between stencil IDs. Each part's mask is morphologically opened, and only its sizeable connected components are kept.
2. **Registration.** The photo is taken from roughly the CAD camera pose. The largest part (the box) is matched first to find a global offset. Each part then gets a small local translation search. Matching uses oriented chamfer matching: CAD silhouette contour against Canny edges in the photo.
3. **Evidence for each part:**
   - **Structure.** The fraction of the CAD contour that lands on a photo edge with matching orientation. It is corrected for the edge density expected by chance in that neighbourhood, and compared with the best instance of the same part kind, which normalises for blur and resolution.
   - **Background.** When a part is missing, its footprint shows the surface behind it, which looks like the ring of pixels around it. The score is the fraction of footprint pixels whose colour differs from that ring.
   - **Peer consistency.** Instances of the same kind (all `hex nut`, all `large_washer`) should look alike. A strong colour outlier is penalised, for example a part that is covered, painted or replaced. The penalty is skipped if the part already looks different from its peers in the CAD render, such as a bolt seen from the side.
4. **Fusion.** `score = (0.65·structure + 0.35·background) · (1 − 0.8·peer_penalty)`. A part is PRESENT when `score ≥ 0.5`.
5. **Extra objects (in Real, not in CAD).** On the big painted surfaces (box walls, plates), away from every known part, the photo is compared with a smooth model of the surface colour. A compact blob with strong contrast there is reported as **EXTRA**: orange outline on the Real image, dashed orange box at the same spot on the CAD. On the sample data this finds the nut on the inner top-left wall of the box, which the CAD model and mask do not contain.

### Limitations
- The method assumes the photo is taken from roughly the CAD viewpoint, as in the sample data. For arbitrary viewpoints, see the pose-estimation stage in `ARCHITECTURE_PS2.md`.
- The thresholds were tuned on these 5 images only. A production system should calibrate them on a labelled set, or replace steps 3–4 with a learned patch classifier (see the architecture document).
