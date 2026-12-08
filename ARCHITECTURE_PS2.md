# Problem Statement 2: High-Level Architecture
### Verifying that present parts are at the correct location and have the correct dimensions

Problem 1 answers *"is the part there?"*. Problem 2 asks whether the part is **where the CAD says it should be** and **the size the CAD says it should be**. That needs measurements in metric units, not only image evidence. The design keeps the CAD model as the single source of truth and turns the photo into measurements that can be compared with it.

```
 ┌────────────┐   ┌────────────────────────┐   ┌───────────────────────────┐
 │  Inputs    │   │ 1. Calibration & Pose  │   │ 2. Part Localisation       │
 │ real image ├──►│ camera intrinsics K    ├──►│ (per part, CAD-guided ROI) │
 │ CAD model  │   │ 6-DoF pose of assembly │   │ instance segmentation +    │
 │ (STEP/OBJ) │   │ (2D-3D features / PnP, │   │ keypoints (bolt centre,    │
 │ part list  │   │  or render-and-compare)│   │ hole centre, plate corners)│
 │ tolerances │   └───────────┬────────────┘   └─────────────┬─────────────┘
 └────────────┘               │ render CAD at pose:           │ measured 2D features
                              │ expected mask/edges/depth     │
                              ▼                               ▼
                 ┌─────────────────────────────────────────────────────────┐
                 │ 3. Measurement (2D → 3D)                                │
                 │ back-project the features onto the known CAD surface     │
                 │ plane (ray-plane intersection) or use a depth/stereo     │
                 │ camera → part position (mm), orientation, dimensions     │
                 └───────────────────────────┬─────────────────────────────┘
                                             ▼
                 ┌─────────────────────────────────────────────────────────┐
                 │ 4. Comparison against CAD + tolerances                   │
                 │ Δposition, Δangle, Δsize, IoU(expected, measured)        │
                 │ → PASS / MISPLACED / WRONG_SIZE / ABSENT, with confidence│
                 └───────────────────────────┬─────────────────────────────┘
                                             ▼
                 ┌─────────────────────────────────────────────────────────┐
                 │ 5. Reporting: overlay (expected vs measured outlines,    │
                 │ offset arrows), per-part table, JSON for MES/QA systems │
                 └─────────────────────────────────────────────────────────┘
```

## 1. Calibration and pose estimation (registration)
- **Intrinsics.** Calibrate the camera once with a checkerboard or ChArUco board. This gives the focal length, principal point and lens distortion. Measuring in millimetres requires it.
- **Assembly pose (6-DoF).** Estimate the pose of the *reference part* (the box or base plate) relative to the camera. Options, from simplest to most robust:
  - fiducial markers (ArUco) on the fixture;
  - 2D–3D correspondences from CAD edges and corners, solved with PnP + RANSAC;
  - **render-and-compare** refinement: render the CAD model at the current pose and minimise the edge/silhouette distance to the photo. This is the 3D version of the chamfer matching already used in Problem 1.
- The pose must come **only from the reference part**, so that a misplaced bolt cannot pull the registration toward itself.
- Once the pose is known, render the CAD model to get, for every part, the *expected* mask, edges, depth and key points (bolt axis, hole centres). This replaces the fixed pre-rendered mask used in Problem 1, so any camera viewpoint works.

## 2. Part localisation (measured, not assumed)
- Search for each part in a ROI around its expected location, enlarged by the maximum plausible offset.
- **Detector and segmenter.** Use instance segmentation (Mask R-CNN, YOLO-seg, or SAM prompted with the expected box), plus a keypoint head for each part class: bolt-head centre and hex corners, washer ellipse, plate corners, hole centres.
- **Training data.** Synthetic renders of the CAD model, with domain randomisation over materials, lighting and backgrounds, plus a small set of labelled real photos. The CAD model provides labels for free.
- Classical fallbacks, which need no training: ellipse or hex fitting on edges (washers, bolt heads), Hough circles (holes), line fitting (plate edges).

## 3. Measurement: 2D to 3D
- Most fasteners and plates lie on a **known CAD surface**. Intersect the camera rays through the measured keypoints with that surface (the pose is known), which gives 3D positions in millimetres in the CAD coordinate frame.
- For parts not lying on a known surface, or for depth-dependent dimensions, add a depth sensor (structured light or ToF) or a second calibrated camera (stereo/triangulation). Multiple views also remove occlusions ("NOT_VISIBLE_IN_CAD" parts in Problem 1).
- Dimensions are taken from the fitted primitives: hex across-flats for M8 vs M10 bolts, washer outer diameter, plate width and height, hole pitch.

## 4. Comparison with the CAD and decision
For each part *p*, with tolerances from the CAD/PMI or a configuration file:

| Check | Metric | Example rule |
|---|---|---|
| Location | ‖x_measured − x_CAD‖ (mm) on the mounting surface | ≤ 1.5 mm → OK |
| Orientation | angle between measured and CAD axes/edges | ≤ 3° |
| Dimension | measured / CAD size (diameter, across-flats, length) | within ±5 % (also tells M8 from M10) |
| Shape overlap | IoU of the projected CAD mask and the measured mask | ≥ 0.7 |
| Relational | distances between parts (hole pitch, bolt pattern) | independent of global pose error |

- Statuses: `OK`, `MISPLACED` (with an offset vector), `WRONG_SIZE` / `WRONG_PART`, `ABSENT`, `UNVERIFIABLE` (occluded or low confidence).
- Report each measurement with its **uncertainty**, propagated from the pose covariance, the pixel size at that depth and the keypoint error. Raise a defect only when the deviation is larger than the tolerance plus the measurement uncertainty, which keeps false alarms down.
- `BG_00_TestImage2.png` is a concrete example: the top-right bolt is present but shifted. Problem 1 correctly reports it as present. The Problem 2 pipeline would measure its centre about 4–6 mm from the CAD hole position and report MISPLACED.

## 5. Output and integration
- Visual report: the expected outline (CAD, dashed) and the measured outline (solid) for each part, with an offset arrow and a value in mm. Colour codes: OK, misplaced, wrong size, absent.
- Machine-readable JSON/CSV for MES, QA dashboards or traceability, together with the image, pose and software version.
- A human-in-the-loop review queue for low-confidence results. The reviewed images feed back into training data.

## Component and technology summary
| Stage | Suggested technology |
|---|---|
| Calibration | OpenCV `calibrateCamera` with ChArUco |
| Pose | ArUco / PnP-RANSAC, render-and-compare refinement (OpenGL/pyrender, or a learned refiner such as FoundationPose/MegaPose) |
| CAD rendering | the same renderer that produced the masks: per-part ID, depth and normal buffers |
| Localisation | YOLO-seg / Mask R-CNN with keypoint heads, trained on synthetic CAD renders and a few real images; classical ellipse/hex fitting as a fallback |
| Measurement | ray-plane intersection, stereo or depth fusion |
| Decision | tolerance rules from the CAD/PMI, uncertainty-aware thresholds |
| Delivery | Python service (FastAPI) or C++ on edge, JSON report, overlay images |
