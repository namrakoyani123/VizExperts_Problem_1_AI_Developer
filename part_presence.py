"""
CAD vs Real  -  Part Presence Check  (Problem Statement 1)
===========================================================

Inputs (per test case folder):
    <real image>                  photo of the physical assembly   (e.g. BG_00.png / *_Real.jpeg)
    <cad image>                   render of the CAD model          (e.g. FG_00.png / *_CAD.png)
    <mask image>                  stencil mask rendered from CAD   (e.g. Mask_00_00.bmp / *_Mask.png)
    <json>                        part name -> stencil pixel value (e.g. 0000.json)

Output:
    * console + JSON report: every part listed in the json is classified as
        PRESENT            - found in the real image
        ABSENT             - visible in the CAD view but missing in the real image
        NOT_VISIBLE_IN_CAD - listed in the json but (almost) no pixels in the mask
                             (occluded in this view, so it cannot be verified)
    * <out>_result.png : 2x2 panel  [CAD | Real]  with present parts (green) and
                         absent parts (red) highlighted, plus a legend table.
    * <out>_present.png / <out>_absent.png : individual overlays

Method (classical CV, no training data needed)
-------------------------------------------------
 1. Mask clean-up      : the stencil mask is anti-aliased, so boundary pixels carry
                         "in-between" stencil values. Each part is morphologically
                         opened and only sizeable connected components are kept.
 2. Registration       : the real photo is taken from the CAD camera pose, so a
                         coarse global alignment is already given. Each part gets a
                         local translation search (edge chamfer matching of the CAD
                         part contour against Canny edges of the real image) to absorb
                         residual pose error. The residual offset is also reported
                         (first step toward Problem Statement 2).
 3. Evidence per part  : (a) BACKGROUND TEST  - if the part is missing, the pixels in
                             its footprint show the surface *behind* it, which looks
                             like the ring of pixels *around* it. We measure the
                             fraction of footprint pixels whose colour is clearly
                             different from that surrounding surface.
                         (b) STRUCTURE TEST   - fraction of the CAD silhouette contour
                             that has a matching image edge (with similar orientation)
                             in the real photo.
                         (c) PEER TEST        - parts of the same kind (e.g. all
                             "hex nut"s, all "large_washer"s) should look alike in the
                             real photo; an instance whose colour is a strong outlier
                             w.r.t. its peers is suspicious (covered / replaced / wrong).
 4. Decision           : the three evidences are fused into a presence score in [0,1].
"""

import argparse
import json
import os
import re
import sys

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Tunables
# ----------------------------------------------------------------------------
WORK_SCALE = 0.5          # process at half resolution (4032px -> 2016px)
MIN_PART_PIXELS = 120     # visible pixels (at work scale) needed to judge a part
GLOBAL_SEARCH_FRAC = 0.03  # global offset search radius (fraction of image diagonal)
LOCAL_SEARCH_FRAC = 0.010  # per-part residual search radius
COLOR_TAU = 18.0          # Lab distance considered "different from background"
PRESENT_THRESHOLD = 0.5
EDGE_TOL = 3.0            # px (work scale) an image edge may be away from the CAD contour
EXTRA_DE = 22.0           # Lab distance from the surface model that counts as "something there"
EXTRA_MIN_MEAN_DE = 35.0  # mean contrast an unexpected object must have
EXTRA_MIN_AREA = 500      # px (work scale) minimum size of an unexpected object


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def imread_any(path, flags=cv2.IMREAD_COLOR):
    data = np.fromfile(path, dtype=np.uint8)          # unicode-safe on Windows
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(path)
    return img


def load_parts(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        js = json.load(f)
    parts = []
    # format: { "<mask file name>": [ {NodeId, Name, StencilValue}, ... ] }
    for _, lst in js.items():
        for p in lst:
            parts.append({"name": p["Name"], "value": int(p["StencilValue"])})
    return parts


def mask_channel(mask_bgr):
    """Stencil values are stored in one channel; pick the one that carries them."""
    if mask_bgr.ndim == 2:
        return mask_bgr
    sums = [int(mask_bgr[:, :, c].astype(np.int64).sum()) for c in range(3)]
    return mask_bgr[:, :, int(np.argmax(sums))]


def part_kind(name):
    """'large_washer_4' -> 'large washer', 'hex nut style 1 ..._1.017' -> 'hex nut style 1 ...'"""
    n = name.lower()
    n = re.sub(r"[\._\-\s]*\d+$", "", n)          # trailing index
    n = re.sub(r"\.\d+$", "", n)
    n = re.sub(r"[_\-]+", " ", n).strip()
    return n


# ----------------------------------------------------------------------------
# Mask clean-up
# ----------------------------------------------------------------------------
def clean_part_mask(stencil, value):
    m = (stencil == value).astype(np.uint8)
    if m.sum() == 0:
        return m
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(m)
    areas = st[1:, cv2.CC_STAT_AREA]
    keep_min = max(40, 0.15 * areas.max())
    out = np.zeros_like(m)
    for i, a in enumerate(areas, start=1):
        if a >= keep_min:
            out[lab == i] = 1
    return out


# ----------------------------------------------------------------------------
# Evidence computations
# ----------------------------------------------------------------------------
def edge_maps(gray, roi):
    """Canny edges with thresholds adapted to the gradient statistics of the object
    region (not of the cluttered background), gradient angle and edge distance map."""
    g = cv2.GaussianBlur(gray, (0, 0), 1.2)
    gx = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    hi = float(np.percentile(mag[roi > 0], 90)) if roi.sum() > 100 else float(np.percentile(mag, 90))
    hi = max(hi / 4.0, 12.0)                 # Sobel(3x3) magnitude ~ 4x intensity step
    edges = cv2.Canny(g, int(hi * 0.4), int(hi))
    ang = np.arctan2(gy, gx)
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    return edges, ang, dist


def contour_points(pm):
    cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts, tang = [], []
    for c in cnts:
        c = c[:, 0, :]
        if len(c) < 8:
            continue
        step = max(1, len(c) // 400)
        for i in range(0, len(c), step):
            p0 = c[(i - 3) % len(c)]
            p1 = c[(i + 3) % len(c)]
            pts.append(c[i])
            tang.append(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    if not pts:
        return None, None
    return np.array(pts, np.int32), np.array(tang, np.float32)


def local_register(pts, tang, dist, ang, radius, shape, center=(0, 0)):
    """Find translation (dx,dy) (searched around `center`) maximising the fraction
    of CAD contour points that land on a real-image edge of matching orientation.
    Returns (dx, dy, structure_score)."""
    H, W = shape
    cx, cy = center
    coarse = max(1, radius // 8)

    def score(dx, dy):
        x = np.clip(pts[:, 0] + dx, 0, W - 1)
        y = np.clip(pts[:, 1] + dy, 0, H - 1)
        d = dist[y, x]
        # orientation agreement: image gradient is perpendicular to contour tangent
        a = ang[y, x]
        ori = np.abs(np.sin(a - tang))          # 1 when gradient _|_ tangent
        hit = (d <= EDGE_TOL) & (ori > 0.6)
        return hit.mean()

    def pen(dx, dy):   # mild preference for small residual offsets
        return 0.08 * np.hypot(dx - cx, dy - cy) / max(radius, 1)

    best = (cx, cy, score(cx, cy) - 0.0)
    for dy in range(cy - radius, cy + radius + 1, coarse):
        for dx in range(cx - radius, cx + radius + 1, coarse):
            v = score(dx, dy) - pen(dx, dy)
            if v > best[2]:
                best = (dx, dy, v)
    bx, by, _ = best
    for dy in range(by - coarse, by + coarse + 1):
        for dx in range(bx - coarse, bx + coarse + 1):
            v = score(dx, dy) - pen(dx, dy)
            if v > best[2]:
                best = (dx, dy, v)
    dx, dy, _ = best
    return dx, dy, score(dx, dy)


def chance_level(pm, dist, pad):
    """Expected structure score of a random contour in this neighbourhood:
    density of edge pixels around the part x probability of orientation agreement.
    High for cluttered regions (scribbles, texture), low on clean surfaces."""
    x, y, w, h = cv2.boundingRect(pm)
    H, W = dist.shape
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    near = dist[y0:y1, x0:x1] <= EDGE_TOL
    return float(near.mean()) * 0.59          # P(|sin| > 0.6) for random angles


def shift_mask(m, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(m, M, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST)


def fill_holes(pm):
    cnts, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    f = np.zeros_like(pm)
    cv2.drawContours(f, cnts, -1, 1, -1)
    return f


def background_test(lab, pm):
    """Fraction of footprint pixels whose colour differs from the surrounding surface.
    If a part is missing we see the surface behind it, which matches its surroundings."""
    filled = fill_holes(pm)
    area = int(filled.sum())
    r = int(np.clip(np.sqrt(area) * 0.25, 4, 30))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ring = (cv2.dilate(filled, k) > 0) & (filled == 0)
    inner = cv2.erode(pm, np.ones((3, 3), np.uint8)) > 0
    if inner.sum() < 10:
        inner = pm > 0
    ring_px = lab[ring]
    if len(ring_px) < 10:
        return 1.0, 0.0
    bg = np.median(ring_px, axis=0)                 # robust surface colour
    inside = lab[inner]
    d = np.linalg.norm(inside - bg, axis=1)
    return float((d > COLOR_TAU).mean()), float(np.linalg.norm(np.median(inside, axis=0) - bg))


def find_extra_objects(real, judged, shape):
    """Objects visible in the REAL image that the CAD does not explain, e.g. a nut that
    exists on the physical part but is not in the CAD model / not in this CAD view.

    Search area: the big surfaces of the assembly (box walls, plates), minus a margin
    around every known part. On those surfaces the photo should be smooth paint, so a
    compact, strongly contrasting blob there is an unexpected object."""
    H, W = shape
    big = [r for r in judged if r["area"] > 0.02 * W * H and r["status"] == "PRESENT"]
    small = [r for r in judged if r not in big]
    if not big:
        return []
    surf = np.zeros((H, W), np.uint8)
    for r in big:
        surf |= r["mask_shifted"]
    surf = cv2.erode(surf, np.ones((13, 13), np.uint8))            # stay away from silhouette edges
    occ = np.zeros((H, W), np.uint8)
    for r in small:
        occ |= r["mask_shifted"]
    occ = cv2.dilate(occ, np.ones((25, 25), np.uint8))              # margin around known parts
    region = ((surf > 0) & (occ == 0)).astype(np.uint8)

    # smooth model of the surface colour: inpaint everything outside the search area
    # (background, known parts) at 1/4 resolution, then a large median filter
    lab = cv2.cvtColor(cv2.GaussianBlur(real, (0, 0), 1.5), cv2.COLOR_BGR2LAB).astype(np.float32)
    s = 4
    lab_s = cv2.resize(lab, (W // s, H // s), interpolation=cv2.INTER_AREA)
    reg_s = cv2.resize(region, (W // s, H // s), interpolation=cv2.INTER_NEAREST)
    model = np.zeros_like(lab_s)
    for ch in range(3):
        c8 = np.clip(lab_s[..., ch], 0, 255).astype(np.uint8)
        c8 = cv2.inpaint(c8, (1 - reg_s).astype(np.uint8), 5, cv2.INPAINT_TELEA)
        model[..., ch] = cv2.medianBlur(c8, 31)
    model = cv2.resize(model, (W, H), interpolation=cv2.INTER_LINEAR)
    d = np.linalg.norm(lab - model, axis=2)

    an = ((d > EXTRA_DE) & (region > 0)).astype(np.uint8)
    an = cv2.morphologyEx(an, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    an = cv2.morphologyEx(an, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(an)
    extras = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        blob = (lbl == i).astype(np.uint8)
        fill = a / float(w * h)
        elong = max(w, h) / float(max(1, min(w, h)))
        mean_de = float(d[blob > 0].mean())
        ring = (cv2.dilate(blob, np.ones((9, 9), np.uint8)) > 0) & (blob == 0)
        touch_known = float((occ[ring] > 0).mean())   # shadows / edges hugging a known part
        if (EXTRA_MIN_AREA <= a <= 0.01 * W * H and elong < 3.5 and fill > 0.35
                and mean_de > EXTRA_MIN_MEAN_DE and touch_known < 0.2):
            extras.append({"bbox": (int(x), int(y), int(w), int(h)), "mask": blob,
                           "area_px": int(a / WORK_SCALE ** 2), "mean_dE": mean_de,
                           "bbox_full_res": [int(x / WORK_SCALE), int(y / WORK_SCALE),
                                             int(w / WORK_SCALE), int(h / WORK_SCALE)]})
    return extras


def median_color(lab, pm):
    inner = cv2.erode(pm, np.ones((3, 3), np.uint8)) > 0
    return np.median(lab[inner if inner.sum() > 10 else pm > 0], axis=0)


# ----------------------------------------------------------------------------
# Main analysis
# ----------------------------------------------------------------------------
def analyse(real_path, cad_path, mask_path, json_path, out_prefix, verbose=False):
    real_full = imread_any(real_path)
    cad_full = imread_any(cad_path)
    mask_full = imread_any(mask_path, cv2.IMREAD_UNCHANGED)
    parts = load_parts(json_path)

    H0, W0 = mask_full.shape[:2]
    # the real photo is assumed to be taken from (approximately) the CAD camera
    # pose; bring everything to the mask resolution, then to the working scale
    if real_full.shape[:2] != (H0, W0):
        real_full = cv2.resize(real_full, (W0, H0), interpolation=cv2.INTER_AREA)
    if cad_full.shape[:2] != (H0, W0):
        cad_full = cv2.resize(cad_full, (W0, H0), interpolation=cv2.INTER_AREA)
    W, H = int(W0 * WORK_SCALE), int(H0 * WORK_SCALE)
    real = cv2.resize(real_full[:, :, :3], (W, H), interpolation=cv2.INTER_AREA)
    cad = cv2.resize(cad_full[:, :, :3], (W, H), interpolation=cv2.INTER_AREA)
    stencil = cv2.resize(mask_channel(mask_full), (W, H), interpolation=cv2.INTER_NEAREST)

    lab = cv2.cvtColor(cv2.GaussianBlur(real, (0, 0), 1.0), cv2.COLOR_BGR2LAB).astype(np.float32)
    cad_lab = cv2.cvtColor(cad, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
    roi = cv2.dilate((stencil > 0).astype(np.uint8), np.ones((15, 15), np.uint8))
    edges, ang, dist = edge_maps(gray, roi)
    diag = np.hypot(W, H)

    # ---- 1. per-part masks from the stencil ----
    results = []
    for p in parts:
        pm = clean_part_mask(stencil, p["value"])
        area = int(pm.sum())
        rec = {"name": p["name"], "stencil": p["value"], "kind": part_kind(p["name"]),
               "cad_pixels": int(area / (WORK_SCALE ** 2))}
        pts, tang = contour_points(pm) if area >= MIN_PART_PIXELS else (None, None)
        if pts is None:
            rec.update(status="NOT_VISIBLE_IN_CAD", score=None)
        else:
            rec.update(mask=pm, pts=pts, tang=tang, area=area, large=area > 0.15 * W * H)
        results.append(rec)
    judged = [r for r in results if "mask" in r]
    if not judged:
        print("No part of the json is visible in the mask.")
        return results

    # ---- 2. registration: global offset from the largest part, then local ----
    anchor = max(judged, key=lambda r: r["area"])
    gdx, gdy, _ = local_register(anchor["pts"], anchor["tang"], dist, ang,
                                 int(GLOBAL_SEARCH_FRAC * diag), (H, W))
    local_r = int(LOCAL_SEARCH_FRAC * diag)

    for r in judged:
        if r is anchor:
            dx, dy = gdx, gdy
            struct = local_register(r["pts"], r["tang"], dist, ang, 1, (H, W), (gdx, gdy))[2]
        else:
            dx, dy, struct = local_register(r["pts"], r["tang"], dist, ang, local_r, (H, W), (gdx, gdy))
        pm_s = shift_mask(r["mask"], dx, dy)
        chance = chance_level(pm_s, dist, int(np.sqrt(r["area"]) * 0.3) + 4)
        sig = (struct - chance) / max(1e-6, 1.0 - chance)
        bg_frac, bg_dE = background_test(lab, pm_s)
        r.update(mask_shifted=pm_s,
                 offset_px=((dx - gdx) / WORK_SCALE, (dy - gdy) / WORK_SCALE),
                 structure=float(struct), chance=float(chance), struct_sig=float(sig),
                 bg_frac=bg_frac, bg_dE=bg_dE,
                 color=median_color(lab, pm_s), cad_color=median_color(cad_lab, r["mask"]))
    global_offset = (gdx / WORK_SCALE, gdy / WORK_SCALE)

    # ---- 3. peer consistency: same kind of part should look alike ----
    kinds = {}
    for r in judged:
        kinds.setdefault(r["kind"], []).append(r)

    def deviation(r, peers, key):
        ref = np.median(np.array([q[key] for q in peers]), axis=0)
        spread = np.median([np.linalg.norm(q[key] - ref) for q in peers]) + 6.0
        return float(np.linalg.norm(r[key] - ref) / spread)

    for r in judged:
        peers = [q for q in kinds[r["kind"]] if q is not r]
        if len(peers) >= 2:
            r["peer_dev"] = deviation(r, peers, "color")
            r["peer_dev_cad"] = deviation(r, peers, "cad_color")
        else:
            r["peer_dev"] = r["peer_dev_cad"] = 0.0

    # structure relative to the best-matching instance of the same kind: the photo
    # quality (blur, resolution, lighting) affects all instances alike
    for r in judged:
        peers = kinds[r["kind"]]
        best = max(q["struct_sig"] for q in peers)
        r["struct_rel"] = float(r["struct_sig"] / best) if (len(peers) >= 3 and best > 0.2) else 1.0

    # ---- 4. fuse evidence ----
    for r in judged:
        s_abs = np.clip((r["struct_sig"] - 0.05) / 0.20, 0, 1)    # contour found in photo
        s_rel = np.clip((r["struct_rel"] - 0.35) / 0.35, 0, 1)    # ... as well as for its peers
        s_st = min(s_abs, s_rel)
        s_bg = np.clip((r["bg_frac"] - 0.15) / 0.45, 0, 1)        # differs from surface behind
        # a part that already looks different from its peers in the CAD render
        # (e.g. seen from the side) is not penalised for looking different in the photo
        peer_pen = 0.0 if r["peer_dev_cad"] > 1.5 else np.clip((r["peer_dev"] - 1.6) / 1.0, 0, 1)
        score = (0.65 * s_st + 0.35 * s_bg) * (1.0 - 0.8 * peer_pen)
        r["score"] = float(score)
        r["status"] = "PRESENT" if score >= PRESENT_THRESHOLD else "ABSENT"
        r["offset_norm"] = float(np.hypot(*r["offset_px"]))

    # ---- reporting ----
    present = [r for r in results if r["status"] == "PRESENT"]
    absent = [r for r in results if r["status"] == "ABSENT"]
    hidden = [r for r in results if r["status"] == "NOT_VISIBLE_IN_CAD"]

    print("\n" + "=" * 96)
    print(f"Real : {real_path}\nCAD  : {cad_path}\nMask : {mask_path}\nJSON : {json_path}")
    print("=" * 96)
    hdr = f"{'#':>3} {'Part name':42s} {'Status':20s} {'score':>6} {'edge':>5} {'chnc':>5} {'sig':>5} {'rel':>5} {'bg':>5} {'peer':>5} {'offset(px)':>11}"
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(results, key=lambda r: r["stencil"]):
        if r["status"] == "NOT_VISIBLE_IN_CAD":
            print(f"{r['stencil']:>3} {r['name'][:42]:42s} {r['status']:20s}")
        else:
            print(f"{r['stencil']:>3} {r['name'][:42]:42s} {r['status']:20s} {r['score']:6.2f} "
                  f"{r['structure']:5.2f} {r['chance']:5.2f} {r['struct_sig']:5.2f} {r['struct_rel']:5.2f} {r['bg_frac']:5.2f} {r['peer_dev']:5.2f} {r['offset_norm']:11.1f}")
    print("-" * len(hdr))
    print(f"PRESENT: {len(present)}   ABSENT: {len(absent)}   NOT VISIBLE IN CAD VIEW (cannot verify): {len(hidden)}")
    if absent:
        print("ABSENT parts: " + ", ".join(r["name"] for r in absent))

    # ---- 5. objects in the real image that are not in the CAD ----
    extras = find_extra_objects(real, judged, (H, W))
    print(f"EXTRA objects in real image, not in CAD: {len(extras)}")
    for i, e in enumerate(extras, 1):
        print(f"   EXTRA-{i}: bbox(x,y,w,h, full res) = {e['bbox_full_res']}  contrast dE = {e['mean_dE']:.0f}")

    # ---- visualisation ----
    draw_outputs(real, cad, results, out_prefix, extras)

    report = {
        "real": real_path, "cad": cad_path, "mask": mask_path, "json": json_path,
        "global_offset_px": global_offset,
        "summary": {"present": len(present), "absent": len(absent), "not_visible_in_cad": len(hidden),
                    "extra_not_in_cad": len(extras)},
        "extra_objects": [{k: v for k, v in e.items() if k not in ("mask", "bbox")} for e in extras],
        "parts": [{k: (v if not isinstance(v, (np.floating, np.integer)) else v.item())
                   for k, v in r.items() if k not in ("mask", "mask_shifted", "color", "cad_color", "large", "pts", "tang", "area")}
                  for r in sorted(results, key=lambda r: r["stencil"])],
    }
    with open(out_prefix + "_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=lambda o: list(o) if isinstance(o, tuple) else str(o))
    return results


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
GREEN = (60, 220, 60)
RED = (40, 40, 255)
ORANGE = (0, 165, 255)


def draw_extras(img, extras, on_cad):
    for i, e in enumerate(extras, 1):
        x, y, w, h = e["bbox"]
        p = 10
        if on_cad:   # dashed box: "the CAD has nothing here"
            pts = [(x - p, y - p), (x + w + p, y - p), (x + w + p, y + h + p), (x - p, y + h + p)]
            for a, b in zip(pts, pts[1:] + pts[:1]):
                L = int(np.hypot(b[0] - a[0], b[1] - a[1]))
                for t in range(0, L, 16):
                    t2 = min(L, t + 9)
                    q1 = (int(a[0] + (b[0] - a[0]) * t / L), int(a[1] + (b[1] - a[1]) * t / L))
                    q2 = (int(a[0] + (b[0] - a[0]) * t2 / L), int(a[1] + (b[1] - a[1]) * t2 / L))
                    cv2.line(img, q1, q2, ORANGE, 3, cv2.LINE_AA)
            txt = f"EXTRA-{i}: not in CAD"
        else:
            cnts, _ = cv2.findContours(e["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, ORANGE, 2)
            cv2.rectangle(img, (x - p, y - p), (x + w + p, y + h + p), ORANGE, 3)
            txt = f"EXTRA-{i} (not in CAD)"
        cv2.putText(img, txt, (x - p, max(60, y - p - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ORANGE, 2, cv2.LINE_AA)
    return img


def overlay(img, results, statuses, use_shift):
    out = img.copy()
    layer = img.copy()
    # draw large parts first so small parts stay visible on top
    order = sorted([r for r in results if r["status"] in statuses],
                   key=lambda r: -int(r["mask"].sum()))
    for r in order:
        m = r["mask_shifted"] if use_shift else r["mask"]
        col = GREEN if r["status"] == "PRESENT" else RED
        if r["large"]:
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, col, 3)
            continue
        layer[m > 0] = col
    out = cv2.addWeighted(layer, 0.45, out, 0.55, 0)
    labelled = []
    for r in order:
        if r["large"]:
            m = r["mask_shifted"] if use_shift else r["mask"]
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, GREEN if r["status"] == "PRESENT" else RED, 3)
            continue
        m = r["mask_shifted"] if use_shift else r["mask"]
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col = GREEN if r["status"] == "PRESENT" else RED
        cv2.drawContours(out, cnts, -1, col, 2)
        if r["status"] == "ABSENT":
            x, y, w, h = cv2.boundingRect(m)
            cx, cy = x + w / 2, y + h / 2
            # one box/label per cluster (e.g. a missing bolt together with its washer)
            if any(abs(cx - lx) < 0.6 * max(w, lw) and abs(cy - ly) < 0.6 * max(h, lh) for lx, ly, lw, lh in labelled):
                continue
            labelled.append((cx, cy, w, h))
            cv2.rectangle(out, (x - 8, y - 8), (x + w + 8, y + h + 8), RED, 3)
            cv2.putText(out, "MISSING", (x - 8, y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9, RED, 2, cv2.LINE_AA)
    return out


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 46), (25, 25, 25), -1)
    cv2.putText(img, text, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def legend_panel(results, w, h, extras=()):
    pan = np.full((h, w, 3), 245, np.uint8)
    y = 50
    cv2.putText(pan, "Part status (real image vs CAD)", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (20, 20, 20), 2, cv2.LINE_AA)
    y += 20
    rows = sorted(results, key=lambda r: ({"ABSENT": 0, "PRESENT": 1, "NOT_VISIBLE_IN_CAD": 2}[r["status"]], r["stencil"]))
    lh = max(18, min(30, (h - 120) // max(1, len(rows) + len(extras))))
    fs = lh / 34.0
    for i, e in enumerate(extras, 1):
        y += lh
        cv2.rectangle(pan, (20, y - lh + 6), (20 + lh - 8, y - 2), ORANGE, -1)
        cv2.putText(pan, f"EXTRA-{i}  object in real image, no CAD part", (20 + lh, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(pan, "NOT IN CAD", (int(w * 0.72), y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 120, 220), 2, cv2.LINE_AA)
    for r in rows:
        y += lh
        if y > h - 10:
            break
        if r["status"] == "PRESENT":
            col, tag = (30, 150, 30), "PRESENT"
        elif r["status"] == "ABSENT":
            col, tag = (30, 30, 220), "ABSENT"
        else:
            col, tag = (140, 140, 140), "not visible in CAD view"
        cv2.rectangle(pan, (20, y - lh + 6), (20 + lh - 8, y - 2), col, -1)
        txt = f"{r['stencil']:>2}  {r['name'][:44]}"
        cv2.putText(pan, txt, (20 + lh, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (30, 30, 30), 1, cv2.LINE_AA)
        cv2.putText(pan, tag, (int(w * 0.72), y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 2 if tag != "PRESENT" else 1, cv2.LINE_AA)
    return pan


def draw_outputs(real, cad, results, out_prefix, extras=()):
    vis = [r for r in results if r["status"] in ("PRESENT", "ABSENT")]
    ex = " | orange = in real, not in CAD" if extras else ""
    cad_p = label(draw_extras(overlay(cad, vis, {"PRESENT"}, False), extras, True),
                  "CAD  -  parts PRESENT in real image (green)" + ex)
    real_p = label(draw_extras(overlay(real, vis, {"PRESENT"}, True), extras, False),
                   "REAL -  parts PRESENT (green)" + ex)
    cad_a = label(overlay(cad, vis, {"ABSENT"}, False), "CAD  -  parts ABSENT in real image (red)")
    real_a = label(overlay(real, vis, {"ABSENT"}, True), "REAL -  ABSENT parts (red, expected location)")
    grid = np.vstack([np.hstack([cad_p, real_p]), np.hstack([cad_a, real_a])])
    leg = legend_panel(results, int(grid.shape[1] * 0.32), grid.shape[0], extras)
    full = np.hstack([grid, leg])
    scale = min(1.0, 2600.0 / full.shape[1])
    full = cv2.resize(full, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_prefix + "_result.png", full)
    both = np.hstack([label(draw_extras(overlay(cad, vis, {"PRESENT", "ABSENT"}, False), extras, True),
                            "CAD (green = present, red = absent, orange = not in CAD)"),
                      label(draw_extras(overlay(real, vis, {"PRESENT", "ABSENT"}, True), extras, False),
                            "REAL (green = present, red = absent, orange = not in CAD)")])
    cv2.imwrite(out_prefix + "_overlay.png", cv2.resize(both, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
    print(f"Saved: {out_prefix}_result.png, {out_prefix}_overlay.png, {out_prefix}_report.json")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Check which CAD parts are present in a real image.")
    ap.add_argument("--real", required=True, help="real photo (png/jpg)")
    ap.add_argument("--cad", required=True, help="CAD render (png)")
    ap.add_argument("--mask", required=True, help="stencil mask (bmp/png)")
    ap.add_argument("--json", required=True, help="part name -> stencil value json")
    ap.add_argument("--out", default="output/result", help="output file prefix")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    analyse(a.real, a.cad, a.mask, a.json, a.out)


if __name__ == "__main__":
    sys.exit(main())
