"""Targeted OpenCV fixes for issues Gemini located ("Gemini locates, OpenCV fixes").

apply_fixes(rgb, alpha, issues) -> (rgb, applied)

rgb: float RGB in [0, 1]; alpha: car mask in [0, 1]; issues: validated issues
with a "box" in pixel coordinates of this rgb (x0, y0, x1, y1), already padded.
Every fix is computed on the box crop and blended back through a feathered
box mask multiplied by the car mask, so nothing outside the box or the car
changes. dent / broken_part are never edited.
"""

import cv2
import numpy as np

EDITABLE = {"scratch", "scuff", "dirt_paint", "mud_tyre_wheel"}

FEATHER_FRAC = 0.08  # feather width as a fraction of the box's short side

# scratch / scuff
LINE_KERNEL = 9  # top-hat / black-hat structuring element (px)
LINE_MIN_CONTRAST = 14  # L units (0..255) above/below the local background
LINE_SIGMAS = 3.0
LINE_MIN_AREA = 5  # px; smaller components are noise
# Bright lines brighter than this are specular highlights / reflections on
# the paint, not scratches (scratches on paint read as mid-grey). The
# component is dropped if any of it reaches this level.
LINE_MAX_L = 215
LINE_MAX_FRACTION = 0.15  # skip box if the mask covers more than this
LINE_DILATE_ITER = 2  # ~2 px
INPAINT_RADIUS = 3

# mud_tyre_wheel
TYRE_DESATURATE = 0.3  # keep 30% of the saturation
TYRE_VARIANCE_KEEP = 0.4  # keep 40% of brightness deviation from the target
TYRE_DARKEN = 0.9  # target = 90% of clean-rubber brightness

# dirt_paint
DIRT_SMOOTH_SIGMA_S = 30
DIRT_SMOOTH_SIGMA_R = 0.25
DIRT_RING_FRAC = 0.35  # surrounding ring width, fraction of box size
DIRT_L_STRENGTH = 0.7
DIRT_AB_STRENGTH = 0.5


def apply_fixes(rgb, alpha, issues):
    """Return (rgb, list of {"type", "result"}) for each issue."""
    h, w = alpha.shape
    bgr = cv2.cvtColor((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    out = bgr.copy()
    applied = []
    for issue in issues:
        kind = issue["type"]
        if kind not in EDITABLE:
            applied.append({"type": kind, "result": "needs repair (not edited)"})
            continue
        x0, y0, x1, y1 = issue["box"]
        crop = out[y0:y1, x0:x1]
        if crop.size == 0:
            applied.append({"type": kind, "result": "skipped (empty box)"})
            continue
        car = alpha[y0:y1, x0:x1]

        if kind in ("scratch", "scuff"):
            fixed, note = _fix_lines(crop, car)
        elif kind == "mud_tyre_wheel":
            fixed, note = _fix_tyre(crop), "cleaned"
        else:  # dirt_paint
            fixed, note = _fix_dirt(out, alpha, (x0, y0, x1, y1)), "cleaned"
        if fixed is None:
            applied.append({"type": kind, "result": note})
            continue

        m = _feathered_box(y1 - y0, x1 - x0) * car
        m3 = m[..., None]
        out[y0:y1, x0:x1] = np.clip(
            fixed.astype(np.float32) * m3 + crop.astype(np.float32) * (1 - m3), 0, 255
        ).astype(np.uint8)
        applied.append({"type": kind, "result": note})

    result = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return result, applied


def _feathered_box(h, w):
    """1 in the middle, falling smoothly to 0 at the box edges."""
    f = max(2, int(round(min(h, w) * FEATHER_FRAC)))
    m = np.zeros((h, w), np.float32)
    if h > 2 * f and w > 2 * f:
        m[f:h - f, f:w - f] = 1.0
    else:
        m[h // 4: h - h // 4 or h, w // 4: w - w // 4 or w] = 1.0
    k = 2 * f + 1
    return cv2.GaussianBlur(m, (k, k), f / 2)


def _fix_lines(crop, car):
    """Thin bright (top-hat) and dark (black-hat) lines -> inpaint."""
    L = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[..., 0]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (LINE_KERNEL, LINE_KERNEL))
    inside = car > 0.5
    if not inside.any():
        return None, "skipped (box not on the car)"
    clean = np.zeros(L.shape, np.uint8)
    for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        resp = cv2.morphologyEx(L, op, kernel)
        vals = resp[inside]
        thresh = max(LINE_MIN_CONTRAST, float(vals.mean() + LINE_SIGMAS * vals.std()))
        mask = ((resp > thresh) & inside).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < LINE_MIN_AREA:
                continue
            comp = labels == i
            if op == cv2.MORPH_TOPHAT and L[comp].max() >= LINE_MAX_L:
                continue  # highlight / reflection, not a scratch
            clean[comp] = 1
    if not clean.any():
        return None, "skipped (no thin lines found)"
    clean = cv2.dilate(clean, np.ones((3, 3), np.uint8), iterations=LINE_DILATE_ITER)
    fraction = clean.sum() / clean.size
    if fraction > LINE_MAX_FRACTION:
        return None, f"skipped (mask {fraction:.0%} of box, probably not a scratch)"
    fixed = cv2.inpaint(crop, clean * 255, INPAINT_RADIUS, cv2.INPAINT_TELEA)
    return fixed, f"inpainted {fraction:.1%} of box"


def _fix_tyre(crop):
    """Blend rubber and mud towards an even tyre-black. Bright, low-saturation
    pixels (alloy rims, chrome) are mostly left alone."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
    hch, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    dark = np.clip((120 - v) / 50, 0, 1)  # rubber
    mud = ((hch >= 5) & (hch <= 30) & (s > 40) & (v < 200)).astype(np.float32)  # brown/tan
    mud = cv2.GaussianBlur(mud, (0, 0), 2)
    weight = np.maximum(dark, mud)

    rubber = v[(dark > 0.8) & (s < 60)]
    base = float(np.percentile(rubber, 40)) if rubber.size > 50 else 45.0
    target = TYRE_DARKEN * base
    v_new = target + (v - target) * TYRE_VARIANCE_KEEP
    s_new = s * TYRE_DESATURATE

    hsv[..., 1] = s * (1 - weight) + s_new * weight
    hsv[..., 2] = v * (1 - weight) + np.minimum(v_new, v) * weight  # never brighten
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def _fix_dirt(img, alpha, box):
    """Edge-preserving smoothing, then match the box's brightness/colour stats
    to the clean paint in a ring around it."""
    x0, y0, x1, y1 = box
    H, W = alpha.shape
    crop = img[y0:y1, x0:x1]
    smooth = cv2.edgePreservingFilter(crop, flags=cv2.RECURS_FILTER,
                                      sigma_s=DIRT_SMOOTH_SIGMA_S, sigma_r=DIRT_SMOOTH_SIGMA_R)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Ring of surrounding paint (on the car, outside the box).
    rw, rh = int((x1 - x0) * DIRT_RING_FRAC), int((y1 - y0) * DIRT_RING_FRAC)
    X0, Y0, X1, Y1 = max(0, x0 - rw), max(0, y0 - rh), min(W, x1 + rw), min(H, y1 + rh)
    ring = np.zeros((Y1 - Y0, X1 - X0), bool)
    ring[:] = alpha[Y0:Y1, X0:X1] > 0.5
    ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = False
    inside = alpha[y0:y1, x0:x1] > 0.5
    if ring.sum() < 50 or inside.sum() < 50:
        return smooth  # no reference paint: smoothing only
    ring_lab = cv2.cvtColor(img[Y0:Y1, X0:X1], cv2.COLOR_BGR2LAB).astype(np.float32)[ring]

    src = lab[inside]
    for c, strength in ((0, DIRT_L_STRENGTH), (1, DIRT_AB_STRENGTH), (2, DIRT_AB_STRENGTH)):
        m_s, s_s = src[:, c].mean(), src[:, c].std() + 1e-3
        m_r, s_r = ring_lab[:, c].mean(), ring_lab[:, c].std() + 1e-3
        scale = min(1.0, s_r / s_s) if c == 0 else 1.0  # only ever reduce L variance
        matched = (lab[..., c] - m_s) * scale + m_r
        lab[..., c] = lab[..., c] * (1 - strength) + matched * strength
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
