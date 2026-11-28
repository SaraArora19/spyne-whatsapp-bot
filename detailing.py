"""Deterministic "detailing" enhancement for reconditioning target previews.

detail(rgb, alpha, scratch_reduction=False) -> (rgb, info)

Works on float RGB in [0, 1]; every change is blended in through `alpha`
(the rembg car mask, 0..1), so nothing outside the car is touched. Grey-world
white balance is already applied by pipeline._correct_lighting (scene-wide,
clamped, half strength) before this runs, so it is not repeated here.

Order: CLAHE -> bilateral denoise -> vibrance -> highlight curve -> unsharp
mask -> optional scratch inpaint. Denoising runs before sharpening so the
unsharp mask doesn't amplify grain and the bilateral filter doesn't undo
the sharpening.
"""

import cv2
import numpy as np

# Local contrast. CLAHE at full strength reads as "HDR"; blend it in partly.
CLAHE_CLIP = 2.0
CLAHE_TILES = (8, 8)
CLAHE_MIX = 0.5
# Vibrance: low-saturation pixels get up to VIBRANCE * (1 - s) relative boost,
# never more than MAX_SAT_GAIN absolute. Pure greys / blacks stay neutral.
VIBRANCE = 0.25
MAX_SAT_GAIN = 0.10
# Gloss: highlight lift on L above HIGHLIGHT_START, then unsharp mask on L.
HIGHLIGHT_START = 0.55
HIGHLIGHT_LIFT = 0.30
UNSHARP_SIGMA = 1.4
UNSHARP_AMOUNT = 0.35
# Denoise: light bilateral filter, partially blended.
BILATERAL_D = 7
BILATERAL_SIGMA_COLOR = 18
BILATERAL_SIGMA_SPACE = 5
BILATERAL_MIX = 0.6
# Scratch reduction (conservative): thin, short, bright lines only.
TOPHAT_KERNEL = 9
TOPHAT_MIN = 30  # minimum brightness above surroundings (L, 0..255)
TOPHAT_SIGMAS = 5.0  # ...and this many std-devs above the car's mean top-hat
SPECULAR_L = 235  # ignore near-white pixels: highlights/reflections, not scratches
SCRATCH_MAX_WIDTH = 2.5  # px, short side of the component's rotated box
SCRATCH_MIN_ELONGATION = 5.0  # long side / short side
SCRATCH_MIN_LENGTH = 8  # px
SCRATCH_MAX_LENGTH_FRAC = 0.03  # of the car's bbox diagonal
SCRATCH_MAX_COUNT = 40  # more candidates than this = texture/reflections, skip all
SCRATCH_MAX_TOTAL_FRAC = 0.001  # ...or more than 0.1% of the car area
INPAINT_RADIUS = 3
# Structural edges (trim, badges, panel gaps) to stay away from.
STRUCTURE_GRADIENT = 60.0  # Sobel magnitude on the median-filtered L
STRUCTURE_MARGIN = 11  # px dilation around those edges


def detail(rgb, alpha, scratch_reduction=False):
    """Return (enhanced rgb float [0,1], info dict)."""
    a = np.clip(alpha, 0.0, 1.0).astype(np.float32)
    if not (a > 0.5).any():
        return rgb, {"scratches_filled": 0}
    bgr = cv2.cvtColor((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
    info = {"scratches_filled": 0}

    # 1. Local contrast: CLAHE on L in LAB.
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILES)
    l_eq = clahe.apply(lab[..., 0])
    lab[..., 0] = cv2.addWeighted(l_eq, CLAHE_MIX, lab[..., 0], 1 - CLAHE_MIX, 0)
    bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # 2. Light denoise (dust, sensor grain) with an edge-preserving filter.
    smooth = cv2.bilateralFilter(bgr, BILATERAL_D, BILATERAL_SIGMA_COLOR, BILATERAL_SIGMA_SPACE)
    bgr = cv2.addWeighted(smooth, BILATERAL_MIX, bgr, 1 - BILATERAL_MIX, 0)

    # 3. Vibrance in HSV.
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[..., 1] / 255.0
    boosted = s * (1.0 + VIBRANCE * (1.0 - s))
    s = np.minimum(boosted, np.minimum(s + MAX_SAT_GAIN, 1.0))
    hsv[..., 1] = s * 255.0
    bgr = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 4. Gloss: lift highlights with a smooth tone curve, then sharpen, on L only
    #    (no colour fringes).
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] / 255.0
    t = np.clip((L - HIGHLIGHT_START) / (1.0 - HIGHLIGHT_START), 0.0, 1.0)
    L = L + HIGHLIGHT_LIFT * (t * t * (3 - 2 * t)) * (1.0 - L)
    blur = cv2.GaussianBlur(L, (0, 0), UNSHARP_SIGMA)
    L = np.clip(L + UNSHARP_AMOUNT * (L - blur), 0.0, 1.0)
    lab[..., 0] = L * 255.0
    bgr = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    # 5. Optional fine-scratch reduction.
    if scratch_reduction:
        bgr, info["scratches_filled"] = _reduce_scratches(bgr, a)

    out = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    a3 = a[..., None]
    return out * a3 + rgb * (1.0 - a3), info


def _reduce_scratches(bgr, alpha):
    """Find thin, short, bright lines inside the car and inpaint them.
    Conservative: anything wide, long, blob-like, near the mask edge, or a
    suspiciously large total area is left alone."""
    car = (alpha > 0.95).astype(np.uint8)
    # Stay well away from the silhouette, where top-hat fires on the edge itself.
    car = cv2.erode(car, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    if not car.any():
        return bgr, 0

    L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TOPHAT_KERNEL, TOPHAT_KERNEL))
    tophat = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, kernel)
    vals = tophat[car > 0]
    thresh = max(TOPHAT_MIN, float(vals.mean() + TOPHAT_SIGMAS * vals.std()))
    cand = ((tophat > thresh) & (car > 0) & (L < SPECULAR_L) & _flat_paint(L)).astype(np.uint8)

    ys, xs = np.nonzero(car)
    diag = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
    max_len = SCRATCH_MAX_LENGTH_FRAC * diag

    n, labels, cc_stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros_like(cand)
    count = 0
    for i in range(1, n):
        if cc_stats[i, cv2.CC_STAT_AREA] < 4:
            continue
        pts = np.column_stack(np.nonzero(labels == i))[:, ::-1].astype(np.float32)
        (_, _), (w, h), _ = cv2.minAreaRect(pts)
        short, long_ = sorted((max(w, 1.0), max(h, 1.0)))
        if (short <= SCRATCH_MAX_WIDTH and long_ / short >= SCRATCH_MIN_ELONGATION
                and SCRATCH_MIN_LENGTH <= long_ <= max_len):
            keep[labels == i] = 1
            count += 1

    if count == 0 or count > SCRATCH_MAX_COUNT or keep.sum() > SCRATCH_MAX_TOTAL_FRAC * car.sum():
        return bgr, 0  # nothing found, or too much: likely texture/reflections
    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))
    return cv2.inpaint(bgr, keep * 255, INPAINT_RADIUS, cv2.INPAINT_TELEA), count


def _flat_paint(L):
    """True where the surrounding surface is smooth paint. A median filter
    wipes out hairline scratches but keeps structural edges (trim, badges,
    panel gaps, light housings); anything near those edges is excluded so
    design details are never inpainted."""
    base = cv2.medianBlur(L, 9).astype(np.float32)
    gx = cv2.Sobel(base, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(base, cv2.CV_32F, 0, 1, ksize=3)
    edges = (cv2.magnitude(gx, gy) > STRUCTURE_GRADIENT).astype(np.uint8)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (STRUCTURE_MARGIN,) * 2))
    return edges == 0
