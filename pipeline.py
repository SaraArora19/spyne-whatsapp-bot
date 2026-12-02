"""Car listing photo pipeline.

Exterior shots: cutout -> gentle lighting correction -> studio background
with a grounded shadow, 4:3. Interior / close-up shots (and exteriors cut
off on 2+ sides): gentle lighting correction on the original photo, original
background and aspect ratio kept, nothing cropped.

This module itself never retouches the car: no smoothing, no inpainting, no
local edits. Retouching only happens through the optional `enhance` hook
(used by refurb.py for reconditioning target previews).
"""

import os

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from rembg import new_session, remove
from rembg.bg import post_process
from scipy import ndimage  # already a rembg dependency

# rembg's default ("bria-rmbg") is CC BY-NC (non-commercial) and needs
# several GB of RAM per call. Compared on the samples (samples/compare/):
# isnet-general-use kept the tyre corner and mirrors that birefnet-general-lite
# trimmed, and runs ~1 s/image vs ~8 s on this CPU.
REMBG_MODEL = "isnet-general-use"

# Mask shaping (fractions of the car's bounding-box height).
BOTTOM_BAND = 0.30  # bottom 30% of the car: lower alpha threshold (dark tyres)
ALPHA_THRESHOLD = 128  # 0.5
BOTTOM_ALPHA_THRESHOLD = 64  # 0.25
# Edge recovery (bright, reflective edges the model shaves off).
EDGE_BAND_PX = 10  # within this distance of the boundary...
EDGE_ALPHA_THRESHOLD = 77  # ...accept alpha >= 0.3
EDGE_GROW_PX = 3  # colour-checked growth, at most this many px
EDGE_COLOUR_WINDOW = 15  # px window for the local car / background colour
# Ground-shadow removal inside the bottom band.
SHADOW_DARK_FACTOR = 0.75  # darker than 75% of the lit ground's brightness
SHADOW_MAX_SAT = 110  # HSV S (0..255); shadow on ground is greyish/dull
SHADOW_MAX_TEXTURE = 7.0  # local std of L (7x7); paint/shadow are smooth
TYRE_MIN_TEXTURE = 11.0  # dark AND textured (tread, sidewall) = tyre: protected
TYRE_PROTECT_PX = 15  # dilation around tyre pixels that is never removed
SHADOW_MAX_DELTA_E = 22.0  # must match the shadowed ground just outside the mask


def _session_options():
    # Without this, onnxruntime's memory arena keeps growing and the second
    # inference in a long-running process fails with "bad allocation".
    opts = ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    return opts


# Created once at import; loading the ONNX model is the slow part.
SESSION = new_session(REMBG_MODEL, sess_opts=_session_options())

MAX_WIDTH = 1600
ASPECT = 4 / 3
PAD_X = 0.08  # fraction of canvas width on each side
PAD_Y = 0.12  # fraction of canvas height top/bottom (room for the shadow)
MAX_INPUT_SIDE = 2400
JPEG_QUALITY = 92

# Shot-type thresholds (evaluated on the raw rembg mask).
BORDER_TOUCH_FRACTION = 0.01  # a border counts as touched if >1% of it is foreground
MAX_COVERAGE = 0.70
# A whole car rarely fills less than this; a tiny foreground usually means the
# model picked out one object (a seat, a mirror) in an interior/detail shot.
MIN_COVERAGE = 0.15
MAX_SEMI_TRANSPARENT = 0.25
# Exterior shots get the studio background only if the car touches at most
# this many image edges.
MAX_STUDIO_BORDERS = 1
# Mask-quality gate for the studio background.
MIN_LARGEST_COMPONENT = 0.90  # largest piece >= 90% of the mask area
MIN_SOLIDITY = 0.75  # largest piece's area / its convex-hull area

# Studio shadow (30% lighter and softer than the first version).
CONTACT_OPACITY = 0.43
CONTACT_DEPTH = 0.024  # fall-off below the car, fraction of body width
CONTACT_BLUR = 0.006
AMBIENT_OPACITY = 0.21
AMBIENT_HEIGHT = 0.05
AMBIENT_BLUR = 0.045

EXTERIOR = "exterior"
INTERIOR = "interior/close-up"


def process_image(input_path, output_path=None):
    """Process a car photo and return the path of the resulting JPEG."""
    return process_image_with_stats(input_path, output_path)[0]


def load_image(path):
    """Open an image upright: EXIF orientation applied immediately, RGB.
    Every image the bot reads goes through here, so pixel coordinates
    (e.g. Gemini's boxes) always refer to the upright image."""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


_ROTATIONS = {90: Image.Transpose.ROTATE_270, 180: Image.Transpose.ROTATE_180,
              270: Image.Transpose.ROTATE_90}  # PIL's ROTATE_n is counter-clockwise


def rotate_image(img, degrees_cw):
    """Rotate clockwise by 0/90/180/270 (for photos with no EXIF tag that
    were still taken sideways or upside down)."""
    return img.transpose(_ROTATIONS[degrees_cw]) if degrees_cw in _ROTATIONS else img


def process_image_with_stats(input_path, output_path=None, enhance=None,
                             force_interior=False, force_exterior=False, rotate=0,
                             keep_background=False, correct_lighting=True):
    """Like process_image, but also returns a stats dict:
    shot_type, borders_touched, cut_at_bottom, coverage, semi_transparent,
    and mean HSV saturation of the car pixels: sat_before (original),
    sat_after_wb (after white balance), sat_after (after exposure too).

    enhance: optional fn(rgb float HxWx3 in [0,1], alpha float HxW in [0,1])
        -> (rgb, info dict). Called after the lighting correction with the
        car mask (all ones for interior/close-up shots); info is merged into
        the stats. Used by the reconditioning "detailing" step.
    force_interior: skip background replacement regardless of the mask
        check (e.g. when a vision model already said it's an interior).
    force_exterior: the vision model said exterior, so skip the coverage /
        semi-transparency checks. The studio background is applied if the car
        touches at most MAX_STUDIO_BORDERS image edges; otherwise (or with no
        car mask) the original background is kept, with the enhancement
        still limited to the car mask.
    rotate: clockwise degrees (0/90/180/270) applied right after loading,
        e.g. from the vision model's "rotation" field.
    keep_background: never apply the studio background (no cutout, no
        shadow, no crop): the original background and framing are kept, as
        when the studio is skipped. Unlike force_interior, the shot is still
        classified as usual and the enhancement stays limited to the car mask
        for exteriors. An exterior that would have got the studio has
        stats["studio_skipped"] = "requested".
    correct_lighting: False skips the white-balance / exposure correction
        (_correct_lighting), so the photo keeps its own lighting; `enhance`
        then gets the original pixels. stats["lighting_corrected"] says
        which. Used with keep_background for the natural-lighting target.

    Any exterior also has to pass the mask-quality gate (largest component
    >= MIN_LARGEST_COMPONENT of the mask, solidity >= MIN_SOLIDITY, at most
    MAX_SEMI_TRANSPARENT of the mask semi-transparent) to get the studio
    background; otherwise the original background is kept.
    stats["studio_skipped"] says why: "cut off", "mask quality", "no car mask"
    or "requested" (keep_background). stats["background"] is "studio" or
    "original": what the output actually has.
    """
    if output_path is None:
        stem = os.path.splitext(input_path)[0]
        output_path = f"{stem}_processed.jpg"

    img = rotate_image(load_image(input_path), rotate)
    img.thumbnail((MAX_INPUT_SIDE, MAX_INPUT_SIDE), Image.LANCZOS)
    rgb = np.asarray(img).astype(np.float32) / 255.0

    # One model pass. The raw mask drives the shot-type check; exterior shots
    # then get rembg's own post_process (identical to post_process_mask=True).
    raw_mask = np.asarray(remove(img, session=SESSION, only_mask=True).convert("L"))
    stats = _classify(raw_mask)
    stats["rotation"] = rotate
    solid = _solid_mask(raw_mask, np.asarray(img))
    stats.update(_mask_quality(solid))
    # A mask the model wasn't sure about (lots of semi-transparent pixels) is
    # unreliable as a cutout even when its shape looks fine.
    stats["mask_ok"] = stats["mask_ok"] and stats["semi_transparent"] <= MAX_SEMI_TRANSPARENT
    alpha = None
    if force_interior:
        stats["shot_type"] = INTERIOR
    elif force_exterior:
        # Studio background only if the car is cut off on at most one side
        # (usually the bottom). Cut off on 2+ sides, a studio cutout would
        # float with straight cut edges, so keep the original background.
        alpha = _finish_mask(solid)
        if not (alpha >= 128).any():
            stats["shot_type"] = INTERIOR
            stats["studio_skipped"] = "no car mask"
        elif stats["borders_touched"] > MAX_STUDIO_BORDERS:
            stats["shot_type"] = INTERIOR
            stats["studio_skipped"] = "cut off"
        else:
            stats["shot_type"] = EXTERIOR
    # Quality gate: a fragmented or ragged mask would make a bad cutout, so
    # keep the original background instead of a studio composite.
    if stats["shot_type"] == EXTERIOR and not stats["mask_ok"]:
        stats["shot_type"] = INTERIOR
        stats["studio_skipped"] = "mask quality"

    studio = stats["shot_type"] == EXTERIOR
    if studio and keep_background:
        studio = False
        stats["studio_skipped"] = "requested"
    stats["background"] = "studio" if studio else "original"

    stats["lighting_corrected"] = bool(correct_lighting)

    def lighting(weights):
        if correct_lighting:
            return _correct_lighting(rgb, weights)
        return rgb, rgb  # the photo's own lighting

    if not studio:
        weights = np.ones(rgb.shape[:2], dtype=bool)
        balanced, corrected = lighting(weights)
        if enhance:
            # A real interior is all "car"; an exterior close-up still has a
            # usable car mask, so the enhancement stays on the car.
            if force_interior or not solid.any():
                region = weights.astype(np.float32)
            else:
                region = (alpha if alpha is not None else _finish_mask(solid)).astype(np.float32) / 255.0
            corrected, info = enhance(corrected, region)
            stats.update(info)
        result = _fit_width(_to_image(corrected))
    else:
        if alpha is None:
            alpha = _finish_mask(solid)
        weights = alpha >= 128
        balanced, corrected = lighting(weights)
        if enhance:
            corrected, info = enhance(corrected, alpha.astype(np.float32) / 255.0)
            stats.update(info)
        cutout = _to_image(corrected).convert("RGBA")
        cutout.putalpha(Image.fromarray(alpha, "L"))
        car, solid_bottom = _crop_to_subject(cutout)
        result = _compose(car, solid_bottom, stats["cut_at_bottom"])

    stats["sat_before"] = _mean_saturation(rgb, weights)
    stats["sat_after_wb"] = _mean_saturation(balanced, weights)
    stats["sat_after"] = _mean_saturation(corrected, weights)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    result.save(output_path, "JPEG", quality=JPEG_QUALITY, optimize=True)
    return output_path, stats


# --- shot type -----------------------------------------------------------


def _classify(mask):
    a = mask.astype(np.float32) / 255.0
    fg = a > 0.5

    borders = (fg[0, :], fg[-1, :], fg[:, 0], fg[:, -1])
    touched = sum(b.mean() > BORDER_TOUCH_FRACTION for b in borders)
    coverage = float(fg.mean())
    visible = a > 0.1
    semi = (visible & (a < 0.9)).sum() / max(int(visible.sum()), 1)

    interior = (
        touched >= 2
        or coverage > MAX_COVERAGE
        or coverage < MIN_COVERAGE
        or semi > MAX_SEMI_TRANSPARENT
        or not fg.any()
    )
    return {
        "shot_type": INTERIOR if interior else EXTERIOR,
        "borders_touched": int(touched),
        "cut_at_bottom": bool(borders[1].mean() > BORDER_TOUCH_FRACTION),
        "coverage": coverage,
        "semi_transparent": float(semi),
    }


def _firm_mask(raw_mask, rgb=None):
    """Threshold (lower in the bottom band, so dark tyres survive), post-
    process, drop ground shadow (if rgb is given), harden, then feather the
    edge 1-2 px *inwards* so no original background bleeds through."""
    return _finish_mask(_solid_mask(raw_mask, rgb))


def _solid_mask(raw_mask, rgb=None):
    """Binary car mask before speck removal (what the quality gate judges)."""
    solid = post_process(_threshold_mask(raw_mask)) >= 128
    if rgb is not None:
        solid = _recover_edges(solid, raw_mask, rgb)
        solid = _remove_ground_shadow(solid, rgb)
    return solid


def _disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _recover_edges(solid, raw_mask, rgb):
    """Put back thin bright/reflective edges (chrome, headlight rims, lit
    bumper lips) that the model or the hardening shaved off.

    1. Within EDGE_BAND_PX of the boundary, accept alpha >= EDGE_ALPHA_THRESHOLD.
    2. Grow the mask by up to EDGE_GROW_PX, adding a ring pixel only if its
       colour is closer to the car pixels around it than to the background
       around it, so no halo of ground/background is added.
    """
    if not solid.any():
        return solid
    m = solid.astype(np.uint8)
    near = cv2.dilate(m, _disk(EDGE_BAND_PX)) > 0
    solid = solid | (near & (raw_mask >= EDGE_ALPHA_THRESHOLD))

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    k = (EDGE_COLOUR_WINDOW, EDGE_COLOUR_WINDOW)
    for _ in range(EDGE_GROW_PX):  # one pixel at a time, re-judged each step
        inside = solid.astype(np.float32)
        outside = (~solid).astype(np.float32)
        w_in = cv2.blur(inside, k)
        w_out = cv2.blur(outside, k)
        ring = (cv2.dilate(solid.astype(np.uint8), _disk(1)) > 0) & ~solid
        ring &= (w_in > 0.05) & (w_out > 0.05)
        if not ring.any():
            break
        mean_in = cv2.blur(lab * inside[..., None], k) / np.maximum(w_in, 1e-6)[..., None]
        mean_out = cv2.blur(lab * outside[..., None], k) / np.maximum(w_out, 1e-6)[..., None]
        d_in = np.linalg.norm(lab - mean_in, axis=2)
        d_out = np.linalg.norm(lab - mean_out, axis=2)
        add = ring & (d_in < d_out)
        if not add.any():
            break
        solid = solid | add
    return solid


def _mask_quality(solid):
    """Largest connected piece as a share of the whole mask, and its solidity
    (area / convex-hull area). A clean car cutout is one solid blob."""
    if not solid.any():
        return {"mask_largest_frac": 0.0, "mask_solidity": 0.0, "mask_ok": False}
    labels, n = ndimage.label(solid)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    largest = labels == sizes.argmax()
    largest_frac = float(sizes.max() / solid.sum())
    contours, _ = cv2.findContours(largest.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_area = cv2.contourArea(cv2.convexHull(np.vstack(contours)))
    solidity = float(largest.sum() / hull_area) if hull_area > 0 else 0.0
    return {
        "mask_largest_frac": largest_frac,
        "mask_solidity": solidity,
        "mask_ok": largest_frac >= MIN_LARGEST_COMPONENT and solidity >= MIN_SOLIDITY,
    }


def _finish_mask(solid):
    # Drop stray specks: keep only pieces at least 2% the size of the largest.
    labels, n = ndimage.label(solid)
    if n > 1:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        solid = sizes[labels] >= 0.02 * sizes.max()
    mask = np.where(solid, 255, 0).astype(np.uint8)
    m = Image.fromarray(mask, "L").filter(ImageFilter.MinFilter(3))  # pull edge in 1 px
    m = m.filter(ImageFilter.GaussianBlur(1.0))  # ~1-2 px soft edge
    return np.asarray(m)


def _band_start(fg):
    """First row of the bottom BOTTOM_BAND of the foreground's bounding box."""
    rows = np.where(fg.any(axis=1))[0]
    if rows.size == 0:
        return None
    return int(rows[0] + (1.0 - BOTTOM_BAND) * (rows[-1] - rows[0]))


def _threshold_mask(raw_mask):
    """Binary mask: alpha >= 0.5, but >= 0.25 from the bottom band down,
    where tyres in shadow get low confidence from the model."""
    start = _band_start(raw_mask >= ALPHA_THRESHOLD)
    thresh = np.full(raw_mask.shape, ALPHA_THRESHOLD, np.uint8)
    if start is not None:
        thresh[start:] = BOTTOM_ALPHA_THRESHOLD
    return np.where(raw_mask >= thresh, 255, 0).astype(np.uint8)


def _remove_ground_shadow(solid, rgb):
    """Drop ground shadow that the model attached under the bumper.

    In the bottom band, a pixel is shadow-like if it is dark (relative to the
    lit ground), low-saturation and low-texture. Shadow-like regions are
    removed only if they (a) touch the bottom edge of the mask or the image,
    (b) continue as similar-coloured dark ground just outside the mask (so
    black paint, which looks nothing like shadowed tarmac/sand, survives),
    and (c) are not near tyres, which are dark but textured.
    """
    start = _band_start(solid)
    if start is None:
        return solid
    h, w = solid.shape
    band = np.zeros_like(solid)
    band[start:] = True

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    sat = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1]
    mean = cv2.blur(L, (7, 7))
    texture = np.sqrt(np.maximum(cv2.blur(L * L, (7, 7)) - mean * mean, 0))

    ground = band & ~solid
    if ground.sum() < 100:
        return solid  # no visible ground to compare with
    ground_l = float(np.median(L[ground]))
    dark = L < SHADOW_DARK_FACTOR * ground_l

    tyre = band & dark & (texture >= TYRE_MIN_TEXTURE)
    tyre = cv2.dilate(tyre.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TYRE_PROTECT_PX + 1,) * 2)) > 0

    cand = solid & band & dark & (sat <= SHADOW_MAX_SAT) & (texture <= SHADOW_MAX_TEXTURE) & ~tyre
    if not cand.any():
        return solid
    # The mask's bottom boundary: mask pixels with no mask directly below.
    below = np.zeros_like(solid)
    below[:-1] = solid[1:]
    bottom_edge = solid & ~below
    bottom_edge[-1] |= solid[-1]
    # Dark ground just outside the mask = the shadow's continuation.
    outside_dark = ~solid & band & dark

    labels, n = ndimage.label(cand)
    out = solid.copy()
    for i in range(1, n + 1):
        comp = labels == i
        if not (comp & bottom_edge).any():
            continue
        ring = ndimage.binary_dilation(comp, iterations=6) & outside_dark
        if ring.sum() < 20:
            continue  # nothing shadow-like continues outside: keep it
        delta = np.linalg.norm(lab[comp].mean(axis=0) - lab[ring].mean(axis=0))
        if delta <= SHADOW_MAX_DELTA_E:
            out &= ~comp
    return out


# --- colour --------------------------------------------------------------


def _correct_lighting(rgb, weights):
    """Gentle global white balance + exposure. Exposure scales each pixel's
    R, G and B by the same factor, so hue and saturation are unchanged."""
    # White balance: grey-world over the whole scene, clamped to +/-6% per
    # channel and applied at half strength: removes a cast, never re-tints.
    means = rgb.reshape(-1, 3).mean(axis=0)
    gains = np.clip(means.mean() / np.maximum(means, 1e-4), 0.94, 1.06)
    gains = 1.0 + 0.5 * (gains - 1.0)
    out = np.clip(rgb * gains, 0.0, 1.0)
    balanced = out

    # Exposure: gamma on luminance only, nudging the subject's median towards
    # mid-grey, then scale RGB by L'/L (saturation-preserving).
    lum = out @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    median = float(np.clip(np.median(lum[weights]), 0.05, 0.95))
    gamma = float(np.clip(np.log(0.45) / np.log(median), 0.8, 1.25))
    gamma = 1.0 + 0.5 * (gamma - 1.0)
    if abs(gamma - 1.0) > 1e-3:
        safe = np.maximum(lum, 1e-4)
        ratio = np.power(safe, gamma) / safe
        out = out * ratio[..., None]
        # Pull any over-range pixel back as a whole (keeps hue/saturation).
        peak = out.max(axis=2, keepdims=True)
        out = np.where(peak > 1.0, out / np.maximum(peak, 1e-6), out)
    return balanced, out


def _mean_saturation(rgb, weights):
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    valid = weights & (mx > 0.02)  # ignore near-black, where S is noise
    if not valid.any():
        return 0.0
    return float(((mx - mn) / np.maximum(mx, 1e-6))[valid].mean())


def _to_image(rgb):
    return Image.fromarray((np.clip(rgb, 0, 1) * 255.0 + 0.5).astype(np.uint8), "RGB")


# --- layout --------------------------------------------------------------


def _fit_width(img):
    """Keep the original framing and aspect ratio (nothing cropped); only
    scale down to MAX_WIDTH if wider. Never upscales."""
    w, h = img.size
    if w > MAX_WIDTH:
        img = img.resize((MAX_WIDTH, max(1, round(h * MAX_WIDTH / w))), Image.LANCZOS)
    return img


def _crop_to_subject(cutout):
    """Crop to the mask's bounding box. Also return the row (relative to the
    crop) of the lowest solid mask pixel: the bottom of the tyres."""
    alpha = np.asarray(cutout.getchannel("A"))
    rows = np.where((alpha > 0).any(axis=1))[0]
    cols = np.where((alpha > 0).any(axis=0))[0]
    top, bottom = rows[0], rows[-1] + 1
    left, right = cols[0], cols[-1] + 1
    solid_rows = np.where((alpha >= 128).any(axis=1))[0]
    solid_bottom = (solid_rows[-1] + 1 if solid_rows.size else bottom) - top
    return cutout.crop((left, top, right, bottom)), int(solid_bottom)


def _compose(car, solid_bottom, cut_at_bottom=False):
    """Place the car on the studio background.

    If the original photo cut the car off at the bottom (wheels out of
    frame), the cut edge is placed flush with the bottom of the canvas and no
    shadow is drawn, like a real tight crop, instead of a floating bumper.
    """
    cw, ch = car.size
    inner_w = 1.0 - 2 * PAD_X
    inner_h = 1.0 - PAD_Y if cut_at_bottom else 1.0 - 2 * PAD_Y

    # Canvas size the car needs at native resolution for consistent padding.
    native_w = max(cw / inner_w, ch / inner_h * ASPECT)
    if native_w > MAX_WIDTH:
        scale = MAX_WIDTH / native_w
        width = MAX_WIDTH
    else:
        scale = 1.0  # never upscale; shrink the canvas instead
        width = int(round(native_w))
    width -= width % 4
    height = int(round(width / ASPECT))

    if scale != 1.0:
        car = car.resize(
            (max(1, round(cw * scale)), max(1, round(ch * scale))), Image.LANCZOS
        )
        solid_bottom = solid_bottom * car.size[1] / ch
        cw, ch = car.size

    x = (width - cw) // 2
    bg = _studio_background(width, height)
    if cut_at_bottom:
        y = height - ch
    else:
        y = (height - ch) // 2
        car_alpha = np.zeros((height, width), dtype=np.uint8)
        car_alpha[y : y + ch, x : x + cw] = np.asarray(car.getchannel("A"))
        bg = _add_shadow(bg, car_alpha, int(round(y + solid_bottom)))
    bg = bg.convert("RGBA")
    bg.alpha_composite(car, (x, y))
    return bg.convert("RGB")


def _studio_background(width, height):
    """Light-grey vertical gradient with a soft glow behind the subject."""
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    t = ys * ys * (3 - 2 * ys)  # smoothstep
    base = 244.0 - 30.0 * t  # 244 at top -> 214 at bottom
    glow = 8.0 * np.exp(-((xs / 0.9) ** 2 + ((ys - 0.45) / 0.6) ** 2))
    val = base + glow
    val = val + np.random.default_rng(0).uniform(-0.6, 0.6, val.shape)  # anti-banding
    val = np.clip(val, 0, 255).astype(np.uint8)
    return Image.fromarray(np.repeat(val[..., None], 3, axis=2), "RGB")


def _add_shadow(bg, car_alpha, ground_y):
    """Grounded shadow anchored at ground_y (bottom of the car's solid mask).

    * Contact shadow: follows the car's own bottom edge column by column, so
      it touches the tyres / bumper exactly. It is darkest where the car is
      at the ground line and fades out where the underside curves up, the
      way occlusion shadow behaves in a real photo.
    * Ambient shadow: a wide, soft ellipse centred on the ground line.
    """
    h, w = car_alpha.shape
    solid = car_alpha >= 128
    cols = np.where(solid.any(axis=0))[0]
    if cols.size == 0:
        return bg
    ys = np.arange(h)[:, None]
    bottom = np.where(solid.any(axis=0), h - 1 - np.argmax(solid[::-1], axis=0), -1)

    # Body columns only: skip mirrors / spoilers whose underside floats high.
    car_h = ground_y - np.where(solid.any(axis=1))[0][0]
    body = (bottom >= 0) & (ground_y - bottom < 0.22 * car_h)
    body_cols = np.where(body)[0]
    if body_cols.size == 0:
        body_cols = cols
        body = solid.any(axis=0)
    left, right = int(body_cols[0]), int(body_cols[-1])
    body_w = right - left + 1  # plain int: PIL's blur rejects numpy scalars

    # Contact shadow: starts at each column's bottom edge and falls off over a
    # few pixels; its strength drops as that edge rises above the ground line.
    depth = max(3.0, body_w * CONTACT_DEPTH)
    proximity = np.clip(1.0 - (ground_y - bottom) / max(1.0, 0.06 * car_h), 0.0, 1.0)
    proximity = np.where(body, proximity, 0.0)
    below = (ys - (bottom[None, :] - 2)) / depth
    contact = np.clip(1.0 - below, 0.0, 1.0) ** 2 * (below >= 0)
    contact = contact * proximity[None, :]
    contact_img = Image.fromarray((contact * 255).astype(np.uint8), "L")
    contact_img = contact_img.filter(ImageFilter.GaussianBlur(max(1.0, body_w * CONTACT_BLUR)))
    contact = np.asarray(contact_img, dtype=np.float32) / 255.0 * CONTACT_OPACITY

    # Ambient shadow: wide soft ellipse on the ground line.
    cx = (left + right) / 2
    ew, eh = body_w * 0.53, max(2.0, body_w * AMBIENT_HEIGHT)
    amb_img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(amb_img).ellipse((cx - ew, ground_y - eh, cx + ew, ground_y + eh), fill=255)
    amb_img = amb_img.filter(ImageFilter.GaussianBlur(max(1.0, body_w * AMBIENT_BLUR)))
    ambient = np.asarray(amb_img, dtype=np.float32) / 255.0 * AMBIENT_OPACITY

    mask = 1.0 - (1.0 - contact) * (1.0 - ambient)
    arr = np.asarray(bg, dtype=np.float32) * (1.0 - mask[..., None])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
