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

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from rembg import new_session, remove
from rembg.bg import post_process
from scipy import ndimage  # already a rembg dependency

# rembg's default ("bria-rmbg") is CC BY-NC (non-commercial) and needs
# several GB of RAM per call. BiRefNet-lite is MIT-licensed and much lighter.
REMBG_MODEL = "birefnet-general-lite"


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


def process_image_with_stats(input_path, output_path=None, enhance=None,
                             force_interior=False, force_exterior=False):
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
    """
    if output_path is None:
        stem = os.path.splitext(input_path)[0]
        output_path = f"{stem}_processed.jpg"

    img = load_image(input_path)
    img.thumbnail((MAX_INPUT_SIDE, MAX_INPUT_SIDE), Image.LANCZOS)
    rgb = np.asarray(img).astype(np.float32) / 255.0

    # One model pass. The raw mask drives the shot-type check; exterior shots
    # then get rembg's own post_process (identical to post_process_mask=True).
    raw_mask = np.asarray(remove(img, session=SESSION, only_mask=True).convert("L"))
    stats = _classify(raw_mask)
    alpha = None
    if force_interior:
        stats["shot_type"] = INTERIOR
    elif force_exterior:
        # Studio background only if the car is cut off on at most one side
        # (usually the bottom). Cut off on 2+ sides, a studio cutout would
        # float with straight cut edges, so keep the original background.
        alpha = _firm_mask(raw_mask)
        studio = (alpha >= 128).any() and stats["borders_touched"] <= MAX_STUDIO_BORDERS
        stats["shot_type"] = EXTERIOR if studio else INTERIOR

    if stats["shot_type"] == INTERIOR:
        weights = np.ones(rgb.shape[:2], dtype=bool)
        balanced, corrected = _correct_lighting(rgb, weights)
        if enhance:
            # A real interior is all "car"; an exterior close-up still has a
            # usable car mask, so the enhancement stays on the car.
            if force_interior or not (raw_mask > 127).any():
                region = weights.astype(np.float32)
            else:
                region = _firm_mask(raw_mask).astype(np.float32) / 255.0
            corrected, info = enhance(corrected, region)
            stats.update(info)
        result = _fit_width(_to_image(corrected))
    else:
        if alpha is None:
            alpha = _firm_mask(raw_mask)
        weights = alpha >= 128
        balanced, corrected = _correct_lighting(rgb, weights)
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


def _firm_mask(raw_mask):
    """Post-process, harden to fully opaque/transparent, then feather the
    edge 1-2 px *inwards* so no original background bleeds through."""
    mask = post_process(raw_mask)
    solid = mask >= 128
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
    depth = max(3.0, body_w * 0.018)
    proximity = np.clip(1.0 - (ground_y - bottom) / max(1.0, 0.06 * car_h), 0.0, 1.0)
    proximity = np.where(body, proximity, 0.0)
    below = (ys - (bottom[None, :] - 2)) / depth
    contact = np.clip(1.0 - below, 0.0, 1.0) ** 2 * (below >= 0)
    contact = contact * proximity[None, :]
    contact_img = Image.fromarray((contact * 255).astype(np.uint8), "L")
    contact_img = contact_img.filter(ImageFilter.GaussianBlur(max(1.0, body_w * 0.004)))
    contact = np.asarray(contact_img, dtype=np.float32) / 255.0 * 0.62

    # Ambient shadow: wide soft ellipse on the ground line.
    cx = (left + right) / 2
    ew, eh = body_w * 0.53, max(2.0, body_w * 0.045)
    amb_img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(amb_img).ellipse((cx - ew, ground_y - eh, cx + ew, ground_y + eh), fill=255)
    amb_img = amb_img.filter(ImageFilter.GaussianBlur(max(1.0, body_w * 0.03)))
    ambient = np.asarray(amb_img, dtype=np.float32) / 255.0 * 0.30

    mask = 1.0 - (1.0 - contact) * (1.0 - ambient)
    arr = np.asarray(bg, dtype=np.float32) * (1.0 - mask[..., None])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
