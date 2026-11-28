"""Car listing photo pipeline: cutout -> gentle correction -> studio background."""

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from rembg import new_session, remove

# Created once at import; loading the ONNX model is the slow part.
SESSION = new_session()

MAX_WIDTH = 1600
ASPECT = 4 / 3
PAD_X = 0.08  # fraction of canvas width on each side
PAD_Y = 0.12  # fraction of canvas height top/bottom (room for the shadow)
MAX_INPUT_SIDE = 2400
JPEG_QUALITY = 92


def process_image(input_path, output_path=None):
    """Process a car photo and return the path of the resulting JPEG.

    If output_path is not given, the result is written next to the input
    as <name>_processed.jpg.
    """
    if output_path is None:
        stem = os.path.splitext(input_path)[0]
        output_path = f"{stem}_processed.jpg"

    img = Image.open(input_path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((MAX_INPUT_SIDE, MAX_INPUT_SIDE), Image.LANCZOS)

    cutout = remove(img, session=SESSION).convert("RGBA")
    cutout = _correct_lighting(img, cutout)
    car = _crop_to_subject(cutout)

    result = _compose(car)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    result.save(output_path, "JPEG", quality=JPEG_QUALITY, optimize=True)
    return output_path


def _correct_lighting(original, cutout):
    """Gentle global white balance + exposure. Same curve for every pixel of
    the car, so hue, paint colour and any damage are preserved."""
    rgba = np.asarray(cutout).astype(np.float32) / 255.0
    rgb, alpha = rgba[..., :3], rgba[..., 3]

    # White balance: grey-world over the whole original scene, clamped to
    # +/-6% per channel and applied at half strength so it only neutralises
    # a colour cast instead of re-tinting the car.
    means = np.asarray(original).reshape(-1, 3).astype(np.float32).mean(axis=0)
    gains = np.clip(means.mean() / np.maximum(means, 1e-3), 0.94, 1.06)
    gains = 1.0 + 0.5 * (gains - 1.0)
    rgb = np.clip(rgb * gains, 0.0, 1.0)

    # Exposure: nudge the car's median luminance towards mid-grey with a gamma
    # curve (keeps blacks black and whites white, never clips highlights).
    car = alpha > 0.5
    if car.any():
        lum = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
        median = float(np.clip(np.median(lum[car]), 0.05, 0.95))
        gamma = np.log(0.45) / np.log(median)
        gamma = float(np.clip(gamma, 0.8, 1.25))
        gamma = 1.0 + 0.5 * (gamma - 1.0)
        rgb = np.power(rgb, gamma)

    out = np.dstack([rgb, alpha])
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), "RGBA")


def _crop_to_subject(cutout):
    alpha = cutout.getchannel("A").point(lambda a: 255 if a > 16 else 0)
    bbox = alpha.getbbox()
    if bbox is None:  # nothing detected: fall back to the full frame
        cutout = cutout.copy()
        cutout.putalpha(255)
        return cutout
    return cutout.crop(bbox)


def _compose(car):
    cw, ch = car.size
    inner_w = 1.0 - 2 * PAD_X
    inner_h = 1.0 - 2 * PAD_Y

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
        cw, ch = car.size

    x = (width - cw) // 2
    y = (height - ch) // 2

    bg = _studio_background(width, height)
    bg = _add_shadow(bg, x, y + ch, cw)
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


def _add_shadow(bg, x, bottom, car_w):
    """Soft elliptical floor shadow plus a tighter contact shadow."""
    w, h = bg.size
    cx = x + car_w / 2
    mask = np.zeros((h, w), dtype=np.float32)

    for rel_w, rel_h, blur, opacity in (
        (0.98, 0.10, 0.035, 0.40),  # wide, soft ambient shadow
        (0.82, 0.03, 0.010, 0.45),  # tight contact shadow at the tyres
    ):
        layer = Image.new("L", (w, h), 0)
        ew, eh = car_w * rel_w / 2, car_w * rel_h / 2
        cy = bottom - eh * 0.35
        ImageDraw.Draw(layer).ellipse((cx - ew, cy - eh, cx + ew, cy + eh), fill=255)
        layer = layer.filter(ImageFilter.GaussianBlur(max(1.0, car_w * blur)))
        mask = np.maximum(mask, np.asarray(layer, dtype=np.float32) / 255.0 * opacity)

    arr = np.asarray(bg, dtype=np.float32) * (1.0 - mask[..., None])
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
