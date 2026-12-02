"""Reconditioning target images.

make_target_image(input_path) -> (output_path, caption)
list_issues(input_path) -> text   (issue list only: Gemini analysis, no image work)

To run the Gemini analysis once and reuse it (the free tier allows about 5
requests a minute): analysis = analyse_photo(path), then
make_target_image_with_info(path, analysis=analysis), issue_list_text(analysis)
and target_caption(analysis, tip, with_issues).

"Gemini locates, OpenCV fixes":

1. A Gemini vision model classifies the photo (exterior / interior / not_car)
   and lists visible cosmetic issues with a type, severity and box_2d
   ([ymin, xmin, ymax, xmax], 0-1000) as strict JSON.
2. Targeted OpenCV fixes run only inside each (padded, feathered) box and
   the car mask (targeted_fixes.py): scratches/scuffs inpainted, muddy
   tyres evened out, dirty paint smoothed and matched to clean paint.
   Dents and broken parts are never edited; the caption says "needs repair".
3. The general detailing pass (detailing.py) runs inside the car mask.
4. pipeline.py applies the studio background and shadow to exteriors where
   the car touches at most one image edge; exteriors cut off on 2+ sides and
   interiors keep their background and their original aspect ratio (no crop).
5. A small "Target preview" label is stamped in the bottom-right corner.

If the analysis fails, step 2 is skipped (detailing only) and the pipeline's
own mask check decides exterior vs close-up.

Uses the Gemini Interactions REST API (checked against the docs at
aistudio.google.com/docs, API revision 2026-05-20) via `requests`.
"""

import base64
import io
import json
import os
import re
import time

import numpy as np
import requests
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont, ImageOps

from detailing import detail
from targeted_fixes import EDITABLE, apply_fixes

# pipeline.py (rembg, onnxruntime, scipy) is imported inside the functions
# that build images, so list_issues() and the webhook modules don't load it.

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
API_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
API_REVISION = "2026-05-20"

# Analysis models, tried in order. gemini-3.5-flash-lite: stable, light,
# image input + structured outputs. gemini-4-hydrogen: fallback.
VISION_MODELS = ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]

ANALYSIS_TIMEOUT = 60
# Fine-scratch inpainting in the detailing step. Off by default: it is
# conservative, but it does alter pixels on the paint.
SCRATCH_REDUCTION = False

# Retry policy for overload (503) / rate limit (429).
BACKOFF_503 = [2, 4, 8]  # seconds before retry 1, 2, 3
DEFAULT_429_WAIT = 15  # if the error doesn't say how long to wait
MAX_429_WAIT = 90  # never block longer than this on one wait
RETRYABLE = {429, 500, 502, 503, 504}
LABEL_TEXT = "Target preview"
NATURAL_LABEL = "Target preview (natural lighting)"  # caption only; the image label stays LABEL_TEXT
NOT_CAR_MESSAGE = (
    "This doesn't look like a car photo. Please send a photo of the car "
    "(exterior or interior)."
)

ISSUE_TYPES = ["scratch", "scuff", "dirt_paint", "mud_tyre_wheel", "dent", "broken_part"]
ISSUE_LABELS = {
    "scratch": "Scratch", "scuff": "Scuff", "dirt_paint": "Dirt",
    "mud_tyre_wheel": "Mud on tyre/wheel", "dent": "Dent", "broken_part": "Broken part",
}
MAX_ISSUES = 12  # cap on reported issues; extra ones are dropped, least severe first
# Gemini says where the ground is; the clockwise rotation that puts it at the
# bottom is worked out here (a clockwise turn moves left -> top, right -> bottom).
GROUND_SIDE_ROTATION = {"bottom": 0, "top": 180, "left": 270, "right": 90}
CUT_OFF_TIP = ("Tip: for a full studio target, send a photo showing the whole car, "
               "taken from bumper height.")
TIP_SKIP_REASONS = {"cut off", "mask quality"}  # studio skips that get the tip
BOX_PAD = 0.10  # pad each box by 10% of its size on every side
MIN_BOX_SIZE = 5  # in 0-1000 units; smaller boxes are discarded

ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "shot_type": {
            "type": "string",
            "enum": ["exterior", "interior", "not_car"],
            "description": "exterior: outside of a car (whole or partial). "
            "interior: cabin, seats, dashboard, boot. not_car: anything else.",
        },
        "ground_side": {
            "type": "string",
            "enum": list(GROUND_SIDE_ROTATION),
            "description": "On which side of the image is the ground or the bottom of the "
            "car's wheels?",
        },
        "issues": {
            "type": "array",
            "description": f"Visible cosmetic issues only, at most {MAX_ISSUES}. Empty if none.",
            "maxItems": MAX_ISSUES,
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ISSUE_TYPES},
                    "location": {"type": "string", "description": "e.g. rear bumper, left front door"},
                    "severity": {"type": "string", "enum": ["minor", "moderate", "severe"]},
                    "box_2d": {
                        "type": "array",
                        "description": "[ymin, xmin, ymax, xmax], integers normalised to 0-1000, "
                        "tightly around this one issue.",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
                "required": ["type", "location", "severity", "box_2d"],
            },
        },
    },
    "required": ["shot_type", "ground_side", "issues"],
}

ANALYSIS_PROMPT = f"""You are a meticulous used-car inspector preparing a reconditioning job
sheet for a dealer. Classify the shot, then find every VISIBLE cosmetic defect. Dealers
rely on this list: missing a defect is worse than a long list, so be thorough.

How to inspect (exterior shots): go panel by panel and look closely at each one that is
visible, in this order:
  bonnet; roof and pillars; front bumper; rear bumper / boot lid; each front wing; each
  door (front and rear, left and right); each rear quarter panel; side skirts; mirrors;
  each wheel arch; each tyre and wheel; headlights, tail lights, fog lights; windscreen,
  side windows and rear glass.
For every panel ask: scratches? scuffs? dents? dirt? anything cracked or broken?
Always check every visible tyre, wheel and wheel arch for mud or dirt, and report it if
you can see it. For interiors, go seat by seat, then dashboard, steering wheel, door cards,
carpets and headlining.

Issue types:
- scratch: thin line marks in the paint or clear coat. Report EACH scratch separately
  with its own tight box. If many fine scratches sit in one small patch, one box
  around that patch is fine; scratches on different panels are always separate issues.
- scuff: rubbed / abraded patch of paint or plastic (e.g. bumper corners)
- dirt_paint: dust, dirt, mud splashes, water spots or droppings on painted panels (for
  interiors: stains or dirt on seats, dashboard, carpets)
- mud_tyre_wheel: mud or dirt on tyres, wheels or the black wheel-arch liners/cladding
- dent: deformed panel
- broken_part: cracked, broken or missing light, mirror, bumper, trim, glass (for
  interiors: tears, cracks, broken parts)

Report up to {MAX_ISSUES} issues. If there are more, keep the most severe ones.

ground_side: on which side of the image is the ground or the bottom of the car's wheels:
bottom, top, left or right? Answer for the image exactly as given. For a normal upright
photo this is "bottom"; a slightly tilted camera is still "bottom". For interiors, use
the side where the floor / carpets are.

box_2d is [ymin, xmin, ymax, xmax] with integer coordinates normalised to 0-1000
(0,0 = top-left of the image AS GIVEN, before any rotation).
Boxes must be TIGHT around the defect itself, with only a small margin: box the
scratch, not the door; the muddy part of the tyre, not the whole corner of the car.
A loose box is worse than a tight one, because the fix is applied inside the box.

Only report what you can actually see. Do not guess hidden damage. Reflections of the
sky, buildings or trees on glossy paint are NOT defects, and neither are panel gaps,
badges, trim lines or design creases. No cost estimates."""


class RefurbError(Exception):
    """Raised with a message that is safe to show to the user."""


# Default for the `analysis` argument: run the Gemini analysis in the call.
ANALYSE = object()


def make_target_image(input_path, output_path=None, with_issues=True, analysis=ANALYSE,
                      keep_background=False):
    """Return (output_path, caption). output_path is None for non-car photos.

    By default the result is written next to the input as <name>_target.jpg
    (<name>_natural.jpg with keep_background, so the two never overwrite
    each other).
    with_issues=False gives the short caption "Target preview." (plus the
    cut-off tip when it applies) instead of the issue list. `analysis` and
    `keep_background`: see make_target_image_with_info.
    """
    output_path, caption, _ = make_target_image_with_info(input_path, output_path,
                                                          with_issues=with_issues,
                                                          analysis=analysis,
                                                          keep_background=keep_background)
    return output_path, caption


def analyse_photo(input_path):
    """Run the Gemini analysis once on the upright photo. Returns the analysis
    dict (shot_type, ground_side, rotation, issues; boxes in the frame Gemini
    saw), or None if it is unavailable (no API key, service error). Never
    raises RefurbError, so callers can carry on without it."""
    img = ImageOps.exif_transpose(Image.open(input_path)).convert("RGB")  # as pipeline.load_image
    try:
        if not GEMINI_API_KEY:
            raise RefurbError("GEMINI_API_KEY is not set")
        return _analyse(_to_jpeg_bytes(img))
    except RefurbError as exc:
        print(f"[refurb] analysis unavailable: {exc}")
        return None


def issue_list_text(analysis):
    """The standalone issue list message for an analyse_photo() result
    (None -> "Issue list unavailable ...")."""
    if analysis is None:
        return _caption(None, target=False)
    if analysis["shot_type"] == "not_car":
        return NOT_CAR_MESSAGE
    return _caption(analysis["issues"], target=False)


def target_caption(analysis, tip=None, with_issues=True, natural=False):
    """Caption for a target image built from `analysis` (None if it was
    unavailable): the issue list, or the short caption if not with_issues.
    natural=True words it for the natural-lighting target (original
    background kept on purpose), which never gets the cut-off tip."""
    label = NATURAL_LABEL if natural else LABEL_TEXT
    if natural:
        tip = None
    if not with_issues:
        return _short_caption(tip, label=label)
    return _caption(analysis["issues"] if analysis else None, tip=tip, label=label)


def list_issues(input_path):
    """Issue list only, as message text: the Gemini analysis without
    background removal, OpenCV fixes or the studio background. An analysis
    failure does not raise: the text then says the list is unavailable."""
    return issue_list_text(analyse_photo(input_path))


def make_target_image_with_info(input_path, output_path=None, scratch_reduction=None,
                                with_issues=True, analysis=ANALYSE, keep_background=False):
    """Like make_target_image, plus an info dict for review:
    gemini_shot_type (None if analysis was unavailable), pipeline_shot_type,
    issues (validated, with normalised "box_2d"), fixes (what each targeted
    fix did), scratches_filled (generic detailing scratch pass), tip (the
    cut-off tip for the caption, or None) and background ("studio" or
    "original": what the image actually got).

    analysis: an analyse_photo() result to reuse (None = unavailable, build
    without it); by default the analysis is run here.
    keep_background: the natural-lighting target: the photo keeps its own
    lighting (no white-balance / exposure correction, no detail() pass) and
    only the targeted fixes run inside Gemini's boxes on the car; no studio
    background, cutout or shadow; the original background and framing are
    kept. Caption "Target preview (natural lighting)." and never the
    cut-off tip."""
    from pipeline import load_image, process_image_with_stats

    if scratch_reduction is None:
        scratch_reduction = SCRATCH_REDUCTION

    if analysis is ANALYSE:
        analysis = analyse_photo(input_path)
    if analysis is not None:
        shot_type, rotation = analysis["shot_type"], analysis["rotation"]
        ground_side = analysis["ground_side"]
        # Boxes come in the frame Gemini saw; move them into the upright frame
        # that the pipeline will process.
        issues = [{**i, "box_2d": rotate_box(i["box_2d"], rotation)} for i in analysis["issues"]]
        gemini_shot = shot_type
    else:
        # Don't fail the job: detailing only, caption says no issue list.
        print("[refurb] no analysis, continuing without it")
        shot_type, issues, gemini_shot, rotation, ground_side = None, None, None, 0, None
    if shot_type == "not_car":
        return None, NOT_CAR_MESSAGE, {"gemini_shot_type": "not_car", "issues": issues or [],
                                       "rotation": rotation, "ground_side": ground_side,
                                       "tip": None}

    if output_path is None:
        suffix = "_natural.jpg" if keep_background else "_target.jpg"
        output_path = f"{os.path.splitext(input_path)[0]}{suffix}"

    fixes_log = []

    def enhance(rgb, alpha):
        info = {}
        if issues:
            h, w = alpha.shape  # boxes are normalised, so any scale works
            located = []
            for issue in issues:
                located.append({**issue, "box": box_to_pixels(issue["box_2d"], w, h)})
            rgb, applied = apply_fixes(rgb, alpha, located)
            fixes_log.extend(applied)
        if keep_background:
            # Natural lighting: the targeted fixes only, no general detailing
            # pass (CLAHE, denoise, vibrance, gloss), so the photo keeps its
            # own light and colour.
            return rgb, info
        # Generic scratch pass is for paint; upholstery texture would trigger it.
        rgb, detail_info = detail(rgb, alpha,
                                  scratch_reduction=scratch_reduction and shot_type != "interior")
        info.update(detail_info)
        return rgb, info

    # Gemini's shot type wins: exteriors get the studio background if the car
    # touches at most one edge, interiors never do. Without analysis the
    # pipeline's mask check decides.
    _, stats = process_image_with_stats(
        input_path, output_path, enhance=enhance,
        force_interior=(shot_type == "interior"), force_exterior=(shot_type == "exterior"),
        rotate=rotation, keep_background=keep_background,
        correct_lighting=not keep_background,
    )
    _add_label(load_image(output_path)).save(output_path, "JPEG", quality=92, optimize=True)

    info = {
        "gemini_shot_type": gemini_shot,
        "pipeline_shot_type": stats["shot_type"],
        "ground_side": ground_side,
        "rotation": rotation,
        "mask_largest_frac": stats["mask_largest_frac"],
        "mask_solidity": stats["mask_solidity"],
        "studio_skipped": stats.get("studio_skipped"),
        "background": stats.get("background"),
        "issues": issues or [],  # box_2d in the upright (rotated) frame
        "fixes": fixes_log,
        "scratches_filled": stats.get("scratches_filled", 0),
    }
    # Exterior that couldn't get a studio background because the photo cuts
    # the car off (or the cutout was unreliable, which in practice is mostly
    # cut-off close-ups): tell the sender how to get a full studio target.
    tip = CUT_OFF_TIP if (shot_type == "exterior" and not keep_background
                          and info["studio_skipped"] in TIP_SKIP_REASONS) else None
    info["tip"] = tip
    label = NATURAL_LABEL if keep_background else LABEL_TEXT
    caption = (_caption(issues, tip=tip, label=label) if with_issues
               else _short_caption(tip, label=label))
    return output_path, caption, info


def rotate_box(box_2d, degrees_cw):
    """Map a normalised [ymin, xmin, ymax, xmax] box through a clockwise
    rotation of the image by 0/90/180/270 degrees."""
    ymin, xmin, ymax, xmax = box_2d
    if degrees_cw == 90:  # (x, y) -> (1000 - y, x)
        return [xmin, 1000 - ymax, xmax, 1000 - ymin]
    if degrees_cw == 180:  # (x, y) -> (1000 - x, 1000 - y)
        return [1000 - ymax, 1000 - xmax, 1000 - ymin, 1000 - xmin]
    if degrees_cw == 270:  # (x, y) -> (y, 1000 - x)
        return [1000 - xmax, ymin, 1000 - xmin, ymax]
    return list(box_2d)


def box_to_pixels(box_2d, width, height, pad=BOX_PAD):
    """[ymin, xmin, ymax, xmax] in 0-1000 -> padded pixel box (x0, y0, x1, y1)
    on an image of the given size, clamped to the image."""
    ymin, xmin, ymax, xmax = box_2d
    bw, bh = xmax - xmin, ymax - ymin
    xmin, xmax = xmin - pad * bw, xmax + pad * bw
    ymin, ymax = ymin - pad * bh, ymax + pad * bh
    x0 = int(np.floor(max(0.0, xmin) / 1000 * width))
    y0 = int(np.floor(max(0.0, ymin) / 1000 * height))
    x1 = int(np.ceil(min(1000.0, xmax) / 1000 * width))
    y1 = int(np.ceil(min(1000.0, ymax) / 1000 * height))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def _validate_box(box):
    """Return [ymin, xmin, ymax, xmax] as ints in 0-1000, or None if unusable."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        vals = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    if any(not np.isfinite(v) for v in vals):
        return None
    ymin, xmin, ymax, xmax = (int(round(min(1000.0, max(0.0, v)))) for v in vals)
    if ymax - ymin < MIN_BOX_SIZE or xmax - xmin < MIN_BOX_SIZE:
        return None
    return [ymin, xmin, ymax, xmax]


BOX_COLOURS = {
    "scratch": (230, 40, 40), "scuff": (255, 140, 0), "dirt_paint": (200, 170, 0),
    "mud_tyre_wheel": (150, 90, 40), "dent": (40, 120, 255), "broken_part": (170, 40, 200),
}


def save_debug_boxes(input_path, issues, path, rotation=0):
    """Draw Gemini's boxes (solid) and the padded fix region (thin) with
    "type severity" labels on the EXIF-corrected original, rotated upright
    the same way as the processed image (issues' boxes are in that frame)."""
    from pipeline import load_image, rotate_image

    img = rotate_image(load_image(input_path), rotation)
    w, h = img.size
    draw = ImageDraw.Draw(img)
    size = max(12, round(w * 0.018))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:
        font = ImageFont.load_default()
    thick = max(2, round(w / 400))
    for n, issue in enumerate(issues or [], 1):
        colour = BOX_COLOURS.get(issue["type"], (255, 255, 255))
        ymin, xmin, ymax, xmax = issue["box_2d"]
        raw = (xmin / 1000 * w, ymin / 1000 * h, xmax / 1000 * w, ymax / 1000 * h)
        draw.rectangle(box_to_pixels(issue["box_2d"], w, h), outline=colour, width=1)
        draw.rectangle(raw, outline=colour, width=thick)
        label = f"{n}. {issue['type']} {issue['severity']}".strip()
        l, t, r, b = draw.textbbox((0, 0), label, font=font)
        tx, ty = raw[0], max(0, raw[1] - (b - t) - 6)
        draw.rectangle((tx, ty, tx + r - l + 6, ty + b - t + 6), fill=colour)
        draw.text((tx + 3 - l, ty + 3 - t), label, font=font, fill=(255, 255, 255))
    if not issues:
        draw.text((10, 10), "no issues located", font=font, fill=(255, 0, 0))
    img.save(path, "JPEG", quality=90)
    return path


# --- Gemini calls -----------------------------------------------------------


def _analyse(jpeg):
    body = {
        "input": [
            {"type": "text", "text": ANALYSIS_PROMPT},
            {"type": "image", "mime_type": "image/jpeg", "data": _b64(jpeg)},
        ],
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": ANALYSIS_SCHEMA,
        },
    }
    data = _call(VISION_MODELS, body, ANALYSIS_TIMEOUT, "analyse the photo")
    text = _output_text(data)
    try:
        result = json.loads(text)
    except (TypeError, ValueError):
        raise RefurbError("Couldn't analyse the photo (unexpected response). Please try again.")

    shot_type = result.get("shot_type")
    if shot_type not in ("exterior", "interior", "not_car"):
        raise RefurbError("Couldn't analyse the photo (unexpected response). Please try again.")
    issues = []
    for item in result.get("issues") or []:
        if not isinstance(item, dict) or item.get("type") not in ISSUE_TYPES:
            print(f"[refurb] dropping issue with unknown type: {item!r}")
            continue
        box = _validate_box(item.get("box_2d"))
        if box is None:
            print(f"[refurb] dropping issue with invalid box: {item!r}")
            continue
        severity = str(item.get("severity", "")).strip()
        issues.append({
            "type": item["type"],
            "location": str(item.get("location", "")).strip(),
            "severity": severity if severity in ("minor", "moderate", "severe") else "",
            "box_2d": box,
        })
    if len(issues) > MAX_ISSUES:
        # Keep the most severe; stable sort keeps Gemini's order within a severity.
        rank = {"severe": 0, "moderate": 1, "minor": 2, "": 3}
        print(f"[refurb] {len(issues)} issues returned, keeping the {MAX_ISSUES} most severe")
        issues = sorted(issues, key=lambda i: rank[i["severity"]])[:MAX_ISSUES]
    ground_side = result.get("ground_side")
    if ground_side not in GROUND_SIDE_ROTATION:
        print(f"[refurb] invalid ground_side {ground_side!r}; assuming upright")
        ground_side = "bottom"
    rotation = GROUND_SIDE_ROTATION[ground_side]
    print(f"[refurb] ground_side={ground_side} -> rotate {rotation} deg clockwise")
    return {"shot_type": shot_type, "ground_side": ground_side, "rotation": rotation,
            "issues": issues}


def _call(models, body, timeout, action):
    """POST `body` to the first model that answers.

    Each round tries every model in order; a 429 / 503 / 5xx / timeout from
    one model moves straight on to the next. If a whole round fails, wait and
    retry (up to len(BACKOFF_503) more rounds): on 429 for the number of
    seconds the error asks for ("retry in Ns"), on 503 and other transient
    errors with exponential backoff (2 s, 4 s, 8 s). If both happened, wait
    for whichever model should be available first.
    """
    last = f"Couldn't {action}."
    for rnd in range(len(BACKOFF_503) + 1):
        waits = []
        for model in models:
            try:
                return _post_once(model, body, timeout, action)
            except _Retryable as exc:
                last = exc.message
                print(f"[refurb] {model}: {exc.message}")
                if exc.retry_after is not None:
                    waits.append(min(exc.retry_after, MAX_429_WAIT))
                elif rnd < len(BACKOFF_503):
                    waits.append(BACKOFF_503[rnd])
            except _TryNextModel as exc:
                last = exc.message
                print(f"[refurb] {model}: {exc.message}")
        if not waits or rnd == len(BACKOFF_503):
            break
        delay = min(waits)
        print(f"[refurb] all models busy for '{action}'; retrying in {delay:g}s")
        time.sleep(delay)
    raise RefurbError(last)


class _Retryable(Exception):
    def __init__(self, message, retry_after=None):
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after  # seconds, for 429


class _TryNextModel(Exception):
    """Non-transient for this model (e.g. model not found); others may work."""

    def __init__(self, message):
        super().__init__(message)
        self.message = message


def _post_once(model, body, timeout, action):
    headers = {
        "x-goog-api-key": GEMINI_API_KEY,
        "Api-Revision": API_REVISION,
        "Content-Type": "application/json",
    }
    try:
        r = requests.post(API_URL, headers=headers, json={"model": model, **body}, timeout=timeout)
    except requests.Timeout:
        raise _Retryable(f"Couldn't {action}: the image service timed out.")
    except requests.RequestException:
        raise _Retryable(f"Couldn't {action}: the image service is unreachable.")

    if r.ok:
        try:
            data = r.json()
        except ValueError:
            raise _TryNextModel(f"Couldn't {action}: unreadable response from the image service.")
        status = data.get("status")
        if status in (None, "completed"):
            return data
        detail = "; ".join(e.get("message", "") for e in data.get("errors") or [])
        raise _TryNextModel(f"Couldn't {action} (status: {status}). {detail}".strip())

    msg = _error_message(r)
    if r.status_code in (401, 403):
        print(f"[refurb] {model}: {r.status_code} {msg}")
        raise RefurbError("Image service rejected the API key. Check GEMINI_API_KEY.")
    if r.status_code == 429:
        wait = _retry_after(r, msg)
        raise _Retryable(
            f"Couldn't {action}: rate limit reached (429), retry in {wait:g}s. {msg}",
            retry_after=wait,
        )
    if r.status_code in RETRYABLE:
        raise _Retryable(f"Couldn't {action}: service overloaded ({r.status_code}). {msg}")
    raise _TryNextModel(f"Couldn't {action}: {r.status_code} {msg}")


def _retry_after(r, msg):
    """Seconds to wait after a 429: the "retry in Ns" text, RetryInfo's
    retryDelay, or the Retry-After header, else a default."""
    m = re.search(r"retry in\s+([\d.]+)\s*(ms|s)\b", msg or "", re.IGNORECASE)
    if m:
        value = float(m.group(1))
        return value / 1000 if m.group(2).lower() == "ms" else value
    try:
        for d in (r.json().get("error") or {}).get("details") or []:
            delay = d.get("retryDelay")
            if isinstance(delay, str) and delay.endswith("s"):
                return float(delay[:-1])
    except (ValueError, AttributeError):
        pass
    header = r.headers.get("Retry-After")
    if header and header.strip().replace(".", "", 1).isdigit():
        return float(header)
    return float(DEFAULT_429_WAIT)


def _error_message(r):
    try:
        err = r.json()
        if isinstance(err.get("error"), dict):
            return err["error"].get("message") or r.reason
        if err.get("errors"):
            return err["errors"][0].get("message") or r.reason
    except ValueError:
        pass
    return r.reason or f"HTTP {r.status_code}"


def _content_blocks(data):
    for step in data.get("steps") or []:
        if step.get("type") == "model_output":
            yield from step.get("content") or []


def _output_text(data):
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    texts = [b.get("text", "") for b in _content_blocks(data) if b.get("type") == "text"]
    return "".join(texts) or None


# --- helpers ----------------------------------------------------------------


def _to_jpeg_bytes(img, max_side=2048):
    img = img.copy()
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _b64(raw):
    return base64.b64encode(raw).decode("ascii")


def _add_label(img):
    """Small semi-transparent pill with white text, bottom-right corner."""
    img = img.convert("RGBA")
    w, h = img.size
    size = max(12, round(w * 0.018))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        font = ImageFont.load_default()
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    left, top, right, bottom = draw.textbbox((0, 0), LABEL_TEXT, font=font)
    tw, th = right - left, bottom - top
    pad_x, pad_y, margin = round(size * 0.6), round(size * 0.35), round(size * 0.9)
    x1, y1 = w - margin, h - margin
    x0, y0 = x1 - tw - 2 * pad_x, y1 - th - 2 * pad_y
    draw.rounded_rectangle((x0, y0, x1, y1), radius=(y1 - y0) // 2, fill=(0, 0, 0, 90))
    draw.text((x0 + pad_x - left, y0 + pad_y - top), LABEL_TEXT, font=font, fill=(255, 255, 255, 220))
    return Image.alpha_composite(img, overlay).convert("RGB")


def _short_caption(tip=None, label=LABEL_TEXT):
    """Caption for a target image sent without the issue list."""
    return f"{label}." + (f"\n\n{tip}" if tip else "")


def _caption(issues, limit=1500, tip=None, target=True, label=LABEL_TEXT):
    """Caption text; `tip` (if any) goes on its own line at the end and is
    never cut off by the WhatsApp length limit. target=False words it as a
    standalone issue list (no target image goes with it)."""
    suffix = f"\n\n{tip}" if tip else ""
    limit -= len(suffix)
    prefix = f"{label}. " if target else ""
    if issues is None:  # analysis step failed
        text = (f"{prefix}Issue list unavailable (the inspection service didn't "
                "respond). Please inspect the car manually.")
    elif not issues:
        text = f"{prefix}No visible cosmetic issues found."
    else:
        lines = [f"{label}. To reach this, fix:" if target
                 else "Fix before reconditioning:"]
        for i in issues:
            where = f", {i['location']}" if i["location"] else ""
            sev = f" [{i['severity']}]" if i["severity"] else ""
            if i["type"] in EDITABLE:
                repair = ""
            elif target:
                repair = ": needs repair (not shown fixed)"
            else:
                repair = ": needs repair"
            lines.append(f"- {ISSUE_LABELS.get(i['type'], i['type'])}{where}{sev}{repair}")
        text = "\n".join(lines)
    if len(text) > limit:  # WhatsApp body limit
        text = text[: limit - 3].rstrip() + "..."
    return text + suffix
