"""Reconditioning target images.

make_target_image(input_path) -> (output_path, caption)

1. A Gemini vision model classifies the photo (exterior / interior / not_car)
   and lists visible cosmetic issues as strict JSON.
2. For car photos, Gemini's image model renders the same car as it should
   look after reconditioning.
3. Exterior results go through pipeline.process_image for the studio
   background and shadow; interiors keep their (edited) background.
4. A small "Target preview" label is stamped in the bottom-right corner.

Uses the Gemini Interactions REST API (checked against the docs at
aistudio.google.com/docs, API revision 2026-05-20) via `requests`.
"""

import base64
import io
import json
import os
import re
import time

import requests
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont, ImageOps

from pipeline import process_image

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
API_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
API_REVISION = "2026-05-20"

# Analysis models, tried in order. gemini-3.5-flash-lite: stable, light,
# image input + structured outputs. gemini-4-hydrogen: fallback.
VISION_MODELS = ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]
# Image editing: stable Nano Banana 2. ("gemini-nano-banana-2.1" is newer but
# still marked "New", not stable.)
IMAGE_MODELS = ["gemini-3.1-flash-image"]

ANALYSIS_TIMEOUT = 60
EDIT_TIMEOUT = 180

# Retry policy for overload (503) / rate limit (429).
BACKOFF_503 = [2, 4, 8]  # seconds before retry 1, 2, 3
DEFAULT_429_WAIT = 15  # if the error doesn't say how long to wait
MAX_429_WAIT = 90  # never block longer than this on one wait
RETRYABLE = {429, 500, 502, 503, 504}
MAX_WIDTH = 1600
LABEL_TEXT = "Target preview"
NOT_CAR_MESSAGE = (
    "This doesn't look like a car photo. Please send a photo of the car "
    "(exterior or interior)."
)
# Aspect ratios the image model accepts; we pick the closest to the input so
# the framing is kept.
ASPECT_RATIOS = ["1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"]

ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "shot_type": {
            "type": "string",
            "enum": ["exterior", "interior", "not_car"],
            "description": "exterior: outside of a car (whole or partial). "
            "interior: cabin, seats, dashboard, boot. not_car: anything else.",
        },
        "issues": {
            "type": "array",
            "description": "Visible cosmetic issues only. Empty if none.",
            "items": {
                "type": "object",
                "properties": {
                    "issue": {"type": "string", "description": "e.g. dent, scratch, faded paint, cracked tail light, stained seat"},
                    "location": {"type": "string", "description": "e.g. rear bumper, left side"},
                    "severity": {"type": "string", "enum": ["minor", "moderate", "severe"]},
                },
                "required": ["issue", "location", "severity"],
            },
        },
    },
    "required": ["shot_type", "issues"],
}

ANALYSIS_PROMPT = """You are inspecting a used-car photo for a dealer's reconditioning team.
Classify the shot and list every VISIBLE cosmetic issue on the car: dents, scratches,
scuffs, chips, faded/oxidised or uneven paint, curb-rashed or dirty wheels, worn or dirty
tyres, dirty or cracked glass, broken/cracked/foggy lights, damaged trim, dirt, and for
interiors stains, wear, tears or dirt on upholstery, dashboard and carpets.
Only report what you can actually see. Do not guess hidden damage. No cost estimates.
Reflections of the sky or surroundings on paint are NOT issues."""

EDIT_PROMPT = """Edit this photo to show this exact car as it should look after professional
reconditioning. Photorealistic, like a real photograph of the same car, not a render.

Repair: {fixes}
Also: repair any visible dents and scratches, restore the paint to an even factory finish,
clean the wheels, tyres, glass, trim{interior_extra}, and fix any broken or cracked lights.

Keep EXACTLY the same: car, make, model, trim level, body colour, wheels design, badges,
number plate, camera angle, perspective, framing and crop. Do not add accessories, do not
change the car's design, do not change the background composition, and do not zoom,
rotate or reframe."""


class RefurbError(Exception):
    """Raised with a message that is safe to show to the user."""


def make_target_image(input_path, output_path=None):
    """Return (output_path, caption). output_path is None for non-car photos.

    By default the result is written next to the input as <name>_target.jpg.
    """
    if not GEMINI_API_KEY:
        raise RefurbError("Image service is not configured (GEMINI_API_KEY missing).")

    img = ImageOps.exif_transpose(Image.open(input_path)).convert("RGB")
    jpeg = _to_jpeg_bytes(img)

    try:
        analysis = _analyse(jpeg)
        shot_type, issues = analysis["shot_type"], analysis["issues"]
    except RefurbError as exc:
        # Don't fail the job: generic repair instructions, assume exterior.
        print(f"[refurb] analysis unavailable, continuing without it: {exc}")
        shot_type, issues = "exterior", None
    if shot_type == "not_car":
        return None, NOT_CAR_MESSAGE

    edited = _edit(jpeg, img.size, shot_type, issues)

    if output_path is None:
        output_path = f"{os.path.splitext(input_path)[0]}_target.jpg"
    if shot_type == "exterior":
        edited_path = f"{os.path.splitext(output_path)[0]}_edited.png"
        edited.save(edited_path)
        process_image(edited_path, output_path)
        result = Image.open(output_path).convert("RGB")
    else:
        result = edited
        if result.width > MAX_WIDTH:
            h = round(result.height * MAX_WIDTH / result.width)
            result = result.resize((MAX_WIDTH, h), Image.LANCZOS)

    _add_label(result).save(output_path, "JPEG", quality=92, optimize=True)
    return output_path, _caption(issues)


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
        if isinstance(item, dict) and item.get("issue"):
            issues.append({
                "issue": str(item.get("issue", "")).strip(),
                "location": str(item.get("location", "")).strip(),
                "severity": str(item.get("severity", "")).strip(),
            })
    return {"shot_type": shot_type, "issues": issues}


def _edit(jpeg, size, shot_type, issues):
    fixes = "; ".join(
        f"{i['issue']} on {i['location']}" if i["location"] else i["issue"]
        for i in issues or []
    ) or "no specific issues listed; do a general reconditioning clean-up"
    prompt = EDIT_PROMPT.format(
        fixes=fixes,
        interior_extra=", upholstery, carpets and dashboard" if shot_type == "interior" else "",
    )
    body = {
        "input": [
            {"type": "text", "text": prompt},
            {"type": "image", "mime_type": "image/jpeg", "data": _b64(jpeg)},
        ],
        "response_format": {
            "type": "image",
            "mime_type": "image/png",
            "aspect_ratio": _closest_aspect(*size),
            "image_size": "2K",
        },
    }
    data = _call(IMAGE_MODELS, body, EDIT_TIMEOUT, "generate the target image")
    raw = _output_image(data)
    if raw is None:
        raise RefurbError(
            "The image service didn't return an image (it may have declined this photo). "
            "Please try another photo."
        )
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise RefurbError("The image service returned an unreadable image. Please try again.")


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


def _output_image(data):
    out = data.get("output_image")
    if isinstance(out, dict) and out.get("data"):
        return base64.b64decode(out["data"])
    for b in _content_blocks(data):
        if b.get("type") == "image" and b.get("data"):
            return base64.b64decode(b["data"])
    return None


# --- helpers ----------------------------------------------------------------


def _to_jpeg_bytes(img, max_side=2048):
    img = img.copy()
    img.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _b64(raw):
    return base64.b64encode(raw).decode("ascii")


def _closest_aspect(w, h):
    target = w / h

    def ratio(s):
        a, b = s.split(":")
        return int(a) / int(b)

    return min(ASPECT_RATIOS, key=lambda s: abs(ratio(s) - target))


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


def _caption(issues, limit=1500):
    if issues is None:  # analysis step failed
        return (
            "Target preview. Issue list unavailable (the inspection service was busy), "
            "so this shows a general reconditioning. Please inspect the car manually."
        )
    if not issues:
        return "Target preview. No visible cosmetic issues found."
    lines = ["Target preview. To reach this, fix:"]
    for i in issues:
        where = f" ({i['location']})" if i["location"] else ""
        sev = f" [{i['severity']}]" if i["severity"] else ""
        lines.append(f"- {i['issue'].capitalize()}{where}{sev}")
    text = "\n".join(lines)
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."  # WhatsApp body limit
