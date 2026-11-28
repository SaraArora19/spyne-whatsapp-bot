"""Shared pieces for both WhatsApp providers (Meta Cloud API and Vonage):
configuration, dealer-facing messages, duplicate tracking, downloads and the
background target-preview job."""

import logging
import mimetypes
import os
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

from refurb import RefurbError, make_target_image

load_dotenv()

PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
OUTPUT_DIR = os.path.join(STATIC_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

WORKING_MESSAGE = "Working on your target preview… (about 30–60 s)"
NOT_IMAGE_MESSAGE = "Please send a photo of the car."
DOWNLOAD_ERROR_MESSAGE = "Sorry, I couldn't download your photo. Please send it again."
GENERIC_ERROR_MESSAGE = ("Sorry, something went wrong while making your target preview. "
                         "Please try again in a minute.")
SEND_ERROR_MESSAGE = ("Your target preview is ready, but I couldn't send the image. "
                      "Please send the photo again.")

CAPTION_LIMIT = 1024  # WhatsApp image caption limit
TEXT_LIMIT = 4096
MAX_DOWNLOAD_BYTES = 16 * 1024 * 1024
HTTP_TIMEOUT = 30

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("whatsapp")

# Image jobs run here so the webhook can answer 200 at once. Two workers keep
# the CPU (background removal) and Gemini's rate limit in check.
EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="target")


class SeenIds:
    """Remembers recent message IDs (in memory) to drop duplicate deliveries."""

    def __init__(self, max_items=2000, ttl=24 * 3600):
        self.max_items, self.ttl = max_items, ttl
        self._ids = OrderedDict()
        self._lock = threading.Lock()

    def is_duplicate(self, message_id):
        now = time.time()
        with self._lock:
            while self._ids and (len(self._ids) > self.max_items
                                 or now - next(iter(self._ids.values())) > self.ttl):
                self._ids.popitem(last=False)
            if message_id in self._ids:
                return True
            self._ids[message_id] = now
            return False

    def clear(self):
        with self._lock:
            self._ids.clear()


def public_url(path):
    rel = os.path.relpath(path, STATIC_DIR).replace(os.sep, "/")
    return f"{PUBLIC_BASE_URL}/static/{rel}"


def split_caption(caption):
    """Fit the caption into WhatsApp's 1024-character image caption. If it is
    longer, return a shortened caption and overflow=True so the full text is
    sent as a follow-up message."""
    if len(caption) <= CAPTION_LIMIT:
        return caption, False
    note = "\n… full list in the next message."
    return caption[: CAPTION_LIMIT - len(note)].rstrip() + note, True


def save_image_response(resp, label, mime=""):
    """Stream an HTTP response with an image body to static/outputs, checking
    the MIME type and the size limit. Returns the saved path."""
    mime = (mime or resp.headers.get("Content-Type", "")).split(";")[0].strip()
    if not mime.startswith("image/"):
        raise RuntimeError(f"{label} is not an image ({mime!r})")
    ext = mimetypes.guess_extension(mime) or ".jpg"
    path = os.path.join(OUTPUT_DIR, f"{uuid.uuid4().hex}{'.jpg' if ext == '.jpe' else ext}")
    size = 0
    with open(path, "wb") as f:
        for chunk in resp.iter_content(64 * 1024):
            size += len(chunk)
            if size > MAX_DOWNLOAD_BYTES:
                f.close()
                os.remove(path)
                raise RuntimeError(f"{label} is larger than {MAX_DOWNLOAD_BYTES} bytes")
            f.write(chunk)
    log.info("downloaded %s (%s, %d bytes) -> %s", label, mime, size, path)
    return path


def safe_send(send_text, to, body):
    """Send a text and log (never raise) if it fails: used for status and
    error messages, where there is nothing better to fall back to."""
    try:
        send_text(to, body)
    except Exception:
        log.exception("could not send text to %s: %r", to, body)


def run_target_job(message_id, to, download, send_text, send_image):
    """Download the photo, make the target preview, send it back. Every
    failure ends with a short message to the dealer and a full log entry.

    download() returns the saved input path; send_text(to, body) and
    send_image(to, link, caption) are the provider's send functions."""
    safe_send(send_text, to, WORKING_MESSAGE)

    try:
        input_path = download()
    except Exception:
        log.exception("download failed for message %s", message_id)
        safe_send(send_text, to, DOWNLOAD_ERROR_MESSAGE)
        return

    try:
        started = time.perf_counter()
        output_path, caption = make_target_image(input_path)
        log.info("target for %s done in %.1fs -> %s", message_id,
                 time.perf_counter() - started, output_path)
    except RefurbError as exc:
        log.warning("target failed for %s: %s", message_id, exc)
        safe_send(send_text, to, f"Sorry, I couldn't make a target preview: {exc}")
        return
    except Exception:
        log.exception("target failed for %s", message_id)
        safe_send(send_text, to, GENERIC_ERROR_MESSAGE)
        return

    if output_path is None:  # not a car photo
        safe_send(send_text, to, caption)
        return

    image_caption, overflow = split_caption(caption)
    try:
        send_image(to, public_url(output_path), image_caption)
    except Exception:
        log.exception("sending image failed for %s", message_id)
        safe_send(send_text, to, SEND_ERROR_MESSAGE)
        return
    if overflow:
        safe_send(send_text, to, caption)  # the full issue list
