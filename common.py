"""Shared pieces for both WhatsApp providers (Meta Cloud API and Vonage):
configuration, dealer-facing messages, duplicate tracking, downloads, the
"what do you need?" conversation and the background jobs.

Conversation (per sender):
  photo           -> downloaded at once, kept as the pending photo, menu sent
  "1" / "2" / "3" -> job runs in that mode on the pending photo, which is cleared
  other text      -> menu again if a photo is pending, else a photo request
Pending photos live in memory only (lost on restart, not shared between
processes) and expire after PENDING_TTL seconds.
"""

import logging
import mimetypes
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

from refurb import RefurbError, list_issues, make_target_image

load_dotenv()

PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
OUTPUT_DIR = os.path.join(STATIC_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MENU_MESSAGE = ("Got your photo. What do you need?\n"
                "1 - Studio-finish target image\n"
                "2 - Issue list only (what to fix before reconditioning)\n"
                "3 - Both\n"
                "Reply 1, 2 or 3.")
WORKING_MESSAGE = "Working on your target preview… (about 30–60 s)"
ISSUES_WORKING_MESSAGE = "Checking your photo for issues… (about 10–20 s)"
NOT_IMAGE_MESSAGE = "Please send a photo of the car."
DOWNLOAD_ERROR_MESSAGE = "Sorry, I couldn't download your photo. Please send it again."
GENERIC_ERROR_MESSAGE = ("Sorry, something went wrong while processing your photo. "
                         "Please send it again in a minute.")
SEND_ERROR_MESSAGE = ("Your target preview is ready, but I couldn't send the image. "
                      "Please send the photo again.")

# Job modes, by menu number.
MODES = {"1": "studio", "2": "issues", "3": "both"}
WORKING_MESSAGES = {"studio": WORKING_MESSAGE, "issues": ISSUES_WORKING_MESSAGE,
                    "both": WORKING_MESSAGE}
FAILED_ACTION = {"studio": "make a target preview", "issues": "check your photo",
                 "both": "make a target preview"}

CAPTION_LIMIT = 1024  # WhatsApp image caption limit
TEXT_LIMIT = 4096
MAX_DOWNLOAD_BYTES = 16 * 1024 * 1024
HTTP_TIMEOUT = 30
PENDING_TTL = 15 * 60  # seconds a photo waits for the dealer's 1/2/3 reply

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("whatsapp")

# Pipeline jobs run here so the webhook can answer 200 at once. Two workers
# keep the CPU (background removal) and Gemini's rate limit in check.
EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="target")
# Photo downloads and short replies run here, so a download never waits
# behind slow pipeline jobs while its media URL ages.
INTAKE_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="intake")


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


class PendingPhotos:
    """The downloaded photo each sender has sent but not yet chosen a mode
    for. In memory and thread-safe; entries expire `ttl` seconds after the
    photo arrived. One per sender: a newer photo replaces the older one."""

    def __init__(self, ttl=PENDING_TTL, clock=time.time):
        self.ttl, self._clock = ttl, clock
        self._photos = {}  # sender -> (path, received_at)
        self._lock = threading.Lock()

    def now(self):
        return self._clock()

    def _purge(self):
        now = self._clock()
        for sender in [s for s, (_, t) in self._photos.items() if now - t > self.ttl]:
            del self._photos[sender]

    def put(self, sender, path, received_at):
        """Store the sender's photo. Downloads can finish out of order, so a
        photo that arrived before the one already stored is not kept
        (returns False)."""
        with self._lock:
            self._purge()
            current = self._photos.get(sender)
            if current and current[1] > received_at:
                return False
            self._photos[sender] = (path, received_at)
            return True

    def discard_older(self, sender, received_at):
        """Forget the sender's photo if it arrived before `received_at` (used
        when a newer photo could not be downloaded)."""
        with self._lock:
            current = self._photos.get(sender)
            if current and current[1] <= received_at:
                del self._photos[sender]

    def has(self, sender):
        with self._lock:
            self._purge()
            return sender in self._photos

    def pop(self, sender):
        """Return and forget the sender's photo path, or None."""
        with self._lock:
            self._purge()
            entry = self._photos.pop(sender, None)
            return entry[0] if entry else None

    def clear(self):
        with self._lock:
            self._photos.clear()


PENDING = PendingPhotos()

_STUDIO_WORDS = {"studio", "target", "image", "picture", "preview", "finish"}
_ISSUE_WORDS = {"issue", "issues", "list", "problem", "problems", "defects", "fix", "report"}
_BOTH_WORDS = {"both", "all", "everything"}


def parse_choice(text):
    """Map the dealer's reply to "studio", "issues", "both", or None.
    Accepts 1/2/3 (also "1 - studio", "option 2", "3️⃣") and words such as
    studio / issues / both."""
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    if not words:
        return None
    if words[0] in MODES:
        return MODES[words[0]]
    numbers = {w for w in words if w in MODES}
    if len(words) <= 3 and len(numbers) == 1:
        return MODES[numbers.pop()]
    found = set(words)
    if found & _BOTH_WORDS:
        return "both"
    studio, issues = bool(found & _STUDIO_WORDS), bool(found & _ISSUE_WORDS)
    if studio and issues:
        return "both"
    if studio:
        return "studio"
    if issues:
        return "issues"
    return None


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


# --- conversation (called from the webhooks; no network I/O on that thread) --------


def accept_photo(message_id, sender, download, send_text):
    """A photo arrived: download it in the background straight away (media
    URLs expire), keep it as the sender's pending photo and send the menu.
    The pipeline does not run until the dealer picks a mode."""
    INTAKE_EXECUTOR.submit(_store_photo, message_id, sender, download, send_text, PENDING.now())


def _store_photo(message_id, sender, download, send_text, received_at):
    try:
        path = download()
    except Exception:
        log.exception("download failed for message %s", message_id)
        PENDING.discard_older(sender, received_at)  # the new photo replaces it, even if lost
        safe_send(send_text, sender, DOWNLOAD_ERROR_MESSAGE)
        return
    if not PENDING.put(sender, path, received_at):
        log.info("photo %s from %s superseded by a newer photo", message_id, sender)
        return
    log.info("photo %s from %s pending a choice -> %s", message_id, sender, path)
    safe_send(send_text, sender, MENU_MESSAGE)


def accept_text(message_id, sender, text, send_text, send_image):
    """A text (or any non-photo message) arrived: run the chosen mode on the
    pending photo, or answer with the menu / a photo request."""
    mode = parse_choice(text)
    if mode is not None:
        path = PENDING.pop(sender)
        if path:
            log.info("message %s from %s chose %s", message_id, sender, mode)
            EXECUTOR.submit(run_target_job, message_id, sender, path, send_text, send_image, mode)
            return
        reply = NOT_IMAGE_MESSAGE
    else:
        reply = MENU_MESSAGE if PENDING.has(sender) else NOT_IMAGE_MESSAGE
    INTAKE_EXECUTOR.submit(safe_send, send_text, sender, reply)


# --- background job ----------------------------------------------------------------


def run_target_job(message_id, to, input_path, send_text, send_image, mode="both"):
    """Process the downloaded photo in one mode and send the result. Every
    failure ends with a short message to the dealer and a full log entry.

    mode: "studio" = target image, short caption; "issues" = issue list
    text only (no image processing); "both" = target image + issue caption.
    send_text(to, body) and send_image(to, link, caption) are the
    provider's send functions."""
    if mode not in WORKING_MESSAGES:
        raise ValueError(f"unknown mode {mode!r}")
    safe_send(send_text, to, WORKING_MESSAGES[mode])

    try:
        started = time.perf_counter()
        if mode == "issues":
            output_path, caption = None, list_issues(input_path)
        else:
            output_path, caption = make_target_image(input_path, with_issues=(mode == "both"))
        log.info("%s job for %s done in %.1fs -> %s", mode, message_id,
                 time.perf_counter() - started, output_path)
    except RefurbError as exc:
        log.warning("%s job failed for %s: %s", mode, message_id, exc)
        safe_send(send_text, to, f"Sorry, I couldn't {FAILED_ACTION[mode]}: {exc}")
        return
    except Exception:
        log.exception("%s job failed for %s", mode, message_id)
        safe_send(send_text, to, GENERIC_ERROR_MESSAGE)
        return

    if output_path is None:  # issue list, or not a car photo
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
