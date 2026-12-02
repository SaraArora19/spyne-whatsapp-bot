"""Shared pieces for both WhatsApp providers (Meta Cloud API and Vonage):
configuration, dealer-facing messages, duplicate tracking, downloads, the
"what do you need?" conversation and the background jobs.

Conversation (per sender):
  photo           -> downloaded at once, kept as the pending photo, menu sent
  "1".."4"        -> that option runs on the pending photo, which is kept, so
  (or several,       later replies can ask for more without re-uploading;
  "1 2", "1 4")      3 means 1 + 2; 4 (natural lighting) is separate
  other text      -> menu again if a photo is pending, else a photo request
Each pending photo caches the Gemini analysis, the studio and natural-lighting
target images and the issue list, so a later choice never repeats work (or
Gemini calls) and asking for the same option again resends the cached
result. Pending photos live in
memory only (lost on restart, not shared between processes) and expire
PENDING_TTL seconds after they were last used.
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

from refurb import (NOT_CAR_MESSAGE, RefurbError, analyse_photo, issue_list_text,
                    make_target_image_with_info, target_caption)

load_dotenv()

PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
OUTPUT_DIR = os.path.join(STATIC_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MENU_MESSAGE = ("Got your photo. What do you need?\n"
                "1 - Studio-finish target image\n"
                "2 - Issue list only\n"
                "3 - Both (studio image + issue list)\n"
                "4 - Natural-lighting target image (original background, no studio)\n"
                "Reply with one or several, like 1 4.")
MORE_HINT = "Reply 1, 2, 3 or 4 for more on this photo, or send a new photo."
WORKING_MESSAGE = "Working on your target preview… (about 30–60 s)"
ISSUES_WORKING_MESSAGE = "Checking your photo for issues… (about 10–20 s)"
NOT_IMAGE_MESSAGE = "Please send a photo of the car."
DOWNLOAD_ERROR_MESSAGE = "Sorry, I couldn't download your photo. Please send it again."
GENERIC_ERROR_MESSAGE = ("Sorry, something went wrong while processing your photo. "
                         "Please send it again in a minute.")
SEND_ERROR_MESSAGE = ("Your target preview is ready, but I couldn't send the image. "
                      "Please send the photo again.")

# Options, by menu number. A choice is a set of options; 3 means 1 + 2 and
# 4 (natural lighting: original background, no studio) is separate.
STUDIO, ISSUES, NATURAL = "studio", "issues", "natural"
ALL_OPTIONS = frozenset({STUDIO, ISSUES, NATURAL})
NUMBER_OPTIONS = {"1": {STUDIO}, "2": {ISSUES}, "3": {STUDIO, ISSUES}, "4": {NATURAL}}
FAILED_ACTION = {STUDIO: "make a target preview", NATURAL: "make a natural-lighting preview",
                 ISSUES: "check your photo"}

CAPTION_LIMIT = 1024  # WhatsApp image caption limit
TEXT_LIMIT = 4096
MAX_DOWNLOAD_BYTES = 16 * 1024 * 1024
HTTP_TIMEOUT = 30
PENDING_TTL = 15 * 60  # seconds a photo is kept after it was last used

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


class PhotoSession:
    """One pending photo and everything already worked out for it.

    The cache fields (analysis, target, natural, issue_text) are only written
    by the one job that is draining this session's queue (`running`), so a
    photo never has two jobs, and never two Gemini calls, at the same time."""

    def __init__(self, path, received_at, now):
        self.path, self.received_at, self.last_used = path, received_at, now
        self.analysis = None    # refurb.analyse_photo() result, once it succeeded
        # Built images, as (output_path or None for not-a-car, tip, background):
        self.target = None      # option 1, studio (may have fallen back to "original")
        self.natural = None     # option 4, original background on purpose
        self.issue_text = None  # the issue list message, once analysis succeeded
        self.queue = []         # choices waiting for the job: (message_id, options, send_text, send_image)
        self.running = False    # a job is draining `queue`


class PendingPhotos:
    """The downloaded photo each sender sent last, with its cached results.
    In memory and thread-safe; an entry expires `ttl` seconds after it was
    last used (stored or chosen from). One per sender: a newer photo
    replaces the older one."""

    def __init__(self, ttl=PENDING_TTL, clock=time.time):
        self.ttl, self._clock = ttl, clock
        self._photos = {}  # sender -> PhotoSession
        self._lock = threading.Lock()

    def now(self):
        return self._clock()

    def _purge(self):
        now = self._clock()
        for sender in [s for s, p in self._photos.items() if now - p.last_used > self.ttl]:
            del self._photos[sender]

    def put(self, sender, path, received_at):
        """Store the sender's photo. Downloads can finish out of order, so a
        photo that arrived before the one already stored is not kept
        (returns False)."""
        with self._lock:
            self._purge()
            current = self._photos.get(sender)
            if current and current.received_at > received_at:
                return False
            self._photos[sender] = PhotoSession(path, received_at, self._clock())
            return True

    def discard_older(self, sender, received_at):
        """Forget the sender's photo if it arrived before `received_at` (used
        when a newer photo could not be downloaded)."""
        with self._lock:
            current = self._photos.get(sender)
            if current and current.received_at <= received_at:
                del self._photos[sender]

    def has(self, sender):
        with self._lock:
            self._purge()
            return sender in self._photos

    def get(self, sender):
        """The sender's PhotoSession (not refreshed), or None."""
        with self._lock:
            self._purge()
            return self._photos.get(sender)

    def request(self, sender, message_id, options, send_text, send_image):
        """Queue a choice on the sender's photo and refresh its expiry.
        Returns (session, start): start is True if the caller must start a
        job to drain the queue (none is running), or (None, False) if no
        photo is pending."""
        with self._lock:
            self._purge()
            session = self._photos.get(sender)
            if session is None:
                return None, False
            session.last_used = self._clock()
            session.queue.append((message_id, options, send_text, send_image))
            start = not session.running
            session.running = True
            return session, start

    def next_request(self, session):
        """The next queued choice for the running job, or None, in which case
        the job is over (running is cleared under the same lock, so a choice
        queued meanwhile always starts a new job)."""
        with self._lock:
            if session.queue:
                return session.queue.pop(0)
            session.running = False
            return None

    def touch(self, session):
        """Refresh the session's expiry (after a job used it)."""
        with self._lock:
            session.last_used = self._clock()

    def clear(self):
        with self._lock:
            self._photos.clear()


PENDING = PendingPhotos()

_STUDIO_WORDS = {"studio", "target", "image", "picture", "preview", "finish"}
_ISSUE_WORDS = {"issue", "issues", "list", "problem", "problems", "defects", "fix", "report"}
_BOTH_WORDS = {"both", "all", "everything"}
_NATURAL_WORDS = {"natural", "original", "outdoor", "outdoors"}
# Generic words that only mean "studio" when no natural-lighting word is there
# ("natural image" is option 4 alone).
_GENERIC_IMAGE_WORDS = {"target", "image", "picture", "preview", "finish"}
_NEGATIONS = {"no", "not", "without"}  # "no studio": the next word doesn't count
# Words that may sit between option numbers ("1 and 3", "options 1, 4 please").
_FILLER_WORDS = {"and", "or", "plus", "also", "then", "with", "option", "options", "number",
                 "please", "pls", "only", "the", "me", "send", "want", "need", "give",
                 "lighting", "light", "background"}


def parse_choices(text):
    """Map the dealer's reply to the set of options it asks for (a subset of
    {"studio", "issues", "natural"}), or None. Every option mentioned counts:
    "1 2", "1,2", "1 and 3", "1 4", "3️⃣", "option 2", "studio and issues",
    "both", "natural". 3 means {studio, issues}; 4 is {natural}. Numbers in
    ordinary sentences ("I have 4 cars to do today") are ignored."""
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    if not words:
        return None
    options = set()
    numbers = [w for w in words if w in NUMBER_OPTIONS]
    keywords = _STUDIO_WORDS | _ISSUE_WORDS | _BOTH_WORDS | _NATURAL_WORDS | _NEGATIONS
    if numbers and (words[0] in NUMBER_OPTIONS or len(words) <= 3
                    or all(w in NUMBER_OPTIONS or w in _FILLER_WORDS or w in keywords
                           for w in words)):
        for number in numbers:
            options |= NUMBER_OPTIONS[number]
    found = {w for i, w in enumerate(words) if i == 0 or words[i - 1] not in _NEGATIONS}
    natural = bool(found & _NATURAL_WORDS)
    studio_words = _STUDIO_WORDS - _GENERIC_IMAGE_WORDS if natural else _STUDIO_WORDS
    if natural:
        options.add(NATURAL)
    if found & _BOTH_WORDS:
        options |= {STUDIO, ISSUES}
    if found & studio_words:
        options.add(STUDIO)
    if found & _ISSUE_WORDS:
        options.add(ISSUES)
    return frozenset(options) or None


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
    """A text (or any non-photo message) arrived: run the chosen options on
    the pending photo (which is kept for further choices), or answer with
    the menu / a photo request."""
    options = parse_choices(text)
    if options is not None:
        session, start = PENDING.request(sender, message_id, options, send_text, send_image)
        if session is not None:
            log.info("message %s from %s chose %s", message_id, sender, "+".join(sorted(options)))
            if start:
                EXECUTOR.submit(run_photo_jobs, sender, session)
            else:
                log.info("a job is already running on %s's photo; choice queued", sender)
            return
        reply = NOT_IMAGE_MESSAGE
    else:
        reply = MENU_MESSAGE if PENDING.has(sender) else NOT_IMAGE_MESSAGE
    INTAKE_EXECUTOR.submit(safe_send, send_text, sender, reply)


# --- background job ----------------------------------------------------------------


def run_photo_jobs(to, session):
    """Answer every choice queued on one pending photo, in order. Only one of
    these runs per photo at a time (see PendingPhotos.request), so choices
    made at nearly the same time share one analysis."""
    while True:
        request = PENDING.next_request(session)
        if request is None:
            return
        message_id, options, send_text, send_image = request
        try:
            run_choice(message_id, to, session, options, send_text, send_image)
        except Exception:  # run_choice reports its own failures; never leave the queue stuck
            log.exception("choice %s failed", message_id)
        PENDING.touch(session)




def _cached_image(session, kind):
    """The cached (output_path, tip, background) for STUDIO or NATURAL, or
    None. A studio image that fell back to the original background (mask
    gate, cut-off car, interior) is exactly what NATURAL asks for, so it is
    reused instead of being built again."""
    if kind == STUDIO:
        return session.target
    if session.natural is None and session.target and session.target[0] \
            and session.target[2] == "original":
        session.natural = session.target
    return session.natural


def _build_image(session, kind):
    """Build and cache the STUDIO or NATURAL target with the cached analysis
    (no Gemini call). Raises what make_target_image_with_info raises."""
    output_path, _, info = make_target_image_with_info(session.path, analysis=session.analysis,
                                                       keep_background=(kind == NATURAL))
    entry = (output_path, info.get("tip"), info.get("background"))
    if kind == STUDIO:
        session.target = entry
    else:
        session.natural = entry
    return entry


def run_choice(message_id, to, session, options, send_text, send_image):
    """Work out what is missing for `options` on the session's photo (the
    analysis and/or the target images), cache it, and send the results.
    Work already cached is never repeated: the same option asked again just
    resends it. Every failure ends with a short message to the dealer and a
    full log entry.

    options (any mix):
      "studio"  = studio target image (short caption, or the issue list as
                  caption when "issues" is chosen too: option 3)
      "natural" = natural-lighting target, original background kept, with
                  the issue list as caption (short caption if the studio
                  image in this same reply already carried the list)
      "issues"  = issue list; sent as text only if no image in this reply
                  carried it
    send_text(to, body) and send_image(to, link, caption) are the provider's
    send functions."""
    options = frozenset(options)
    if not options or not options <= ALL_OPTIONS:
        raise ValueError(f"unknown options {sorted(options)!r}")
    images = [kind for kind in (STUDIO, NATURAL) if kind in options]
    missing = [kind for kind in images if _cached_image(session, kind) is None]
    # The analysis is retried only if it failed before; a success is reused.
    need_analysis = session.analysis is None and (ISSUES in options or bool(missing))
    label = "+".join(sorted(options))

    if missing or need_analysis:
        safe_send(send_text, to, WORKING_MESSAGE if missing else ISSUES_WORKING_MESSAGE)
    else:
        log.info("%s for %s: resending cached result", label, message_id)
    if need_analysis:
        try:
            session.analysis = analyse_photo(session.path)  # None if unavailable
        except Exception:
            log.exception("analysis failed for %s", message_id)
            safe_send(send_text, to, GENERIC_ERROR_MESSAGE)
            return
    if session.analysis is not None:
        if session.analysis["shot_type"] == "not_car":  # no point offering more
            safe_send(send_text, to, NOT_CAR_MESSAGE)
            return
        if session.issue_text is None:
            session.issue_text = issue_list_text(session.analysis)

    delivered = issues_delivered = False
    for kind in images:
        entry = _cached_image(session, kind)
        if entry is None:
            try:
                started = time.perf_counter()
                entry = _build_image(session, kind)
                log.info("%s image for %s done in %.1fs -> %s (%s background)", kind, message_id,
                         time.perf_counter() - started, entry[0], entry[2])
            except RefurbError as exc:
                log.warning("%s image failed for %s: %s", kind, message_id, exc)
                safe_send(send_text, to, f"Sorry, I couldn't {FAILED_ACTION[kind]}: {exc}")
                continue
            except Exception:
                log.exception("%s image failed for %s", kind, message_id)
                safe_send(send_text, to, GENERIC_ERROR_MESSAGE)
                continue
        output_path, tip, _ = entry
        if output_path is None:  # not a car (analysis said so when the image was built)
            safe_send(send_text, to, NOT_CAR_MESSAGE)
            return
        if kind == STUDIO:
            with_issues = ISSUES in options
        else:
            with_issues = not issues_delivered
        caption = target_caption(session.analysis, tip, with_issues=with_issues,
                                 natural=(kind == NATURAL))
        image_caption, overflow = split_caption(caption)
        try:
            send_image(to, public_url(output_path), image_caption)
        except Exception:
            log.exception("sending %s image failed for %s", kind, message_id)
            safe_send(send_text, to, SEND_ERROR_MESSAGE)
            continue
        if overflow:
            safe_send(send_text, to, caption)  # the full issue list
        delivered = True
        issues_delivered = issues_delivered or with_issues

    if ISSUES in options and not issues_delivered:
        safe_send(send_text, to, session.issue_text or issue_list_text(None))
        delivered = True
    if delivered:
        safe_send(send_text, to, MORE_HINT)
