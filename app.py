"""WhatsApp Cloud API webhook (Meta Graph API) for reconditioning target previews.

GET  /whatsapp  webhook verification (hub.mode / hub.verify_token / hub.challenge)
POST /whatsapp  inbound messages; always answers 200 straight away and does the
                work in a background thread.

Configuration (.env):
  WHATSAPP_TOKEN            access token (Bearer) for the Graph API
  WHATSAPP_PHONE_NUMBER_ID  the business phone number ID that sends replies
  WHATSAPP_VERIFY_TOKEN     the verify token you entered in the Meta app dashboard
  PUBLIC_BASE_URL           public https URL of this server (for image links)
  WHATSAPP_APP_SECRET       optional: if set, the X-Hub-Signature-256 header on
                            every POST is checked, so only Meta can trigger work
  GRAPH_API_VERSION         optional, default v25.0
"""

import hashlib
import hmac
import json
import logging
import mimetypes
import os
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import requests
from dotenv import load_dotenv
from flask import Flask, request

from refurb import RefurbError, make_target_image

load_dotenv()

WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN")
WHATSAPP_PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
WHATSAPP_VERIFY_TOKEN = os.getenv("WHATSAPP_VERIFY_TOKEN")
WHATSAPP_APP_SECRET = os.getenv("WHATSAPP_APP_SECRET")
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")
GRAPH_API_VERSION = os.getenv("GRAPH_API_VERSION", "v25.0")
GRAPH_URL = f"https://graph.facebook.com/{GRAPH_API_VERSION}"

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
MAX_DOWNLOAD_BYTES = 16 * 1024 * 1024
GRAPH_TIMEOUT = 30
SEEN_MAX = 2000  # remembered message IDs, for duplicate deliveries
SEEN_TTL = 24 * 3600

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("whatsapp")

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")

# Image jobs run here so the webhook can answer 200 at once. Two workers keep
# the CPU (background removal) and Gemini's rate limit in check.
EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="target")

_seen = OrderedDict()
_seen_lock = threading.Lock()


def _check_config():
    missing = [name for name in ("WHATSAPP_TOKEN", "WHATSAPP_PHONE_NUMBER_ID",
                                 "WHATSAPP_VERIFY_TOKEN", "PUBLIC_BASE_URL")
               if not os.getenv(name)]
    if missing:
        log.warning("missing in .env: %s", ", ".join(missing))
    if not WHATSAPP_APP_SECRET:
        log.warning("WHATSAPP_APP_SECRET not set: webhook signatures are not verified")


_check_config()


# --- webhook ------------------------------------------------------------------


@app.route("/whatsapp", methods=["GET"])
def verify():
    mode = request.args.get("hub.mode")
    token = request.args.get("hub.verify_token")
    challenge = request.args.get("hub.challenge", "")
    if (mode == "subscribe" and WHATSAPP_VERIFY_TOKEN
            and hmac.compare_digest(token or "", WHATSAPP_VERIFY_TOKEN)):
        log.info("webhook verified")
        return challenge, 200, {"Content-Type": "text/plain"}
    log.warning("webhook verification failed (mode=%r)", mode)
    return "Forbidden", 403, {"Content-Type": "text/plain"}


@app.route("/whatsapp", methods=["POST"])
def webhook():
    raw = request.get_data()
    if WHATSAPP_APP_SECRET and not _valid_signature(raw, request.headers.get("X-Hub-Signature-256")):
        log.warning("rejected POST with a bad or missing X-Hub-Signature-256")
        return "Forbidden", 403
    payload = request.get_json(silent=True)
    try:
        log_statuses(payload)
    except Exception:
        log.exception("could not log statuses: %r", payload)
    try:
        message = parse_message(payload)
    except Exception:
        log.exception("could not parse webhook payload: %r", payload)
        return "OK", 200
    if message is None:
        return "OK", 200  # status update or nothing to do
    if _is_duplicate(message["id"]):
        log.info("ignoring duplicate message %s", message["id"])
        return "OK", 200

    log.info("message %s from %s, type %s", message["id"], message["from"], message["type"])
    if message["type"] == "image" and message.get("media_id"):
        EXECUTOR.submit(handle_image, message)
    else:
        EXECUTOR.submit(_safe_send_text, message["from"], NOT_IMAGE_MESSAGE)
    return "OK", 200


def parse_message(payload):
    """Return {"id", "from", "type", "media_id"} for the first inbound
    message, or None for status updates / payloads without messages."""
    if not isinstance(payload, dict):
        return None
    try:
        value = payload["entry"][0]["changes"][0]["value"]
    except (KeyError, IndexError, TypeError):
        return None
    messages = value.get("messages") if isinstance(value, dict) else None
    if not messages:
        return None  # e.g. {"statuses": [...]} delivery/read receipts
    msg = messages[0]
    if not msg.get("id") or not msg.get("from"):
        return None
    media_id = (msg.get("image") or {}).get("id") if msg.get("type") == "image" else None
    return {"id": msg["id"], "from": msg["from"], "type": msg.get("type"), "media_id": media_id}


def iter_statuses(payload):
    """Yield every item of value.statuses across all entries and changes."""
    if not isinstance(payload, dict):
        return
    for entry in payload.get("entry") or []:
        if not isinstance(entry, dict):
            continue
        for change in entry.get("changes") or []:
            value = change.get("value") if isinstance(change, dict) else None
            if not isinstance(value, dict):
                continue
            for status in value.get("statuses") or []:
                if isinstance(status, dict):
                    yield status


def log_statuses(payload):
    """Log every status webhook in full: status (sent/delivered/read/failed),
    recipient, outgoing message ID and the complete errors array. Failures are
    logged at WARNING level."""
    for status in iter_statuses(payload):
        state = status.get("status")
        errors = status.get("errors") or []
        level = logging.WARNING if state == "failed" or errors else logging.INFO
        log.log(level, "status %s for message %s to %s at %s",
                state, status.get("id"), status.get("recipient_id"), status.get("timestamp"))
        for i, err in enumerate(errors, 1):
            if not isinstance(err, dict):
                log.log(level, "  error %d/%d: %r", i, len(errors), err)
                continue
            details = (err.get("error_data") or {}).get("details") \
                if isinstance(err.get("error_data"), dict) else err.get("error_data")
            log.log(level, "  error %d/%d: code=%s title=%r message=%r details=%r",
                    i, len(errors), err.get("code"), err.get("title"), err.get("message"), details)
            log.log(level, "  error %d/%d raw: %s", i, len(errors), json.dumps(err, ensure_ascii=False))


def _valid_signature(raw, header):
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(WHATSAPP_APP_SECRET.encode(), raw, hashlib.sha256).hexdigest()
    return hmac.compare_digest(header[len("sha256="):], expected)


def _is_duplicate(message_id):
    now = time.time()
    with _seen_lock:
        while _seen and (len(_seen) > SEEN_MAX or now - next(iter(_seen.values())) > SEEN_TTL):
            _seen.popitem(last=False)
        if message_id in _seen:
            return True
        _seen[message_id] = now
        return False


# --- background job -------------------------------------------------------------


def handle_image(message):
    """Download the photo, make the target preview, send it back. Every
    failure ends with a short message to the dealer and a full log entry."""
    to, media_id = message["from"], message["media_id"]
    _safe_send_text(to, WORKING_MESSAGE)

    try:
        input_path = download_media(media_id)
    except Exception:
        log.exception("download failed for media %s (message %s)", media_id, message["id"])
        _safe_send_text(to, DOWNLOAD_ERROR_MESSAGE)
        return

    try:
        started = time.perf_counter()
        output_path, caption = make_target_image(input_path)
        log.info("target for %s done in %.1fs -> %s", message["id"],
                 time.perf_counter() - started, output_path)
    except RefurbError as exc:
        log.warning("target failed for %s: %s", message["id"], exc)
        _safe_send_text(to, f"Sorry, I couldn't make a target preview: {exc}")
        return
    except Exception:
        log.exception("target failed for %s", message["id"])
        _safe_send_text(to, GENERIC_ERROR_MESSAGE)
        return

    if output_path is None:  # not a car photo
        _safe_send_text(to, caption)
        return

    image_caption, overflow = split_caption(caption)
    try:
        send_image(to, public_url(output_path), image_caption)
    except Exception:
        log.exception("sending image failed for %s", message["id"])
        _safe_send_text(to, SEND_ERROR_MESSAGE)
        return
    if overflow:
        _safe_send_text(to, caption)  # the full issue list


def download_media(media_id):
    """Resolve the media ID to its (5-minute) URL and download it with the
    same Bearer token. Returns the saved file path."""
    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}"}
    meta = requests.get(f"{GRAPH_URL}/{media_id}", headers=headers, timeout=GRAPH_TIMEOUT)
    _raise_for_graph(meta, f"media lookup {media_id}")
    info = meta.json()
    url, mime = info.get("url"), info.get("mime_type", "")
    if not url:
        raise RuntimeError(f"media lookup {media_id} returned no url: {info}")

    resp = requests.get(url, headers=headers, timeout=GRAPH_TIMEOUT, stream=True)
    _raise_for_graph(resp, f"media download {media_id}")
    mime = mime or resp.headers.get("Content-Type", "")
    if not mime.startswith("image/"):
        raise RuntimeError(f"media {media_id} is not an image ({mime!r})")

    ext = mimetypes.guess_extension(mime.split(";")[0].strip()) or ".jpg"
    path = os.path.join(OUTPUT_DIR, f"{uuid.uuid4().hex}{'.jpg' if ext == '.jpe' else ext}")
    size = 0
    with open(path, "wb") as f:
        for chunk in resp.iter_content(64 * 1024):
            size += len(chunk)
            if size > MAX_DOWNLOAD_BYTES:
                f.close()
                os.remove(path)
                raise RuntimeError(f"media {media_id} is larger than {MAX_DOWNLOAD_BYTES} bytes")
            f.write(chunk)
    log.info("downloaded media %s (%s, %d bytes) -> %s", media_id, mime, size, path)
    return path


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


# --- Graph API sends ---------------------------------------------------------------


def send_text(to, body):
    return _send(to, {"type": "text", "text": {"body": body[:4096]}})


def send_image(to, link, caption):
    return _send(to, {"type": "image", "image": {"link": link, "caption": caption}})


def _send(to, content):
    payload = {"messaging_product": "whatsapp", "recipient_type": "individual", "to": to, **content}
    resp = requests.post(
        f"{GRAPH_URL}/{WHATSAPP_PHONE_NUMBER_ID}/messages",
        headers={"Authorization": f"Bearer {WHATSAPP_TOKEN}"},
        json=payload, timeout=GRAPH_TIMEOUT,
    )
    _raise_for_graph(resp, f"send {content['type']} to {to}")
    log.info("sent %s to %s", content["type"], to)
    return resp.json()


def _safe_send_text(to, body):
    """Send a text and log (never raise) if it fails: used for status and
    error messages, where there is nothing better to fall back to."""
    try:
        send_text(to, body)
    except Exception:
        log.exception("could not send text to %s: %r", to, body)


def _raise_for_graph(resp, what):
    if resp.ok:
        return
    try:
        err = resp.json().get("error", {})
        detail = f"{err.get('code')} {err.get('type')}: {err.get('message')}"
    except ValueError:
        detail = resp.text[:300]
    raise RuntimeError(f"{what} failed: HTTP {resp.status_code} {detail}")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
