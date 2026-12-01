"""WhatsApp webhook server for reconditioning target previews.

PROVIDER in .env picks the WhatsApp provider (default "meta"):

  meta    Meta WhatsApp Cloud API (Graph API)
          GET  /whatsapp  webhook verification
          POST /whatsapp  inbound messages and status updates
  vonage  Vonage Messages API sandbox, see vonage_bot.py
          POST /vonage/inbound, POST /vonage/status

Both answer 200 straight away and do the work in a background thread. A photo
is downloaded and kept until the dealer replies 1, 2 or 3 (see common.py).

Configuration for Meta (.env):
  WHATSAPP_TOKEN            access token (Bearer) for the Graph API
  WHATSAPP_PHONE_NUMBER_ID  the business phone number ID that sends replies
  WHATSAPP_VERIFY_TOKEN     the verify token you entered in the Meta app dashboard
  WHATSAPP_APP_SECRET       optional: if set, the X-Hub-Signature-256 header on
                            every POST is checked, so only Meta can trigger work
  GRAPH_API_VERSION         optional, default v25.0
Shared:
  PUBLIC_BASE_URL           public https URL of this server (for image links)
"""

import hashlib
import hmac
import json
import logging
import os

import requests
from flask import Blueprint, Flask, request

from common import (CAPTION_LIMIT, HTTP_TIMEOUT, NOT_IMAGE_MESSAGE, OUTPUT_DIR,  # noqa: F401
                    STATIC_DIR, TEXT_LIMIT, SeenIds, accept_photo, accept_text, log,
                    save_image_response)

PROVIDER = os.getenv("PROVIDER", "meta").strip().lower()

WHATSAPP_TOKEN = os.getenv("WHATSAPP_TOKEN")
WHATSAPP_PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
WHATSAPP_VERIFY_TOKEN = os.getenv("WHATSAPP_VERIFY_TOKEN")
WHATSAPP_APP_SECRET = os.getenv("WHATSAPP_APP_SECRET")
GRAPH_API_VERSION = os.getenv("GRAPH_API_VERSION", "v25.0")
GRAPH_URL = f"https://graph.facebook.com/{GRAPH_API_VERSION}"

meta_bp = Blueprint("meta", __name__)
_seen = SeenIds()


def create_app(provider=PROVIDER):
    """Build the Flask app with the routes for one provider."""
    flask_app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
    if provider == "vonage":
        import vonage_bot
        vonage_bot.check_config()
        flask_app.register_blueprint(vonage_bot.bp)
    elif provider == "meta":
        check_config()
        flask_app.register_blueprint(meta_bp)
    else:
        raise ValueError(f"PROVIDER must be 'meta' or 'vonage', not {provider!r}")
    if not os.getenv("PUBLIC_BASE_URL"):
        log.warning("missing in .env: PUBLIC_BASE_URL")
    log.info("WhatsApp provider: %s", provider)
    return flask_app


def check_config():
    missing = [name for name in ("WHATSAPP_TOKEN", "WHATSAPP_PHONE_NUMBER_ID", "WHATSAPP_VERIFY_TOKEN")
               if not os.getenv(name)]
    if missing:
        log.warning("missing in .env: %s", ", ".join(missing))
    if not WHATSAPP_APP_SECRET:
        log.warning("WHATSAPP_APP_SECRET not set: webhook signatures are not verified")


# --- webhook ------------------------------------------------------------------


@meta_bp.route("/whatsapp", methods=["GET"])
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


@meta_bp.route("/whatsapp", methods=["POST"])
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
    if _seen.is_duplicate(message["id"]):
        log.info("ignoring duplicate message %s", message["id"])
        return "OK", 200

    log.info("message %s from %s, type %s", message["id"], message["from"], message["type"])
    if message["type"] == "image" and message.get("media_id"):
        media_id = message["media_id"]
        accept_photo(message["id"], message["from"], lambda: download_media(media_id), send_text)
    else:
        accept_text(message["id"], message["from"], message.get("text"), send_text, send_image)
    return "OK", 200


def parse_message(payload):
    """Return {"id", "from", "type", "media_id", "text"} for the first
    inbound message, or None for status updates / payloads without messages."""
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
    text = (msg.get("text") or {}).get("body") if msg.get("type") == "text" else None
    return {"id": msg["id"], "from": msg["from"], "type": msg.get("type"), "media_id": media_id,
            "text": text}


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


# --- media download ---------------------------------------------------------------


def download_media(media_id):
    """Resolve the media ID to its (5-minute) URL and download it with the
    same Bearer token. Returns the saved file path."""
    headers = {"Authorization": f"Bearer {WHATSAPP_TOKEN}"}
    meta = requests.get(f"{GRAPH_URL}/{media_id}", headers=headers, timeout=HTTP_TIMEOUT)
    _raise_for_graph(meta, f"media lookup {media_id}")
    info = meta.json()
    url = info.get("url")
    if not url:
        raise RuntimeError(f"media lookup {media_id} returned no url: {info}")
    resp = requests.get(url, headers=headers, timeout=HTTP_TIMEOUT, stream=True)
    _raise_for_graph(resp, f"media download {media_id}")
    return save_image_response(resp, f"media {media_id}", info.get("mime_type", ""))


# --- Graph API sends ---------------------------------------------------------------


def send_text(to, body):
    return _send(to, {"type": "text", "text": {"body": body[:TEXT_LIMIT]}})


def send_image(to, link, caption):
    return _send(to, {"type": "image", "image": {"link": link, "caption": caption}})


def _send(to, content):
    payload = {"messaging_product": "whatsapp", "recipient_type": "individual", "to": to, **content}
    resp = requests.post(
        f"{GRAPH_URL}/{WHATSAPP_PHONE_NUMBER_ID}/messages",
        headers={"Authorization": f"Bearer {WHATSAPP_TOKEN}"},
        json=payload, timeout=HTTP_TIMEOUT,
    )
    _raise_for_graph(resp, f"send {content['type']} to {to}")
    log.info("sent %s to %s", content["type"], to)
    return resp.json()


def _raise_for_graph(resp, what):
    if resp.ok:
        return
    try:
        err = resp.json().get("error", {})
        detail = f"{err.get('code')} {err.get('type')}: {err.get('message')}"
    except ValueError:
        detail = resp.text[:300]
    raise RuntimeError(f"{what} failed: HTTP {resp.status_code} {detail}")


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
