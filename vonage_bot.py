"""Vonage Messages API (sandbox) webhooks, used when PROVIDER=vonage.

POST /vonage/inbound  inbound WhatsApp messages: answers 200 at once and does
                      the work in a background thread (photo -> menu ->
                      dealer replies 1/2/3, see common.py)
POST /vonage/status   message status updates: logged in full

Payload shapes follow Vonage's Messages API v1 spec (developer.vonage.com,
"messages" OpenAPI file): InboundWhatsAppTextMessage / InboundWhatsAppImageMessage,
WhatsAppStatusMessage, OutboundWhatsAppText / OutboundWhatsAppImage.

Configuration (.env):
  VONAGE_API_KEY, VONAGE_API_SECRET  basic auth for sending
  VONAGE_SANDBOX_NUMBER              the sandbox's WhatsApp number (the "from")
  VONAGE_MESSAGES_URL                optional, default the sandbox endpoint
  PUBLIC_BASE_URL                    public https URL of this server
"""

import json
import logging
import os
import re

import requests
from flask import Blueprint, request

from common import (HTTP_TIMEOUT, TEXT_LIMIT, SeenIds, accept_photo, accept_text, log,
                    save_image_response)

VONAGE_API_KEY = os.getenv("VONAGE_API_KEY")
VONAGE_API_SECRET = os.getenv("VONAGE_API_SECRET")
VONAGE_SANDBOX_NUMBER = os.getenv("VONAGE_SANDBOX_NUMBER", "")
VONAGE_MESSAGES_URL = os.getenv("VONAGE_MESSAGES_URL", "https://messages-sandbox.nexmo.com/v1/messages")

FAILED_STATUSES = {"rejected", "undeliverable", "failed"}

bp = Blueprint("vonage", __name__)
_seen = SeenIds()


def check_config():
    missing = [name for name in ("VONAGE_API_KEY", "VONAGE_API_SECRET", "VONAGE_SANDBOX_NUMBER")
               if not os.getenv(name)]
    if missing:
        log.warning("missing in .env: %s", ", ".join(missing))


def e164_digits(number):
    """Vonage wants E.164 digits only: no '+', no leading '00', no spaces."""
    digits = re.sub(r"\D", "", str(number or ""))
    return digits[2:] if digits.startswith("00") else digits


# --- webhooks ---------------------------------------------------------------------


@bp.route("/vonage/inbound", methods=["POST"])
def inbound():
    payload = request.get_json(silent=True)
    try:
        message = parse_inbound(payload)
    except Exception:
        log.exception("could not parse Vonage inbound payload: %r", payload)
        return "OK", 200
    if message is None:
        log.warning("ignoring Vonage inbound payload without a message: %r", payload)
        return "OK", 200
    if message["channel"] != "whatsapp":
        log.warning("ignoring %s message %s (only whatsapp is handled)", message["channel"], message["id"])
        return "OK", 200
    if _seen.is_duplicate(message["id"]):
        log.info("ignoring duplicate message %s", message["id"])
        return "OK", 200

    log.info("message %s from %s, type %s", message["id"], message["from"], message["type"])
    if message["type"] == "image" and message.get("image_url"):
        url = message["image_url"]
        accept_photo(message["id"], message["from"], lambda: download_image(url), send_text)
    else:
        accept_text(message["id"], message["from"], message.get("text"), send_text, send_image)
    return "OK", 200


@bp.route("/vonage/status", methods=["POST"])
def status():
    payload = request.get_json(silent=True)
    try:
        log_status(payload)
    except Exception:
        log.exception("could not log Vonage status: %r", payload)
    return "OK", 200


def parse_inbound(payload):
    """Return {"id", "from", "channel", "type", "image_url", "text"} or None."""
    if not isinstance(payload, dict):
        return None
    message_uuid, sender = payload.get("message_uuid"), payload.get("from")
    if not message_uuid or not sender:
        return None
    image = payload.get("image") if isinstance(payload.get("image"), dict) else {}
    message_type = payload.get("message_type")
    text = payload.get("text") if message_type == "text" else None
    return {"id": message_uuid, "from": e164_digits(sender), "channel": payload.get("channel"),
            "type": message_type, "image_url": image.get("url") if message_type == "image" else None,
            "text": text if isinstance(text, str) else None}


def log_status(payload):
    """Log a status webhook in full: status, message UUID, recipient and the
    whole error object (type, title, detail, instance). rejected /
    undeliverable statuses and anything with an error are logged at WARNING."""
    if not isinstance(payload, dict):
        log.warning("Vonage status payload is not an object: %r", payload)
        return
    state, error = payload.get("status"), payload.get("error")
    level = logging.WARNING if state in FAILED_STATUSES or error else logging.INFO
    log.log(level, "status %s for message %s to %s from %s at %s (channel %s)",
            state, payload.get("message_uuid"), payload.get("to"), payload.get("from"),
            payload.get("timestamp"), payload.get("channel"))
    if isinstance(error, dict):
        log.log(level, "  error: type=%r title=%r detail=%r instance=%r",
                error.get("type"), error.get("title"), error.get("detail"), error.get("instance"))
    if error:
        log.log(level, "  error raw: %s", json.dumps(error, ensure_ascii=False))
    log.log(level, "  status raw: %s", json.dumps(payload, ensure_ascii=False))


# --- media download ---------------------------------------------------------------


def download_image(url):
    """Download the inbound media URL (plain GET; works unless Enhanced
    Inbound Media Security is turned on, which needs a JWT)."""
    resp = requests.get(url, timeout=HTTP_TIMEOUT, stream=True)
    if not resp.ok:
        raise RuntimeError(f"media download failed: HTTP {resp.status_code} {url}")
    return save_image_response(resp, f"media {url}")


# --- sends --------------------------------------------------------------------------


def send_text(to, body):
    return _send(to, {"message_type": "text", "text": body[:TEXT_LIMIT]})


def send_image(to, url, caption):
    return _send(to, {"message_type": "image", "image": {"url": url, "caption": caption}})


def _send(to, content):
    payload = {"from": e164_digits(VONAGE_SANDBOX_NUMBER), "to": e164_digits(to),
               "channel": "whatsapp", **content}
    resp = requests.post(VONAGE_MESSAGES_URL, auth=(VONAGE_API_KEY or "", VONAGE_API_SECRET or ""),
                         headers={"Accept": "application/json"}, json=payload, timeout=HTTP_TIMEOUT)
    _raise_for_vonage(resp, f"send {content['message_type']} to {payload['to']}")
    body = resp.json() if resp.content else {}
    log.info("sent %s to %s (message_uuid %s)", content["message_type"], payload["to"],
             body.get("message_uuid"))
    return body


def _raise_for_vonage(resp, what):
    """Vonage errors are RFC 7807 problem objects: type, title, detail,
    instance, and sometimes invalid_parameters."""
    if resp.ok:
        return
    try:
        detail = json.dumps(resp.json(), ensure_ascii=False)
    except ValueError:
        detail = resp.text[:500]
    raise RuntimeError(f"{what} failed: HTTP {resp.status_code} {detail}")
