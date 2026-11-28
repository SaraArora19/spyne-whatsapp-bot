import mimetypes
import os
import uuid

import requests
from dotenv import load_dotenv
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse

from refurb import RefurbError, make_target_image

load_dotenv()

TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
OUTPUT_DIR = os.path.join(STATIC_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")


def download_media(media_url, content_type):
    ext = mimetypes.guess_extension(content_type or "") or ".jpg"
    if ext == ".jpe":
        ext = ".jpg"
    path = os.path.join(OUTPUT_DIR, f"{uuid.uuid4().hex}{ext}")
    resp = requests.get(
        media_url, auth=(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN), timeout=30
    )
    resp.raise_for_status()
    with open(path, "wb") as f:
        f.write(resp.content)
    return path


def public_url(path):
    rel = os.path.relpath(path, STATIC_DIR).replace(os.sep, "/")
    return f"{PUBLIC_BASE_URL}/static/{rel}"


@app.route("/whatsapp", methods=["POST"])
def whatsapp():
    num_media = int(request.form.get("NumMedia", 0) or 0)
    media_url = request.form.get("MediaUrl0")
    content_type = request.form.get("MediaContentType0", "")

    resp = MessagingResponse()

    if num_media > 0 and media_url and content_type.startswith("image/"):
        input_path = download_media(media_url, content_type)
        try:
            output_path, caption = make_target_image(input_path)
        except RefurbError as exc:
            resp.message(f"Sorry, something went wrong: {exc}")
        else:
            msg = resp.message(caption)
            if output_path:
                msg.media(public_url(output_path))
    else:
        resp.message("Please send a photo of a vehicle.")

    return str(resp), 200, {"Content-Type": "application/xml"}


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
