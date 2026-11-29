"""Tests for the WhatsApp Cloud API webhook. No network: Graph API calls,
downloads and the image pipeline are mocked.

Run: python -m unittest discover -s tests -v
"""

import copy
import hashlib
import hmac
import json
import os
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import app  # noqa: E402
import common  # noqa: E402
from refurb import RefurbError  # noqa: E402

with open(os.path.join(os.path.dirname(__file__), "sample_text_payload.json"), encoding="utf-8") as f:
    TEXT_PAYLOAD = json.load(f)

SENDER = "919999999999"


def image_payload(message_id="wamid.IMG", media_id="MEDIA123"):
    p = copy.deepcopy(TEXT_PAYLOAD)
    msg = p["entry"][0]["changes"][0]["value"]["messages"][0]
    msg.pop("text")
    msg.update({"id": message_id, "type": "image",
                "image": {"id": media_id, "mime_type": "image/jpeg", "sha256": "x"}})
    return p


STATUS_PAYLOAD = {"object": "whatsapp_business_account", "entry": [{"id": "1", "changes": [{"value": {
    "messaging_product": "whatsapp", "metadata": {"phone_number_id": "1436201882914485"},
    "statuses": [{"id": "wamid.OUT", "status": "delivered", "recipient_id": SENDER}]},
    "field": "messages"}]}]}


class SyncExecutor:
    """Runs submitted jobs immediately, so tests can check what was sent."""

    def submit(self, fn, *args, **kwargs):
        fn(*args, **kwargs)


class WebhookTests(unittest.TestCase):
    def setUp(self):
        app._seen.clear()
        self.client = app.create_app("meta").test_client()
        self.patches = [
            mock.patch.object(app, "EXECUTOR", SyncExecutor()),
            mock.patch.object(app, "WHATSAPP_VERIFY_TOKEN", "verify-me"),
            mock.patch.object(app, "WHATSAPP_APP_SECRET", None),
            mock.patch.object(common, "PUBLIC_BASE_URL", "https://bot.example.com"),
            mock.patch.object(app, "send_text"),
            mock.patch.object(app, "send_image"),
        ]
        for p in self.patches:
            p.start()
        self.send_text, self.send_image = app.send_text, app.send_image

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def post(self, payload, headers=None):
        return self.client.post("/whatsapp", data=json.dumps(payload),
                                content_type="application/json", headers=headers or {})

    # --- parser -------------------------------------------------------------

    def test_parse_real_text_payload(self):
        self.assertEqual(app.parse_message(TEXT_PAYLOAD),
                         {"id": "wamid.TEST", "from": SENDER, "type": "text", "media_id": None})

    def test_parse_image_payload(self):
        self.assertEqual(app.parse_message(image_payload())["media_id"], "MEDIA123")

    def test_parse_status_and_junk(self):
        for payload in (STATUS_PAYLOAD, {}, None, [], {"entry": []}, {"entry": [{"changes": []}]}):
            self.assertIsNone(app.parse_message(payload), payload)

    # --- verification -------------------------------------------------------

    def test_verify_ok(self):
        r = self.client.get("/whatsapp?hub.mode=subscribe&hub.verify_token=verify-me&hub.challenge=12345")
        self.assertEqual((r.status_code, r.get_data(as_text=True)), (200, "12345"))
        self.assertTrue(r.content_type.startswith("text/plain"))

    def test_verify_wrong_token_or_mode(self):
        for qs in ("hub.mode=subscribe&hub.verify_token=nope&hub.challenge=1",
                   "hub.mode=other&hub.verify_token=verify-me&hub.challenge=1", ""):
            self.assertEqual(self.client.get(f"/whatsapp?{qs}").status_code, 403, qs)

    # --- inbound messages ---------------------------------------------------

    def test_text_message_gets_photo_request(self):
        r = self.post(TEXT_PAYLOAD)
        self.assertEqual(r.status_code, 200)
        self.send_text.assert_called_once_with(SENDER, app.NOT_IMAGE_MESSAGE)

    def test_duplicate_message_ignored(self):
        self.post(TEXT_PAYLOAD)
        r = self.post(TEXT_PAYLOAD)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.send_text.call_count, 1)

    def test_status_update_ignored(self):
        self.assertEqual(self.post(STATUS_PAYLOAD).status_code, 200)
        self.send_text.assert_not_called()

    def test_bad_json_still_200(self):
        r = self.client.post("/whatsapp", data="not json", content_type="application/json")
        self.assertEqual(r.status_code, 200)
        self.send_text.assert_not_called()

    def test_image_message_full_flow(self):
        out = os.path.join(app.OUTPUT_DIR, "abc_target.jpg")
        with mock.patch.object(app, "download_media", return_value="/tmp/in.jpg") as dl, \
                mock.patch.object(common, "make_target_image", return_value=(out, "Target preview. Fix: x")):
            self.assertEqual(self.post(image_payload()).status_code, 200)
        dl.assert_called_once_with("MEDIA123")
        self.send_text.assert_called_once_with(SENDER, common.WORKING_MESSAGE)
        self.send_image.assert_called_once_with(
            SENDER, "https://bot.example.com/static/outputs/abc_target.jpg", "Target preview. Fix: x")

    def test_long_caption_split(self):
        caption = "Target preview. To reach this, fix:\n" + "\n".join(f"- Scratch {i}" + "x" * 80 for i in range(14))
        out = os.path.join(app.OUTPUT_DIR, "abc_target.jpg")
        with mock.patch.object(app, "download_media", return_value="in.jpg"), \
                mock.patch.object(common, "make_target_image", return_value=(out, caption)):
            self.post(image_payload())
        sent_caption = self.send_image.call_args[0][2]
        self.assertLessEqual(len(sent_caption), app.CAPTION_LIMIT)
        self.assertEqual(self.send_text.call_args_list[-1], mock.call(SENDER, caption))

    def test_not_car_sends_caption_only(self):
        with mock.patch.object(app, "download_media", return_value="in.jpg"), \
                mock.patch.object(common, "make_target_image", return_value=(None, "Please send a car")):
            self.post(image_payload())
        self.send_image.assert_not_called()
        self.assertEqual(self.send_text.call_args_list[-1], mock.call(SENDER, "Please send a car"))

    def test_download_error_message(self):
        with mock.patch.object(app, "download_media", side_effect=RuntimeError("404")), \
                mock.patch.object(common, "make_target_image") as make:
            self.post(image_payload())
        make.assert_not_called()
        self.assertEqual(self.send_text.call_args_list[-1], mock.call(SENDER, common.DOWNLOAD_ERROR_MESSAGE))

    def test_refurb_error_message(self):
        with mock.patch.object(app, "download_media", return_value="in.jpg"), \
                mock.patch.object(common, "make_target_image", side_effect=RefurbError("service busy")):
            self.post(image_payload())
        self.assertIn("service busy", self.send_text.call_args_list[-1][0][1])

    def test_unexpected_error_message(self):
        with mock.patch.object(app, "download_media", return_value="in.jpg"), \
                mock.patch.object(common, "make_target_image", side_effect=ValueError("boom")):
            self.post(image_payload())
        self.assertEqual(self.send_text.call_args_list[-1], mock.call(SENDER, common.GENERIC_ERROR_MESSAGE))

    def test_send_image_failure_message(self):
        self.send_image.side_effect = RuntimeError("HTTP 400")
        out = os.path.join(app.OUTPUT_DIR, "abc_target.jpg")
        with mock.patch.object(app, "download_media", return_value="in.jpg"), \
                mock.patch.object(common, "make_target_image", return_value=(out, "cap")):
            self.post(image_payload())
        self.assertEqual(self.send_text.call_args_list[-1], mock.call(SENDER, common.SEND_ERROR_MESSAGE))

    def test_webhook_returns_before_job_finishes(self):
        release, done = threading.Event(), threading.Event()

        def slow_job(_message):
            release.wait(5)
            done.set()

        with mock.patch.object(app, "EXECUTOR", ThreadPoolExecutor(max_workers=1)), \
                mock.patch.object(app, "handle_image", slow_job):
            r = self.post(image_payload())
            self.assertEqual(r.status_code, 200)
            self.assertFalse(done.is_set())  # 200 came back while the job was still running
            release.set()
            self.assertTrue(done.wait(5))

    # --- status logging -------------------------------------------------------

    def test_failed_status_logged_in_full(self):
        payload = copy.deepcopy(STATUS_PAYLOAD)
        payload["entry"][0]["changes"][0]["value"]["statuses"] = [
            {"id": "wamid.OUT", "status": "failed", "timestamp": "1795877060", "recipient_id": SENDER,
             "errors": [{"code": 131047, "title": "Re-engagement message",
                         "message": "Re-engagement message",
                         "error_data": {"details": "More than 24 hours have passed"}}]},
            {"id": "wamid.OUT2", "status": "read", "recipient_id": SENDER},
        ]
        with self.assertLogs("whatsapp", level="INFO") as logs:
            r = self.post(payload)
        self.assertEqual(r.status_code, 200)
        out = "\n".join(logs.output)
        for part in ("status failed for message wamid.OUT to " + SENDER, "code=131047",
                     "title='Re-engagement message'", "message='Re-engagement message'",
                     "details='More than 24 hours have passed'",
                     "status read for message wamid.OUT2 to " + SENDER):
            self.assertIn(part, out)
        self.assertTrue(any(line.startswith("WARNING") and "131047" in line for line in logs.output))
        self.send_text.assert_not_called()

    def test_delivered_status_logged(self):
        with self.assertLogs("whatsapp", level="INFO") as logs:
            self.post(STATUS_PAYLOAD)
        self.assertIn(f"INFO:whatsapp:status delivered for message wamid.OUT to {SENDER} at None",
                      logs.output)

    # --- signature check (only when WHATSAPP_APP_SECRET is set) --------------

    def test_signature_required_when_secret_set(self):
        body = json.dumps(TEXT_PAYLOAD).encode()
        good = "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
        with mock.patch.object(app, "WHATSAPP_APP_SECRET", "s3cret"):
            bad = self.client.post("/whatsapp", data=body, content_type="application/json",
                                   headers={"X-Hub-Signature-256": "sha256=deadbeef"})
            ok = self.client.post("/whatsapp", data=body, content_type="application/json",
                                  headers={"X-Hub-Signature-256": good})
        self.assertEqual((bad.status_code, ok.status_code), (403, 200))
        self.send_text.assert_called_once_with(SENDER, app.NOT_IMAGE_MESSAGE)


class GraphCallTests(unittest.TestCase):
    """The real request shapes sent to the Graph API (requests is mocked)."""

    def setUp(self):
        self.patches = [mock.patch.object(app, "WHATSAPP_TOKEN", "tok"),
                        mock.patch.object(app, "WHATSAPP_PHONE_NUMBER_ID", "1436201882914485")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_send_image_request(self):
        resp = mock.Mock(ok=True, json=lambda: {"messages": [{"id": "wamid.OUT"}]})
        with mock.patch.object(app.requests, "post", return_value=resp) as post:
            app.send_image(SENDER, "https://x/y.jpg", "cap")
        url, kwargs = post.call_args[0][0], post.call_args[1]
        self.assertEqual(url, "https://graph.facebook.com/v25.0/1436201882914485/messages")
        self.assertEqual(kwargs["headers"], {"Authorization": "Bearer tok"})
        self.assertEqual(kwargs["json"], {"messaging_product": "whatsapp", "recipient_type": "individual",
                                          "to": SENDER, "type": "image",
                                          "image": {"link": "https://x/y.jpg", "caption": "cap"}})

    def test_download_media_requests(self):
        meta = mock.Mock(ok=True, json=lambda: {"url": "https://lookaside.example/abc", "mime_type": "image/jpeg"})
        img = mock.Mock(ok=True, headers={"Content-Type": "image/jpeg"})
        img.iter_content = lambda n: [b"\xff\xd8jpegdata"]
        with mock.patch.object(app.requests, "get", side_effect=[meta, img]) as get:
            path = app.download_media("MEDIA123")
        try:
            self.assertEqual(get.call_args_list[0][0][0], "https://graph.facebook.com/v25.0/MEDIA123")
            self.assertEqual(get.call_args_list[1][0][0], "https://lookaside.example/abc")
            for call in get.call_args_list:
                self.assertEqual(call[1]["headers"], {"Authorization": "Bearer tok"})
            self.assertTrue(path.endswith(".jpg"))
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"\xff\xd8jpegdata")
        finally:
            os.remove(path)

    def test_graph_error_is_raised_with_detail(self):
        resp = mock.Mock(ok=False, status_code=401,
                         json=lambda: {"error": {"code": 190, "type": "OAuthException", "message": "expired"}})
        with mock.patch.object(app.requests, "post", return_value=resp):
            with self.assertRaisesRegex(RuntimeError, "401 190 OAuthException: expired"):
                app.send_text(SENDER, "hi")


if __name__ == "__main__":
    unittest.main()
