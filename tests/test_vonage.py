"""Tests for the Vonage Messages API sandbox webhooks. No network: sends,
downloads and the image pipeline are mocked. Sample payloads follow the
shapes in Vonage's Messages API v1 spec.

Run: python -m unittest discover -s tests -v
"""

import copy
import json
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import app  # noqa: E402
import common  # noqa: E402
import vonage_bot  # noqa: E402
from refurb import RefurbError  # noqa: E402

HERE = os.path.dirname(__file__)


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return json.load(f)


TEXT = load("vonage_inbound_text.json")
IMAGE = load("vonage_inbound_image.json")
DELIVERED = load("vonage_status_delivered.json")
REJECTED = load("vonage_status_rejected.json")
SENDER = "447700900001"
IMAGE_URL = IMAGE["image"]["url"]


class SyncExecutor:
    def submit(self, fn, *args, **kwargs):
        fn(*args, **kwargs)


class VonageWebhookTests(unittest.TestCase):
    def setUp(self):
        vonage_bot._seen.clear()
        self.client = app.create_app("vonage").test_client()
        self.patches = [
            mock.patch.object(vonage_bot, "EXECUTOR", SyncExecutor()),
            mock.patch.object(common, "PUBLIC_BASE_URL", "https://bot.example.com"),
            mock.patch.object(vonage_bot, "send_text"),
            mock.patch.object(vonage_bot, "send_image"),
        ]
        for p in self.patches:
            p.start()
        self.send_text, self.send_image = vonage_bot.send_text, vonage_bot.send_image

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def post(self, path, payload):
        return self.client.post(path, data=json.dumps(payload), content_type="application/json")

    # --- routing ------------------------------------------------------------

    def test_provider_selects_routes(self):
        meta = app.create_app("meta").test_client()
        self.assertEqual(meta.post("/vonage/inbound", json=TEXT).status_code, 404)
        self.assertEqual(self.client.get("/whatsapp").status_code, 404)
        with self.assertRaises(ValueError):
            app.create_app("twilio")

    # --- parser -------------------------------------------------------------

    def test_parse_text(self):
        self.assertEqual(vonage_bot.parse_inbound(TEXT), {
            "id": "aaaaaaaa-bbbb-4ccc-8ddd-0123456789ab", "from": SENDER,
            "channel": "whatsapp", "type": "text", "image_url": None})

    def test_parse_image(self):
        msg = vonage_bot.parse_inbound(IMAGE)
        self.assertEqual((msg["type"], msg["image_url"]), ("image", IMAGE_URL))

    def test_parse_junk(self):
        for payload in (None, [], {}, {"message_uuid": "x"}, {"from": "1"}):
            self.assertIsNone(vonage_bot.parse_inbound(payload), payload)

    def test_e164_digits(self):
        for raw in ("+447700900001", "00447700900001", "44 7700 900001", "447700900001"):
            self.assertEqual(vonage_bot.e164_digits(raw), SENDER)

    # --- inbound ------------------------------------------------------------

    def test_text_gets_photo_request(self):
        self.assertEqual(self.post("/vonage/inbound", TEXT).status_code, 200)
        self.send_text.assert_called_once_with(SENDER, common.NOT_IMAGE_MESSAGE)

    def test_duplicate_uuid_ignored(self):
        self.post("/vonage/inbound", TEXT)
        self.assertEqual(self.post("/vonage/inbound", TEXT).status_code, 200)
        self.assertEqual(self.send_text.call_count, 1)

    def test_other_channel_ignored(self):
        payload = dict(TEXT, channel="messenger")
        self.assertEqual(self.post("/vonage/inbound", payload).status_code, 200)
        self.send_text.assert_not_called()

    def test_bad_json_still_200(self):
        r = self.client.post("/vonage/inbound", data="nope", content_type="application/json")
        self.assertEqual(r.status_code, 200)
        self.send_text.assert_not_called()

    def test_image_full_flow(self):
        out = os.path.join(common.OUTPUT_DIR, "abc_target.jpg")
        with mock.patch.object(vonage_bot, "download_image", return_value="in.jpg") as dl, \
                mock.patch.object(common, "make_target_image", return_value=(out, "Target preview. Fix: x")):
            self.assertEqual(self.post("/vonage/inbound", IMAGE).status_code, 200)
        dl.assert_called_once_with(IMAGE_URL)
        self.send_text.assert_called_once_with(SENDER, common.WORKING_MESSAGE)
        self.send_image.assert_called_once_with(
            SENDER, "https://bot.example.com/static/outputs/abc_target.jpg", "Target preview. Fix: x")

    def test_long_caption_split(self):
        caption = "Target preview. To reach this, fix:\n" + "\n".join(f"- Scratch {i}" + "x" * 80 for i in range(14))
        out = os.path.join(common.OUTPUT_DIR, "abc_target.jpg")
        with mock.patch.object(vonage_bot, "download_image", return_value="in.jpg"), \
                mock.patch.object(common, "make_target_image", return_value=(out, caption)):
            self.post("/vonage/inbound", IMAGE)
        self.assertLessEqual(len(self.send_image.call_args[0][2]), common.CAPTION_LIMIT)
        self.assertEqual(self.send_text.call_args_list[-1], mock.call(SENDER, caption))

    def test_download_error(self):
        with mock.patch.object(vonage_bot, "download_image", side_effect=RuntimeError("403")):
            self.post("/vonage/inbound", IMAGE)
        self.assertEqual(self.send_text.call_args_list[-1], mock.call(SENDER, common.DOWNLOAD_ERROR_MESSAGE))

    def test_refurb_error(self):
        with mock.patch.object(vonage_bot, "download_image", return_value="in.jpg"), \
                mock.patch.object(common, "make_target_image", side_effect=RefurbError("service busy")):
            self.post("/vonage/inbound", IMAGE)
        self.assertIn("service busy", self.send_text.call_args_list[-1][0][1])

    # --- status -------------------------------------------------------------

    def test_status_delivered_logged(self):
        with self.assertLogs("whatsapp", level="INFO") as logs:
            self.assertEqual(self.post("/vonage/status", DELIVERED).status_code, 200)
        self.assertTrue(any(line.startswith("INFO") and "status delivered for message "
                            "cccccccc-dddd-4eee-8fff-0123456789ab to 447700900001" in line
                            for line in logs.output))

    def test_status_rejected_logged_in_full(self):
        with self.assertLogs("whatsapp", level="INFO") as logs:
            self.assertEqual(self.post("/vonage/status", REJECTED).status_code, 200)
        out = "\n".join(logs.output)
        for part in ("status rejected", "type='https://developer.vonage.com/api-errors/messages#1000'",
                     "title=1000", "detail='Throttled - You have exceeded",
                     "instance='bf0ca0bf927b3b52e3cb03217e1a1ddf'"):
            self.assertIn(part, out)
        self.assertTrue(all(line.startswith("WARNING") for line in logs.output))

    def test_status_bad_json_still_200(self):
        r = self.client.post("/vonage/status", data="nope", content_type="application/json")
        self.assertEqual(r.status_code, 200)


class VonageSendTests(unittest.TestCase):
    """The real request shapes sent to the Messages API (requests is mocked)."""

    def setUp(self):
        self.patches = [mock.patch.object(vonage_bot, "VONAGE_API_KEY", "key"),
                        mock.patch.object(vonage_bot, "VONAGE_API_SECRET", "secret"),
                        mock.patch.object(vonage_bot, "VONAGE_SANDBOX_NUMBER", "+14157386102")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def accepted(self):
        return mock.Mock(ok=True, status_code=202, content=b"x",
                         json=lambda: {"message_uuid": "aaaaaaaa-bbbb-4ccc-8ddd-0123456789ab"})

    def test_send_image_request(self):
        with mock.patch.object(vonage_bot.requests, "post", return_value=self.accepted()) as post:
            vonage_bot.send_image("+" + SENDER, "https://x/y.jpg", "cap")
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://messages-sandbox.nexmo.com/v1/messages")
        self.assertEqual(kwargs["auth"], ("key", "secret"))
        self.assertEqual(kwargs["json"], {"from": "14157386102", "to": SENDER, "channel": "whatsapp",
                                          "message_type": "image",
                                          "image": {"url": "https://x/y.jpg", "caption": "cap"}})

    def test_send_text_request(self):
        with mock.patch.object(vonage_bot.requests, "post", return_value=self.accepted()) as post:
            vonage_bot.send_text(SENDER, "hi")
        self.assertEqual(post.call_args[1]["json"], {"from": "14157386102", "to": SENDER,
                                                     "channel": "whatsapp", "message_type": "text",
                                                     "text": "hi"})

    def test_send_error_has_problem_details(self):
        problem = {"type": "https://developer.vonage.com/api-errors#unauthorized", "title": "Unauthorized",
                   "detail": "You did not provide correct credentials.", "instance": "abc"}
        resp = mock.Mock(ok=False, status_code=401, json=lambda: problem)
        with mock.patch.object(vonage_bot.requests, "post", return_value=resp):
            with self.assertRaisesRegex(RuntimeError, "HTTP 401 .*did not provide correct credentials"):
                vonage_bot.send_text(SENDER, "hi")

    def test_download_image(self):
        img = mock.Mock(ok=True, headers={"Content-Type": "image/jpeg"})
        img.iter_content = lambda n: [b"\xff\xd8data"]
        with mock.patch.object(vonage_bot.requests, "get", return_value=img) as get:
            path = vonage_bot.download_image(IMAGE_URL)
        try:
            self.assertEqual(get.call_args[0][0], IMAGE_URL)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"\xff\xd8data")
        finally:
            os.remove(path)

    def test_download_rejects_non_image(self):
        resp = mock.Mock(ok=True, headers={"Content-Type": "text/html"})
        with mock.patch.object(vonage_bot.requests, "get", return_value=resp):
            with self.assertRaisesRegex(RuntimeError, "not an image"):
                vonage_bot.download_image(IMAGE_URL)


if __name__ == "__main__":
    unittest.main()
