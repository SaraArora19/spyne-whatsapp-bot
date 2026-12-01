"""Tests for the WhatsApp Cloud API webhook and the shared conversation in
common.py. No network: Graph API calls, downloads and the image pipeline are
mocked.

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
OUT = os.path.join(common.OUTPUT_DIR, "abc_target.jpg")
OUT_URL = "https://bot.example.com/static/outputs/abc_target.jpg"


def image_payload(message_id="wamid.IMG", media_id="MEDIA123"):
    p = copy.deepcopy(TEXT_PAYLOAD)
    msg = p["entry"][0]["changes"][0]["value"]["messages"][0]
    msg.pop("text")
    msg.update({"id": message_id, "type": "image",
                "image": {"id": media_id, "mime_type": "image/jpeg", "sha256": "x"}})
    return p


_text_ids = iter(range(10 ** 6))


def text_payload(body, message_id=None):
    p = copy.deepcopy(TEXT_PAYLOAD)
    msg = p["entry"][0]["changes"][0]["value"]["messages"][0]
    msg.update({"id": message_id or f"wamid.TXT{next(_text_ids)}", "text": {"body": body}})
    return p


STATUS_PAYLOAD = {"object": "whatsapp_business_account", "entry": [{"id": "1", "changes": [{"value": {
    "messaging_product": "whatsapp", "metadata": {"phone_number_id": "1436201882914485"},
    "statuses": [{"id": "wamid.OUT", "status": "delivered", "recipient_id": SENDER}]},
    "field": "messages"}]}]}


class SyncExecutor:
    """Runs submitted jobs immediately, so tests can check what was sent."""

    def submit(self, fn, *args, **kwargs):
        fn(*args, **kwargs)


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


class WebhookTests(unittest.TestCase):
    def setUp(self):
        app._seen.clear()
        self.client = app.create_app("meta").test_client()
        self.clock = FakeClock()
        self.patches = [
            mock.patch.object(common, "EXECUTOR", SyncExecutor()),
            mock.patch.object(common, "INTAKE_EXECUTOR", SyncExecutor()),
            mock.patch.object(common, "PENDING", common.PendingPhotos(clock=self.clock)),
            mock.patch.object(app, "WHATSAPP_VERIFY_TOKEN", "verify-me"),
            mock.patch.object(app, "WHATSAPP_APP_SECRET", None),
            mock.patch.object(common, "PUBLIC_BASE_URL", "https://bot.example.com"),
            mock.patch.object(app, "send_text"),
            mock.patch.object(app, "send_image"),
            mock.patch.object(app, "download_media", side_effect=lambda media_id: f"in_{media_id}.jpg"),
            mock.patch.object(common, "make_target_image", return_value=(OUT, "Target preview. Fix: x")),
            mock.patch.object(common, "list_issues", return_value="Fix before reconditioning:\n- Dent"),
        ]
        for p in self.patches:
            p.start()
        self.send_text, self.send_image = app.send_text, app.send_image
        self.download, self.make, self.issues = app.download_media, common.make_target_image, common.list_issues

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def post(self, payload, headers=None):
        return self.client.post("/whatsapp", data=json.dumps(payload),
                                content_type="application/json", headers=headers or {})

    def photo_then(self, reply, media_id="MEDIA123"):
        """Send a photo, then a text reply; return the reply's status code."""
        self.assertEqual(self.post(image_payload(media_id=media_id)).status_code, 200)
        return self.post(text_payload(reply)).status_code

    def texts(self):
        return [c[0][1] for c in self.send_text.call_args_list]

    # --- parser -------------------------------------------------------------

    def test_parse_real_text_payload(self):
        self.assertEqual(app.parse_message(TEXT_PAYLOAD),
                         {"id": "wamid.TEST", "from": SENDER, "type": "text", "media_id": None,
                          "text": "hi"})

    def test_parse_image_payload(self):
        msg = app.parse_message(image_payload())
        self.assertEqual((msg["media_id"], msg["text"]), ("MEDIA123", None))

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

    # --- conversation -------------------------------------------------------

    def test_text_without_pending_photo_gets_photo_request(self):
        r = self.post(TEXT_PAYLOAD)
        self.assertEqual(r.status_code, 200)
        self.send_text.assert_called_once_with(SENDER, app.NOT_IMAGE_MESSAGE)

    def test_choice_without_pending_photo_gets_photo_request(self):
        self.post(text_payload("1"))
        self.send_text.assert_called_once_with(SENDER, common.NOT_IMAGE_MESSAGE)
        self.make.assert_not_called()

    def test_photo_is_downloaded_and_menu_sent_without_running_pipeline(self):
        self.assertEqual(self.post(image_payload()).status_code, 200)
        self.download.assert_called_once_with("MEDIA123")
        self.send_text.assert_called_once_with(SENDER, common.MENU_MESSAGE)
        self.make.assert_not_called()
        self.issues.assert_not_called()
        self.send_image.assert_not_called()
        self.assertTrue(common.PENDING.has(SENDER))

    def test_reply_1_studio_image_short_caption(self):
        self.make.return_value = (OUT, "Target preview.")
        self.assertEqual(self.photo_then("1"), 200)
        self.make.assert_called_once_with("in_MEDIA123.jpg", with_issues=False)
        self.issues.assert_not_called()
        self.send_image.assert_called_once_with(SENDER, OUT_URL, "Target preview.")
        self.assertEqual(self.texts(), [common.MENU_MESSAGE, common.WORKING_MESSAGE])
        self.assertFalse(common.PENDING.has(SENDER))

    def test_reply_2_issue_list_only(self):
        self.photo_then("2")
        self.issues.assert_called_once_with("in_MEDIA123.jpg")
        self.make.assert_not_called()
        self.send_image.assert_not_called()
        self.assertEqual(self.texts(), [common.MENU_MESSAGE, common.ISSUES_WORKING_MESSAGE,
                                        "Fix before reconditioning:\n- Dent"])
        self.assertFalse(common.PENDING.has(SENDER))

    def test_reply_3_both(self):
        self.photo_then("3")
        self.make.assert_called_once_with("in_MEDIA123.jpg", with_issues=True)
        self.send_image.assert_called_once_with(SENDER, OUT_URL, "Target preview. Fix: x")
        self.assertEqual(self.texts(), [common.MENU_MESSAGE, common.WORKING_MESSAGE])

    def test_reply_words(self):
        for word, mode_call in (("Studio", "make"), ("issues please", "issues"), ("both", "make")):
            with self.subTest(word=word):
                self.make.reset_mock()
                self.issues.reset_mock()
                self.photo_then(word, media_id=f"M_{word}")
                getattr(self, mode_call).assert_called_once()
                app._seen.clear()

    def test_invalid_reply_resends_menu_and_keeps_photo(self):
        self.photo_then("what?")
        self.make.assert_not_called()
        self.assertEqual(self.texts(), [common.MENU_MESSAGE, common.MENU_MESSAGE])
        self.post(text_payload("2"))
        self.issues.assert_called_once_with("in_MEDIA123.jpg")

    def test_second_choice_after_job_gets_photo_request(self):
        self.photo_then("3")
        self.post(text_payload("1"))
        self.assertEqual(self.make.call_count, 1)
        self.assertEqual(self.texts()[-1], common.NOT_IMAGE_MESSAGE)

    def test_pending_photo_expires_after_15_minutes(self):
        self.post(image_payload())
        self.clock.t += 15 * 60 + 1
        self.post(text_payload("1"))
        self.make.assert_not_called()
        self.assertEqual(self.texts()[-1], common.NOT_IMAGE_MESSAGE)

    def test_pending_photo_still_valid_before_expiry(self):
        self.post(image_payload())
        self.clock.t += 15 * 60 - 1
        self.post(text_payload("1"))
        self.make.assert_called_once_with("in_MEDIA123.jpg", with_issues=False)

    def test_new_photo_replaces_pending(self):
        self.post(image_payload(message_id="wamid.A", media_id="A"))
        self.clock.t += 1
        self.post(image_payload(message_id="wamid.B", media_id="B"))
        self.post(text_payload("3"))
        self.make.assert_called_once_with("in_B.jpg", with_issues=True)
        self.assertEqual(self.texts().count(common.MENU_MESSAGE), 2)

    def test_failed_new_photo_drops_old_pending(self):
        self.post(image_payload(message_id="wamid.A", media_id="A"))
        self.download.side_effect = RuntimeError("404")
        self.post(image_payload(message_id="wamid.B", media_id="B"))
        self.assertEqual(self.texts()[-1], common.DOWNLOAD_ERROR_MESSAGE)
        self.post(text_payload("1"))
        self.make.assert_not_called()
        self.assertEqual(self.texts()[-1], common.NOT_IMAGE_MESSAGE)

    def test_duplicate_message_ignored(self):
        self.post(TEXT_PAYLOAD)
        r = self.post(TEXT_PAYLOAD)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.send_text.call_count, 1)

    def test_duplicate_photo_ignored(self):
        self.post(image_payload())
        self.post(image_payload())
        self.download.assert_called_once()
        self.assertEqual(self.texts(), [common.MENU_MESSAGE])

    def test_status_update_ignored(self):
        self.assertEqual(self.post(STATUS_PAYLOAD).status_code, 200)
        self.send_text.assert_not_called()

    def test_bad_json_still_200(self):
        r = self.client.post("/whatsapp", data="not json", content_type="application/json")
        self.assertEqual(r.status_code, 200)
        self.send_text.assert_not_called()

    # --- job results and errors ---------------------------------------------

    def test_long_caption_split(self):
        caption = "Target preview. To reach this, fix:\n" + "\n".join(f"- Scratch {i}" + "x" * 80 for i in range(14))
        self.make.return_value = (OUT, caption)
        self.photo_then("3")
        sent_caption = self.send_image.call_args[0][2]
        self.assertLessEqual(len(sent_caption), app.CAPTION_LIMIT)
        self.assertEqual(self.send_text.call_args_list[-1], mock.call(SENDER, caption))

    def test_not_car_sends_caption_only(self):
        self.make.return_value = (None, "Please send a car")
        self.photo_then("1")
        self.send_image.assert_not_called()
        self.assertEqual(self.send_text.call_args_list[-1], mock.call(SENDER, "Please send a car"))

    def test_download_error_message(self):
        self.download.side_effect = RuntimeError("404")
        self.post(image_payload())
        self.assertEqual(self.texts(), [common.DOWNLOAD_ERROR_MESSAGE])
        self.assertFalse(common.PENDING.has(SENDER))

    def test_refurb_error_message(self):
        self.make.side_effect = RefurbError("service busy")
        self.photo_then("3")
        self.assertIn("service busy", self.texts()[-1])

    def test_issues_refurb_error_message(self):
        self.issues.side_effect = RefurbError("service busy")
        self.photo_then("2")
        self.assertEqual(self.texts()[-1], "Sorry, I couldn't check your photo: service busy")

    def test_unexpected_error_message(self):
        self.make.side_effect = ValueError("boom")
        self.photo_then("3")
        self.assertEqual(self.send_text.call_args_list[-1], mock.call(SENDER, common.GENERIC_ERROR_MESSAGE))

    def test_send_image_failure_message(self):
        self.send_image.side_effect = RuntimeError("HTTP 400")
        self.photo_then("1")
        self.assertEqual(self.send_text.call_args_list[-1], mock.call(SENDER, common.SEND_ERROR_MESSAGE))

    # --- quick 200 ----------------------------------------------------------

    def test_webhook_returns_before_download_finishes(self):
        release, done = threading.Event(), threading.Event()

        def slow_download(_media_id):
            release.wait(5)
            done.set()
            return "in.jpg"

        self.download.side_effect = slow_download
        with mock.patch.object(common, "INTAKE_EXECUTOR", ThreadPoolExecutor(max_workers=1)) as pool:
            r = self.post(image_payload())
            self.assertEqual(r.status_code, 200)
            self.assertFalse(done.is_set())  # 200 came back while the download was still running
            release.set()
            pool.shutdown(wait=True)
        self.assertTrue(common.PENDING.has(SENDER))

    def test_webhook_returns_before_job_finishes(self):
        release, done = threading.Event(), threading.Event()

        def slow_make(*_args, **_kwargs):
            release.wait(5)
            done.set()
            return OUT, "cap"

        self.post(image_payload())
        self.make.side_effect = slow_make
        with mock.patch.object(common, "EXECUTOR", ThreadPoolExecutor(max_workers=1)) as pool:
            r = self.post(text_payload("3"))
            self.assertEqual(r.status_code, 200)
            self.assertFalse(done.is_set())
            release.set()
            pool.shutdown(wait=True)
        self.assertTrue(done.is_set())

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


class ConversationUnitTests(unittest.TestCase):
    """common.parse_choice and common.PendingPhotos on their own."""

    def test_parse_choice(self):
        cases = {"1": "studio", " 2 ": "issues", "3.": "both", "3️⃣": "both", "1 - studio": "studio",
                 "option 2": "issues", "Studio": "studio", "studio finish": "studio",
                 "Issues": "issues", "issue list only": "issues", "BOTH": "both",
                 "studio and issues": "both", "hi": None, "": None, None: None,
                 "I have 3 cars to do today": None, "4": None, "ok": None}
        for text, expected in cases.items():
            self.assertEqual(common.parse_choice(text), expected, text)

    def test_pending_out_of_order_download_keeps_newest(self):
        pending = common.PendingPhotos(clock=FakeClock(100))
        self.assertTrue(pending.put("a", "new.jpg", received_at=100))
        self.assertFalse(pending.put("a", "old.jpg", received_at=99))
        self.assertEqual(pending.pop("a"), "new.jpg")
        self.assertIsNone(pending.pop("a"))

    def test_pending_is_per_sender_and_expires(self):
        clock = FakeClock(0)
        pending = common.PendingPhotos(ttl=60, clock=clock)
        pending.put("a", "a.jpg", 0)
        pending.put("b", "b.jpg", 30)
        clock.t = 61
        self.assertFalse(pending.has("a"))
        self.assertEqual(pending.pop("b"), "b.jpg")

    def test_pending_thread_safe_single_pop(self):
        pending = common.PendingPhotos()
        pending.put("a", "a.jpg", pending.now())
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: pending.pop("a"), range(50)))
        self.assertEqual([r for r in results if r], ["a.jpg"])

    def test_run_target_job_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            common.run_target_job("m", SENDER, "in.jpg", mock.Mock(), mock.Mock(), mode="fast")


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
