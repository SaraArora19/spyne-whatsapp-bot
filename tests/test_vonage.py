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
import refurb  # noqa: E402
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


OUT = os.path.join(common.OUTPUT_DIR, "abc_target.jpg")
OUT_URL = "https://bot.example.com/static/outputs/abc_target.jpg"

# A fake Gemini analysis; captions are built from it by the real refurb helpers.
DENT = {"type": "dent", "location": "front door", "severity": "moderate", "box_2d": [1, 1, 50, 50]}
ANALYSIS = {"shot_type": "exterior", "ground_side": "bottom", "rotation": 0, "issues": [DENT]}
ISSUE_TEXT = "Fix before reconditioning:\n- Dent, front door [moderate]: needs repair"
STUDIO_CAPTION = "Target preview."
BOTH_CAPTION = ("Target preview. To reach this, fix:\n"
                "- Dent, front door [moderate]: needs repair (not shown fixed)")
MAKE_RESULT = (OUT, "caption is rebuilt by common", {"tip": None, "background": "studio"})
NAT_OUT = os.path.join(common.OUTPUT_DIR, "abc_natural.jpg")
NAT_URL = "https://bot.example.com/static/outputs/abc_natural.jpg"
NATURAL_CAPTION = ("Target preview (natural lighting). To reach this, fix:\n"
                   "- Dent, front door [moderate]: needs repair (not shown fixed)")
NAT_RESULT = (NAT_OUT, "caption is rebuilt by common", {"tip": None, "background": "original"})


def fake_make(input_path, analysis=None, keep_background=False):
    return NAT_RESULT if keep_background else MAKE_RESULT


class SyncExecutor:
    def submit(self, fn, *args, **kwargs):
        fn(*args, **kwargs)


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


_ids = iter(range(10 ** 6))


def text(body):
    return dict(TEXT, message_uuid=f"text-{next(_ids)}", text=body)


def image(url=IMAGE_URL, message_uuid=None):
    return dict(IMAGE, message_uuid=message_uuid or f"image-{next(_ids)}", image={"url": url})


class VonageWebhookTests(unittest.TestCase):
    def setUp(self):
        vonage_bot._seen.clear()
        self.client = app.create_app("vonage").test_client()
        self.clock = FakeClock()
        self.patches = [
            mock.patch.object(common, "EXECUTOR", SyncExecutor()),
            mock.patch.object(common, "INTAKE_EXECUTOR", SyncExecutor()),
            mock.patch.object(common, "PENDING", common.PendingPhotos(clock=self.clock)),
            mock.patch.object(common, "PUBLIC_BASE_URL", "https://bot.example.com"),
            mock.patch.object(vonage_bot, "send_text"),
            mock.patch.object(vonage_bot, "send_image"),
            mock.patch.object(vonage_bot, "download_image",
                              side_effect=lambda url: "in_" + url.rsplit("/", 1)[-1] + ".jpg"),
            mock.patch.object(common, "make_target_image_with_info", return_value=MAKE_RESULT),
            mock.patch.object(common, "analyse_photo", return_value=ANALYSIS),
        ]
        for p in self.patches:
            p.start()
        self.send_text, self.send_image = vonage_bot.send_text, vonage_bot.send_image
        self.download, self.make = vonage_bot.download_image, common.make_target_image_with_info
        self.analyse = common.analyse_photo
        self.in_path = "in_" + IMAGE_URL.rsplit("/", 1)[-1] + ".jpg"

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def post(self, path, payload):
        return self.client.post(path, data=json.dumps(payload), content_type="application/json")

    def photo_then(self, reply):
        self.assertEqual(self.post("/vonage/inbound", image()).status_code, 200)
        return self.post("/vonage/inbound", text(reply)).status_code

    def texts(self):
        return [c[0][1] for c in self.send_text.call_args_list]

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
            "channel": "whatsapp", "type": "text", "image_url": None,
            "text": "Hello from Vonage!"})

    def test_parse_image(self):
        msg = vonage_bot.parse_inbound(IMAGE)
        self.assertEqual((msg["type"], msg["image_url"], msg["text"]), ("image", IMAGE_URL, None))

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

    def test_choice_without_pending_photo_gets_photo_request(self):
        self.post("/vonage/inbound", text("2"))
        self.send_text.assert_called_once_with(SENDER, common.NOT_IMAGE_MESSAGE)
        self.analyse.assert_not_called()

    def test_photo_sends_menu_and_does_not_run_pipeline(self):
        self.assertEqual(self.post("/vonage/inbound", IMAGE).status_code, 200)
        self.download.assert_called_once_with(IMAGE_URL)
        self.send_text.assert_called_once_with(SENDER, common.MENU_MESSAGE)
        self.make.assert_not_called()
        self.analyse.assert_not_called()
        self.send_image.assert_not_called()

    def test_reply_1_studio(self):
        self.assertEqual(self.photo_then("1"), 200)
        self.make.assert_called_once_with(self.in_path, analysis=ANALYSIS, keep_background=False)
        self.send_image.assert_called_once_with(SENDER, OUT_URL, STUDIO_CAPTION)
        self.assertEqual(self.texts(), [common.MENU_MESSAGE, common.WORKING_MESSAGE, common.MORE_HINT])
        self.assertTrue(common.PENDING.has(SENDER))

    def test_reply_2_issues_only(self):
        self.photo_then("2")
        self.analyse.assert_called_once_with(self.in_path)
        self.make.assert_not_called()
        self.send_image.assert_not_called()
        self.assertEqual(self.texts()[-2:], [ISSUE_TEXT, common.MORE_HINT])

    def test_reply_3_both(self):
        self.photo_then("3")
        self.make.assert_called_once_with(self.in_path, analysis=ANALYSIS, keep_background=False)
        self.send_image.assert_called_once_with(SENDER, OUT_URL, BOTH_CAPTION)

    def test_reply_word_both(self):
        self.photo_then("Both please")
        self.make.assert_called_once_with(self.in_path, analysis=ANALYSIS, keep_background=False)
        self.send_image.assert_called_once_with(SENDER, OUT_URL, BOTH_CAPTION)

    def test_invalid_reply_resends_menu(self):
        self.photo_then("hello?")
        self.make.assert_not_called()
        self.assertEqual(self.texts(), [common.MENU_MESSAGE, common.MENU_MESSAGE])
        self.post("/vonage/inbound", text("issues"))
        self.analyse.assert_called_once_with(self.in_path)
        self.assertTrue(common.PENDING.has(SENDER))

    # --- one photo, several choices -------------------------------------------

    def test_2_then_1_on_one_photo(self):
        self.photo_then("2")
        self.post("/vonage/inbound", text("1"))
        self.analyse.assert_called_once_with(self.in_path)
        self.make.assert_called_once_with(self.in_path, analysis=ANALYSIS, keep_background=False)
        self.send_image.assert_called_once_with(SENDER, OUT_URL, STUDIO_CAPTION)
        self.assertNotIn(common.NOT_IMAGE_MESSAGE, self.texts())

    def test_several_options_in_one_reply(self):
        for reply in ("1 2", "1,3", "studio and issues"):
            with self.subTest(reply=reply):
                common.PENDING.clear()
                for m in (self.make, self.analyse, self.send_image, self.send_text):
                    m.reset_mock()
                self.photo_then(reply)
                self.analyse.assert_called_once()
                self.make.assert_called_once()
                self.send_image.assert_called_once_with(SENDER, OUT_URL, BOTH_CAPTION)
                self.assertNotIn(ISSUE_TEXT, self.texts())

    def test_repeating_an_option_resends_cached_result(self):
        self.photo_then("2")
        self.post("/vonage/inbound", text("2"))
        self.post("/vonage/inbound", text("3"))
        self.post("/vonage/inbound", text("3"))
        self.analyse.assert_called_once()
        self.make.assert_called_once()
        self.assertEqual(self.texts().count(ISSUE_TEXT), 2)
        self.assertEqual(self.send_image.call_args_list, [mock.call(SENDER, OUT_URL, BOTH_CAPTION)] * 2)

    # --- option 4: natural lighting --------------------------------------------

    def test_reply_4_natural_lighting(self):
        self.make.side_effect = fake_make
        self.photo_then("4")
        self.make.assert_called_once_with(self.in_path, analysis=ANALYSIS, keep_background=True)
        self.send_image.assert_called_once_with(SENDER, NAT_URL, NATURAL_CAPTION)
        self.assertEqual(self.texts()[-1], common.MORE_HINT)

    def test_4_after_2_does_not_call_gemini_again(self):
        self.make.side_effect = fake_make
        self.photo_then("2")
        self.post("/vonage/inbound", text("4"))
        self.analyse.assert_called_once()
        self.make.assert_called_once_with(self.in_path, analysis=ANALYSIS, keep_background=True)

    def test_repeating_4_resends_cached_result(self):
        self.make.side_effect = fake_make
        self.photo_then("4")
        self.post("/vonage/inbound", text("4"))
        self.make.assert_called_once()
        self.assertEqual(self.send_image.call_args_list, [mock.call(SENDER, NAT_URL, NATURAL_CAPTION)] * 2)

    def test_1_4_in_one_reply(self):
        self.make.side_effect = fake_make
        self.photo_then("1 4")
        self.analyse.assert_called_once()
        self.assertEqual(self.send_image.call_args_list, [mock.call(SENDER, OUT_URL, STUDIO_CAPTION),
                                                          mock.call(SENDER, NAT_URL, NATURAL_CAPTION)])

    def test_number_in_sentence_is_not_option_4(self):
        self.photo_then("I have 4 cars")
        self.make.assert_not_called()
        self.assertEqual(self.texts()[-1], common.MENU_MESSAGE)

    # --- expiry and replacement ------------------------------------------------

    def test_pending_photo_expires(self):
        self.post("/vonage/inbound", image())
        self.clock.t += common.PENDING_TTL + 1
        self.post("/vonage/inbound", text("3"))
        self.make.assert_not_called()
        self.assertEqual(self.texts()[-1], common.NOT_IMAGE_MESSAGE)

    def test_pending_photo_expires_15_minutes_after_last_use(self):
        self.photo_then("2")
        self.clock.t += common.PENDING_TTL - 1
        self.post("/vonage/inbound", text("1"))
        self.make.assert_called_once()
        self.clock.t += common.PENDING_TTL + 1
        self.post("/vonage/inbound", text("2"))
        self.assertEqual(self.texts()[-1], common.NOT_IMAGE_MESSAGE)

    def test_new_photo_replaces_pending(self):
        self.post("/vonage/inbound", image(url="https://api-us.nexmo.com/v3/media/first"))
        self.post("/vonage/inbound", text("2"))
        self.clock.t += 5
        self.post("/vonage/inbound", image(url="https://api-us.nexmo.com/v3/media/second"))
        self.post("/vonage/inbound", text("1"))
        self.make.assert_called_once_with("in_second.jpg", analysis=ANALYSIS, keep_background=False)
        self.assertEqual([c[0][0] for c in self.analyse.call_args_list], ["in_first.jpg", "in_second.jpg"])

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

    def test_long_caption_split(self):
        issues = [dict(DENT, type="scratch", location=f"panel {i} " + "x" * 80) for i in range(12)]
        self.analyse.return_value = dict(ANALYSIS, issues=issues)
        self.photo_then("3")
        caption = refurb.target_caption(self.analyse.return_value)
        self.assertLessEqual(len(self.send_image.call_args[0][2]), common.CAPTION_LIMIT)
        self.assertEqual(self.send_text.call_args_list[-2], mock.call(SENDER, caption))

    def test_download_error(self):
        self.download.side_effect = RuntimeError("403")
        self.post("/vonage/inbound", IMAGE)
        self.assertEqual(self.texts(), [common.DOWNLOAD_ERROR_MESSAGE])
        self.assertFalse(common.PENDING.has(SENDER))

    def test_refurb_error(self):
        self.make.side_effect = RefurbError("service busy")
        self.photo_then("1")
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
