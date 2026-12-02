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
import refurb  # noqa: E402
from refurb import RefurbError  # noqa: E402

with open(os.path.join(os.path.dirname(__file__), "sample_text_payload.json"), encoding="utf-8") as f:
    TEXT_PAYLOAD = json.load(f)

SENDER = "919999999999"
OUT = os.path.join(common.OUTPUT_DIR, "abc_target.jpg")
OUT_URL = "https://bot.example.com/static/outputs/abc_target.jpg"

# A fake Gemini analysis; the captions below are built from it by the real
# refurb helpers.
DENT = {"type": "dent", "location": "front door", "severity": "moderate", "box_2d": [1, 1, 50, 50]}
ANALYSIS = {"shot_type": "exterior", "ground_side": "bottom", "rotation": 0, "issues": [DENT]}
NOT_CAR = {"shot_type": "not_car", "ground_side": "bottom", "rotation": 0, "issues": []}
ISSUE_TEXT = "Fix before reconditioning:\n- Dent, front door [moderate]: needs repair"
STUDIO_CAPTION = "Target preview."
BOTH_CAPTION = ("Target preview. To reach this, fix:\n"
                "- Dent, front door [moderate]: needs repair (not shown fixed)")
MAKE_RESULT = (OUT, "caption is rebuilt by common", {"tip": None, "background": "studio"})
# Option 4 (natural lighting): its own image and caption.
NAT_OUT = os.path.join(common.OUTPUT_DIR, "abc_natural.jpg")
NAT_URL = "https://bot.example.com/static/outputs/abc_natural.jpg"
NATURAL_CAPTION = ("Target preview (natural lighting). To reach this, fix:\n"
                   "- Dent, front door [moderate]: needs repair (not shown fixed)")
NATURAL_SHORT = "Target preview (natural lighting)."
NAT_RESULT = (NAT_OUT, "caption is rebuilt by common", {"tip": None, "background": "original"})


def fake_make(input_path, analysis=None, keep_background=False):
    """make_target_image_with_info stand-in: a different image per mode."""
    return NAT_RESULT if keep_background else MAKE_RESULT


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
            mock.patch.object(common, "make_target_image_with_info", return_value=MAKE_RESULT),
            mock.patch.object(common, "analyse_photo", return_value=ANALYSIS),
        ]
        for p in self.patches:
            p.start()
        self.send_text, self.send_image = app.send_text, app.send_image
        self.download, self.make = app.download_media, common.make_target_image_with_info
        self.analyse = common.analyse_photo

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
        self.analyse.assert_not_called()
        self.send_image.assert_not_called()
        self.assertTrue(common.PENDING.has(SENDER))

    def test_menu_lists_four_options(self):
        self.assertEqual(common.MENU_MESSAGE, (
            "Got your photo. What do you need?\n"
            "1 - Studio-finish target image\n"
            "2 - Issue list only\n"
            "3 - Both (studio image + issue list)\n"
            "4 - Natural-lighting target image (original background, no studio)\n"
            "Reply with one or several, like 1 4."))

    def test_reply_1_studio_image_short_caption(self):
        self.assertEqual(self.photo_then("1"), 200)
        self.analyse.assert_called_once_with("in_MEDIA123.jpg")
        self.make.assert_called_once_with("in_MEDIA123.jpg", analysis=ANALYSIS, keep_background=False)
        self.send_image.assert_called_once_with(SENDER, OUT_URL, STUDIO_CAPTION)
        self.assertEqual(self.texts(), [common.MENU_MESSAGE, common.WORKING_MESSAGE, common.MORE_HINT])
        self.assertTrue(common.PENDING.has(SENDER))  # kept for more choices

    def test_studio_caption_keeps_cut_off_tip(self):
        self.make.return_value = (OUT, "x", {"tip": refurb.CUT_OFF_TIP})
        self.photo_then("1")
        self.send_image.assert_called_once_with(SENDER, OUT_URL,
                                                f"{STUDIO_CAPTION}\n\n{refurb.CUT_OFF_TIP}")

    def test_reply_2_issue_list_only(self):
        self.photo_then("2")
        self.analyse.assert_called_once_with("in_MEDIA123.jpg")
        self.make.assert_not_called()
        self.send_image.assert_not_called()
        self.assertEqual(self.texts(), [common.MENU_MESSAGE, common.ISSUES_WORKING_MESSAGE,
                                        ISSUE_TEXT, common.MORE_HINT])
        self.assertTrue(common.PENDING.has(SENDER))

    def test_reply_3_both(self):
        self.photo_then("3")
        self.make.assert_called_once_with("in_MEDIA123.jpg", analysis=ANALYSIS, keep_background=False)
        self.send_image.assert_called_once_with(SENDER, OUT_URL, BOTH_CAPTION)
        self.assertEqual(self.texts(), [common.MENU_MESSAGE, common.WORKING_MESSAGE, common.MORE_HINT])

    def test_reply_words(self):
        for word, image in (("Studio", True), ("issues please", False), ("both", True)):
            with self.subTest(word=word):
                self.make.reset_mock()
                self.analyse.reset_mock()
                self.photo_then(word, media_id=f"M_{word}")
                self.analyse.assert_called_once()
                self.assertEqual(self.make.call_count, int(image))
                app._seen.clear()

    def test_invalid_reply_resends_menu_and_keeps_photo(self):
        self.photo_then("what?")
        self.make.assert_not_called()
        self.assertEqual(self.texts(), [common.MENU_MESSAGE, common.MENU_MESSAGE])
        self.post(text_payload("2"))
        self.analyse.assert_called_once_with("in_MEDIA123.jpg")

    def test_unrecognised_text_after_a_result_resends_menu(self):
        self.photo_then("2")
        self.post(text_payload("thanks"))
        self.assertEqual(self.texts()[-1], common.MENU_MESSAGE)

    # --- one photo, several choices -------------------------------------------

    def test_2_then_1_uses_same_photo_without_reanalysing(self):
        self.photo_then("2")
        self.post(text_payload("1"))
        self.analyse.assert_called_once_with("in_MEDIA123.jpg")
        self.make.assert_called_once_with("in_MEDIA123.jpg", analysis=ANALYSIS, keep_background=False)
        self.send_image.assert_called_once_with(SENDER, OUT_URL, STUDIO_CAPTION)
        self.assertNotIn(common.NOT_IMAGE_MESSAGE, self.texts())
        self.assertEqual(self.texts()[-2:], [common.WORKING_MESSAGE, common.MORE_HINT])

    def test_1_then_2_sends_cached_issue_list_with_no_new_work(self):
        self.photo_then("1")
        self.send_text.reset_mock()
        self.post(text_payload("2"))
        self.analyse.assert_called_once()
        self.make.assert_called_once()
        self.assertEqual(self.texts(), [ISSUE_TEXT, common.MORE_HINT])  # no "working" message

    def test_3_after_1_and_2_reuses_everything(self):
        self.photo_then("1")
        self.post(text_payload("2"))
        self.post(text_payload("3"))
        self.analyse.assert_called_once()
        self.make.assert_called_once()
        self.assertEqual(self.send_image.call_args_list[-1], mock.call(SENDER, OUT_URL, BOTH_CAPTION))

    def test_several_options_in_one_reply_run_combined_once(self):
        for reply in ("1 2", "1,2", "1 and 3", "studio and issues", "2, 1 please"):
            with self.subTest(reply=reply):
                common.PENDING.clear()
                for m in (self.make, self.analyse, self.send_image, self.send_text):
                    m.reset_mock()
                self.photo_then(reply, media_id=f"M_{reply}")
                self.analyse.assert_called_once()
                self.make.assert_called_once()
                self.send_image.assert_called_once_with(SENDER, OUT_URL, BOTH_CAPTION)
                self.assertNotIn(ISSUE_TEXT, self.texts())  # not sent a second time as text
                app._seen.clear()

    def test_repeating_an_option_resends_cached_result(self):
        self.photo_then("1")
        self.post(text_payload("1"))
        self.make.assert_called_once()
        self.analyse.assert_called_once()
        self.assertEqual(self.send_image.call_args_list,
                         [mock.call(SENDER, OUT_URL, STUDIO_CAPTION)] * 2)
        self.assertEqual(self.texts().count(common.WORKING_MESSAGE), 1)

        self.post(text_payload("2"))
        self.post(text_payload("2"))
        self.analyse.assert_called_once()
        self.assertEqual(self.texts().count(ISSUE_TEXT), 2)
        self.assertNotIn(common.ISSUES_WORKING_MESSAGE, self.texts())

    def test_failed_analysis_is_retried_on_next_choice(self):
        self.analyse.return_value = None  # Gemini unavailable
        self.photo_then("2")
        self.assertTrue(self.texts()[-2].startswith("Issue list unavailable"), self.texts())
        self.analyse.return_value = ANALYSIS
        self.post(text_payload("2"))
        self.assertEqual(self.analyse.call_count, 2)
        self.assertEqual(self.texts()[-2], ISSUE_TEXT)

    def test_image_built_without_analysis_is_still_cached(self):
        self.analyse.return_value = None
        self.photo_then("1")
        self.make.assert_called_once_with("in_MEDIA123.jpg", analysis=None, keep_background=False)
        self.post(text_payload("1"))
        self.make.assert_called_once()
        self.analyse.assert_called_once()  # the image was cached, so no new analysis either

    def test_choices_at_the_same_time_share_one_analysis(self):
        release = threading.Event()
        started = threading.Event()

        def slow_analyse(_path):
            started.set()
            release.wait(5)
            return ANALYSIS

        self.analyse.side_effect = slow_analyse
        self.post(image_payload())
        with mock.patch.object(common, "EXECUTOR", ThreadPoolExecutor(max_workers=2)) as pool:
            self.post(text_payload("2"))
            self.assertTrue(started.wait(5))
            self.post(text_payload("1"))  # arrives while the analysis is still running
            release.set()
            pool.shutdown(wait=True)
        self.analyse.assert_called_once()
        self.make.assert_called_once()
        self.send_image.assert_called_once_with(SENDER, OUT_URL, STUDIO_CAPTION)
        self.assertIn(ISSUE_TEXT, self.texts())
        self.assertFalse(common.PENDING.get(SENDER).running)

    # --- option 4: natural lighting --------------------------------------------

    def test_reply_4_natural_lighting(self):
        self.make.side_effect = fake_make
        self.photo_then("4")
        self.analyse.assert_called_once_with("in_MEDIA123.jpg")
        self.make.assert_called_once_with("in_MEDIA123.jpg", analysis=ANALYSIS, keep_background=True)
        self.send_image.assert_called_once_with(SENDER, NAT_URL, NATURAL_CAPTION)
        self.assertEqual(self.texts(), [common.MENU_MESSAGE, common.WORKING_MESSAGE, common.MORE_HINT])

    def test_4_after_2_reuses_cached_analysis(self):
        self.make.side_effect = fake_make
        self.photo_then("2")
        self.post(text_payload("4"))
        self.analyse.assert_called_once()  # no second Gemini call
        self.make.assert_called_once_with("in_MEDIA123.jpg", analysis=ANALYSIS, keep_background=True)
        self.send_image.assert_called_once_with(SENDER, NAT_URL, NATURAL_CAPTION)

    def test_4_after_1_builds_separate_natural_image(self):
        self.make.side_effect = fake_make
        self.photo_then("1")
        self.post(text_payload("4"))
        self.analyse.assert_called_once()
        self.assertEqual(self.make.call_args_list, [
            mock.call("in_MEDIA123.jpg", analysis=ANALYSIS, keep_background=False),
            mock.call("in_MEDIA123.jpg", analysis=ANALYSIS, keep_background=True)])
        self.assertEqual(self.send_image.call_args_list, [mock.call(SENDER, OUT_URL, STUDIO_CAPTION),
                                                          mock.call(SENDER, NAT_URL, NATURAL_CAPTION)])

    def test_repeating_4_resends_cached_natural_image(self):
        self.make.side_effect = fake_make
        self.photo_then("4")
        self.post(text_payload("4"))
        self.post(text_payload("natural"))
        self.make.assert_called_once()
        self.analyse.assert_called_once()
        self.assertEqual(self.send_image.call_args_list, [mock.call(SENDER, NAT_URL, NATURAL_CAPTION)] * 3)
        self.assertEqual(self.texts().count(common.WORKING_MESSAGE), 1)

    def test_1_then_1_4_only_builds_natural(self):
        self.make.side_effect = fake_make
        self.photo_then("1")
        self.post(text_payload("1 4"))
        self.assertEqual(self.make.call_count, 2)
        self.assertEqual(self.send_image.call_args_list[-2:], [mock.call(SENDER, OUT_URL, STUDIO_CAPTION),
                                                               mock.call(SENDER, NAT_URL, NATURAL_CAPTION)])

    def test_4_2_sends_issue_list_once_in_natural_caption(self):
        self.make.side_effect = fake_make
        self.photo_then("4 2")
        self.make.assert_called_once_with("in_MEDIA123.jpg", analysis=ANALYSIS, keep_background=True)
        self.send_image.assert_called_once_with(SENDER, NAT_URL, NATURAL_CAPTION)
        self.assertNotIn(ISSUE_TEXT, self.texts())

    def test_3_4_sends_both_images_with_issue_list_once(self):
        self.make.side_effect = fake_make
        self.photo_then("3 4")
        self.analyse.assert_called_once()
        self.assertEqual(self.make.call_count, 2)
        self.assertEqual(self.send_image.call_args_list, [mock.call(SENDER, OUT_URL, BOTH_CAPTION),
                                                          mock.call(SENDER, NAT_URL, NATURAL_SHORT)])
        self.assertNotIn(ISSUE_TEXT, self.texts())
        self.assertEqual(self.texts()[-1], common.MORE_HINT)

    def test_4_builds_its_own_image_even_if_studio_fell_back(self):
        """A studio image that fell back to the original background still has
        corrected lighting and detailing, so option 4 doesn't reuse it."""
        fallback = (OUT, "x", {"tip": refurb.CUT_OFF_TIP, "background": "original"})
        self.make.side_effect = lambda *a, keep_background=False, **k: (
            NAT_RESULT if keep_background else fallback)
        self.photo_then("1")
        self.post(text_payload("4"))
        self.assertEqual(self.make.call_args_list, [
            mock.call("in_MEDIA123.jpg", analysis=ANALYSIS, keep_background=False),
            mock.call("in_MEDIA123.jpg", analysis=ANALYSIS, keep_background=True)])
        self.analyse.assert_called_once()
        self.assertEqual(self.send_image.call_args_list[-1], mock.call(SENDER, NAT_URL, NATURAL_CAPTION))

    def test_4_does_not_reuse_studio_image_with_studio_background(self):
        self.make.side_effect = fake_make
        self.photo_then("1")
        self.post(text_payload("4"))
        self.assertEqual(self.make.call_count, 2)

    def test_4_and_1_at_the_same_time_share_one_analysis(self):
        release, started = threading.Event(), threading.Event()

        def slow_analyse(_path):
            started.set()
            release.wait(5)
            return ANALYSIS

        self.analyse.side_effect = slow_analyse
        self.make.side_effect = fake_make
        self.post(image_payload())
        with mock.patch.object(common, "EXECUTOR", ThreadPoolExecutor(max_workers=2)) as pool:
            self.post(text_payload("4"))
            self.assertTrue(started.wait(5))
            self.post(text_payload("1"))
            release.set()
            pool.shutdown(wait=True)
        self.analyse.assert_called_once()
        self.assertEqual(self.make.call_count, 2)

    def test_natural_image_failure_message(self):
        self.make.side_effect = RefurbError("service busy")
        self.photo_then("4")
        self.assertEqual(self.texts()[-1], "Sorry, I couldn't make a natural-lighting preview: service busy")

    def test_not_car_option_4(self):
        self.analyse.return_value = NOT_CAR
        self.photo_then("4")
        self.make.assert_not_called()
        self.send_image.assert_not_called()
        self.assertEqual(self.texts()[-1], refurb.NOT_CAR_MESSAGE)

    # --- expiry and replacement ------------------------------------------------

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
        self.make.assert_called_once_with("in_MEDIA123.jpg", analysis=ANALYSIS, keep_background=False)

    def test_expiry_timer_restarts_on_each_use(self):
        self.post(image_payload())
        self.clock.t += 14 * 60
        self.post(text_payload("2"))
        self.clock.t += 14 * 60  # 28 min after the photo, 14 after its last use
        self.post(text_payload("1"))
        self.make.assert_called_once()
        self.clock.t += 15 * 60 + 1
        self.post(text_payload("1"))
        self.assertEqual(self.texts()[-1], common.NOT_IMAGE_MESSAGE)
        self.assertEqual(self.send_image.call_count, 1)

    def test_new_photo_replaces_pending(self):
        self.post(image_payload(message_id="wamid.A", media_id="A"))
        self.clock.t += 1
        self.post(image_payload(message_id="wamid.B", media_id="B"))
        self.post(text_payload("3"))
        self.make.assert_called_once_with("in_B.jpg", analysis=ANALYSIS, keep_background=False)
        self.assertEqual(self.texts().count(common.MENU_MESSAGE), 2)

    def test_new_photo_replaces_cached_results(self):
        self.post(image_payload(message_id="wamid.A", media_id="A"))
        self.post(text_payload("3"))
        self.clock.t += 1
        self.post(image_payload(message_id="wamid.B", media_id="B"))
        self.post(text_payload("3"))
        self.assertEqual([c[0][0] for c in self.analyse.call_args_list], ["in_A.jpg", "in_B.jpg"])
        self.assertEqual([c[0][0] for c in self.make.call_args_list], ["in_A.jpg", "in_B.jpg"])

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
        issues = [dict(DENT, type="scratch", location=f"panel {i} " + "x" * 80) for i in range(12)]
        self.analyse.return_value = dict(ANALYSIS, issues=issues)
        self.photo_then("3")
        caption = refurb.target_caption(self.analyse.return_value)
        self.assertGreater(len(caption), app.CAPTION_LIMIT)
        sent_caption = self.send_image.call_args[0][2]
        self.assertLessEqual(len(sent_caption), app.CAPTION_LIMIT)
        self.assertEqual(self.send_text.call_args_list[-2], mock.call(SENDER, caption))
        self.assertEqual(self.texts()[-1], common.MORE_HINT)

    def test_not_car_sends_message_only(self):
        self.analyse.return_value = NOT_CAR
        self.make.return_value = (None, refurb.NOT_CAR_MESSAGE, {"tip": None})
        self.photo_then("1")
        self.send_image.assert_not_called()
        self.assertEqual(self.texts()[-1], refurb.NOT_CAR_MESSAGE)  # no "more on this photo" hint
        self.post(text_payload("2"))
        self.analyse.assert_called_once()
        self.assertEqual(self.texts()[-1], refurb.NOT_CAR_MESSAGE)

    def test_download_error_message(self):
        self.download.side_effect = RuntimeError("404")
        self.post(image_payload())
        self.assertEqual(self.texts(), [common.DOWNLOAD_ERROR_MESSAGE])
        self.assertFalse(common.PENDING.has(SENDER))

    def test_refurb_error_message(self):
        self.make.side_effect = RefurbError("service busy")
        self.photo_then("1")
        self.assertEqual(self.texts()[-1], "Sorry, I couldn't make a target preview: service busy")

    def test_failed_image_in_option_3_still_sends_issue_list(self):
        self.make.side_effect = RefurbError("service busy")
        self.photo_then("3")
        self.assertEqual(self.texts()[-3:], ["Sorry, I couldn't make a target preview: service busy",
                                             ISSUE_TEXT, common.MORE_HINT])

    def test_failed_image_can_be_retried_and_keeps_analysis(self):
        self.make.side_effect = [RefurbError("service busy"), MAKE_RESULT]
        self.photo_then("1")
        self.post(text_payload("1"))
        self.assertEqual(self.make.call_count, 2)
        self.analyse.assert_called_once()
        self.send_image.assert_called_once_with(SENDER, OUT_URL, STUDIO_CAPTION)

    def test_unexpected_error_message(self):
        self.make.side_effect = ValueError("boom")
        self.photo_then("1")
        self.assertEqual(self.send_text.call_args_list[-1], mock.call(SENDER, common.GENERIC_ERROR_MESSAGE))

    def test_unexpected_analysis_error_message(self):
        self.analyse.side_effect = ValueError("bad file")
        self.photo_then("2")
        self.assertEqual(self.texts()[-1], common.GENERIC_ERROR_MESSAGE)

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
            return MAKE_RESULT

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
    """common.parse_choices and common.PendingPhotos on their own."""

    def test_parse_choices(self):
        S, I, N = common.STUDIO, common.ISSUES, common.NATURAL
        both = {S, I}
        cases = {"4": {N}, "1 4": {S, N}, "4 2": {I, N}, "3 4": {S, I, N}, "4,1": {S, N},
                 "1 and 4": {S, N}, "natural": {N}, "Natural lighting": {N},
                 "original background": {N}, "outdoor": {N}, "natural image": {N},
                 "natural and issues": {I, N}, "studio and natural": {S, N},
                 "4 - Natural-lighting target image (original background, no studio)": {N},
                 "I have 4 cars": None, "I have 4 cars to do today": None,
                 "no studio": None,
                 "1": {S}, " 2 ": {I}, "3.": both, "3️⃣": both, "1 - studio": {S},
                 "option 2": {I}, "Studio": {S}, "studio finish": {S},
                 "Issues": {I}, "issue list only": {I}, "BOTH": both,
                 "studio and issues": both, "Studio & Issues": both,
                 "1 2": both, "1,2": both, "1, 2": both, "2 1": both, "1,3": both, "1 and 3": both,
                 "2 and 1 please": both, "options 1 and 2 please": both, "3 3": both,
                 "1 1": {S}, "2,2": {I},
                 "hi": None, "": None, None: None, "I have 3 cars to do today": None,
                 "5": None, "12": None, "ok": None, "thanks": None}
        for text, expected in cases.items():
            result = common.parse_choices(text)
            self.assertEqual(result, None if expected is None else frozenset(expected), text)

    def test_pending_out_of_order_download_keeps_newest(self):
        pending = common.PendingPhotos(clock=FakeClock(100))
        self.assertTrue(pending.put("a", "new.jpg", received_at=100))
        self.assertFalse(pending.put("a", "old.jpg", received_at=99))
        self.assertEqual(pending.get("a").path, "new.jpg")

    def test_pending_is_per_sender_and_expires(self):
        clock = FakeClock(0)
        pending = common.PendingPhotos(ttl=60, clock=clock)
        pending.put("a", "a.jpg", 0)
        clock.t = 30
        pending.put("b", "b.jpg", 30)
        clock.t = 61
        self.assertFalse(pending.has("a"))
        self.assertEqual(pending.get("b").path, "b.jpg")

    def test_pending_request_refreshes_expiry_and_keeps_photo(self):
        clock = FakeClock(0)
        pending = common.PendingPhotos(ttl=60, clock=clock)
        pending.put("a", "a.jpg", 0)
        clock.t = 50
        session, start = pending.request("a", "m1", {"issues"}, None, None)
        self.assertTrue(start)
        self.assertEqual(pending.next_request(session)[0], "m1")
        self.assertIsNone(pending.next_request(session))  # queue drained, job over
        clock.t = 100  # 100 s after the photo, 50 after it was used
        self.assertIs(pending.get("a"), session)
        clock.t = 111
        self.assertIsNone(pending.get("a"))
        self.assertEqual(pending.request("a", "m2", {"issues"}, None, None), (None, False))

    def test_pending_only_one_job_per_photo(self):
        """Many choices at once: exactly one caller is told to start a job,
        the rest are queued for it."""
        pending = common.PendingPhotos()
        pending.put("a", "a.jpg", pending.now())
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda i: pending.request("a", f"m{i}", {"studio"}, None, None),
                                    range(50)))
        self.assertEqual(sum(start for _, start in results), 1)
        session = pending.get("a")
        self.assertEqual(len(session.queue), 50)
        self.assertTrue(session.running)
        while pending.next_request(session):
            pass
        self.assertFalse(session.running)
        self.assertTrue(pending.request("a", "again", {"studio"}, None, None)[1])

    def test_run_choice_rejects_unknown_options(self):
        session = common.PhotoSession("in.jpg", 0, 0)
        for options in (set(), {"fast"}, {"studio", "fast"}, {"natural", "5"}):
            with self.assertRaises(ValueError):
                common.run_choice("m", SENDER, session, options, mock.Mock(), mock.Mock())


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
