"""Tests for refurb.list_issues and the caption helpers. No network: the
Gemini analysis is mocked, and pipeline.py (rembg) is made unimportable to
prove the issues-only path never loads it.

Run: python -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest
from unittest import mock

from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import refurb  # noqa: E402

DENT = {"type": "dent", "location": "front door", "severity": "moderate", "box_2d": [1, 1, 50, 50]}
SCRATCH = {"type": "scratch", "location": "rear bumper", "severity": "minor", "box_2d": [1, 1, 50, 50]}


class ListIssuesTests(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        Image.new("RGB", (64, 48), (120, 120, 120)).save(self.path, "JPEG")
        self.patches = [mock.patch.object(refurb, "GEMINI_API_KEY", "key"),
                        mock.patch.dict(sys.modules, {"pipeline": None})]  # import pipeline -> ImportError
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        os.remove(self.path)

    def analyse(self, shot_type="exterior", issues=()):
        return mock.patch.object(refurb, "_analyse", return_value={
            "shot_type": shot_type, "ground_side": "bottom", "rotation": 0, "issues": list(issues)})

    def test_issue_list_with_repairs(self):
        with self.analyse(issues=[SCRATCH, DENT]) as analyse:
            text = refurb.list_issues(self.path)
        analyse.assert_called_once()
        self.assertEqual(text, "Fix before reconditioning:\n"
                               "- Scratch, rear bumper [minor]\n"
                               "- Dent, front door [moderate]: needs repair")

    def test_no_issues(self):
        with self.analyse():
            self.assertEqual(refurb.list_issues(self.path), "No visible cosmetic issues found.")

    def test_not_car(self):
        with self.analyse(shot_type="not_car"):
            self.assertEqual(refurb.list_issues(self.path), refurb.NOT_CAR_MESSAGE)

    def test_analysis_failure_is_reported(self):
        with mock.patch.object(refurb, "_analyse", side_effect=refurb.RefurbError("busy")):
            text = refurb.list_issues(self.path)
        self.assertTrue(text.startswith("Issue list unavailable"), text)

    def test_missing_api_key_is_reported(self):
        with mock.patch.object(refurb, "GEMINI_API_KEY", None), \
                mock.patch.object(refurb, "_analyse") as analyse:
            text = refurb.list_issues(self.path)
        analyse.assert_not_called()
        self.assertTrue(text.startswith("Issue list unavailable"), text)


class AnalyseOnceTests(unittest.TestCase):
    """analyse_photo() runs Gemini once; its result is reused by the issue
    list, the captions and make_target_image_with_info (no second call)."""

    ANALYSIS = {"shot_type": "exterior", "ground_side": "bottom", "rotation": 0,
                "issues": [SCRATCH, DENT]}

    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        Image.new("RGB", (64, 48), (120, 120, 120)).save(self.path, "JPEG")
        self.patches = [mock.patch.object(refurb, "GEMINI_API_KEY", "key")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        os.remove(self.path)

    def fake_pipeline(self):
        """A stand-in pipeline module: copies the input to the output."""
        def process(input_path, output_path, **kwargs):
            Image.open(input_path).convert("RGB").save(output_path, "JPEG")
            return output_path, {"shot_type": "exterior", "mask_largest_frac": 1.0,
                                 "mask_solidity": 1.0, "studio_skipped": None}

        module = mock.Mock(load_image=lambda p: Image.open(p).convert("RGB"),
                           process_image_with_stats=mock.Mock(side_effect=process))
        return mock.patch.dict(sys.modules, {"pipeline": module})

    def test_analyse_photo_returns_analysis_or_none(self):
        with mock.patch.object(refurb, "_analyse", return_value=self.ANALYSIS) as analyse:
            self.assertEqual(refurb.analyse_photo(self.path), self.ANALYSIS)
        analyse.assert_called_once()
        with mock.patch.object(refurb, "_analyse", side_effect=refurb.RefurbError("busy")):
            self.assertIsNone(refurb.analyse_photo(self.path))

    def test_issue_list_text_and_captions_from_one_analysis(self):
        self.assertEqual(refurb.issue_list_text(self.ANALYSIS),
                         "Fix before reconditioning:\n"
                         "- Scratch, rear bumper [minor]\n"
                         "- Dent, front door [moderate]: needs repair")
        self.assertTrue(refurb.issue_list_text(None).startswith("Issue list unavailable"))
        self.assertEqual(refurb.target_caption(self.ANALYSIS), refurb._caption([SCRATCH, DENT]))
        self.assertEqual(refurb.target_caption(self.ANALYSIS, with_issues=False), "Target preview.")
        self.assertTrue(refurb.target_caption(None).startswith("Target preview. Issue list unavailable"))

    def test_make_target_image_reuses_given_analysis(self):
        out = self.path + "_target.jpg"
        try:
            with self.fake_pipeline(), mock.patch.object(refurb, "_analyse") as analyse:
                process = sys.modules["pipeline"].process_image_with_stats
                path, caption, info = refurb.make_target_image_with_info(
                    self.path, out, analysis=self.ANALYSIS)
            analyse.assert_not_called()
            self.assertEqual(process.call_args.kwargs["keep_background"], False)
            self.assertEqual(process.call_args.kwargs["correct_lighting"], True)  # options 1/3 unchanged
            self.assertEqual(path, out)
            self.assertEqual(caption, refurb.target_caption(self.ANALYSIS))
            self.assertIsNone(info["tip"])
            self.assertEqual(len(info["issues"]), 2)
        finally:
            if os.path.exists(out):
                os.remove(out)

    def test_make_target_image_with_no_analysis_skips_gemini(self):
        out = self.path + "_target.jpg"
        try:
            with self.fake_pipeline(), mock.patch.object(refurb, "_analyse") as analyse:
                _, caption, _ = refurb.make_target_image_with_info(self.path, out, analysis=None)
            analyse.assert_not_called()
            self.assertTrue(caption.startswith("Target preview. Issue list unavailable"))
        finally:
            if os.path.exists(out):
                os.remove(out)

    def test_natural_lighting_target(self):
        out = self.path + "_natural.jpg"
        try:
            with self.fake_pipeline(), mock.patch.object(refurb, "_analyse") as analyse:
                process = sys.modules["pipeline"].process_image_with_stats
                default = process.side_effect
                # Even if the pipeline reports a cut-off car, option 4 gets no tip.
                process.side_effect = lambda *a, **k: (
                    default(*a, **k)[0], {**default(*a, **k)[1], "studio_skipped": "cut off",
                                          "background": "original"})
                path, caption, info = refurb.make_target_image_with_info(
                    self.path, out, analysis=self.ANALYSIS, keep_background=True)
            analyse.assert_not_called()
            self.assertTrue(process.call_args.kwargs["keep_background"])
            self.assertFalse(process.call_args.kwargs["correct_lighting"])  # photo's own lighting
            self.assertEqual(path, out)
            self.assertEqual(caption, "Target preview (natural lighting). To reach this, fix:\n"
                                      "- Scratch, rear bumper [minor]\n"
                                      "- Dent, front door [moderate]: needs repair (not shown fixed)")
            self.assertEqual((info["tip"], info["background"]), (None, "original"))
            self.assertEqual(caption, refurb.target_caption(self.ANALYSIS, natural=True))
        finally:
            if os.path.exists(out):
                os.remove(out)

    def test_natural_caption_never_has_tip(self):
        self.assertEqual(refurb.target_caption(None, tip=refurb.CUT_OFF_TIP, natural=True)[:60],
                         "Target preview (natural lighting). Issue list unavailable (t")
        self.assertNotIn(refurb.CUT_OFF_TIP,
                         refurb.target_caption(self.ANALYSIS, tip=refurb.CUT_OFF_TIP, natural=True))
        self.assertEqual(refurb.target_caption(self.ANALYSIS, with_issues=False, natural=True),
                         "Target preview (natural lighting).")

    def test_not_car_analysis_builds_nothing(self):
        with self.fake_pipeline() as _:
            path, caption, info = refurb.make_target_image_with_info(
                self.path, analysis=dict(self.ANALYSIS, shot_type="not_car"))
        self.assertEqual((path, caption, info["tip"]), (None, refurb.NOT_CAR_MESSAGE, None))


class CaptionTests(unittest.TestCase):
    def test_target_caption_unchanged(self):
        self.assertEqual(refurb._caption([DENT]),
                         "Target preview. To reach this, fix:\n"
                         "- Dent, front door [moderate]: needs repair (not shown fixed)")
        self.assertTrue(refurb._caption(None).startswith("Target preview. Issue list unavailable"))

    def test_short_caption(self):
        self.assertEqual(refurb._short_caption(), "Target preview.")
        self.assertEqual(refurb._short_caption(refurb.CUT_OFF_TIP),
                         "Target preview.\n\n" + refurb.CUT_OFF_TIP)


if __name__ == "__main__":
    unittest.main()
