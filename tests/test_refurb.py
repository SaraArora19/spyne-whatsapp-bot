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
