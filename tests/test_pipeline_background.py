"""pipeline.process_image_with_stats(keep_background=True): the natural-
lighting target (option 4). The real pipeline runs; only rembg is faked (no
model download or load): its mask is a clean ellipse in the middle of the
frame, i.e. a car that would normally get the studio background.

Run: python -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _ellipse_mask(size):
    w, h = size
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).ellipse((w * 0.2, h * 0.25, w * 0.8, h * 0.75), fill=255)
    return mask


def _fake_remove(img, session=None, only_mask=False):
    return _ellipse_mask(img.size)


_fake_rembg = types.ModuleType("rembg")
_fake_rembg.new_session = lambda *args, **kwargs: object()
_fake_rembg.remove = _fake_remove
_fake_bg = types.ModuleType("rembg.bg")
_fake_bg.post_process = lambda mask: mask

# Import a private copy of pipeline against the fake rembg, then put the
# rembg entries back (only those: the real dependencies pipeline imported,
# such as cv2 and scipy, stay loaded), so other tests are unaffected.
_saved = {name: sys.modules.get(name) for name in ("rembg", "rembg.bg", "pipeline")}
try:
    sys.modules.update({"rembg": _fake_rembg, "rembg.bg": _fake_bg})
    sys.modules.pop("pipeline", None)
    import pipeline  # noqa: E402
finally:
    for _name, _module in _saved.items():
        if _module is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _module


class KeepBackgroundTests(unittest.TestCase):
    W, H = 480, 320

    def setUp(self):
        fd, self.input = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        img = Image.new("RGB", (self.W, self.H), (90, 140, 70))  # "grass"
        ImageDraw.Draw(img).ellipse((self.W * 0.2, self.H * 0.25, self.W * 0.8, self.H * 0.75),
                                    fill=(180, 30, 30))  # "car"
        img.save(self.input, "JPEG")
        self.output = self.input + "_out.jpg"
        self.regions, self.rgbs = [], []

    def tearDown(self):
        for path in (self.input, self.output):
            if os.path.exists(path):
                os.remove(path)

    def enhance(self, rgb, alpha):
        self.regions.append(alpha.copy())
        self.rgbs.append(np.array(rgb, copy=True))
        return rgb, {"enhanced": True}

    def run_pipeline(self, **kwargs):
        with mock.patch.object(pipeline, "_compose", wraps=pipeline._compose) as compose, \
                mock.patch.object(pipeline, "_add_shadow", wraps=pipeline._add_shadow) as shadow:
            path, stats = pipeline.process_image_with_stats(
                self.input, self.output, enhance=self.enhance, force_exterior=True, **kwargs)
        return path, stats, compose, shadow

    def test_default_gets_studio_background(self):
        """Baseline: this photo passes every gate, so it normally gets the studio."""
        _, stats, compose, shadow = self.run_pipeline()
        compose.assert_called_once()
        shadow.assert_called_once()
        self.assertEqual(stats["background"], "studio")
        self.assertNotIn("studio_skipped", stats)

    def test_keep_background_skips_studio_cutout_and_shadow(self):
        path, stats, compose, shadow = self.run_pipeline(keep_background=True)
        compose.assert_not_called()
        shadow.assert_not_called()
        self.assertEqual(stats["background"], "original")
        self.assertEqual(stats["studio_skipped"], "requested")
        self.assertEqual(stats["shot_type"], pipeline.EXTERIOR)  # not turned into an interior
        self.assertTrue(stats["enhanced"])
        with Image.open(path) as out:
            self.assertEqual(out.size, (self.W, self.H))  # original framing, not cropped
            corner = np.asarray(out.convert("RGB"))[5, 5].astype(int)
        self.assertGreater(corner[1], corner[0])  # the green background is still there

    def test_keep_background_enhances_car_mask_only(self):
        """Unlike force_interior, the enhancement is limited to the car."""
        self.run_pipeline(keep_background=True)
        region = self.regions[-1]
        self.assertEqual(region.shape, (self.H, self.W))
        self.assertEqual(region[2, 2], 0.0)  # background corner: not enhanced
        self.assertGreater(region[self.H // 2, self.W // 2], 0.9)  # car centre: enhanced
        self.assertLess(region.mean(), 0.5)

    def test_force_interior_still_enhances_whole_frame(self):
        pipeline.process_image_with_stats(self.input, self.output, enhance=self.enhance,
                                          force_interior=True)
        self.assertTrue((self.regions[-1] == 1.0).all())

    def test_lighting_correction_runs_by_default(self):
        for kwargs in ({}, {"keep_background": True}):
            with self.subTest(**kwargs), mock.patch.object(
                    pipeline, "_correct_lighting", wraps=pipeline._correct_lighting) as correct:
                _, stats, _, _ = self.run_pipeline(**kwargs)
            correct.assert_called_once()
            self.assertTrue(stats["lighting_corrected"])

    def test_correct_lighting_false_keeps_photo_lighting(self):
        with mock.patch.object(pipeline, "_correct_lighting") as correct:
            path, stats, compose, _ = self.run_pipeline(keep_background=True, correct_lighting=False)
        correct.assert_not_called()
        compose.assert_not_called()
        self.assertFalse(stats["lighting_corrected"])
        # enhance got the photo's own pixels, untouched.
        original = np.asarray(pipeline.load_image(self.input)).astype(np.float32) / 255.0
        self.assertEqual(self.rgbs[-1].shape, original.shape)
        self.assertTrue(np.array_equal(self.rgbs[-1], original))

    def test_keep_background_still_applies_rotation(self):
        path, stats, compose, _ = self.run_pipeline(keep_background=True, rotate=90)
        compose.assert_not_called()
        self.assertEqual(stats["rotation"], 90)
        with Image.open(path) as out:
            self.assertEqual(out.size, (self.H, self.W))


class MenuOptionsEndToEndTests(unittest.TestCase):
    """Each menu option through common.run_choice with the real refurb and
    pipeline code (Gemini, rembg and the WhatsApp sends are faked): option 4
    keeps the photo's own lighting and runs only the targeted fixes; options
    1-3 still get the lighting correction and detail()."""

    W, H = 480, 320
    # A scratch inside the car (boxes are [ymin, xmin, ymax, xmax], 0-1000).
    SCRATCH = {"type": "scratch", "location": "door", "severity": "minor", "box_2d": [420, 400, 560, 600]}
    ANALYSIS = {"shot_type": "exterior", "ground_side": "bottom", "rotation": 0, "issues": [SCRATCH]}

    def setUp(self):
        import common
        import refurb
        self.common, self.refurb = common, refurb
        self.tmp = tempfile.mkdtemp()
        self.input = os.path.join(self.tmp, "car.jpg")
        img = Image.new("RGB", (self.W, self.H), (90, 140, 70))
        ImageDraw.Draw(img).ellipse((self.W * 0.2, self.H * 0.25, self.W * 0.8, self.H * 0.75),
                                    fill=(180, 30, 30))
        img.save(self.input, "JPEG")
        self.patches = [
            mock.patch.dict(sys.modules, {"pipeline": pipeline}),  # refurb imports it lazily
            mock.patch.object(common, "analyse_photo", return_value=self.ANALYSIS),
            mock.patch.object(common, "public_url", side_effect=lambda path: "url:" + path),
            mock.patch.object(pipeline, "_correct_lighting", wraps=pipeline._correct_lighting),
            mock.patch.object(pipeline, "_compose", wraps=pipeline._compose),
            mock.patch.object(refurb, "detail", wraps=refurb.detail),
            mock.patch.object(refurb, "apply_fixes", wraps=refurb.apply_fixes),
        ]
        for p in self.patches:
            p.start()
        self.correct, self.compose = pipeline._correct_lighting, pipeline._compose
        self.detail, self.fixes = refurb.detail, refurb.apply_fixes

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        for name in os.listdir(self.tmp):
            os.remove(os.path.join(self.tmp, name))
        os.rmdir(self.tmp)

    def choose(self, *options, session=None):
        session = session or self.common.PhotoSession(self.input, 0, 0)
        self.send_text, self.send_image = mock.Mock(), mock.Mock()
        self.common.run_choice("m", "dealer", session, set(options), self.send_text, self.send_image)
        return session

    def reset(self):
        for m in (self.correct, self.compose, self.detail, self.fixes):
            m.reset_mock()

    def test_option_4_skips_lighting_and_detail_but_runs_targeted_fixes(self):
        session = self.choose(self.common.NATURAL)
        self.correct.assert_not_called()
        self.detail.assert_not_called()
        self.compose.assert_not_called()
        self.fixes.assert_called_once()
        located = self.fixes.call_args[0][2]
        self.assertEqual([i["type"] for i in located], ["scratch"])
        path, _, background = session.natural
        self.assertTrue(path.endswith("car_natural.jpg"))
        self.assertEqual(background, "original")
        with Image.open(path) as out:
            self.assertEqual(out.size, (self.W, self.H))  # original framing
        url, caption = self.send_image.call_args[0][1:]
        self.assertEqual(url, "url:" + path)
        self.assertEqual(caption, "Target preview (natural lighting). To reach this, fix:\n"
                                  "- Scratch, door [minor]")

    def test_options_1_and_3_still_correct_lighting_and_detail(self):
        S, I = self.common.STUDIO, self.common.ISSUES
        for options in ((S,), (S, I)):
            with self.subTest(options=options):
                self.reset()
                session = self.choose(*options)
                self.correct.assert_called_once()
                self.detail.assert_called_once()
                self.fixes.assert_called_once()
                self.compose.assert_called_once()  # studio background
                self.assertTrue(session.target[0].endswith("car_target.jpg"))
                self.assertEqual(session.target[2], "studio")

    def test_option_2_builds_no_image(self):
        self.choose(self.common.ISSUES)
        for m in (self.correct, self.detail, self.fixes, self.compose):
            m.assert_not_called()
        self.send_image.assert_not_called()

    def test_options_1_and_4_on_one_photo_keep_separate_images(self):
        session = self.choose(self.common.STUDIO)
        self.choose(self.common.NATURAL, session=session)
        self.assertNotEqual(session.target[0], session.natural[0])
        self.assertTrue(os.path.exists(session.target[0]) and os.path.exists(session.natural[0]))
        # One lighting correction and one detail() pass in total: option 1's only.
        self.correct.assert_called_once()
        self.detail.assert_called_once()
        self.assertEqual(self.fixes.call_count, 2)


if __name__ == "__main__":
    unittest.main()
