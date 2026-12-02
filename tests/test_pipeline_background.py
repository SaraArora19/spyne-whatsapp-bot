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
        self.regions = []

    def tearDown(self):
        for path in (self.input, self.output):
            if os.path.exists(path):
                os.remove(path)

    def enhance(self, rgb, alpha):
        self.regions.append(alpha.copy())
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

    def test_keep_background_still_applies_rotation(self):
        path, stats, compose, _ = self.run_pipeline(keep_background=True, rotate=90)
        compose.assert_not_called()
        self.assertEqual(stats["rotation"], 90)
        with Image.open(path) as out:
            self.assertEqual(out.size, (self.H, self.W))


if __name__ == "__main__":
    unittest.main()
