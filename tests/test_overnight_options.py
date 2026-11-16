"""Options added for the accuracy experiments of 2026-11-16.

* greyed-out ignore regions in the detector's training images;
* ``confirm_hits`` (frames before a track is reported);
* class-agnostic non-maximum suppression in the detector wrapper;
* the corresponding axes of the validation sweep tool.

Each is off by default, and the default must behave exactly as before.
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jmdst.data.converters import convert_visdrone
from jmdst.data.yolo_export import MASK_FILL, export_yolo_dataset, ignore_mask
from jmdst.pipeline import JMDSTTracker
from jmdst.pipeline.models import YoloDetector
from scripts.sweep_official_val import all_settings, setting_name, variant_flags


def _visdrone_source(root: Path) -> Path:
    source = root / "visdrone_src"
    for split in ("train", "val"):
        ann = source / f"VisDrone2019-MOT-{split}" / "annotations"
        ann.mkdir(parents=True)
        lines = []
        for frame in (1, 2):
            path = source / f"VisDrone2019-MOT-{split}" / "sequences" / "uav1" / f"{frame:07d}.jpg"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (320, 180), (200, 30, 30)).save(path, quality=95)
            lines.append(f"{frame},1,40,50,42,24,1,4,0,0\n")        # a car
            if frame == 1:
                lines.append(f"{frame},0,200,20,80,60,0,0,0,0\n")   # ignore region, frame 1 only
                lines.append(f"{frame},2,190,30,30,20,1,4,0,0\n")   # a labelled car reaching into it
        (ann / "uav1.txt").write_text("".join(lines), encoding="utf-8")
    return source


class IgnoreMaskTests(unittest.TestCase):
    def test_mask_covers_regions_but_not_labelled_objects(self) -> None:
        mask = ignore_mask(100, 200, regions=[[50, 10, 100, 40]], object_boxes=[[40, 20, 30, 10]])
        self.assertTrue(mask[15, 100])        # inside the region
        self.assertFalse(mask[5, 100])        # above it
        self.assertFalse(mask[25, 60])        # inside the region but on a labelled object
        self.assertFalse(mask[25, 45])        # the object's part outside the region
        self.assertEqual(int(mask.sum()), 100 * 40 - 20 * 10)

    def test_region_reaching_past_the_image_is_clipped(self) -> None:
        mask = ignore_mask(50, 50, regions=[[40, 40, 100, 100], [-10, -10, 15, 15]], object_boxes=[])
        self.assertEqual(int(mask.sum()), 10 * 10 + 5 * 5)

    def test_only_requested_splits_are_masked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _visdrone_source(root)
            for split in ("train", "val"):
                convert_visdrone(source, root / "unified", split=split, keep_ignore_regions=True)
            stats = export_yolo_dataset(
                root / "unified", root / "yolo", datasets=["visdrone"], splits=["train", "val"],
                mask_ignore_splits=["train"],
            )
            self.assertEqual(stats.masked_images, 1)  # frame 1 of train; frame 2 has no region

            def pixel(split, frame, x, y):
                with Image.open(root / "yolo" / "images" / split / f"visdrone_uav1_{frame:06d}.jpg") as im:
                    return np.array(im.convert("RGB"))[y, x].astype(int)

            grey = pixel("train", 1, 260, 60)
            self.assertTrue(np.all(np.abs(grey - MASK_FILL) <= 6), grey)
            self.assertGreater(pixel("train", 1, 205, 40)[0], 150)   # labelled car inside the region: kept
            self.assertGreater(pixel("train", 1, 60, 60)[0], 150)    # the other car: untouched
            self.assertGreater(pixel("train", 2, 260, 60)[0], 150)   # frame without a region
            self.assertGreater(pixel("val", 1, 260, 60)[0], 150)     # validation is never masked

            # Labels are the same as in an unmasked export.
            plain = export_yolo_dataset(root / "unified", root / "plain", datasets=["visdrone"], splits=["train"])
            self.assertEqual(plain.masked_images, 0)
            for name in ("visdrone_uav1_000001.txt", "visdrone_uav1_000002.txt"):
                self.assertEqual(
                    (root / "yolo" / "labels" / "train" / name).read_text(),
                    (root / "plain" / "labels" / "train" / name).read_text(),
                )


class _Image:
    size = (1000, 1000)


def _localizer(image, boxes):
    return [(np.array([1.0, 0.0]), np.asarray(box, dtype=np.float64).copy(), 0.99) for box in boxes]


def _first_reported_frame(**kwargs) -> int:
    box = np.array([100.0, 100.0, 20.0, 20.0])
    tracker = JMDSTTracker(lambda image: [(box, 0.9)], _localizer, tau=3, use_appearance=False, **kwargs)
    for frame in range(12):
        if tracker.process_frame(_Image(), (1000, 1000)):
            return frame
    return -1


class ConfirmHitsTests(unittest.TestCase):
    def test_default_is_tau_plus_one(self) -> None:
        self.assertEqual(_first_reported_frame(), 3)
        self.assertEqual(_first_reported_frame(confirm_hits=None), 3)

    def test_smaller_value_reports_sooner(self) -> None:
        # A track is created on frame 0 with one hit and is confirmed by the
        # update that brings it to confirm_hits, so 2 is the earliest that
        # differs from 1.
        self.assertEqual(_first_reported_frame(confirm_hits=3), 2)
        self.assertEqual(_first_reported_frame(confirm_hits=2), 1)


class _FakeYolo:
    def __init__(self):
        self.kwargs = None

    def predict(self, image, **kwargs):
        self.kwargs = kwargs
        return [types.SimpleNamespace(boxes=[])]


class AgnosticNmsTests(unittest.TestCase):
    def test_flag_reaches_the_model_and_is_off_by_default(self) -> None:
        model = _FakeYolo()
        YoloDetector(model)(object())
        self.assertFalse(model.kwargs["agnostic_nms"])
        YoloDetector(model, agnostic_nms=True)(object())
        self.assertTrue(model.kwargs["agnostic_nms"])


class CmcWidthTests(unittest.TestCase):
    """The camera-motion estimate on an image of limited width."""

    @staticmethod
    def _canvas(width, height):
        # Smooth structure, as ECC needs (see tests/test_cmc.py).
        rng = np.random.default_rng(0)
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
        img = 120 + 60 * np.sin(xx / 61.0) * np.cos(yy / 83.0) + 40 * np.sin((xx + yy) / 47.0)
        for _ in range(80):
            cx, cy, r = rng.integers(0, width), rng.integers(0, height), rng.integers(30, 90)
            img[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] += rng.integers(-50, 50)
        return np.clip(img, 0, 255).astype(np.uint8)

    def _pair(self, shift):
        source = self._canvas(1900, 1000)
        first = source[100:900, 100:1700]
        second = source[100:900, 100 + shift:1700 + shift]  # the content moves left by `shift`
        return first, second

    def test_width_limit_gives_the_same_shift_in_full_resolution_pixels(self) -> None:
        from jmdst.tracking import CameraMotionCompensator

        first, second = self._pair(16)
        for name, kwargs in (("fixed scale", {}), ("width limit", {"max_width": 200})):
            cmc = CameraMotionCompensator(scale=0.25, max_iterations=200, **kwargs)
            self.assertIsNone(cmc.estimate(first))
            warp = cmc.estimate(second)
            self.assertIsNotNone(warp, name)
            # 1600 pixels wide: 400 at the fixed scale, 200 with the limit. Both
            # must report the shift in pixels of the full frame.
            self.assertAlmostEqual(abs(warp[0, 2]), 16.0, delta=2.0, msg=name)
            self.assertAlmostEqual(warp[1, 2], 0.0, delta=2.0, msg=name)

    def test_limit_has_no_effect_on_frames_already_small_enough(self) -> None:
        from jmdst.tracking import CameraMotionCompensator

        first, second = self._pair(8)
        a = CameraMotionCompensator(scale=0.25)
        b = CameraMotionCompensator(scale=0.25, max_width=400)
        a.estimate(first)
        b.estimate(first)
        np.testing.assert_array_equal(a.estimate(second), b.estimate(second))


class SweepAxisTests(unittest.TestCase):
    def test_new_axes_add_flags_and_name_suffixes_only_when_used(self) -> None:
        self.assertEqual(setting_name(0.55, 0.1, 960, 3), "conf0.55_low0.10_img960_tau3")
        variant = {"nms_iou": 0.45, "agnostic": True, "confirm": 2}
        flags = variant_flags(variant)
        joined = " ".join(flags)
        self.assertIn("--iou 0.45", joined)
        self.assertIn("--agnostic-nms", flags)
        self.assertIn("--confirm-hits 2", joined)
        self.assertEqual(
            setting_name(0.55, 0.1, 960, 3, variant), "conf0.55_low0.10_img960_tau3_nms0.45_agnostic_confirm2"
        )
        default = variant_flags()
        for flag in ("--iou", "--agnostic-nms", "--confirm-hits"):
            self.assertNotIn(flag, default)

    def test_new_axes_multiply_the_settings(self) -> None:
        args = types.SimpleNamespace(
            conf=[0.55], byte_low_conf=[0.1], imgsz=[960], tau=[3], tracking_update=["predict"],
            appearance=["off"], drop=[], nms_iou=[0.2, 0.45], agnostic_nms=["off", "on"], confirm_hits=[None, 2],
        )
        settings = all_settings(args)
        self.assertEqual(len(settings), 8)
        self.assertEqual(len({setting_name(*s[:4], s[4]) for s in settings}), 8)


if __name__ == "__main__":
    unittest.main()
