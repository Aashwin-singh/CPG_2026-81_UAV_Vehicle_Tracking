"""Tests for the side-by-side demo's helpers (scripts/demo_compare.py).

Pure helpers only; the full comparison needs trained checkpoints.
"""

from __future__ import annotations

import unittest

import numpy as np

from scripts.demo_compare import BAR_H, GAP, SharedDetector, SharedMotion, compose, fit_width


class SharedDetectorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.calls = 0

        def detector(_image):
            self.calls += 1
            return [(np.array([1.0, 2.0, 3.0, 4.0]), 0.9)]

        self.shared = SharedDetector(detector)

    def test_runs_the_detector_once_per_frame(self) -> None:
        self.shared.begin_frame(0)
        self.shared("img")
        self.shared("img")
        self.assertEqual(self.calls, 1)
        self.shared.begin_frame(3)
        self.shared("img")
        self.assertEqual(self.calls, 2)
        self.assertEqual(self.shared.calls, 2)

    def test_each_caller_gets_equal_but_separate_boxes(self) -> None:
        self.shared.begin_frame(0)
        first = self.shared("img")
        second = self.shared("img")
        first[0][0][0] = 99.0  # one tracker changing its copy ...
        self.assertEqual(float(second[0][0][0]), 1.0)  # ... must not reach the other
        self.assertEqual(float(self.shared("img")[0][0][0]), 1.0)


class _FakeCompensator:
    def __init__(self) -> None:
        self.estimates = 0
        self.applied = []

    def estimate(self, _image):
        self.estimates += 1
        return np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])

    def apply(self, tracks, warp) -> None:
        self.applied.append((tracks, warp))


class SharedMotionTest(unittest.TestCase):
    def test_estimates_once_per_frame_and_applies_per_tracker(self) -> None:
        inner = _FakeCompensator()
        motion = SharedMotion(inner)
        motion.begin_frame(0)
        a = motion.estimate("img")
        b = motion.estimate("img")
        self.assertEqual(inner.estimates, 1)
        np.testing.assert_array_equal(a, b)
        a[0, 2] = 50.0
        self.assertEqual(float(motion.estimate("img")[0, 2]), 2.0)  # callers get copies
        motion.apply(["t1"], a)
        motion.apply(["t2"], b)
        self.assertEqual(len(inner.applied), 2)
        motion.begin_frame(1)
        motion.estimate("img")
        self.assertEqual(inner.estimates, 2)

    def test_a_failed_estimate_is_not_retried_within_the_frame(self) -> None:
        inner = _FakeCompensator()
        inner.estimate = lambda _image: (setattr(inner, "estimates", inner.estimates + 1), None)[1]
        motion = SharedMotion(inner)
        motion.begin_frame(0)
        self.assertIsNone(motion.estimate("img"))
        self.assertIsNone(motion.estimate("img"))
        self.assertEqual(inner.estimates, 1)


class LayoutTest(unittest.TestCase):
    def test_fit_width_scales_down_and_never_up(self) -> None:
        self.assertEqual(fit_width(1024, 540, 900), (900, 475))
        self.assertEqual(fit_width(680, 382, 900), (680, 382))

    def test_compose_places_panels_side_by_side(self) -> None:
        left = np.full((100, 200, 3), 10, dtype=np.uint8)
        right = np.full((100, 200, 3), 200, dtype=np.uint8)
        canvas = compose([left, right], ["left", "right"], ["a", "b"], "footer", highlight=[False, True])
        self.assertEqual(canvas.shape[1], 200 * 2 + GAP)
        self.assertGreater(canvas.shape[0], BAR_H + 100)
        np.testing.assert_array_equal(canvas[BAR_H:BAR_H + 100, 0:200], left)
        np.testing.assert_array_equal(canvas[BAR_H:BAR_H + 100, 200 + GAP:], right)


if __name__ == "__main__":
    unittest.main()
