"""Tests for the demo renderer and frame-source handling (scripts/demo.py).

Covers the pure helpers only -- running the full pipeline needs trained
checkpoints, which are gitignored.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.demo import (
    KEY_QUIT, KEY_SLOW, KEY_SPACE, KEY_STEP, IdentityCounter, Playback, TrailBook,
    branch_text, draw_hud, draw_outputs, open_source, track_color,
)


class _Out:
    """Stand-in for pipeline.ConfirmedOutput."""

    def __init__(self, track_id: int, bbox, confidence: float = 0.9) -> None:
        self.track_id = track_id
        self.bbox_xywh = np.asarray(bbox, dtype=np.float64)
        self.confidence = confidence


class TrackColorTest(unittest.TestCase):
    def test_is_deterministic(self) -> None:
        self.assertEqual(track_color(7), track_color(7))

    def test_distinct_for_consecutive_ids(self) -> None:
        colours = {track_color(i) for i in range(1, 20)}
        self.assertEqual(len(colours), 19)

    def test_returns_valid_bgr(self) -> None:
        for channel in track_color(123):
            self.assertIsInstance(channel, int)
            self.assertTrue(0 <= channel <= 255)


class DrawOutputsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.zeros((240, 320, 3), dtype=np.uint8)

    def test_draws_something(self) -> None:
        draw_outputs(self.frame, [_Out(1, [50.0, 60.0, 40.0, 30.0])])
        self.assertGreater(int(self.frame.sum()), 0)

    def test_no_outputs_leaves_frame_untouched(self) -> None:
        draw_outputs(self.frame, [])
        self.assertEqual(int(self.frame.sum()), 0)

    def test_box_at_top_edge_keeps_label_in_frame(self) -> None:
        # Label is drawn above the box; at y=0 it must not be clipped away.
        draw_outputs(self.frame, [_Out(42, [10.0, 0.0, 40.0, 30.0])])
        self.assertGreater(int(self.frame[0:20, 0:80].sum()), 0)

    def test_survives_box_partly_outside_the_frame(self) -> None:
        draw_outputs(self.frame, [_Out(3, [-20.0, -15.0, 60.0, 50.0])])
        draw_outputs(self.frame, [_Out(4, [300.0, 220.0, 80.0, 60.0])])

    def test_float_boxes_are_accepted(self) -> None:
        draw_outputs(self.frame, [_Out(5, [10.7, 20.2, 30.9, 15.4])])
        self.assertGreater(int(self.frame.sum()), 0)


class DrawHudTest(unittest.TestCase):
    def test_writes_into_the_top_left(self) -> None:
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        draw_hud(frame, ["frame 1", "DETECT", "tracks: 4"])
        self.assertGreater(int(frame[0:80, 0:200].sum()), 0)
        # Lower-right region must be untouched by the overlay.
        self.assertEqual(int(frame[200:240, 250:320].sum()), 0)


class OpenSourceTest(unittest.TestCase):
    def test_reads_a_directory_of_images_in_sorted_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(3):
                img = np.full((32, 32, 3), i * 40, dtype=np.uint8)
                cv2.imwrite(str(root / f"{i:04d}.jpg"), img)

            frames, fps, total = open_source(root, None, 25.0)
            collected = list(frames)

        self.assertEqual(total, 3)
        self.assertEqual(fps, 25.0)
        self.assertEqual(len(collected), 3)
        # Sorted order means increasing brightness.
        means = [float(f.mean()) for f in collected]
        self.assertEqual(means, sorted(means))

    def test_max_frames_truncates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(5):
                cv2.imwrite(str(root / f"{i:04d}.png"), np.zeros((16, 16, 3), dtype=np.uint8))
            frames, _fps, total = open_source(root, 2, 30.0)
            self.assertEqual(total, 2)
            self.assertEqual(len(list(frames)), 2)

    def test_missing_source_raises(self) -> None:
        with self.assertRaises(SystemExit):
            open_source(Path("definitely-not-here"), None, 30.0)

    def test_directory_without_images_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                open_source(Path(tmp), None, 30.0)

    def test_unsupported_file_type_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.txt"
            path.write_text("x", encoding="utf-8")
            with self.assertRaises(SystemExit):
                open_source(path, None, 30.0)


class BranchTextTest(unittest.TestCase):
    def test_detection_frame_names_the_matching_in_use(self) -> None:
        self.assertEqual(branch_text("detect"), "DETECT: YOLO + overlap match")
        self.assertIn("appearance", branch_text("detect", appearance=True))

    def test_tracking_frame_follows_the_tracking_update_mode(self) -> None:
        self.assertEqual(branch_text("track", "predict"), "TRACK: Kalman prediction")
        self.assertEqual(branch_text("track", "felnet"), "TRACK: FELNet box fused")
        self.assertEqual(branch_text("track", "display"), "TRACK: FELNet box shown")

    def test_fallback_says_no_reply_came(self) -> None:
        self.assertEqual(branch_text("fallback", "predict"), "TRACK (no reply): Kalman prediction")


class TrailBookTest(unittest.TestCase):
    def test_keeps_only_the_last_points(self) -> None:
        trails = TrailBook(length=3)
        for i in range(6):
            trails.update([_Out(1, [10.0 * i, 0.0, 10.0, 10.0])])
        self.assertEqual(trails.points(1), [(35, 5), (45, 5), (55, 5)])

    def test_forgets_a_track_that_stays_away(self) -> None:
        trails = TrailBook(length=5, forget_after=2)
        trails.update([_Out(1, [0.0, 0.0, 10.0, 10.0])])
        for _ in range(2):
            trails.update([])
        self.assertEqual(len(trails.points(1)), 1)  # still remembered
        trails.update([])
        self.assertEqual(trails.points(1), [])

    def test_zero_length_is_off(self) -> None:
        trails = TrailBook(length=0)
        trails.update([_Out(1, [0.0, 0.0, 10.0, 10.0])])
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        trails.draw(frame, [_Out(1, [0.0, 0.0, 10.0, 10.0])])
        self.assertEqual(int(frame.sum()), 0)

    def test_draws_a_line_for_a_moving_track(self) -> None:
        trails = TrailBook(length=10)
        outs = []
        for i in range(4):
            outs = [_Out(7, [20.0 * i, 50.0, 10.0, 10.0])]
            trails.update(outs)
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        trails.draw(frame, outs)
        self.assertGreater(int(frame[50:60, 10:60].sum()), 0)


class IdentityCounterTest(unittest.TestCase):
    def test_counts_each_identity_once(self) -> None:
        counter = IdentityCounter()
        box = [0.0, 0.0, 5.0, 5.0]
        self.assertEqual(counter.update([_Out(1, box), _Out(2, box)]), 2)
        self.assertEqual(counter.update([_Out(2, box)]), 2)
        self.assertEqual(counter.update([_Out(9, box)]), 3)
        self.assertEqual(counter.count, 3)


class _FakeWindow:
    """A clock and a waitKey that advance together, with scripted key presses."""

    def __init__(self, keys: list[int]) -> None:
        self.now = 0.0
        self.keys = list(keys)
        self.waits: list[int] = []

    def clock(self) -> float:
        return self.now

    def wait_key(self, ms: int) -> int:
        self.waits.append(ms)
        self.now += ms / 1000.0
        return self.keys.pop(0) if self.keys else -1


class PlaybackTest(unittest.TestCase):
    def test_interval_follows_speed_and_slow_motion(self) -> None:
        playback = Playback(fps=25.0, speed=1.0)
        self.assertAlmostEqual(playback.interval, 0.04)
        playback.on_key(KEY_SLOW)
        self.assertAlmostEqual(playback.interval, 0.16)
        self.assertEqual(Playback(fps=25.0, speed=0.0).interval, 0.0)

    def test_holds_each_frame_for_one_interval(self) -> None:
        window = _FakeWindow([])
        playback = Playback(fps=20.0)
        self.assertTrue(playback.wait(window.wait_key, window.clock))
        self.assertAlmostEqual(window.now, 0.05, places=3)

    def test_quit_key_stops(self) -> None:
        window = _FakeWindow([KEY_QUIT])
        self.assertFalse(Playback(fps=30.0).wait(window.wait_key, window.clock))

    def test_pause_holds_until_resumed(self) -> None:
        window = _FakeWindow([KEY_SPACE, -1, -1, KEY_SPACE])
        playback = Playback(fps=30.0)
        self.assertTrue(playback.wait(window.wait_key, window.clock))
        self.assertFalse(playback.paused)
        self.assertGreater(window.now, 0.09)  # three 30 ms polls while paused

    def test_step_advances_one_frame_and_stays_paused(self) -> None:
        window = _FakeWindow([KEY_STEP])
        playback = Playback(fps=30.0)
        self.assertTrue(playback.wait(window.wait_key, window.clock))
        self.assertTrue(playback.paused)
        window.keys = [-1, KEY_STEP]
        self.assertTrue(playback.wait(window.wait_key, window.clock))
        self.assertTrue(playback.paused)


if __name__ == "__main__":
    unittest.main()
