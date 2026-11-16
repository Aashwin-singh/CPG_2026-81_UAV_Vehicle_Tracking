"""Each track's class: detector -> vote on the track -> result file.

The class is carried for scoring only. The central requirement is that it
changes nothing else: with or without classes, the same boxes get the same
identities.
"""

from __future__ import annotations

import types
import unittest

import numpy as np

from jmdst.pipeline import JMDSTTracker
from jmdst.pipeline.cli import mot_lines
from jmdst.pipeline.jmdst import ConfirmedOutput
from jmdst.pipeline.models import YoloDetector
from jmdst.tracking.kalman_filter import KalmanFilter
from jmdst.tracking.track import Track
from jmdst.tracking.tracker import Detection, Tracker


class _Image:
    size = (1000, 1000)


class _Detector:
    """Preset detections per call; the last list repeats."""

    def __init__(self, per_call):
        self.per_call = per_call
        self.calls = 0

    def __call__(self, image):
        result = self.per_call[min(self.calls, len(self.per_call) - 1)]
        self.calls += 1
        return result


def _localizer(image, boxes):
    return [(np.array([1.0, 0.0]), np.asarray(box, dtype=np.float64).copy(), 0.99) for box in boxes]


def _box(x, y, w=20.0, h=20.0):
    return np.array([x, y, w, h], dtype=np.float64)


def _run(per_call, frames=10, **kwargs):
    tracker = JMDSTTracker(_Detector(per_call), _localizer, tau=3, use_appearance=False, **kwargs)
    return [tracker.process_frame(_Image(), (1000, 1000)) for _ in range(frames)]


class TrackVoteTests(unittest.TestCase):
    def _track(self) -> Track:
        return Track.initiate(KalmanFilter(), 1, _box(10, 10))

    def test_track_without_votes_has_no_class(self) -> None:
        track = self._track()
        self.assertIsNone(track.class_id)
        track.vote_class(None, 0.9)
        self.assertIsNone(track.class_id)

    def test_votes_are_weighted_by_confidence(self) -> None:
        track = self._track()
        track.vote_class(1, 0.3)
        track.vote_class(1, 0.3)
        track.vote_class(0, 0.9)
        self.assertEqual(track.class_id, 0)  # 0.9 beats 0.6
        track.vote_class(1, 0.4)
        self.assertEqual(track.class_id, 1)  # 1.0 beats 0.9

    def test_vote_without_weight_counts_one(self) -> None:
        track = self._track()
        track.vote_class(2)
        track.vote_class(3, 0.9)
        self.assertEqual(track.class_id, 2)

    def test_tie_goes_to_the_lowest_class_id(self) -> None:
        track = self._track()
        track.vote_class(3, 0.5)
        track.vote_class(1, 0.5)
        self.assertEqual(track.class_id, 1)


class TrackerVoteTests(unittest.TestCase):
    def test_new_and_matched_tracks_collect_votes(self) -> None:
        tracker = Tracker(use_appearance=False)
        tracker.predict()
        tracker.update([Detection(_box(100, 100), 0.9, None, 0)])
        self.assertEqual(tracker.tracks[0].class_votes, {0: 0.9})
        tracker.predict()
        tracker.update([Detection(_box(100, 100), 0.6, None, 1)])
        self.assertEqual(tracker.tracks[0].class_votes, {0: 0.9, 1: 0.6})
        self.assertEqual(tracker.tracks[0].class_id, 0)

    def test_detections_without_class_leave_no_votes(self) -> None:
        tracker = Tracker(use_appearance=False)
        tracker.predict()
        tracker.update([Detection(_box(100, 100), 0.9)])
        self.assertEqual(tracker.tracks[0].class_votes, {})

    def test_weak_byte_detection_votes_too(self) -> None:
        tracker = Tracker(use_appearance=False, use_byte=True, confirm_hits=1)
        tracker.predict()
        tracker.update([Detection(_box(100, 100), 0.9, None, 0)])
        tracker.predict()
        tracker.update([Detection(_box(100, 100), 0.9, None, 0)])
        self.assertTrue(tracker.tracks[0].is_confirmed())
        tracker.predict()
        tracker.update([], [Detection(_box(100, 100), 0.2, None, 3)])
        self.assertEqual(tracker.tracks[0].time_since_update, 0)
        self.assertAlmostEqual(tracker.tracks[0].class_votes[3], 0.2)
        self.assertEqual(tracker.tracks[0].class_id, 0)


class PipelineClassTests(unittest.TestCase):
    def _detections(self, with_class: bool):
        # Two vehicles; the second drifts. Three detector calls, then repeat.
        calls = []
        for step in range(4):
            first = (_box(100, 100), 0.9) + ((0,) if with_class else ())
            second = (_box(400 + 6 * step, 300), 0.8) + ((3,) if with_class else ())
            weak = (_box(700, 700), 0.3) + ((1,) if with_class else ())
            calls.append([first, second, weak])
        return calls

    def test_classes_do_not_change_boxes_or_identities(self) -> None:
        for kwargs in ({}, {"use_byte": True, "byte_conf_high": 0.55}, {"tracking_update": "predict"}):
            plain = _run(self._detections(False), **kwargs)
            classed = _run(self._detections(True), **kwargs)
            self.assertEqual(len(plain), len(classed))
            produced = 0
            for frame_plain, frame_classed in zip(plain, classed):
                self.assertEqual([o.track_id for o in frame_plain], [o.track_id for o in frame_classed])
                for a, b in zip(frame_plain, frame_classed):
                    np.testing.assert_array_equal(a.bbox_xywh, b.bbox_xywh)
                    self.assertEqual(a.confidence, b.confidence)
                    self.assertEqual(mot_lines(1, [a]), mot_lines(1, [b]))
                produced += len(frame_plain)
            self.assertGreater(produced, 0, kwargs)

    def test_outputs_carry_the_voted_class(self) -> None:
        outputs = [o for frame in _run(self._detections(True)) for o in frame]
        self.assertTrue(outputs)
        by_track = {}
        for out in outputs:
            by_track.setdefault(out.track_id, set()).add(out.class_id)
        # Without BYTE the mock's third box is an ordinary detection, so there
        # are three tracks, each reporting the one class it was detected as.
        self.assertEqual(sorted(next(iter(v)) for v in by_track.values()), [0, 1, 3])
        self.assertTrue(all(len(v) == 1 for v in by_track.values()))

    def test_outputs_have_no_class_when_the_detector_gives_none(self) -> None:
        outputs = [o for frame in _run(self._detections(False)) for o in frame]
        self.assertTrue(outputs)
        self.assertTrue(all(o.class_id is None for o in outputs))

    def test_class_follows_the_majority_when_the_detector_wavers(self) -> None:
        # Reported as a van (1) once at high confidence, then as a car (0).
        calls = [[(_box(100, 100), 0.9, 1)]] + [[(_box(100, 100), 0.8, 0)]] * 6
        frames = _run(calls, frames=19)
        classes = [frame[0].class_id for frame in frames if frame]
        self.assertEqual(classes[0], 1)   # confirmed at the second detection: 0.9 van vs 0.8 car
        self.assertEqual(classes[-1], 0)  # car votes have overtaken


class ResultRowTests(unittest.TestCase):
    def _output(self, class_id):
        return ConfirmedOutput(track_id=7, bbox_xywh=np.array([1.0, 2.0, 30.0, 40.0]), confidence=0.87654, class_id=class_id)

    def test_default_row_is_unchanged(self) -> None:
        self.assertEqual(mot_lines(12, [self._output(2)]), ["12,7,1.00,2.00,30.00,40.00,0.8765,-1,-1,-1"])
        self.assertEqual(mot_lines(12, [self._output(None)]), ["12,7,1.00,2.00,30.00,40.00,0.8765,-1,-1,-1"])

    def test_class_is_written_on_request(self) -> None:
        self.assertEqual(mot_lines(12, [self._output(2)], write_class=True), ["12,7,1.00,2.00,30.00,40.00,0.8765,2,-1,-1"])
        self.assertEqual(mot_lines(12, [self._output(0)], write_class=True), ["12,7,1.00,2.00,30.00,40.00,0.8765,0,-1,-1"])
        self.assertEqual(mot_lines(12, [self._output(None)], write_class=True), ["12,7,1.00,2.00,30.00,40.00,0.8765,-1,-1,-1"])


class _FakeTensor:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)

    def __getitem__(self, index):
        item = self.values[index]
        return _FakeTensor(item) if isinstance(item, np.ndarray) else item

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class _FakeYolo:
    def predict(self, image, **kwargs):
        boxes = [
            types.SimpleNamespace(xyxy=_FakeTensor([[10, 20, 50, 80]]), conf=_FakeTensor([0.9]), cls=_FakeTensor([3])),
            types.SimpleNamespace(xyxy=_FakeTensor([[100, 100, 130, 120]]), conf=_FakeTensor([0.4]), cls=_FakeTensor([0])),
        ]
        return [types.SimpleNamespace(boxes=boxes)]


class YoloDetectorClassTests(unittest.TestCase):
    def test_default_returns_box_and_confidence_only(self) -> None:
        detections = YoloDetector(_FakeYolo())(object())
        self.assertEqual([len(d) for d in detections], [2, 2])
        np.testing.assert_array_equal(detections[0][0], [10, 20, 40, 60])
        self.assertAlmostEqual(detections[0][1], 0.9)

    def test_with_class_appends_the_class_id(self) -> None:
        detections = YoloDetector(_FakeYolo(), with_class=True)(object())
        self.assertEqual([d[2] for d in detections], [3, 0])
        self.assertTrue(all(isinstance(d[2], int) for d in detections))
        np.testing.assert_array_equal(detections[1][0], [100, 100, 30, 20])


if __name__ == "__main__":
    unittest.main()
