"""The detection-scheduling seam (jmdst/pipeline/schedule.py) in JMDSTTracker."""

from __future__ import annotations

import unittest

import numpy as np

from jmdst.pipeline import JMDSTTracker
from jmdst.pipeline.schedule import NEVER, SCHEDULE_FIELDS, FixedInterval, FrameContext

from test_jmdst_pipeline import MockDetector, MockLocalizer, _CountingLocalizer, _DummyImage, _emb

BOX = np.array([400.0, 400.0, 30.0, 30.0])
CENTER = BOX[:2] + BOX[2:] / 2


class _AtFrames:
    """Test policy: detect exactly on the given processed frames; keeps every context it saw."""

    name = "at-frames"

    def __init__(self, frames: set[int]) -> None:
        self.frames = frames
        self.seen: list[FrameContext] = []

    def should_detect(self, ctx: FrameContext, image) -> bool:
        self.seen.append(ctx)
        return ctx.frame_index in self.frames


class _FakeCmc:
    """Stands in for CameraMotionCompensator: a fixed translation each frame."""

    def __init__(self, dx: float, dy: float) -> None:
        self.warp = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])

    def estimate(self, image):
        return self.warp

    def apply(self, tracks, warp) -> None:
        pass


class ScheduleTests(unittest.TestCase):
    def test_default_is_the_fixed_tau_schedule(self) -> None:
        jmdst = JMDSTTracker(MockDetector([[(BOX, 0.9)]]), MockLocalizer([(CENTER, _emb(1, 0))]), tau=3)
        self.assertIsInstance(jmdst.scheduler, FixedInterval)
        branches = []
        for _ in range(7):
            jmdst.process_frame(_DummyImage(), (1000, 1000))
            branches.append(jmdst.last_branch)
        self.assertEqual(branches, ["detect", "track", "track", "detect", "track", "track", "detect"])
        with self.assertRaises(ValueError):
            FixedInterval(0)

    def test_a_policy_decides_and_sees_request_and_result_gaps(self) -> None:
        # Detect on frames 0, 2, 5; the reply for frame 2 is lost (None).
        detector = MockDetector([[(BOX, 0.9)], None, [(BOX, 0.9)]])
        localizer = _CountingLocalizer([(CENTER, _emb(1, 0))], felnet_conf=0.97)
        policy = _AtFrames({0, 2, 5})
        jmdst = JMDSTTracker(detector, localizer, tau=3, scheduler=policy, record_schedule=True)
        branches = []
        for _ in range(7):
            jmdst.process_frame(_DummyImage(), (1000, 1000))
            branches.append(jmdst.last_branch)

        self.assertEqual(branches, ["detect", "track", "fallback", "track", "track", "detect", "track"])
        self.assertEqual(detector.calls, 3)  # only when the policy asked
        ctx = {c.frame_index: c for c in policy.seen}
        self.assertEqual((ctx[0].frames_since_request, ctx[0].frames_since_result), (NEVER, NEVER))
        self.assertEqual((ctx[1].frames_since_request, ctx[1].frames_since_result), (1, 1))
        # Frame 2 requested but got nothing: by frame 4 the request is 2 old, the last result 4.
        self.assertEqual((ctx[4].frames_since_request, ctx[4].frames_since_result), (2, 4))
        self.assertEqual((ctx[6].frames_since_request, ctx[6].frames_since_result), (1, 1))
        self.assertEqual(ctx[3].last_branch, "fallback")
        self.assertAlmostEqual(ctx[2].tracking_conf_min, 0.97)  # from the tracking frame before it
        self.assertIsNone(ctx[1].tracking_conf_min)  # no tracking frame yet
        self.assertEqual(ctx[1].tracks, 1)
        self.assertIsNone(ctx[1].camera_motion_px)  # no CMC

        rows = jmdst.schedule_trace
        self.assertEqual(len(rows), 7)
        self.assertEqual(list(rows[0]), SCHEDULE_FIELDS)
        self.assertEqual([r["decision"] for r in rows], [1, 0, 1, 0, 0, 1, 0])
        self.assertEqual([r["branch"] for r in rows], branches)

    def test_missed_confirmed_tracks_and_camera_motion_reach_the_policy(self) -> None:
        # One target, confirmed after tau+1 frames, then detections stop matching it.
        far = np.array([50.0, 50.0, 10.0, 10.0])
        detector = MockDetector([[(BOX, 0.9)], [(BOX, 0.9)], [(far, 0.9)]])
        policy = _AtFrames({0, 3, 6})
        jmdst = JMDSTTracker(detector, MockLocalizer([(CENTER, _emb(1, 0)), (far[:2] + 5, _emb(0, 1))]),
                             tau=3, scheduler=policy, cmc=_FakeCmc(3.0, 4.0))
        for _ in range(8):
            jmdst.process_frame(_DummyImage(), (1000, 1000))
        ctx = {c.frame_index: c for c in policy.seen}
        self.assertEqual(ctx[5].confirmed, 1)
        self.assertEqual(ctx[5].missed_confirmed, 0)
        self.assertEqual(ctx[7].missed_confirmed, 1)  # frame 6's detections did not match it
        self.assertEqual(ctx[7].newly_missed, 1)
        self.assertEqual(ctx[5].newly_missed, 0)
        self.assertAlmostEqual(ctx[7].camera_motion_px, 5.0)

    def test_no_trace_is_kept_unless_asked(self) -> None:
        jmdst = JMDSTTracker(MockDetector([[(BOX, 0.9)]]), MockLocalizer([(CENTER, _emb(1, 0))]), tau=3)
        jmdst.process_frame(_DummyImage(), (1000, 1000))
        self.assertEqual(jmdst.schedule_trace, [])


if __name__ == "__main__":
    unittest.main()
