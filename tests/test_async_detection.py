"""Asynchronous detection: submit now, rewind + replay when the reply lands."""

from __future__ import annotations

import unittest

import numpy as np

from jmdst.pipeline import JMDSTTracker
from jmdst.pipeline.async_detectors import FrameDelayedDetector
from jmdst.tracking import CameraMotionCompensator

from test_jmdst_pipeline import MockLocalizer, _emb

SIZE = (1000, 1000)


class _Frame:
    """A stand-in image that knows its frame number."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.size = SIZE


def _boxes(n: int) -> list[tuple[np.ndarray, float]]:
    """Two targets moving in opposite directions; a third appears at frame 7."""

    out = [(np.array([100.0 + 6 * n, 200.0, 30.0, 30.0]), 0.9),
           (np.array([700.0 - 4 * n, 500.0, 30.0, 30.0]), 0.8)]
    if n >= 7:
        out.append((np.array([400.0, 800.0 - 5 * n, 30.0, 30.0]), 0.85))
    return out


class _SceneDetector:
    """Synchronous detector that sees the scene at the frame it is given."""

    def __init__(self, lost_calls: set[int] = frozenset()) -> None:
        self.calls = 0
        self.lost_calls = lost_calls

    def __call__(self, image):
        call, self.calls = self.calls, self.calls + 1
        return None if call in self.lost_calls else _boxes(image.n)


class _ShiftCmc(CameraMotionCompensator):
    """Real warp application, fixed per-frame camera motion."""

    def __init__(self) -> None:
        super().__init__()
        self.warp = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]])

    def estimate(self, image):
        return self.warp


def _localizer() -> MockLocalizer:
    return MockLocalizer([(np.array([115.0, 215.0]), _emb(1, 0)), (np.array([715.0, 515.0]), _emb(0, 1)),
                          (np.array([415.0, 815.0]), _emb(1, 1))])


def _outputs(jmdst: JMDSTTracker, frames: int, skips: dict[int, int] | None = None) -> list[list[tuple]]:
    out = []
    for n in range(frames):
        for _ in range((skips or {}).get(n, 0)):
            jmdst.skip_frame()
        out.append([(o.track_id, tuple(np.round(o.bbox_xywh, 9))) for o in jmdst.process_frame(_Frame(n), SIZE)])
    return out


def _sync(tau: int = 3, cmc: bool = True, lost_calls: set[int] = frozenset()) -> JMDSTTracker:
    return JMDSTTracker(_SceneDetector(lost_calls), _localizer(), tau=tau, use_appearance=False,
                        cmc=_ShiftCmc() if cmc else None)


def _async(latency: int, tau: int = 3, cmc: bool = True, **kw) -> JMDSTTracker:
    lose = kw.pop("lose", None)
    return JMDSTTracker(FrameDelayedDetector(_SceneDetector(), latency, lose=lose), _localizer(), tau=tau,
                        use_appearance=False, cmc=_ShiftCmc() if cmc else None, async_detection=True, **kw)


class AsyncEquivalenceTests(unittest.TestCase):
    def assert_same_on(self, a: list, b: list, frames) -> None:
        for n in frames:
            self.assertEqual(a[n], b[n], f"frame {n}")

    def test_latency_zero_matches_sync_on_every_non_detection_frame(self) -> None:
        sync, asy = _outputs(_sync(), 20), _outputs(_async(0), 20)
        self.assertTrue(any(sync[n] for n in range(20)))  # the scene is tracked at all
        self.assert_same_on(sync, asy, [n for n in range(20) if n % 3 != 0])
        self.assertNotEqual([sync[n] for n in range(0, 20, 3)], [asy[n] for n in range(0, 20, 3)])

    def test_once_a_reply_is_folded_in_the_state_is_exactly_the_synchronous_one(self) -> None:
        # Reply for frame t lands at t + 1 + L; outputs match from there to the next detection frame.
        for latency, tau in ((1, 3), (2, 4), (3, 5)):
            sync, asy = _outputs(_sync(tau), 24), _outputs(_async(latency, tau), 24)
            same = [n for n in range(24) if n % tau >= 1 + latency]
            self.assertTrue(same)
            self.assert_same_on(sync, asy, same)

    def test_a_lost_reply_equals_a_synchronous_fallback_frame(self) -> None:
        # Request 2 (frame 6) is lost; in the synchronous run detector call 2 returns None.
        sync = _outputs(_sync(lost_calls={2}), 20)
        asy = _outputs(_async(0, lose=lambda key: key == 2), 20)
        self.assert_same_on(sync, asy, [n for n in range(20) if n % 3 != 0 or n == 6])

    def test_replies_out_of_order_with_two_in_flight(self) -> None:
        class _Swapped(FrameDelayedDetector):
            """Request 0 (frame 0) lands at frame 5, request 1 (frame 3) at frame 4."""

            def poll(self):
                self._polls += 1
                due = {5: [0], 6: [1]}.get(self._polls, [])  # poll k happens at frame k - 1
                ready = [item for item in self._queue if item[1] in due]
                for item in ready:
                    self._queue.remove(item)
                return [(key, result) for _due, key, result in ready]

        asy_tracker = JMDSTTracker(_Swapped(_SceneDetector(), 0), _localizer(), tau=3, use_appearance=False,
                                   cmc=_ShiftCmc(), async_detection=True, max_in_flight=2)
        asy, sync = _outputs(asy_tracker, 6), _outputs(_sync(), 6)
        self.assertEqual(asy_tracker.async_results, 2)
        self.assertEqual(asy[5], sync[5])  # both replies folded in, frame 3's re-applied after frame 0's

    def test_skipped_camera_frames_are_replayed_as_coasting(self) -> None:
        skips = {1: 2, 4: 1, 8: 3}
        sync, asy = _outputs(_sync(), 15, skips), _outputs(_async(0), 15, skips)
        self.assert_same_on(sync, asy, [n for n in range(15) if n % 3 != 0])


class AsyncBehaviourTests(unittest.TestCase):
    def test_submissions_respect_the_in_flight_cap(self) -> None:
        # Latency 3 at tau 3: a due detection finds the previous request still in the air.
        capped = _async(3)
        _outputs(capped, 13)
        self.assertEqual(capped.detector._submitted, 3)  # frames 0, 6, 12
        wide = _async(3, max_in_flight=2)
        _outputs(wide, 13)
        self.assertEqual(wide.detector._submitted, 5)  # frames 0, 3, 6, 9, 12

    def test_replay_bookkeeping_and_trace(self) -> None:
        jmdst = _async(1, record_schedule=True)
        _outputs(jmdst, 8)
        # Requests at 0, 3, 6; replies at 2 and 5 (6's lands at 8, after this run); each replays 2 frames.
        self.assertEqual((jmdst.async_results, jmdst.replayed_frames), (2, 4))
        self.assertEqual([r["branch"] for r in jmdst.schedule_trace[:4]], ["submit", "track", "track", "submit"])
        self.assertEqual(len(jmdst._journal), 2)  # frames 6 and 7 kept for the pending reply
        self.assertEqual(set(jmdst._snapshots), {6})

    def test_track_tau_decouples_the_tracker_rules_from_the_request_interval(self) -> None:
        jmdst = _async(1, tau=1, track_tau=3)
        self.assertEqual(jmdst.scheduler.tau, 1)  # asks every frame
        self.assertEqual((jmdst.tracker.tau, jmdst.tracker.confirm_hits), (3, 4))  # rules assume a 3-frame gap
        default = _async(1, tau=1)
        self.assertEqual((default.tracker.tau, default.tracker.confirm_hits), (1, 2))

    def test_auto_track_tau_follows_the_measured_gap(self) -> None:
        # One in flight, asking every frame: a reply L frames late gives a request every L + 1 frames.
        for latency in (1, 2, 4):
            jmdst = _async(latency, tau=1, track_tau="auto")
            self.assertEqual(jmdst.tracker.tau, 3)  # the starting rules
            _outputs(jmdst, 40)
            self.assertEqual(list(jmdst._gaps)[-1], latency + 1)
            self.assertEqual((jmdst.tracker.tau, jmdst.tracker.confirm_hits), (latency + 1, latency + 2))
        # Skipped camera frames age tracks too, so they count towards the gap.
        jmdst = _async(1, tau=1, track_tau="auto")
        _outputs(jmdst, 40, skips={n: 1 for n in range(40)})
        self.assertEqual(jmdst.tracker.tau, 4)  # 2 processed + 2 skipped frames between applied detections
        with self.assertRaises(ValueError):
            _sync().__class__(_SceneDetector(), _localizer(), tau=3, track_tau="auto")

    def test_coast_replay_runs_and_tracks(self) -> None:
        jmdst = _async(1, replay="coast")
        out = _outputs(jmdst, 15)
        self.assertTrue(any(out))
        with self.assertRaises(ValueError):
            _async(1, replay="nope")
        with self.assertRaises(ValueError):
            _async(1, max_in_flight=0)

    def test_frame_delayed_detector_timing(self) -> None:
        det = FrameDelayedDetector(lambda image: [("box", image)], 2, lose=lambda key: key == 1)
        self.assertEqual(det.poll(), [])  # frame 0
        k0 = det.submit("img0")
        self.assertEqual(det.poll(), [])  # frame 1
        k1 = det.submit("img1")
        self.assertEqual(det.poll(), [])  # frame 2
        self.assertEqual(det.poll(), [(k0, [("box", "img0")])])  # frame 3 = 0 + 1 + 2
        self.assertEqual(det.poll(), [(k1, None)])  # frame 4: request 1 lost




class RemoteSubmitPollTests(unittest.TestCase):
    """RemoteDetector.submit / poll over real sockets (and the link emulator)."""

    def _ground(self):
        import threading

        from jmdst.net import GroundServer

        from test_net_nodes import _FakeYolo

        ground = GroundServer(("127.0.0.1", 0), _FakeYolo())
        stop = threading.Event()
        thread = threading.Thread(target=ground.serve, args=(stop,), daemon=True)
        thread.start()
        self.addCleanup(lambda: (stop.set(), thread.join(2), ground.close()))
        return ground

    def _relay(self, ground_addr, e2g, g2e):
        import threading

        from jmdst.net import LinkRelay

        relay = LinkRelay(("127.0.0.1", 0), ground_addr, e2g, g2e)
        stop = threading.Event()
        thread = threading.Thread(target=relay.run, args=(stop,), daemon=True)
        thread.start()
        self.addCleanup(lambda: (stop.set(), thread.join(2), relay.close()))
        return relay

    @staticmethod
    def _poll_until(remote, seconds: float):
        import time

        end = time.perf_counter() + seconds
        got = []
        while time.perf_counter() < end and not got:
            got = remote.poll()
            time.sleep(0.005)
        return got

    def test_submit_returns_at_once_and_poll_delivers_the_reply(self) -> None:
        import time

        from jmdst.net import LinkConfig, RemoteDetector

        from test_net_nodes import _image

        ground = self._ground()
        relay = self._relay(ground.address, LinkConfig(delay_ms=40.0), LinkConfig(delay_ms=40.0))
        remote = RemoteDetector(relay.edge_address, conf=0.4, iou=0.2, imgsz=640, codec="jpeg", deadline_s=1.0)
        self.addCleanup(remote.close)
        t0 = time.perf_counter()
        key = remote.submit(_image((320, 180)))
        self.assertLess(time.perf_counter() - t0, 0.04)  # did not wait for the 80 ms round trip
        self.assertEqual(remote.poll(), [])
        ((got_key, dets),) = self._poll_until(remote, 2.0)
        self.assertEqual(got_key, key)
        self.assertEqual(len(dets), 1)
        ex = remote.exchanges[0]
        self.assertEqual(ex.outcome, "ok")
        self.assertGreaterEqual(ex.rtt_ms, 80.0)

    def test_lost_then_late(self) -> None:
        from jmdst.net import LinkConfig, RemoteDetector

        from test_net_nodes import _image

        ground = self._ground()
        relay = self._relay(ground.address, LinkConfig(delay_ms=120.0), LinkConfig())
        remote = RemoteDetector(relay.edge_address, conf=0.4, iou=0.2, imgsz=640, codec="jpeg", deadline_s=0.05)
        self.addCleanup(remote.close)
        key = remote.submit(_image())
        self.assertEqual(self._poll_until(remote, 1.0), [(key, None)])  # past the 50 ms deadline
        self.assertEqual(remote.exchanges[0].outcome, "lost")
        import time

        time.sleep(0.25)
        self.assertEqual(remote.poll(), [])  # the reply arrives but is no longer wanted
        self.assertEqual(remote.exchanges[0].outcome, "late")


if __name__ == "__main__":
    unittest.main()
