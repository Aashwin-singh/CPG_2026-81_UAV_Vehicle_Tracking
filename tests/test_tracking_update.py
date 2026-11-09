"""Tracking-frame geometry modes: FELNet's box fused, shown only, or replaced by the prediction."""

from __future__ import annotations

import copy
import unittest

import numpy as np

from jmdst.pipeline import JMDSTTracker

from test_async_detection import SIZE, _Frame, _SceneDetector, _ShiftCmc, _localizer


def _tracker(mode: str) -> JMDSTTracker:
    return JMDSTTracker(_SceneDetector(), _localizer(), tau=3, use_appearance=False, cmc=_ShiftCmc(),
                        tracking_update=mode)


def _boxes(outputs) -> list[tuple]:
    return [(o.track_id, tuple(np.round(o.bbox_xywh, 9))) for o in outputs]


def _books(jmdst: JMDSTTracker) -> list[tuple]:
    return sorted((t.track_id, t.hits, t.age, t.time_since_update, t.state) for t in jmdst.tracker.tracks)


class TrackingUpdateTests(unittest.TestCase):
    def check_mode(self, mode: str) -> None:
        jmdst = _tracker(mode)
        shown_any = False
        for n in range(16):
            if n % 3 == 0:  # detection frames are the same in every mode
                jmdst.process_frame(_Frame(n), SIZE)
                continue
            reference = copy.copy(jmdst)  # models and CMC are stateless on a tracking frame
            reference.tracker = copy.deepcopy(jmdst.tracker)
            reference.tracking_update = "felnet"
            pre = copy.deepcopy(jmdst.tracker)
            jmdst.cmc.apply(pre.tracks, jmdst.cmc.warp)  # the warp this frame will apply
            ref_out = _boxes(reference.process_frame(_Frame(n), SIZE))
            out = jmdst.process_frame(_Frame(n), SIZE)
            self.assertEqual(_books(jmdst), _books(reference), f"{mode}, frame {n}: bookkeeping")
            predicted = {t.track_id: jmdst.tracker.kf.predict(t.mean, t.covariance)[0] for t in pre.tracks}
            for track in jmdst.tracker.tracks:
                np.testing.assert_allclose(track.mean, predicted[track.track_id], err_msg=f"{mode}, frame {n}")
            if mode == "display":
                self.assertEqual(_boxes(out), ref_out, f"frame {n}: shows FELNet's fused box")
            else:
                for o in out:
                    track = next(t for t in jmdst.tracker.tracks if t.track_id == o.track_id)
                    np.testing.assert_allclose(o.bbox_xywh, track.bbox_xywh)  # shows the prediction
            shown_any |= bool(out)
        self.assertTrue(shown_any)

    def test_display_shows_felnet_keeps_the_prediction(self) -> None:
        self.check_mode("display")

    def test_predict_shows_and_keeps_the_prediction(self) -> None:
        self.check_mode("predict")

    def test_unknown_mode_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            _tracker("sometimes")


if __name__ == "__main__":
    unittest.main()
