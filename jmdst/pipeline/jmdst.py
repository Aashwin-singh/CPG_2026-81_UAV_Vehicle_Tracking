"""JMDST application routine -- the dual-branch loop (paper Algorithm 1).

Orchestrates the alternation between the periodic detection branch and the
per-frame tracking branch, driving the Phase 8 Tracker. Model inference is
injected as two callables so the branch logic (the paper's contribution) is
testable without YOLO/FELNet:

    detector(image) -> list[(bbox_xywh, confidence)] | None
        multi-object detection results (YOLOv11 + NMS/conf post-processing).
        ``None`` means *no result is available* for this frame -- e.g. a
        remote detector whose reply was lost or missed its deadline -- and is
        distinct from ``[]`` ("looked, found nothing"). On ``None`` the frame
        runs the tracking branch instead, the paper's own mechanism for
        carrying targets through a missed detection.

    localizer(image, list[bbox_xywh])
        -> list[(embedding, refined_bbox_xywh, felnet_confidence)]
        For each input box, crop its SSI, run FELNet, select the anchor
        (paper Sec. 2.2 rule) using that box as the reference, and return the
        selected embedding, the decoded refined box (Eq. 2, mapped back to
        image coords), and the anchor's confidence. The detection branch uses
        only the embedding; the tracking branch uses all three.

See jmdst.pipeline.models for the real YOLO/FELNet-backed implementations.

Asynchronous detection (``async_detection=True``)
-------------------------------------------------
Our own departure from the paper's synchronous loop, for the edge/ground
deployment, where waiting for a detection reply stalls the UAV for a whole
round trip. The detector is then an ``AsyncDetector``: ``submit(image)``
sends a frame and returns at once, ``poll()`` hands back finished requests.

* A detection frame **submits** and then runs the tracking branch at once, as
  if no detection were due. A snapshot of the tracker state is taken first,
  and every later frame (image, CMC warp, skips) is kept in a journal.
* When a reply arrives, the tracker **rewinds** to that frame's snapshot,
  runs the detection branch with the reply *on the frame it was taken from*,
  then **replays** the journal up to now: the tracking branch on each cached
  frame (``replay="full"``), or Kalman coasting only (``replay="coast"``).
* With ``replay="full"`` the state after catching up is exactly the state a
  zero-latency detector would have produced. Only the outputs of the frames
  shown while the reply was in flight differ. Unit-tested, and checked on real
  data with a frame-delayed local detector.
* A lost or late reply (``None`` from ``poll``) changes nothing: those frames
  were already tracked. ``max_in_flight`` caps requests in the air; a due
  detection while the cap is reached is not sent.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
from typing import Callable, Hashable, Protocol, Sequence

import numpy as np

from jmdst.tracking import Detection, Tracker, TrackingOutput, filter_tracking_outputs

from .schedule import NEVER, DetectionScheduler, FixedInterval, FrameContext

Detector = Callable[[object], Sequence[tuple[np.ndarray, float]] | None]
Localizer = Callable[[object, Sequence[np.ndarray]], Sequence[tuple[np.ndarray, np.ndarray, float]]]


class AsyncDetector(Protocol):
    """A detector that does not block: submit now, collect the result later."""

    def submit(self, image: object) -> Hashable: ...

    def poll(self) -> list[tuple[Hashable, Sequence[tuple[np.ndarray, float]] | None]]:
        """Finished requests since the last poll: (key, detections), or (key, None) if lost/late."""
        ...


@dataclass
class _Event:
    """One journal entry for replay: a processed frame or a skipped camera frame."""

    kind: str  # "frame" | "skip"
    frame_index: int = -1
    image: object = None
    image_size: tuple[float, float] | None = None
    warp: np.ndarray | None = None


AUTO_TRACK_TAU_START = 3  # rules before enough gaps are measured (Algorithm 1's tau)
AUTO_TRACK_TAU_MIN_GAPS = 3
AUTO_TRACK_TAU_WINDOW = 12  # recent gaps the percentile is taken over


@dataclass
class ConfirmedOutput:
    """One confirmed-state tracklet output at the current frame."""

    track_id: int
    bbox_xywh: np.ndarray
    confidence: float
    class_id: int | None = None  # the track's voted class; None if the detector reports none


def _detection_class(item: Sequence) -> int | None:
    """Class of one detector result: ``(box, conf)`` has none, ``(box, conf, class_id)`` has one."""

    if len(item) > 2 and item[2] is not None:
        return int(item[2])
    return None


class JMDSTTracker:
    """Runs the paper's dual-branch application routine over a frame sequence.

    A detection frame occurs when ``frame_index % tau == 0``; every other frame
    runs the tracking branch. At each frame, ``process_frame`` returns the
    confirmed-state tracklets updated at that frame (Algorithm 1's output).

    ``scheduler`` replaces that fixed rule with any ``DetectionScheduler``
    (jmdst/pipeline/schedule.py); the default ``FixedInterval(tau)`` *is* the
    fixed rule. ``record_schedule`` keeps one row per frame -- the decision,
    the branch run, and every signal the policy saw -- in ``schedule_trace``.
    """

    def __init__(
        self,
        detector: Detector,
        localizer: Localizer,
        tau: int = 3,
        d: float = 5.0,
        c1: float = 0.9,
        i1: float = 0.1,
        i2: float = 0.1,
        max_cosine_distance: float = 0.3,
        max_age: int = 100,
        use_appearance: bool = True,
        use_nsa: bool = False,
        nsa_tracking_branch: bool = False,
        cmc: object | None = None,
        use_byte: bool = False,
        byte_conf_high: float = 0.55,
        byte_iou_distance: float = 0.5,
        scheduler: DetectionScheduler | None = None,
        record_schedule: bool = False,
        async_detection: bool = False,
        max_in_flight: int = 1,
        replay: str = "full",
        track_tau: int | str | None = None,
        tracking_update: str = "felnet",
        confirm_hits: int | None = None,
    ) -> None:
        # With BYTE on, the detector is configured to emit boxes down to the
        # LOW threshold and this class splits them: >= byte_conf_high behaves
        # exactly as before, the rest becomes the weak pool for stage 3.
        self.use_byte = use_byte
        self.byte_conf_high = byte_conf_high
        # NSA on the tracking branch is a separate switch because the signal it
        # would consume is different in kind. At detection frames the
        # confidence is YOLO's calibrated detector score; on tracking frames it
        # is FELNet's *anchor* confidence, which answers "does this anchor
        # cover a target", not "is this box accurate". Measured 2026-08-10:
        # feeding the latter into NSA costs ~1.6 HOTA on both datasets.
        self.nsa_tracking_branch = nsa_tracking_branch
        self.detector = detector
        self.localizer = localizer
        self.tau = tau
        # Optional CameraMotionCompensator. When present, every frame's global
        # warp is applied to all track states before predict/associate, so
        # Kalman state and incoming detections share a coordinate frame.
        self.cmc = cmc
        # The tracker's own rules assume detections every `tau` frames:
        # confirmation after tau + 1 present frames, IoU-stage and expansion
        # gating at time since update <= tau + 1. `track_tau` decouples them
        # from the request schedule; with async detection the real gap between
        # detections is the round trip, not the requested interval. "auto"
        # measures that gap (async only) and follows it; see _follow_gap.
        if track_tau == "auto" and not async_detection:
            raise ValueError("track_tau='auto' needs async_detection (the synchronous gap is tau itself)")
        self.auto_track_tau = track_tau == "auto"
        rules_tau = AUTO_TRACK_TAU_START if self.auto_track_tau else (tau if track_tau is None else int(track_tau))
        self.tracker = Tracker(
            tau=rules_tau, d=d, c1=c1, i1=i1, i2=i2,
            max_cosine_distance=max_cosine_distance, max_age=max_age,
            use_appearance=use_appearance, use_nsa=use_nsa,
            use_byte=use_byte, byte_iou_distance=byte_iou_distance,
            # Frames of presence before a track is reported. None keeps the
            # base framework's rule, tau + 1.
            confirm_hits=confirm_hits,
        )
        self.frame_index = 0
        self.unavailable_detection_frames = 0  # detector returned None
        self.skipped_frames = 0  # camera frames the caller could not process
        self.last_branch: str | None = None  # "detect" | "track" | "fallback"
        self.scheduler = scheduler if scheduler is not None else FixedInterval(tau)
        self.record_schedule = record_schedule
        self.schedule_trace: list[dict] = []
        self._last_request: int | None = None  # processed-frame index of the last detection request
        self._last_result: int | None = None  # ... of the last frame that got detections
        self._last_tracking_conf: list[float] = []  # FELNet confidences, last tracking frame's base targets
        # Asynchronous detection (see module docstring).
        if replay not in ("full", "coast"):
            raise ValueError(f"replay must be 'full' or 'coast', not {replay!r}")
        if max_in_flight < 1:
            raise ValueError("max_in_flight must be at least 1")
        self.async_detection = async_detection
        self.max_in_flight = max_in_flight
        self.replay = replay
        self._pending: dict[Hashable, int] = {}  # request key -> frame index it was taken on
        self._journal: list[_Event] = []  # events from the oldest pending request's frame on
        self._snapshots: dict[int, tuple] = {}  # frame index -> state before that frame's branch
        self._results: dict[int, list] = {}  # frame index -> detections received, kept while replayable
        # What a tracking frame does with FELNet's box (see _track). Track
        # bookkeeping (present / missed / confirmed / deleted) is FELNet's in
        # every mode; only the geometry differs. "felnet": fused into the Kalman
        # state and shown (the paper's tracking branch). "display": the fused box
        # is shown, but the state continues from the pure prediction. "predict":
        # the prediction is both shown and kept.
        if tracking_update not in ("felnet", "display", "predict"):
            raise ValueError(f"tracking_update must be felnet, display or predict, not {tracking_update!r}")
        self.tracking_update = tracking_update
        self._frame_outputs: list[ConfirmedOutput] | None = None  # this frame's outputs, when not the state's
        self._steps = 0  # camera frames seen (processed + skipped): each ages every track by one
        self._request_step: dict[int, int] = {}  # frame index -> step it was submitted at
        self._last_applied_step: int | None = None
        self._gaps: deque[int] = deque(maxlen=AUTO_TRACK_TAU_WINDOW)  # steps between applied detections
        self.async_results = 0  # replies applied
        self.replayed_frames = 0  # frames re-run by rewinds, in total
        self.last_replayed = 0  # ... by the rewind at the current frame

    # -- public API ---------------------------------------------------------

    def skip_frame(self) -> None:
        """A camera frame passed that will not be processed (real-time overload).

        Coasts every track one frame on the Kalman motion model, so motion and
        uncertainty stay in step with camera time across the gap. Nothing else
        runs and nothing is output. ``frame_index`` -- and so the tau schedule
        -- counts *processed* frames only: scheduling on camera frames would
        let a steadily overloaded edge alias onto, or entirely past, the
        detection frames.
        """

        self.tracker.predict()
        self.skipped_frames += 1
        self._steps += 1
        if self.async_detection and self._pending:
            self._journal.append(_Event("skip"))

    def process_frame(self, image: object, image_size: tuple[float, float]) -> list[ConfirmedOutput]:
        """Process one frame; return its confirmed-state tracklet outputs."""

        self._frame_outputs = None
        if self.async_detection:
            return self._process_frame_async(image, image_size)

        # Camera motion compensation runs first, on every frame, so that both
        # branches see track states already aligned to this frame. Must precede
        # tracker.predict(): CMC changes the coordinate frame, predict advances
        # motion within it.
        warp = None
        if self.cmc is not None:
            warp = self.cmc.estimate(image)
            if warp is not None:
                self.cmc.apply(self.tracker.tracks, warp)

        ctx = self._context(warp)
        detect = self.scheduler.should_detect(ctx, image)
        if detect:
            self._last_request = self.frame_index
            raw = self.detector(image)
            if raw is None:
                # No detection result for this frame (e.g. a remote detector's
                # reply was lost or late). Fall back to the tracking branch so
                # Kalman + FELNet carry every target through the gap; the next
                # detection frame stays on the fixed tau schedule.
                self.unavailable_detection_frames += 1
                self.last_branch = "fallback"
                self._track(image, image_size)
            else:
                self.last_branch = "detect"
                self._last_result = self.frame_index
                self._detection_frame(image, list(raw))
        else:
            self.last_branch = "track"
            self._track(image, image_size)
        if self.record_schedule:
            row = ctx.row()
            self.schedule_trace.append({"frame_index": row.pop("frame_index"), "decision": int(detect),
                                        "branch": self.last_branch, **row})
        self.frame_index += 1
        return self._confirmed_outputs() if self._frame_outputs is None else self._frame_outputs

    def _track(self, image: object, image_size: tuple[float, float]) -> None:
        """One tracking frame, in the configured ``tracking_update`` mode."""

        if self.tracking_update == "felnet":
            self._tracking_frame(image, image_size)
            return
        before = {t.track_id: (t.mean, t.covariance) for t in self.tracker.tracks}
        self._tracking_frame(image, image_size)
        if self.tracking_update == "display":
            self._frame_outputs = self._confirmed_outputs()  # FELNet-fused boxes, shown only
        # Keep FELNet's bookkeeping, but put every track's geometry back on the
        # motion model: exactly what the predict step inside the branch made.
        kf = self.tracker.kf
        for track in self.tracker.tracks:
            if track.track_id in before:
                track.mean, track.covariance = kf.predict(*before[track.track_id])

    # -- asynchronous detection -------------------------------------------------

    def _process_frame_async(self, image: object, image_size: tuple[float, float]) -> list[ConfirmedOutput]:
        self._steps += 1
        warp = self.cmc.estimate(image) if self.cmc is not None else None
        # Fold in replies first: this may rewind and replay up to the previous
        # frame, so this frame's warp is applied to the corrected state.
        self._absorb(self.detector.poll())
        if warp is not None:
            self.cmc.apply(self.tracker.tracks, warp)

        ctx = self._context(warp)
        detect = self.scheduler.should_detect(ctx, image) and len(self._pending) < self.max_in_flight
        if detect:
            self._snapshots[self.frame_index] = self._capture()
            self._pending[self.detector.submit(image)] = self.frame_index
            self._request_step[self.frame_index] = self._steps
            self._last_request = self.frame_index
        if self._pending:  # replayable from the oldest pending request on
            self._journal.append(_Event("frame", self.frame_index, image, image_size, warp))
        self.last_branch = "submit" if detect else "track"
        self._track(image, image_size)
        if self.record_schedule:
            row = ctx.row()
            self.schedule_trace.append({"frame_index": row.pop("frame_index"), "decision": int(detect),
                                        "branch": self.last_branch, **row})
        self.frame_index += 1
        return self._confirmed_outputs() if self._frame_outputs is None else self._frame_outputs

    def _capture(self) -> tuple:
        return copy.deepcopy(self.tracker), list(self._last_tracking_conf)

    def _absorb(self, finished) -> None:
        self.last_replayed = 0
        earliest = None
        applied = []
        for key, detections in finished:
            frame = self._pending.pop(key, None)
            if frame is None:
                continue  # not ours, or already given up on
            step = self._request_step.pop(frame, None)
            if detections is None:
                self.unavailable_detection_frames += 1
                continue
            self._results[frame] = list(detections)
            self.async_results += 1
            applied.append(step)
            earliest = frame if earliest is None else min(earliest, frame)
        if earliest is not None:
            self._rewind_and_replay(earliest)
        if self.auto_track_tau:
            self._follow_gap(applied)
        self._prune()

    def _follow_gap(self, applied_steps: list[int | None]) -> None:
        """track_tau='auto': set the tracker's rules from the measured gap.

        The gap is the number of camera frames between consecutive applied
        detections -- what a track's time-since-update reaches before the next
        detection can match it. Rules follow its 90th percentile over the last
        few gaps: IoU gating then admits tracks up to gap + 1 frames stale, and
        confirmation needs gap + 1 present frames. Re-applied after every
        rewind, since a restored snapshot carries the value it was taken with.
        """

        for step in sorted(s for s in applied_steps if s is not None):
            if self._last_applied_step is not None and step > self._last_applied_step:
                self._gaps.append(step - self._last_applied_step)
            self._last_applied_step = step if self._last_applied_step is None else max(self._last_applied_step, step)
        if len(self._gaps) >= AUTO_TRACK_TAU_MIN_GAPS:
            self._auto_tau = max(1, int(np.ceil(np.percentile(self._gaps, 90))))
        value = getattr(self, "_auto_tau", AUTO_TRACK_TAU_START)
        self.tracker.tau = value
        self.tracker.confirm_hits = value + 1

    def _rewind_and_replay(self, start: int) -> None:
        live_index = self.frame_index
        tracker, conf = self._snapshots[start]
        self.tracker = copy.deepcopy(tracker)  # the snapshot may be needed again
        self._last_tracking_conf = list(conf)
        first = next(i for i, e in enumerate(self._journal) if e.kind == "frame" and e.frame_index == start)
        for event in self._journal[first:]:
            if event.kind == "skip":
                self.tracker.predict()
                continue
            self.frame_index = event.frame_index
            if event.frame_index != start:
                # The snapshot already holds the start frame's warp.
                if event.warp is not None:
                    self.cmc.apply(self.tracker.tracks, event.warp)
                if event.frame_index in self._snapshots:  # a later request: re-take it on the corrected state
                    self._snapshots[event.frame_index] = self._capture()
            if event.frame_index in self._results:
                self._detection_frame(event.image, self._results[event.frame_index])
                latest = self._last_result if self._last_result is not None else -1
                self._last_result = max(latest, event.frame_index)
            elif self.replay == "full":
                self._tracking_frame(event.image, event.image_size)
            else:
                self.tracker.predict()
            self.last_replayed += 1
        self.replayed_frames += self.last_replayed
        self.frame_index = live_index

    def _prune(self) -> None:
        if not self._pending:
            self._journal.clear()
            self._snapshots.clear()
            self._results.clear()
            return
        oldest = min(self._pending.values())
        first = next(i for i, e in enumerate(self._journal) if e.kind == "frame" and e.frame_index == oldest)
        del self._journal[:first]
        self._snapshots = {f: v for f, v in self._snapshots.items() if f >= oldest}
        self._results = {f: v for f, v in self._results.items() if f >= oldest}

    # -- branches -----------------------------------------------------------

    def _detection_frame(self, image: object, raw: list[tuple[np.ndarray, float]]) -> None:

        # BYTE: split the detector's output into the strong pool (business as
        # usual) and the weak pool (stage-3 rescue only). Without BYTE the
        # detector is already thresholded and everything is strong.
        low_detections: list[Detection] = []
        # A detector result is (box, conf) or (box, conf, class_id). The class,
        # when present, rides along to the track's class vote and nowhere else.
        if self.use_byte:
            weak = [d for d in raw if float(d[1]) < self.byte_conf_high]
            raw = [d for d in raw if float(d[1]) >= self.byte_conf_high]
            # Weak boxes are matched IoU-only by definition, so they never need
            # an embedding -- no FELNet cost is added by widening the threshold.
            low_detections = [
                Detection(np.asarray(d[0], dtype=np.float64), float(d[1]), None, _detection_class(d))
                for d in weak
            ]

        boxes = [np.asarray(d[0], dtype=np.float64) for d in raw]
        confidences = [float(d[1]) for d in raw]
        classes = [_detection_class(d) for d in raw]

        embeddings: list[np.ndarray | None]
        if boxes and self.tracker.use_appearance:
            localized = self.localizer(image, boxes)
            embeddings = [np.asarray(emb, dtype=np.float64) for emb, _rb, _fc in localized]
        else:
            # Under IoU-only association nothing reads these. appearance_cost_matrix
            # is their sole consumer and _match skips it entirely, so running
            # FELNet here would be one forward pass per detection per detection
            # frame for a value that is stored and never looked at.
            embeddings = [None] * len(boxes)

        detections = [
            Detection(boxes[i], confidences[i], embeddings[i], classes[i]) for i in range(len(boxes))
        ]
        self.tracker.predict()
        self.tracker.update(detections, low_detections)
        # Stamp the detection confidence on each matched track for output.
        for track in self.tracker.tracks:
            if track.time_since_update == 0:
                # Find the detection this track was updated with (nearest box).
                track.last_confidence = self._nearest_detection_confidence(track, detections)

    def _tracking_frame(self, image: object, image_size: tuple[float, float]) -> None:
        self.tracker.predict()

        # Split the live tracks into the base tracking set (matched/created at
        # the last detection frame) and the missed-detection expansion set.
        unmatched_ids = {t.track_id for t in self.tracker.last_unmatched_confirmed}
        base = [t for t in self.tracker.tracks if t.track_id not in unmatched_ids]
        expansion = self.tracker.tracking_expansion_set(image_size)

        to_localize = base + expansion
        if to_localize:
            localized = list(self.localizer(image, [t.bbox_xywh for t in to_localize]))
        else:
            localized = []
        base_results = localized[: len(base)]
        expansion_results = localized[len(base):]

        updated_ids: set[int] = set()
        base_boxes: list[np.ndarray] = []
        self._last_tracking_conf = [float(fc) for _emb, _rb, fc in base_results]

        # Base targets are trusted -- always updated with their localization.
        for track, (emb, refined_box, felnet_conf) in zip(base, base_results):
            refined = np.asarray(refined_box, dtype=np.float64)
            # NSA uses FELNet's anchor confidence here -- the tracking branch's
            # own measure of how much to trust this localization.
            track.update(
                self.tracker.kf, refined, np.asarray(emb, dtype=np.float64),
                float(felnet_conf) if self.nsa_tracking_branch else None,
            )
            track.last_confidence = float(felnet_conf)
            updated_ids.add(track.track_id)
            base_boxes.append(refined)

        # Expansion (recovered) outputs are speculative -> filtered before use.
        exp_outputs = [
            TrackingOutput(track.track_id, np.asarray(rb, dtype=np.float64), float(fc), np.asarray(emb, dtype=np.float64))
            for track, (emb, rb, fc) in zip(expansion, expansion_results)
        ]
        reference = np.array(base_boxes, dtype=np.float64) if base_boxes else np.zeros((0, 4))
        kept = {o.track_id: o for o in filter_tracking_outputs(exp_outputs, reference, self.tracker.c1, self.tracker.i1, self.tracker.i2)}

        expansion_by_id = {t.track_id: t for t in expansion}
        for track_id, output in kept.items():
            track = expansion_by_id[track_id]
            track.update(
                self.tracker.kf, output.bbox_xywh, output.embedding,
                float(output.confidence) if self.nsa_tracking_branch else None,
            )
            track.last_confidence = float(output.confidence)
            updated_ids.add(track_id)

        # Everything not localized/kept this frame counts as a miss.
        for track in self.tracker.tracks:
            if track.track_id not in updated_ids:
                track.mark_missed()
        self.tracker.tracks = [t for t in self.tracker.tracks if not t.is_deleted()]

    # -- helpers ------------------------------------------------------------

    def _context(self, warp: np.ndarray | None) -> FrameContext:
        """Signals for the scheduler, read before either branch changes any state."""

        tracks = self.tracker.tracks
        confirmed = [t for t in tracks if t.is_confirmed()]
        conf = self._last_tracking_conf
        return FrameContext(
            frame_index=self.frame_index,
            frames_since_request=NEVER if self._last_request is None else self.frame_index - self._last_request,
            frames_since_result=NEVER if self._last_result is None else self.frame_index - self._last_result,
            tracks=len(tracks),
            confirmed=len(confirmed),
            missed_confirmed=sum(t.time_since_update > 0 for t in confirmed),
            newly_missed=sum(t.time_since_update == 1 for t in confirmed),
            camera_motion_px=None if warp is None else float(np.hypot(warp[0, 2], warp[1, 2])),
            tracking_conf_min=min(conf) if conf else None,
            tracking_conf_mean=float(np.mean(conf)) if conf else None,
            last_branch=self.last_branch,
        )

    @staticmethod
    def _nearest_detection_confidence(track, detections: list[Detection]) -> float:
        if not detections:
            return 1.0
        track_box = track.bbox_xywh
        best_conf, best_dist = 1.0, float("inf")
        for det in detections:
            dist = float(np.linalg.norm(track_box[:2] - det.bbox_xywh[:2]))
            if dist < best_dist:
                best_dist, best_conf = dist, det.confidence
        return best_conf

    def _confirmed_outputs(self) -> list[ConfirmedOutput]:
        outputs = []
        for track in self.tracker.tracks:
            # Algorithm 1 outputs confirmed tracklets updated at this frame.
            if not (track.is_confirmed() and track.time_since_update == 0):
                continue
            box = track.bbox_xywh
            # The Kalman box can be transiently degenerate for tiny/shrinking
            # targets (a predict-step overshoot in height/aspect that recovers
            # the next frame). Skip such frames rather than emit an invalid box;
            # the track lives on internally.
            if not np.all(np.isfinite(box)) or box[2] <= 0 or box[3] <= 0:
                continue
            outputs.append(
                ConfirmedOutput(
                    track_id=track.track_id,
                    bbox_xywh=box,
                    confidence=float(getattr(track, "last_confidence", 1.0)),
                    class_id=track.class_id,
                )
            )
        return outputs
