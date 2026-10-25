"""When to run the detection branch: the scheduling seam.

Algorithm 1 detects on a fixed schedule, ``t = k * tau``. That is the
``FixedInterval`` policy below, and it is the default -- with it the
pipeline is byte-for-byte what it was before this seam existed.

The seam exists so that *content-driven* policies can be tried without
touching the branch logic: detect when the scene has changed enough that
tracking alone is no longer trusted, and otherwise keep tracking (and, in the
edge/ground deployment, keep the frame off the radio link). See
``docs/framework_adaptive_detection.md`` for the candidate policies, the
literature behind them, and how they are evaluated.

Every policy sees the same ``FrameContext``: cheap signals the tracker
already has at the start of a frame, before either branch runs. A policy may
also look at the image itself (frame differencing, as in Reducto), at its own
cost, which is then charged to the edge like any other computation.

Invariants a policy must respect (they are why the context looks like this):

* ``frame_index`` counts **processed** frames, not camera frames
  (ARCHITECTURE.md invariant 13). Real-time skipped frames are not offered
  to the policy.
* The tracker still uses its nominal ``tau`` for the confirmation rule
  (N = tau + 1 consecutive present frames) and the IoU-stage gating
  (time since update <= tau + 1). A policy whose detection gaps grow well
  past ``tau`` changes how those rules behave; measure it, or adjust them
  together.
* Detecting is a *request*: the detector may still return ``None`` (lost or
  late reply), in which case the frame runs the tracking branch.
  ``frames_since_result`` tells a policy how long it has really been
  without detections, as opposed to ``frames_since_request``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class FrameContext:
    """What the tracker knows at the start of a frame, before either branch."""

    frame_index: int  # processed frames before this one
    frames_since_request: int  # processed frames since the last detection request (large before the first)
    frames_since_result: int  # ... since the last frame that actually got detections
    tracks: int  # live tracks (any state)
    confirmed: int  # confirmed tracks
    missed_confirmed: int  # confirmed tracks not updated on the previous frame (incl. long-lost ones)
    newly_missed: int  # ... of which the previous frame was their first miss
    camera_motion_px: float | None  # translation of this frame's CMC warp; None without CMC / on failure
    tracking_conf_min: float | None  # lowest FELNet anchor confidence among last tracking frame's base targets
    tracking_conf_mean: float | None
    last_branch: str | None  # previous frame: "detect" | "track" | "fallback"

    def row(self) -> dict:
        return asdict(self)


class DetectionScheduler(Protocol):
    """Decides, per processed frame, whether to request detections."""

    name: str

    def should_detect(self, ctx: FrameContext, image: object) -> bool: ...


@dataclass
class FixedInterval:
    """Algorithm 1: detect on frames ``k * tau``. The default policy."""

    tau: int = 3
    name: str = field(default="fixed", init=False)

    def __post_init__(self) -> None:
        if self.tau < 1:
            raise ValueError("tau must be at least 1")

    def should_detect(self, ctx: FrameContext, image: object) -> bool:
        return ctx.frame_index % self.tau == 0


NEVER = 10**9  # frames_since_* before the first detection


SCHEDULE_FIELDS = ["frame_index", "decision", "branch", *[f for f in FrameContext.__dataclass_fields__ if f != "frame_index"]]


def write_schedule_trace(path, rows: list[dict]) -> None:
    """One CSV row per processed frame (``JMDSTTracker.schedule_trace``)."""

    import csv
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SCHEDULE_FIELDS)
        writer.writeheader()
        writer.writerows({k: ("" if v is None else v) for k, v in row.items()} for row in rows)
