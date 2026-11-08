"""Asynchronous detectors for ``JMDSTTracker(async_detection=True)``.

``FrameDelayedDetector`` is the offline stand-in for a remote detector: it
runs an ordinary synchronous detector at submission, but hands each result
back a fixed number of processed frames later. Latency is then measured in
frames, not seconds, so offline runs are deterministic: the same frames
always see the same replies. That makes the asynchronous replay testable
exactly, on real data, without a network or a clock. The networked version
is ``jmdst.net.RemoteDetector.submit`` / ``poll``.

Timing: ``JMDSTTracker`` polls once at the start of every processed frame,
then possibly submits. A request submitted at frame t with ``latency_frames``
= L is returned by the poll at frame t + 1 + L, so L = 0 means "ready by the
next frame".
"""

from __future__ import annotations

from collections import deque
from typing import Callable, Sequence

import numpy as np

Detections = Sequence[tuple[np.ndarray, float]]


class FrameDelayedDetector:
    """Wrap ``detector(image)``; return its results ``latency_frames`` frames late.

    ``lose``: optional predicate on the request number (0, 1, 2, ...); a request
    it selects comes back as ``None`` (lost) at its due time.
    """

    def __init__(self, detector: Callable[[object], Detections], latency_frames: int,
                 lose: Callable[[int], bool] | None = None) -> None:
        if latency_frames < 0:
            raise ValueError("latency_frames must be >= 0")
        self.detector = detector
        self.latency_frames = latency_frames
        self.lose = lose
        self._polls = 0
        self._submitted = 0
        self._queue: deque[tuple[int, int, Detections | None]] = deque()  # (due poll, key, result)

    def submit(self, image) -> int:
        key = self._submitted
        self._submitted += 1
        result = None if (self.lose is not None and self.lose(key)) else list(self.detector(image))
        self._queue.append((self._polls + 1 + self.latency_frames, key, result))
        return key

    def poll(self) -> list[tuple[int, Detections | None]]:
        self._polls += 1
        out = []
        while self._queue and self._queue[0][0] <= self._polls:
            _due, key, result = self._queue.popleft()
            out.append((key, result))
        return out
