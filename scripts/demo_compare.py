"""Side-by-side demo: the base tracking-frame mode against ours, on one clip.

Two trackers run on the same video with the same detector, the same matching
and the same settings. Exactly one thing differs: what a tracking frame does
with FELNet's box.

    left   --tracking-update felnet    FELNet's box is fused into the motion
                                       state (the base framework)
    right  --tracking-update predict   the Kalman prediction is shown and kept
                                       (our final system)

Each panel counts the track identities it has shown so far. A demo clip has no
ground truth, so this count is the visible stand-in for identity switches:
when a tracker loses a vehicle and picks it up again under a new number, its
count rises although no new vehicle arrived. Both panels see the same
vehicles, so the side with the higher count has re-numbered more of them.

The detector runs once per frame and both trackers use the same result, so
any difference on screen comes from the tracking frames alone.

Like scripts/demo.py this is presentation code: it drives the library through
its normal API and cannot affect measured results.

Usage (live window; keys: space pause, n step, s slow, q quit):
    python scripts/demo_compare.py --source demo_package/clips/uavdt_M0101.mp4 --show

Usage (write the comparison as a video):
    python scripts/demo_compare.py --source demo_package/clips/uavdt_M0101.mp4 --output outputs/demo/compare.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.demo import (
    DEFAULT_FELNET, DEFAULT_IMGSZ, DEFAULT_YOLO, HUD_AMBER, HUD_GREY, HUD_WHITE, KEY_HELP,
    IdentityCounter, Playback, TrailBook, branch_text, draw_outputs, open_source,
)

MODE_TITLES = {
    "felnet": "BASE: FELNet box fused into the track",
    "display": "FELNet box shown, prediction kept",
    "predict": "OURS: Kalman prediction kept",
}
BAR_H = 64  # title strip above each panel, in canvas pixels
GAP = 8  # between the two panels


class SharedDetector:
    """Run the detector once per frame and hand the same result to every tracker.

    Both trackers detect on the same frames. Calling YOLO twice would cost
    time for no reason, and sharing one result makes it certain that the two
    panels were given identical detections.
    """

    def __init__(self, detector) -> None:
        self.detector = detector
        self.calls = 0
        self._frame: int | None = None
        self._result = None

    def begin_frame(self, index: int) -> None:
        if index != self._frame:
            self._frame, self._result = index, None

    def __call__(self, image):
        if self._result is None:
            self._result = self.detector(image)
            self.calls += 1
        # A fresh list of fresh arrays per caller: a tracker must never be able
        # to change what the other one receives.
        return [(np.array(box, dtype=np.float64), float(conf)) for box, conf in self._result]


class SharedMotion:
    """Estimate camera motion once per frame for every tracker.

    The estimate depends only on the previous and current image, which are the
    same for both trackers, so one ECC alignment per frame serves both.
    Applying the warp is stateless and is done per tracker.
    """

    def __init__(self, compensator) -> None:
        self.compensator = compensator
        self.estimates = 0
        self._frame: int | None = None
        self._done = False
        self._warp = None

    def begin_frame(self, index: int) -> None:
        if index != self._frame:
            self._frame, self._done, self._warp = index, False, None

    def estimate(self, image):
        if not self._done:
            self._warp = self.compensator.estimate(image)
            self._done = True
            self.estimates += 1
        return None if self._warp is None else self._warp.copy()

    def apply(self, tracks, warp) -> None:
        self.compensator.apply(tracks, warp)


def fit_width(frame_w: int, frame_h: int, panel_w: int) -> tuple[int, int]:
    """Panel size for a frame scaled to ``panel_w`` wide (never enlarged)."""

    width = min(panel_w, frame_w)
    return width, max(1, round(frame_h * width / frame_w))


def compose(panels: list[np.ndarray], titles: list[str], stats: list[str], footer: str,
            highlight: list[bool] | None = None) -> np.ndarray:
    """Join equally sized BGR panels left to right, each under a title strip, above one footer line."""

    height, width = panels[0].shape[:2]
    total_w = width * len(panels) + GAP * (len(panels) - 1)
    canvas = np.zeros((BAR_H + height + 34, total_w, 3), dtype=np.uint8)
    canvas[:] = (40, 36, 27)  # dark slate, BGR
    for i, panel in enumerate(panels):
        x = i * (width + GAP)
        canvas[BAR_H:BAR_H + height, x:x + width] = panel
        title_colour = HUD_AMBER if highlight and highlight[i] else HUD_WHITE
        cv2.putText(canvas, titles[i], (x + 10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, title_colour, 2, cv2.LINE_AA)
        cv2.putText(canvas, stats[i], (x + 10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, HUD_WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, footer, (10, BAR_H + height + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, HUD_GREY, 1, cv2.LINE_AA)
    return canvas


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Video file, image directory, or unified sequence directory.")
    parser.add_argument("--output", default=None, help="Comparison .mp4 to write. Omit with --show for display only.")
    parser.add_argument("--show", action="store_true", help="Display a live window.")
    parser.add_argument("--left", default="felnet", choices=sorted(MODE_TITLES), help="Tracking-frame mode of the left panel.")
    parser.add_argument("--right", default="predict", choices=sorted(MODE_TITLES), help="Tracking-frame mode of the right panel.")
    parser.add_argument("--yolo", default=DEFAULT_YOLO)
    parser.add_argument("--felnet", default=DEFAULT_FELNET)
    parser.add_argument("--tau", type=int, default=3)
    parser.add_argument("--conf", type=float, default=0.55)
    parser.add_argument("--byte-low-conf", type=float, default=0.1)
    parser.add_argument("--iou", type=float, default=0.2)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--fps", type=float, default=30.0, help="Frame rate for image-sequence sources.")
    parser.add_argument("--panel-width", type=int, default=900, help="Width of each panel in pixels.")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed of the window (1 = real time, 0 = unpaced).")
    parser.add_argument("--trail", type=int, default=20, help="Trail length in frames (0 = off).")
    return parser


def build_trackers(args, modes: list[str]):
    """One shared detector, camera-motion estimate and FELNet; one tracker per mode."""

    import torch
    from ultralytics import YOLO

    from jmdst.pipeline.jmdst import JMDSTTracker
    from jmdst.pipeline.models import FELNetLocalizer, YoloDetector, load_felnet
    from jmdst.tracking import CameraMotionCompensator

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    shared = SharedDetector(YoloDetector(
        YOLO(str(args.yolo)), conf=min(args.byte_low_conf, args.conf), iou=args.iou, imgsz=args.imgsz, device=device,
    ))
    localizer = FELNetLocalizer(load_felnet(args.felnet, device=device), device=device)
    motion = SharedMotion(CameraMotionCompensator())
    trackers = [
        JMDSTTracker(
            shared, localizer, tau=args.tau, use_appearance=False, use_nsa=True, cmc=motion,
            use_byte=True, byte_conf_high=args.conf, tracking_update=mode,
        )
        for mode in modes
    ]
    return shared, motion, localizer, trackers


def main() -> None:
    args = build_parser().parse_args()
    if not args.output and not args.show:
        raise SystemExit("Nothing to do: pass --output <file.mp4>, --show, or both.")
    for label, path in (("YOLO weights", args.yolo), ("FELNet checkpoint", args.felnet)):
        if not Path(path).exists():
            raise SystemExit(f"{label} not found: {path}\nCheckpoints live under outputs/ and are gitignored.")

    frames, src_fps, total = open_source(Path(args.source), args.max_frames, args.fps)
    modes = [args.left, args.right]
    shared, motion, localizer, trackers = build_trackers(args, modes)
    trails = [TrailBook(args.trail) for _ in modes]
    counters = [IdentityCounter() for _ in modes]
    playback = Playback(src_fps, args.speed)
    writer = None
    index = 0
    started = time.perf_counter()

    try:
        for frame_bgr in frames:
            height, width = frame_bgr.shape[:2]
            image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            if index == 0:
                print("warming up...", flush=True)
                probe = [np.array([0.0, 0.0, 64.0, 64.0], dtype=np.float64)]
                for _ in range(3):
                    shared.detector(image)
                    localizer(image, probe)
                started = time.perf_counter()

            shared.begin_frame(index)
            motion.begin_frame(index)
            panel_w, panel_h = fit_width(width, height, args.panel_width)
            panels, stats = [], []
            for k, tracker in enumerate(trackers):
                outputs = tracker.process_frame(image, (width, height))
                view = frame_bgr.copy()
                trails[k].update(outputs)
                trails[k].draw(view, outputs)
                draw_outputs(view, outputs)
                counters[k].update(outputs)
                if (panel_w, panel_h) != (width, height):
                    view = cv2.resize(view, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
                panels.append(view)
                stats.append(f"vehicles now: {len(outputs)}    identities so far: {counters[k].count}")

            extra = counters[0].count - counters[1].count
            footer = (
                f"frame {index}" + (f" / {total}" if total else "")
                + f"   |   {branch_text(trackers[1].last_branch, modes[1])}"
                + f"   |   same detections on both sides; left has shown {extra:+d} identities vs right"
                + (f"   |   {KEY_HELP}" if args.show else "")
            )
            canvas = compose(panels, [MODE_TITLES[m] for m in modes], stats, footer,
                             highlight=[m == "predict" for m in modes])

            if args.output:
                if writer is None:
                    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), src_fps,
                                             (canvas.shape[1], canvas.shape[0]))
                    if not writer.isOpened():
                        raise SystemExit(f"Could not open video writer for {args.output}")
                writer.write(canvas)
            if args.show:
                if index == 0:
                    # Resizable, so the two panels can be maximised on a projector.
                    cv2.namedWindow("Base vs ours", cv2.WINDOW_NORMAL)
                    cv2.resizeWindow("Base vs ours", canvas.shape[1], canvas.shape[0])
                cv2.imshow("Base vs ours", canvas)
                if not playback.wait():
                    break
            index += 1
    finally:
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    wall = time.perf_counter() - started
    print(f"\nProcessed {index} frames in {wall:.1f}s ({index / wall:.1f} FPS for both trackers together).")
    print(f"  detector calls: {shared.calls} (one per detection frame, shared by both trackers)")
    for mode, counter in zip(modes, counters):
        print(f"  {mode:8s} identities shown: {counter.count}")
    if args.output:
        print(f"  wrote {args.output}")


if __name__ == "__main__":
    main()
