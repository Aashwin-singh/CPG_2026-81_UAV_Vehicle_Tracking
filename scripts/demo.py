"""Run JMDST on a video (or image sequence) and render tracked boxes.

This is the demo/presentation entry point. Unlike ``run_jmdst.py``, which is a
batch evaluation script coupled to the unified dataset layout and emits
MOT-format text, this reads ordinary video and produces something watchable.

Kept out of ``jmdst/`` deliberately: rendering is presentation, not pipeline.
It drives the library through its normal API (``build_jmdst`` +
``process_frame``), so nothing here can affect measured results.

Sources (auto-detected):
  * a video file            -- demo.py --source clip.mp4
  * a directory of frames   -- demo.py --source frames/
  * a unified sequence dir  -- demo.py --source data/unified/uavdt/test/M0101

Usage (write an annotated video):
    python scripts/demo.py --source clip.mp4 --output out.mp4

Usage (live window, press q to quit):
    python scripts/demo.py --source data/unified/uavdt/test/M0101 --show

Keys in the live window: space = pause / resume, n = next frame (steps while
paused), s = slow motion on / off, q or Esc = quit. The window plays at the
video's own frame rate (--speed 1); inference itself is about twice as fast,
and the panel reports that speed. A short line behind each vehicle
(--trail) shows that its identity is kept. For the two-panel comparison of
the base tracking-frame mode against ours, see scripts/demo_compare.py.

Defaults match the final, frozen system (capstone report, Table of settings;
docs/HANDOVER.md section 5.1): YOLOv11m trained on the official training data
at input 960 (official_m_lowlr_960), FELNet official_full_run, IoU-only
association, NSA at detection frames, ECC camera-motion compensation, BYTE
two-stage matching (weak band 0.1), Kalman prediction on tracking frames
(--tracking-update predict), conf 0.55, tau 3. Each box is labelled with its
identity and its class (car, van, truck, bus); --no-class hides the class.

Note on the first frames: a tracklet is only output once confirmed, which
needs N = tau + 1 = 4 consecutive present frames. Expect no boxes for the
first few frames of any clip. That is the paper's rule, not a bug.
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

from jmdst.pipeline.models import build_jmdst
from jmdst.tracking import CameraMotionCompensator

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

# The final system (official splits), shipped in models/: the detector is
# outputs/yolo_runs/official_m_lowlr_960/weights/best.pt and FELNet is
# outputs/felnet_runs/official_full_run/best.pt of the training runs.
DEFAULT_YOLO = "models/detector_yolo11m_960.pt"
DEFAULT_FELNET = "models/felnet.pt"
DEFAULT_IMGSZ = 960
CLASS_NAMES = ("car", "van", "truck", "bus")


# ---------------------------------------------------------------- frame sources


def _frames_from_video(path: Path, max_frames: int | None):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise SystemExit(f"Could not open video: {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or None

    def generator():
        count = 0
        while max_frames is None or count < max_frames:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            yield frame_bgr
            count += 1
        capture.release()

    return generator(), fps, (min(total, max_frames) if total and max_frames else total)


def _frames_from_paths(paths: list[Path], max_frames: int | None, fps: float):
    paths = paths if max_frames is None else paths[:max_frames]

    def generator():
        for p in paths:
            frame_bgr = cv2.imread(str(p))
            if frame_bgr is None:
                raise SystemExit(f"Could not read image: {p}")
            yield frame_bgr

    return generator(), fps, len(paths)


def open_source(source: Path, max_frames: int | None, fps: float):
    """Return (frame_generator_bgr, fps, total_frames_or_None)."""

    if source.is_file():
        if source.suffix.lower() in VIDEO_SUFFIXES:
            return _frames_from_video(source, max_frames)
        raise SystemExit(f"Unsupported file type: {source.suffix}")

    if not source.is_dir():
        raise SystemExit(f"Source not found: {source}")

    # A unified sequence directory: use its annotation order, which is
    # authoritative, rather than trusting filename sorting.
    if (source / "seqinfo.json").exists():
        from jmdst.data.io import read_sequence, resolve_image_path

        _info, records = read_sequence(source)
        paths = [Path(resolve_image_path(source, r.image_path)) for r in records]
        return _frames_from_paths(paths, max_frames, fps)

    paths = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise SystemExit(f"No images found in {source}")
    return _frames_from_paths(paths, max_frames, fps)


# ------------------------------------------------------------------- rendering


def track_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic, well-separated BGR colour per track id."""

    hue = (int(track_id) * 47) % 180  # 47 is coprime with 180 -> spreads hues
    hsv = np.uint8([[[hue, 220, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return int(b), int(g), int(r)


def box_label(out, show_class: bool = True) -> str:
    """Text above a box: the identity, and the class when the track has one."""

    class_id = getattr(out, "class_id", None)
    if show_class and class_id is not None and 0 <= int(class_id) < len(CLASS_NAMES):
        return f"{out.track_id} {CLASS_NAMES[int(class_id)]}"
    return f"{out.track_id}"


def draw_outputs(frame_bgr: np.ndarray, outputs, thickness: int = 2, show_class: bool = True) -> None:
    for out in outputs:
        x, y, w, h = (float(v) for v in out.bbox_xywh)
        x1, y1, x2, y2 = int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))
        colour = track_color(out.track_id)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), colour, thickness)

        label = box_label(out, show_class)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        # Keep the label inside the frame when the box touches the top edge.
        top = max(y1, th + 4)
        cv2.rectangle(frame_bgr, (x1, top - th - 4), (x1 + tw + 4, top), colour, -1)
        cv2.putText(frame_bgr, label, (x1 + 2, top - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def warm_up(tracker, frame_bgr: np.ndarray, rounds: int = 3) -> float:
    """Pre-pay the CUDA cold start before the audience is watching.

    The first inference on a fresh CUDA context measures ~2.2 s against a ~19 ms
    steady state (116x). Left unwarmed, a live demo freezes on frame 0 for two
    seconds, which looks like a crash.

    Exercises the detector and localizer directly rather than
    ``process_frame``, so tracker state (tracks, frame_index, CMC's previous
    frame) is untouched and the demo still starts from a clean slate.
    """

    image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    probe = [np.array([0.0, 0.0, 64.0, 64.0], dtype=np.float64)]
    started = time.perf_counter()
    for _ in range(rounds):
        tracker.detector(image)
        tracker.localizer(image, probe)
    return time.perf_counter() - started


HUD_WHITE = (255, 255, 255)
HUD_AMBER = (0, 170, 235)  # BGR; marks a detection frame
HUD_GREY = (190, 190, 190)


def draw_hud(frame_bgr: np.ndarray, lines: list[str], colors: list[tuple[int, int, int]] | None = None,
             width: int = 330) -> None:
    """Semi-transparent text panel in the top-left corner; one colour per line if given."""

    pad, line_h = 8, 22
    box_h = pad * 2 + line_h * len(lines)
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (width, box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame_bgr, 0.45, 0, frame_bgr)
    for i, text in enumerate(lines):
        colour = colors[i] if colors and i < len(colors) else HUD_WHITE
        cv2.putText(frame_bgr, text, (pad, pad + line_h * (i + 1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)


def branch_text(last_branch: str | None, tracking_update: str = "predict", appearance: bool = False) -> str:
    """What the tracker did on this frame, in words that match the configuration.

    ``last_branch`` is ``JMDSTTracker.last_branch``: "detect", "track", or
    "fallback" (a detection was due but no result came, so the frame was
    tracked). The wording follows the options, so the panel never claims a
    component ran that did not: FELNet only runs on a detection frame when
    appearance matching is on, and its box only reaches the track when
    ``tracking_update`` is ``felnet``.
    """

    if last_branch == "detect":
        return "DETECT: YOLO + appearance match" if appearance else "DETECT: YOLO + overlap match"
    geometry = {
        "predict": "Kalman prediction",
        "display": "FELNet box shown",
        "felnet": "FELNet box fused",
    }.get(tracking_update, tracking_update)
    prefix = "TRACK (no reply)" if last_branch == "fallback" else "TRACK"
    return f"{prefix}: {geometry}"


class TrailBook:
    """Recent box centres per track, drawn as a fading line behind each vehicle.

    A trail makes identity visible: one unbroken line in one colour is one
    track. Points are image coordinates, so on a moving camera the trail bends
    with the camera; it is kept short for that reason.
    """

    def __init__(self, length: int = 20, forget_after: int = 15) -> None:
        self.length = max(0, int(length))
        self.forget_after = forget_after
        self._points: dict[int, list[tuple[int, int]]] = {}
        self._unseen: dict[int, int] = {}

    def update(self, outputs) -> None:
        if self.length == 0:
            return
        seen = set()
        for out in outputs:
            x, y, w, h = (float(v) for v in out.bbox_xywh)
            points = self._points.setdefault(int(out.track_id), [])
            points.append((int(round(x + w / 2)), int(round(y + h / 2))))
            del points[:-self.length]
            seen.add(int(out.track_id))
        for track_id in list(self._points):
            self._unseen[track_id] = 0 if track_id in seen else self._unseen.get(track_id, 0) + 1
            if self._unseen[track_id] > self.forget_after:
                del self._points[track_id], self._unseen[track_id]

    def points(self, track_id: int) -> list[tuple[int, int]]:
        return list(self._points.get(int(track_id), []))

    def draw(self, frame_bgr: np.ndarray, outputs) -> None:
        """Draw the trail of every track that is shown on this frame."""

        for out in outputs:
            points = self._points.get(int(out.track_id), [])
            colour = track_color(out.track_id)
            for a, b in zip(points, points[1:]):
                cv2.line(frame_bgr, a, b, colour, 2, cv2.LINE_AA)


class IdentityCounter:
    """How many different track identities have been shown so far.

    With no ground truth on a demo clip this is the visible proxy for identity
    switches: when a tracker loses a vehicle and picks it up again under a new
    number, this count goes up although no new vehicle arrived.
    """

    def __init__(self) -> None:
        self._seen: set[int] = set()

    def update(self, outputs) -> int:
        self._seen.update(int(out.track_id) for out in outputs)
        return len(self._seen)

    @property
    def count(self) -> int:
        return len(self._seen)


KEY_QUIT, KEY_ESC, KEY_SPACE, KEY_STEP, KEY_SLOW = ord("q"), 27, 32, ord("n"), ord("s")
KEY_HELP = "space pause | n step | s slow | q quit"


class Playback:
    """Pace a live window at the video's own speed, with pause / step / slow keys.

    Inference is faster than the footage (55-66 FPS against 30), so an unpaced
    window plays a clip at about twice real speed. ``speed`` 1.0 shows it at
    the source frame rate, 0 as fast as the machine allows.
    """

    def __init__(self, fps: float, speed: float = 1.0, slow_factor: float = 0.25) -> None:
        self.fps = fps if fps and fps > 0 else 30.0
        self.speed = speed
        self.slow_factor = slow_factor
        self.paused = False
        self.slow = False
        self.quit = False
        self._step = False
        self._last: float | None = None

    @property
    def interval(self) -> float:
        """Seconds each frame should stay on screen."""

        if self.speed <= 0:
            return 0.0
        return 1.0 / (self.fps * self.speed * (self.slow_factor if self.slow else 1.0))

    def on_key(self, key: int) -> None:
        if key in (KEY_QUIT, KEY_ESC):
            self.quit = True
        elif key == KEY_SPACE:
            self.paused = not self.paused
        elif key == KEY_STEP:
            self.paused, self._step = True, True
        elif key == KEY_SLOW:
            self.slow = not self.slow

    def wait(self, wait_key=None, clock=time.perf_counter) -> bool:
        """Hold the frame until the next one is due. False means quit."""

        wait_key = wait_key or cv2.waitKey
        deadline = (clock() if self._last is None else self._last) + self.interval
        while True:
            remaining = deadline - clock()
            self.on_key(wait_key(max(1, int(remaining * 1000)) if not self.paused else 30) & 0xFF)
            if self.quit:
                return False
            if self.paused:
                if self._step:
                    self._step = False
                    break
                continue
            if clock() >= deadline:
                break
        self._last = clock()
        return True


# ------------------------------------------------------------------------ main


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", required=True, help="Video file, image directory, or unified sequence directory.")
    parser.add_argument("--output", default=None, help="Annotated .mp4 to write. Omit with --show for display only.")
    parser.add_argument("--show", action="store_true", help="Display a live window (press q to quit).")
    parser.add_argument("--yolo", default=DEFAULT_YOLO)
    parser.add_argument("--felnet", default=DEFAULT_FELNET)
    parser.add_argument("--tau", type=int, default=3)
    parser.add_argument("--conf", type=float, default=0.55)
    parser.add_argument("--iou", type=float, default=0.2)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--fps", type=float, default=30.0, help="Output frame rate for image-sequence sources.")
    parser.add_argument("--appearance", action="store_true", help="Use FELNet appearance matching (default is IoU-only, which measures better).")
    parser.add_argument("--no-nsa", action="store_true", help="Disable the NSA Kalman filter (on by default).")
    parser.add_argument("--no-cmc", action="store_true", help="Disable camera-motion compensation (on by default).")
    parser.add_argument("--no-byte", action="store_true", help="Disable BYTE two-stage matching (on by default).")
    parser.add_argument("--byte-low-conf", type=float, default=0.1, help="Lower bound of BYTE's weak detection band.")
    parser.add_argument("--tracking-update", default="predict", choices=["felnet", "display", "predict"],
                        help="Tracking frames: predict (default) shows the Kalman prediction; felnet fuses FELNet's box.")
    parser.add_argument("--no-hud", action="store_true", help="Hide the status box in the top-left corner.")
    parser.add_argument("--no-class", action="store_true", help="Label boxes with the identity only, not the class.")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="Playback speed of the --show window: 1 = the video's own frame rate (default), "
                             "0 = as fast as the machine allows. Does not affect --output or the FPS report.")
    parser.add_argument("--trail", type=int, default=20,
                        help="Length, in frames, of the line drawn behind each vehicle (0 = off).")
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help=(
            "Dummy inference rounds before frame 0, to pre-pay the CUDA cold start "
            "(~2.2s vs ~19ms steady state). Set 0 to disable."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not args.output and not args.show:
        raise SystemExit("Nothing to do: pass --output <file.mp4>, --show, or both.")

    for label, path in (("YOLO weights", args.yolo), ("FELNet checkpoint", args.felnet)):
        if not Path(path).exists():
            raise SystemExit(
                f"{label} not found: {path}\n"
                "Checkpoints live under outputs/ and are gitignored -- copy them in or retrain."
            )

    source = Path(args.source)
    frames, src_fps, total = open_source(source, args.max_frames, args.fps)

    tracker = build_jmdst(
        yolo_weights=args.yolo,
        felnet_checkpoint=args.felnet,
        tau=args.tau,
        device=args.device,
        # With BYTE the detector must also return the weak band; the tracker splits it at --conf.
        conf=args.conf if args.no_byte else min(args.byte_low_conf, args.conf),
        iou=args.iou,
        imgsz=args.imgsz,
        with_class=not args.no_class,
        use_appearance=args.appearance,
        use_nsa=not args.no_nsa,
        cmc=None if args.no_cmc else CameraMotionCompensator(),
        use_byte=not args.no_byte,
        byte_conf_high=args.conf,
        tracking_update=args.tracking_update,
    )

    writer = None
    inference_seconds = 0.0
    started = time.perf_counter()
    index = 0
    trails = TrailBook(args.trail)
    identities = IdentityCounter()
    playback = Playback(src_fps, args.speed)

    try:
        for frame_bgr in frames:
            height, width = frame_bgr.shape[:2]

            if index == 0 and args.warmup > 0:
                print(f"warming up ({args.warmup} rounds)...", flush=True)
                elapsed = warm_up(tracker, frame_bgr, args.warmup)
                print(f"  ready in {elapsed:.1f}s", flush=True)
                started = time.perf_counter()  # exclude warmup from the FPS report

            image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

            t0 = time.perf_counter()
            outputs = tracker.process_frame(image, (width, height))
            inference_seconds += time.perf_counter() - t0

            trails.update(outputs)
            trails.draw(frame_bgr, outputs)
            draw_outputs(frame_bgr, outputs, show_class=not args.no_class)
            identities.update(outputs)
            if not args.no_hud:
                inference_fps = (index + 1) / inference_seconds if inference_seconds else 0.0
                detected = tracker.last_branch == "detect"
                lines = [
                    f"frame {index}" + (f" / {total}" if total else ""),
                    # The dual-branch schedule is the core idea, so make it
                    # visible: the detector runs only on every tau-th frame.
                    branch_text(tracker.last_branch, args.tracking_update, args.appearance),
                    f"vehicles: {len(outputs)}   identities so far: {identities.count}",
                    f"{inference_fps:.1f} FPS (inference)",
                ]
                colors = [HUD_WHITE, HUD_AMBER if detected else HUD_WHITE, HUD_WHITE, HUD_WHITE]
                if args.show:
                    lines.append(KEY_HELP + ("   [SLOW]" if playback.slow else ""))
                    colors.append(HUD_GREY)
                draw_hud(frame_bgr, lines, colors, width=400)

            if args.output:
                if writer is None:
                    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(
                        args.output, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (width, height)
                    )
                    if not writer.isOpened():
                        raise SystemExit(f"Could not open video writer for {args.output}")
                writer.write(frame_bgr)

            if args.show:
                cv2.imshow("UAV vehicle tracking", frame_bgr)
                if not playback.wait():
                    break

            index += 1
            if index % 50 == 0:
                print(f"  {index} frames...", flush=True)
    finally:
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    wall = time.perf_counter() - started
    print(f"\nProcessed {index} frames in {wall:.1f}s wall.")
    if inference_seconds:
        print(f"  inference: {index / inference_seconds:.1f} FPS "
              f"(end-to-end incl. decode/draw/encode: {index / wall:.1f} FPS)")
    if args.output:
        print(f"  wrote {args.output}")


if __name__ == "__main__":
    main()
