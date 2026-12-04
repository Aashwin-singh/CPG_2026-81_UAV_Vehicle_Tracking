"""Deployment demo: show what error correction and asynchronous detection do, live.

Runs the split system (UAV + link emulator + ground station, three real
processes exchanging UDP) on one demo clip under four link conditions and
prints one comparison table:

    1. 2% packet loss, no protection        most detection frames are lost
    2. 2% packet loss, 10% FEC              the same link, frames rebuilt
    3. 100 ms delay each way, waiting       every reply misses its deadline
    4. 100 ms delay each way, asynchronous  the UAV keeps tracking and catches up

A demo clip has no ground truth, so no accuracy is printed. What the audience
sees is what drives accuracy in RESULTS_SUMMARY.md sections 6c-6e: how many
detection replies reached the UAV in time, and how many camera frames the UAV
managed to process.

The ground station is started once and serves all four runs; the link emulator
and the UAV are restarted for each condition. Each run plays the whole clip
in real time (13 s for the default clip), so the comparison takes about two
minutes. The clip is not shortened: edge_node.py's real-time mode cannot cut
a video short (its camera always plays the whole file).

Usage (one line in cmd.exe):
    python scripts/demo_deployment.py

Only the loss pair, or only the delay pair (about one minute each):
    python scripts/demo_deployment.py --only fec
    python scripts/demo_deployment.py --only async

Like scripts/demo.py this is presentation code: it starts the same node
scripts the sweeps use and reads the files they write.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SCRIPTS = PROJECT_ROOT / "scripts"
# The final system, as in scripts/demo.py. The deployment tables of the report
# were measured with the first-phase networks; this demo shows the same
# mechanisms with the final ones.
DEFAULT_YOLO = "models/detector_yolo11m_960.pt"
DEFAULT_FELNET = "models/felnet.pt"
DEFAULT_IMGSZ = 960
DEFAULT_CLIP = "demo_package/clips/uavdt_M0101.mp4"

# The final tracker configuration (docs/HANDOVER.md section 5.1), in real time.
TRACKER_ARGS = [
    "--conf", "0.55", "--no-appearance", "--nsa", "--cmc", "--byte", "--byte-low-conf", "0.1",
    "--tracking-update", "predict", "--imgsz", str(DEFAULT_IMGSZ), "--realtime",
]
ASYNC_ARGS = ["--async", "--tau", "1", "--replay", "coast", "--track-tau", "auto"]


@dataclass(frozen=True)
class Scenario:
    key: str
    group: str  # "fec" or "async"
    label: str
    e2g: str  # edge -> ground link, netem syntax
    g2e: str  # ground -> edge link
    edge_args: list[str] = field(default_factory=list)


SCENARIOS = [
    Scenario("loss_plain", "fec", "2% packet loss, no protection",
             "delay 10ms 2ms rate 50mbit loss 2% seed 1", "delay 10ms 2ms loss 2% seed 2",
             ["--deadline-ms", "150"]),
    Scenario("loss_fec", "fec", "2% packet loss, 10% error correction",
             "delay 10ms 2ms rate 50mbit loss 2% seed 1", "delay 10ms 2ms loss 2% seed 2",
             ["--deadline-ms", "150", "--fec", "0.1"]),
    Scenario("delay_wait", "async", "100 ms delay each way, UAV waits",
             "delay 100ms rate 50mbit seed 1", "delay 100ms seed 2",
             ["--deadline-ms", "150"]),
    Scenario("delay_async", "async", "100 ms delay each way, asynchronous",
             "delay 100ms rate 50mbit seed 1", "delay 100ms seed 2",
             ["--deadline-ms", "400", *ASYNC_ARGS]),
]


def summarise(label: str, timing: dict) -> dict:
    """The few numbers the audience needs, from one run's timing.json."""

    outcomes = timing.get("outcomes") or {}
    sent = int(timing.get("detection_frames") or 0)
    ok = int(outcomes.get("ok", 0))
    frames = int(timing.get("frames") or 0)
    processed = int(timing.get("processed", frames))
    latency = (timing.get("latency_ms") or {}).get("p50")
    return {
        "label": label,
        "sent": sent,
        "ok": ok,
        "lost": int(outcomes.get("lost", 0)),
        "late": int(outcomes.get("late", 0)),
        "on_time_pct": 100.0 * ok / sent if sent else 0.0,
        "frames": frames,
        "processed": processed,
        "processed_pct": 100.0 * processed / frames if frames else 0.0,
        "latency_p50_ms": latency,
    }


def format_table(rows: list[dict]) -> str:
    head = f"{'Link condition':40s} {'sent':>5s} {'on time':>12s} {'lost':>5s} {'late':>5s} {'camera frames processed':>24s}"
    lines = [head, "-" * len(head)]
    for r in rows:
        on_time = f"{r['ok']} ({r['on_time_pct']:.0f}%)"
        processed = f"{r['processed']}/{r['frames']} ({r['processed_pct']:.0f}%)"
        lines.append(f"{r['label']:40s} {r['sent']:5d} {on_time:>12s} {r['lost']:5d} {r['late']:5d} {processed:>24s}")
    return "\n".join(lines)


def find_timing(run_dir: Path) -> dict:
    """The edge writes timing.json under <output-root>/clip/<clip name>/."""

    found = sorted(run_dir.rglob("timing.json"))
    if not found:
        raise FileNotFoundError(f"no timing.json under {run_dir}: the edge did not finish")
    return json.loads(found[-1].read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=DEFAULT_CLIP, help="Demo clip to run.")
    parser.add_argument("--yolo", default=DEFAULT_YOLO)
    parser.add_argument("--felnet", default=DEFAULT_FELNET)
    parser.add_argument("--only", default="all", choices=["all", "fec", "async"],
                        help="Run only the packet-loss pair or only the delay pair.")
    parser.add_argument("--cpu-edge", action="store_true",
                        help="Run the UAV on 4 efficiency cores without a GPU (--device cpu --edge-cpus 16-19).")
    parser.add_argument("--output-root", default="outputs/sim/demo_deployment")
    parser.add_argument("--port-base", type=int, default=47000, help="Link listens on base, ground on base+1.")
    parser.add_argument("--quiet", action="store_true", help="Do not echo the UAV's live status lines.")
    return parser


def main(argv: list[str] | None = None) -> int:
    from scripts.run_sim import Child

    args = build_parser().parse_args(argv)
    for label, path in (("YOLO weights", args.yolo), ("FELNet checkpoint", args.felnet), ("clip", args.source)):
        if not (PROJECT_ROOT / path).exists():
            raise SystemExit(f"{label} not found: {path}")
    scenarios = [s for s in SCENARIOS if args.only in ("all", s.group)]
    out = PROJECT_ROOT / args.output_root
    link_addr, ground_addr = f"127.0.0.1:{args.port_base}", f"127.0.0.1:{args.port_base + 1}"
    py = [sys.executable, "-u"]
    hardware = ["--device", "cpu", "--edge-cpus", "16-19"] if args.cpu_edge else []
    rows: list[dict] = []
    children: list[Child] = []
    started = time.perf_counter()

    try:
        print("[demo] starting the ground station (loads YOLO once for all runs) ...", flush=True)
        ground = Child("ground", py + [
            str(SCRIPTS / "ground_node.py"), "--yolo", args.yolo, "--listen", ground_addr, "--print-every", "0",
            "--warmup-imgsz", str(DEFAULT_IMGSZ),
        ], out / "logs" / "ground.log", echo=False).start("[ground] listening")
        children.append(ground)
        ground.wait_ready(180)

        for number, sc in enumerate(scenarios, start=1):
            print(f"\n[demo] run {number} of {len(scenarios)}: {sc.label}", flush=True)
            print(f"[demo]   link UAV->ground: {sc.e2g}   ground->UAV: {sc.g2e}", flush=True)
            run_dir = out / sc.key
            link = Child("link", py + [
                str(SCRIPTS / "link_relay.py"), "--edge-listen", link_addr, "--ground", ground_addr,
                "--e2g", sc.e2g, "--g2e", sc.g2e, "--telemetry", str(run_dir / "link.csv"),
            ], run_dir / "logs" / "link.log", echo=False).start("[link] listening")
            children.append(link)
            link.wait_ready(60)
            edge = Child("edge", py + [
                str(SCRIPTS / "edge_node.py"), "--felnet", args.felnet, "--ground", link_addr,
                "--output-root", str(run_dir), "--source", args.source,
                *TRACKER_ARGS, *hardware, *sc.edge_args,
            ], run_dir / "logs" / "edge.log", echo=not args.quiet).start()
            code = edge.proc.wait()
            edge.stop()
            link.stop()
            children.remove(link)
            if code != 0:
                print(f"[demo]   the UAV process exited with code {code}; see {run_dir / 'logs' / 'edge.log'}", flush=True)
                continue
            rows.append(summarise(sc.label, find_timing(run_dir)))
            time.sleep(0.5)  # let the link's socket close before the next run binds it
    finally:
        for child in reversed(children):
            child.stop()

    if not rows:
        print("\n[demo] no run finished.", flush=True)
        return 1
    print("\n" + "=" * 96)
    print(f"Deployment comparison on {Path(args.source).name}: UAV "
          + ("on 4 CPU cores" if args.cpu_edge else "with a GPU")
          + f", camera 30 fps, {rows[0]['frames']} frames per run, final tracker configuration")
    print("=" * 96)
    print(format_table(rows))
    print("\n'sent' = detection frames the UAV sent to the ground. 'on time' = replies back within the deadline.")
    print("A waiting UAV stalls for each lost or late reply, so it misses camera frames. An asynchronous UAV")
    print("never stalls: it asks again as soon as a reply returns, so 'sent' follows the round-trip time.")
    (out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n[demo] finished in {time.perf_counter() - started:.0f} s. Saved: {out / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
