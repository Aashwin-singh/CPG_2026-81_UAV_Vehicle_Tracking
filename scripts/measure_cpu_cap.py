"""How closely does the edge CPU cap (Windows Job Object) hold, and over what window?

The edge's compute budget is a Job Object hard cap (jmdst/sim/hardware.py).
Windows enforces it per scheduling period, so a capped process can burst
above the cap at first and is then held back. This measures, for several caps
and measurement windows, the cores actually used by a fully busy child
process (more threads than the cap), and separately its steady state after the
first 0.5 s. It exists to choose the tolerance and window of
``tests/test_sim.py::test_cpu_cap_holds_in_a_child_process``, which failed
about 1 run in 6 with a 1.5 s window and a 40% tolerance.

Run on an idle machine (other load can only *lower* the numbers, never raise
them, but it adds noise):
    python scripts/measure_cpu_cap.py
    python scripts/measure_cpu_cap.py --caps 0.5 1 --windows 1.5 3 --trials 20
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHILD = r"""
import hashlib, json, sys, threading, time, psutil
from jmdst.sim import EdgeHardware, apply_edge_hardware
cap, window, threads = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
if cap > 0:
    apply_edge_hardware(EdgeHardware(cpu_cores=cap))
buf = bytes(32 << 20); p = psutil.Process()
def used(): return sum(p.cpu_times()[:2])
c0 = used(); t0 = time.perf_counter(); marks = []
def w():
    while time.perf_counter() - t0 < window: hashlib.sha256(buf).digest()
ts = [threading.Thread(target=w) for _ in range(threads)]; [t.start() for t in ts]
while any(t.is_alive() for t in ts):
    time.sleep(0.05); marks.append((time.perf_counter() - t0, used() - c0))
[t.join() for t in ts]
total = (used() - c0) / (time.perf_counter() - t0)
late = [(t, c) for t, c in marks if t >= 0.5]
steady = (late[-1][1] - late[0][1]) / (late[-1][0] - late[0][0]) if len(late) >= 2 else float("nan")
print(json.dumps({"total": total, "steady": steady}))
"""


def trial(cap: float, window: float, threads: int) -> dict:
    out = subprocess.run([sys.executable, "-c", CHILD, str(cap), str(window), str(threads)], cwd=PROJECT_ROOT,
                         capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(out.stderr)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--caps", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--windows", type=float, nargs="+", default=[0.5, 1.5, 3.0, 6.0])
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4, help="Busy threads (more than the cap).")
    parser.add_argument("--json", default=None, help="Also write the raw trials here.")
    args = parser.parse_args(argv)

    raw = []
    print(f"{args.threads} busy threads, {args.trials} trials per cell; ratio = cores used / cap\n")
    print(f"{'cap':>5} {'window s':>8} | {'mean':>6} {'p90':>6} {'max':>6} | {'steady mean':>11} {'steady max':>10}")
    for cap in args.caps:
        for window in args.windows:
            rows = [trial(cap, window, args.threads) for _ in range(args.trials)]
            raw += [{"cap": cap, "window": window, **r} for r in rows]
            total = np.array([r["total"] for r in rows]) / cap
            steady = np.array([r["steady"] for r in rows]) / cap
            print(f"{cap:>5g} {window:>8g} | {total.mean():6.2f} {np.percentile(total, 90):6.2f} {total.max():6.2f} | "
                  f"{np.nanmean(steady):11.2f} {np.nanmax(steady):10.2f}", flush=True)
    uncapped = [trial(0, 1.5, args.threads)["total"] for _ in range(3)]
    print(f"\nno cap, 1.5 s: {np.mean(uncapped):.2f} cores used (what a broken cap would look like)")
    if args.json:
        Path(args.json).write_text(json.dumps({"trials": raw, "uncapped": uncapped}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
