"""Predict detection-frame survival with and without FEC, before running a sweep.

A frame of ``k`` data datagrams plus ``m = ceil(ratio * k)`` parity datagrams
arrives when at most ``m`` of its ``k + m`` datagrams are lost
(jmdst/net/fec.py). For random loss that is a binomial tail, computed exactly.
For bursty (Gilbert-Elliott) loss, frames are pushed through the project's
own link model (jmdst/net/link.py), the same code the link emulator runs, so
the burst statistics are the ones the sweeps will meet. The reply (one
datagram) must also arrive: with FEC it is sent as two copies.

Frame sizes default to the measured JPEG q90 sizes: UAVDT ~65-75 datagrams,
the demo clips ~158, VisDrone ~180 (project_log.md, Phase 2 and 4).

Usage (one line in cmd.exe):
    python scripts/fec_analysis.py
    python scripts/fec_analysis.py --packets 75 --ratios 0 0.05 0.1 0.2 --loss "0.5%" "2%" "5%" "gemodel 1% 25%"
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jmdst.net.fec import Layout, parity_count, survival_probability
from jmdst.net.link import LinkModel, parse_netem


def _random_frame(k: int, ratio: float, loss: float) -> float:
    m = parity_count(k, ratio)
    layout = Layout(k, k + m)
    request = 1.0
    for b in range(layout.blocks):
        request *= survival_probability(layout.block_k(b), layout.block_m(b), loss)
    reply = 1 - loss**2 if ratio > 0 else 1 - loss
    return request * reply


def _bursty_frame(k: int, ratio: float, spec: str, frames: int, seed: int) -> float:
    m = parity_count(k, ratio)
    layout = Layout(k, k + m)
    up = LinkModel(parse_netem(f"{spec} seed {seed}"))
    down = LinkModel(parse_netem(f"{spec} seed {seed + 1}"))
    ok = 0
    for f in range(frames):
        t = f * 0.1  # one detection frame every 100 ms; the GE state carries over between frames
        have = [0] * layout.blocks
        for i in range(k + m):
            if up.offer(t, 1400).drop is None:
                have[layout.locate(i)[0]] += 1
        request_ok = all(have[b] >= layout.block_k(b) for b in range(layout.blocks))
        replies = [down.offer(t, 900).drop is None for _ in range(2 if ratio > 0 else 1)]
        ok += request_ok and any(replies)
    return ok / frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packets", type=int, nargs="+", default=[75, 158, 180],
                        help="Data datagrams per frame (UAVDT ~75, demo clip ~158, VisDrone ~180).")
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2])
    parser.add_argument("--loss", nargs="+", default=["0.1%", "0.5%", "1%", "2%", "5%", "gemodel 1% 25%"],
                        help="Loss per direction, netem syntax: '2%%' (random) or 'gemodel P R' (bursty).")
    parser.add_argument("--frames", type=int, default=20000, help="Monte Carlo frames for bursty loss.")
    args = parser.parse_args(argv)

    for k in args.packets:
        print(f"\nFrame of {k} data datagrams: P(detection reply arrives)  [parity datagrams per ratio: "
              + ", ".join(f"{r:g} -> {parity_count(k, r)}" for r in args.ratios) + "]")
        print(f"  {'loss per direction':<44}" + "".join(f"{'FEC ' + format(100 * r, 'g') + '%':>11}" for r in args.ratios))
        for loss in args.loss:
            if loss.startswith("gemodel"):
                cells = [_bursty_frame(k, r, f"loss {loss}", args.frames, seed=1) for r in args.ratios]
                ge = parse_netem(f"loss {loss}").gilbert_elliott
                label = f"{loss} (mean {ge.mean_loss_pct:.2f}%, bursts {ge.mean_burst_packets:.1f})"
            else:
                p = float(loss.rstrip("%")) / 100
                cells = [_random_frame(k, r, p) for r in args.ratios]
                label = f"{loss} random"
            print(f"  {label:<44}" + "".join(f"{100 * c:>10.2f}%" for c in cells))
        print(f"  {'extra uplink bytes':<44}" + "".join(f"{100 * parity_count(k, r) / k:>10.1f}%" for r in args.ratios))
    print("\nRandom loss: exact binomial. Bursty: Monte Carlo through jmdst.net.link "
          f"({args.frames} frames, one per 100 ms). A frame also needs its reply (2 copies with FEC).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
