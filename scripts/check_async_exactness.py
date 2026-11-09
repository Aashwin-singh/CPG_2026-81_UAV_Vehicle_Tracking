"""Check that asynchronous detection replays exactly (offline).

With ``--async --async-latency L`` a detection submitted at processed frame
t is folded in at frame t + 1 + L by rewind + replay (``--replay full``).
From then until the next detection frame the tracker state must equal the
synchronous tracker's, so those frames' MOT output must match line for line.
This compares an async run against a synchronous run of the same
configuration over exactly those frames (index within the tau cycle
>= 1 + L). See jmdst/pipeline/jmdst.py, "Asynchronous detection".

Usage (one line in cmd.exe; run both first with run_jmdst.py, same flags):
    python scripts/check_async_exactness.py --sync outputs/async/sync_t3 --async-run outputs/async/async_t3_L0 --tau 3 --latency 0
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jmdst.data.io import iter_sequence_dirs, read_sequence


def by_frame(path: Path) -> dict[int, list[str]]:
    out: dict[int, list[str]] = defaultdict(list)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out[int(line.split(",")[0])].append(line)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sync", required=True, help="Synchronous run_jmdst.py --output-root.")
    parser.add_argument("--async-run", required=True, help="The --async --async-latency L run's --output-root.")
    parser.add_argument("--tau", type=int, required=True)
    parser.add_argument("--latency", type=int, required=True)
    parser.add_argument("--datasets", nargs="+", default=["uavdt", "visdrone"])
    parser.add_argument("--split", default="val")
    parser.add_argument("--unified-root", default="data/unified")
    args = parser.parse_args(argv)

    sync_root, async_root = PROJECT_ROOT / args.sync, PROJECT_ROOT / args.async_run
    checked = same = 0
    for dataset in args.datasets:
        for seq_dir in iter_sequence_dirs(args.unified_root, dataset=dataset, split=args.split):
            _info, records = read_sequence(seq_dir)
            a = by_frame(sync_root / dataset / args.split / f"{seq_dir.name}.txt")
            b = by_frame(async_root / dataset / args.split / f"{seq_dir.name}.txt")
            frames = [r.frame_id for k, r in enumerate(records) if k % args.tau >= 1 + args.latency]
            ok = sum(a.get(f, []) == b.get(f, []) for f in frames)
            checked += len(frames)
            same += ok
            if ok != len(frames):
                print(f"  {dataset}/{seq_dir.name}: {ok}/{len(frames)} checked frames identical")
    exact = same == checked
    print(f"tau {args.tau}, latency {args.latency}: {same}/{checked} checked frames identical  "
          + ("EXACT" if exact else "MISMATCH"))
    if checked == 0:
        print("  (no frame qualifies: each reply lands on the next detection frame; use tau > latency + 1)")
    return 0 if exact else 1


if __name__ == "__main__":
    raise SystemExit(main())
