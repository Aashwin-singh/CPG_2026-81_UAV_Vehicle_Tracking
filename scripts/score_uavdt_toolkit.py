"""Score the UAVDT toolkit's baseline trackers with our evaluator.

The UAVDT toolkit (``UAV-benchmark-MOTD_v1.0``) ships the result files of
eight trackers on four detectors for the 20 official test sequences
(``RES_MOT/<detector>/<tracker>/<sequence>.txt``). The UAVDT paper publishes
their scores:

    D. Du et al., "The Unmanned Aerial Vehicle Benchmark: Object Detection
    and Tracking," ECCV 2018 (arXiv:1804.00518), MOT results table.

Scoring those same files with our evaluator and comparing with the published
numbers checks two things at once: that our CLEAR MOT and IDF1 code agrees
with the official MATLAB toolkit, and that our converted official ground
truth (``data/unified_official``) is the ground truth the toolkit uses.

Usage:
    python scripts/score_uavdt_toolkit.py
    python scripts/score_uavdt_toolkit.py --detectors FRCNN --trackers SORT DSORT --hota
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jmdst.eval import (
    apply_uavdt_official_protocol,
    compute_hota,
    evaluate_clearmot,
    load_ground_truth,
    load_ignore_regions,
    load_mot_predictions,
)

DETECTORS = ("FRCNN", "RFCN", "SSD", "RON")
TRACKERS = ("CEM", "CMOT", "DSORT", "GOG", "IOU", "MDP", "SMOT", "SORT")

# Published scores, Du et al. (ECCV 2018), MOT results table, as
# (IDF1, MOTA, MOTP, FP, FN, IDs). The toolkit folder "IOU" is the tracker
# the paper calls IOUT. The two FRCNN rows for CEM and DSORT were also
# checked against the eval.txt files the toolkit ships.
PUBLISHED = {
    ("FRCNN", "CEM"): (10.2, -7.3, 69.6, 72378, 290962, 2488),
    ("FRCNN", "CMOT"): (52.0, 36.4, 74.5, 53920, 160963, 1777),
    ("FRCNN", "DSORT"): (58.2, 40.7, 73.2, 44868, 155290, 2061),
    ("FRCNN", "GOG"): (0.4, 34.4, 72.2, 41126, 168194, 14301),
    ("FRCNN", "IOU"): (23.7, 36.6, 72.1, 42245, 163881, 9938),
    ("FRCNN", "MDP"): (61.5, 43.0, 73.5, 46151, 147735, 541),
    ("FRCNN", "SMOT"): (45.0, 33.9, 72.2, 57112, 166528, 1752),
    ("FRCNN", "SORT"): (43.7, 39.0, 74.3, 33037, 172628, 2350),
    ("RFCN", "CEM"): (10.3, -9.6, 70.4, 81617, 289683, 2201),
    ("RFCN", "CMOT"): (50.8, 27.1, 78.5, 80592, 167043, 919),
    ("RFCN", "DSORT"): (55.5, 30.9, 77.0, 66839, 168409, 424),
    ("RFCN", "GOG"): (0.3, 28.5, 77.1, 60511, 176256, 6935),
    ("RFCN", "IOU"): (44.0, 26.9, 75.9, 98789, 145617, 4903),
    ("RFCN", "MDP"): (55.8, 28.9, 76.7, 82540, 159452, 411),
    ("RFCN", "SMOT"): (44.0, 24.5, 77.2, 76544, 179609, 1370),
    ("RFCN", "SORT"): (42.6, 30.2, 78.5, 44612, 190999, 2248),
    ("SSD", "CEM"): (10.1, -6.8, 70.4, 64373, 298090, 1530),
    ("SSD", "CMOT"): (49.4, 27.2, 75.1, 98915, 146418, 2920),
    ("SSD", "DSORT"): (51.4, 33.6, 76.7, 51549, 173639, 1143),
    ("SSD", "GOG"): (0.3, 33.6, 76.4, 70080, 148369, 7964),
    ("SSD", "IOU"): (29.4, 33.5, 76.6, 65549, 154042, 6993),
    ("SSD", "MDP"): (58.8, 39.8, 76.5, 79760, 124206, 1310),
    ("SSD", "SMOT"): (41.9, 27.2, 76.5, 95737, 149777, 2738),
    ("SSD", "SORT"): (37.1, 33.2, 76.7, 57440, 166493, 3918),
    ("RON", "CEM"): (10.1, -9.7, 68.8, 78265, 293576, 2086),
    ("RON", "CMOT"): (57.5, 36.9, 74.7, 69109, 144760, 1111),
    ("RON", "DSORT"): (58.3, 35.8, 71.5, 67090, 151007, 698),
    ("RON", "GOG"): (0.3, 35.7, 72.0, 62929, 153336, 3104),
    ("RON", "IOU"): (50.1, 35.6, 72.0, 63086, 153348, 2991),
    ("RON", "MDP"): (59.9, 35.3, 71.7, 70186, 149980, 414),
    ("RON", "SMOT"): (52.6, 32.8, 72.0, 73226, 154696, 1157),
    ("RON", "SORT"): (54.6, 37.2, 72.2, 53435, 159347, 1369),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--toolkit-root", default="Datasets/UAVDT/UAV-benchmark-MOTD_v1.0")
    parser.add_argument("--unified-root", default="data/unified_official")
    parser.add_argument("--split", default="test")
    parser.add_argument("--detectors", nargs="+", default=list(DETECTORS), choices=DETECTORS)
    parser.add_argument("--trackers", nargs="+", default=list(TRACKERS), choices=TRACKERS)
    parser.add_argument("--hota", action="store_true", help="Also compute HOTA (slow; not in the UAVDT paper).")
    parser.add_argument("--report", default=None, help="Optional markdown report path.")
    parser.add_argument("--json", default=None, help="Optional JSON results path.")
    return parser


def score(ground_truth, ignore, results_dir: Path, with_hota: bool) -> dict:
    predictions = load_mot_predictions(results_dir)
    predictions = {name: frames for name, frames in predictions.items() if name in ground_truth}
    predictions, dropped = apply_uavdt_official_protocol(predictions, ground_truth, ignore)
    overall = evaluate_clearmot(ground_truth, predictions)["OVERALL"]
    row = {
        "IDF1": overall.idf1 * 100,
        "MOTA": overall.mota * 100,
        "MOTP": overall.motp * 100,
        "FP": overall.false_positives,
        "FN": overall.false_negatives,
        "IDs": overall.id_switches,
        "GT": overall.num_objects,
        "files": len(predictions),
        "dropped": dropped,
    }
    if with_hota:
        hota = compute_hota(ground_truth, predictions)
        row.update({"HOTA": hota.hota * 100, "DetA": hota.deta * 100, "AssA": hota.assa * 100})
    return row


def format_report(rows: dict, with_hota: bool) -> str:
    header = "| Detector | Tracker | IDF1 | (paper) | MOTA | (paper) | MOTP | (paper) | FP | (paper) | FN | (paper) | IDs | (paper) |"
    rule = "| --- | --- |" + " ---: |" * 12
    if with_hota:
        header += " HOTA |"
        rule += " ---: |"
    lines = ["# UAVDT toolkit baselines, scored with our evaluator", "", header, rule]
    for (detector, tracker), row in rows.items():
        pub = PUBLISHED[(detector, tracker)]
        line = (
            f"| {detector} | {tracker} | {row['IDF1']:.1f} | {pub[0]:.1f} | {row['MOTA']:.1f} | {pub[1]:.1f} | "
            f"{row['MOTP']:.1f} | {pub[2]:.1f} | {row['FP']} | {pub[3]} | {row['FN']} | {pub[4]} | "
            f"{row['IDs']} | {pub[5]} |"
        )
        if with_hota:
            line += f" {row['HOTA']:.1f} |"
        lines.append(line)
    return "\n".join(lines) + "\n"


def summarise(rows: dict) -> dict:
    """Largest differences from the published table, over the scored rows."""

    worst = {"IDF1": 0.0, "MOTA": 0.0, "MOTP": 0.0, "FP": 0, "FN": 0, "IDs": 0}
    exact = {"FP": 0, "FN": 0, "IDs": 0}
    for key, row in rows.items():
        pub = dict(zip(("IDF1", "MOTA", "MOTP", "FP", "FN", "IDs"), PUBLISHED[key]))
        for name in worst:
            diff = abs(row[name] - pub[name])
            worst[name] = max(worst[name], diff)
        for name in exact:
            exact[name] += int(row[name] == pub[name])
    return {"rows": len(rows), "largest_difference": worst, "rows_exact": exact}


def main() -> None:
    args = build_parser().parse_args()
    toolkit = Path(args.toolkit_root)

    ground_truth = load_ground_truth(args.unified_root, "uavdt", args.split)
    ignore = load_ignore_regions(args.unified_root, "uavdt", args.split)
    total = sum(len(objs) for frames in ground_truth.values() for objs in frames.values())
    print(f"Ground truth: {len(ground_truth)} sequences, {total} boxes.")

    rows: dict = {}
    for detector in args.detectors:
        for tracker in args.trackers:
            start = time.perf_counter()
            row = score(ground_truth, ignore, toolkit / "RES_MOT" / detector / tracker, args.hota)
            rows[(detector, tracker)] = row
            pub = PUBLISHED[(detector, tracker)]
            print(
                f"{detector:5s} {tracker:5s}  MOTA {row['MOTA']:6.1f} ({pub[1]:6.1f})  "
                f"IDF1 {row['IDF1']:5.1f} ({pub[0]:5.1f})  FP {row['FP']:6d} ({pub[3]:6d})  "
                f"FN {row['FN']:6d} ({pub[4]:6d})  IDs {row['IDs']:5d} ({pub[5]:5d})  "
                f"[{time.perf_counter() - start:.0f} s]",
                flush=True,
            )

    summary = summarise(rows)
    print("\nLargest difference from the published table:", json.dumps(summary["largest_difference"]))
    print("Rows with exactly the published count:", json.dumps(summary["rows_exact"]), "of", summary["rows"])

    report = format_report(rows, args.hota)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report, encoding="utf-8")
    if args.json:
        payload = {
            "summary": summary,
            "rows": [
                {"detector": d, "tracker": t, **row, "published": list(PUBLISHED[(d, t)])}
                for (d, t), row in rows.items()
            ],
        }
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
