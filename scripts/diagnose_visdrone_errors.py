"""Break VisDrone misses and false positives down by cause.

The official score (``evaluate.py --protocol visdrone-official``) says how
many boxes were missed and how many were false. It does not say why. This
script takes the same result files and the same prepared ground truth
(ignore regions applied, results clipped) and, frame by frame, matches every
result box to every annotated object regardless of class (IoU 0.5). Then:

A ground-truth vehicle box is one of
    * found, right class;
    * found, wrong class      (the box is there, the label is wrong);
    * not found               (nothing overlaps it), split by box size.

A result box is one of
    * right class;
    * on a vehicle of another scored class;
    * on an object of a class that is annotated but not scored
      (people, bicycles, tricycles, motors ...);
    * on nothing              (background, or a second box on one object).

It is a diagnosis, not a metric: the matching here is per frame and
class-blind, while the official score matches within a class and keeps
track of identities, so the counts are close to the official FP and FN but
not equal to them.

Usage:
    python scripts/diagnose_visdrone_errors.py --results outputs/official/sweep_night2/conf0.55_low0.10_img640_tau3/visdrone/val
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jmdst.data.schema import VISDRONE_SOURCE_NAMES
from jmdst.eval.visdrone_official import (
    OFFICIAL_CLASS_IDS,
    VEHICLE_CLASSES,
    drop_objects_many,
    load_sequence_inputs,
)
from jmdst.tracking.matching import iou_xywh

SIZE_BINS = (("under 16 px", 0, 16), ("16 to 32 px", 16, 32), ("32 to 64 px", 32, 64), ("64 px and over", 64, 1e9))


def size_bin(width: float, height: float) -> str:
    """Bin by the square root of the box area, in pixels of the original image."""

    side = float(np.sqrt(max(width, 0.0) * max(height, 0.0)))
    for name, low, high in SIZE_BINS:
        if low <= side < high:
            return name
    return SIZE_BINS[-1][0]


def match_frame(gt_boxes: np.ndarray, result_boxes: np.ndarray, iou_threshold: float) -> dict[int, int]:
    """Class-blind one-to-one matching that maximizes total IoU. Returns {gt index: result index}."""

    if len(gt_boxes) == 0 or len(result_boxes) == 0:
        return {}
    iou = np.array([iou_xywh(box, result_boxes) for box in gt_boxes])
    rows, cols = linear_sum_assignment(-iou)
    return {int(r): int(c) for r, c in zip(rows, cols) if iou[r, c] >= iou_threshold}


def diagnose(inputs: dict, classes: tuple[str, ...] = VEHICLE_CLASSES, iou_threshold: float = 0.5) -> dict:
    scored_ids = {OFFICIAL_CLASS_IDS[name]: name for name in classes}
    gt_outcome = {name: Counter() for name in classes}
    missed_by_size = {name: Counter() for name in classes}
    gt_by_size = {name: Counter() for name in classes}
    result_outcome = {name: Counter() for name in classes}
    unscored_hits: Counter = Counter()

    for seq in inputs.values():
        gt, results = drop_objects_many([seq.ground_truth, seq.results], seq.ground_truth, seq.image_height, seq.image_width)
        if len(gt) == 0:
            continue
        results = results[results[:, 0] <= gt[:, 0].max()]
        results = results[np.isin(results[:, 7], list(scored_ids))]
        for frame in np.union1d(np.unique(gt[:, 0]), np.unique(results[:, 0])):
            frame_gt = gt[gt[:, 0] == frame]
            frame_res = results[results[:, 0] == frame]
            matches = match_frame(frame_gt[:, 2:6], frame_res[:, 2:6], iou_threshold)
            matched_results = {res_index: gt_index for gt_index, res_index in matches.items()}

            for index, row in enumerate(frame_gt):
                gt_class = int(row[7])
                if gt_class not in scored_ids:
                    continue
                name = scored_ids[gt_class]
                bin_name = size_bin(row[4], row[5])
                gt_by_size[name][bin_name] += 1
                if index not in matches:
                    gt_outcome[name]["not found"] += 1
                    missed_by_size[name][bin_name] += 1
                elif int(frame_res[matches[index], 7]) == gt_class:
                    gt_outcome[name]["found, right class"] += 1
                else:
                    gt_outcome[name][f"found as {scored_ids[int(frame_res[matches[index], 7])]}"] += 1

            for index, row in enumerate(frame_res):
                name = scored_ids[int(row[7])]
                if index not in matched_results:
                    result_outcome[name]["on nothing"] += 1
                    continue
                gt_class = int(frame_gt[matched_results[index], 7])
                if gt_class == int(row[7]):
                    result_outcome[name]["right class"] += 1
                elif gt_class in scored_ids:
                    result_outcome[name][f"on a {scored_ids[gt_class]}"] += 1
                else:
                    result_outcome[name]["on an unscored class"] += 1
                    unscored_hits[VISDRONE_SOURCE_NAMES.get(gt_class, str(gt_class))] += 1

    return {
        "ground_truth": {name: dict(counter) for name, counter in gt_outcome.items()},
        "missed_by_size": {name: dict(counter) for name, counter in missed_by_size.items()},
        "ground_truth_by_size": {name: dict(counter) for name, counter in gt_by_size.items()},
        "results": {name: dict(counter) for name, counter in result_outcome.items()},
        "unscored_classes_hit": dict(unscored_hits),
    }


def _percent_line(counter: dict) -> str:
    total = sum(counter.values())
    if total == 0:
        return "none"
    parts = [f"{key} {100 * value / total:.1f}%" for key, value in sorted(counter.items(), key=lambda kv: -kv[1])]
    return f"{total:6d} : " + ",  ".join(parts)


def format_report(report: dict) -> str:
    lines = ["Ground-truth boxes (what happened to each vehicle that should be found)"]
    for name, counter in report["ground_truth"].items():
        lines.append(f"  {name:6s} {_percent_line(counter)}")
    lines += ["", "Share not found, by box size (square root of area)"]
    for name in report["ground_truth"]:
        cells = []
        for bin_name, _low, _high in SIZE_BINS:
            total = report["ground_truth_by_size"][name].get(bin_name, 0)
            missed = report["missed_by_size"][name].get(bin_name, 0)
            cells.append(f"{bin_name}: {100 * missed / total:.0f}% of {total}" if total else f"{bin_name}: none")
        lines.append(f"  {name:6s} " + ",  ".join(cells))
    lines += ["", "Result boxes (what each reported box sits on)"]
    for name, counter in report["results"].items():
        lines.append(f"  {name:6s} {_percent_line(counter)}")
    if report["unscored_classes_hit"]:
        lines += ["", "Unscored classes the result boxes sit on: " + _percent_line(report["unscored_classes_hit"])]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, help="Folder of VisDrone result files written with --write-class.")
    parser.add_argument("--unified-root", default="data/unified_official")
    parser.add_argument("--split", default="val")
    parser.add_argument("--json", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    inputs = load_sequence_inputs(args.unified_root, args.split, args.results)
    report = diagnose(inputs)
    print(f"{args.results}  ({len(inputs)} sequences)\n")
    print(format_report(report))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
