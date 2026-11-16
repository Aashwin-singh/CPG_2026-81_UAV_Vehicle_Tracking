"""Evaluate JMDST tracking output against ground truth (Phase 10).

Scores the MOT-format results from scripts/run_jmdst.py against the unified
ground truth, computing MOTA, MOTP, IDF1, IDs, FP, FN (CLEAR MOT + IDF1 via
motmetrics) and HOTA, DetA, AssA (implemented in jmdst.eval.hota), plus FPS
if a timing file from run_jmdst.py is present.

Usage:
    python scripts/evaluate.py --results outputs/jmdst_results/uavdt/val \
        --dataset uavdt --split val \
        --report outputs/jmdst_results/uavdt/val_report.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jmdst.eval.visdrone_official import (
    OFFICIAL_CLASSES,
    VEHICLE_CLASSES,
    evaluate_visdrone_official,
    load_sequence_inputs,
)
from jmdst.eval import (
    apply_uavdt_official_protocol,
    compute_hota,
    evaluate_clearmot,
    filter_predictions_by_ignore,
    load_ground_truth,
    load_ignore_regions,
    load_mot_predictions,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="Directory of MOT-format <sequence>.txt files.")
    parser.add_argument("--unified-root", default="data/unified")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--iou-threshold", type=float, default=0.5, help="CLEAR MOT match IoU threshold.")
    parser.add_argument(
        "--no-ignore-regions",
        action="store_true",
        help="Disable UAVDT ignore-region filtering (score raw, as before). Default: apply if present.",
    )
    parser.add_argument(
        "--protocol",
        choices=("default", "uavdt-official", "visdrone-official"),
        default="default",
        help=(
            "default: our own ignore-region rule (as in every earlier result). "
            "uavdt-official: the UAVDT toolkit's rule (clip to the ground-truth frame range, "
            "drop boxes strictly inside an ignore region). "
            "visdrone-official: the VisDrone toolkit's rules (ignore regions, one evaluation per class, "
            "pooled counts); needs result files written with run_jmdst.py --write-class. "
            "Use the official ones with the official data root."
        ),
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=list(VEHICLE_CLASSES),
        choices=OFFICIAL_CLASSES,
        help="Classes scored under --protocol visdrone-official. The toolkit scores all five.",
    )
    parser.add_argument(
        "--hota-matching",
        choices=("iou", "trackeval"),
        default="iou",
        help=(
            "iou: our original per-frame matching (every result up to November 2026). "
            "trackeval: the reference implementation's matching; agrees with TrackEval to three decimals."
        ),
    )
    parser.add_argument("--timing", default=None, help="Optional timing_<split>.json for FPS.")
    parser.add_argument("--report", default=None, help="Optional markdown report path.")
    parser.add_argument("--json", default=None, help="Optional JSON results path.")
    return parser


def _fps_from_timing(path: Path | None) -> float | None:
    if path and path.is_file():
        return float(json.loads(path.read_text(encoding="utf-8")).get("fps", float("nan")))
    return None


def format_report(dataset, split, clearmot, hota, fps) -> str:
    overall = clearmot["OVERALL"]
    lines = [
        f"# JMDST Evaluation - {dataset}/{split}",
        "",
        "## Overall",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| MOTA | {overall.mota * 100:.1f} |",
        f"| MOTP | {overall.motp * 100:.1f} |",
        f"| IDF1 | {overall.idf1 * 100:.1f} |",
        f"| HOTA | {hota.hota * 100:.1f} |",
        f"| DetA | {hota.deta * 100:.1f} |",
        f"| AssA | {hota.assa * 100:.1f} |",
        f"| IDs | {overall.id_switches} |",
        f"| FP | {overall.false_positives} |",
        f"| FN | {overall.false_negatives} |",
        f"| FPS | {fps:.1f} |" if fps is not None else "| FPS | n/a |",
        "",
        "## Per-sequence (CLEAR MOT + IDF1)",
        "",
        "| Sequence | MOTA | MOTP | IDF1 | IDs | FP | FN |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in sorted(k for k in clearmot if k != "OVERALL"):
        r = clearmot[name]
        lines.append(
            f"| {name} | {r.mota*100:.1f} | {r.motp*100:.1f} | {r.idf1*100:.1f} | "
            f"{r.id_switches} | {r.false_positives} | {r.false_negatives} |"
        )
    return "\n".join(lines) + "\n"


def format_visdrone_official_report(split, result, fps) -> str:
    lines = [
        f"# VisDrone official protocol - visdrone/{split}",
        "",
        f"Classes scored: {', '.join(result.classes)}. One evaluation per class and sequence; the first row pools their counts.",
        "",
        "| Class | MOTA | MOTP | IDF1 | HOTA | DetA | AssA | IDs | FP | FN | GT boxes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    def row(name, clear, hota):
        return (
            f"| {name} | {clear.mota * 100:.1f} | {clear.motp * 100:.1f} | {clear.idf1 * 100:.1f} | "
            f"{hota.hota * 100:.1f} | {hota.deta * 100:.1f} | {hota.assa * 100:.1f} | {clear.id_switches} | "
            f"{clear.false_positives} | {clear.false_negatives} | {clear.num_objects} |"
        )

    lines.append(row("all (pooled)", result.overall, result.hota))
    for name in result.classes:
        if name in result.per_class:
            lines.append(row(name, result.per_class[name], result.per_class_hota[name]))
    lines += [
        "",
        f"FPS: {fps:.1f}" if fps is not None else "FPS: n/a",
        "",
        "| Sequence | MOTA | IDs | FP | FN | GT boxes |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *[
            f"| {name} | {row['MOTA'] * 100:.1f} | {row['IDs']} | {row['FP']} | {row['FN']} | {row['GT']} |"
            for name, row in sorted(per_sequence_counts(result.per_sequence_class).items())
        ],
        "",
        "Boxes left out by the protocol: "
        + ", ".join(f"{key.replace('_', ' ')} {value}" for key, value in result.counts.items()),
    ]
    return "\n".join(lines) + "\n"


def per_sequence_counts(per_sequence_class: dict) -> dict:
    """Pool the per-class evaluations of each sequence: FP, FN, IDs, GT boxes and MOTA.

    The VisDrone validation set is small and uneven (one 4K video holds more
    than a quarter of its vehicles), so a pooled score needs its per-video
    breakdown beside it.
    """

    pooled: dict[str, dict] = {}
    for key, clear in per_sequence_class.items():
        sequence = key.split("|")[0]
        row = pooled.setdefault(sequence, {"FP": 0, "FN": 0, "IDs": 0, "GT": 0})
        row["FP"] += clear.false_positives
        row["FN"] += clear.false_negatives
        row["IDs"] += clear.id_switches
        row["GT"] += clear.num_objects
    for row in pooled.values():
        row["MOTA"] = 1.0 - (row["FP"] + row["FN"] + row["IDs"]) / row["GT"] if row["GT"] else float("nan")
    return pooled


def run_visdrone_official(args) -> None:
    if args.dataset != "visdrone":
        raise SystemExit("--protocol visdrone-official is only for --dataset visdrone.")
    try:
        inputs = load_sequence_inputs(args.unified_root, args.split, args.results)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error))
    print(f"Loaded {len(inputs)} sequences with their original annotation files.")
    result = evaluate_visdrone_official(inputs, classes=tuple(args.classes), hota_matching=args.hota_matching)

    timing_path = Path(args.timing) if args.timing else Path(args.results) / "timing.json"
    fps = _fps_from_timing(timing_path)
    report = format_visdrone_official_report(args.split, result, fps)
    print("\n" + report)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report, encoding="utf-8")
    if args.json:
        def as_dict(clear, hota):
            return {
                "MOTA": clear.mota, "MOTP": clear.motp, "IDF1": clear.idf1,
                "HOTA": hota.hota, "DetA": hota.deta, "AssA": hota.assa,
                "IDs": clear.id_switches, "FP": clear.false_positives, "FN": clear.false_negatives,
                "GT": clear.num_objects,
            }
        payload = {
            "dataset": args.dataset,
            "split": args.split,
            "protocol": args.protocol,
            "hota_matching": args.hota_matching,
            "classes": list(result.classes),
            "overall": {**as_dict(result.overall, result.hota), "FPS": fps},
            "per_class": {name: as_dict(result.per_class[name], result.per_class_hota[name]) for name in result.per_class},
            "per_sequence": per_sequence_counts(result.per_sequence_class),
            "left_out": result.counts,
        }
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()

    if args.protocol == "visdrone-official":
        run_visdrone_official(args)
        return

    ground_truth = load_ground_truth(args.unified_root, args.dataset, args.split)
    predictions = load_mot_predictions(args.results)
    print(f"Loaded {len(ground_truth)} GT sequences, {len(predictions)} prediction files.")

    if args.protocol == "uavdt-official":
        if args.dataset != "uavdt":
            raise SystemExit("--protocol uavdt-official is only for --dataset uavdt.")
        ignore = load_ignore_regions(args.unified_root, args.dataset, args.split)
        predictions, dropped = apply_uavdt_official_protocol(predictions, ground_truth, ignore)
        print(
            "Applied the UAVDT toolkit protocol: "
            f"{dropped['outside_gt_frames']} predictions outside the ground-truth frame range, "
            f"{dropped['inside_ignore_regions']} strictly inside ignore regions dropped."
        )
    elif not args.no_ignore_regions:
        ignore = load_ignore_regions(args.unified_root, args.dataset, args.split)
        if ignore:
            predictions, removed = filter_predictions_by_ignore(predictions, ground_truth, ignore)
            print(f"Applied ignore-region filtering ({len(ignore)} sequences with regions): {removed} predictions dropped.")

    clearmot = evaluate_clearmot(ground_truth, predictions, iou_threshold=args.iou_threshold)
    hota = compute_hota(ground_truth, predictions, matching=args.hota_matching)

    timing_path = Path(args.timing) if args.timing else Path(args.results) / "timing.json"
    fps = _fps_from_timing(timing_path)

    report = format_report(args.dataset, args.split, clearmot, hota, fps)
    print("\n" + report)

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report, encoding="utf-8")
    if args.json:
        payload = {
            "dataset": args.dataset,
            "split": args.split,
            "protocol": args.protocol,
            "hota_matching": args.hota_matching,
            "overall": {
                "MOTA": clearmot["OVERALL"].mota,
                "MOTP": clearmot["OVERALL"].motp,
                "IDF1": clearmot["OVERALL"].idf1,
                "HOTA": hota.hota,
                "DetA": hota.deta,
                "AssA": hota.assa,
                "IDs": clearmot["OVERALL"].id_switches,
                "FP": clearmot["OVERALL"].false_positives,
                "FN": clearmot["OVERALL"].false_negatives,
                "FPS": fps,
            },
        }
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
