"""Cross-check our evaluator against TrackEval on one result folder.

Our HOTA is our own implementation (``jmdst/eval/hota.py``), and our CLEAR MOT
and IDF1 come from py-motmetrics. TrackEval (Luiten and Hoffhues,
https://github.com/JonathonLuiten/TrackEval) is the reference implementation
of HOTA and the tool most tracking papers report with. This script scores the
same ground truth and the same predictions with both and prints them side by
side.

TrackEval's metric classes are called directly, on the same boxes after the
same ignore-region filtering that ``scripts/evaluate.py`` applies. Its dataset
loaders are not used: they carry MOTChallenge-specific preprocessing
(pedestrian distractor classes) that does not apply to our data.

TrackEval is not a dependency of the project. Clone it once:

    git clone --depth 1 https://github.com/JonathonLuiten/TrackEval.git third_party/TrackEval

Usage:
    python scripts/crosscheck_trackeval.py --results outputs/ship_predict_val/uavdt/val --dataset uavdt --split val
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jmdst.eval import (
    apply_uavdt_official_protocol,
    compute_hota,
    evaluate_clearmot,
    filter_predictions_by_ignore,
    load_ground_truth,
    load_ignore_regions,
    load_mot_predictions,
)
from jmdst.eval.hota import HOTA_MATCHING_MODES


def import_trackeval(root: Path):
    """Import TrackEval from a local clone.

    TrackEval (last release 2022) still uses ``np.float``, ``np.int`` and
    ``np.bool``, which NumPy removed in 1.24. They are restored as the plain
    Python types they always aliased, the same kind of shim
    ``jmdst/eval/metrics.py`` uses for py-motmetrics.
    """

    if not (root / "trackeval" / "__init__.py").is_file():
        raise SystemExit(
            f"TrackEval not found at {root}. Clone it with:\n"
            "  git clone --depth 1 https://github.com/JonathonLuiten/TrackEval.git third_party/TrackEval"
        )
    for name, kind in (("float", float), ("int", int), ("bool", bool)):
        if name not in np.__dict__:
            setattr(np, name, kind)
    sys.path.insert(0, str(root))
    import trackeval  # noqa: PLC0415

    return trackeval


def build_sequence_data(trackeval, gt_frames, pred_frames) -> dict:
    """One sequence in the form TrackEval's metric classes expect.

    Identities are renumbered 0..n-1 and the similarity of every ground-truth
    and predicted box in a frame is their IoU, computed by TrackEval's own
    box-IoU routine.
    """

    box_ious = trackeval.datasets._base_dataset._BaseDataset._calculate_box_ious

    gt_index: dict[int, int] = {}
    pred_index: dict[int, int] = {}
    data = {"gt_ids": [], "tracker_ids": [], "similarity_scores": [], "num_gt_dets": 0, "num_tracker_dets": 0}

    for frame_id in sorted(set(gt_frames) | set(pred_frames)):
        gt_objs = gt_frames.get(frame_id, [])
        pred_objs = pred_frames.get(frame_id, [])
        gt_ids = np.array([gt_index.setdefault(i, len(gt_index)) for i, _ in gt_objs], dtype=int)
        pred_ids = np.array([pred_index.setdefault(i, len(pred_index)) for i, _ in pred_objs], dtype=int)
        gt_boxes = np.array([b for _, b in gt_objs], dtype=np.float64).reshape(-1, 4)
        pred_boxes = np.array([b for _, b in pred_objs], dtype=np.float64).reshape(-1, 4)
        data["gt_ids"].append(gt_ids)
        data["tracker_ids"].append(pred_ids)
        data["similarity_scores"].append(box_ious(gt_boxes, pred_boxes, box_format="xywh"))
        data["num_gt_dets"] += len(gt_ids)
        data["num_tracker_dets"] += len(pred_ids)

    data["num_timesteps"] = len(data["gt_ids"])
    data["num_gt_ids"] = len(gt_index)
    data["num_tracker_ids"] = len(pred_index)
    return data


def trackeval_scores(trackeval, ground_truth, predictions) -> dict:
    metrics = {
        "hota": trackeval.metrics.HOTA(),
        "clear": trackeval.metrics.CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        "identity": trackeval.metrics.Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
    }
    per_sequence = {name: {} for name in metrics}
    for seq in sorted(ground_truth):
        data = build_sequence_data(trackeval, ground_truth[seq], predictions.get(seq, {}))
        for name, metric in metrics.items():
            per_sequence[name][seq] = metric.eval_sequence(data)
    combined = {name: metric.combine_sequences(per_sequence[name]) for name, metric in metrics.items()}
    return {
        "HOTA": float(np.mean(combined["hota"]["HOTA"])) * 100,
        "DetA": float(np.mean(combined["hota"]["DetA"])) * 100,
        "AssA": float(np.mean(combined["hota"]["AssA"])) * 100,
        "MOTA": float(combined["clear"]["MOTA"]) * 100,
        "MOTP": float(combined["clear"]["MOTP"]) * 100,
        "IDF1": float(combined["identity"]["IDF1"]) * 100,
        "IDs": int(combined["clear"]["IDSW"]),
        "FP": int(combined["clear"]["CLR_FP"]),
        "FN": int(combined["clear"]["CLR_FN"]),
    }


def our_scores(ground_truth, predictions, hota_matching: str) -> dict:
    overall = evaluate_clearmot(ground_truth, predictions)["OVERALL"]
    hota = compute_hota(ground_truth, predictions, matching=hota_matching)
    return {
        "HOTA": hota.hota * 100,
        "DetA": hota.deta * 100,
        "AssA": hota.assa * 100,
        "MOTA": overall.mota * 100,
        "MOTP": overall.motp * 100,
        "IDF1": overall.idf1 * 100,
        "IDs": overall.id_switches,
        "FP": overall.false_positives,
        "FN": overall.false_negatives,
    }


def format_table(ours: dict, reference: dict) -> str:
    lines = [f"{'metric':8s} {'ours':>10s} {'TrackEval':>10s} {'difference':>11s}"]
    for name in ("HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1"):
        lines.append(f"{name:8s} {ours[name]:10.3f} {reference[name]:10.3f} {ours[name] - reference[name]:+11.3f}")
    for name in ("IDs", "FP", "FN"):
        lines.append(f"{name:8s} {ours[name]:10d} {reference[name]:10d} {ours[name] - reference[name]:+11d}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, help="Directory of MOT-format <sequence>.txt files.")
    parser.add_argument("--unified-root", default="data/unified")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--protocol", choices=("default", "uavdt-official"), default="default")
    parser.add_argument("--no-ignore-regions", action="store_true")
    parser.add_argument("--hota-matching", choices=HOTA_MATCHING_MODES, default="iou")
    parser.add_argument("--trackeval-root", default="third_party/TrackEval")
    parser.add_argument("--json", default=None, help="Optional JSON output path.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    trackeval = import_trackeval(Path(args.trackeval_root).resolve())

    ground_truth = load_ground_truth(args.unified_root, args.dataset, args.split)
    predictions = load_mot_predictions(args.results)
    predictions = {name: frames for name, frames in predictions.items() if name in ground_truth}
    ignore = load_ignore_regions(args.unified_root, args.dataset, args.split)
    if args.protocol == "uavdt-official":
        predictions, _ = apply_uavdt_official_protocol(predictions, ground_truth, ignore)
    elif ignore and not args.no_ignore_regions:
        predictions, _ = filter_predictions_by_ignore(predictions, ground_truth, ignore)

    ours = our_scores(ground_truth, predictions, args.hota_matching)
    reference = trackeval_scores(trackeval, ground_truth, predictions)

    print(f"{args.dataset}/{args.split}: {len(ground_truth)} sequences, results from {args.results}")
    print(f"our HOTA matching: {args.hota_matching}\n")
    print(format_table(ours, reference))

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps({"ours": ours, "trackeval": reference, "hota_matching": args.hota_matching}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
