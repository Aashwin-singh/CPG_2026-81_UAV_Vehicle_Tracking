"""Validate a detector on each dataset of a YOLO export separately.

``train_yolo.py`` reports one number over the whole validation split, which
mixes VisDrone and UAVDT and averages over classes, so a rare class moves it
as much as cars do. This script scores one or more weight files on each
dataset's validation images on their own, twice:

* per class, as the training log does;
* class-agnostic (every box counted as "vehicle"), which is what UAVDT's
  tracking score depends on, since its ground truth carries no class.

Images are told apart by the dataset prefix of their file names
(``visdrone_...``, ``uavdt_...``), which ``export_yolo_dataset.py`` writes.

Usage:
    python scripts/val_detector_by_dataset.py --weights outputs/yolo_runs/official_m_lowlr/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def write_subset(export_root: Path, split: str, dataset: str) -> Path:
    """A dataset yaml whose validation set is one dataset's images of ``split``."""

    images = sorted((export_root / "images" / split).glob(f"{dataset}_*"))
    if not images:
        raise FileNotFoundError(f"No {dataset} images in {export_root / 'images' / split}.")
    listing = export_root / f"{split}_{dataset}.txt"
    listing.write_text("\n".join(path.resolve().as_posix() for path in images) + "\n", encoding="utf-8")
    base = yaml.safe_load((export_root / "dataset.yaml").read_text(encoding="utf-8"))
    config = {"path": base["path"], "train": listing.name, "val": listing.name, "names": base["names"]}
    subset_yaml = export_root / f"dataset_{split}_{dataset}.yaml"
    subset_yaml.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return subset_yaml


def validate(weights: str, data: Path, imgsz: int, batch: int, single_cls: bool, device) -> dict:
    from ultralytics import YOLO

    metrics = YOLO(weights).val(
        data=str(data), imgsz=imgsz, batch=batch, single_cls=single_cls, device=device,
        plots=False, verbose=False, workers=4,
    )
    box = metrics.box
    result = {
        "precision": float(box.mp), "recall": float(box.mr), "mAP50": float(box.map50), "mAP50-95": float(box.map),
    }
    if not single_cls:
        names = metrics.names
        result["per_class"] = {
            names[int(class_index)]: {
                "precision": float(box.p[i]), "recall": float(box.r[i]),
                "mAP50": float(box.ap50[i]), "mAP50-95": float(box.ap[i]),
            }
            for i, class_index in enumerate(box.ap_class_index)
        }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--export-root", default="data/yolo_official")
    parser.add_argument("--split", default="val")
    parser.add_argument("--datasets", nargs="+", default=["visdrone", "uavdt"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--json", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    export_root = Path(args.export_root)
    results: dict = {}
    for weights in args.weights:
        for dataset in args.datasets:
            data = write_subset(export_root, args.split, dataset)
            per_class = validate(weights, data, args.imgsz, args.batch, False, args.device)
            agnostic = validate(weights, data, args.imgsz, args.batch, True, args.device)
            results[f"{weights}|{dataset}"] = {"per_class": per_class, "class_agnostic": agnostic}

    print()
    for key, value in results.items():
        weights, dataset = key.split("|")
        print(f"== {weights}  on {dataset}/{args.split}")
        agnostic = value["class_agnostic"]
        print(
            f"   class-agnostic   P {agnostic['precision']:.3f}  R {agnostic['recall']:.3f}  "
            f"mAP50 {agnostic['mAP50']:.3f}  mAP50-95 {agnostic['mAP50-95']:.3f}"
        )
        for name, row in value["per_class"]["per_class"].items():
            print(
                f"   {name:6s}           P {row['precision']:.3f}  R {row['recall']:.3f}  "
                f"mAP50 {row['mAP50']:.3f}  mAP50-95 {row['mAP50-95']:.3f}"
            )
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
