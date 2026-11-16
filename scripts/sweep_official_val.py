"""Sweep tracker settings, and run ablations, on the official validation data.

A new detector invalidates the confidence threshold (ARCHITECTURE.md), so
every detector trained on the official splits needs this before its numbers
mean anything. For each setting the script runs ``scripts/run_jmdst.py`` on
the official validation split and scores the result with each benchmark's
own rules:

* UAVDT: ``evaluate.py --protocol uavdt-official`` (class is not scored);
* VisDrone: ``evaluate.py --protocol visdrone-official`` (one evaluation per
  vehicle class, pooled).

HOTA uses the reference matching (``--hota-matching trackeval``). Everything
not swept stays at the shipping configuration. One table row per setting is
printed and written to ``<out>/sweep.md`` and ``sweep.json``; a setting whose
result files already exist is not run again.

Two kinds of axes:

* numbers, tried in every combination: ``--conf``, ``--byte-low-conf``,
  ``--imgsz``, ``--tau``;
* ablations of the method: ``--tracking-update`` (how tracking frames set the
  box), ``--appearance`` (FELNet-embedding matching on or off), and ``--drop``
  (the configuration with one of NSA, CMC or BYTE switched off; each dropped
  component is one extra row at the first value of every other axis).

The VisDrone validation set has one 4K video that holds more than a quarter
of its vehicles and has no counterpart in the training or test data, so the
table also gives VisDrone MOTA over the other six videos.

The validation split only. Never point this at ``--split test``.

Usage:
    python scripts/sweep_official_val.py --yolo <detector.pt> --felnet <felnet.pt> --conf 0.45 0.55 0.65 --imgsz 960 --out outputs/official/sweep_x
    python scripts/sweep_official_val.py --yolo <detector.pt> --felnet <felnet.pt> --imgsz 960 --tracking-update predict felnet display --drop nsa cmc byte --out outputs/official/ablations_x
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROTOCOLS = {"uavdt": "uavdt-official", "visdrone": "visdrone-official"}
DROPPABLE = ("nsa", "cmc", "byte")
SHIPPING_VARIANT = {
    "update": "predict", "appearance": False, "drop": None,
    "nms_iou": 0.2, "agnostic": False, "confirm": None, "cmc_width": None,
}
VISDRONE_OUTLIER = "uav0000268_05773_v"  # the only 4K video in VisDrone-MOT


def variant_flags(variant: dict | None = None) -> list[str]:
    """``run_jmdst.py`` flags for one method variant; the default is the shipping configuration."""

    variant = {**SHIPPING_VARIANT, **(variant or {})}
    flags = [] if variant["appearance"] else ["--no-appearance"]
    flags += [f"--{name}" for name in DROPPABLE if name != variant["drop"]]
    flags += ["--tracking-update", variant["update"], "--write-class"]
    if variant["nms_iou"] != SHIPPING_VARIANT["nms_iou"]:
        flags += ["--iou", str(variant["nms_iou"])]
    if variant["agnostic"]:
        flags += ["--agnostic-nms"]
    if variant["confirm"] is not None:
        flags += ["--confirm-hits", str(variant["confirm"])]
    if variant["cmc_width"] is not None:
        flags += ["--cmc-max-width", str(variant["cmc_width"])]
    return flags


def setting_name(conf: float, byte_low: float, imgsz: int, tau: int, variant: dict | None = None) -> str:
    variant = {**SHIPPING_VARIANT, **(variant or {})}
    name = f"conf{conf:.2f}_low{byte_low:.2f}_img{imgsz}_tau{tau}"
    if variant["update"] != SHIPPING_VARIANT["update"]:
        name += f"_upd-{variant['update']}"
    if variant["appearance"]:
        name += "_appearance"
    if variant["drop"]:
        name += f"_no-{variant['drop']}"
    if variant["nms_iou"] != SHIPPING_VARIANT["nms_iou"]:
        name += f"_nms{variant['nms_iou']:.2f}"
    if variant["agnostic"]:
        name += "_agnostic"
    if variant["confirm"] is not None:
        name += f"_confirm{variant['confirm']}"
    if variant["cmc_width"] is not None:
        name += f"_cmcw{variant['cmc_width']}"
    return name


def run_command(conf: float, byte_low: float, imgsz: int, tau: int, args, output_root: Path,
                variant: dict | None = None) -> list[str]:
    return [
        sys.executable, str(PROJECT_ROOT / "scripts" / "run_jmdst.py"),
        "--yolo", args.yolo, "--felnet", args.felnet,
        "--unified-root", args.unified_root, "--datasets", *args.datasets, "--split", "val",
        "--conf", str(conf), "--byte-low-conf", str(byte_low), "--imgsz", str(imgsz), "--tau", str(tau),
        *variant_flags(variant), "--output-root", str(output_root),
    ]


def evaluate_command(dataset: str, results: Path, json_path: Path, unified_root: str) -> list[str]:
    return [
        sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate.py"),
        "--results", str(results), "--unified-root", unified_root, "--dataset", dataset, "--split", "val",
        "--protocol", PROTOCOLS[dataset], "--hota-matching", "trackeval", "--json", str(json_path),
    ]


def mota_without(per_sequence: dict | None, excluded: str = VISDRONE_OUTLIER) -> float | None:
    """Pooled MOTA over every sequence except ``excluded`` (None if it cannot be computed)."""

    if not per_sequence:
        return None
    rest = [row for name, row in per_sequence.items() if name != excluded]
    total = sum(row["GT"] for row in rest)
    if total == 0:
        return None
    return 1.0 - sum(row["FP"] + row["FN"] + row["IDs"] for row in rest) / total


def all_settings(args) -> list[tuple]:
    """Every (conf, byte_low, imgsz, tau, variant) to run, in table order."""

    nms_ious = getattr(args, "nms_iou", [SHIPPING_VARIANT["nms_iou"]])
    agnostics = getattr(args, "agnostic_nms", ["off"])
    confirms = getattr(args, "confirm_hits", [None])
    cmc_widths = getattr(args, "cmc_max_width", [None])
    settings = []
    for conf, byte_low, imgsz, tau, update, appearance, nms_iou, agnostic, confirm, cmc_width in itertools.product(
        args.conf, args.byte_low_conf, args.imgsz, args.tau, args.tracking_update, args.appearance,
        nms_ious, agnostics, confirms, cmc_widths,
    ):
        if byte_low > conf:
            continue
        settings.append((conf, byte_low, imgsz, tau, {
            "update": update, "appearance": appearance == "on", "drop": None,
            "nms_iou": nms_iou, "agnostic": agnostic == "on", "confirm": confirm, "cmc_width": cmc_width,
        }))
    for dropped in args.drop:
        settings.append((
            args.conf[0], args.byte_low_conf[0], args.imgsz[0], args.tau[0],
            {
                "update": args.tracking_update[0], "appearance": args.appearance[0] == "on", "drop": dropped,
                "nms_iou": nms_ious[0], "agnostic": agnostics[0] == "on", "confirm": confirms[0],
                "cmc_width": cmc_widths[0],
            },
        ))
    return settings


def table_row(name: str, scores: dict[str, dict]) -> str:
    cells = [name]
    for dataset in ("uavdt", "visdrone"):
        overall = scores.get(dataset)
        if overall is None:
            cells += ["-"] * 6
            continue
        cells += [
            f"{overall['MOTA'] * 100:.1f}", f"{overall['IDF1'] * 100:.1f}", f"{overall['HOTA'] * 100:.1f}",
            str(overall["IDs"]), str(overall["FP"]), str(overall["FN"]),
        ]
    six = mota_without(scores.get("visdrone_per_sequence"))
    cells.append("-" if six is None else f"{six * 100:.1f}")
    for dataset in ("uavdt", "visdrone"):
        fps = (scores.get(dataset) or {}).get("FPS")
        cells.append("-" if fps is None else f"{fps:.1f}")
    return "| " + " | ".join(cells) + " |"


TABLE_HEADER = [
    "| setting | UAVDT MOTA | IDF1 | HOTA | IDs | FP | FN | VisDrone MOTA | IDF1 | HOTA | IDs | FP | FN | VisDrone MOTA, 6 videos | UAVDT FPS | VisDrone FPS |",
    "| --- |" + " ---: |" * 15,
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--yolo", required=True)
    parser.add_argument("--felnet", required=True)
    parser.add_argument("--unified-root", default="data/unified_official")
    parser.add_argument("--datasets", nargs="+", default=["uavdt", "visdrone"], choices=sorted(PROTOCOLS))
    parser.add_argument("--conf", nargs="+", type=float, default=[0.55])
    parser.add_argument("--byte-low-conf", nargs="+", type=float, default=[0.1])
    parser.add_argument("--imgsz", nargs="+", type=int, default=[640])
    parser.add_argument("--tau", nargs="+", type=int, default=[3])
    parser.add_argument("--tracking-update", nargs="+", default=["predict"], choices=["predict", "felnet", "display"])
    parser.add_argument("--appearance", nargs="+", default=["off"], choices=["off", "on"])
    parser.add_argument("--drop", nargs="*", default=[], choices=DROPPABLE,
                        help="Extra rows with one component switched off.")
    parser.add_argument("--nms-iou", nargs="+", type=float, default=[SHIPPING_VARIANT["nms_iou"]],
                        help="IoU above which the detector suppresses a weaker overlapping box.")
    parser.add_argument("--agnostic-nms", nargs="+", default=["off"], choices=["off", "on"],
                        help="on: suppress overlapping boxes across classes as well.")
    parser.add_argument("--confirm-hits", nargs="+", type=int, default=[None],
                        help="Frames of presence before a track is reported (default: tau + 1).")
    parser.add_argument("--cmc-max-width", nargs="+", type=int, default=[None],
                        help="Width limit, in pixels, of the image used for the camera-motion estimate.")
    parser.add_argument("--out", required=True, help="Folder for result files, scores and the table.")
    parser.add_argument("--label", default="sweep",
                        help="Name of the table files (<out>/<label>.md and .json), so several runs can share "
                             "one folder, and its cached results, without overwriting each other's table.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if "test" in Path(args.out).parts:
        raise SystemExit("This script tunes on the validation split; choose an output folder without 'test' in it.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows: dict[str, dict[str, dict]] = {}
    settings = all_settings(args)
    for index, (conf, byte_low, imgsz, tau, variant) in enumerate(settings, start=1):
        name = setting_name(conf, byte_low, imgsz, tau, variant)
        output_root = out / name
        start = time.perf_counter()
        missing = [d for d in args.datasets if not (output_root / d / "val" / "timing.json").is_file()]
        if missing:
            print(f"[{index}/{len(settings)}] {name}: running the tracker ...", flush=True)
            subprocess.run(run_command(conf, byte_low, imgsz, tau, args, output_root, variant), check=True,
                           stdout=subprocess.DEVNULL)
        scores: dict[str, dict] = {}
        for dataset in args.datasets:
            json_path = output_root / f"{dataset}_val.json"
            if not json_path.is_file():
                subprocess.run(
                    evaluate_command(dataset, output_root / dataset / "val", json_path, args.unified_root),
                    check=True, stdout=subprocess.DEVNULL,
                )
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            scores[dataset] = payload["overall"]
            for extra in ("per_class", "per_sequence"):
                if extra in payload:
                    scores[f"{dataset}_{extra}"] = payload[extra]
        rows[name] = scores
        print(table_row(name, scores) + f"   [{time.perf_counter() - start:.0f} s]", flush=True)

        table = "\n".join(TABLE_HEADER + [table_row(key, value) for key, value in rows.items()]) + "\n"
        (out / f"{args.label}.md").write_text(
            f"# Official validation sweep\n\nDetector: `{args.yolo}`  \nFELNet: `{args.felnet}`\n\n" + table,
            encoding="utf-8",
        )
        (out / f"{args.label}.json").write_text(
            json.dumps({"yolo": args.yolo, "felnet": args.felnet, "rows": rows}, indent=2), encoding="utf-8"
        )

    print("\n" + "\n".join(TABLE_HEADER + [table_row(key, value) for key, value in rows.items()]))
    print(f"\nTable written to {(out / (args.label + '.md')).as_posix()}")


if __name__ == "__main__":
    main()
