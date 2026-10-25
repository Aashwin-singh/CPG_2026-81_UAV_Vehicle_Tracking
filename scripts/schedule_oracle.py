"""Which frames needed a detection? Score scheduling signals against an oracle.

Phase C of docs/framework_adaptive_detection.md. Before building any
content-driven detection policy, measure which candidate signals actually
predict the frames where tracking alone falls behind.

Method
------
Two offline runs of the same configuration on the same split:

* **base**: the fixed schedule (tau = 3) with ``--schedule-trace``, so every
  frame has the signals a policy would have seen *before* deciding;
* **oracle**: detection on every frame (tau = 1).

Both are scored per frame against ground truth with the evaluator's own
rules (UAVDT ignore regions, IoU >= 0.5, motmetrics events). A frame's error
is the MOTA numerator ``FN + FP + IDSW``. On a frame where the base ran the
tracking branch, ``gap = error_base - error_oracle`` estimates what a
detection there would have saved, and the frame "needed a detection" when
``gap > 0``. Busy frames have more errors simply because they hold more
objects, so a per-object view is reported as well: ``gap_rate = gap / GT
objects``, "needed" when it is at least 10%, which separates "tracking is
failing here" from "there is a lot here". tau = 1 is a proxy, not a true counterfactual: its track state
differs everywhere. The FN-only gap is reported too, because detection
mainly repairs misses.

For every signal in the trace, over the base's tracking frames:

* **AUC**: P(signal ranks a needed frame above an unneeded one); 0.5 = no
  information. Signals where *low* means trouble (FELNet confidence) are
  negated first.
* **capture@q**: if a policy spent its detections on the top q of tracking
  frames by this signal, the share of all positive gap it would cover
  (random spends q and covers q).
* **within-sequence AUC** (per-object label): the AUC computed inside each
  sequence, averaged with frame weights. A UAV sees one video, so this is
  the question a policy actually faces -- *when* in this video to detect --
  without credit for telling a crowded sequence from a quiet one.

Usage (one line in cmd.exe):
    python scripts/schedule_oracle.py --base outputs/sched/tau3 --oracle outputs/sched/tau1 --datasets uavdt visdrone
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from jmdst.data.io import iter_sequence_dirs, read_sequence
from jmdst.eval.io import filter_predictions_by_ignore, load_ground_truth, load_ignore_regions, load_mot_predictions
from jmdst.eval.metrics import _accumulate  # the evaluator's own per-frame matching (also applies the NumPy 2 shim)

# signal -> direction: +1 if larger means "more likely to need a detection"
SIGNALS = {
    "frames_since_result": +1,
    "newly_missed": +1,
    "missed_confirmed": +1,
    "camera_motion_px": +1,
    "tracking_conf_min": -1,
    "tracking_conf_mean": -1,
    "tracks": +1,
    "confirmed": +1,
}
QUANTILES = (0.1, 0.2, 0.33)


def frame_errors(gt: dict, pred: dict) -> dict[int, tuple[int, int, int]]:
    """{frame_id: (FN, FP, IDSW)} from motmetrics events."""

    events = _accumulate(gt, pred, 0.5).mot_events
    out: dict[int, list[int]] = {f: [0, 0, 0] for f in set(gt) | set(pred)}
    if len(events):
        for (frame_id, _event), kind in events["Type"].items():
            if kind == "MISS":
                out[frame_id][0] += 1
            elif kind == "FP":
                out[frame_id][1] += 1
            elif kind == "SWITCH":
                out[frame_id][2] += 1
    return {f: tuple(v) for f, v in out.items()}


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUC with ties counted half; nan when a class is empty."""

    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    values = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(values):  # average ranks over ties
        j = i
        while j + 1 < len(values) and values[j + 1] == values[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def capture(scores: np.ndarray, gain: np.ndarray, q: float) -> float:
    """Share of total positive gain in the top-q fraction of frames by score."""

    total = gain.clip(min=0).sum()
    if total <= 0:
        return float("nan")
    k = max(1, int(round(q * len(scores))))
    top = np.argsort(-scores, kind="mergesort")[:k]
    return float(gain[top].clip(min=0).sum() / total)


def load_dataset(base: Path, oracle: Path, unified_root: str, dataset: str, split: str) -> list[dict]:
    gt = load_ground_truth(unified_root, dataset, split)
    preds = {}
    for name, root in (("base", base), ("oracle", oracle)):
        p = load_mot_predictions(root / dataset / split)
        ignore = load_ignore_regions(unified_root, dataset, split)
        if ignore:
            p, _ = filter_predictions_by_ignore(p, gt, ignore)
        preds[name] = p
    rows = []
    for sequence_dir in iter_sequence_dirs(unified_root, dataset=dataset, split=split):
        seq = sequence_dir.name
        _info, records = read_sequence(sequence_dir)
        trace_path = base / dataset / split / "schedule" / f"{seq}.csv"
        if not trace_path.exists():
            raise SystemExit(f"{trace_path} missing: run the base with --schedule-trace")
        with open(trace_path, encoding="utf-8") as f:
            trace = list(csv.DictReader(f))
        if len(trace) != len(records):
            raise SystemExit(f"{seq}: trace has {len(trace)} rows for {len(records)} frames (offline runs only)")
        err_b = frame_errors(gt[seq], preds["base"].get(seq, {}))
        err_o = frame_errors(gt[seq], preds["oracle"].get(seq, {}))
        for record, t in zip(records, trace):  # offline: processed frame k is the k-th record
            fid = record.frame_id
            eb, eo = err_b.get(fid, (0, 0, 0)), err_o.get(fid, (0, 0, 0))
            rows.append({
                "dataset": dataset, "sequence": seq, "frame_id": fid, **t,
                "fn_base": eb[0], "fp_base": eb[1], "idsw_base": eb[2],
                "fn_oracle": eo[0], "fp_oracle": eo[1], "idsw_oracle": eo[2],
                "gap": sum(eb) - sum(eo), "gap_fn": eb[0] - eo[0],
                "gt": len(gt[seq].get(fid, [])),
            })
    return rows


def _value(row: dict, signal: str) -> float:
    v = row[signal]
    return float(v) if v not in ("", None) else float("nan")


def report(rows: list[dict], title: str) -> list[str]:
    track = [r for r in rows if r["decision"] == "0"]
    gap = np.array([r["gap"] for r in track], dtype=float)
    gap_fn = np.array([r["gap_fn"] for r in track], dtype=float)
    need, need_fn = gap > 0, gap_fn > 0
    rate = gap / np.maximum(np.array([r["gt"] for r in track], dtype=float), 1.0)
    need_rate = rate >= 0.1
    lines = [f"### {title}", "",
             f"{len(rows)} frames, {len(track)} on the tracking branch; "
             f"needed a detection: {100 * need.mean():.1f}% (any error), {100 * need_fn.mean():.1f}% (FN only), "
             f"{100 * need_rate.mean():.1f}% (gap >= 10% of objects); "
             f"mean gap {gap.mean():+.3f} errors/frame, positive part {gap.clip(min=0).sum():.0f} errors in total.", "",
             "| signal | AUC (any error) | AUC (FN) | AUC (per object) | "
             + " | ".join(f"capture@{q:g}" for q in QUANTILES) + " | per-object capture@0.33 | **within-sequence AUC** | missing |",
             "|---|---:|---:|---:|" + "---:|" * len(QUANTILES) + "---:|---:|---:|"]
    seqs = np.array([r["sequence"] for r in track])
    for signal, sign in SIGNALS.items():
        raw = np.array([_value(r, signal) for r in track])
        missing = np.isnan(raw)
        # A missing value means "no information": rank it below every observed one.
        s = np.where(missing, -np.inf, sign * np.nan_to_num(raw, nan=0.0))
        caps = " | ".join(f"{100 * capture(s, gap, q):.0f}%" for q in QUANTILES)
        per_seq = [(auc(s[seqs == q], need_rate[seqs == q]), int((seqs == q).sum())) for q in np.unique(seqs)]
        per_seq = [(a, n) for a, n in per_seq if not np.isnan(a)]
        within = sum(a * n for a, n in per_seq) / sum(n for _, n in per_seq) if per_seq else float("nan")
        lines.append(f"| {signal} | {auc(s, need):.3f} | {auc(s, need_fn):.3f} | {auc(s, need_rate):.3f} | {caps} | "
                     f"{100 * capture(s, rate, 0.33):.0f}% | **{within:.3f}** | {100 * missing.mean():.0f}% |")
    lines += ["", "Random selection: AUC 0.500, capture@q = q.", ""]
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="Fixed-tau run with --schedule-trace (e.g. outputs/sched/tau3).")
    parser.add_argument("--oracle", required=True, help="Detect-every-frame run (e.g. outputs/sched/tau1).")
    parser.add_argument("--datasets", nargs="+", default=["uavdt", "visdrone"])
    parser.add_argument("--split", default="val")
    parser.add_argument("--unified-root", default="data/unified")
    parser.add_argument("--out", default=None, help="Folder for oracle_frames.csv + oracle_report.md (default: <base>/oracle).")
    args = parser.parse_args(argv)

    base, oracle = PROJECT_ROOT / args.base, PROJECT_ROOT / args.oracle
    out = Path(args.out) if args.out else base / "oracle"
    out.mkdir(parents=True, exist_ok=True)
    all_rows, md = [], ["# Detection-need oracle: which signals predict it", "",
                        f"Base `{args.base}` (fixed schedule, traced) vs oracle `{args.oracle}` (detect every frame), "
                        f"{args.split} split, scored per frame with the evaluator's matching.", ""]
    for dataset in args.datasets:
        rows = load_dataset(base, oracle, args.unified_root, dataset, args.split)
        all_rows += rows
        md += report(rows, dataset)
    if len(args.datasets) > 1:
        md += report(all_rows, "all datasets")
    with open(out / "oracle_frames.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (out / "oracle_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"Per-frame table: {out / 'oracle_frames.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
