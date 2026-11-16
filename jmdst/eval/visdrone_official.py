"""The official VisDrone-MOT scoring rules (CLEAR MOT track), in Python.

A port of the evaluation in the VisDrone toolkit
(github.com/VisDrone/VisDrone2018-MOT-toolkit: ``evaluateTrackB.m``,
``eval/dropObjects.m``, ``eval/classEval.m``), which is what UAV tracking
papers mean by "the official VisDrone protocol". What it does, per sequence:

1. **Ignore regions.** Ground-truth rows of class 0 ("ignored regions") and
   class 11 ("others") are don't-care rectangles. Any ground-truth box and any
   result box with at least half of its area inside them is dropped
   (``drop_objects``, a line-by-line port of ``dropObjects.m``, including its
   pixel rounding).
2. **Clipping.** Result rows after the last frame that still has ground truth
   are dropped.
3. **One evaluation per class.** Ground truth and results are split by class
   and each class that has ground truth in the sequence is scored on its own
   (IoU 0.5). A van reported as a car is therefore a false positive for "car"
   and a miss for "van". Results of a class with no ground truth in the
   sequence are not scored at all.

The benchmark score pools the counts of every (sequence, class) evaluation:
MOTA from summed FP, FN and ID switches, IDF1 from summed identity matches.
It is not a mean of per-class scores, so frequent classes dominate.

The toolkit evaluates five classes: pedestrian, car, van, truck, bus. Our
system tracks the four vehicle classes, so ``VEHICLE_CLASSES`` is the default
here; a four-class score is not the published five-class number.

**Not validated against the MATLAB toolkit.** The toolkit ships no result
files and MATLAB is not available to us, so there is no reference output to
compare with. The CLEAR MOT and IDF1 code underneath is the same code that
reproduces the UAVDT paper's table (``scripts/score_uavdt_toolkit.py``), and
the VisDrone toolkit uses the same MOT devkit functions; what is specific to
this file is checked by unit tests on hand-made cases.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from jmdst.data.io import iter_sequence_dirs
from jmdst.data.schema import CLASS_NAMES, VISDRONE_CLASS_MAP

from .hota import HotaResult, compute_hota
from .io import FrameDict
from .metrics import ClearMotResult, evaluate_clearmot

# VisDrone category ids (column 8 of an annotation or result row).
OFFICIAL_CLASS_IDS = {"pedestrian": 1, "car": 4, "van": 5, "truck": 6, "bus": 9}
OFFICIAL_CLASSES = ("pedestrian", "car", "van", "truck", "bus")
VEHICLE_CLASSES = ("car", "van", "truck", "bus")
IGNORE_CLASS_IDS = (0, 11)

# Our class numbering (jmdst.data.schema.CLASS_NAMES) -> VisDrone category id.
UNIFIED_TO_VISDRONE = {
    CLASS_NAMES.index(name): source_id for source_id, name in VISDRONE_CLASS_MAP.items() if name in CLASS_NAMES
}

KEY_SEPARATOR = "|"


def _round_half_up(values: np.ndarray) -> np.ndarray:
    """MATLAB's ``round`` for the non-negative coordinates used here."""

    return np.floor(np.asarray(values, dtype=np.float64) + 0.5)


def read_rows(path: str | Path) -> np.ndarray:
    """Read a VisDrone annotation or result file as an (N, 10) float array.

    Columns: frame, id, left, top, width, height, score, category,
    truncation, occlusion. Short rows are padded with -1.
    """

    rows: list[list[float]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [float(value) for value in line.split(",")]
        parts = (parts + [-1.0] * 10)[:10]
        rows.append(parts)
    return np.array(rows, dtype=np.float64).reshape(-1, 10)


def drop_objects_many(
    row_sets: list[np.ndarray],
    ground_truth: np.ndarray,
    image_height: int,
    image_width: int,
) -> list[np.ndarray]:
    """``dropObjects.m`` applied to several row sets with one pass over the frames.

    For each set: rows of class 0 or 11 are removed, and so is every box with
    at least half of its (rounded) area inside the union of the frame's ignore
    rectangles. The union is rasterised to a pixel mask and measured with an
    integral image, as the toolkit does, so overlapping rectangles are not
    counted twice. Rows of frames below 1 are dropped, because the toolkit
    loops from frame 1.
    """

    height, width = int(image_height), int(image_width)
    ignore = ground_truth[np.isin(ground_truth[:, 7], IGNORE_CLASS_IDS)] if len(ground_truth) else ground_truth
    ignore_frames = {}
    for frame in np.unique(ignore[:, 0]) if len(ignore) else []:
        ignore_frames[int(frame)] = ignore[ignore[:, 0] == frame][:, 2:6]

    cleaned_sets = []
    prepared = []
    for rows in row_sets:
        rows = np.asarray(rows, dtype=np.float64).reshape(-1, 10)
        valid = ~np.isin(rows[:, 7], IGNORE_CLASS_IDS) & (rows[:, 0] >= 1)
        prepared.append(rows[valid])
        cleaned_sets.append(np.ones(int(valid.sum()), dtype=bool))

    frames_with_rows = set()
    for rows in prepared:
        frames_with_rows |= {int(f) for f in np.unique(rows[:, 0])}

    for frame in sorted(frames_with_rows & set(ignore_frames)):
        regions = np.maximum(1, _round_half_up(ignore_frames[frame])).astype(np.int64)
        mask = np.zeros((height, width), dtype=np.int32)
        for x, y, w, h in regions:
            mask[y - 1: min(height, y + h), x - 1: min(width, x + w)] = 1
        integral = mask.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)

        for rows, keep in zip(prepared, cleaned_sets):
            index = np.nonzero(rows[:, 0] == frame)[0]
            if len(index) == 0:
                continue
            pos = np.maximum(1, _round_half_up(rows[index, 2:6])).astype(np.int64)
            x = np.clip(pos[:, 0], 1, width)
            y = np.clip(pos[:, 1], 1, height)
            w, h = pos[:, 2], pos[:, 3]
            x2 = np.minimum(width, x + w)
            y2 = np.maximum(1, np.minimum(height, y + h))
            inside = (
                integral[y - 1, x - 1] + integral[y2 - 1, x2 - 1]
                - integral[y - 1, x2 - 1] - integral[y2 - 1, x - 1]
            )
            keep[index] = inside / (h * w) < 0.5

    return [rows[keep] for rows, keep in zip(prepared, cleaned_sets)]


def drop_objects(rows: np.ndarray, ground_truth: np.ndarray, image_height: int, image_width: int) -> np.ndarray:
    """``dropObjects.m`` for one row set. See ``drop_objects_many``."""

    return drop_objects_many([rows], ground_truth, image_height, image_width)[0]


def _frame_dict(rows: np.ndarray) -> FrameDict:
    frames: FrameDict = {}
    for row in rows:
        frames.setdefault(int(row[0]), []).append((int(row[1]), row[2:6].astype(np.float64)))
    return frames


@dataclass
class SequenceInput:
    """What the official evaluation reads for one sequence."""

    ground_truth: np.ndarray  # the raw annotation file, all classes, (N, 10)
    results: np.ndarray       # result rows with VisDrone category ids, (M, 10)
    image_height: int
    image_width: int


@dataclass
class VisDroneOfficialResult:
    overall: ClearMotResult
    hota: HotaResult
    per_class: dict[str, ClearMotResult]
    per_class_hota: dict[str, HotaResult]
    per_sequence_class: dict[str, ClearMotResult]
    classes: tuple[str, ...]
    counts: dict[str, int] = field(default_factory=dict)


def split_for_scoring(
    sequences: dict[str, SequenceInput],
    classes: tuple[str, ...] = VEHICLE_CLASSES,
) -> tuple[dict[str, FrameDict], dict[str, FrameDict], dict[str, int]]:
    """Apply the official preparation and split into (sequence, class) units.

    Returns ground truth and predictions keyed ``"<sequence>|<class>"``, one
    key per class that has ground truth in that sequence, and counts of what
    was dropped on the way.
    """

    unknown = sorted(set(classes) - set(OFFICIAL_CLASS_IDS))
    if unknown:
        raise ValueError(f"Not VisDrone tracking classes: {unknown}. Choose from {OFFICIAL_CLASSES}.")

    gt_units: dict[str, FrameDict] = {}
    pred_units: dict[str, FrameDict] = {}
    counts = {
        "gt_in_ignore_regions": 0,
        "results_in_ignore_regions": 0,
        "results_after_last_gt_frame": 0,
        "results_of_class_absent_from_sequence": 0,
        "results_of_other_classes": 0,
    }
    class_ids = [OFFICIAL_CLASS_IDS[name] for name in classes]

    for name in sorted(sequences):
        seq = sequences[name]
        gt_all = np.asarray(seq.ground_truth, dtype=np.float64).reshape(-1, 10)
        results = np.asarray(seq.results, dtype=np.float64).reshape(-1, 10)
        gt_clean, res_clean = drop_objects_many([gt_all, results], gt_all, seq.image_height, seq.image_width)

        gt_objects = int(np.count_nonzero(~np.isin(gt_all[:, 7], IGNORE_CLASS_IDS) & (gt_all[:, 0] >= 1)))
        counts["gt_in_ignore_regions"] += gt_objects - len(gt_clean)
        res_objects = int(np.count_nonzero(~np.isin(results[:, 7], IGNORE_CLASS_IDS) & (results[:, 0] >= 1)))
        counts["results_in_ignore_regions"] += res_objects - len(res_clean)

        if len(gt_clean) == 0:
            continue
        last_frame = gt_clean[:, 0].max()
        late = res_clean[:, 0] > last_frame
        counts["results_after_last_gt_frame"] += int(np.count_nonzero(late))
        res_clean = res_clean[~late]
        counts["results_of_other_classes"] += int(np.count_nonzero(~np.isin(res_clean[:, 7], class_ids)))

        for class_name, class_id in zip(classes, class_ids):
            gt_class = gt_clean[gt_clean[:, 7] == class_id]
            res_class = res_clean[res_clean[:, 7] == class_id]
            if len(gt_class) == 0:
                counts["results_of_class_absent_from_sequence"] += len(res_class)
                continue
            key = f"{name}{KEY_SEPARATOR}{class_name}"
            gt_units[key] = _frame_dict(gt_class)
            pred_units[key] = _frame_dict(res_class)
    return gt_units, pred_units, counts


def evaluate_visdrone_official(
    sequences: dict[str, SequenceInput],
    classes: tuple[str, ...] = VEHICLE_CLASSES,
    hota_matching: str = "trackeval",
    with_hota: bool = True,
) -> VisDroneOfficialResult:
    """Score result rows under the official VisDrone-MOT rules.

    HOTA is not part of the toolkit. It is computed here on the same
    (sequence, class) units, pooled the same way, so that a class mistake
    costs in HOTA exactly as it does in MOTA.
    """

    gt_units, pred_units, counts = split_for_scoring(sequences, classes)
    if not gt_units:
        raise ValueError("No ground truth of the evaluated classes was found.")

    empty_hota = HotaResult(hota=float("nan"), deta=float("nan"), assa=float("nan"), per_alpha_hota={})
    clear = evaluate_clearmot(gt_units, pred_units)
    overall = clear.pop("OVERALL")
    hota = compute_hota(gt_units, pred_units, matching=hota_matching) if with_hota else empty_hota

    per_class: dict[str, ClearMotResult] = {}
    per_class_hota: dict[str, HotaResult] = {}
    for class_name in classes:
        suffix = f"{KEY_SEPARATOR}{class_name}"
        gt_class = {key: value for key, value in gt_units.items() if key.endswith(suffix)}
        if not gt_class:
            continue
        pred_class = {key: pred_units[key] for key in gt_class}
        per_class[class_name] = evaluate_clearmot(gt_class, pred_class)["OVERALL"]
        per_class_hota[class_name] = (
            compute_hota(gt_class, pred_class, matching=hota_matching) if with_hota else empty_hota
        )

    return VisDroneOfficialResult(
        overall=overall,
        hota=hota,
        per_class=per_class,
        per_class_hota=per_class_hota,
        per_sequence_class=clear,
        classes=tuple(classes),
        counts=counts,
    )


def results_to_visdrone_rows(path: str | Path) -> np.ndarray:
    """Read one of our result files and put VisDrone category ids in column 8.

    Our files carry our own class numbering there (``run_jmdst.py
    --write-class``). A file written without it has -1 and cannot be scored
    per class.
    """

    rows = read_rows(path)
    if len(rows) == 0:
        return rows
    classes = rows[:, 7].astype(np.int64)
    if np.any(classes < 0):
        raise ValueError(
            f"{path}: result rows carry no class (eighth field is -1). "
            "Run scripts/run_jmdst.py with --write-class."
        )
    unknown = sorted(set(classes.tolist()) - set(UNIFIED_TO_VISDRONE))
    if unknown:
        raise ValueError(f"{path}: class ids {unknown} are not in {dict(enumerate(CLASS_NAMES))}.")
    rows[:, 7] = np.array([UNIFIED_TO_VISDRONE[c] for c in classes], dtype=np.float64)
    return rows


def load_sequence_inputs(
    unified_root: str | Path,
    split: str,
    results_dir: str | Path,
) -> dict[str, SequenceInput]:
    """Pair each VisDrone sequence's raw annotation file with our result file.

    The official rules need the original annotation file (ignore regions,
    every class, unclipped boxes), so it is read from the path the converter
    recorded in ``seqinfo.json``, not from the converted ground truth.
    """

    results_dir = Path(results_dir)
    inputs: dict[str, SequenceInput] = {}
    for sequence_dir in iter_sequence_dirs(unified_root, dataset="visdrone", split=split):
        info = json.loads((sequence_dir / "seqinfo.json").read_text(encoding="utf-8"))
        annotation = Path(info["source_annotation_path"])
        if not annotation.is_file():
            raise FileNotFoundError(f"{sequence_dir.name}: annotation file {annotation} not found.")
        result_path = results_dir / f"{sequence_dir.name}.txt"
        if not result_path.is_file():
            raise FileNotFoundError(f"No result file for sequence {sequence_dir.name} in {results_dir}.")
        inputs[sequence_dir.name] = SequenceInput(
            ground_truth=read_rows(annotation),
            results=results_to_visdrone_rows(result_path),
            image_height=int(info["image_height"]),
            image_width=int(info["image_width"]),
        )
    if not inputs:
        raise FileNotFoundError(f"No VisDrone sequences under {unified_root} for split {split!r}.")
    return inputs
