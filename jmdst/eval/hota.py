"""HOTA / DetA / AssA (paper Sec. 3.2 Eq. 13-15; Luiten et al. 2021).

HOTA(alpha) = sqrt(DetA(alpha) * AssA(alpha)), integrated (averaged) over a
range of localization thresholds alpha. No library in the environment provides
HOTA (motmetrics does not, TrackEval is not installed), so it is implemented
here and unit-tested against known cases.

Detection matching per frame is a Hungarian assignment that maximizes total
IoU, keeping only pairs with IoU >= alpha. Association accuracy is then
computed from the global co-occurrence of each (gt_id, pred_id) matched pair:

    DetA = |TP| / (|TP| + |FN| + |FP|)
    AssA = (1/|TP|) * sum over TP c of  TPA(c) / (TPA(c) + FNA(c) + FPA(c))
      TPA(c) = # frames the pair (gt(c), pred(c)) is matched together
      FNA(c) = (# frames gt(c) appears) - TPA(c)
      FPA(c) = (# frames pred(c) appears) - TPA(c)

IDs are made globally unique across sequences (prefixed by sequence name) so
identities never collide, then all frames are evaluated as one pool -- the
standard "combined" aggregation.

Two ways of matching boxes within a frame are available (``matching``):

* ``"iou"`` (default): the assignment that maximizes total IoU. Every HOTA
  number reported up to November 2026 uses it.
* ``"trackeval"``: the assignment of the reference implementation (TrackEval,
  Luiten et al. 2021, Sec. 5). Each candidate pair's IoU is first weighted by
  how consistently that ground-truth identity and that predicted identity
  overlap over the whole sequence, so that, where two assignments are almost
  equally good by IoU, the one that keeps identities together is chosen. It
  reproduces TrackEval's HOTA, DetA and AssA (``scripts/crosscheck_trackeval.py``).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from jmdst.tracking.matching import iou_xywh

from .io import FrameDict

DEFAULT_ALPHAS = np.arange(0.05, 1.0, 0.05)  # 0.05, 0.10, ..., 0.95 (19 thresholds)
HOTA_MATCHING_MODES = ("iou", "trackeval")


@dataclass
class HotaResult:
    hota: float
    deta: float
    assa: float
    per_alpha_hota: dict[float, float]


def _global_frames_pair(
    ground_truth: dict[str, FrameDict],
    predictions: dict[str, FrameDict],
) -> tuple[dict[int, list[tuple[str, np.ndarray]]], dict[int, list[tuple[str, np.ndarray]]]]:
    """Merge GT and predictions into two aligned global frame pools.

    Frame ids are offset per sequence so frames from different sequences never
    mix, and identities are prefixed by sequence name so they stay unique.

    The offset MUST be derived from the union of GT and prediction frames for
    each sequence and applied to both: deriving it independently desynchronizes
    the two streams whenever a sequence's frame range differs between them
    (e.g. a sequence with GT frames but an empty prediction file, which happens
    for VisDrone sequences that contain no vehicles at all).
    """

    gt_merged: dict[int, list[tuple[str, np.ndarray]]] = defaultdict(list)
    pred_merged: dict[int, list[tuple[str, np.ndarray]]] = defaultdict(list)

    offset = 0
    for seq_name in sorted(set(ground_truth) | set(predictions)):
        gt_frames = ground_truth.get(seq_name, {})
        pred_frames = predictions.get(seq_name, {})
        max_frame = max([*gt_frames.keys(), *pred_frames.keys()], default=0)

        for frame_id, objs in gt_frames.items():
            for track_id, box in objs:
                gt_merged[offset + frame_id].append((f"{seq_name}:{track_id}", box))
        for frame_id, objs in pred_frames.items():
            for track_id, box in objs:
                pred_merged[offset + frame_id].append((f"{seq_name}:{track_id}", box))

        offset += max_frame + 1
    return gt_merged, pred_merged


def _match_frame(gt_boxes: np.ndarray, pred_boxes: np.ndarray, alpha: float) -> list[tuple[int, int]]:
    """Hungarian match maximizing IoU; keep pairs with IoU >= alpha."""

    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return []
    iou = np.zeros((len(gt_boxes), len(pred_boxes)), dtype=np.float64)
    for g in range(len(gt_boxes)):
        iou[g] = iou_xywh(gt_boxes[g], pred_boxes)
    rows, cols = linear_sum_assignment(-iou)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if iou[r, c] >= alpha]


def _iou_matrix(gt_boxes: np.ndarray, pred_boxes: np.ndarray) -> np.ndarray:
    iou = np.zeros((len(gt_boxes), len(pred_boxes)), dtype=np.float64)
    for g in range(len(gt_boxes)):
        iou[g] = iou_xywh(gt_boxes[g], pred_boxes)
    return iou


def _compute_hota_trackeval_matching(
    gt_global: dict[int, list[tuple[str, np.ndarray]]],
    pred_global: dict[int, list[tuple[str, np.ndarray]]],
    all_frames: list[int],
    alphas: np.ndarray,
) -> HotaResult:
    """HOTA with the reference implementation's matching (see module docstring).

    Pass 1 accumulates, for every (ground-truth id, predicted id) pair, how
    much the two overlap over the whole sequence, and turns it into a Jaccard
    "global alignment score". Pass 2 matches each frame by maximizing
    alignment score times IoU, once, and then keeps the matched pairs whose
    IoU reaches each threshold alpha.
    """

    eps = np.finfo("float").eps
    gt_count: dict[str, int] = defaultdict(int)
    pred_count: dict[str, int] = defaultdict(int)
    potential: dict[tuple[str, str], float] = defaultdict(float)
    frames: list[tuple[list[str], list[str], np.ndarray | None]] = []

    for frame_id in all_frames:
        gt_objs = gt_global.get(frame_id, [])
        pred_objs = pred_global.get(frame_id, [])
        gt_ids = [i for i, _ in gt_objs]
        pred_ids = [i for i, _ in pred_objs]
        for gid in gt_ids:
            gt_count[gid] += 1
        for pid in pred_ids:
            pred_count[pid] += 1
        if not gt_ids or not pred_ids:
            frames.append((gt_ids, pred_ids, None))
            continue

        gt_boxes = np.array([b for _, b in gt_objs], dtype=np.float64).reshape(-1, 4)
        pred_boxes = np.array([b for _, b in pred_objs], dtype=np.float64).reshape(-1, 4)
        similarity = _iou_matrix(gt_boxes, pred_boxes)
        denominator = similarity.sum(0)[np.newaxis, :] + similarity.sum(1)[:, np.newaxis] - similarity
        for g, p in zip(*np.nonzero(similarity)):
            if denominator[g, p] > eps:
                potential[(gt_ids[g], pred_ids[p])] += similarity[g, p] / denominator[g, p]
        frames.append((gt_ids, pred_ids, similarity))

    n = len(alphas)
    tp = np.zeros(n, dtype=np.int64)
    fn = np.zeros(n, dtype=np.int64)
    fp = np.zeros(n, dtype=np.int64)
    pair_counts: list[dict[tuple[str, str], int]] = [defaultdict(int) for _ in range(n)]

    for gt_ids, pred_ids, similarity in frames:
        if similarity is None:
            fn += len(gt_ids)
            fp += len(pred_ids)
            continue
        score = np.zeros_like(similarity)
        for g, p in zip(*np.nonzero(similarity)):
            gid, pid = gt_ids[g], pred_ids[p]
            shared = potential[(gid, pid)]
            score[g, p] = shared / (gt_count[gid] + pred_count[pid] - shared) * similarity[g, p]
        rows, cols = linear_sum_assignment(-score)
        matched_similarity = similarity[rows, cols]
        for a, alpha in enumerate(alphas):
            keep = matched_similarity >= alpha - eps
            matches = int(np.count_nonzero(keep))
            tp[a] += matches
            fn[a] += len(gt_ids) - matches
            fp[a] += len(pred_ids) - matches
            for r, c in zip(rows[keep], cols[keep]):
                pair_counts[a][(gt_ids[r], pred_ids[c])] += 1

    per_alpha_hota: dict[float, float] = {}
    deta_sum = assa_sum = hota_sum = 0.0
    for a, alpha in enumerate(alphas):
        total = int(tp[a] + fn[a] + fp[a])
        deta = float(tp[a]) / total if total > 0 else 0.0
        ass_sum = 0.0
        for (gid, pid), tpa in pair_counts[a].items():
            ass_sum += tpa * tpa / (gt_count[gid] + pred_count[pid] - tpa)
        assa = ass_sum / float(tp[a]) if tp[a] > 0 else 0.0
        hota_alpha = float(np.sqrt(deta * assa))
        per_alpha_hota[float(alpha)] = hota_alpha
        deta_sum += deta
        assa_sum += assa
        hota_sum += hota_alpha

    return HotaResult(
        hota=hota_sum / n,
        deta=deta_sum / n,
        assa=assa_sum / n,
        per_alpha_hota=per_alpha_hota,
    )


def compute_hota(
    ground_truth: dict[str, FrameDict],
    predictions: dict[str, FrameDict],
    alphas: np.ndarray = DEFAULT_ALPHAS,
    matching: str = "iou",
) -> HotaResult:
    """Compute integrated HOTA/DetA/AssA over the given sequences.

    ``matching`` is ``"iou"`` (default, unchanged) or ``"trackeval"``; see the
    module docstring.
    """

    if matching not in HOTA_MATCHING_MODES:
        raise ValueError(f"matching must be one of {HOTA_MATCHING_MODES}, got {matching!r}.")

    gt_global, pred_global = _global_frames_pair(ground_truth, predictions)
    all_frames = sorted(set(gt_global) | set(pred_global))

    if matching == "trackeval":
        return _compute_hota_trackeval_matching(gt_global, pred_global, all_frames, alphas)

    per_alpha_hota: dict[float, float] = {}
    deta_sum = assa_sum = hota_sum = 0.0

    for alpha in alphas:
        tp = fn = fp = 0
        pair_count: dict[tuple[str, str], int] = defaultdict(int)
        gt_count: dict[str, int] = defaultdict(int)
        pred_count: dict[str, int] = defaultdict(int)

        for frame_id in all_frames:
            gt_objs = gt_global.get(frame_id, [])
            pred_objs = pred_global.get(frame_id, [])
            gt_ids = [i for i, _ in gt_objs]
            pred_ids = [i for i, _ in pred_objs]
            gt_boxes = np.array([b for _, b in gt_objs], dtype=np.float64).reshape(-1, 4)
            pred_boxes = np.array([b for _, b in pred_objs], dtype=np.float64).reshape(-1, 4)

            for gid in gt_ids:
                gt_count[gid] += 1
            for pid in pred_ids:
                pred_count[pid] += 1

            matches = _match_frame(gt_boxes, pred_boxes, alpha)
            matched_gt = {g for g, _ in matches}
            matched_pred = {p for _, p in matches}
            for g, p in matches:
                pair_count[(gt_ids[g], pred_ids[p])] += 1
            tp += len(matches)
            fn += len(gt_ids) - len(matched_gt)
            fp += len(pred_ids) - len(matched_pred)

        deta = tp / (tp + fn + fp) if (tp + fn + fp) > 0 else 0.0

        if tp > 0:
            ass_sum = 0.0
            for (gid, pid), tpa in pair_count.items():
                fna = gt_count[gid] - tpa
                fpa = pred_count[pid] - tpa
                a_c = tpa / (tpa + fna + fpa)
                ass_sum += tpa * a_c  # each of the tpa TP occurrences contributes a_c
            assa = ass_sum / tp
        else:
            assa = 0.0

        hota_alpha = float(np.sqrt(deta * assa))
        per_alpha_hota[float(alpha)] = hota_alpha
        deta_sum += deta
        assa_sum += assa
        hota_sum += hota_alpha

    n = len(alphas)
    return HotaResult(
        hota=hota_sum / n,
        deta=deta_sum / n,
        assa=assa_sum / n,
        per_alpha_hota=per_alpha_hota,
    )
