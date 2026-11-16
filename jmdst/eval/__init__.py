"""Tracking evaluation (Phase 10): CLEAR MOT + IDF1 + HOTA."""

from .hota import HotaResult, compute_hota
from .io import (
    apply_uavdt_official_protocol,
    clip_predictions_to_gt_frames,
    filter_predictions_by_ignore,
    filter_predictions_contained_in_ignore,
    load_ground_truth,
    load_ignore_regions,
    load_mot_predictions,
)
from .metrics import ClearMotResult, evaluate_clearmot

__all__ = [
    "load_ground_truth",
    "load_mot_predictions",
    "load_ignore_regions",
    "filter_predictions_by_ignore",
    "filter_predictions_contained_in_ignore",
    "clip_predictions_to_gt_frames",
    "apply_uavdt_official_protocol",
    "evaluate_clearmot",
    "ClearMotResult",
    "compute_hota",
    "HotaResult",
]
