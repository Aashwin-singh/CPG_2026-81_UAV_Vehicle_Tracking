"""Helpers of the two Stage 0 checking scripts.

The scripts themselves need the UAVDT toolkit and a TrackEval clone, which
are not part of the repository, so only their pure helpers are tested here.
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jmdst.tracking.matching import iou_xywh
from scripts.crosscheck_trackeval import build_sequence_data, format_table
from scripts.score_uavdt_toolkit import DETECTORS, PUBLISHED, TRACKERS, format_report, summarise


def _box(x, y, w=20.0, h=20.0):
    return np.array([x, y, w, h], dtype=np.float64)


def _fake_trackeval():
    """Stands in for the one TrackEval routine ``build_sequence_data`` calls."""

    def box_ious(boxes1, boxes2, box_format="xywh"):
        out = np.zeros((len(boxes1), len(boxes2)))
        for row, box in enumerate(boxes1):
            if len(boxes2):
                out[row] = iou_xywh(box, boxes2)
        return out

    base = types.SimpleNamespace(_calculate_box_ious=box_ious)
    datasets = types.SimpleNamespace(_base_dataset=types.SimpleNamespace(_BaseDataset=base))
    return types.SimpleNamespace(datasets=datasets)


class PublishedTableTests(unittest.TestCase):
    def test_table_covers_every_detector_and_tracker(self) -> None:
        self.assertEqual(len(PUBLISHED), len(DETECTORS) * len(TRACKERS))
        for detector in DETECTORS:
            for tracker in TRACKERS:
                self.assertEqual(len(PUBLISHED[(detector, tracker)]), 6)

    def test_published_counts_are_consistent_with_published_mota(self) -> None:
        # MOTA = 1 - (FP + FN + IDs) / GT, with 340,906 ground-truth boxes on
        # the 20 official test sequences. A typing slip in the table would
        # show up here.
        for key, (_, mota, _, fp, fn, ids) in PUBLISHED.items():
            implied = (1.0 - (fp + fn + ids) / 340906) * 100
            self.assertAlmostEqual(implied, mota, delta=0.06, msg=str(key))

    def test_summary_reports_the_largest_difference_and_exact_rows(self) -> None:
        key = ("FRCNN", "DSORT")
        idf1, mota, motp, fp, fn, ids = PUBLISHED[key]
        rows = {key: {"IDF1": idf1 + 0.02, "MOTA": mota, "MOTP": motp, "FP": fp, "FN": fn + 3, "IDs": ids - 1}}
        summary = summarise(rows)
        self.assertEqual(summary["rows"], 1)
        self.assertEqual(summary["rows_exact"], {"FP": 1, "FN": 0, "IDs": 0})
        self.assertEqual(summary["largest_difference"]["FN"], 3)
        self.assertEqual(summary["largest_difference"]["IDs"], 1)
        self.assertAlmostEqual(summary["largest_difference"]["IDF1"], 0.02)

    def test_report_puts_our_number_beside_the_published_one(self) -> None:
        key = ("FRCNN", "SORT")
        rows = {key: {"IDF1": 43.7, "MOTA": 39.0, "MOTP": 74.3, "FP": 33041, "FN": 172632, "IDs": 2356}}
        report = format_report(rows, with_hota=False)
        self.assertIn("| FRCNN | SORT | 43.7 | 43.7 | 39.0 | 39.0 |", report)
        self.assertIn("| 33041 | 33037 |", report)


class TrackEvalDataTests(unittest.TestCase):
    def test_identities_are_renumbered_and_counts_are_right(self) -> None:
        gt = {1: [(40, _box(10, 10)), (41, _box(200, 10))], 2: [(41, _box(200, 12))]}
        pred = {1: [(7, _box(10, 10))], 3: [(9, _box(50, 50))]}
        data = build_sequence_data(_fake_trackeval(), gt, pred)

        self.assertEqual(data["num_timesteps"], 3)
        self.assertEqual(data["num_gt_ids"], 2)
        self.assertEqual(data["num_tracker_ids"], 2)
        self.assertEqual(data["num_gt_dets"], 3)
        self.assertEqual(data["num_tracker_dets"], 2)
        self.assertEqual([ids.tolist() for ids in data["gt_ids"]], [[0, 1], [1], []])
        self.assertEqual([ids.tolist() for ids in data["tracker_ids"]], [[0], [], [1]])

    def test_similarity_is_the_iou_of_each_pair(self) -> None:
        gt = {1: [(1, _box(10, 10)), (2, _box(200, 10))]}
        pred = {1: [(5, _box(10, 10)), (6, _box(205, 10))]}
        data = build_sequence_data(_fake_trackeval(), gt, pred)
        similarity = data["similarity_scores"][0]
        self.assertEqual(similarity.shape, (2, 2))
        self.assertAlmostEqual(similarity[0, 0], 1.0)
        self.assertAlmostEqual(similarity[1, 1], 15.0 / 25.0)
        self.assertAlmostEqual(similarity[0, 1], 0.0)

    def test_frames_without_boxes_on_one_side_have_empty_similarity(self) -> None:
        data = build_sequence_data(_fake_trackeval(), {1: [(1, _box(10, 10))]}, {})
        self.assertEqual(data["similarity_scores"][0].shape, (1, 0))

    def test_table_shows_the_difference(self) -> None:
        ours = {"HOTA": 50.123, "DetA": 41.251, "AssA": 61.563, "MOTA": 27.6, "MOTP": 78.5, "IDF1": 66.1,
                "IDs": 12, "FP": 100, "FN": 50}
        reference = dict(ours, HOTA=50.137, IDs=13)
        table = format_table(ours, reference)
        self.assertIn("-0.014", table)
        self.assertIn("-1", table.splitlines()[-3])




class SweepHelperTests(unittest.TestCase):
    """scripts/sweep_official_val.py: how a setting becomes commands and a table row."""

    def _args(self):
        return types.SimpleNamespace(
            yolo="det.pt", felnet="fel.pt", unified_root="data/unified_official", datasets=["uavdt", "visdrone"]
        )

    def test_setting_name_identifies_every_swept_value(self) -> None:
        from scripts.sweep_official_val import setting_name

        self.assertEqual(setting_name(0.35, 0.1, 640, 3), "conf0.35_low0.10_img640_tau3")
        self.assertNotEqual(setting_name(0.35, 0.1, 640, 3), setting_name(0.35, 0.1, 960, 3))

    def test_tracker_command_runs_the_validation_split_with_class_output(self) -> None:
        from scripts.sweep_official_val import run_command

        command = run_command(0.35, 0.1, 960, 2, self._args(), Path("out/x"))
        joined = " ".join(command)
        self.assertIn("--split val", joined)
        self.assertIn("--conf 0.35 --byte-low-conf 0.1 --imgsz 960 --tau 2", joined)
        for flag in ("--no-appearance", "--nsa", "--cmc", "--byte", "--write-class"):
            self.assertIn(flag, command)
        self.assertIn("--tracking-update predict", joined)
        self.assertNotIn("test", joined.replace("test_", ""))

    def test_each_dataset_is_scored_with_its_own_official_protocol(self) -> None:
        from scripts.sweep_official_val import evaluate_command

        uavdt = " ".join(evaluate_command("uavdt", Path("r"), Path("u.json"), "data/unified_official"))
        visdrone = " ".join(evaluate_command("visdrone", Path("r"), Path("v.json"), "data/unified_official"))
        self.assertIn("--protocol uavdt-official", uavdt)
        self.assertIn("--protocol visdrone-official", visdrone)
        for command in (uavdt, visdrone):
            self.assertIn("--hota-matching trackeval", command)
            self.assertIn("--split val", command)

    def test_table_row_shows_both_datasets(self) -> None:
        from scripts.sweep_official_val import TABLE_HEADER, table_row

        overall = {"MOTA": 0.761, "IDF1": 0.856, "HOTA": 0.647, "IDs": 29, "FP": 5793, "FN": 16426}
        row = table_row("conf0.55", {"uavdt": overall})
        self.assertIn("| conf0.55 | 76.1 | 85.6 | 64.7 | 29 | 5793 | 16426 | - |", row)
        self.assertEqual(row.count("|"), TABLE_HEADER[0].count("|"))


    def test_default_variant_is_the_shipping_configuration(self) -> None:
        from scripts.sweep_official_val import setting_name, variant_flags

        flags = variant_flags()
        self.assertEqual(sorted(flags), sorted(
            ["--no-appearance", "--nsa", "--cmc", "--byte", "--tracking-update", "predict", "--write-class"]
        ))
        # Folder names of earlier sweeps stay valid: no suffix for the shipping variant.
        self.assertEqual(setting_name(0.55, 0.1, 960, 3, {"update": "predict"}), "conf0.55_low0.10_img960_tau3")

    def test_ablation_variants_change_one_thing_and_are_named_for_it(self) -> None:
        from scripts.sweep_official_val import setting_name, variant_flags

        felnet = variant_flags({"update": "felnet"})
        self.assertIn("felnet", felnet)
        self.assertNotIn("predict", felnet)
        self.assertEqual(setting_name(0.55, 0.1, 960, 3, {"update": "felnet"}), "conf0.55_low0.10_img960_tau3_upd-felnet")

        appearance = variant_flags({"appearance": True})
        self.assertNotIn("--no-appearance", appearance)
        self.assertTrue(setting_name(0.55, 0.1, 960, 3, {"appearance": True}).endswith("_appearance"))

        for dropped in ("nsa", "cmc", "byte"):
            flags = variant_flags({"drop": dropped})
            self.assertNotIn(f"--{dropped}", flags)
            self.assertEqual(len([f for f in ("--nsa", "--cmc", "--byte") if f in flags]), 2)
            self.assertTrue(setting_name(0.55, 0.1, 960, 3, {"drop": dropped}).endswith(f"_no-{dropped}"))

    def test_settings_combine_numbers_and_add_one_row_per_dropped_component(self) -> None:
        from scripts.sweep_official_val import all_settings

        args = types.SimpleNamespace(
            conf=[0.45, 0.55], byte_low_conf=[0.1], imgsz=[960], tau=[3],
            tracking_update=["predict", "felnet"], appearance=["off"], drop=["cmc", "byte"],
        )
        settings = all_settings(args)
        self.assertEqual(len(settings), 2 * 2 + 2)
        self.assertEqual([s[4]["drop"] for s in settings[-2:]], ["cmc", "byte"])
        self.assertTrue(all(s[0] == 0.45 and s[4]["update"] == "predict" for s in settings[-2:]))

    def test_weak_band_above_the_threshold_is_skipped(self) -> None:
        from scripts.sweep_official_val import all_settings

        args = types.SimpleNamespace(
            conf=[0.25, 0.55], byte_low_conf=[0.4], imgsz=[640], tau=[3],
            tracking_update=["predict"], appearance=["off"], drop=[],
        )
        self.assertEqual([s[0] for s in all_settings(args)], [0.55])

    def test_six_video_mota_leaves_out_the_4k_video(self) -> None:
        from scripts.sweep_official_val import VISDRONE_OUTLIER, mota_without, table_row

        per_sequence = {
            "a": {"FP": 10, "FN": 20, "IDs": 0, "GT": 100},
            VISDRONE_OUTLIER: {"FP": 50, "FN": 150, "IDs": 0, "GT": 100},
        }
        self.assertAlmostEqual(mota_without(per_sequence), 0.70)
        self.assertIsNone(mota_without(None))
        overall = {"MOTA": -0.15, "IDF1": 0.5, "HOTA": 0.4, "IDs": 0, "FP": 60, "FN": 170}
        row = table_row("x", {"visdrone": overall, "visdrone_per_sequence": per_sequence})
        self.assertTrue(row.rstrip().endswith("| 70.0 | - | - |"))


if __name__ == "__main__":
    unittest.main()
