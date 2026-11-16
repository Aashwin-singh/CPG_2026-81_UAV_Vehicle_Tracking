"""The official VisDrone-MOT scoring rules (jmdst/eval/visdrone_official.py).

There is no reference output to compare with (the toolkit ships no result
files and we have no MATLAB), so each rule of the toolkit is checked here on a
small hand-made case whose answer can be worked out on paper.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from jmdst.eval.visdrone_official import (
    UNIFIED_TO_VISDRONE,
    SequenceInput,
    drop_objects,
    drop_objects_many,
    evaluate_visdrone_official,
    load_sequence_inputs,
    read_rows,
    results_to_visdrone_rows,
    split_for_scoring,
)

CAR, VAN, TRUCK, BUS, PEDESTRIAN, IGNORED, OTHERS = 4, 5, 6, 9, 1, 0, 11
H, W = 200, 400


def row(frame, track, x, y, w, h, category, score=1):
    return [frame, track, x, y, w, h, score, category, 0, 0]


def rows(*items):
    return np.array(items, dtype=np.float64).reshape(-1, 10)


def one_sequence(ground_truth, results, name="seq"):
    return {name: SequenceInput(rows(*ground_truth), rows(*results), H, W)}


class DropObjectsTests(unittest.TestCase):
    def test_ignore_and_others_rows_are_removed(self) -> None:
        gt = rows(row(1, 1, 10, 10, 20, 20, CAR), row(1, 0, 300, 100, 50, 50, IGNORED), row(1, 9, 5, 150, 10, 10, OTHERS))
        kept = drop_objects(gt, gt, H, W)
        self.assertEqual(kept[:, 7].tolist(), [CAR])

    def test_box_inside_an_ignore_region_is_dropped(self) -> None:
        gt = rows(row(1, 0, 100, 50, 100, 100, IGNORED))
        det = rows(row(1, 7, 120, 70, 20, 20, CAR), row(1, 8, 300, 20, 20, 20, CAR))
        kept = drop_objects(det, gt, H, W)
        self.assertEqual(kept[:, 1].tolist(), [8])

    def test_half_inside_is_dropped_and_less_than_half_is_kept(self) -> None:
        # Region covers pixel columns 100..200. The toolkit measures a box over
        # columns x+1 .. x+w, so a 20-wide box at x=190 has columns 191..210,
        # 10 of them inside: exactly half, which is dropped. One pixel further
        # right (x=191) leaves 9 of 20 inside: kept.
        gt = rows(row(1, 0, 100, 50, 100, 100, IGNORED))
        det = rows(row(1, 1, 190, 80, 20, 20, CAR), row(1, 2, 191, 80, 20, 20, CAR))
        kept = drop_objects(det, gt, H, W)
        self.assertEqual(kept[:, 1].tolist(), [2])

    def test_overlapping_regions_are_not_counted_twice(self) -> None:
        # Two identical regions each cover 8 of the box's 20 columns. Summing
        # them would give 16 of 20 (dropped); their union is 8 of 20 (kept).
        region = row(1, 0, 100, 50, 100, 100, IGNORED)
        gt = rows(region, region)
        det = rows(row(1, 1, 192, 80, 20, 20, CAR))
        self.assertEqual(len(drop_objects(det, gt, H, W)), 1)

    def test_regions_apply_only_to_their_own_frame(self) -> None:
        gt = rows(row(2, 0, 100, 50, 100, 100, IGNORED))
        det = rows(row(1, 1, 120, 70, 20, 20, CAR), row(2, 1, 120, 70, 20, 20, CAR))
        kept = drop_objects(det, gt, H, W)
        self.assertEqual(kept[:, 0].tolist(), [1])

    def test_frames_below_one_are_dropped(self) -> None:
        det = rows(row(0, 1, 10, 10, 20, 20, CAR), row(1, 1, 10, 10, 20, 20, CAR))
        kept = drop_objects(det, rows(), H, W)
        self.assertEqual(kept[:, 0].tolist(), [1])

    def test_several_sets_are_filtered_alike(self) -> None:
        gt = rows(row(1, 0, 100, 50, 100, 100, IGNORED), row(1, 1, 120, 70, 20, 20, CAR), row(1, 2, 300, 20, 20, 20, CAR))
        det = rows(row(1, 7, 121, 70, 20, 20, CAR), row(1, 8, 301, 20, 20, 20, CAR))
        gt_kept, det_kept = drop_objects_many([gt, det], gt, H, W)
        self.assertEqual(gt_kept[:, 1].tolist(), [2])
        self.assertEqual(det_kept[:, 1].tolist(), [8])

    def test_box_at_the_image_border_does_not_fail(self) -> None:
        gt = rows(row(1, 0, 350, 150, 80, 80, IGNORED))
        det = rows(row(1, 1, 380, 180, 40, 40, CAR), row(1, 2, -5, -5, 30, 30, CAR))
        kept = drop_objects(det, gt, H, W)
        self.assertIn(2.0, kept[:, 1].tolist())


class PerClassScoringTests(unittest.TestCase):
    def test_perfect_results_score_one_in_every_class(self) -> None:
        gt = [row(f, 1, 10 + f, 10, 20, 20, CAR) for f in (1, 2, 3)] + [row(f, 2, 200, 50, 30, 20, BUS) for f in (1, 2, 3)]
        result = evaluate_visdrone_official(one_sequence(gt, gt))
        self.assertAlmostEqual(result.overall.mota, 1.0)
        self.assertAlmostEqual(result.overall.idf1, 1.0)
        self.assertAlmostEqual(result.hota.hota, 1.0)
        self.assertEqual(set(result.per_class), {"car", "bus"})
        self.assertEqual(result.overall.num_objects, 6)

    def test_wrong_class_is_a_false_positive_and_a_miss(self) -> None:
        # One van, tracked perfectly but reported as a car, beside a real car.
        gt = [row(f, 1, 10, 10, 20, 20, CAR) for f in (1, 2)] + [row(f, 2, 200, 50, 30, 20, VAN) for f in (1, 2)]
        res = [row(f, 1, 10, 10, 20, 20, CAR) for f in (1, 2)] + [row(f, 2, 200, 50, 30, 20, CAR) for f in (1, 2)]
        result = evaluate_visdrone_official(one_sequence(gt, res))
        self.assertEqual(result.per_class["car"].false_positives, 2)
        self.assertEqual(result.per_class["car"].false_negatives, 0)
        self.assertEqual(result.per_class["van"].false_negatives, 2)
        self.assertEqual(result.per_class["van"].false_positives, 0)
        # Pooled: 4 boxes, 2 FP + 2 FN -> MOTA 0, although every box is right.
        self.assertAlmostEqual(result.overall.mota, 0.0)
        self.assertEqual(result.overall.num_objects, 4)

    def test_overall_pools_counts_instead_of_averaging_classes(self) -> None:
        # 10 car boxes all found; 2 truck boxes both missed.
        gt = [row(f, 1, 10, 10, 20, 20, CAR) for f in range(1, 11)] + [row(f, 2, 200, 50, 30, 20, TRUCK) for f in (1, 2)]
        res = [row(f, 1, 10, 10, 20, 20, CAR) for f in range(1, 11)]
        result = evaluate_visdrone_official(one_sequence(gt, res))
        self.assertAlmostEqual(result.per_class["car"].mota, 1.0)
        self.assertAlmostEqual(result.per_class["truck"].mota, 0.0)
        self.assertAlmostEqual(result.overall.mota, 1.0 - 2 / 12)  # not the mean, 0.5

    def test_results_of_a_class_absent_from_the_sequence_are_not_scored(self) -> None:
        gt = [row(f, 1, 10, 10, 20, 20, CAR) for f in (1, 2)]
        res = [row(f, 1, 10, 10, 20, 20, CAR) for f in (1, 2)] + [row(f, 5, 300, 100, 30, 20, BUS) for f in (1, 2)]
        inputs = one_sequence(gt, res)
        result = evaluate_visdrone_official(inputs)
        self.assertAlmostEqual(result.overall.mota, 1.0)
        self.assertEqual(result.overall.false_positives, 0)
        self.assertEqual(result.counts["results_of_class_absent_from_sequence"], 2)

    def test_class_presence_is_decided_per_sequence(self) -> None:
        # The same stray bus results count where the sequence has bus ground truth.
        a = one_sequence(
            [row(1, 1, 10, 10, 20, 20, CAR)],
            [row(1, 1, 10, 10, 20, 20, CAR), row(1, 5, 300, 100, 30, 20, BUS)],
            name="a",
        )
        b = one_sequence(
            [row(1, 1, 10, 10, 20, 20, CAR), row(1, 2, 50, 150, 30, 20, BUS)],
            [row(1, 1, 10, 10, 20, 20, CAR), row(1, 5, 300, 100, 30, 20, BUS)],
            name="b",
        )
        result = evaluate_visdrone_official({**a, **b})
        self.assertEqual(result.per_class["bus"].false_positives, 1)
        self.assertEqual(result.per_class["bus"].false_negatives, 1)
        self.assertEqual(set(result.per_sequence_class), {"a|car", "b|car", "b|bus"})

    def test_results_after_the_last_ground_truth_frame_are_clipped(self) -> None:
        gt = [row(f, 1, 10, 10, 20, 20, CAR) for f in (1, 2)]
        res = [row(f, 1, 10, 10, 20, 20, CAR) for f in (1, 2, 3, 4)]
        result = evaluate_visdrone_official(one_sequence(gt, res))
        self.assertEqual(result.overall.false_positives, 0)
        self.assertEqual(result.counts["results_after_last_gt_frame"], 2)

    def test_last_frame_counts_ground_truth_of_every_class(self) -> None:
        # A pedestrian is annotated in frame 3, so frame 3 is inside the
        # sequence and a car result there is a false positive, not clipped.
        gt = [row(f, 1, 10, 10, 20, 20, CAR) for f in (1, 2)] + [row(3, 9, 300, 100, 8, 16, PEDESTRIAN)]
        res = [row(f, 1, 10, 10, 20, 20, CAR) for f in (1, 2, 3)]
        result = evaluate_visdrone_official(one_sequence(gt, res))
        self.assertEqual(result.overall.false_positives, 1)

    def test_ground_truth_inside_an_ignore_region_is_not_a_miss(self) -> None:
        gt = [row(1, 0, 100, 50, 100, 100, IGNORED), row(1, 1, 120, 70, 20, 20, CAR), row(1, 2, 300, 20, 20, 20, CAR)]
        res = [row(1, 8, 300, 20, 20, 20, CAR)]
        result = evaluate_visdrone_official(one_sequence(gt, res))
        self.assertEqual(result.overall.num_objects, 1)
        self.assertEqual(result.overall.false_negatives, 0)
        self.assertEqual(result.counts["gt_in_ignore_regions"], 1)

    def test_result_inside_an_ignore_region_is_not_a_false_positive(self) -> None:
        gt = [row(1, 0, 100, 50, 100, 100, IGNORED), row(1, 2, 300, 20, 20, 20, CAR)]
        res = [row(1, 8, 300, 20, 20, 20, CAR), row(1, 9, 120, 70, 20, 20, CAR)]
        result = evaluate_visdrone_official(one_sequence(gt, res))
        self.assertEqual(result.overall.false_positives, 0)
        self.assertEqual(result.counts["results_in_ignore_regions"], 1)

    def test_identity_switch_is_counted_within_its_class(self) -> None:
        gt = [row(f, 1, 10 + f, 10, 20, 20, CAR) for f in range(1, 7)]
        res = [row(f, 1 if f <= 3 else 2, 10 + f, 10, 20, 20, CAR) for f in range(1, 7)]
        result = evaluate_visdrone_official(one_sequence(gt, res))
        self.assertEqual(result.per_class["car"].id_switches, 1)
        self.assertAlmostEqual(result.per_class["car"].idf1, 0.5)

    def test_pedestrians_are_scored_only_when_asked(self) -> None:
        gt = [row(1, 1, 10, 10, 20, 20, CAR), row(1, 2, 300, 100, 8, 16, PEDESTRIAN)]
        res = [row(1, 1, 10, 10, 20, 20, CAR)]
        vehicles = evaluate_visdrone_official(one_sequence(gt, res))
        self.assertAlmostEqual(vehicles.overall.mota, 1.0)
        five = evaluate_visdrone_official(
            one_sequence(gt, res), classes=("pedestrian", "car", "van", "truck", "bus")
        )
        self.assertEqual(five.overall.false_negatives, 1)
        self.assertEqual(five.overall.num_objects, 2)

    def test_unknown_class_name_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            split_for_scoring(one_sequence([row(1, 1, 10, 10, 20, 20, CAR)], []), classes=("motor",))


class PerSequenceCountTests(unittest.TestCase):
    def test_classes_of_a_sequence_are_pooled(self) -> None:
        import sys

        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from scripts.evaluate import per_sequence_counts

        a = one_sequence(
            [row(f, 1, 10, 10, 20, 20, CAR) for f in (1, 2)] + [row(f, 2, 200, 50, 30, 20, VAN) for f in (1, 2)],
            [row(f, 1, 10, 10, 20, 20, CAR) for f in (1, 2)] + [row(f, 2, 200, 50, 30, 20, CAR) for f in (1, 2)],
            name="a",
        )
        b = one_sequence([row(1, 1, 10, 10, 20, 20, CAR)], [row(1, 1, 10, 10, 20, 20, CAR)], name="b")
        result = evaluate_visdrone_official({**a, **b}, with_hota=False)
        pooled = per_sequence_counts(result.per_sequence_class)
        self.assertEqual(set(pooled), {"a", "b"})
        self.assertEqual({k: pooled["a"][k] for k in ("FP", "FN", "IDs", "GT")}, {"FP": 2, "FN": 2, "IDs": 0, "GT": 4})
        self.assertAlmostEqual(pooled["a"]["MOTA"], 0.0)
        self.assertAlmostEqual(pooled["b"]["MOTA"], 1.0)


class ResultFileTests(unittest.TestCase):
    def test_our_class_numbers_map_to_visdrone_categories(self) -> None:
        self.assertEqual(UNIFIED_TO_VISDRONE, {0: CAR, 1: VAN, 2: TRUCK, 3: BUS})

    def test_result_file_classes_are_converted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seq.txt"
            path.write_text("1,3,10.00,10.00,20.00,20.00,0.9000,0,-1,-1\n2,4,50.00,10.00,30.00,20.00,0.8000,3,-1,-1\n", encoding="utf-8")
            converted = results_to_visdrone_rows(path)
            self.assertEqual(converted[:, 7].tolist(), [CAR, BUS])
            self.assertEqual(converted[:, 1].tolist(), [3, 4])

    def test_result_file_without_classes_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seq.txt"
            path.write_text("1,3,10.00,10.00,20.00,20.00,0.9000,-1,-1,-1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                results_to_visdrone_rows(path)

    def test_empty_result_file_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "seq.txt"
            path.write_text("", encoding="utf-8")
            self.assertEqual(results_to_visdrone_rows(path).shape, (0, 10))
            self.assertEqual(read_rows(path).shape, (0, 10))

    def test_inputs_pair_the_original_annotation_with_our_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotation = root / "raw" / "uav1.txt"
            annotation.parent.mkdir()
            annotation.write_text("1,1,10,10,20,20,1,4,0,0\n1,0,300,100,50,50,0,0,0,0\n", encoding="utf-8")
            seq_dir = root / "unified" / "visdrone" / "val" / "uav1"
            seq_dir.mkdir(parents=True)
            (seq_dir / "seqinfo.json").write_text(
                json.dumps({
                    "dataset": "visdrone", "split": "val", "sequence": "uav1", "frame_count": 1,
                    "image_width": W, "image_height": H,
                    "source_annotation_path": annotation.as_posix(),
                }),
                encoding="utf-8",
            )
            (seq_dir / "annotations.jsonl").write_text("", encoding="utf-8")
            results = root / "results"
            results.mkdir()
            (results / "uav1.txt").write_text("1,5,10.00,10.00,20.00,20.00,0.9000,0,-1,-1\n", encoding="utf-8")

            inputs = load_sequence_inputs(root / "unified", "val", results)
            self.assertEqual(set(inputs), {"uav1"})
            self.assertEqual(inputs["uav1"].ground_truth.shape, (2, 10))
            self.assertEqual((inputs["uav1"].image_height, inputs["uav1"].image_width), (H, W))
            result = evaluate_visdrone_official(inputs)
            self.assertAlmostEqual(result.overall.mota, 1.0)

            (results / "uav1.txt").unlink()
            with self.assertRaises(FileNotFoundError):
                load_sequence_inputs(root / "unified", "val", results)


if __name__ == "__main__":
    unittest.main()
