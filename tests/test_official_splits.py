"""Official split lists and the converter options the official data root uses."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jmdst.data.converters import convert_uavdt, convert_visdrone
from jmdst.data.io import read_sequence
from scripts.make_official_splits import (
    UAVDT_OFFICIAL_TEST,
    check_disjoint,
    overlap_with_old_splits,
    uavdt_official_splits,
    visdrone_official_splits,
)


def _image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 180), (40, 50, 60)).save(path)


def _uavdt_pool() -> list[str]:
    extra = [f"M9{index:03d}" for index in range(30)]
    return sorted([*UAVDT_OFFICIAL_TEST, *extra])


class OfficialSplitTests(unittest.TestCase):
    def test_uavdt_test_set_is_the_official_twenty(self) -> None:
        splits = uavdt_official_splits(_uavdt_pool(), val_count=5, seed=42)
        self.assertEqual(len(UAVDT_OFFICIAL_TEST), 20)
        self.assertEqual(splits["test"], sorted(UAVDT_OFFICIAL_TEST))
        self.assertEqual(len(splits["train"]), 25)
        self.assertEqual(len(splits["val"]), 5)
        check_disjoint(splits)

    def test_uavdt_validation_comes_from_training_sequences_only(self) -> None:
        splits = uavdt_official_splits(_uavdt_pool(), val_count=5, seed=42)
        self.assertFalse(set(splits["val"]) & set(UAVDT_OFFICIAL_TEST))
        self.assertFalse(set(splits["train"]) & set(UAVDT_OFFICIAL_TEST))

    def test_uavdt_split_is_reproducible_and_seed_dependent(self) -> None:
        first = uavdt_official_splits(_uavdt_pool(), val_count=5, seed=42)
        again = uavdt_official_splits(_uavdt_pool(), val_count=5, seed=42)
        other = uavdt_official_splits(_uavdt_pool(), val_count=5, seed=7)
        self.assertEqual(first, again)
        self.assertNotEqual(first["val"], other["val"])

    def test_missing_official_test_sequence_is_an_error(self) -> None:
        pool = [name for name in _uavdt_pool() if name != "M0203"]
        with self.assertRaises(ValueError):
            uavdt_official_splits(pool, val_count=5, seed=42)

    def test_check_disjoint_rejects_a_shared_sequence(self) -> None:
        with self.assertRaises(ValueError):
            check_disjoint({"train": ["a", "b"], "val": ["c"], "test": ["b"]})

    def test_visdrone_splits_follow_the_official_folders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            layout = {"train": ["s1", "s2"], "val": ["s3"], "test-dev": ["s4"]}
            for folder, names in layout.items():
                for name in names:
                    (root / f"VisDrone2019-MOT-{folder}" / "sequences" / name).mkdir(parents=True)
            splits = visdrone_official_splits(root)
            self.assertEqual(splits, {"train": ["s1", "s2"], "val": ["s3"], "test": ["s4"]})

    def test_overlap_report_reads_all_old_files_of_a_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp)
            (old / "visdrone_train_from-train.txt").write_text("a\nb\n", encoding="utf-8")
            (old / "visdrone_train_from-test-dev.txt").write_text("t1\n", encoding="utf-8")
            (old / "visdrone_val_from-val.txt").write_text("c\n", encoding="utf-8")
            (old / "visdrone_test_from-test-dev.txt").write_text("t2\n", encoding="utf-8")
            overlap = overlap_with_old_splits(old, "visdrone", ["t1", "t2", "t3"])
            self.assertEqual(overlap, {"train": ["t1"], "val": [], "test": ["t2"]})

    def test_committed_lists_have_the_official_sizes(self) -> None:
        folder = PROJECT_ROOT / "configs" / "splits" / "official"
        expected = {
            "visdrone_train": 56, "visdrone_val": 7, "visdrone_test": 17,
            "uavdt_train": 25, "uavdt_val": 5, "uavdt_test": 20,
        }
        for name, count in expected.items():
            lines = (folder / f"{name}.txt").read_text(encoding="utf-8").split()
            self.assertEqual(len(lines), count, name)
            self.assertEqual(len(set(lines)), count, name)
        uavdt_test = (folder / "uavdt_test.txt").read_text(encoding="utf-8").split()
        self.assertEqual(uavdt_test, sorted(UAVDT_OFFICIAL_TEST))


def _make_uavdt_source(root: Path) -> Path:
    """Two frames; a car, a truck, and a car the MOT ground truth leaves out."""

    source = root / "uavdt_src"
    gt_dir = source / "GT"
    gt_dir.mkdir(parents=True)
    whole, mot = [], []
    for frame in (1, 2):
        _image(source / "UAV-benchmark-M" / "M0101" / f"img{frame:06d}.jpg")
        whole.append(f"{frame},1,70,88,40,20,1,1,1\n")   # car, scored
        whole.append(f"{frame},2,190,42,54,30,1,1,2\n")  # truck, scored
        whole.append(f"{frame},3,0,100,30,20,3,1,1\n")   # car partly out of view, not scored
        mot.append(f"{frame},1,70,88,40,20,1,1,-1\n")
        mot.append(f"{frame},2,190,42,54,30,1,1,-1\n")
    mot.append("2,4,10,10,20,20,0,1,-1\n")  # flagged 0: the toolkit ignores it
    whole.append("2,4,10,10,20,20,1,1,1\n")
    (gt_dir / "M0101_gt_whole.txt").write_text("".join(whole), encoding="utf-8")
    (gt_dir / "M0101_gt.txt").write_text("".join(mot), encoding="utf-8")
    (gt_dir / "M0101_gt_ignore.txt").write_text("1,1,300,10,50,50,1,-1,-1\n", encoding="utf-8")
    return source


def _make_visdrone_source(root: Path) -> Path:
    source = root / "visdrone_src"
    ann_dir = source / "VisDrone2019-MOT-train" / "annotations"
    ann_dir.mkdir(parents=True)
    lines = []
    for frame in (1, 2):
        _image(source / "VisDrone2019-MOT-train" / "sequences" / "uav1" / f"{frame:07d}.jpg")
        lines.append(f"{frame},1,40,50,42,24,1,4,0,0\n")      # car
        lines.append(f"{frame},0,200,10,60,40,0,0,0,0\n")     # ignored region
    lines.append("2,9,10,120,30,30,0,11,0,0\n")               # "others", frame 2 only
    (ann_dir / "uav1.txt").write_text("".join(lines), encoding="utf-8")
    return source


class OfficialGroundTruthConverterTests(unittest.TestCase):
    def test_uavdt_mot_source_keeps_only_scored_boxes_with_their_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _make_uavdt_source(root)
            converted = convert_uavdt(source, root / "out", split="test", car_only=False, gt_source="mot")
            info, records = read_sequence(converted[0])
            self.assertTrue(info.source_annotation_path.endswith("M0101_gt_whole.txt"))
            for record in records:
                self.assertEqual({obj.track_id for obj in record.objects}, {1, 2})
                self.assertEqual({obj.class_name for obj in record.objects}, {"car", "truck"})
            self.assertTrue((converted[0] / "ignore_regions.jsonl").is_file())

    def test_uavdt_whole_source_is_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _make_uavdt_source(root)
            converted = convert_uavdt(source, root / "out", split="train", car_only=False)
            _, records = read_sequence(converted[0])
            self.assertEqual({obj.track_id for obj in records[0].objects}, {1, 2, 3})
            self.assertEqual({obj.track_id for obj in records[1].objects}, {1, 2, 3, 4})

    def test_uavdt_mot_source_needs_the_mot_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _make_uavdt_source(root)
            (source / "GT" / "M0101_gt.txt").unlink()
            with self.assertRaises(FileNotFoundError):
                convert_uavdt(source, root / "out", split="test", gt_source="mot")

    def test_uavdt_unknown_source_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _make_uavdt_source(root)
            with self.assertRaises(ValueError):
                convert_uavdt(source, root / "out", split="test", gt_source="other")

    def test_visdrone_ignore_regions_are_written_only_on_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _make_visdrone_source(root)

            plain = convert_visdrone(source, root / "plain", split="train")
            self.assertFalse((plain[0] / "ignore_regions.jsonl").exists())

            kept = convert_visdrone(source, root / "kept", split="train", keep_ignore_regions=True)
            rows = [
                json.loads(line)
                for line in (kept[0] / "ignore_regions.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(rows[0], {"frame_id": 1, "regions_xywh": [[200.0, 10.0, 60.0, 40.0]]})
            self.assertEqual(
                rows[1],
                {"frame_id": 2, "regions_xywh": [[200.0, 10.0, 60.0, 40.0], [10.0, 120.0, 30.0, 30.0]]},
            )

            # The ground truth itself is the same either way.
            _, plain_records = read_sequence(plain[0])
            _, kept_records = read_sequence(kept[0])
            self.assertEqual(
                [[obj.to_dict() for obj in record.objects] for record in plain_records],
                [[obj.to_dict() for obj in record.objects] for record in kept_records],
            )


if __name__ == "__main__":
    unittest.main()
