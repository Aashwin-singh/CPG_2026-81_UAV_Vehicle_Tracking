"""The five-class data root (vehicles plus pedestrians) used to probe Stage 2.

Requirements: the four vehicle classes keep their ids, pedestrians appear
only on request, and an export that mixes five-class VisDrone with four-class
UAVDT names all five classes.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

from jmdst.data.converters import convert_uavdt, convert_visdrone
from jmdst.data.io import read_sequence
from jmdst.data.schema import CLASS_NAMES, PEDESTRIAN_CLASS_NAMES, map_class_name
from jmdst.data.yolo_export import export_yolo_dataset, merged_class_names


def _image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 180), (40, 50, 60)).save(path)


def _visdrone_source(root: Path) -> Path:
    source = root / "visdrone_src"
    ann = source / "VisDrone2019-MOT-train" / "annotations"
    ann.mkdir(parents=True)
    lines = []
    for frame in (1, 2):
        _image(source / "VisDrone2019-MOT-train" / "sequences" / "uav1" / f"{frame:07d}.jpg")
        lines.append(f"{frame},1,40,50,42,24,1,4,0,0\n")    # car
        lines.append(f"{frame},2,150,70,55,26,1,9,0,0\n")   # bus
        lines.append(f"{frame},3,200,100,8,18,1,1,0,0\n")   # pedestrian
        lines.append(f"{frame},4,230,100,8,12,1,2,0,0\n")   # people (not walking): never kept
    (ann / "uav1.txt").write_text("".join(lines), encoding="utf-8")
    return source


def _uavdt_source(root: Path) -> Path:
    source = root / "uavdt_src"
    (source / "GT").mkdir(parents=True)
    _image(source / "UAV-benchmark-M" / "M0101" / "img000001.jpg")
    (source / "GT" / "M0101_gt_whole.txt").write_text("1,1,70,88,40,20,1,1,1\n1,2,190,42,54,30,1,1,2\n", encoding="utf-8")
    return source


class FiveClassTests(unittest.TestCase):
    def test_vehicle_ids_are_the_same_in_both_class_lists(self) -> None:
        self.assertEqual(PEDESTRIAN_CLASS_NAMES[: len(CLASS_NAMES)], CLASS_NAMES)
        self.assertEqual(PEDESTRIAN_CLASS_NAMES[-1], "pedestrian")
        for name in CLASS_NAMES:
            self.assertEqual(map_class_name(name), map_class_name(name, class_names=PEDESTRIAN_CLASS_NAMES))
        self.assertEqual(map_class_name("pedestrian", class_names=PEDESTRIAN_CLASS_NAMES), (4, "pedestrian"))
        with self.assertRaises(ValueError):
            map_class_name("pedestrian")

    def test_pedestrians_are_kept_only_on_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _visdrone_source(root)

            plain = convert_visdrone(source, root / "four", split="train")
            info, records = read_sequence(plain[0])
            self.assertEqual(info.class_names, list(CLASS_NAMES))
            self.assertEqual({obj.class_name for obj in records[0].objects}, {"car", "bus"})

            five = convert_visdrone(source, root / "five", split="train", with_pedestrians=True)
            info, records = read_sequence(five[0])
            self.assertEqual(info.class_names, list(PEDESTRIAN_CLASS_NAMES))
            by_name = {obj.class_name: obj for obj in records[0].objects}
            self.assertEqual(set(by_name), {"car", "bus", "pedestrian"})
            self.assertEqual(by_name["pedestrian"].class_id, 4)
            self.assertEqual(by_name["pedestrian"].source_class_id, 1)
            self.assertEqual((by_name["car"].class_id, by_name["bus"].class_id), (0, 3))

    def test_pedestrians_cannot_be_collapsed_into_vehicles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                convert_visdrone(_visdrone_source(root), root / "x", split="train", with_pedestrians=True,
                                 collapse_to_vehicle=True)

    def test_mixed_export_names_all_five_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unified = root / "unified5"
            convert_visdrone(_visdrone_source(root), unified, split="train", with_pedestrians=True)
            convert_uavdt(_uavdt_source(root), unified, split="train", car_only=False)
            stats = export_yolo_dataset(unified, root / "yolo5", splits=["train"])
            config = yaml.safe_load((root / "yolo5" / "dataset.yaml").read_text(encoding="utf-8"))
            self.assertEqual(config["names"], dict(enumerate(PEDESTRIAN_CLASS_NAMES)))
            self.assertEqual(stats.images_written, 3)
            label = (root / "yolo5" / "labels" / "train" / "visdrone_uav1_000001.txt").read_text(encoding="utf-8")
            self.assertEqual(sorted(line.split()[0] for line in label.splitlines()), ["0", "3", "4"])

    def test_four_class_export_is_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unified = root / "unified"
            convert_visdrone(_visdrone_source(root), unified, split="train")
            export_yolo_dataset(unified, root / "yolo", splits=["train"])
            config = yaml.safe_load((root / "yolo" / "dataset.yaml").read_text(encoding="utf-8"))
            self.assertEqual(config["names"], dict(enumerate(CLASS_NAMES)))

    def test_class_lists_that_disagree_are_rejected(self) -> None:
        self.assertEqual(merged_class_names([]), CLASS_NAMES)
        self.assertEqual(merged_class_names([list(CLASS_NAMES), list(PEDESTRIAN_CLASS_NAMES)]), PEDESTRIAN_CLASS_NAMES)
        with self.assertRaises(ValueError):
            merged_class_names([["car", "truck"], list(PEDESTRIAN_CLASS_NAMES)])


if __name__ == "__main__":
    unittest.main()
