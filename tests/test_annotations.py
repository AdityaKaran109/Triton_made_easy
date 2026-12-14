"""Unit tests for YOLO, COCO, Pascal VOC, and Classification annotation parsers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from triton_easy.annotations import detect_annotation_type, load_dataset_info
from triton_easy.config import AnnotationType, TaskType


class TestAnnotationParsers(unittest.TestCase):
    def test_yolo_detection_and_auto_detect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data.yaml").write_text(
                yaml.safe_dump({"names": {0: "person", 1: "helmet", 2: "vest"}}),
                encoding="utf-8",
            )
            lbl_dir = root / "labels"
            lbl_dir.mkdir()
            (lbl_dir / "img1.txt").write_text("0 0.5 0.5 0.2 0.3\n1 0.1 0.2 0.1 0.1\n", encoding="utf-8")

            self.assertEqual(detect_annotation_type(root), AnnotationType.YOLO_TXT)
            info = load_dataset_info(root, AnnotationType.AUTO)
            self.assertEqual(info.task_type, TaskType.DETECTION)
            self.assertEqual(info.class_names, ["person", "helmet", "vest"])
            self.assertEqual(info.num_annotations, 2)

    def test_yolo_pose_and_seg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data.yaml").write_text(
                yaml.safe_dump({"names": ["person"], "kpt_shape": [17, 3]}),
                encoding="utf-8",
            )
            info = load_dataset_info(root, AnnotationType.AUTO)
            self.assertEqual(info.annotation_type, AnnotationType.YOLO_POSE)
            self.assertEqual(info.task_type, TaskType.POSE)
            self.assertEqual(info.keypoint_count, 17)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "classes.txt").write_text("car\nbus\n", encoding="utf-8")
            (root / "img1.txt").write_text(
                "0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2 0.15 0.25 0.05 0.2\n", encoding="utf-8"
            )
            info = load_dataset_info(root, AnnotationType.AUTO)
            self.assertEqual(info.annotation_type, AnnotationType.YOLO_SEG)
            self.assertEqual(info.task_type, TaskType.SEGMENTATION)
            self.assertEqual(info.class_names, ["car", "bus"])

    def test_coco_json_segmentation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coco = {
                "categories": [{"id": 2, "name": "dog"}, {"id": 1, "name": "cat"}],
                "annotations": [
                    {"id": 1, "category_id": 1, "bbox": [10, 10, 50, 50], "segmentation": [[10, 10, 60, 10, 60, 60]]}
                ],
                "images": [{"id": 1, "file_name": "a.jpg"}],
            }
            (root / "instances_val.json").write_text(json.dumps(coco), encoding="utf-8")
            info = load_dataset_info(root, AnnotationType.AUTO)
            self.assertEqual(info.annotation_type, AnnotationType.COCO_JSON)
            self.assertEqual(info.task_type, TaskType.SEGMENTATION)
            self.assertEqual(info.class_names, ["cat", "dog"])
            self.assertEqual(info.num_annotations, 1)

    def test_pascal_voc_xml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xml_text = (
                "<annotation>"
                "<object><name>bicycle</name></object>"
                "<object><name>car</name></object>"
                "</annotation>"
            )
            (root / "frame001.xml").write_text(xml_text, encoding="utf-8")
            info = load_dataset_info(root, AnnotationType.AUTO)
            self.assertEqual(info.annotation_type, AnnotationType.VOC_XML)
            self.assertEqual(info.task_type, TaskType.DETECTION)
            self.assertEqual(info.class_names, ["bicycle", "car"])
            self.assertEqual(info.num_annotations, 2)

    def test_classification_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cls in ("apples", "oranges"):
                d = root / "train" / cls
                d.mkdir(parents=True)
                (d / "sample.jpg").write_bytes(b"fake")
            info = load_dataset_info(root, AnnotationType.AUTO)
            self.assertEqual(info.annotation_type, AnnotationType.CLASSIFICATION_FOLDER)
            self.assertEqual(info.task_type, TaskType.CLASSIFICATION)
            self.assertEqual(info.class_names, ["apples", "oranges"])


if __name__ == "__main__":
    unittest.main()
