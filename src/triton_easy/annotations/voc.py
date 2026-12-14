"""Pascal VOC XML annotation parser."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from triton_easy.annotations.yolo import collect_images
from triton_easy.config import AnnotationType, DatasetInfo, TaskType


def parse_voc_dataset(dataset_dir: Path) -> DatasetInfo:
    """Parse Pascal VOC XML annotation files under a directory."""
    xml_files = sorted(dataset_dir.rglob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No Pascal VOC .xml files found under {dataset_dir}")

    classes: set[str] = set()
    num_objects = 0

    for xf in xml_files[:1000]:
        try:
            tree = ET.parse(xf)
            root = tree.getroot()
        except ET.ParseError:
            continue
        if root.tag != "annotation":
            continue
        for obj in root.findall("object"):
            name_el = obj.find("name")
            if name_el is not None and name_el.text:
                classes.add(name_el.text.strip())
                num_objects += 1

    return DatasetInfo(
        annotation_type=AnnotationType.VOC_XML,
        task_type=TaskType.DETECTION,
        class_names=sorted(classes),
        sample_images=collect_images(dataset_dir),
        num_annotations=num_objects,
        source_path=dataset_dir,
    )
