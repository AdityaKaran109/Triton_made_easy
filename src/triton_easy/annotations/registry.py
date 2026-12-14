"""Annotation parser registry and automatic dataset format detection."""

from __future__ import annotations

from pathlib import Path

from triton_easy.annotations.coco import find_coco_json, parse_coco_dataset
from triton_easy.annotations.voc import parse_voc_dataset
from triton_easy.annotations.yolo import IMAGE_EXTENSIONS, collect_images, parse_yolo_dataset
from triton_easy.config import AnnotationType, DatasetInfo, TaskType


def _parse_classification_folder(dataset_dir: Path) -> DatasetInfo:
    """Parse an ImageFolder-style directory (root/class_a/*.jpg or root/train/class_a/*.jpg)."""
    candidate_root = dataset_dir
    for split in ("train", "val", "test"):
        if (dataset_dir / split).is_dir():
            candidate_root = dataset_dir / split
            break

    class_dirs = [
        d
        for d in sorted(candidate_root.iterdir())
        if d.is_dir() and any(f.suffix.lower() in IMAGE_EXTENSIONS for f in d.iterdir() if f.is_file())
    ]
    class_names = [d.name for d in class_dirs]
    images = collect_images(dataset_dir)
    return DatasetInfo(
        annotation_type=AnnotationType.CLASSIFICATION_FOLDER,
        task_type=TaskType.CLASSIFICATION,
        class_names=class_names,
        sample_images=images,
        num_annotations=len(images),
        source_path=dataset_dir,
    )


def detect_annotation_type(dataset_dir: Path) -> AnnotationType:
    """Heuristically detect the annotation format inside a folder."""
    if not dataset_dir.exists():
        return AnnotationType.NONE

    if find_coco_json(dataset_dir) is not None:
        return AnnotationType.COCO_JSON

    if any(dataset_dir.rglob("*.xml")):
        return AnnotationType.VOC_XML

    if (
        (dataset_dir / "data.yaml").is_file()
        or (dataset_dir / "dataset.yaml").is_file()
        or any(
            p.name.lower() not in {"readme.txt", "requirements.txt"}
            for p in dataset_dir.rglob("*.txt")
        )
    ):
        return AnnotationType.YOLO_TXT

    # Check ImageFolder classification layout
    cls_info = _parse_classification_folder(dataset_dir)
    if cls_info.class_names:
        return AnnotationType.CLASSIFICATION_FOLDER

    return AnnotationType.NONE


def load_dataset_info(
    dataset_dir: Path | None,
    annotation_type: AnnotationType = AnnotationType.AUTO,
) -> DatasetInfo:
    """Load class names, task type, and sample images from a dataset/annotation path."""
    if annotation_type == AnnotationType.NONE or dataset_dir is None:
        return DatasetInfo(
            annotation_type=AnnotationType.NONE,
            task_type=TaskType.DETECTION
            if annotation_type in (AnnotationType.YOLO_TXT, AnnotationType.COCO_JSON, AnnotationType.VOC_XML)
            else TaskType.GENERIC,
        )

    resolved_type = (
        detect_annotation_type(dataset_dir)
        if annotation_type == AnnotationType.AUTO
        else annotation_type
    )

    if resolved_type == AnnotationType.COCO_JSON:
        return parse_coco_dataset(dataset_dir)
    if resolved_type == AnnotationType.VOC_XML:
        return parse_voc_dataset(dataset_dir)
    if resolved_type in (
        AnnotationType.YOLO_TXT,
        AnnotationType.YOLO_SEG,
        AnnotationType.YOLO_POSE,
        AnnotationType.YOLO_OBB,
    ):
        return parse_yolo_dataset(
            dataset_dir,
            explicit_type=AnnotationType.AUTO if annotation_type == AnnotationType.AUTO else resolved_type,
        )
    if resolved_type == AnnotationType.CLASSIFICATION_FOLDER:
        return _parse_classification_folder(dataset_dir)

    return DatasetInfo(
        annotation_type=AnnotationType.NONE,
        task_type=TaskType.GENERIC,
        sample_images=collect_images(dataset_dir),
        source_path=dataset_dir,
    )
