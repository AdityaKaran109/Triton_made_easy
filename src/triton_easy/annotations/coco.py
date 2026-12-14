"""COCO JSON annotation parser."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from triton_easy.annotations.yolo import collect_images
from triton_easy.config import AnnotationType, DatasetInfo, TaskType


def find_coco_json(dataset_dir: Path) -> Path | None:
    if dataset_dir.is_file() and dataset_dir.suffix.lower() == ".json":
        return dataset_dir
    for p in sorted(dataset_dir.rglob("*.json")):
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(raw, dict) and "categories" in raw and ("annotations" in raw or "images" in raw):
            return p
    return None


def parse_coco_dataset(dataset_dir: Path) -> DatasetInfo:
    """Parse COCO JSON annotations and infer detection / segmentation / pose task."""
    json_path = find_coco_json(dataset_dir)
    if json_path is None:
        raise FileNotFoundError(f"No valid COCO JSON annotation file found under {dataset_dir}")

    data: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    categories = sorted(data.get("categories", []), key=lambda c: c.get("id", 0))
    class_names = [str(c.get("name", f"class_{i}")) for i, c in enumerate(categories)]

    annotations = data.get("annotations", [])
    has_keypoints = any(bool(a.get("keypoints")) for a in annotations[:200])
    has_seg = any(bool(a.get("segmentation")) for a in annotations[:200])

    kpt_count = 0
    for cat in categories:
        if isinstance(cat.get("keypoints"), list) and cat["keypoints"]:
            kpt_count = max(kpt_count, len(cat["keypoints"]))

    if has_keypoints or kpt_count > 0:
        task_type = TaskType.POSE
    elif has_seg:
        task_type = TaskType.SEGMENTATION
    else:
        task_type = TaskType.DETECTION

    search_root = dataset_dir.parent if dataset_dir.is_file() else dataset_dir
    return DatasetInfo(
        annotation_type=AnnotationType.COCO_JSON,
        task_type=task_type,
        class_names=class_names,
        sample_images=collect_images(search_root),
        num_annotations=len(annotations),
        keypoint_count=kpt_count,
        source_path=json_path,
    )
