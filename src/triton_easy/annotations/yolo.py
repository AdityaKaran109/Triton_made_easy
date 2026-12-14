"""YOLO annotation format parser (Detection, Segmentation, Pose, OBB)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from triton_easy.config import AnnotationType, DatasetInfo, TaskType

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def collect_images(root: Path, limit: int = 256) -> list[Path]:
    images: list[Path] = []
    if not root.exists():
        return images
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(path)
            if len(images) >= limit:
                break
    return images


def _load_yaml_metadata(dataset_dir: Path) -> tuple[list[str], int]:
    """Read class names and optional keypoint count from data.yaml / dataset.yaml."""
    candidates = [
        dataset_dir / "data.yaml",
        dataset_dir / "dataset.yaml",
        *sorted(dataset_dir.glob("*.yaml")),
        *sorted(dataset_dir.glob("*.yml")),
    ]
    seen: set[Path] = set()
    for path in candidates:
        if not path.is_file() or path in seen:
            continue
        seen.add(path)
        try:
            data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "names" not in data:
            continue

        raw_names = data["names"]
        names: list[str] = []
        if isinstance(raw_names, list):
            names = [str(n) for n in raw_names]
        elif isinstance(raw_names, dict):
            names = [str(v) for _, v in sorted(raw_names.items(), key=lambda kv: int(kv[0]))]

        kpt_count = 0
        kpt_shape = data.get("kpt_shape")
        if isinstance(kpt_shape, list) and kpt_shape:
            try:
                kpt_count = int(kpt_shape[0])
            except (ValueError, TypeError):
                kpt_count = 0
        if names:
            return names, kpt_count
    return [], 0


def _load_classes_txt(dataset_dir: Path) -> list[str]:
    for fname in ("classes.txt", "labels.txt", "obj.names"):
        p = dataset_dir / fname
        if p.is_file():
            lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return lines
    return []


def parse_yolo_dataset(
    dataset_dir: Path,
    explicit_type: AnnotationType = AnnotationType.AUTO,
) -> DatasetInfo:
    """Parse a YOLO-formatted dataset directory and infer task & class labels."""
    class_names, kpt_count = _load_yaml_metadata(dataset_dir)
    if not class_names:
        class_names = _load_classes_txt(dataset_dir)

    label_files = [
        p
        for p in sorted(dataset_dir.rglob("*.txt"))
        if p.name.lower() not in {"classes.txt", "labels.txt", "readme.txt", "requirements.txt"}
    ]

    num_annotations = 0
    max_class_id = -1
    col_counts: set[int] = set()

    for lf in label_files[:500]:
        try:
            lines = lf.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(float(parts[0]))
            except ValueError:
                continue
            max_class_id = max(max_class_id, cls_id)
            col_counts.add(len(parts))
            num_annotations += 1

    if not class_names and max_class_id >= 0:
        class_names = [f"class_{i}" for i in range(max_class_id + 1)]

    # Resolve task & annotation type
    ann_type = explicit_type
    if ann_type == AnnotationType.AUTO:
        if kpt_count > 0:
            ann_type = AnnotationType.YOLO_POSE
        elif col_counts and all(c == 5 for c in col_counts):
            ann_type = AnnotationType.YOLO_TXT
        elif col_counts and all(c == 9 for c in col_counts):
            ann_type = AnnotationType.YOLO_OBB
        elif any(c > 5 for c in col_counts):
            ann_type = AnnotationType.YOLO_SEG
        else:
            ann_type = AnnotationType.YOLO_TXT

    task_map = {
        AnnotationType.YOLO_TXT: TaskType.DETECTION,
        AnnotationType.YOLO_SEG: TaskType.SEGMENTATION,
        AnnotationType.YOLO_POSE: TaskType.POSE,
        AnnotationType.YOLO_OBB: TaskType.OBB,
    }
    task_type = task_map.get(ann_type, TaskType.DETECTION)

    return DatasetInfo(
        annotation_type=ann_type,
        task_type=task_type,
        class_names=class_names,
        sample_images=collect_images(dataset_dir),
        num_annotations=num_annotations,
        keypoint_count=kpt_count,
        source_path=dataset_dir,
    )
