"""Core configuration models, enums, and metadata schemas for Triton Made Easy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class ModelFormat(str, Enum):
    AUTO = "auto"
    YOLOV5 = "yolov5"
    YOLOV7 = "yolov7"
    YOLOV8 = "yolov8"
    YOLOV9 = "yolov9"
    YOLOV10 = "yolov10"
    YOLOV11 = "yolov11"
    ONNX = "onnx"
    PYTORCH = "pytorch"
    TORCHSCRIPT = "torchscript"
    TENSORFLOW = "tensorflow"


class AnnotationType(str, Enum):
    AUTO = "auto"
    YOLO_TXT = "yolo_txt"
    YOLO_SEG = "yolo_seg"
    YOLO_POSE = "yolo_pose"
    YOLO_OBB = "yolo_obb"
    COCO_JSON = "coco_json"
    VOC_XML = "voc_xml"
    CLASSIFICATION_FOLDER = "classification_folder"
    NONE = "none"


class TaskType(str, Enum):
    DETECTION = "detection"
    SEGMENTATION = "segmentation"
    POSE = "pose"
    OBB = "obb"
    CLASSIFICATION = "classification"
    GENERIC = "generic"


class TritonBackend(str, Enum):
    AUTO = "auto"
    TENSORRT = "tensorrt"
    ONNXRUNTIME = "onnxruntime"
    PYTORCH = "pytorch"


class Precision(str, Enum):
    FP32 = "fp32"
    FP16 = "fp16"
    INT8 = "int8"


@dataclass
class BatchProfile:
    """Dynamic / static batching settings for Triton and TensorRT optimization profiles."""

    max_batch_size: int = 8
    min_batch_size: int = 1
    opt_batch_size: int = 4
    dynamic_batching: bool = True
    preferred_batch_sizes: list[int] = field(default_factory=lambda: [1, 4, 8])
    max_queue_delay_microseconds: int = 2000


@dataclass
class TensorSpec:
    """Description of a model input or output tensor."""

    name: str
    dtype: str  # Triton dtype string e.g. TYPE_FP32, TYPE_FP16, TYPE_INT64, TYPE_UINT8
    shape: list[int]  # Includes batch dim if dynamic (-1) or explicit batch


@dataclass
class ModelMetadata:
    """Introspected metadata extracted from an exported ONNX / TensorRT / TorchScript model."""

    model_name: str
    model_format: ModelFormat
    backend: TritonBackend
    inputs: list[TensorSpec]
    outputs: list[TensorSpec]
    has_dynamic_batch: bool = True
    input_size: tuple[int, int] = (640, 640)
    opset: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetInfo:
    """Information extracted from the user's dataset / annotation folder."""

    annotation_type: AnnotationType
    task_type: TaskType
    class_names: list[str] = field(default_factory=list)
    sample_images: list[Path] = field(default_factory=list)
    num_annotations: int = 0
    keypoint_count: int = 0
    source_path: Path | None = None

    @property
    def num_classes(self) -> int:
        return len(self.class_names)


@dataclass
class ConversionSpec:
    """Complete specification for a model-to-Triton conversion job."""

    model_path: Path
    output_dir: Path
    gpu_name: str = "auto"
    model_format: ModelFormat = ModelFormat.AUTO
    annotation_type: AnnotationType = AnnotationType.AUTO
    dataset_dir: Path | None = None
    model_name: str | None = None
    backend: TritonBackend = TritonBackend.AUTO
    precision: Precision = Precision.FP16
    imgsz: int = 640
    opset: int = 17
    simplify: bool = True
    include_ensemble: bool = True
    batch_profile: BatchProfile = field(default_factory=BatchProfile)
    instance_count: int = 1
    gpu_ids: list[int] = field(default_factory=lambda: [0])
    calibration_images: int = 64
    input_shape: list[int] | None = None  # Optional manual input shape e.g. [1, 3, 640, 640]
    run_parity_check: bool = True

    def resolved_model_name(self) -> str:
        if self.model_name:
            return _sanitize_name(self.model_name)
        return _sanitize_name(self.model_path.stem)


@dataclass
class ConversionResult:
    """Outputs and diagnostics from a completed conversion pipeline."""

    success: bool
    model_name: str
    backend: TritonBackend
    triton_repo_dir: Path
    output_dir: Path
    onnx_path: Path | None = None
    compiled_model_path: Path | None = None
    ensemble_name: str | None = None
    triton_image: str = ""
    warnings: list[str] = field(default_factory=list)
    parity_report: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)


def _sanitize_name(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in name.strip())
    return cleaned.strip("_-") or "model"
