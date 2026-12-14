"""Ultralytics YOLO (v8 / v9 / v10 / v11) model adapter."""

from __future__ import annotations

import shutil
from pathlib import Path

from triton_easy.config import ConversionSpec, ModelFormat, Precision
from triton_easy.converters.base import BaseConverter, ConversionError


class UltralyticsConverter(BaseConverter):
    """Exports Ultralytics YOLOv8/v9/v10/v11 .pt checkpoints to ONNX."""

    format_name = ModelFormat.YOLOV8

    def export_to_onnx(
        self, spec: ConversionSpec, work_dir: Path
    ) -> tuple[Path, list[str]]:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ConversionError(
                "Package `ultralytics` is required to convert YOLOv8/v9/v10/v11 models. "
                "Run `triton-easy install` or `pip install ultralytics`."
            ) from exc

        work_dir.mkdir(parents=True, exist_ok=True)
        model = YOLO(str(spec.model_path))

        # Extract embedded class names if present
        class_names: list[str] = []
        raw_names = getattr(model, "names", None)
        if isinstance(raw_names, dict):
            class_names = [str(v) for _, v in sorted(raw_names.items(), key=lambda kv: int(kv[0]))]
        elif isinstance(raw_names, list):
            class_names = [str(v) for v in raw_names]

        use_dynamic = spec.batch_profile.dynamic_batching
        export_kwargs = dict(
            format="onnx",
            imgsz=spec.imgsz,
            opset=spec.opset,
            simplify=spec.simplify,
            dynamic=use_dynamic,
        )
        if spec.precision == Precision.FP16 and not use_dynamic:
            export_kwargs["half"] = True
        exported = model.export(**export_kwargs)
        exported_path = Path(str(exported))
        if not exported_path.is_file():
            raise ConversionError(f"Ultralytics export did not produce an ONNX file at {exported_path}")

        dest_path = work_dir / f"{spec.resolved_model_name()}.onnx"
        if exported_path.resolve() != dest_path.resolve():
            shutil.copy2(exported_path, dest_path)

        return dest_path, class_names
