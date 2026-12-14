"""Generic ONNX model validator & simplifier adapter."""

from __future__ import annotations

import shutil
from pathlib import Path

from triton_easy.config import ConversionSpec, ModelFormat
from triton_easy.converters.base import BaseConverter, ConversionError, simplify_onnx


class OnnxConverter(BaseConverter):
    """Validates and optionally simplifies an existing ONNX model."""

    format_name = ModelFormat.ONNX

    def export_to_onnx(
        self, spec: ConversionSpec, work_dir: Path
    ) -> tuple[Path, list[str]]:
        if not spec.model_path.is_file():
            raise ConversionError(f"ONNX model not found: {spec.model_path}")

        work_dir.mkdir(parents=True, exist_ok=True)
        dest_path = work_dir / f"{spec.resolved_model_name()}.onnx"
        if spec.model_path.resolve() != dest_path.resolve():
            shutil.copy2(spec.model_path, dest_path)

        try:
            import onnx

            model = onnx.load(str(dest_path))
            onnx.checker.check_model(model)
        except ImportError:
            pass
        except Exception as exc:
            raise ConversionError(f"ONNX model validation failed: {exc}") from exc

        if spec.simplify:
            simplify_onnx(dest_path)

        return dest_path, []
