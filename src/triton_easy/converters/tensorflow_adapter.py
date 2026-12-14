"""TensorFlow SavedModel / Keras (.h5, .keras) converter via tf2onnx."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from triton_easy.config import ConversionSpec, ModelFormat
from triton_easy.converters.base import BaseConverter, ConversionError, simplify_onnx


class TensorFlowConverter(BaseConverter):
    """Converts TensorFlow SavedModel or Keras .h5/.keras files into ONNX."""

    format_name = ModelFormat.TENSORFLOW

    def export_to_onnx(
        self, spec: ConversionSpec, work_dir: Path
    ) -> tuple[Path, list[str]]:
        try:
            import tf2onnx  # noqa: F401
        except ImportError as exc:
            raise ConversionError(
                "Package `tf2onnx` (and `tensorflow`) is required to convert TensorFlow models. "
                "Run `triton-easy install --format tensorflow`."
            ) from exc

        work_dir.mkdir(parents=True, exist_ok=True)
        dest_path = work_dir / f"{spec.resolved_model_name()}.onnx"

        if spec.model_path.is_dir():
            cmd = [
                sys.executable,
                "-m",
                "tf2onnx.convert",
                "--saved-model",
                str(spec.model_path),
                "--output",
                str(dest_path),
                "--opset",
                str(spec.opset),
            ]
        else:
            # Keras .h5 / .keras -> convert programmatically via tf2onnx
            import tensorflow as tf
            import tf2onnx as _tf2onnx

            keras_model = tf.keras.models.load_model(str(spec.model_path))
            input_sig = [
                tf.TensorSpec(
                    shape=spec.input_shape or [None, spec.imgsz, spec.imgsz, 3],
                    dtype=tf.float32,
                    name="input",
                )
            ]
            _tf2onnx.convert.from_keras(
                keras_model,
                input_signature=input_sig,
                opset=spec.opset,
                output_path=str(dest_path),
            )
            if spec.simplify:
                simplify_onnx(dest_path)
            return dest_path, []

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not dest_path.is_file():
            raise ConversionError(
                f"tf2onnx conversion failed (exit {proc.returncode}): {proc.stderr or proc.stdout}"
            )

        if spec.simplify:
            simplify_onnx(dest_path)

        return dest_path, []
