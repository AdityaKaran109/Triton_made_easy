"""Converter factory and package exports."""

from __future__ import annotations

from triton_easy.config import ModelFormat
from triton_easy.converters.base import (
    BaseConverter,
    ConversionError,
    detect_model_format,
    inspect_onnx_model,
)
from triton_easy.converters.onnx_adapter import OnnxConverter
from triton_easy.converters.pytorch_adapter import PyTorchConverter
from triton_easy.converters.tensorflow_adapter import TensorFlowConverter
from triton_easy.converters.trt_builder import (
    build_tensorrt_engine,
    build_trtexec_command,
    write_remote_trt_build_scripts,
)
from triton_easy.converters.ultralytics_adapter import UltralyticsConverter
from triton_easy.converters.yolov7_adapter import YoloV7Converter


def get_converter(model_format: ModelFormat) -> BaseConverter:
    if model_format in (
        ModelFormat.YOLOV8,
        ModelFormat.YOLOV9,
        ModelFormat.YOLOV10,
        ModelFormat.YOLOV11,
    ):
        return UltralyticsConverter()
    if model_format in (ModelFormat.YOLOV7, ModelFormat.YOLOV5):
        return YoloV7Converter()
    if model_format == ModelFormat.ONNX:
        return OnnxConverter()
    if model_format in (ModelFormat.PYTORCH, ModelFormat.TORCHSCRIPT):
        return PyTorchConverter()
    if model_format == ModelFormat.TENSORFLOW:
        return TensorFlowConverter()
    raise ConversionError(f"No converter registered for model format: {model_format}")


__all__ = [
    "BaseConverter",
    "ConversionError",
    "OnnxConverter",
    "PyTorchConverter",
    "TensorFlowConverter",
    "UltralyticsConverter",
    "YoloV7Converter",
    "build_tensorrt_engine",
    "build_trtexec_command",
    "detect_model_format",
    "get_converter",
    "inspect_onnx_model",
    "write_remote_trt_build_scripts",
]
