"""Base converter interface, model format detection, and ONNX tensor introspection."""

from __future__ import annotations

import zipfile
from abc import ABC, abstractmethod
from pathlib import Path

from triton_easy.config import (
    ConversionSpec,
    ModelFormat,
    ModelMetadata,
    TensorSpec,
    TritonBackend,
)

ONNX_DTYPE_TO_TRITON = {
    1: "TYPE_FP32",
    2: "TYPE_UINT8",
    3: "TYPE_INT8",
    4: "TYPE_UINT16",
    5: "TYPE_INT16",
    6: "TYPE_INT32",
    7: "TYPE_INT64",
    8: "TYPE_STRING",
    9: "TYPE_BOOL",
    10: "TYPE_FP16",
    11: "TYPE_FP64",
    12: "TYPE_UINT32",
    13: "TYPE_UINT64",
    16: "TYPE_BF16",
}

ORT_TYPE_TO_TRITON = {
    "tensor(float)": "TYPE_FP32",
    "tensor(float16)": "TYPE_FP16",
    "tensor(bfloat16)": "TYPE_BF16",
    "tensor(double)": "TYPE_FP64",
    "tensor(int8)": "TYPE_INT8",
    "tensor(uint8)": "TYPE_UINT8",
    "tensor(int16)": "TYPE_INT16",
    "tensor(uint16)": "TYPE_UINT16",
    "tensor(int32)": "TYPE_INT32",
    "tensor(uint32)": "TYPE_UINT32",
    "tensor(int64)": "TYPE_INT64",
    "tensor(uint64)": "TYPE_UINT64",
    "tensor(bool)": "TYPE_BOOL",
    "tensor(string)": "TYPE_STRING",
}


class ConversionError(RuntimeError):
    """Raised when a model conversion step fails or required dependencies are missing."""


class BaseConverter(ABC):
    """Abstract adapter converting a source ML model format into clean ONNX."""

    format_name: ModelFormat = ModelFormat.ONNX

    @abstractmethod
    def export_to_onnx(
        self, spec: ConversionSpec, work_dir: Path
    ) -> tuple[Path, list[str]]:
        """Export model to ONNX and return (onnx_path, extracted_class_names)."""


def _is_torchscript_archive(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            return any("/code/" in n or n.endswith("constants.pkl") for n in names)
    except Exception:
        return False


def detect_model_format(model_path: Path) -> ModelFormat:
    """Detect model format from file extension, directory structure, and filename hints."""
    if model_path.is_dir():
        if (model_path / "saved_model.pb").is_file():
            return ModelFormat.TENSORFLOW
        raise ConversionError(
            f"Directory '{model_path}' does not contain saved_model.pb. "
            "Pass a specific model file (.pt, .onnx, .h5) or a TensorFlow SavedModel directory."
        )

    suffix = model_path.suffix.lower()
    stem = model_path.stem.lower()

    if suffix == ".onnx":
        return ModelFormat.ONNX
    if suffix in (".h5", ".keras"):
        return ModelFormat.TENSORFLOW
    if suffix in (".torchscript", ".ts"):
        return ModelFormat.TORCHSCRIPT
    if suffix in (".pt", ".pth"):
        if "yolov11" in stem or "yolo11" in stem:
            return ModelFormat.YOLOV11
        if "yolov10" in stem or "yolo10" in stem:
            return ModelFormat.YOLOV10
        if "yolov9" in stem or "yolo9" in stem:
            return ModelFormat.YOLOV9
        if "yolov8" in stem or "yolo8" in stem:
            return ModelFormat.YOLOV8
        if "yolov7" in stem or "yolo7" in stem:
            return ModelFormat.YOLOV7
        if "yolov5" in stem or "yolo5" in stem:
            return ModelFormat.YOLOV5
        if _is_torchscript_archive(model_path):
            return ModelFormat.TORCHSCRIPT
        return ModelFormat.PYTORCH

    raise ConversionError(
        f"Unsupported model extension '{suffix}' for '{model_path}'. "
        "Supported: .pt, .pth, .onnx, .torchscript, .h5, .keras, or TensorFlow SavedModel directory."
    )


def simplify_onnx(onnx_path: Path) -> tuple[Path, bool]:
    """Simplify ONNX graph using onnxsim if installed; returns (path, was_simplified)."""
    try:
        import onnx
        import onnxsim
    except ImportError:
        return onnx_path, False

    model = onnx.load(str(onnx_path))
    model_simp, check = onnxsim.simplify(model)
    if check:
        onnx.save(model_simp, str(onnx_path))
        return onnx_path, True
    return onnx_path, False


def _parse_dim(d: object) -> int:
    if isinstance(d, int):
        return d if d > 0 else -1
    return -1


def inspect_onnx_model(
    onnx_path: Path,
    model_name: str,
    model_format: ModelFormat,
    backend: TritonBackend,
    default_imgsz: int = 640,
) -> ModelMetadata:
    """Introspect input/output tensors of an ONNX model using `onnx` or `onnxruntime`."""
    inputs: list[TensorSpec] = []
    outputs: list[TensorSpec] = []
    opset: int | None = None

    try:
        import onnx

        model = onnx.load(str(onnx_path))
        if model.opset_import:
            opset = int(model.opset_import[0].version)

        initializer_names = {init.name for init in model.graph.initializer}
        for inp in model.graph.input:
            if inp.name in initializer_names:
                continue
            tt = inp.type.tensor_type
            dtype = ONNX_DTYPE_TO_TRITON.get(tt.elem_type, "TYPE_FP32")
            dims = [
                d.dim_value if d.dim_value > 0 else -1
                for d in tt.shape.dim
            ]
            inputs.append(TensorSpec(name=inp.name, dtype=dtype, shape=dims))

        for out in model.graph.output:
            tt = out.type.tensor_type
            dtype = ONNX_DTYPE_TO_TRITON.get(tt.elem_type, "TYPE_FP32")
            dims = [
                d.dim_value if d.dim_value > 0 else -1
                for d in tt.shape.dim
            ]
            outputs.append(TensorSpec(name=out.name, dtype=dtype, shape=dims))
    except ImportError:
        # Fallback to onnxruntime session inspection
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ConversionError(
                "Neither `onnx` nor `onnxruntime` is installed. "
                "Run `triton-easy install` to install the required libraries."
            ) from exc

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        for inp in sess.get_inputs():
            dtype = ORT_TYPE_TO_TRITON.get(inp.type, "TYPE_FP32")
            dims = [_parse_dim(d) for d in inp.shape]
            inputs.append(TensorSpec(name=inp.name, dtype=dtype, shape=dims))
        for out in sess.get_outputs():
            dtype = ORT_TYPE_TO_TRITON.get(out.type, "TYPE_FP32")
            dims = [_parse_dim(d) for d in out.shape]
            outputs.append(TensorSpec(name=out.name, dtype=dtype, shape=dims))

    has_dynamic_batch = bool(inputs and inputs[0].shape and inputs[0].shape[0] == -1)

    input_size = (default_imgsz, default_imgsz)
    if inputs and len(inputs[0].shape) == 4:
        h, w = inputs[0].shape[2], inputs[0].shape[3]
        if h > 0 and w > 0:
            input_size = (h, w)

    return ModelMetadata(
        model_name=model_name,
        model_format=model_format,
        backend=backend,
        inputs=inputs,
        outputs=outputs,
        has_dynamic_batch=has_dynamic_batch,
        input_size=input_size,
        opset=opset,
    )
