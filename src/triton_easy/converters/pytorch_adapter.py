"""Generic PyTorch & TorchScript model adapter."""

from __future__ import annotations

from pathlib import Path

from triton_easy.config import ConversionSpec, ModelFormat
from triton_easy.converters.base import BaseConverter, ConversionError, simplify_onnx


class PyTorchConverter(BaseConverter):
    """Converts generic PyTorch nn.Module or TorchScript (.pt/.ts) models to ONNX."""

    format_name = ModelFormat.PYTORCH

    def export_to_onnx(
        self, spec: ConversionSpec, work_dir: Path
    ) -> tuple[Path, list[str]]:
        try:
            import torch
        except ImportError as exc:
            raise ConversionError(
                "PyTorch (`torch`) is required to convert .pt/.pth/.ts models. "
                "Run `triton-easy install` first."
            ) from exc

        work_dir.mkdir(parents=True, exist_ok=True)
        dest_path = work_dir / f"{spec.resolved_model_name()}.onnx"

        model = None
        try:
            model = torch.jit.load(str(spec.model_path), map_location="cpu")
        except Exception:
            try:
                loaded = torch.load(str(spec.model_path), map_location="cpu", weights_only=False)
            except Exception as exc:
                raise ConversionError(f"Failed to load PyTorch model: {exc}") from exc

            if isinstance(loaded, dict) and not hasattr(loaded, "forward"):
                raise ConversionError(
                    "The .pt file contains a state_dict rather than a full nn.Module or TorchScript model. "
                    "Save it via `torch.jit.trace` / `torch.jit.script` or export to ONNX first."
                )
            model = loaded

        model.eval()
        shape = spec.input_shape or [1, 3, spec.imgsz, spec.imgsz]
        dummy = torch.randn(*shape, dtype=torch.float32)

        dynamic_axes = None
        if spec.batch_profile.dynamic_batching:
            dynamic_axes = {"input": {0: "batch"}, "output": {0: "batch"}}

        try:
            try:
                torch.onnx.export(
                    model,
                    dummy,
                    str(dest_path),
                    opset_version=spec.opset,
                    input_names=["input"],
                    output_names=["output"],
                    dynamic_axes=dynamic_axes,
                    do_constant_folding=True,
                    dynamo=False,
                )
            except TypeError:
                torch.onnx.export(
                    model,
                    dummy,
                    str(dest_path),
                    opset_version=spec.opset,
                    input_names=["input"],
                    output_names=["output"],
                    dynamic_axes=dynamic_axes,
                    do_constant_folding=True,
                )
        except Exception as exc:
            if "onnx" in str(exc).lower() and "not installed" in str(exc).lower():
                raise ConversionError(
                    "Package `onnx` is required by PyTorch's ONNX exporter for this model. "
                    "Run `triton-easy install` or `pip install onnx`."
                ) from exc
            raise ConversionError(f"PyTorch -> ONNX export failed: {exc}") from exc

        if spec.simplify:
            simplify_onnx(dest_path)

        return dest_path, []
