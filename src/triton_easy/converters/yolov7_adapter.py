"""Legacy YOLOv7 & YOLOv5 PyTorch checkpoint converter."""

from __future__ import annotations

from pathlib import Path

from triton_easy.config import ConversionSpec, ModelFormat
from triton_easy.converters.base import BaseConverter, ConversionError, simplify_onnx


class YoloV7Converter(BaseConverter):
    """Exports legacy YOLOv7 / YOLOv5 .pt models to clean ONNX."""

    format_name = ModelFormat.YOLOV7

    def export_to_onnx(
        self, spec: ConversionSpec, work_dir: Path
    ) -> tuple[Path, list[str]]:
        try:
            import torch
        except ImportError as exc:
            raise ConversionError(
                "PyTorch (`torch`) is required to convert YOLOv7/YOLOv5 .pt models. "
                "Run `triton-easy install` first."
            ) from exc

        work_dir.mkdir(parents=True, exist_ok=True)
        dest_path = work_dir / f"{spec.resolved_model_name()}.onnx"

        class_names: list[str] = []
        model = None

        # 1. Try TorchScript first (self-contained exported YOLOv7/v5)
        try:
            model = torch.jit.load(str(spec.model_path), map_location="cpu")
            model.eval()
        except Exception:
            model = None

        # 2. Load standard PyTorch checkpoint dict (ckpt["ema"] or ckpt["model"])
        if model is None:
            try:
                ckpt = torch.load(str(spec.model_path), map_location="cpu", weights_only=False)
            except ModuleNotFoundError as exc:
                raise ConversionError(
                    f"Legacy YOLOv7/v5 checkpoint depends on custom module `{exc.name}`. "
                    "Add the YOLOv7 repository root to PYTHONPATH (e.g. `PYTHONPATH=/path/to/yolov7`) "
                    "or export it to ONNX using YOLOv7's `export.py` and pass the `.onnx` file to `triton-easy`."
                ) from exc
            except Exception as exc:
                raise ConversionError(f"Failed to load YOLOv7/v5 checkpoint: {exc}") from exc

            if isinstance(ckpt, dict):
                raw_model = ckpt.get("ema") or ckpt.get("model")
                if raw_model is None:
                    raise ConversionError(
                        "Checkpoint dict does not contain 'model' or 'ema' keys."
                    )
                model = raw_model.float()
                if hasattr(model, "fuse"):
                    try:
                        model = model.fuse()
                    except Exception:
                        pass
                model.eval()
                names = getattr(model, "names", None) or ckpt.get("names")
                if isinstance(names, dict):
                    class_names = [str(v) for _, v in sorted(names.items(), key=lambda kv: int(kv[0]))]
                elif isinstance(names, list):
                    class_names = [str(v) for v in names]
            elif hasattr(ckpt, "eval"):
                model = ckpt.float().eval()
            else:
                raise ConversionError("Unrecognized YOLOv7/v5 checkpoint structure.")

        # Disable training grid export flags if present on Detect/IDetect layers
        if hasattr(model, "model") and hasattr(model.model, "__getitem__"):
            try:
                last_layer = model.model[-1]
                if hasattr(last_layer, "export"):
                    last_layer.export = False
            except Exception:
                pass

        shape = spec.input_shape or [1, 3, spec.imgsz, spec.imgsz]
        dummy = torch.zeros(*shape, dtype=torch.float32)

        dynamic_axes = None
        if spec.batch_profile.dynamic_batching:
            dynamic_axes = {"images": {0: "batch"}, "output0": {0: "batch"}}

        try:
            try:
                torch.onnx.export(
                    model,
                    dummy,
                    str(dest_path),
                    opset_version=spec.opset,
                    input_names=["images"],
                    output_names=["output0"],
                    dynamic_axes=dynamic_axes,
                    do_constant_folding=True,
                    dynamo=False,
                )
            except TypeError:
                # Older PyTorch versions do not accept dynamo=False
                torch.onnx.export(
                    model,
                    dummy,
                    str(dest_path),
                    opset_version=spec.opset,
                    input_names=["images"],
                    output_names=["output0"],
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

        return dest_path, class_names
