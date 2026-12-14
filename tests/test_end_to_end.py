"""End-to-end conversion pipeline and CLI integration tests."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

from triton_easy.cli import main as cli_main
from triton_easy.config import (
    AnnotationType,
    ConversionSpec,
    ModelFormat,
    Precision,
    TritonBackend,
)
from triton_easy.converters.base import ConversionError
from triton_easy.pipeline import run_conversion_pipeline


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _pb_varint(field_num: int, value: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(value)


def _pb_bytes(field_num: int, payload: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _build_minimal_onnx_bytes(height: int = 64, width: int = 64) -> bytes:
    """Build a valid ONNX ModelProto (ir_version=8, opset=17, Relu on [batch, 3, H, W]) without needing `onnx`."""

    def _dim_param(name: str) -> bytes:
        return _pb_bytes(2, name.encode("utf-8"))

    def _dim_value(val: int) -> bytes:
        return _pb_varint(1, val)

    def _value_info(name: str, dims: list[int | str]) -> bytes:
        shape_bytes = b"".join(
            _pb_bytes(1, _dim_param(d) if isinstance(d, str) else _dim_value(d))
            for d in dims
        )
        tensor_type = _pb_varint(1, 1) + _pb_bytes(2, shape_bytes)  # elem_type=1 (FLOAT)
        type_proto = _pb_bytes(1, tensor_type)
        return _pb_bytes(1, name.encode("utf-8")) + _pb_bytes(2, type_proto)

    node = (
        _pb_bytes(1, b"images")
        + _pb_bytes(2, b"output0")
        + _pb_bytes(4, b"Relu")
    )
    inp = _value_info("images", ["batch", 3, height, width])
    out = _value_info("output0", ["batch", 3, height, width])
    graph = (
        _pb_bytes(1, node)
        + _pb_bytes(2, b"dummy_vision_graph")
        + _pb_bytes(11, inp)
        + _pb_bytes(12, out)
    )
    opset = _pb_varint(2, 17)
    return _pb_varint(1, 8) + _pb_bytes(7, graph) + _pb_bytes(8, opset)


class TestEndToEndPipeline(unittest.TestCase):
    def _create_dataset(self, root: Path) -> Path:
        ds_dir = root / "dataset"
        (ds_dir / "images").mkdir(parents=True)
        (ds_dir / "labels").mkdir(parents=True)
        (ds_dir / "data.yaml").write_text(
            yaml.safe_dump({"names": ["person", "car", "dog"]}),
            encoding="utf-8",
        )
        (ds_dir / "labels" / "sample.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
        Image.new("RGB", (64, 64), color=(120, 180, 90)).save(ds_dir / "images" / "sample.png")
        return ds_dir

    def test_full_onnx_pipeline_generates_triton_repo_and_passes_smoke_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = self._create_dataset(root)
            model_path = root / "yolov8_demo.onnx"
            model_path.write_bytes(_build_minimal_onnx_bytes(64, 64))
            out_dir = root / "triton_out"

            spec = ConversionSpec(
                model_path=model_path,
                output_dir=out_dir,
                gpu_name="RTX 5080",
                model_format=ModelFormat.AUTO,
                annotation_type=AnnotationType.AUTO,
                dataset_dir=ds_dir,
                backend=TritonBackend.ONNXRUNTIME,
                precision=Precision.FP16,
                imgsz=64,
                simplify=False,
                include_ensemble=True,
                run_parity_check=True,
            )
            result = run_conversion_pipeline(spec)

            self.assertTrue(result.success)
            self.assertEqual(result.backend, TritonBackend.ONNXRUNTIME)
            self.assertEqual(result.ensemble_name, "yolov8_demo_ensemble")

            repo = result.triton_repo_dir
            self.assertTrue((repo / "yolov8_demo" / "1" / "model.onnx").is_file())
            self.assertTrue((repo / "yolov8_demo" / "config.pbtxt").is_file())
            self.assertTrue((repo / "yolov8_demo_preprocess" / "1" / "model.py").is_file())
            self.assertTrue((repo / "yolov8_demo_postprocess" / "1" / "model.py").is_file())
            self.assertTrue((repo / "yolov8_demo_ensemble" / "config.pbtxt").is_file())
            self.assertTrue((repo / "yolov8_demo_ensemble" / "1").is_dir())

            # Verify serving bundle files
            self.assertTrue((out_dir / "docker-compose.yml").is_file())
            self.assertTrue((out_dir / "run_triton.ps1").is_file())
            self.assertTrue((out_dir / "run_triton.sh").is_file())
            self.assertTrue((out_dir / "build_trt_on_target_gpu.ps1").is_file())
            self.assertTrue((out_dir / "install_libs.ps1").is_file())
            self.assertTrue((out_dir / "client.py").is_file())
            self.assertTrue((out_dir / "labels.txt").is_file())
            self.assertTrue((out_dir / "conversion_report.json").is_file())

            # Verify core config.pbtxt introspected exact dynamic shape [3, 64, 64]
            core_cfg = (repo / "yolov8_demo" / "config.pbtxt").read_text(encoding="utf-8")
            self.assertIn("dims: [ 3, 64, 64 ]", core_cfg)
            self.assertIn("dynamic_batching {", core_cfg)

            # Verify generated Python files have valid syntax
            for py_file in [
                repo / "yolov8_demo_preprocess" / "1" / "model.py",
                repo / "yolov8_demo_postprocess" / "1" / "model.py",
                out_dir / "client.py",
            ]:
                compile(py_file.read_text(encoding="utf-8"), str(py_file), "exec")

            # Verify ONNX Runtime smoke test passed using the real sample PNG
            self.assertEqual(result.parity_report.get("status"), "passed")
            self.assertIsNotNone(result.parity_report.get("used_sample_image"))

            # Verify JSON report is well-formed
            report_data = json.loads((out_dir / "conversion_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report_data["num_classes"], 3)
            self.assertEqual(report_data["task_type"], "detection")
            self.assertEqual(report_data["compatibility"]["target_gpu"], "RTX 5080")

    def test_torchscript_yolov7_export_or_actionable_missing_onnx_error(self) -> None:
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed")

        import torch

        class _TinyModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.conv(x)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            traced = torch.jit.trace(_TinyModel().eval(), torch.randn(1, 3, 32, 32))
            model_path = root / "yolov7_tiny.pt"
            traced.save(str(model_path))

            spec = ConversionSpec(
                model_path=model_path,
                output_dir=root / "out",
                gpu_name="CPU",
                model_format=ModelFormat.YOLOV7,
                backend=TritonBackend.ONNXRUNTIME,
                imgsz=32,
                simplify=False,
            )

            if importlib.util.find_spec("onnx") is None:
                with self.assertRaises(ConversionError) as ctx:
                    run_conversion_pipeline(spec)
                self.assertIn("triton-easy install", str(ctx.exception))
            else:
                res = run_conversion_pipeline(spec)
                self.assertTrue(res.success)
                self.assertEqual(res.parity_report.get("status"), "passed")
                self.assertTrue(res.parity_report.get("parity", {}).get("within_tolerance"))

    def test_cli_commands_and_convert_end_to_end(self) -> None:
        self.assertEqual(cli_main(["gpus"]), 0)
        self.assertEqual(cli_main(["check", "--gpu", "RTX 5080", "--json"]), 0)
        self.assertEqual(cli_main(["install", "--gpu", "A100", "--format", "yolov8", "--dry-run"]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "demo.onnx"
            model_path.write_bytes(_build_minimal_onnx_bytes(64, 64))
            out_dir = root / "cli_out"
            rc = cli_main(
                [
                    "convert",
                    str(model_path),
                    "--gpu",
                    "T4",
                    "--backend",
                    "onnxruntime",
                    "--output",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "model_repository" / "demo" / "1" / "model.onnx").is_file())


if __name__ == "__main__":
    unittest.main()
