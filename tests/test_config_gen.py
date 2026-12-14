"""Unit tests for Triton config.pbtxt generation and structural validation."""

from __future__ import annotations

import unittest
from pathlib import Path

from triton_easy.config import (
    BatchProfile,
    ConversionSpec,
    ModelFormat,
    ModelMetadata,
    TaskType,
    TensorSpec,
    TritonBackend,
)
from triton_easy.triton_builder.config_gen import (
    generate_ensemble_config_pbtxt,
    generate_model_config_pbtxt,
    validate_config_pbtxt,
)


class TestTritonConfigGen(unittest.TestCase):
    def _sample_metadata(self, backend: TritonBackend = TritonBackend.TENSORRT, dynamic: bool = True) -> ModelMetadata:
        b = -1 if dynamic else 1
        return ModelMetadata(
            model_name="yolov8n",
            model_format=ModelFormat.YOLOV8,
            backend=backend,
            inputs=[TensorSpec(name="images", dtype="TYPE_FP32", shape=[b, 3, 640, 640])],
            outputs=[TensorSpec(name="output0", dtype="TYPE_FP32", shape=[b, 84, 8400])],
            has_dynamic_batch=dynamic,
            input_size=(640, 640),
        )

    def test_dynamic_batching_strips_leading_batch_dim(self) -> None:
        meta = self._sample_metadata(backend=TritonBackend.TENSORRT, dynamic=True)
        spec = ConversionSpec(
            model_path=Path("yolov8n.pt"),
            output_dir=Path("out"),
            batch_profile=BatchProfile(max_batch_size=8, dynamic_batching=True),
        )
        cfg = generate_model_config_pbtxt(meta, spec, is_cpu=False)
        self.assertEqual(validate_config_pbtxt(cfg), [])
        self.assertIn('platform: "tensorrt_plan"', cfg)
        self.assertIn("max_batch_size: 8", cfg)
        self.assertIn("dims: [ 3, 640, 640 ]", cfg)
        self.assertIn("dims: [ 84, 8400 ]", cfg)
        self.assertIn("dynamic_batching {", cfg)
        self.assertIn("kind: KIND_GPU", cfg)

    def test_static_batch_preserves_full_shape_and_cpu(self) -> None:
        meta = self._sample_metadata(backend=TritonBackend.ONNXRUNTIME, dynamic=False)
        spec = ConversionSpec(
            model_path=Path("model.onnx"),
            output_dir=Path("out"),
        )
        cfg = generate_model_config_pbtxt(meta, spec, is_cpu=True)
        self.assertEqual(validate_config_pbtxt(cfg), [])
        self.assertIn('platform: "onnxruntime_onnx"', cfg)
        self.assertIn("max_batch_size: 0", cfg)
        self.assertIn("dims: [ 1, 3, 640, 640 ]", cfg)
        self.assertIn("kind: KIND_CPU", cfg)
        self.assertNotIn("dynamic_batching", cfg)

    def test_ensemble_config_valid(self) -> None:
        meta = self._sample_metadata(backend=TritonBackend.ONNXRUNTIME, dynamic=True)
        ens = generate_ensemble_config_pbtxt(
            ensemble_name="yolov8n_ensemble",
            preprocess_name="yolov8n_preprocess",
            core_model_name="yolov8n",
            postprocess_name="yolov8n_postprocess",
            metadata=meta,
            task_type=TaskType.DETECTION,
            max_batch_size=8,
        )
        self.assertEqual(validate_config_pbtxt(ens), [])
        self.assertIn('platform: "ensemble"', ens)
        self.assertIn('model_name: "yolov8n_preprocess"', ens)
        self.assertIn('model_name: "yolov8n_postprocess"', ens)


if __name__ == "__main__":
    unittest.main()
