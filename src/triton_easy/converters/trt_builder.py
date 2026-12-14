"""TensorRT engine (.plan) builder with FP32/FP16/INT8 calibration and remote build scripts."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from triton_easy.config import ConversionSpec, DatasetInfo, ModelMetadata, Precision
from triton_easy.converters.base import ConversionError


def _shape_str(dims: list[int], batch_size: int, input_size: tuple[int, int] = (640, 640)) -> str:
    resolved = []
    for i, d in enumerate(dims):
        if d > 0:
            resolved.append(d)
        elif i == 0:
            resolved.append(batch_size)
        elif len(dims) == 4 and i == 2:
            resolved.append(input_size[0])
        elif len(dims) == 4 and i == 3:
            resolved.append(input_size[1])
        else:
            resolved.append(1)
    return "x".join(str(x) for x in resolved)


def build_trtexec_command(
    onnx_path: Path,
    plan_path: Path,
    metadata: ModelMetadata,
    spec: ConversionSpec,
    trtexec_bin: str = "trtexec",
) -> list[str]:
    """Construct a trtexec command with explicit dynamic batch optimization profiles."""
    cmd = [
        trtexec_bin,
        f"--onnx={onnx_path}",
        f"--saveEngine={plan_path}",
    ]

    if spec.precision == Precision.FP16:
        cmd.append("--fp16")
    elif spec.precision == Precision.INT8:
        cmd.extend(["--int8", "--fp16"])

    if metadata.has_dynamic_batch and metadata.inputs:
        bp = spec.batch_profile
        min_parts, opt_parts, max_parts = [], [], []
        for inp in metadata.inputs:
            min_parts.append(f"{inp.name}:{_shape_str(inp.shape, bp.min_batch_size, metadata.input_size)}")
            opt_parts.append(f"{inp.name}:{_shape_str(inp.shape, bp.opt_batch_size, metadata.input_size)}")
            max_parts.append(f"{inp.name}:{_shape_str(inp.shape, bp.max_batch_size, metadata.input_size)}")
        cmd.append(f"--minShapes={','.join(min_parts)}")
        cmd.append(f"--optShapes={','.join(opt_parts)}")
        cmd.append(f"--maxShapes={','.join(max_parts)}")

    return cmd


def _build_with_python_api(
    onnx_path: Path,
    plan_path: Path,
    metadata: ModelMetadata,
    spec: ConversionSpec,
    dataset_info: DatasetInfo | None,
) -> Path:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise ConversionError("TensorRT ONNX parse errors:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4 GiB

    if spec.precision == Precision.FP16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    elif spec.precision == Precision.INT8 and builder.platform_has_fast_int8:
        config.set_flag(trt.BuilderFlag.INT8)
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        calibrator = _create_int8_calibrator(trt, metadata, spec, dataset_info)
        if calibrator is not None:
            config.int8_calibrator = calibrator

    if metadata.has_dynamic_batch:
        profile = builder.create_optimization_profile()
        bp = spec.batch_profile
        for i in range(network.num_inputs):
            inp = network.get_input(i)
            dims = list(inp.shape)
            h, w = metadata.input_size

            def _resolve(bs: int) -> tuple[int, ...]:
                out = []
                for idx, d in enumerate(dims):
                    if d > 0:
                        out.append(d)
                    elif idx == 0:
                        out.append(bs)
                    elif len(dims) == 4 and idx == 2:
                        out.append(h)
                    elif len(dims) == 4 and idx == 3:
                        out.append(w)
                    else:
                        out.append(1)
                return tuple(out)

            profile.set_shape(inp.name, _resolve(bp.min_batch_size), _resolve(bp.opt_batch_size), _resolve(bp.max_batch_size))
        config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise ConversionError("TensorRT failed to build serialized engine.")

    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_bytes(bytes(serialized))
    return plan_path


def _create_int8_calibrator(trt, metadata: ModelMetadata, spec: ConversionSpec, dataset_info: DatasetInfo | None):
    """Create an IInt8EntropyCalibrator2 backed by sample images (or synthetic tensors if none)."""
    try:
        import numpy as np
        import torch
        from PIL import Image
    except ImportError:
        return None

    h, w = metadata.input_size
    sample_paths = (dataset_info.sample_images if dataset_info else [])[: spec.calibration_images]
    cache_file = spec.output_dir / f"{spec.resolved_model_name()}_int8.cache"

    class _EntropyCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self) -> None:
            super().__init__()
            self.index = 0
            self.total = max(len(sample_paths), 8)
            self.device_buf = torch.empty((1, 3, h, w), dtype=torch.float32, device="cuda")

        def get_batch_size(self) -> int:
            return 1

        def get_batch(self, names: list[str]) -> list[int] | None:
            if self.index >= self.total:
                return None
            if self.index < len(sample_paths):
                img = Image.open(sample_paths[self.index]).convert("RGB").resize((w, h))
                arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
                tensor = torch.from_numpy(arr).unsqueeze(0)
            else:
                tensor = torch.rand((1, 3, h, w), dtype=torch.float32)
            self.device_buf.copy_(tensor)
            self.index += 1
            return [int(self.device_buf.data_ptr())]

        def read_calibration_cache(self):
            if cache_file.is_file():
                return cache_file.read_bytes()
            return None

        def write_calibration_cache(self, cache) -> None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_bytes(bytes(cache))

    return _EntropyCalibrator()


def build_tensorrt_engine(
    onnx_path: Path,
    plan_path: Path,
    metadata: ModelMetadata,
    spec: ConversionSpec,
    dataset_info: DatasetInfo | None = None,
) -> Path:
    """Compile an ONNX model to a TensorRT .plan engine using TensorRT Python API or trtexec."""
    try:
        import tensorrt  # noqa: F401

        return _build_with_python_api(onnx_path, plan_path, metadata, spec, dataset_info)
    except ImportError:
        pass

    trtexec_bin = shutil.which("trtexec")
    if trtexec_bin:
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = build_trtexec_command(onnx_path, plan_path, metadata, spec, trtexec_bin=trtexec_bin)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not plan_path.is_file():
            raise ConversionError(
                f"trtexec compilation failed (exit {proc.returncode}): {proc.stderr or proc.stdout}"
            )
        return plan_path

    raise ConversionError(
        "Neither `tensorrt` Python package nor `trtexec` CLI was found on this machine. "
        "Run `triton-easy install` or pass `--backend onnxruntime` (or run the generated "
        "build_trt_engine script inside the target GPU's NGC container)."
    )


def write_remote_trt_build_scripts(
    onnx_rel_path: str,
    plan_rel_path: str,
    metadata: ModelMetadata,
    spec: ConversionSpec,
    triton_image: str,
    output_dir: Path,
) -> dict[str, Path]:
    """Write target-GPU TensorRT build scripts so users can compile .plan inside the exact Triton container."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_trtexec_command(
        onnx_path=Path(f"/workspace/{onnx_rel_path}"),
        plan_path=Path(f"/workspace/{plan_rel_path}"),
        metadata=metadata,
        spec=spec,
        trtexec_bin="/usr/src/tensorrt/bin/trtexec",
    )
    cmd_str = " ".join(cmd)

    sh_path = output_dir / "build_trt_on_target_gpu.sh"
    sh_path.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                "# Run this script on the target NVIDIA GPU machine to build an architecture-matched TensorRT .plan",
                f'docker run --rm --gpus all -v "$(pwd)":/workspace {triton_image} \\',
                f"  {cmd_str}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    try:
        os.chmod(sh_path, 0o755)
    except OSError:
        pass

    ps_path = output_dir / "build_trt_on_target_gpu.ps1"
    ps_path.write_text(
        "\n".join(
            [
                "# Run this script on the target NVIDIA GPU machine to build an architecture-matched TensorRT .plan",
                "$ErrorActionPreference = 'Stop'",
                f'docker run --rm --gpus all -v "${{PWD}}:/workspace" {triton_image} {cmd_str}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return {"bash": sh_path, "powershell": ps_path}
