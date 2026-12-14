"""End-to-end conversion pipeline orchestrating hardware checks, export, TRT compile, and Triton scaffolding."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from triton_easy.annotations import load_dataset_info
from triton_easy.config import (
    ConversionResult,
    ConversionSpec,
    ModelFormat,
    TaskType,
    TritonBackend,
)
from triton_easy.converters import (
    ConversionError,
    build_tensorrt_engine,
    detect_model_format,
    get_converter,
    inspect_onnx_model,
    write_remote_trt_build_scripts,
)
from triton_easy.env_manager import write_install_scripts
from triton_easy.hardware import analyze_compatibility
from triton_easy.triton_builder import build_triton_repository
from triton_easy.verifier import verify_onnx_model


def run_conversion_pipeline(spec: ConversionSpec) -> ConversionResult:
    """Execute the full model -> Triton Inference Server repository conversion pipeline."""
    if not spec.model_path.exists():
        raise FileNotFoundError(f"Model path does not exist: {spec.model_path}")

    output_dir = spec.output_dir.resolve()
    work_dir = output_dir / "artifacts"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Detect model format if AUTO
    model_format = (
        detect_model_format(spec.model_path)
        if spec.model_format == ModelFormat.AUTO
        else spec.model_format
    )

    # 2. Analyze target GPU & host compatibility
    compat = analyze_compatibility(
        gpu_query=spec.gpu_name,
        model_format=model_format,
        requested_backend=spec.backend,
        requested_precision=spec.precision,
    )
    warnings = list(compat.warnings)

    # 3. Parse dataset / annotations
    dataset_info = load_dataset_info(spec.dataset_dir, spec.annotation_type)
    if dataset_info.task_type == TaskType.GENERIC and model_format in (
        ModelFormat.YOLOV5,
        ModelFormat.YOLOV7,
        ModelFormat.YOLOV8,
        ModelFormat.YOLOV9,
        ModelFormat.YOLOV10,
        ModelFormat.YOLOV11,
    ):
        dataset_info.task_type = TaskType.DETECTION

    # 4. Write GPU library install scripts alongside output
    install_scripts = write_install_scripts(compat, output_dir)

    # 5. Export to intermediate ONNX (or keep TorchScript for PyTorch backend)
    model_name = spec.resolved_model_name()
    target_backend = compat.recommended_backend

    onnx_path: Path | None = None
    compiled_path: Path

    if target_backend == TritonBackend.PYTORCH and model_format == ModelFormat.TORCHSCRIPT:
        # Export an ONNX copy only for tensor inspection if possible, else inspect via converter
        converter = get_converter(model_format)
        onnx_path, extracted_classes = converter.export_to_onnx(spec, work_dir)
        compiled_path = work_dir / f"{model_name}.pt"
        shutil.copy2(spec.model_path, compiled_path)
    else:
        converter = get_converter(model_format)
        onnx_path, extracted_classes = converter.export_to_onnx(spec, work_dir)
        compiled_path = onnx_path

    if not dataset_info.class_names and extracted_classes:
        dataset_info.class_names = extracted_classes

    # 6. Introspect tensor metadata from ONNX
    assert onnx_path is not None
    metadata = inspect_onnx_model(
        onnx_path=onnx_path,
        model_name=model_name,
        model_format=model_format,
        backend=target_backend,
        default_imgsz=spec.imgsz,
    )

    # 7. Compile TensorRT .plan when targeting TensorRT
    trt_scripts: dict[str, Path] = {}
    if target_backend == TritonBackend.TENSORRT:
        plan_dest = work_dir / f"{model_name}.plan"
        if compat.cross_gpu_mismatch or compat.target_gpu.is_cpu:
            warnings.append(
                "Skipped local TensorRT compilation due to cross-GPU/CPU host. "
                "Packaged ONNX Runtime backend for immediate serving and generated "
                "`build_trt_on_target_gpu.sh/.ps1` to compile `.plan` on the target GPU."
            )
            target_backend = TritonBackend.ONNXRUNTIME
            metadata.backend = TritonBackend.ONNXRUNTIME
            compiled_path = onnx_path
        else:
            try:
                compiled_path = build_tensorrt_engine(
                    onnx_path=onnx_path,
                    plan_path=plan_dest,
                    metadata=metadata,
                    spec=spec,
                    dataset_info=dataset_info,
                )
            except ConversionError as exc:
                warnings.append(
                    f"TensorRT compilation unavailable locally ({exc}). "
                    "Falling back to ONNX Runtime backend in Triton and generating "
                    "target-GPU TensorRT build scripts."
                )
                target_backend = TritonBackend.ONNXRUNTIME
                metadata.backend = TritonBackend.ONNXRUNTIME
                compiled_path = onnx_path

    # Always generate remote/container TRT build scripts for non-CPU GPUs
    if not compat.target_gpu.is_cpu:
        rel_onnx = f"artifacts/{onnx_path.name}"
        rel_plan = f"model_repository/{model_name}/1/model.plan"
        trt_scripts = write_remote_trt_build_scripts(
            onnx_rel_path=rel_onnx,
            plan_rel_path=rel_plan,
            metadata=metadata,
            spec=spec,
            triton_image=compat.triton_docker_image,
            output_dir=output_dir,
        )

    # 8. Build Triton Model Repository + Serving Bundle
    artifacts = build_triton_repository(
        compiled_model_path=compiled_path,
        metadata=metadata,
        spec=spec,
        dataset_info=dataset_info,
        triton_image=compat.triton_docker_image,
        is_cpu=compat.target_gpu.is_cpu,
    )
    artifacts["install_ps1"] = str(install_scripts["powershell"])
    artifacts["install_sh"] = str(install_scripts["bash"])
    if trt_scripts:
        artifacts["build_trt_sh"] = str(trt_scripts["bash"])
        artifacts["build_trt_ps1"] = str(trt_scripts["powershell"])

    # 9. Verify exported ONNX via smoke test / parity check
    parity_report: dict = {}
    if spec.run_parity_check:
        parity_report = verify_onnx_model(
            onnx_path=onnx_path,
            metadata=metadata,
            dataset_info=dataset_info,
            reference_model_path=spec.model_path,
        )

    # 10. Write conversion_report.json
    report_payload = {
        "model_name": model_name,
        "source_model": str(spec.model_path),
        "detected_format": model_format.value,
        "backend": target_backend.value,
        "precision": spec.precision.value,
        "task_type": dataset_info.task_type.value,
        "annotation_type": dataset_info.annotation_type.value,
        "num_classes": dataset_info.num_classes,
        "compatibility": compat.to_dict(),
        "parity": parity_report,
        "warnings": warnings,
        "artifacts": artifacts,
    }
    report_path = output_dir / "conversion_report.json"
    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    artifacts["report"] = str(report_path)

    return ConversionResult(
        success=True,
        model_name=model_name,
        backend=target_backend,
        triton_repo_dir=Path(artifacts["model_repository"]),
        output_dir=output_dir,
        onnx_path=onnx_path,
        compiled_model_path=compiled_path,
        ensemble_name=artifacts.get("ensemble_name"),
        triton_image=compat.triton_docker_image,
        warnings=warnings,
        parity_report=parity_report,
        artifacts=artifacts,
    )
