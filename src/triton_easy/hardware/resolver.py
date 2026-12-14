"""GPU compatibility resolver: maps target GPU + host state -> required drivers, libs, and Triton image."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from packaging.version import InvalidVersion, Version

from triton_easy.config import ModelFormat, Precision, TritonBackend
from triton_easy.hardware.detector import HostEnvironment, detect_host_environment

MATRIX_PATH = Path(__file__).parent / "gpu_matrix.yaml"


@dataclass
class GPUProfile:
    canonical_name: str
    architecture_key: str
    architecture_name: str
    compute_capability: str
    sm: str
    vram_gb: int
    supported_precisions: list[str]
    min_driver_linux: str
    min_driver_windows: str
    recommended_cuda: str
    cudnn: str
    tensorrt: str
    triton_image: str
    pytorch_index_url: str
    onnxruntime_package: str
    notes: str = ""

    @property
    def is_cpu(self) -> bool:
        return self.architecture_key == "cpu"

    @property
    def is_jetson(self) -> bool:
        return self.architecture_key.startswith("jetson")


@dataclass
class CompatibilityReport:
    target_gpu: GPUProfile
    host: HostEnvironment
    driver_status: str  # "ok", "upgrade_needed", "missing", "not_required", "manual_check"
    min_driver_required: str
    driver_install_hint: str
    cross_gpu_mismatch: bool = False
    recommended_backend: TritonBackend = TritonBackend.TENSORRT
    recommended_precisions: list[str] = field(default_factory=list)
    pip_install_plan: list[dict[str, Any]] = field(default_factory=list)
    missing_packages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    triton_docker_image: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_gpu": self.target_gpu.canonical_name,
            "architecture": self.target_gpu.architecture_name,
            "compute_capability": self.target_gpu.compute_capability,
            "sm": self.target_gpu.sm,
            "vram_gb": self.target_gpu.vram_gb,
            "recommended_cuda": self.target_gpu.recommended_cuda,
            "recommended_cudnn": self.target_gpu.cudnn,
            "recommended_tensorrt": self.target_gpu.tensorrt,
            "triton_docker_image": self.triton_docker_image,
            "host_os": self.host.os_name,
            "host_driver": self.host.driver_version,
            "min_driver_required": self.min_driver_required,
            "driver_status": self.driver_status,
            "driver_install_hint": self.driver_install_hint,
            "cross_gpu_mismatch": self.cross_gpu_mismatch,
            "recommended_backend": self.recommended_backend.value,
            "recommended_precisions": self.recommended_precisions,
            "missing_packages": self.missing_packages,
            "pip_install_plan": self.pip_install_plan,
            "warnings": self.warnings,
        }


def load_gpu_matrix(path: Path = MATRIX_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_supported_gpus() -> list[str]:
    matrix = load_gpu_matrix()
    return list(matrix.get("gpus", {}).keys())


def _normalize(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").replace("-", " ").split())


def resolve_gpu_profile(gpu_query: str, host: HostEnvironment | None = None) -> GPUProfile:
    """Resolve a GPU name (or 'auto') into a concrete GPUProfile from gpu_matrix.yaml."""
    matrix = load_gpu_matrix()
    architectures = matrix["architectures"]
    gpus = matrix["gpus"]

    query = (gpu_query or "auto").strip()
    if query.lower() == "auto":
        env = host or detect_host_environment()
        if env.primary_gpu:
            query = env.primary_gpu.name
        else:
            query = "CPU"

    norm_query = _normalize(query)

    # 1. Exact canonical match or exact alias match
    for canonical, meta in gpus.items():
        if _normalize(canonical) == norm_query:
            return _build_profile(canonical, meta, architectures)
        for alias in meta.get("aliases", []):
            if _normalize(alias) == norm_query:
                return _build_profile(canonical, meta, architectures)

    # 2. Substring match (prefer longest matching canonical/alias to avoid "4070" beating "4070 Ti")
    best_match: tuple[int, str, dict[str, Any]] | None = None
    for canonical, meta in gpus.items():
        candidates = [canonical, *meta.get("aliases", [])]
        for cand in candidates:
            nc = _normalize(cand)
            if nc and (nc in norm_query or norm_query in nc):
                score = len(nc)
                if best_match is None or score > best_match[0]:
                    best_match = (score, canonical, meta)

    if best_match is not None:
        return _build_profile(best_match[1], best_match[2], architectures)

    # 3. Fallback by compute capability if local GPU was queried
    if host and host.primary_gpu and host.primary_gpu.compute_capability:
        cc = host.primary_gpu.compute_capability
        for arch_key, arch in architectures.items():
            if arch.get("compute_capability") == cc:
                vram = max(1, round(host.primary_gpu.memory_total_mb / 1024))
                return _build_profile(
                    host.primary_gpu.name,
                    {"architecture": arch_key, "vram_gb": vram},
                    architectures,
                )

    raise ValueError(
        f"Unknown GPU '{gpu_query}'. Supported GPUs include: {', '.join(list(gpus.keys())[:12])}, ... "
        "(run `triton-easy gpus` to see the full list)."
    )


def _build_profile(
    canonical: str, meta: dict[str, Any], architectures: dict[str, Any]
) -> GPUProfile:
    arch_key = meta["architecture"]
    arch = architectures[arch_key]
    return GPUProfile(
        canonical_name=canonical,
        architecture_key=arch_key,
        architecture_name=arch["name"],
        compute_capability=str(arch["compute_capability"]),
        sm=arch["sm"],
        vram_gb=int(meta.get("vram_gb", 0)),
        supported_precisions=list(arch["supported_precisions"]),
        min_driver_linux=str(arch["min_driver_linux"]),
        min_driver_windows=str(arch["min_driver_windows"]),
        recommended_cuda=str(arch["recommended_cuda"]),
        cudnn=str(arch["cudnn"]),
        tensorrt=str(arch["tensorrt"]),
        triton_image=str(arch["triton_image"]),
        pytorch_index_url=str(arch["pytorch_index_url"]),
        onnxruntime_package=str(arch["onnxruntime_package"]),
        notes=str(arch.get("notes", "")),
    )


def _compare_versions(current: str, minimum: str) -> bool | None:
    try:
        return Version(current) >= Version(minimum)
    except InvalidVersion:
        return None


def _driver_install_instructions(profile: GPUProfile, os_name: str, min_driver: str) -> str:
    if profile.is_cpu:
        return "No NVIDIA GPU driver required for CPU-only serving."
    if profile.is_jetson:
        return (
            f"Flash or upgrade Jetson using NVIDIA SDK Manager to {min_driver}: "
            "https://developer.nvidia.com/embedded/jetpack"
        )
    if os_name.lower() == "windows":
        return (
            f"Install NVIDIA Driver >= {min_driver} for Windows from "
            "https://www.nvidia.com/Download/index.aspx (Game Ready or Studio/Datacenter driver)."
        )
    major = min_driver.split(".")[0]
    return (
        f"Install NVIDIA Driver >= {min_driver} on Linux, e.g.: "
        f"`sudo apt-get update && sudo apt-get install -y nvidia-driver-{major}` "
        "or download from https://www.nvidia.com/Download/index.aspx"
    )


def build_pip_install_plan(
    profile: GPUProfile,
    model_format: ModelFormat = ModelFormat.AUTO,
    backend: TritonBackend = TritonBackend.AUTO,
) -> list[dict[str, Any]]:
    """Build ordered pip install steps tailored to the target GPU and model format."""
    steps: list[dict[str, Any]] = []

    # 1. PyTorch with matching CUDA wheel index
    steps.append(
        {
            "group": "pytorch",
            "packages": ["torch", "torchvision"],
            "extra_args": ["--index-url", profile.pytorch_index_url],
            "reason": f"PyTorch matched to {profile.canonical_name} (CUDA {profile.recommended_cuda})",
        }
    )

    # 2. Core ONNX / inference stack
    core_pkgs = ["numpy", "pillow", "onnx>=1.16.0", "onnxsim>=0.4.36", profile.onnxruntime_package]
    steps.append(
        {
            "group": "onnx",
            "packages": core_pkgs,
            "extra_args": [],
            "reason": "ONNX export, graph simplification, and ONNX Runtime verification",
        }
    )

    # 3. Format-specific packages
    if model_format in (
        ModelFormat.AUTO,
        ModelFormat.YOLOV8,
        ModelFormat.YOLOV9,
        ModelFormat.YOLOV10,
        ModelFormat.YOLOV11,
    ):
        steps.append(
            {
                "group": "yolo",
                "packages": ["ultralytics>=8.2.0"],
                "extra_args": [],
                "reason": "Ultralytics exporter for YOLOv8/v9/v10/v11 models",
            }
        )
    elif model_format == ModelFormat.TENSORFLOW:
        steps.append(
            {
                "group": "tensorflow",
                "packages": ["tensorflow", "tf2onnx>=1.16.0"],
                "extra_args": [],
                "reason": "TensorFlow SavedModel/Keras to ONNX conversion",
            }
        )

    # 4. TensorRT (for non-CPU, non-Jetson desktop/datacenter GPUs)
    if (
        not profile.is_cpu
        and not profile.is_jetson
        and backend in (TritonBackend.AUTO, TritonBackend.TENSORRT)
    ):
        trt_major = profile.tensorrt.split(".")[0]
        steps.append(
            {
                "group": "tensorrt",
                "packages": [f"tensorrt>={trt_major}.0,<{int(trt_major) + 1}.0"],
                "extra_args": [],
                "reason": f"TensorRT {profile.tensorrt} engine compilation for {profile.sm}",
            }
        )

    # 5. Triton client
    steps.append(
        {
            "group": "tritonclient",
            "packages": ["tritonclient[all]>=2.45.0"],
            "extra_args": [],
            "reason": "HTTP/gRPC client SDK for testing Triton Inference Server",
        }
    )

    return steps


def analyze_compatibility(
    gpu_query: str = "auto",
    model_format: ModelFormat = ModelFormat.AUTO,
    requested_backend: TritonBackend = TritonBackend.AUTO,
    requested_precision: Precision | None = None,
    host: HostEnvironment | None = None,
) -> CompatibilityReport:
    """Analyze target GPU requirements against the current host environment."""
    env = host or detect_host_environment()
    profile = resolve_gpu_profile(gpu_query, host=env)

    is_windows = env.os_name.lower() == "windows"
    min_driver = profile.min_driver_windows if is_windows else profile.min_driver_linux
    driver_hint = _driver_install_instructions(profile, env.os_name, min_driver)
    warnings: list[str] = []

    # Check driver status
    if profile.is_cpu:
        driver_status = "not_required"
    elif profile.is_jetson:
        driver_status = "manual_check"
        warnings.append(
            f"Target is embedded Jetson ({profile.canonical_name}). Verify {min_driver} on the Jetson device."
        )
    elif not env.driver_version:
        driver_status = "missing"
        warnings.append(
            f"No local NVIDIA driver detected. Target {profile.canonical_name} requires driver >= {min_driver}."
        )
    else:
        cmp = _compare_versions(env.driver_version, min_driver)
        if cmp is True:
            driver_status = "ok"
        elif cmp is False:
            driver_status = "upgrade_needed"
            warnings.append(
                f"Installed NVIDIA driver {env.driver_version} is older than required {min_driver} "
                f"for {profile.canonical_name} (CUDA {profile.recommended_cuda})."
            )
        else:
            driver_status = "manual_check"

    # Detect cross-GPU mismatch (host GPU architecture != target GPU architecture)
    cross_gpu_mismatch = False
    if not profile.is_cpu and env.primary_gpu:
        try:
            host_profile = resolve_gpu_profile(env.primary_gpu.name, host=env)
            if host_profile.sm != profile.sm:
                cross_gpu_mismatch = True
                warnings.append(
                    f"Cross-GPU target detected: local GPU is {host_profile.canonical_name} ({host_profile.sm}) "
                    f"but target GPU is {profile.canonical_name} ({profile.sm}). TensorRT .plan files are "
                    "architecture-specific and MUST be compiled on the target GPU architecture (or use "
                    "ONNX Runtime backend for portability)."
                )
        except ValueError:
            pass
    elif not profile.is_cpu and not env.has_gpu:
        cross_gpu_mismatch = True
        warnings.append(
            f"No local NVIDIA GPU found on this machine, while targeting {profile.canonical_name}. "
            "You can export to ONNX Runtime for Triton now, or run the generated TensorRT build script on the target GPU."
        )

    # Recommend backend
    if requested_backend != TritonBackend.AUTO:
        recommended_backend = requested_backend
        if requested_backend == TritonBackend.TENSORRT and profile.is_cpu:
            warnings.append("TensorRT backend is unavailable on CPU; switching recommendation to ONNX Runtime.")
            recommended_backend = TritonBackend.ONNXRUNTIME
    else:
        if profile.is_cpu or cross_gpu_mismatch:
            recommended_backend = TritonBackend.ONNXRUNTIME
        else:
            recommended_backend = TritonBackend.TENSORRT

    # Check requested precision support
    if requested_precision and requested_precision.value not in profile.supported_precisions:
        warnings.append(
            f"Requested precision '{requested_precision.value}' is not natively supported on "
            f"{profile.canonical_name} ({profile.sm}). Supported: {', '.join(profile.supported_precisions)}."
        )

    # Docker check
    if not env.docker_available:
        warnings.append(
            "Docker not detected locally. Install Docker + NVIDIA Container Toolkit to run the generated "
            f"Triton container ({profile.triton_image})."
        )
    elif not profile.is_cpu and not env.docker_gpu_runtime and not is_windows:
        warnings.append(
            "NVIDIA Container Toolkit runtime not detected in Docker info. "
            "Install `nvidia-container-toolkit` so Triton can access the GPU."
        )

    pip_plan = build_pip_install_plan(profile, model_format=model_format, backend=recommended_backend)

    # Check which packages are missing locally
    missing: list[str] = []
    for step in pip_plan:
        for spec in step["packages"]:
            pkg_name = spec.split("[")[0].split(">")[0].split("<")[0].split("=")[0].strip().lower()
            if pkg_name not in env.installed_packages:
                missing.append(spec)

    if profile.notes:
        warnings.append(f"Hardware note: {profile.notes}")

    return CompatibilityReport(
        target_gpu=profile,
        host=env,
        driver_status=driver_status,
        min_driver_required=min_driver,
        driver_install_hint=driver_hint,
        cross_gpu_mismatch=cross_gpu_mismatch,
        recommended_backend=recommended_backend,
        recommended_precisions=profile.supported_precisions,
        pip_install_plan=pip_plan,
        missing_packages=missing,
        warnings=warnings,
        triton_docker_image=profile.triton_image,
    )
