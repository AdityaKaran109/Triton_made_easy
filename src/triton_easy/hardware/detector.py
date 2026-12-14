"""Local system and NVIDIA GPU hardware detection."""

from __future__ import annotations

import importlib.metadata
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field


@dataclass
class DetectedGPU:
    index: int
    name: str
    driver_version: str
    memory_total_mb: int
    compute_capability: str | None = None


@dataclass
class HostEnvironment:
    os_name: str
    os_version: str
    arch: str
    python_version: str
    gpus: list[DetectedGPU] = field(default_factory=list)
    driver_version: str | None = None
    nvcc_cuda_version: str | None = None
    docker_available: bool = False
    docker_gpu_runtime: bool = False
    trtexec_path: str | None = None
    installed_packages: dict[str, str] = field(default_factory=dict)

    @property
    def has_gpu(self) -> bool:
        return len(self.gpus) > 0

    @property
    def primary_gpu(self) -> DetectedGPU | None:
        return self.gpus[0] if self.gpus else None


TRACKED_PACKAGES = [
    "torch",
    "torchvision",
    "ultralytics",
    "onnx",
    "onnxsim",
    "onnxruntime",
    "onnxruntime-gpu",
    "tensorrt",
    "tritonclient",
    "tensorflow",
    "tf2onnx",
    "numpy",
    "pillow",
]


def _run_quiet(cmd: list[str], timeout: int = 8) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, (proc.stdout or "").strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return -1, ""


def detect_nvidia_gpus() -> list[DetectedGPU]:
    """Query local NVIDIA GPUs via nvidia-smi."""
    rc, out = _run_quiet(
        [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0 or not out:
        # Older drivers may not support compute_cap
        rc, out = _run_quiet(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ]
        )
        if rc != 0 or not out:
            return []

    gpus: list[DetectedGPU] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            idx = len(gpus)
        name = parts[1]
        driver = parts[2]
        try:
            mem_mb = int(float(parts[3]))
        except ValueError:
            mem_mb = 0
        cc = parts[4] if len(parts) >= 5 and parts[4] not in ("", "[N/A]") else None
        gpus.append(
            DetectedGPU(
                index=idx,
                name=name,
                driver_version=driver,
                memory_total_mb=mem_mb,
                compute_capability=cc,
            )
        )
    return gpus


def detect_nvcc_cuda() -> str | None:
    rc, out = _run_quiet(["nvcc", "--version"])
    if rc != 0 or not out:
        return None
    match = re.search(r"release\s+(\d+\.\d+)", out)
    return match.group(1) if match else None


def detect_docker() -> tuple[bool, bool]:
    rc, _ = _run_quiet(["docker", "--version"])
    if rc != 0:
        return False, False
    rc_info, out_info = _run_quiet(["docker", "info", "--format", "{{json .Runtimes}}"])
    has_nvidia = rc_info == 0 and ("nvidia" in out_info.lower())
    return True, has_nvidia


def detect_installed_packages() -> dict[str, str]:
    found: dict[str, str] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            found[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return found


def detect_host_environment() -> HostEnvironment:
    """Inspect host OS, NVIDIA GPUs, CUDA toolkit, Docker, and installed ML libraries."""
    gpus = detect_nvidia_gpus()
    docker_ok, docker_gpu = detect_docker()
    return HostEnvironment(
        os_name=platform.system(),
        os_version=platform.release(),
        arch=platform.machine(),
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        gpus=gpus,
        driver_version=gpus[0].driver_version if gpus else None,
        nvcc_cuda_version=detect_nvcc_cuda(),
        docker_available=docker_ok,
        docker_gpu_runtime=docker_gpu,
        trtexec_path=shutil.which("trtexec"),
        installed_packages=detect_installed_packages(),
    )
