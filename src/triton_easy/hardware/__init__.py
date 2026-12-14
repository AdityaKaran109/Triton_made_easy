"""Hardware detection and GPU compatibility resolution."""

from triton_easy.hardware.detector import DetectedGPU, HostEnvironment, detect_host_environment
from triton_easy.hardware.resolver import (
    CompatibilityReport,
    GPUProfile,
    analyze_compatibility,
    list_supported_gpus,
    resolve_gpu_profile,
)

__all__ = [
    "CompatibilityReport",
    "DetectedGPU",
    "GPUProfile",
    "HostEnvironment",
    "analyze_compatibility",
    "detect_host_environment",
    "list_supported_gpus",
    "resolve_gpu_profile",
]
