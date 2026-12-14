"""Unit tests for GPU matrix resolution, driver diagnostics, and library installer planning."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from triton_easy.config import ModelFormat, Precision, TritonBackend
from triton_easy.env_manager import provision_environment, write_install_scripts
from triton_easy.hardware.detector import DetectedGPU, HostEnvironment
from triton_easy.hardware.resolver import (
    analyze_compatibility,
    list_supported_gpus,
    resolve_gpu_profile,
)


def _mock_host(
    gpu_name: str | None = "NVIDIA GeForce RTX 5080",
    driver: str | None = "572.83",
    os_name: str = "Windows",
) -> HostEnvironment:
    gpus = (
        [DetectedGPU(index=0, name=gpu_name, driver_version=driver or "0.0", memory_total_mb=16384)]
        if gpu_name
        else []
    )
    return HostEnvironment(
        os_name=os_name,
        os_version="11",
        arch="AMD64",
        python_version="3.12.10",
        gpus=gpus,
        driver_version=driver,
        docker_available=True,
        docker_gpu_runtime=True,
        installed_packages={"numpy": "2.0.0"},
    )


class TestHardwareResolver(unittest.TestCase):
    def test_supported_gpus_not_empty(self) -> None:
        gpus = list_supported_gpus()
        self.assertIn("RTX 5080", gpus)
        self.assertIn("RTX 4090", gpus)
        self.assertIn("A100", gpus)
        self.assertIn("T4", gpus)
        self.assertIn("CPU", gpus)

    def test_resolve_blackwell_and_fuzzy_aliases(self) -> None:
        p5080 = resolve_gpu_profile("NVIDIA GeForce RTX 5080")
        self.assertEqual(p5080.canonical_name, "RTX 5080")
        self.assertEqual(p5080.sm, "sm_120")
        self.assertIn("cu128", p5080.pytorch_index_url)

        p4070ti = resolve_gpu_profile("4070 ti")
        self.assertEqual(p4070ti.canonical_name, "RTX 4070 Ti")

        pa100 = resolve_gpu_profile("a100-sxm4-80gb")
        self.assertEqual(pa100.canonical_name, "A100")
        self.assertEqual(pa100.sm, "sm_80")

    def test_driver_upgrade_warning(self) -> None:
        host = _mock_host(gpu_name="NVIDIA GeForce RTX 5080", driver="550.00", os_name="Windows")
        report = analyze_compatibility(gpu_query="RTX 5080", host=host)
        self.assertEqual(report.driver_status, "upgrade_needed")
        self.assertFalse(report.cross_gpu_mismatch)
        self.assertTrue(any("older than required" in w for w in report.warnings))

    def test_cross_gpu_mismatch_recommends_onnxruntime(self) -> None:
        host = _mock_host(gpu_name="NVIDIA GeForce RTX 5080", driver="610.88")
        report = analyze_compatibility(gpu_query="T4", host=host)
        self.assertTrue(report.cross_gpu_mismatch)
        self.assertEqual(report.recommended_backend, TritonBackend.ONNXRUNTIME)
        self.assertTrue(any("Cross-GPU" in w for w in report.warnings))

    def test_cpu_target_no_driver_required(self) -> None:
        host = _mock_host(gpu_name=None, driver=None)
        report = analyze_compatibility(
            gpu_query="CPU",
            requested_backend=TritonBackend.TENSORRT,
            requested_precision=Precision.FP16,
            host=host,
        )
        self.assertEqual(report.driver_status, "not_required")
        self.assertEqual(report.recommended_backend, TritonBackend.ONNXRUNTIME)
        self.assertTrue(any("unavailable on CPU" in w for w in report.warnings))

    def test_dry_run_installer_and_scripts(self) -> None:
        host = _mock_host()
        report = analyze_compatibility(
            gpu_query="RTX 5080", model_format=ModelFormat.YOLOV8, host=host
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            outcome = provision_environment(
                report=report,
                venv_dir=tmp_path / "venv",
                dry_run=True,
                pull_docker=True,
            )
            self.assertFalse(outcome.executed)
            self.assertTrue(outcome.succeeded)
            joined = "\n".join(" ".join(c) for c in outcome.commands)
            self.assertIn("cu128", joined)
            self.assertIn("ultralytics", joined)
            self.assertIn("docker pull", joined)

            scripts = write_install_scripts(report, tmp_path)
            self.assertTrue(scripts["powershell"].is_file())
            self.assertTrue(scripts["bash"].is_file())


if __name__ == "__main__":
    unittest.main()
