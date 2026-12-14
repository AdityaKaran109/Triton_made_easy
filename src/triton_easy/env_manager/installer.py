"""Isolated virtual environment and GPU library installer."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from triton_easy.hardware.resolver import CompatibilityReport


@dataclass
class InstallOutcome:
    venv_path: Path | None
    python_executable: str
    commands: list[list[str]] = field(default_factory=list)
    executed: bool = False
    succeeded: bool = True
    errors: list[str] = field(default_factory=list)


def get_venv_python(venv_dir: Path) -> Path:
    if platform.system().lower() == "windows":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def build_install_commands(
    report: CompatibilityReport,
    python_executable: str,
    use_uv: bool = False,
    groups: list[str] | None = None,
) -> list[list[str]]:
    """Convert a CompatibilityReport's pip_install_plan into concrete CLI commands."""
    commands: list[list[str]] = []
    if not use_uv:
        commands.append([python_executable, "-m", "pip", "install", "--upgrade", "pip"])

    for step in report.pip_install_plan:
        if groups and step["group"] not in groups:
            continue
        pkgs = list(step["packages"])
        extra = list(step.get("extra_args", []))
        if use_uv:
            cmd = ["uv", "pip", "install", "--python", python_executable, *extra, *pkgs]
        else:
            cmd = [python_executable, "-m", "pip", "install", *extra, *pkgs]
        commands.append(cmd)
    return commands


def provision_environment(
    report: CompatibilityReport,
    venv_dir: Path | None = None,
    use_current_env: bool = False,
    dry_run: bool = False,
    pull_docker: bool = False,
    groups: list[str] | None = None,
) -> InstallOutcome:
    """Create an isolated venv (optional) and install GPU-matched conversion libraries."""
    use_uv = shutil.which("uv") is not None

    if use_current_env:
        target_venv = None
        python_exe = sys.executable
    else:
        target_venv = (venv_dir or Path.cwd() / ".triton-easy-venv").resolve()
        python_exe = str(get_venv_python(target_venv))

    commands: list[list[str]] = []
    if target_venv is not None and not get_venv_python(target_venv).exists():
        if use_uv:
            commands.append(["uv", "venv", str(target_venv)])
        else:
            commands.append([sys.executable, "-m", "venv", str(target_venv)])

    commands.extend(
        build_install_commands(
            report=report,
            python_executable=python_exe,
            use_uv=use_uv,
            groups=groups,
        )
    )

    if pull_docker and report.triton_docker_image:
        commands.append(["docker", "pull", report.triton_docker_image])

    outcome = InstallOutcome(
        venv_path=target_venv,
        python_executable=python_exe,
        commands=commands,
        executed=not dry_run,
        succeeded=True,
    )

    if dry_run:
        return outcome

    for cmd in commands:
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            outcome.succeeded = False
            outcome.errors.append(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")
            break

    return outcome


def write_install_scripts(report: CompatibilityReport, output_dir: Path) -> dict[str, Path]:
    """Write reproducible PowerShell and Bash setup scripts for the target GPU stack."""
    output_dir.mkdir(parents=True, exist_ok=True)
    gpu_label = report.target_gpu.canonical_name

    # PowerShell script
    ps_lines = [
        f"# Triton Made Easy - Library Setup for {gpu_label} (CUDA {report.target_gpu.recommended_cuda})",
        "$ErrorActionPreference = 'Stop'",
        "python -m venv .triton-easy-venv",
        "$Py = '.\\.triton-easy-venv\\Scripts\\python.exe'",
        "& $Py -m pip install --upgrade pip",
    ]
    for step in report.pip_install_plan:
        extra = " ".join(step.get("extra_args", []))
        pkgs = " ".join(f'"{p}"' for p in step["packages"])
        ps_lines.append(f"# {step['reason']}")
        ps_lines.append(f"& $Py -m pip install {extra} {pkgs}".replace("  ", " "))

    ps_path = output_dir / "install_libs.ps1"
    ps_path.write_text("\n".join(ps_lines) + "\n", encoding="utf-8")

    # Bash script
    sh_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"# Triton Made Easy - Library Setup for {gpu_label} (CUDA {report.target_gpu.recommended_cuda})",
        "python3 -m venv .triton-easy-venv",
        'PY="./.triton-easy-venv/bin/python"',
        '"$PY" -m pip install --upgrade pip',
    ]
    for step in report.pip_install_plan:
        extra = " ".join(step.get("extra_args", []))
        pkgs = " ".join(f"'{p}'" for p in step["packages"])
        sh_lines.append(f"# {step['reason']}")
        sh_lines.append(f'"$PY" -m pip install {extra} {pkgs}'.replace("  ", " "))

    sh_path = output_dir / "install_libs.sh"
    sh_path.write_text("\n".join(sh_lines) + "\n", encoding="utf-8")
    try:
        os.chmod(sh_path, 0o755)
    except OSError:
        pass

    return {"powershell": ps_path, "bash": sh_path}
