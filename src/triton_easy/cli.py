"""Command-line interface and interactive wizard for Triton Made Easy."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from triton_easy import __version__
from triton_easy.config import (
    AnnotationType,
    BatchProfile,
    ConversionSpec,
    ModelFormat,
    Precision,
    TritonBackend,
)
from triton_easy.env_manager import provision_environment
from triton_easy.hardware import CompatibilityReport, analyze_compatibility, list_supported_gpus
from triton_easy.pipeline import run_conversion_pipeline


def _print_banner(title: str) -> None:
    bar = "=" * max(len(title) + 4, 56)
    print(f"\n{bar}\n  {title}\n{bar}")


def _print_compatibility_report(report: CompatibilityReport) -> None:
    gpu = report.target_gpu
    host = report.host

    _print_banner(f"Triton Made Easy — GPU & Driver Report ({gpu.canonical_name})")
    print(f"  Target GPU           : {gpu.canonical_name} ({gpu.architecture_name}, {gpu.sm}, {gpu.vram_gb} GB)")
    print(f"  Supported Precisions : {', '.join(report.recommended_precisions)}")
    print(f"  Recommended Backend  : {report.recommended_backend.value}")
    print(f"  Recommended CUDA     : {gpu.recommended_cuda} | cuDNN: {gpu.cudnn} | TensorRT: {gpu.tensorrt}")
    print(f"  Triton Docker Image  : {report.triton_docker_image}")
    print()
    print("  Host Environment:")
    print(f"    OS / Python        : {host.os_name} {host.os_version} / Python {host.python_version}")
    if host.primary_gpu:
        print(
            f"    Detected Local GPU : {host.primary_gpu.name} "
            f"(Driver {host.primary_gpu.driver_version}, {host.primary_gpu.memory_total_mb} MiB)"
        )
    else:
        print("    Detected Local GPU : None")
    print(f"    Required Driver    : >= {report.min_driver_required}  [Status: {report.driver_status.upper()}]")
    print(f"    Driver Guidance    : {report.driver_install_hint}")
    print(
        f"    Docker             : {'Available' if host.docker_available else 'Not found'} "
        f"(NVIDIA Runtime: {'Yes' if host.docker_gpu_runtime else 'No/Unknown'})"
    )

    print("\n  Required Python Libraries:")
    for step in report.pip_install_plan:
        pkgs = ", ".join(step["packages"])
        extra = f" ({' '.join(step['extra_args'])})" if step.get("extra_args") else ""
        print(f"    - [{step['group']}] {pkgs}{extra}")
        print(f"        Reason: {step['reason']}")

    if report.missing_packages:
        print(f"\n  Missing Locally ({len(report.missing_packages)}): {', '.join(report.missing_packages)}")
    else:
        print("\n  All core conversion packages appear installed locally.")

    if report.warnings:
        print("\n  Warnings & Notes:")
        for w in report.warnings:
            print(f"    ! {w}")


def _cmd_gpus(_args: argparse.Namespace) -> int:
    _print_banner("Supported NVIDIA GPUs")
    for gpu in list_supported_gpus():
        print(f"  - {gpu}")
    print("\nTip: Pass `--gpu auto` to auto-detect your local NVIDIA GPU.")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    report = analyze_compatibility(
        gpu_query=args.gpu,
        model_format=ModelFormat(args.format),
        requested_backend=TritonBackend(args.backend),
        requested_precision=Precision(args.precision) if args.precision else None,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        _print_compatibility_report(report)
    return 0


def _cmd_install(args: argparse.Namespace) -> int:
    report = analyze_compatibility(
        gpu_query=args.gpu,
        model_format=ModelFormat(args.format),
        requested_backend=TritonBackend(args.backend),
    )
    _print_compatibility_report(report)

    outcome = provision_environment(
        report=report,
        venv_dir=Path(args.venv) if args.venv else None,
        use_current_env=args.current_env,
        dry_run=args.dry_run,
        pull_docker=args.pull_docker,
    )

    if args.dry_run:
        _print_banner("Dry-Run Install Plan (No Changes Made)")
        for cmd in outcome.commands:
            print("  $", " ".join(cmd))
        return 0

    if outcome.succeeded:
        _print_banner("Installation Complete")
        print(f"  Python executable: {outcome.python_executable}")
        return 0

    print("\nInstallation failed:")
    for err in outcome.errors:
        print(f"  ERROR: {err}")
    return 1


def _parse_input_shape(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(x.strip()) for x in raw.lower().replace("x", ",").split(",") if x.strip()]


def _cmd_convert(args: argparse.Namespace) -> int:
    spec = ConversionSpec(
        model_path=Path(args.model),
        output_dir=Path(args.output),
        gpu_name=args.gpu,
        model_format=ModelFormat(args.format),
        annotation_type=AnnotationType(args.annotation),
        dataset_dir=Path(args.dataset) if args.dataset else None,
        model_name=args.name,
        backend=TritonBackend(args.backend),
        precision=Precision(args.precision),
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=not args.no_simplify,
        include_ensemble=not args.no_ensemble,
        batch_profile=BatchProfile(
            max_batch_size=args.max_batch_size,
            min_batch_size=1,
            opt_batch_size=min(4, max(1, args.max_batch_size)),
            dynamic_batching=args.max_batch_size > 0,
        ),
        input_shape=_parse_input_shape(args.input_shape),
        run_parity_check=not args.skip_verify,
    )

    result = run_conversion_pipeline(spec)

    _print_banner(f"Conversion Complete — {result.model_name}")
    print(f"  Triton Backend    : {result.backend.value}")
    print(f"  Triton Image      : {result.triton_image}")
    print(f"  Model Repository  : {result.triton_repo_dir}")
    if result.ensemble_name:
        print(f"  Ensemble Endpoint : {result.ensemble_name}")
    print(f"  Docker Compose    : {result.artifacts.get('docker_compose')}")
    print(f"  Client Script     : {result.artifacts.get('client')}")
    if result.parity_report:
        print(f"  Verification      : {result.parity_report.get('status')} "
              f"(CPU latency: {result.parity_report.get('cpu_latency_ms', 'n/a')} ms)")

    if result.warnings:
        print("\n  Notes & Warnings:")
        for w in result.warnings:
            print(f"    ! {w}")

    print("\n  Next steps:")
    print(f"    1. cd \"{result.output_dir}\"")
    print("    2. docker compose up   (or run ./run_triton.ps1 / ./run_triton.sh)")
    print("    3. python client.py --image <path_to_test_image>")
    return 0


def _ask(prompt: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    val = input(f"{prompt}{suffix}: ").strip()
    return val or default


def _cmd_ui(args: argparse.Namespace) -> int:
    from triton_easy.web_ui import launch_web_ui

    launch_web_ui(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )
    return 0


def _cmd_wizard(_args: argparse.Namespace) -> int:
    _print_banner(f"Triton Made Easy v{__version__} — Interactive Wizard")

    gpu = _ask("1. Target GPU (e.g. auto, RTX 4090, RTX 5080, A100, T4, CPU)", "auto")
    model_str = _ask("2. Path to model file (.pt, .onnx, .h5, or SavedModel folder)")
    if not model_str:
        print("Aborted: model path is required.")
        return 1

    fmt = _ask(
        "3. Model format (auto/yolov5/yolov7/yolov8/yolov9/yolov10/yolov11/onnx/pytorch/tensorflow)",
        "auto",
    )
    ann = _ask(
        "4. Annotation type (auto/yolo_txt/yolo_seg/yolo_pose/yolo_obb/coco_json/voc_xml/classification_folder/none)",
        "auto",
    )
    dataset_str = _ask("5. Dataset / annotation folder path (leave blank if none)", "")
    out_str = _ask("6. Output folder for Triton repository", "./triton_output")
    backend = _ask("7. Triton backend (auto/tensorrt/onnxruntime/pytorch)", "auto")
    precision = _ask("8. Precision (fp16/fp32/int8)", "fp16")

    report = analyze_compatibility(
        gpu_query=gpu,
        model_format=ModelFormat(fmt),
        requested_backend=TritonBackend(backend),
        requested_precision=Precision(precision),
    )
    _print_compatibility_report(report)

    if report.missing_packages:
        do_install = _ask(
            "\nDownload and install the missing GPU libraries into `.triton-easy-venv` now? (y/N)",
            "n",
        ).lower()
        if do_install in ("y", "yes"):
            outcome = provision_environment(report=report)
            if not outcome.succeeded:
                print("Library installation encountered errors:", outcome.errors)
                return 1

    proceed = _ask("\nStart converting the model to NVIDIA Triton format now? (Y/n)", "y").lower()
    if proceed not in ("y", "yes", ""):
        print("Conversion skipped. Install scripts can be generated anytime via `triton-easy convert`.")
        return 0

    spec = ConversionSpec(
        model_path=Path(model_str),
        output_dir=Path(out_str),
        gpu_name=gpu,
        model_format=ModelFormat(fmt),
        annotation_type=AnnotationType(ann),
        dataset_dir=Path(dataset_str) if dataset_str else None,
        backend=TritonBackend(backend),
        precision=Precision(precision),
    )
    result = run_conversion_pipeline(spec)
    _print_banner(f"Done! Triton repository created at {result.triton_repo_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="triton-easy",
        description="Convert YOLO (v5-v11), ONNX, PyTorch, and TensorFlow models into NVIDIA Triton repositories.",
    )
    parser.add_argument("--version", action="version", version=f"triton-easy {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # gpus
    p_gpus = sub.add_parser("gpus", help="List supported NVIDIA GPUs and architectures")
    p_gpus.set_defaults(func=_cmd_gpus)

    # check
    p_check = sub.add_parser("check", help="Inspect host & output required drivers, CUDA, TensorRT, and libs")
    p_check.add_argument("--gpu", default="auto", help="Target GPU name or 'auto' (default: auto)")
    p_check.add_argument("--format", default="auto", choices=[f.value for f in ModelFormat])
    p_check.add_argument("--backend", default="auto", choices=[b.value for b in TritonBackend])
    p_check.add_argument("--precision", default=None, choices=[p.value for p in Precision])
    p_check.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_check.set_defaults(func=_cmd_check)

    # install
    p_inst = sub.add_parser("install", help="Download and install GPU-matched conversion libraries")
    p_inst.add_argument("--gpu", default="auto", help="Target GPU name or 'auto'")
    p_inst.add_argument("--format", default="auto", choices=[f.value for f in ModelFormat])
    p_inst.add_argument("--backend", default="auto", choices=[b.value for b in TritonBackend])
    p_inst.add_argument("--venv", default=None, help="Target venv folder (default: ./.triton-easy-venv)")
    p_inst.add_argument("--current-env", action="store_true", help="Install into current Python environment")
    p_inst.add_argument("--pull-docker", action="store_true", help="Also pull matching NGC Triton Docker image")
    p_inst.add_argument("--dry-run", action="store_true", help="Print commands without executing them")
    p_inst.set_defaults(func=_cmd_install)

    # convert
    p_conv = sub.add_parser("convert", help="Convert a model into a ready-to-serve Triton repository")
    p_conv.add_argument("model", help="Path to source model (.pt, .onnx, .h5, or SavedModel directory)")
    p_conv.add_argument("-o", "--output", default="./triton_output", help="Output folder")
    p_conv.add_argument("--gpu", default="auto", help="Target NVIDIA GPU (e.g. RTX 4090, A100, T4, CPU, auto)")
    p_conv.add_argument("--format", default="auto", choices=[f.value for f in ModelFormat])
    p_conv.add_argument("--annotation", default="auto", choices=[a.value for a in AnnotationType])
    p_conv.add_argument("--dataset", default=None, help="Folder containing annotations/images (optional)")
    p_conv.add_argument("--name", default=None, help="Custom Triton model name")
    p_conv.add_argument("--backend", default="auto", choices=[b.value for b in TritonBackend])
    p_conv.add_argument("--precision", default="fp16", choices=[p.value for p in Precision])
    p_conv.add_argument("--imgsz", type=int, default=640, help="Model input image size (default: 640)")
    p_conv.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    p_conv.add_argument("--max-batch-size", type=int, default=8, help="Triton max_batch_size (default: 8)")
    p_conv.add_argument("--input-shape", default=None, help="Manual input shape e.g. 1,3,640,640")
    p_conv.add_argument("--no-simplify", action="store_true", help="Skip onnxsim graph simplification")
    p_conv.add_argument("--no-ensemble", action="store_true", help="Generate raw model only (no pre/post ensemble)")
    p_conv.add_argument("--skip-verify", action="store_true", help="Skip ONNX Runtime smoke/parity check")
    p_conv.set_defaults(func=_cmd_convert)

    # wizard
    p_wiz = sub.add_parser("wizard", help="Interactive step-by-step setup & conversion wizard")
    p_wiz.set_defaults(func=_cmd_wizard)

    # ui (optional local Web UI)
    p_ui = sub.add_parser("ui", help="Launch the optional local Web UI dashboard")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_ui.add_argument("--port", type=int, default=7860, help="Port number (default: 7860)")
    p_ui.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    p_ui.set_defaults(func=_cmd_ui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
