"""Optional zero-dependency local Web UI server for Triton Made Easy (`triton-easy ui`)."""

from __future__ import annotations

import json
import webbrowser
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from triton_easy.config import (
    AnnotationType,
    BatchProfile,
    ConversionSpec,
    ModelFormat,
    Precision,
    TritonBackend,
)
from triton_easy.env_manager import provision_environment
from triton_easy.hardware import (
    analyze_compatibility,
    detect_host_environment,
    list_supported_gpus,
    resolve_gpu_profile,
)
from triton_easy.pipeline import run_conversion_pipeline

STATIC_INDEX = Path(__file__).parent / "web_static" / "index.html"


def _discover_demo_presets(base_dir: Path) -> list[dict[str, Any]]:
    """Discover any local demo models under ./demo_models for one-click UI loading."""
    presets: list[dict[str, Any]] = []
    demo_dir = base_dir / "demo_models"
    if not demo_dir.is_dir():
        return presets

    yolo_pt = demo_dir / "yolov8n.pt"
    if yolo_pt.is_file():
        presets.append(
            {
                "label": "YOLOv8n (Detection · .pt)",
                "model_path": str(yolo_pt),
                "model_format": "yolov8",
                "annotation_type": "yolo_txt",
                "dataset_dir": str(demo_dir / "yolo_dataset") if (demo_dir / "yolo_dataset").is_dir() else "",
                "imgsz": 640,
                "output_dir": str(base_dir / "triton_demo_yolov8n"),
            }
        )

    for candidate, label, fmt, ann, imgsz, out_name in [
        (
            demo_dir / "mobilenet_v3_small.pt",
            "MobileNetV3-Small (PyTorch/TorchScript · Classification)",
            "torchscript",
            "classification_folder",
            224,
            "triton_demo_mobilenet",
        ),
        (
            demo_dir / "resnet18.onnx",
            "ResNet18 (ONNX · Classification)",
            "onnx",
            "classification_folder",
            224,
            "triton_demo_resnet18",
        ),
    ]:
        if candidate.is_file():
            presets.append(
                {
                    "label": label,
                    "model_path": str(candidate),
                    "model_format": fmt,
                    "annotation_type": ann,
                    "dataset_dir": str(demo_dir / "cls_dataset") if (demo_dir / "cls_dataset").is_dir() else "",
                    "imgsz": imgsz,
                    "output_dir": str(base_dir / out_name),
                }
            )
    return presets


def _read_preview(path_str: str | None, max_chars: int = 8000) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        return None
    text = p.read_text(encoding="utf-8", errors="replace")
    return text[:max_chars] + ("\n... [truncated]" if len(text) > max_chars else "")


def handle_bootstrap(root_dir: Path) -> dict[str, Any]:
    host_env = detect_host_environment()
    gpu_names = list_supported_gpus()
    gpu_profiles = [asdict(resolve_gpu_profile(n, host=host_env)) for n in gpu_names]
    host_dict = asdict(host_env)
    host_dict["primary_gpu"] = asdict(host_env.primary_gpu) if host_env.primary_gpu else None
    return {
        "host": host_dict,
        "gpu_names": gpu_names,
        "gpus": gpu_profiles,
        "demo_presets": _discover_demo_presets(root_dir),
    }


def handle_check(body: dict[str, Any]) -> dict[str, Any]:
    report = analyze_compatibility(
        gpu_query=body.get("gpu", "auto"),
        model_format=ModelFormat(body.get("format", "auto")),
        requested_backend=TritonBackend(body.get("backend", "auto")),
        requested_precision=Precision(body["precision"]) if body.get("precision") else None,
    )
    return report.to_dict()


def handle_install(body: dict[str, Any]) -> dict[str, Any]:
    report = analyze_compatibility(
        gpu_query=body.get("gpu", "auto"),
        model_format=ModelFormat(body.get("format", "auto")),
        requested_backend=TritonBackend(body.get("backend", "auto")),
    )
    outcome = provision_environment(
        report=report,
        dry_run=bool(body.get("dry_run", True)),
        pull_docker=bool(body.get("pull_docker", False)),
    )
    return {
        "executed": outcome.executed,
        "succeeded": outcome.succeeded,
        "python_executable": outcome.python_executable,
        "commands": outcome.commands,
        "errors": outcome.errors,
    }


def create_server(host: str = "127.0.0.1", port: int = 7860, work_dir: Path | None = None) -> ThreadingHTTPServer:
    root_dir = (work_dir or Path.cwd()).resolve()

    class TritonUIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            route = urlsplit(self.path).path
            if route in ("/", "/index.html"):
                html = STATIC_INDEX.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if route == "/api/bootstrap":
                self._send_json(handle_bootstrap(root_dir))
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json()

                if self.path == "/api/check":
                    self._send_json(handle_check(body))
                    return

                if self.path == "/api/install":
                    self._send_json(handle_install(body))
                    return

                if self.path == "/api/convert":
                    model_str = (body.get("model_path") or "").strip()
                    if not model_str:
                        self._send_json({"error": "Model file path is required."}, status=HTTPStatus.BAD_REQUEST)
                        return

                    max_bs = int(body.get("max_batch_size", 8))
                    spec = ConversionSpec(
                        model_path=Path(model_str),
                        output_dir=Path(body.get("output_dir") or "./triton_output"),
                        gpu_name=body.get("gpu_name", "auto"),
                        model_format=ModelFormat(body.get("model_format", "auto")),
                        annotation_type=AnnotationType(body.get("annotation_type", "auto")),
                        dataset_dir=Path(body["dataset_dir"]) if body.get("dataset_dir") else None,
                        backend=TritonBackend(body.get("backend", "auto")),
                        precision=Precision(body.get("precision", "fp16")),
                        imgsz=int(body.get("imgsz", 640)),
                        include_ensemble=bool(body.get("include_ensemble", True)),
                        batch_profile=BatchProfile(
                            max_batch_size=max_bs,
                            min_batch_size=1,
                            opt_batch_size=min(4, max(1, max_bs)),
                            dynamic_batching=max_bs > 0,
                        ),
                        run_parity_check=bool(body.get("run_parity_check", True)),
                    )
                    result = run_conversion_pipeline(spec)
                    report_json = json.loads(Path(result.artifacts["report"]).read_text(encoding="utf-8"))

                    previews: dict[str, str] = {}
                    for label, key in [
                        ("config.pbtxt", "core_config"),
                        ("ensemble/config.pbtxt", "ensemble_config"),
                        ("docker-compose.yml", "docker_compose"),
                        ("client.py", "client"),
                        ("conversion_report.json", "report"),
                        ("build_trt.ps1", "build_trt_ps1"),
                    ]:
                        txt = _read_preview(result.artifacts.get(key))
                        if txt:
                            previews[label] = txt

                    self._send_json(
                        {
                            "success": result.success,
                            "model_name": result.model_name,
                            "detected_format": report_json.get("detected_format"),
                            "backend": result.backend.value,
                            "ensemble_name": result.ensemble_name,
                            "triton_image": result.triton_image,
                            "triton_repo_dir": str(result.triton_repo_dir),
                            "num_classes": report_json.get("num_classes", 0),
                            "task_type": report_json.get("task_type", "generic"),
                            "parity_report": result.parity_report,
                            "warnings": result.warnings,
                            "artifacts": result.artifacts,
                            "file_previews": previews,
                        }
                    )
                    return

                self._send_json({"error": "Unknown endpoint"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    return ThreadingHTTPServer((host, port), TritonUIHandler)


def launch_web_ui(
    host: str = "127.0.0.1",
    port: int = 7860,
    open_browser: bool = True,
    work_dir: Path | None = None,
) -> None:
    """Start the local Triton Made Easy Web UI server."""
    server = create_server(host=host, port=port, work_dir=work_dir)
    url = f"http://{host}:{port}"
    print(f"Triton Made Easy Web UI running at {url}  (Press Ctrl+C to stop)")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Web UI...")
    finally:
        server.server_close()
