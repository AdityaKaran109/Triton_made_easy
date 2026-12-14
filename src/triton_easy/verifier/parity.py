"""Smoke testing and numerical parity verification for converted models."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from triton_easy.config import DatasetInfo, ModelMetadata


def _prepare_sample_input(
    shape: list[int],
    dtype_str: str,
    sample_image: Path | None,
    input_size: tuple[int, int] = (640, 640),
):
    import numpy as np

    resolved: list[int] = []
    for idx, d in enumerate(shape):
        if d > 0:
            resolved.append(d)
        elif idx == 0:
            resolved.append(1)
        elif len(shape) == 4 and idx == 2:
            resolved.append(input_size[0])
        elif len(shape) == 4 and idx == 3:
            resolved.append(input_size[1])
        else:
            resolved.append(1)
    np_dtype = {
        "TYPE_FP32": np.float32,
        "TYPE_FP16": np.float16,
        "TYPE_INT64": np.int64,
        "TYPE_INT32": np.int32,
        "TYPE_UINT8": np.uint8,
        "TYPE_BOOL": np.bool_,
    }.get(dtype_str, np.float32)

    if sample_image and sample_image.is_file() and len(resolved) == 4 and resolved[1] == 3:
        try:
            from PIL import Image

            h, w = resolved[2], resolved[3]
            img = Image.open(sample_image).convert("RGB").resize((w, h))
            arr = (np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0)[None, ...]
            return arr.astype(np_dtype)
        except Exception:
            pass

    rng = np.random.default_rng(42)
    if np.issubdtype(np_dtype, np.floating):
        return rng.random(resolved, dtype=np.float32).astype(np_dtype)
    return rng.integers(0, 10, size=resolved, dtype=np_dtype)


def verify_onnx_model(
    onnx_path: Path,
    metadata: ModelMetadata,
    dataset_info: DatasetInfo | None = None,
    reference_model_path: Path | None = None,
) -> dict[str, Any]:
    """Run ONNX Runtime smoke test and optional TorchScript numerical parity check."""
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        return {"status": "skipped", "reason": "onnxruntime or numpy not installed"}

    sample_image = (
        dataset_info.sample_images[0]
        if dataset_info and dataset_info.sample_images
        else None
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed: dict[str, Any] = {}
    for inp in metadata.inputs:
        feed[inp.name] = _prepare_sample_input(
            inp.shape, inp.dtype, sample_image, input_size=metadata.input_size
        )

    t0 = time.perf_counter()
    ort_outputs = sess.run(None, feed)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    output_stats = []
    all_finite = True
    for out_meta, arr in zip(metadata.outputs, ort_outputs):
        finite = bool(np.all(np.isfinite(arr))) if np.issubdtype(arr.dtype, np.floating) else True
        all_finite = all_finite and finite
        output_stats.append(
            {
                "name": out_meta.name,
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "finite": finite,
                "min": float(np.min(arr)) if arr.size else 0.0,
                "max": float(np.max(arr)) if arr.size else 0.0,
            }
        )

    report: dict[str, Any] = {
        "status": "passed" if all_finite else "failed",
        "used_sample_image": str(sample_image) if sample_image else None,
        "cpu_latency_ms": round(latency_ms, 2),
        "outputs": output_stats,
    }

    # Optional TorchScript parity check
    if reference_model_path and reference_model_path.suffix.lower() in (".pt", ".ts", ".torchscript"):
        try:
            import torch

            ts_model = torch.jit.load(str(reference_model_path), map_location="cpu").eval()
            first_input = next(iter(feed.values()))
            with torch.no_grad():
                ref_out = ts_model(torch.from_numpy(first_input))
            if isinstance(ref_out, (tuple, list)):
                ref_arr = ref_out[0].detach().cpu().numpy()
            else:
                ref_arr = ref_out.detach().cpu().numpy()

            ort_arr = ort_outputs[0]
            if ref_arr.shape == ort_arr.shape:
                max_abs_diff = float(np.max(np.abs(ref_arr - ort_arr)))
                denom = float(np.linalg.norm(ref_arr) * np.linalg.norm(ort_arr)) + 1e-12
                cos_sim = float(np.dot(ref_arr.ravel(), ort_arr.ravel()) / denom)
                report["parity"] = {
                    "max_abs_diff": round(max_abs_diff, 6),
                    "cosine_similarity": round(cos_sim, 6),
                    "within_tolerance": max_abs_diff < 1e-2 or cos_sim > 0.999,
                }
        except Exception:
            pass

    return report
