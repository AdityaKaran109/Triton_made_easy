"""Scaffolds a complete NVIDIA Triton model_repository, ensemble, Docker files, and client."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from triton_easy.config import ConversionSpec, DatasetInfo, ModelMetadata, TaskType
from triton_easy.triton_builder.config_gen import (
    generate_ensemble_config_pbtxt,
    generate_model_config_pbtxt,
    generate_postprocess_config_pbtxt,
    generate_preprocess_config_pbtxt,
    get_backend_platform_and_filename,
    validate_config_pbtxt,
)

TEMPLATES_DIR = Path(__file__).parent / "templates"

TRITON_TO_CLIENT_DTYPE = {
    "TYPE_FP32": "FP32",
    "TYPE_FP16": "FP16",
    "TYPE_INT32": "INT32",
    "TYPE_INT64": "INT64",
    "TYPE_UINT8": "UINT8",
    "TYPE_BOOL": "BOOL",
}


def _jinja_env() -> Environment:
    return Environment(loader=FileSystemLoader(str(TEMPLATES_DIR)), autoescape=False)


def build_triton_repository(
    compiled_model_path: Path,
    metadata: ModelMetadata,
    spec: ConversionSpec,
    dataset_info: DatasetInfo,
    triton_image: str,
    is_cpu: bool = False,
) -> dict[str, str]:
    """Generate model_repository/, optional ensemble, Docker Compose, startup scripts, and client.py."""
    output_dir = spec.output_dir.resolve()
    repo_dir = output_dir / "model_repository"
    repo_dir.mkdir(parents=True, exist_ok=True)

    _, target_filename = get_backend_platform_and_filename(metadata.backend)
    core_dir = repo_dir / metadata.model_name
    core_v1 = core_dir / "1"
    core_v1.mkdir(parents=True, exist_ok=True)

    # Copy compiled model artifact into <repo>/<model>/1/<model.plan|model.onnx|model.pt>
    dest_model_file = core_v1 / target_filename
    if compiled_model_path.resolve() != dest_model_file.resolve():
        shutil.copy2(compiled_model_path, dest_model_file)

    # Core config.pbtxt
    core_cfg = generate_model_config_pbtxt(metadata, spec, is_cpu=is_cpu)
    cfg_errors = validate_config_pbtxt(core_cfg)
    if cfg_errors:
        raise RuntimeError(f"Generated core config.pbtxt failed validation: {cfg_errors}")
    core_cfg_path = core_dir / "config.pbtxt"
    core_cfg_path.write_text(core_cfg, encoding="utf-8")

    artifacts: dict[str, str] = {
        "model_repository": str(repo_dir),
        "core_model": str(dest_model_file),
        "core_config": str(core_cfg_path),
    }

    # Write labels.txt
    if dataset_info.class_names:
        labels_path = output_dir / "labels.txt"
        labels_path.write_text("\n".join(dataset_info.class_names) + "\n", encoding="utf-8")
        artifacts["labels"] = str(labels_path)

    env = _jinja_env()

    # Optional Triton Ensemble (when enabled and model has a 4D vision input)
    can_build_ensemble = (
        spec.include_ensemble
        and bool(metadata.inputs)
        and len(metadata.inputs[0].shape) == 4
        and bool(metadata.outputs)
    )

    ensemble_name: str | None = None
    if can_build_ensemble:
        max_bs = spec.batch_profile.max_batch_size if metadata.has_dynamic_batch else 0
        pre_name = f"{metadata.model_name}_preprocess"
        post_name = f"{metadata.model_name}_postprocess"
        ensemble_name = f"{metadata.model_name}_ensemble"

        in_spec = metadata.inputs[0]
        np_dtype = "float16" if in_spec.dtype == "TYPE_FP16" else "float32"

        # 1. Preprocess Python backend
        pre_dir = repo_dir / pre_name
        (pre_dir / "1").mkdir(parents=True, exist_ok=True)
        pre_cfg = generate_preprocess_config_pbtxt(pre_name, in_spec, max_batch_size=max_bs)
        (pre_dir / "config.pbtxt").write_text(pre_cfg, encoding="utf-8")
        pre_code = env.get_template("preprocess_model.py.j2").render(
            model_name=metadata.model_name,
            input_h=metadata.input_size[0],
            input_w=metadata.input_size[1],
            np_dtype=np_dtype,
        )
        (pre_dir / "1" / "model.py").write_text(pre_code, encoding="utf-8")

        # 2. Postprocess Python backend
        post_dir = repo_dir / post_name
        (post_dir / "1").mkdir(parents=True, exist_ok=True)
        post_cfg = generate_postprocess_config_pbtxt(
            post_name,
            metadata.outputs,
            task_type=dataset_info.task_type,
            max_batch_size=max_bs,
        )
        (post_dir / "config.pbtxt").write_text(post_cfg, encoding="utf-8")
        post_code = env.get_template("postprocess_model.py.j2").render(
            task_type=dataset_info.task_type.value,
            model_format=metadata.model_format.value,
            input_h=metadata.input_size[0],
            input_w=metadata.input_size[1],
            class_names_json=json.dumps(dataset_info.class_names),
        )
        (post_dir / "1" / "model.py").write_text(post_code, encoding="utf-8")

        # 3. Ensemble config + empty 1/ version folder
        ens_dir = repo_dir / ensemble_name
        (ens_dir / "1").mkdir(parents=True, exist_ok=True)
        ens_cfg = generate_ensemble_config_pbtxt(
            ensemble_name=ensemble_name,
            preprocess_name=pre_name,
            core_model_name=metadata.model_name,
            postprocess_name=post_name,
            metadata=metadata,
            task_type=dataset_info.task_type,
            max_batch_size=max_bs,
        )
        (ens_dir / "config.pbtxt").write_text(ens_cfg, encoding="utf-8")

        artifacts["ensemble_config"] = str(ens_dir / "config.pbtxt")
        artifacts["ensemble_name"] = ensemble_name

    # Docker Compose & startup scripts
    dc_content = env.get_template("docker-compose.yml.j2").render(
        triton_image=triton_image,
        model_name=metadata.model_name,
        is_cpu=is_cpu,
    )
    dc_path = output_dir / "docker-compose.yml"
    dc_path.write_text(dc_content, encoding="utf-8")
    artifacts["docker_compose"] = str(dc_path)

    gpu_flag = "" if is_cpu else "--gpus all "
    sh_path = output_dir / "run_triton.sh"
    sh_path.write_text(
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                f'docker run --rm {gpu_flag}--shm-size=2g -p 8000:8000 -p 8001:8001 -p 8002:8002 \\',
                '  -v "$(pwd)/model_repository":/models \\',
                f"  {triton_image} \\",
                "  tritonserver --model-repository=/models --strict-model-config=false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    try:
        os.chmod(sh_path, 0o755)
    except OSError:
        pass
    artifacts["run_sh"] = str(sh_path)

    ps_path = output_dir / "run_triton.ps1"
    ps_path.write_text(
        "\n".join(
            [
                "$ErrorActionPreference = 'Stop'",
                f'docker run --rm {gpu_flag}--shm-size=2g -p 8000:8000 -p 8001:8001 -p 8002:8002 `',
                '  -v "${PWD}/model_repository:/models" `',
                f"  {triton_image} `",
                "  tritonserver --model-repository=/models --strict-model-config=false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    artifacts["run_ps1"] = str(ps_path)

    # Ready-to-run client.py
    in0 = metadata.inputs[0] if metadata.inputs else None
    client_content = env.get_template("client.py.j2").render(
        endpoint_name=ensemble_name or metadata.model_name,
        use_ensemble=bool(ensemble_name),
        task_type=dataset_info.task_type.value,
        client_input_name=in0.name if in0 else "images",
        client_input_shape=in0.shape if in0 else [1, 3, 640, 640],
        client_input_dtype=TRITON_TO_CLIENT_DTYPE.get(in0.dtype if in0 else "TYPE_FP32", "FP32"),
    )
    client_path = output_dir / "client.py"
    client_path.write_text(client_content, encoding="utf-8")
    artifacts["client"] = str(client_path)

    return artifacts
