"""NVIDIA Triton Inference Server config.pbtxt generators and validator."""

from __future__ import annotations

from triton_easy.config import (
    ConversionSpec,
    ModelMetadata,
    TaskType,
    TensorSpec,
    TritonBackend,
)

BACKEND_PLATFORM_MAP = {
    TritonBackend.TENSORRT: ("tensorrt_plan", "model.plan"),
    TritonBackend.ONNXRUNTIME: ("onnxruntime_onnx", "model.onnx"),
    TritonBackend.PYTORCH: ("pytorch_libtorch", "model.pt"),
}


def get_backend_platform_and_filename(backend: TritonBackend) -> tuple[str, str]:
    if backend not in BACKEND_PLATFORM_MAP:
        raise ValueError(f"Unsupported Triton backend: {backend}")
    return BACKEND_PLATFORM_MAP[backend]


def _format_dims(shape: list[int], strip_batch: bool) -> str:
    dims = shape[1:] if (strip_batch and len(shape) > 1) else list(shape)
    if not dims:
        dims = [1]
    return "[ " + ", ".join(str(d) for d in dims) + " ]"


def _render_tensor_block(kind: str, tensor: TensorSpec, strip_batch: bool) -> str:
    return (
        f"{kind} [\n"
        f"  {{\n"
        f'    name: "{tensor.name}"\n'
        f"    data_type: {tensor.dtype}\n"
        f"    dims: {_format_dims(tensor.shape, strip_batch=strip_batch)}\n"
        f"  }}\n"
        f"]"
    )


def _render_tensors_list(kind: str, tensors: list[TensorSpec], strip_batch: bool) -> str:
    items = []
    for t in tensors:
        items.append(
            "  {\n"
            f'    name: "{t.name}"\n'
            f"    data_type: {t.dtype}\n"
            f"    dims: {_format_dims(t.shape, strip_batch=strip_batch)}\n"
            "  }"
        )
    return f"{kind} [\n" + ",\n".join(items) + "\n]"


def generate_model_config_pbtxt(
    metadata: ModelMetadata,
    spec: ConversionSpec,
    is_cpu: bool = False,
) -> str:
    """Generate a Triton config.pbtxt for the core compiled model."""
    platform, _ = get_backend_platform_and_filename(metadata.backend)
    bp = spec.batch_profile

    # Triton prepends batch dimension automatically when max_batch_size > 0
    enable_triton_batching = metadata.has_dynamic_batch and bp.max_batch_size > 0
    max_batch_size = bp.max_batch_size if enable_triton_batching else 0

    lines = [
        f'name: "{metadata.model_name}"',
        f'platform: "{platform}"',
        f"max_batch_size: {max_batch_size}",
        "",
        _render_tensors_list("input", metadata.inputs, strip_batch=enable_triton_batching),
        "",
        _render_tensors_list("output", metadata.outputs, strip_batch=enable_triton_batching),
        "",
    ]

    if enable_triton_batching and bp.dynamic_batching:
        pref = ", ".join(str(b) for b in bp.preferred_batch_sizes if b <= max_batch_size)
        if not pref:
            pref = str(max_batch_size)
        lines.extend(
            [
                "dynamic_batching {",
                f"  preferred_batch_size: [ {pref} ]",
                f"  max_queue_delay_microseconds: {bp.max_queue_delay_microseconds}",
                "}",
                "",
            ]
        )

    if is_cpu:
        lines.extend(
            [
                "instance_group [",
                "  {",
                f"    count: {spec.instance_count}",
                "    kind: KIND_CPU",
                "  }",
                "]",
            ]
        )
    else:
        gpu_list = ", ".join(str(g) for g in (spec.gpu_ids or [0]))
        lines.extend(
            [
                "instance_group [",
                "  {",
                f"    count: {spec.instance_count}",
                "    kind: KIND_GPU",
                f"    gpus: [ {gpu_list} ]",
                "  }",
                "]",
            ]
        )

    return "\n".join(lines).strip() + "\n"


def generate_preprocess_config_pbtxt(
    preprocess_name: str,
    model_input: TensorSpec,
    max_batch_size: int,
) -> str:
    """Generate config.pbtxt for the Python preprocessing backend."""
    strip_batch = max_batch_size > 0
    lines = [
        f'name: "{preprocess_name}"',
        'backend: "python"',
        f"max_batch_size: {max_batch_size}",
        "",
        "input [",
        "  {",
        '    name: "RAW_IMAGE"',
        "    data_type: TYPE_UINT8",
        "    dims: [ -1 ]",
        "  }",
        "]",
        "",
        "output [",
        "  {",
        '    name: "MODEL_INPUT"',
        f"    data_type: {model_input.dtype}",
        f"    dims: {_format_dims(model_input.shape, strip_batch=strip_batch)}",
        "  },",
        "  {",
        '    name: "ORIG_SHAPE"',
        "    data_type: TYPE_INT32",
        "    dims: [ 2 ]",
        "  }",
        "]",
        "",
        "instance_group [",
        "  {",
        "    count: 1",
        "    kind: KIND_CPU",
        "  }",
        "]",
    ]
    return "\n".join(lines) + "\n"


def generate_postprocess_config_pbtxt(
    postprocess_name: str,
    model_outputs: list[TensorSpec],
    task_type: TaskType,
    max_batch_size: int,
) -> str:
    """Generate config.pbtxt for the Python postprocessing backend."""
    strip_batch = max_batch_size > 0
    inputs = [
        TensorSpec(name=f"RAW_OUT_{i}", dtype=out.dtype, shape=out.shape)
        for i, out in enumerate(model_outputs)
    ]

    input_blocks = []
    for t in inputs:
        input_blocks.append(
            "  {\n"
            f'    name: "{t.name}"\n'
            f"    data_type: {t.dtype}\n"
            f"    dims: {_format_dims(t.shape, strip_batch=strip_batch)}\n"
            "  }"
        )
    input_blocks.append(
        "  {\n"
        '    name: "ORIG_SHAPE"\n'
        "    data_type: TYPE_INT32\n"
        "    dims: [ 2 ]\n"
        "  }"
    )

    if task_type == TaskType.CLASSIFICATION:
        output_section = (
            "output [\n"
            "  {\n"
            '    name: "TOP_CLASS_IDS"\n'
            "    data_type: TYPE_INT32\n"
            "    dims: [ 5 ]\n"
            "  },\n"
            "  {\n"
            '    name: "TOP_SCORES"\n'
            "    data_type: TYPE_FP32\n"
            "    dims: [ 5 ]\n"
            "  }\n"
            "]"
        )
    else:
        # Detection / Segmentation / Pose / OBB unified detections tensor + JSON summary
        output_section = (
            "output [\n"
            "  {\n"
            '    name: "DETECTIONS"\n'
            "    data_type: TYPE_FP32\n"
            "    dims: [ -1, 6 ]\n"
            "  },\n"
            "  {\n"
            '    name: "RESULT_JSON"\n'
            "    data_type: TYPE_STRING\n"
            "    dims: [ 1 ]\n"
            "  }\n"
            "]"
        )

    lines = [
        f'name: "{postprocess_name}"',
        'backend: "python"',
        f"max_batch_size: {max_batch_size}",
        "",
        "input [\n" + ",\n".join(input_blocks) + "\n]",
        "",
        output_section,
        "",
        "instance_group [",
        "  {",
        "    count: 1",
        "    kind: KIND_CPU",
        "  }",
        "]",
    ]
    return "\n".join(lines) + "\n"


def generate_ensemble_config_pbtxt(
    ensemble_name: str,
    preprocess_name: str,
    core_model_name: str,
    postprocess_name: str,
    metadata: ModelMetadata,
    task_type: TaskType,
    max_batch_size: int,
) -> str:
    """Generate a Triton Ensemble config.pbtxt chaining preprocess -> core model -> postprocess."""
    core_in = metadata.inputs[0]
    core_out_mappings = []
    post_in_mappings = []
    for i, out in enumerate(metadata.outputs):
        pipe_var = f"model_out_{i}"
        core_out_mappings.append(
            f'        {{\n          key: "{out.name}"\n          value: "{pipe_var}"\n        }}'
        )
        post_in_mappings.append(
            f'        {{\n          key: "RAW_OUT_{i}"\n          value: "{pipe_var}"\n        }}'
        )
    post_in_mappings.append(
        '        {\n          key: "ORIG_SHAPE"\n          value: "orig_shape"\n        }'
    )

    if task_type == TaskType.CLASSIFICATION:
        ensemble_outputs = (
            "output [\n"
            "  {\n"
            '    name: "TOP_CLASS_IDS"\n'
            "    data_type: TYPE_INT32\n"
            "    dims: [ 5 ]\n"
            "  },\n"
            "  {\n"
            '    name: "TOP_SCORES"\n'
            "    data_type: TYPE_FP32\n"
            "    dims: [ 5 ]\n"
            "  }\n"
            "]"
        )
        post_out_mappings = (
            '        {\n          key: "TOP_CLASS_IDS"\n          value: "TOP_CLASS_IDS"\n        },\n'
            '        {\n          key: "TOP_SCORES"\n          value: "TOP_SCORES"\n        }'
        )
    else:
        ensemble_outputs = (
            "output [\n"
            "  {\n"
            '    name: "DETECTIONS"\n'
            "    data_type: TYPE_FP32\n"
            "    dims: [ -1, 6 ]\n"
            "  },\n"
            "  {\n"
            '    name: "RESULT_JSON"\n'
            "    data_type: TYPE_STRING\n"
            "    dims: [ 1 ]\n"
            "  }\n"
            "]"
        )
        post_out_mappings = (
            '        {\n          key: "DETECTIONS"\n          value: "DETECTIONS"\n        },\n'
            '        {\n          key: "RESULT_JSON"\n          value: "RESULT_JSON"\n        }'
        )

    return (
        f'name: "{ensemble_name}"\n'
        'platform: "ensemble"\n'
        f"max_batch_size: {max_batch_size}\n\n"
        "input [\n"
        "  {\n"
        '    name: "RAW_IMAGE"\n'
        "    data_type: TYPE_UINT8\n"
        "    dims: [ -1 ]\n"
        "  }\n"
        "]\n\n"
        f"{ensemble_outputs}\n\n"
        "ensemble_scheduling {\n"
        "  step [\n"
        "    {\n"
        f'      model_name: "{preprocess_name}"\n'
        "      model_version: -1\n"
        "      input_map {\n"
        '        key: "RAW_IMAGE"\n'
        '        value: "RAW_IMAGE"\n'
        "      }\n"
        "      output_map [\n"
        "        {\n"
        '          key: "MODEL_INPUT"\n'
        '          value: "preprocessed_input"\n'
        "        },\n"
        "        {\n"
        '          key: "ORIG_SHAPE"\n'
        '          value: "orig_shape"\n'
        "        }\n"
        "      ]\n"
        "    },\n"
        "    {\n"
        f'      model_name: "{core_model_name}"\n'
        "      model_version: -1\n"
        "      input_map {\n"
        f'        key: "{core_in.name}"\n'
        '        value: "preprocessed_input"\n'
        "      }\n"
        "      output_map [\n"
        + ",\n".join(core_out_mappings)
        + "\n      ]\n"
        "    },\n"
        "    {\n"
        f'      model_name: "{postprocess_name}"\n'
        "      model_version: -1\n"
        "      input_map [\n"
        + ",\n".join(post_in_mappings)
        + "\n      ]\n"
        "      output_map [\n"
        f"{post_out_mappings}\n"
        "      ]\n"
        "    }\n"
        "  ]\n"
        "}\n"
    )


def validate_config_pbtxt(content: str) -> list[str]:
    """Perform structural validation on generated config.pbtxt content; returns list of errors."""
    errors: list[str] = []
    if 'name: "' not in content:
        errors.append("Missing required `name` field.")
    if 'platform: "' not in content and 'backend: "' not in content:
        errors.append("Missing required `platform` or `backend` field.")
    if "input [" not in content:
        errors.append("Missing required `input` block.")
    if "output [" not in content:
        errors.append("Missing required `output` block.")
    if content.count("{") != content.count("}"):
        errors.append("Unbalanced curly braces `{}`.")
    if content.count("[") != content.count("]"):
        errors.append("Unbalanced square brackets `[]`.")
    return errors
