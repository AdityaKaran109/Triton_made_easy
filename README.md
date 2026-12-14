# Triton Made Easy

![Triton Made Easy Hero Banner](docs/images/hero_banner.jpg)

Convert **YOLOv5 / YOLOv7 / YOLOv8 / YOLOv9 / YOLOv10 / YOLOv11**, **ONNX**, **PyTorch / TorchScript**, and **TensorFlow / Keras** models into production-ready **NVIDIA Triton Inference Server** model repositories — complete with GPU driver/CUDA compatibility diagnostics, optional GPU library installation, auto-generated `config.pbtxt`, pre/post-processing Triton Ensembles, `docker-compose.yml`, a ready-to-run `client.py`, and an optional local Web UI.

---

## Preview (Local Web UI)

| GPU & Driver Advisor (`triton-easy ui`) | Live Model Conversion & Repository Inspector |
|---|---|
| ![GPU & Driver Advisor](docs/images/web_ui_advisor.jpg) | ![Live YOLOv8n Conversion](docs/images/web_ui_convert.jpg) |

---

## Features

- **GPU & Driver Compatibility Advisor**: Enter any NVIDIA GPU (`RTX 5080`, `RTX 4090`, `A100`, `H100`, `T4`, `L4`, `Jetson Orin`, `CPU`, or `auto`) to see the required minimum NVIDIA driver, CUDA, cuDNN, TensorRT version, PyTorch wheel index, and matching `nvcr.io/nvidia/tritonserver` Docker tag.
- **One-Command GPU Library Provisioner**: Creates an isolated `.triton-easy-venv` and installs CUDA-matched PyTorch, ONNX, ONNX Runtime, Ultralytics, TensorRT, and `tritonclient` (or prints a dry-run plan / generates reproducible `install_libs.ps1` & `install_libs.sh` scripts).
- **Annotation-Aware Pipelines**: Reads **YOLO** (`data.yaml`, `.txt` detection/seg/pose/OBB), **COCO JSON**, **Pascal VOC XML**, and **ImageFolder** datasets to auto-extract class labels (`labels.txt`), pick task-specific post-processing, and feed real images into TensorRT **INT8 calibration** and parity checks.
- **Complete Triton Serving Bundle**: Generates `model_repository/` (`config.pbtxt` + optional Python preprocess/postprocess **Ensemble**), `docker-compose.yml`, `run_triton.ps1` / `run_triton.sh`, `build_trt_on_target_gpu.ps1` / `.sh`, `client.py`, and `conversion_report.json`.

---

## Quick Start

### 1. Install `triton-made-easy`

```bash
pip install -e .
```

### 2. Check GPU, Driver & Library Requirements

```bash
# Auto-detect local NVIDIA GPU
triton-easy check

# Or check requirements for a specific deployment GPU (e.g. T4, A100, RTX 4090, RTX 5080)
triton-easy check --gpu "RTX 4090" --format yolov8
```

### 3. (Optional) Download & Install GPU-Matched Libraries

```bash
# Preview the exact install commands first
triton-easy install --gpu auto --format yolov8 --dry-run

# Provision isolated .triton-easy-venv with matching CUDA wheels
triton-easy install --gpu auto --format yolov8
```

### 4. Convert a Model to NVIDIA Triton

```bash
# Guided interactive wizard
triton-easy wizard

# Optional local Web UI dashboard (http://127.0.0.1:7860)
triton-easy ui --port 7860

# Direct CLI conversion (YOLOv8 + YOLO dataset folder)
triton-easy convert path/to/yolov8n.pt \
  --gpu "RTX 5080" \
  --dataset path/to/dataset \
  --annotation yolo_txt \
  --precision fp16 \
  --output ./triton_output

# YOLOv7 + COCO annotations
triton-easy convert path/to/yolov7.pt \
  --format yolov7 \
  --dataset path/to/coco \
  --annotation coco_json \
  --gpu A100 \
  --output ./triton_yolov7

# Existing ONNX model (portable ONNX Runtime backend)
triton-easy convert path/to/model.onnx \
  --backend onnxruntime \
  --output ./triton_onnx
```

### 5. Launch Triton & Run Inference

```bash
cd triton_output
docker compose up
python client.py --image path/to/test.jpg
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```
