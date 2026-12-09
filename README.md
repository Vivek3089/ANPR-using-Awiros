# Automatic Number Plate Recognition (ANPR) Pipeline

A two-stage real-time Automatic Number Plate Recognition (ANPR) system built for Indian license plates. The pipeline pairs a fine-tuned YOLOv11 object detector with `Awiros/anpr-ocr` (PP-OCRv5) and includes ByteTrack multi-object tracking, Laplacian blur filtering, and Indian RTO/Bharat-series syntax validation.

## Architecture

1. **Detection (`detector.py`):** Runs `morsetechlab/yolov11-license-plate-detection` (`license-plate-finetune-v1n.pt`) with Apple Silicon (`mps`) acceleration and ByteTrack persistence across video frames. Detected bounding boxes are expanded by 6% on all edges (`pad_ratio=0.06`) to prevent clipping edge characters or multi-line plates.
2. **Quality Gating (`run_pipeline.py`):** Filters out small or motion-blurred plate crops using minimum dimension checks and Laplacian variance (`cv2.Laplacian`) before invoking OCR.
3. **Optical Character Recognition (`ocr_engine.py`):** Executes `Awiros/anpr-ocr` in directory-batch mode on valid crops, normalizes alphanumeric strings, and validates output against standard Indian RTO (`^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$`) and Bharat (`^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$`) formats.
4. **Temporal Stabilization (`run_pipeline.py`):** Aggregates OCR predictions per ByteTrack ID using a sliding window majority vote (`TrackStabilizer`) to eliminate single-character flicker across consecutive frames.

## Repository Structure

```text
ANPR-using-Awiros/
├── detector.py          # YOLOv11 plate detection, ByteTrack tracking, and padded cropping
├── ocr_engine.py        # Batch inference wrapper and Indian plate regex validator for Awiros/anpr-ocr
├── run_pipeline.py      # Unified CLI entry point for webcam, video file, and static image inference
├── requirements.txt     # Python dependencies
└── .gitignore           # Excludes model weights, cloned PaddleOCR repository, and local artifacts
```

## Installation

### 1. Environment Setup

`paddlepaddle` requires Python 3.12 or 3.13 on macOS ARM64 (Apple Silicon). Create a dedicated Conda environment and install the dependencies:

```bash
conda create -n anpr python=3.12 -y
conda activate anpr
pip install -r requirements.txt
pip install safetensors pyyaml
```

### 2. Download Model Weights

Download the YOLOv11 detector weights into `weights/` and place the `Awiros/anpr-ocr` model files inside a local `PaddleOCR/` clone:

```bash
# Download YOLOv11 license plate detector
mkdir -p weights
curl -L "[https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1n.pt](https://huggingface.co/morsetechlab/yolov11-license-plate-detection/resolve/main/license-plate-finetune-v1n.pt)" -o weights/license-plate-finetune-v1n.pt

# Clone PaddleOCR and download Awiros/anpr-ocr weights
git clone --depth 1 [https://github.com/PaddlePaddle/PaddleOCR.git](https://github.com/PaddlePaddle/PaddleOCR.git)
python -c "
from huggingface_hub import hf_hub_download
for fname in ['test.py', 'en_dict.txt', 'model.safetensors']:
    hf_hub_download(repo_id='Awiros/anpr-ocr', filename=fname, local_dir='PaddleOCR')
"
```

## Usage

### Live Webcam Inference

```bash
python run_pipeline.py --source 0
```

* On macOS, grant camera permissions to your terminal or IDE when prompted.
* If Continuity Camera occupies index `0`, switch to the built-in webcam using `--source 1`.
* Press `q` in the display window to terminate the stream.

### Video File Inference

```bash
python run_pipeline.py --source path/to/video.mp4
```

### Single Image Inference

```bash
python run_pipeline.py --source path/to/image.jpg
```

### Command-Line Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--source` | `0` | Camera device index (`0`, `1`) or path to an image/video file. |
| `--ocr-interval` | `8` | Interval (in frames) between OCR passes for tracked plates. Increase to `20`–`25` to reduce frame pauses on CPU. |
| `--conf` | `0.35` | Minimum confidence threshold for YOLOv11 plate detections. |

## Performance Notes

* `PlateOCR.read_crops()` invokes `PaddleOCR/test.py` via a synchronous subprocess call to isolate PaddlePaddle runtime dependencies. On live video streams, a brief pause occurs when a new track ID enters the frame or when an `--ocr-interval` cycle triggers.
* Detected bounding boxes render in yellow while reading/unverified and switch to green once `TrackStabilizer` confirms a valid Indian plate format.

## Acknowledgments

* Detection weights: [morsetechlab/yolov11-license-plate-detection](https://huggingface.co/morsetechlab/yolov11-license-plate-detection)
* Indian ANPR OCR weights: [Awiros/anpr-ocr](https://huggingface.co/Awiros/anpr-ocr)
* OCR framework: [PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
