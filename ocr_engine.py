import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


# Standard Indian RTO formats (e.g., TS09EA1234, AP39Z9999) + Bharat (BH) series (e.g., 22BH1234AA)
INDIAN_PLATE_REGEX = re.compile(
    r"^([A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}|[0-9]{2}BH[0-9]{4}[A-Z]{1,2})$"
)


class PlateOCR:
    def __init__(
        self,
        paddleocr_dir: str = "PaddleOCR",
        weights_name: str = "model.safetensors",
        device: str = "cpu",
    ):
        self.repo_dir = Path(paddleocr_dir).resolve()
        self.test_script = self.repo_dir / "test.py"
        self.weights_path = self.repo_dir / weights_name
        self.device = device  # 'cpu' on macOS ARM64; 'gpu' on CUDA machines

        if not self.test_script.exists():
            raise FileNotFoundError(f"Missing {self.test_script}. Run the setup commands first.")
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Missing {self.weights_path}. Run the setup commands first.")

        print(f"[OCR] Initialized Awiros/anpr-ocr from {self.repo_dir} (device={self.device})")

    @staticmethod
    def clean_and_validate(raw_text: str) -> tuple[str, bool]:
        """Normalizes OCR text and checks if it matches valid Indian plate syntax."""
        cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
        is_valid = bool(INDIAN_PLATE_REGEX.match(cleaned))
        return cleaned, is_valid

    def read_crops(self, crops: list[np.ndarray]) -> list[dict]:
        """
        Runs Awiros/anpr-ocr on a batch of cropped BGR plate images in one pass.
        Batching crops together avoids reloading model weights per plate.
        """
        if not crops:
            return []

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            out_json = tmp_path / "results.json"

            for idx, crop in enumerate(crops):
                cv2.imwrite(str(tmp_path / f"crop_{idx:03d}.jpg"), crop)

            cmd = [
                sys.executable,
                str(self.test_script),
                "--image_path",
                str(tmp_path),
                "--weights",
                str(self.weights_path),
                "--device",
                self.device,
                "--output_json",
                str(out_json),
            ]

            proc = subprocess.run(
                cmd,
                cwd=str(self.repo_dir),
                capture_output=True,
                text=True,
            )

            if proc.returncode != 0:
                raise RuntimeError(f"Awiros OCR failed:\n{proc.stderr}")

            raw_records = json.loads(out_json.read_text()) if out_json.exists() else []

        # Map output JSON entries back to crop_000.jpg .. crop_NNN.jpg order
        by_name = {}
        items = raw_records if isinstance(raw_records, list) else raw_records.get("results", [])
        for entry in items:
            fname = Path(entry.get("image", entry.get("image_path", ""))).name
            by_name[fname] = entry

        outputs = []
        for idx in range(len(crops)):
            entry = by_name.get(f"crop_{idx:03d}.jpg", {})
            raw_text = str(entry.get("text", entry.get("prediction", "")))
            conf = float(entry.get("confidence", entry.get("score", 0.0)))
            cleaned, is_valid = self.clean_and_validate(raw_text)

            outputs.append(
                {
                    "text": cleaned,
                    "raw_text": raw_text,
                    "conf": conf,
                    "is_valid_format": is_valid,
                }
            )

        return outputs


# Quick standalone test on a cropped plate image (e.g., debug_crop_0.jpg from detector.py)
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ocr_engine.py debug_crop_0.jpg")
        sys.exit(1)

    crop_img = cv2.imread(sys.argv[1])
    if crop_img is None:
        sys.exit(f"[ERROR] Could not read image: {sys.argv[1]}")

    ocr = PlateOCR()
    res = ocr.read_crops([crop_img])[0]
    print(
        f"Plate Text: {res['text']} | Valid Indian Format: {res['is_valid_format']} | Conf: {res['conf']:.2f}"
    )