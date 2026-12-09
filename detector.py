import cv2
import numpy as np
import torch
from ultralytics import YOLO


class PlateDetector:
    def __init__(
        self,
        weights_path: str = "weights/license-plate-finetune-v1n.pt",
        conf_threshold: float = 0.35,
        pad_ratio: float = 0.06,
    ):
        self.conf_threshold = conf_threshold
        self.pad_ratio = pad_ratio

        # Pick Apple Silicon GPU (mps) if available, otherwise fallback to CPU
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"[Detector] Loading {weights_path} on device: {self.device}")
        self.model = YOLO(weights_path)

    def _crop_with_padding(self, frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        """Expands the bounding box slightly so edge characters aren't clipped."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox

        box_w = x2 - x1
        box_h = y2 - y1
        pad_x = int(box_w * self.pad_ratio)
        pad_y = int(box_h * self.pad_ratio)

        # Clamp coordinates inside image boundaries
        px1 = max(0, x1 - pad_x)
        py1 = max(0, y1 - pad_y)
        px2 = min(w, x2 + pad_x)
        py2 = min(h, y2 + pad_y)

        return frame[py1:py2, px1:px2].copy()

    def detect(self, frame: np.ndarray, track: bool = False) -> list[dict]:
        """
        Runs plate detection (or ByteTrack tracking for video) on a BGR frame.
        Returns a list of dicts with bbox, track_id, confidence, and cropped plate image.
        """
        if track:
            results = self.model.track(
                frame,
                conf=self.conf_threshold,
                device=self.device,
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False,
            )[0]
        else:
            results = self.model.predict(
                frame,
                conf=self.conf_threshold,
                device=self.device,
                verbose=False,
            )[0]

        detections = []
        if results.boxes is None or len(results.boxes) == 0:
            return detections

        boxes_xyxy = results.boxes.xyxy.cpu().numpy().astype(int)
        confs = results.boxes.conf.cpu().numpy()
        track_ids = (
            results.boxes.id.cpu().numpy().astype(int)
            if (track and results.boxes.id is not None)
            else [None] * len(boxes_xyxy)
        )

        for (x1, y1, x2, y2), conf, tid in zip(boxes_xyxy, confs, track_ids):
            crop = self._crop_with_padding(frame, (x1, y1, x2, y2))
            if crop.size == 0:
                continue

            detections.append(
                {
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "conf": float(conf),
                    "track_id": int(tid) if tid is not None else None,
                    "crop": crop,
                }
            )

        return detections


# Quick standalone test on a single image
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python detector.py path/to/test_car.jpg")
        sys.exit(1)

    img = cv2.imread(sys.argv[1])
    detector = PlateDetector()
    plates = detector.detect(img)

    print(f"Found {len(plates)} plate(s).")
    for idx, p in enumerate(plates):
        print(f"  Plate {idx}: bbox={p['bbox']}, conf={p['conf']:.2f}, crop_shape={p['crop'].shape}")
        cv2.imwrite(f"debug_crop_{idx}.jpg", p["crop"])