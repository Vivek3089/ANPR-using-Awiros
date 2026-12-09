import argparse
import time
from collections import Counter, defaultdict, deque

import cv2
import numpy as np

from detector import PlateDetector
from ocr_engine import PlateOCR


def is_sharp_enough(crop: np.ndarray, min_variance: float = 45.0) -> bool:
    """Rejects heavily motion-blurred plate crops before running OCR."""
    if crop.shape[0] < 18 or crop.shape[1] < 45:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() >= min_variance


class TrackStabilizer:
    """Smooths frame-to-frame OCR flicker using majority voting per ByteTrack ID."""

    def __init__(self, history_size: int = 7):
        self.history: dict[int, deque[str]] = defaultdict(lambda: deque(maxlen=history_size))
        self.valid_flags: dict[str, bool] = {}

    def update(self, track_id: int, text: str, is_valid: bool) -> None:
        if not text or len(text) < 4:
            return
        # Weight valid Indian RTO patterns slightly higher in voting
        self.history[track_id].append(text)
        if is_valid:
            self.history[track_id].append(text)
        self.valid_flags[text] = is_valid

    def get_best(self, track_id: int) -> tuple[str, bool]:
        reads = self.history.get(track_id)
        if not reads:
            return "", False
        best_text, _ = Counter(reads).most_common(1)[0]
        return best_text, self.valid_flags.get(best_text, False)


def open_video_source(source: str):
    """Opens Mac webcam index (with AVFoundation backend) or a video file path."""
    if source.isdigit():
        cam_idx = int(source)
        cap = cv2.VideoCapture(cam_idx, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap = cv2.VideoCapture(cam_idx)
        return cap
    return cv2.VideoCapture(source)


def main():
    parser = argparse.ArgumentParser(description="Live Mac Webcam & Video ANPR Pipeline")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index ('0' or '1' on Mac) or path to video/image file",
    )
    parser.add_argument(
        "--ocr-interval",
        type=int,
        default=8,
        help="Run Awiros OCR every N frames (keeps live webcam FPS smooth on M1)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="YOLO plate detection confidence threshold",
    )
    args = parser.parse_args()

    detector = PlateDetector(conf_threshold=args.conf)
    ocr = PlateOCR(device="cpu")
    stabilizer = TrackStabilizer(history_size=7)

    # Single-image mode if user passes a .jpg/.png/.jpeg/.webp path
    if args.source.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
        frame = cv2.imread(args.source)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {args.source}")
        detections = detector.detect(frame, track=False)
        ocr_results = ocr.read_crops([d["crop"] for d in detections])
        for det, res in zip(detections, ocr_results):
            x1, y1, x2, y2 = det["bbox"]
            label = f"{res['text'] or 'PLATE'} ({res['conf']:.2f})"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            print(f"[IMAGE] {label} | Valid Indian Format: {res['is_valid_format']}")
        cv2.imshow("ANPR Result (Press any key to exit)", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    cap = open_video_source(args.source)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open source '{args.source}'. On macOS, try '--source 1' if iPhone Continuity Camera took index 0."
        )

    print("[LIVE] Running ANPR. Hold a plate up to the camera. Press 'q' in the video window to quit.")
    frame_count = 0
    last_printed: dict[int, str] = {}

    while True:
        t0 = time.time()
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of stream or camera disconnected.")
            break

        frame_count += 1
        detections = detector.detect(frame, track=True)

        # Trigger Awiros OCR every N frames (or immediately when a brand-new track_id appears)
        crops_to_read = []
        target_track_ids = []

        for det in detections:
            tid = det["track_id"] if det["track_id"] is not None else -1
            is_new_track = tid not in stabilizer.history
            if (frame_count % args.ocr_interval == 0 or is_new_track) and is_sharp_enough(det["crop"]):
                crops_to_read.append(det["crop"])
                target_track_ids.append(tid)

        if crops_to_read:
            try:
                ocr_outputs = ocr.read_crops(crops_to_read)
                for tid, out in zip(target_track_ids, ocr_outputs):
                    if out["text"]:
                        stabilizer.update(tid, out["text"], out["is_valid_format"])
            except Exception as exc:
                print(f"[WARN] OCR batch skipped: {exc}")

        # Draw bounding boxes and stabilized plate text on every frame
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            tid = det["track_id"] if det["track_id"] is not None else -1
            best_text, is_valid = stabilizer.get_best(tid)

            # Green box if valid Indian RTO format, yellow if still reading/unverified
            color = (0, 220, 0) if is_valid else (0, 215, 255)
            display_label = f"ID {tid}: {best_text}" if best_text else f"ID {tid}: Reading..."

            if best_text and last_printed.get(tid) != best_text:
                print(f"[DETECTED] Track #{tid} -> {best_text} (valid_rto={is_valid})")
                last_printed[tid] = best_text

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                display_label,
                (x1, max(28, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                color,
                2,
            )

        fps = 1.0 / max(1e-5, time.time() - t0)
        cv2.putText(frame, f"FPS: {fps:.1f}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imshow("Mac Live ANPR (Press 'q' to quit)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()