import cv2
import easyocr
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import re
import os

# ─── CONFIG ───────────────────────────────────────────────────────────────────
VIDEO_PATH   = "plate2.mp4"
OUTPUT_PATH  = "output_plates.mp4"
CONF_THRESH  = 0.3        # YOLO detection confidence
IOU_THRESH   = 0.45       # YOLO NMS IoU
OCR_INTERVAL = 5          # run OCR every N frames (to save CPU)
MIN_OCR_GAP = 4           # min frame gap between OCR runs for each track
MAX_OCR_TRIES = 25        # stop OCR for a track after enough attempts
MIN_VOTES_TO_CONFIRM = 2  # votes needed before showing plate
IOU_SKIP_OCR = 0.88       # skip OCR if bbox nearly unchanged
VEHICLE_CLASSES = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck
# ──────────────────────────────────────────────────────────────────────────────


def clean_plate(text: str) -> str:
    """Remove spaces and keep only alphanumeric characters."""
    return re.sub(r"[^A-Za-z0-9]", "", text).upper()


def bbox_iou(box_a, box_b) -> float:
    """Compute IoU between 2 xyxy boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def crop_and_enhance(frame: np.ndarray, bbox) -> np.ndarray:
    """Crop likely plate region and enhance for OCR."""
    x1, y1, x2, y2 = map(int, bbox)
    h, w = frame.shape[:2]
    # Expand vehicle box slightly, then keep only lower-middle region
    margin = 8
    x1 = max(0, x1 - margin)
    y1 = max(0, y1 - margin)
    x2 = min(w, x2 + margin)
    y2 = min(h, y2 + margin)
    veh = frame[y1:y2, x1:x2]
    if veh.size == 0:
        return veh

    vh, vw = veh.shape[:2]
    # Most plates lie around lower-middle vehicle area.
    px1 = int(vw * 0.15)
    px2 = int(vw * 0.85)
    py1 = int(vh * 0.42)
    py2 = int(vh * 0.95)
    roi = veh[py1:py2, px1:px2]
    if roi.size == 0:
        return roi

    # Reject too tiny regions that are unlikely to contain readable text.
    if roi.shape[0] < 18 or roi.shape[1] < 50:
        return np.array([])

    # Upscale for better OCR, but keep scale moderate for speed.
    scale = 2
    roi = cv2.resize(roi, (roi.shape[1] * scale, roi.shape[0] * scale),
                     interpolation=cv2.INTER_CUBIC)
    # Grayscale + CLAHE contrast enhancement
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    # Lightweight denoise + sharpen edges for OCR.
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
    )
    return gray


def draw_results(frame: np.ndarray, track_id: int, bbox, plate_text: str):
    """Draw bounding box and plate text on the frame."""
    x1, y1, x2, y2 = map(int, bbox)
    color = (0, 220, 0) if plate_text else (200, 200, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"ID:{track_id}"
    if plate_text:
        label += f"  {plate_text}"
    # Background for text
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    ty = max(y1 - 5, th + 5)
    cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), (0, 0, 0), -1)
    cv2.putText(frame, label, (x1 + 2, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


def draw_summary(frame: np.ndarray, plates: dict):
    """Draw a summary panel of unique plates detected so far."""
    h, w = frame.shape[:2]
    panel_w = 320
    y_start = 10
    line_h  = 26

    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(overlay, (w - panel_w - 10, y_start - 5),
                  (w - 5, y_start + line_h * (len(plates) + 1) + 10),
                  (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.putText(frame, "Bien so xe phat hien:", (w - panel_w - 5, y_start + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    for i, (tid, plate) in enumerate(sorted(plates.items())):
        cv2.putText(frame,
                    f"  ID {tid}: {plate}",
                    (w - panel_w - 5, y_start + 18 + line_h * (i + 1)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)


def main():
    # ── YOLO ──────────────────────────────────────────────────────────────────
    print("[INFO] Loading YOLOv8 model ...")
    model = YOLO("yolov8n.pt")          # will auto-download on first run

    # ── EasyOCR (English + Vietnamese numbers/letters) ────────────────────────
    print("[INFO] Loading EasyOCR (this may take a moment) ...")
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    cv2.setNumThreads(max(1, (os.cpu_count() or 2) - 1))

    # ── Video I/O ─────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {VIDEO_PATH}")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 25
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))

    print(f"[INFO] Video: {width}x{height} @ {fps:.1f}fps  ({total} frames)")
    print(f"[INFO] Output: {OUTPUT_PATH}")

    # ── State ──────────────────────────────────────────────────────────────────
    # best plate text per track id
    best_plates: dict[int, str]   = defaultdict(str)
    # vote count: {track_id: {plate_text: count}}
    vote_plates: dict[int, dict]  = defaultdict(lambda: defaultdict(int))
    last_ocr_frame: dict[int, int] = defaultdict(lambda: -999999)
    last_ocr_box: dict[int, tuple] = {}
    ocr_tries: dict[int, int] = defaultdict(int)
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        print(f"\r[INFO] Frame {frame_idx}/{total}", end="", flush=True)

        # ── Track vehicles ─────────────────────────────────────────────────────
        results = model.track(
            frame,
            persist=True,
            conf=CONF_THRESH,
            iou=IOU_THRESH,
            classes=list(VEHICLE_CLASSES),
            verbose=False,
        )

        detections = results[0].boxes
        if detections is None or detections.id is None:
            out.write(frame)
            continue

        track_ids = detections.id.int().cpu().tolist()
        boxes     = detections.xyxy.cpu().tolist()

        for tid, bbox in zip(track_ids, boxes):
            can_ocr = (
                (frame_idx % OCR_INTERVAL == 0)
                and (frame_idx - last_ocr_frame[tid] >= MIN_OCR_GAP)
                and (ocr_tries[tid] < MAX_OCR_TRIES)
            )

            if can_ocr:
                prev_box = last_ocr_box.get(tid)
                if prev_box is not None and bbox_iou(prev_box, bbox) >= IOU_SKIP_OCR:
                    can_ocr = False

            if can_ocr:
                roi = crop_and_enhance(frame, bbox)
                if roi.size > 0:
                    try:
                        ocr_results = reader.readtext(
                            roi,
                            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                            detail=0,
                            paragraph=False,
                            min_size=10,
                        )
                        for text in ocr_results:
                            cleaned = clean_plate(text)
                            # Accept if looks like a plate (4–12 chars, at least 1 digit)
                            if 4 <= len(cleaned) <= 12 and any(c.isdigit() for c in cleaned):
                                vote_plates[tid][cleaned] += 1
                        last_ocr_frame[tid] = frame_idx
                        last_ocr_box[tid] = tuple(bbox)
                        ocr_tries[tid] += 1
                    except Exception:
                        pass

            # Pick best plate by votes
            if vote_plates[tid]:
                winner = max(vote_plates[tid], key=vote_plates[tid].get)
                if vote_plates[tid][winner] >= MIN_VOTES_TO_CONFIRM:
                    best_plates[tid] = winner

            draw_results(frame, tid, bbox, best_plates.get(tid, ""))

        # ── Summary panel ──────────────────────────────────────────────────────
        confirmed = {tid: p for tid, p in best_plates.items() if p}
        if confirmed:
            draw_summary(frame, confirmed)

        out.write(frame)

    cap.release()
    out.release()
    print("\n[INFO] Done!")
    print("\n═══ KẾT QUẢ BIỂN SỐ XE ═══")
    if best_plates:
        for tid, plate in sorted(best_plates.items()):
            if plate:
                print(f"  Xe ID {tid:3d}: {plate}")
    else:
        print("  (Không nhận dạng được biển số nào)")
    print(f"\n[INFO] Video đầu ra: {os.path.abspath(OUTPUT_PATH)}")


if __name__ == "__main__":
    main()
