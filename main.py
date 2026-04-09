import re
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import easyocr
import matplotlib.pyplot as plt

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


VIDEO_PATH = "plate2.mp4"
OUTPUT_PATH = "output_plates.mp4"

# Tuning for speed/accuracy balance
OCR_EVERY_N_FRAMES = 3
MAX_OCR_BOXES_PER_FRAME = 3
YOLO_CONF = 0.25


def crop_plate(img, x, y, w, h, pad=8):
    x1 = max(x - pad, 0)
    y1 = max(y - pad, 0)
    x2 = min(x + w + pad, img.shape[1])
    y2 = min(y + h + pad, img.shape[0])
    return img[y1:y2, x1:x2]


def preprocess_plate(plate_img):
    h, _ = plate_img.shape[:2]
    scale = 72.0 / h if h < 72 else 1.0
    resized = cv.resize(plate_img, None, fx=scale, fy=scale, interpolation=cv.INTER_CUBIC)
    gray = cv.cvtColor(resized, cv.COLOR_BGR2GRAY)
    gray = cv.bilateralFilter(gray, 7, 40, 40)
    _, binary = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    return binary


def normalize_plate_text(raw_text):
    clean = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    return clean if len(clean) >= 5 else ""


def create_reader():
    try:
        return easyocr.Reader(["en"], gpu=True)
    except Exception:
        return easyocr.Reader(["en"], gpu=False)


def try_load_yolo_model():
    if YOLO is None:
        return None, None

    model_candidates = [
        "license_plate_detector.pt",
        "yolov8n-license-plate.pt",
        "best.pt",
        "plate.pt",
    ]
    for model_name in model_candidates:
        if Path(model_name).exists():
            try:
                return YOLO(model_name), model_name
            except Exception:
                continue
    return None, None


def detect_plate_candidates_contour(frame):
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    edges = cv.Canny(blur, 60, 180)
    closed = cv.morphologyEx(
        edges, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_RECT, (5, 5))
    )
    contours, _ = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    frame_area = frame.shape[0] * frame.shape[1]
    candidates = []
    for cnt in contours:
        x, y, w, h = cv.boundingRect(cnt)
        if h == 0:
            continue
        aspect_ratio = w / h
        area_ratio = (w * h) / frame_area
        if 2.0 < aspect_ratio < 6.8 and 0.004 < area_ratio < 0.2:
            candidates.append((x, y, w, h))
    return candidates


def detect_plate_candidates_yolo(frame, model):
    results = model.predict(frame, conf=YOLO_CONF, verbose=False)
    boxes = []
    for r in results:
        if r.boxes is None:
            continue
        for b in r.boxes.xyxy.tolist():
            x1, y1, x2, y2 = map(int, b[:4])
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            boxes.append((x1, y1, w, h))
    return boxes


def init_matplotlib_window():
    plt.ion()
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.axis("off")
    return fig, ax


def show_frame_matplotlib(ax, frame_bgr, title):
    ax.clear()
    ax.axis("off")
    ax.imshow(cv.cvtColor(frame_bgr, cv.COLOR_BGR2RGB))
    ax.set_title(title)
    plt.pause(0.001)


def draw_detected_plates_panel(frame, seen_text_counter, max_items=5):
    panel_w = 360
    h, w = frame.shape[:2]
    x1, y1 = max(0, w - panel_w - 10), 10
    x2, y2 = w - 10, min(h - 10, 40 + max_items * 28 + 20)

    overlay = frame.copy()
    cv.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
    cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
    cv.putText(frame, "Bien so da doc:", (x1 + 12, y1 + 25), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv.LINE_AA)

    if not seen_text_counter:
        cv.putText(frame, "- Chua co ket qua", (x1 + 12, y1 + 55), cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv.LINE_AA)
        return

    y = y1 + 55
    for plate, count in sorted(seen_text_counter.items(), key=lambda x: x[1], reverse=True)[:max_items]:
        cv.putText(frame, f"- {plate} ({count})", (x1 + 12, y), cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv.LINE_AA)
        y += 28


def run_video_plate_reader(video_path, output_path=None):
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")

    fps = cap.get(cv.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if output_path:
        writer = cv.VideoWriter(output_path, cv.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    yolo_model, yolo_name = try_load_yolo_model()
    if yolo_model is not None:
        print(f"Dang dung YOLO model: {yolo_name}")
    else:
        print("Khong tim thay model YOLO bien so, fallback sang contour detector.")

    reader = create_reader()
    seen_text_counter = defaultdict(int)
    last_box_text = {}
    frame_id = 0
    show_window = True
    use_matplotlib = False
    mpl_fig, mpl_ax = None, None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_id += 1

        if yolo_model is not None:
            candidates = detect_plate_candidates_yolo(frame, yolo_model)
        else:
            candidates = detect_plate_candidates_contour(frame)

        candidates = sorted(candidates, key=lambda b: b[2] * b[3], reverse=True)
        ocr_now = (frame_id % OCR_EVERY_N_FRAMES == 0)
        ocr_candidates = candidates[:MAX_OCR_BOXES_PER_FRAME] if ocr_now else []

        for i, (x, y, w, h) in enumerate(candidates):
            key = (x // 16, y // 16, w // 16, h // 16)
            text_info = last_box_text.get(key, "")
            color = (0, 180, 255)

            if i < len(ocr_candidates):
                plate_img = crop_plate(frame, x, y, w, h, pad=8)
                plate_ready = preprocess_plate(plate_img)
                result = reader.readtext(plate_ready, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", detail=1)

                best_text, best_conf = "", 0.0
                for _, text, conf in result:
                    normalized = normalize_plate_text(text)
                    if normalized and conf > best_conf:
                        best_text, best_conf = normalized, conf

                if best_text:
                    seen_text_counter[best_text] += 1
                    text_info = f"{best_text} ({best_conf:.2f})"
                    last_box_text[key] = text_info
                    color = (0, 255, 0)

            cv.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv.putText(
                frame,
                text_info if text_info else "Dang doc...",
                (x, max(25, y - 10)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv.LINE_AA,
            )

        cv.putText(frame, f"Frame: {frame_id}", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv.LINE_AA)
        draw_detected_plates_panel(frame, seen_text_counter, max_items=5)

        if show_window:
            try:
                cv.imshow("License Plate Reader - plate2.mp4", frame)
            except cv.error:
                show_window = False
                use_matplotlib = True
                mpl_fig, mpl_ax = init_matplotlib_window()
                print("OpenCV khong ho tro cv.imshow. Da chuyen sang matplotlib (cham hon).")
        elif use_matplotlib:
            show_frame_matplotlib(mpl_ax, frame, f"License Plate Reader - Frame {frame_id} (Ctrl+C de dung)")

        if writer is not None:
            writer.write(frame)

        if show_window and (cv.waitKey(1) & 0xFF == ord("q")):
            break

    cap.release()
    if writer is not None:
        writer.release()
    if show_window:
        cv.destroyAllWindows()
    if use_matplotlib and mpl_fig is not None:
        plt.ioff()
        plt.close(mpl_fig)

    print("\n===== Tong hop bien so doc duoc =====")
    if not seen_text_counter:
        print("Khong doc duoc bien so nao.")
    else:
        for plate, count in sorted(seen_text_counter.items(), key=lambda x: x[1], reverse=True):
            print(f"{plate}: xuat hien {count} lan")


if __name__ == "__main__":
    run_video_plate_reader(VIDEO_PATH, OUTPUT_PATH)