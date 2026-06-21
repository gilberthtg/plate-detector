import os
import sys
from dotenv import load_dotenv
load_dotenv()

os.environ["FLAGS_use_mkldnn"]        = "0"
os.environ["PADDLE_FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_mkldnn_disable"]    = "1"
os.environ["CPU_NUM_THREADS"]         = "4"

import cv2
import numpy as np
import onnxruntime as ort
import re
import time
from collections import Counter
from datetime import datetime

# ==========================
# CONFIG
# ==========================

MODEL_PATH    = os.getenv("MODEL_PATH", "models/plate_detector.onnx")
VIDEO_SOURCE  = os.getenv("VIDEO_SOURCE", 0)
if VIDEO_SOURCE == "0":
    VIDEO_SOURCE = 0  # default ke webcam

INPUT_SIZE    = 640
CONF_THRES    = 0.5
IOU_THRES     = 0.45

OCR_INTERVAL  = 0.3
SAVE_COOLDOWN = 30    # jembatan timbang: 1 truk per beberapa saat, cooldown lebih lama
VOTE_WINDOW   = 7     # voting dari 7 frame terakhir
PADDING_RATIO = 0.15

SAVE_DIR = os.getenv("SAVE_DIR", "results")
LOG_DIR = os.getenv("LOG_DIR", "logs")
# LOG_FILE = os.path.join(LOG_DIR, "plates_log.txt")

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ==========================
# VALIDASI PLAT NOMOR INDONESIA
# Format: [1-3 huruf] [1-4 angka] [1-3 huruf]
# Contoh: B1387DKC, BK1234AB, AB1234CD, D5432KL
# ==========================

# Pola valid plat Indonesia
PLATE_PATTERN = re.compile(r'^([A-Z]{1,3})(\d{1,4})([A-Z]{1,3})$')

# Daftar kode wilayah valid (huruf depan)
VALID_REGION_CODES = {
    # Jawa
    "A", "B", "D", "E", "F", "G", "H", "K", "R", "S", "T", "W", "Z",
    "L", "M", "N", "P",
    # Sumatera
    "BA", "BB", "BD", "BE", "BG", "BH", "BK", "BL", "BM", "BN", "BP",
    # Kalimantan
    "DA", "DB", "DC", "DD", "DE", "DG", "DH", "DK", "DL", "DM", "DN",
    "KH", "KT", "KU",
    # Sulawesi
    "DD", "DG", "DL", "DM", "DN", "DT", "DW",
    # Bali & Nusa Tenggara
    "DK", "EA", "EB", "ED",
    # Papua & Maluku
    "PA", "PB", "DE", "DG",
    # Jawa Timur tambahan
    "AE", "AG",
    # Plat Testing/Random
    "XB",
}

def validate_plate(text):
    """
    Validasi format plat nomor Indonesia.
    Return text jika valid, None jika tidak valid.
    """
    text = text.strip().upper()
    text = re.sub(r"[^A-Z0-9]", "", text)

    match = PLATE_PATTERN.match(text)
    if not match:
        return None

    region  = match.group(1)   # huruf depan
    numbers = match.group(2)   # angka tengah
    suffix  = match.group(3)   # huruf belakang

    # Angka tengah tidak boleh 0000 atau lebih dari 4 digit
    if len(numbers) == 0 or int(numbers) == 0:
        return None

    # Cek kode wilayah — jika 1 huruf, semua valid (A-Z)
    # Jika 2-3 huruf, cek ke daftar
    if len(region) >= 2 and region not in VALID_REGION_CODES:
        return None

    return text


# ==========================
# PaddleOCR
# ==========================

print("[INFO] Memuat PaddleOCR...")
from paddleocr import PaddleOCR

ocr = PaddleOCR(
    use_angle_cls=False,
    lang="en",
    show_log=False,
    enable_mkldnn=False,
    cpu_threads=4,
    use_gpu=False,
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)
print("[INFO] PaddleOCR siap.")

# ==========================
# ONNX
# ==========================

providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

print(f"[INFO] Memuat model ONNX: {MODEL_PATH}")
session    = ort.InferenceSession(MODEL_PATH, providers=providers)
input_name = session.get_inputs()[0].name

print(f"[INFO] ONNX input  : {input_name} shape={session.get_inputs()[0].shape}")
print(f"[INFO] ONNX output : {[o.shape for o in session.get_outputs()]}")
print(f"[INFO] Provider    : {session.get_providers()}")

# ==========================
# DETECT
# ==========================

def preprocess(frame):
    img = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    img = np.expand_dims(img, axis=0)
    return img


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


def nms(boxes, scores, threshold):
    indices = np.argsort(scores)[::-1]
    keep = []
    while len(indices):
        cur = indices[0]
        keep.append(cur)
        indices = np.array([i for i in indices[1:]
                            if compute_iou(boxes[cur], boxes[i]) < threshold])
    return keep


def detect_plate(frame):
    h, w = frame.shape[:2]
    inp  = preprocess(frame)
    raw  = session.run(None, {input_name: inp})[0]

    if raw.ndim == 3 and raw.shape[1] < raw.shape[2]:
        pred  = raw[0].T
        is_v8 = True
    else:
        pred  = raw[0]
        is_v8 = False

    boxes, scores = [], []

    for det in pred:
        if is_v8:
            cx, cy, bw, bh = det[0], det[1], det[2], det[3]
            conf = float(det[4:].max())
        else:
            obj_conf = float(det[4])
            if obj_conf < CONF_THRES:
                continue
            conf = obj_conf * float(det[5:].max())
            cx, cy, bw, bh = det[0], det[1], det[2], det[3]

        if conf < CONF_THRES:
            continue

        x1 = int((cx - bw / 2) * w / INPUT_SIZE)
        y1 = int((cy - bh / 2) * h / INPUT_SIZE)
        x2 = int((cx + bw / 2) * w / INPUT_SIZE)
        y2 = int((cy + bh / 2) * h / INPUT_SIZE)

        boxes.append([x1, y1, x2, y2])
        scores.append(conf)

    if not boxes:
        return []

    keep = nms(boxes, scores, IOU_THRES)
    return [{"box": boxes[i], "score": scores[i]} for i in keep]


def crop_with_padding(frame, box):
    x1, y1, x2, y2 = box
    h_frame, w_frame = frame.shape[:2]
    pad_x = int((x2 - x1) * PADDING_RATIO)
    pad_y = int((y2 - y1) * PADDING_RATIO)
    x1p = max(0, x1 - pad_x);  y1p = max(0, y1 - pad_y)
    x2p = min(w_frame, x2 + pad_x);  y2p = min(h_frame, y2 + pad_y)
    return frame[y1p:y2p, x1p:x2p]


# ==========================
# OCR
# ==========================

def clean_text(text):
    text = text.upper().strip()
    text = re.sub(r"[^A-Z0-9]", "", text)
    return text


def run_ocr(plate_img):
    """
    Gabungkan semua segment OCR (kiri ke kanan),
    lalu filter hanya segmen yang mengandung karakter plat.
    Bulan/tahun (misal 09/27, 2027) akan terbuang karena tidak
    lolos format plat Indonesia.
    """
    scale     = 3
    h, w      = plate_img.shape[:2]
    plate_big = cv2.resize(plate_img, (w * scale, h * scale),
                           interpolation=cv2.INTER_CUBIC)

    try:
        result = ocr.ocr(plate_big, cls=False)
    except Exception as e:
        print(f"[OCR Error] {e}")
        return None

    if not result:
        return None

    # Kumpulkan semua segment dengan posisi X
    items = []
    for page in result:
        if not page:
            continue
        for line in page:
            if not line or len(line) < 2:
                continue
            text_info = line[1]
            if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                raw_text = str(text_info[0])
                conf     = float(text_info[1])
                cleaned  = clean_text(raw_text)
                if len(cleaned) >= 1 and conf > 0.3:
                    box_coords = line[0]
                    x_left = min(pt[0] for pt in box_coords) if box_coords else 0
                    y_top  = min(pt[1] for pt in box_coords) if box_coords else 0
                    items.append({
                        "x": x_left,
                        "y": y_top,
                        "text": cleaned,
                        "conf": conf
                    })

    if not items:
        return None

    # Urutkan kiri ke kanan
    items.sort(key=lambda i: i["x"])

    # Strategi 1: gabungkan semua → validasi langsung
    combined = "".join(i["text"] for i in items)
    if validate_plate(combined):
        return combined

    # Strategi 2: coba tiap segment tunggal (kadang OCR sudah baca 1 baris penuh)
    for item in items:
        if validate_plate(item["text"]):
            return item["text"]

    # Strategi 3: coba kombinasi 2 segment berurutan
    for idx in range(len(items) - 1):
        pair = items[idx]["text"] + items[idx + 1]["text"]
        if validate_plate(pair):
            return pair

    # Tidak ada yang lolos validasi
    return None


# ==========================
# SAVE
# ==========================

def save_plate(frame, box, plate_text):
    x1, y1, x2, y2 = box
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    crop_name = f"{plate_text}_{ts}.jpg"
    cv2.imwrite(os.path.join(SAVE_DIR, crop_name), frame[y1:y2, x1:x2])

    ann = frame.copy()
    cv2.rectangle(ann, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(ann, plate_text, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    frame_name = f"{plate_text}_{ts}_frame.jpg"
    cv2.imwrite(os.path.join(SAVE_DIR, frame_name), ann)
    date = datetime.now().strftime("%Y-%m-%d")
    LOG_FILE = os.path.join(LOG_DIR, f"plates_log_{date}.txt")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
                f"Plate: {plate_text} | "
                f"Crop: {crop_name} | Frame: {frame_name}\n")

    print(f"[SAVED] {plate_text}")


# ==========================
# TRACKER
# ==========================

class PlateTracker:
    def __init__(self):
        self.ocr_buffer   = []
        self.last_box     = None
        self.current_text = ""
        self.displaying   = ""   # teks yang ditampilkan di layar (sebelum valid)

    def is_same_plate(self, box, threshold=0.4):
        if self.last_box is None:
            return False
        return compute_iou(self.last_box, box) >= threshold

    def update(self, box, new_text):
        if not self.is_same_plate(box):
            self.ocr_buffer   = []
            self.current_text = ""
            self.displaying   = ""

        self.last_box = box

        if new_text:
            self.displaying = new_text   # langsung tampil di layar (belum tentu valid)
            self.ocr_buffer.append(new_text)
            if len(self.ocr_buffer) > VOTE_WINDOW:
                self.ocr_buffer.pop(0)
            # Teks confirmed: muncul mayoritas di buffer
            voted = Counter(self.ocr_buffer).most_common(1)[0]
            if voted[1] >= max(2, len(self.ocr_buffer) // 2):
                self.current_text = voted[0]

    def reset(self):
        self.ocr_buffer   = []
        self.last_box     = None
        self.current_text = ""
        self.displaying   = ""


# ==========================
# MAIN LOOP
# ==========================

cap = cv2.VideoCapture(VIDEO_SOURCE)
if not cap.isOpened():
    print(f"[ERROR] Tidak bisa membuka video: {VIDEO_SOURCE}")
    sys.exit(1)

tracker       = PlateTracker()
last_ocr_time = 0
saved_plates  = {}

print("[INFO] Sistem berjalan. Tekan ESC untuk keluar.")
# print(f"[INFO] Output → {SAVE_DIR}/  |  Log → {LOG_FILE}")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARNING] Frame tidak terbaca, menghentikan...")
        break

    detections   = detect_plate(frame)
    current_time = time.time()

    if not detections:
        tracker.reset()
        cv2.putText(frame, "No plate detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        det = max(detections, key=lambda d: d["score"])
        x1, y1, x2, y2 = det["box"]
        x1 = max(0, x1);  y1 = max(0, y1)
        x2 = min(frame.shape[1], x2);  y2 = min(frame.shape[0], y2)

        crop = crop_with_padding(frame, [x1, y1, x2, y2])

        new_text = None
        if crop.size > 0 and current_time - last_ocr_time > OCR_INTERVAL:
            new_text      = run_ocr(crop)
            last_ocr_time = current_time
            if new_text:
                print(f"[OCR] {new_text}")

        tracker.update([x1, y1, x2, y2], new_text)

        plate_text     = tracker.current_text    # sudah lolos voting & validasi
        display_text   = tracker.displaying      # tampil realtime di layar

        # Simpan hanya jika sudah confirmed (lolos voting)
        if plate_text:
            if current_time - saved_plates.get(plate_text, 0) > SAVE_COOLDOWN:
                save_plate(frame, [x1, y1, x2, y2], plate_text)
                saved_plates[plate_text] = current_time

        # Anotasi layar — pakai display_text agar realtime
        color = (0, 255, 0) if plate_text else (0, 200, 255)
        label = f"{display_text} ({det['score']:.2f})" if display_text else f"Reading... ({det['score']:.2f})"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Tampilkan status confirmed di sudut kiri atas
        if plate_text:
            cv2.putText(frame, f"CONFIRMED: {plate_text}", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Plate OCR", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
print(f"[INFO] Selesai. Total plat unik: {len(saved_plates)}")
# print(f"[INFO] Log: {LOG_FILE}")