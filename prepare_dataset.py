import re
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------- Settings ----------------
HERE = Path(__file__).resolve().parent
RAW_VIDEOS = HERE / "raw_videos"
RAW_IMAGES = HERE / "raw_images"
IMG_DIR = HERE / "dataset" / "images" / "all"
LBL_DIR = HERE / "dataset" / "labels" / "all"

EVERY = 12             # take 1 frame out of every 12 from a video
MAX_SIDE = 1280        # shrink bigger pictures (keeps files small)
MIN_DIFF = 4.0         # skip frames too similar to the previous saved one
MIN_SHARP = 30.0       # skip blurry frames
PRELABEL_CONF = 0.20   # draft-label confidence (low = more drafts, you delete wrong ones)
DRAFT_MODEL = "yolo11s.pt"      # slightly better than nano for drafting; used once only

# our 5 classes, in this order (this order is permanent once you start training)
NAMES = ["bicycle", "car", "motorcycle", "bus", "truck"]
COCO_TO_OURS = {1: 0, 2: 1, 3: 2, 5: 3, 7: 4}     # YOLO's built-in IDs -> ours

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# ------------------------------------------

for d in (RAW_VIDEOS, RAW_IMAGES, IMG_DIR, LBL_DIR):
    d.mkdir(parents=True, exist_ok=True)


def clean(stem):
    return re.sub(r"[^A-Za-z0-9_-]", "_", stem)[:40]


def shrink(img):
    h, w = img.shape[:2]
    s = MAX_SIDE / max(h, w)
    return cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img


# ---------- 1. frames from videos ----------
saved_frames = 0
for v in sorted(RAW_VIDEOS.iterdir()):
    if v.suffix.lower() not in VIDEO_EXT or v.name.startswith("out_"):
        continue
    cap = cv2.VideoCapture(str(v))
    i, prev, n = 0, None, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % EVERY == 0:
            gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (32, 32)).astype(np.float32)
            sharp = cv2.Laplacian(cv2.resize(gray, (640, int(640 * gray.shape[0] / gray.shape[1]))),
                                  cv2.CV_64F).var()
            if sharp >= MIN_SHARP and (prev is None or np.abs(small - prev).mean() >= MIN_DIFF):
                out = IMG_DIR / f"{clean(v.stem)}_{i:05d}.jpg"
                if not out.exists():
                    cv2.imwrite(str(out), shrink(f), [cv2.IMWRITE_JPEG_QUALITY, 92])
                prev, n = small, n + 1
        i += 1
    cap.release()
    saved_frames += n
    print(f"{v.name}: {n} frames kept")

# ---------- 2. photos ----------
saved_photos = 0
for p in sorted(RAW_IMAGES.iterdir()):
    if p.suffix.lower() not in IMAGE_EXT:
        continue
    img = cv2.imread(str(p))
    if img is None:
        print("Could not read:", p.name)
        continue
    out = IMG_DIR / f"{clean(p.stem)}.jpg"
    if not out.exists():
        cv2.imwrite(str(out), shrink(img), [cv2.IMWRITE_JPEG_QUALITY, 92])
    saved_photos += 1

images = sorted(IMG_DIR.glob("*.jpg"))
if not images:
    raise SystemExit("No images found. Put videos in raw_videos\\ and photos in raw_images\\, then run again.")
print(f"\nImages ready: {len(images)} ({saved_frames} from videos, {saved_photos} photos)")

# ---------- 3. draft labels ----------
(HERE / "dataset" / "classes.txt").write_text("\n".join(NAMES) + "\n")
model = YOLO(DRAFT_MODEL)
totals = [0] * len(NAMES)
made = 0
for n, p in enumerate(images, 1):
    lbl = LBL_DIR / f"{p.stem}.txt"
    if lbl.exists():                      # NEVER overwrite labels you already corrected
        continue
    r = model.predict(str(p), classes=list(COCO_TO_OURS), conf=PRELABEL_CONF,
                      imgsz=960, verbose=False)[0]
    lines = []
    for c, (x, y, w, h) in zip(r.boxes.cls.int().tolist(), r.boxes.xywhn.tolist()):
        k = COCO_TO_OURS[c]
        totals[k] += 1
        lines.append(f"{k} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
    lbl.write_text("\n".join(lines) + ("\n" if lines else ""))
    made += 1
    if n % 20 == 0:
        print(f"  drafted {n}/{len(images)}")

print(f"\nDraft labels written for {made} images -> {LBL_DIR}")
print("Draft boxes by class:", {NAMES[i]: totals[i] for i in range(len(NAMES))})
print("Class list saved to dataset\\classes.txt")