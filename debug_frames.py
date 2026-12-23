import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from core import config as C
from core.analyzer import get_model, orientation_of

SAMPLES = 6
CONF = 0.05          # very low on purpose: show everything the model sees
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

if len(sys.argv) > 1:
    video = Path(sys.argv[1])
else:
    vids = [v for v in C.UPLOAD_DIR.iterdir() if v.suffix.lower() in VIDEO_EXT]
    if not vids:
        raise SystemExit("No videos in the uploads folder.")
    video = max(vids, key=lambda p: p.stat().st_mtime)
print("Using:", video.name, "(pass another path as an argument to test a different video)")

cap = cv2.VideoCapture(str(video))
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
ok, first = cap.read()
if not ok:
    raise SystemExit("Could not read the video.")
H0, W0 = first.shape[:2]
orient = orientation_of(W0, H0)
W = C.WIDTH_PORTRAIT if orient == "portrait" else C.WIDTH_LANDSCAPE
H = int(H0 * W / W0)
model, size = get_model(orient, "image")

TRUCK_TALL = getattr(C, "TRUCK_MAX_TALL", 1.3)
EDGE = getattr(C, "EDGE_PX", None)


def reason(name, conf, x1, y1, x2, y2):
    """Returns None if the box is kept, otherwise (short label, explanation)."""
    w, h = x2 - x1, y2 - y1
    if conf < C.MIN_CONF[name]:
        return "conf", f"confidence {conf:.2f} is below {C.MIN_CONF[name]}"
    if w * h < C.MIN_AREA * W * H:
        return "small", "too small"
    cut = EDGE is not None and (x1 <= EDGE or y1 <= EDGE or x2 >= W - EDGE or y2 >= H - EDGE)
    if not cut:
        if h > C.MAX_TALL * w:
            return "tall", "too tall and thin"
        if name in ("bus", "truck") and h > TRUCK_TALL * w:
            return "shape", f"{name} taller than {TRUCK_TALL} x its width"
    return None


tiles, why, kept_total, rej_total = [], Counter(), 0, 0
for k in np.linspace(0.08, 0.92, SAMPLES):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * k))
    ok, f = cap.read()
    if not ok:
        continue
    f = cv2.resize(f, (W, H))
    r = model.predict(f, classes=C.VEHICLES, conf=CONF, imgsz=size, verbose=False)[0]
    for xyxy, c, cf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
        name = model.names[c]
        x1, y1, x2, y2 = map(int, xyxy)
        why_ = reason(name, cf, x1, y1, x2, y2)
        if why_ is None:
            kept_total += 1
            cv2.rectangle(f, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(f, f"{name} {cf:.2f}", (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
        else:
            rej_total += 1
            why[why_[1].split(" ")[0] + " (" + name + ")" if why_[0] != "conf" else f"low confidence ({name})"] += 1
            cv2.rectangle(f, (x1, y1), (x2, y2), (0, 0, 255), 1)
            cv2.putText(f, f"{name} {cf:.2f} X {why_[0]}", (x1, max(y1 - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    tiles.append(f)

cols = 3
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
if sheet.shape[1] > 1800:
    s = 1800 / sheet.shape[1]
    sheet = cv2.resize(sheet, (1800, int(sheet.shape[0] * s)))
out = C.ROOT / "debug_sheet.jpg"
cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])

print(f"\nGreen = kept by the app: {kept_total}   Red = rejected by our filters: {rej_total}")
for k, v in why.most_common():
    print(f"  rejected {v:3d} x {k}")
print("Saved debug_sheet.jpg  (green box = kept, thin red box = rejected, with the reason code)")