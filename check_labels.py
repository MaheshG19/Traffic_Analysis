import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
FINAL = HERE / "dataset_final"
BATCH = HERE / "labeling" / "batch_01"          # change to batch_02 etc. later
NAMES = ["bicycle", "car", "motorcycle", "bus", "truck"]
COLORS = {0: (255, 0, 255), 1: (0, 200, 0), 2: (0, 255, 255), 3: (255, 128, 0), 4: (0, 0, 255)}  # BGR
SKIP = {"labels.txt", "classes.txt"}


def count(folder, stems):
    c = Counter()
    for f in folder.glob("*.txt"):
        if f.name.lower() in SKIP or f.stem not in stems:
            continue
        for line in f.read_text().splitlines():
            p = line.split()
            if len(p) == 5 and p[0].isdigit() and int(p[0]) < len(NAMES):
                c[NAMES[int(p[0])]] += 1
    return c


stems = {p.stem for p in (BATCH / "images").glob("*.jpg")}
draft = count(BATCH / "labels", stems)
fixed = count(FINAL / "labels", stems)

print(f"\n{'class':12s} {'draft':>6s} {'yours':>6s}")
for n in NAMES:
    print(f"{n:12s} {draft[n]:>6d} {fixed[n]:>6d}")

# picture sheet: 6 random images with boxes, colored by class
imgs = sorted((FINAL / "images").glob("*.jpg"))
tiles = []
for p in random.sample(imgs, min(6, len(imgs))):
    img = cv2.imread(str(p))
    h, w = img.shape[:2]
    lbl = FINAL / "labels" / f"{p.stem}.txt"
    for line in lbl.read_text().splitlines():
        k, x, y, bw, bh = line.split()
        k = int(k)
        x1, y1 = int((float(x) - float(bw) / 2) * w), int((float(y) - float(bh) / 2) * h)
        x2, y2 = int((float(x) + float(bw) / 2) * w), int((float(y) + float(bh) / 2) * h)
        t = max(2, w // 400)
        cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[k], t)
        cv2.putText(img, NAMES[k], (x1, max(y1 - 4, 14)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, w / 1800), COLORS[k], t)
    s = min(640 / w, 400 / h)
    small = cv2.resize(img, (int(w * s), int(h * s)))
    tile = np.zeros((400, 640, 3), np.uint8)
    tile[:small.shape[0], :small.shape[1]] = small
    tiles.append(tile)

while len(tiles) % 2:
    tiles.append(np.zeros((400, 640, 3), np.uint8))
rows = [np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]
cv2.imwrite(str(HERE / "check_sheet.jpg"), np.vstack(rows))
print("\nSaved check_sheet.jpg (pink=bicycle, green=car, yellow=motorcycle, orange=bus, red=truck)")