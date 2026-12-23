import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

# ---------------- Settings ----------------
HERE = Path(__file__).resolve().parent
IMG_DIR = HERE / "dataset" / "images" / "all"
LBL_DIR = HERE / "dataset" / "labels" / "all"
OUT = HERE / "labeling"

PER_VIDEO = 20        # at most this many frames from any one video
TARGET = 300          # total images for the first training round
BATCH = 50            # images per labeling session
EMPTY_KEEP = 10       # a few images with no vehicles (teach the model what "nothing" looks like)
random.seed(7)
# ------------------------------------------

if OUT.exists() and any(OUT.iterdir()):
    raise SystemExit("The 'labeling' folder already exists, so this script will NOT run again.\n"
                     "Re-running could overwrite your corrected labels. Delete the folder yourself "
                     "only if you really want to start over.")


def classes_in(stem):
    f = LBL_DIR / f"{stem}.txt"
    if not f.exists():
        return []
    return [int(l.split()[0]) for l in f.read_text().splitlines() if l.strip()]


def spread(items, k):
    """Pick k items evenly spaced across the list (variety over time)."""
    if len(items) <= k:
        return items
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]


videos, photos = defaultdict(list), []
for p in sorted(IMG_DIR.glob("*.jpg")):
    m = re.match(r"(.+)_(\d{5})$", p.stem)
    (videos[m.group(1)] if m else photos).append(p)

chosen = []
for name, items in videos.items():
    with_boxes = [p for p in items if classes_in(p.stem)]
    chosen += spread(sorted(with_boxes), PER_VIDEO)

# fill the rest with photos: 70% the busiest, 30% random (variety)
need = max(0, TARGET - len(chosen) - EMPTY_KEEP)
photos_with = sorted([p for p in photos if classes_in(p.stem)],
                     key=lambda p: len(classes_in(p.stem)), reverse=True)
top = photos_with[:int(need * 0.7)]
rest = photos_with[int(need * 0.7):]
chosen += top + random.sample(rest, min(len(rest), need - len(top)))

# a few "empty" images as background examples
empties = [p for p in sorted(IMG_DIR.glob("*.jpg")) if not classes_in(p.stem)]
chosen += random.sample(empties, min(len(empties), EMPTY_KEEP))

chosen = list(dict.fromkeys(chosen))              # remove duplicates, keep order
random.shuffle(chosen)                            # mix sources inside each batch

classes_file = HERE / "dataset" / "classes.txt"
for b in range(0, len(chosen), BATCH):
    folder = OUT / f"batch_{b // BATCH + 1:02d}"
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir()
    shutil.copy(classes_file, folder / "classes.txt")
    for p in chosen[b:b + BATCH]:
        shutil.copy(p, folder / "images" / p.name)
        lbl = LBL_DIR / f"{p.stem}.txt"
        shutil.copy(lbl, folder / "labels" / lbl.name) if lbl.exists() else None
    mc = sum(classes_in(p.stem).count(2) for p in chosen[b:b + BATCH])
    print(f"{folder.name}: {len(chosen[b:b + BATCH])} images, {mc} motorcycle drafts")

print(f"\nSelected {len(chosen)} of {len(list(IMG_DIR.glob('*.jpg')))} images -> {OUT}")