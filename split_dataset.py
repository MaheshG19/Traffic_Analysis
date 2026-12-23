import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_IMG = HERE / "dataset_final" / "images"
SRC_LBL = HERE / "dataset_final" / "labels"
OUT = HERE / "dataset_yolo"
VAL_SHARE = 0.18           # about 18% of images are kept for testing
NAMES = ["bicycle", "car", "motorcycle", "bus", "truck"]
random.seed(11)

images = sorted(SRC_IMG.glob("*.jpg"))
if len(images) < 100:
    print(f"Warning: only {len(images)} images. Training works best with 150 or more.")

# group frames by source video (photos are their own group)
groups = defaultdict(list)
for p in images:
    m = re.match(r"(.+)_\d{5}$", p.stem)
    groups[m.group(1) if m else p.stem].append(p)

# put whole groups into validation until we reach the target share
keys = list(groups)
random.shuffle(keys)
val_keys, count = set(), 0
for k in keys:
    if count >= VAL_SHARE * len(images):
        break
    val_keys.add(k)
    count += len(groups[k])

if OUT.exists():
    shutil.rmtree(OUT)                       # derived data: safe to rebuild every time
for sub in ("images/train", "images/val", "labels/train", "labels/val"):
    (OUT / sub).mkdir(parents=True)

boxes = {"train": Counter(), "val": Counter()}
n = Counter()
for k, items in groups.items():
    split = "val" if k in val_keys else "train"
    for p in items:
        shutil.copy(p, OUT / "images" / split / p.name)
        lbl = SRC_LBL / f"{p.stem}.txt"
        text = lbl.read_text() if lbl.exists() else ""
        (OUT / "labels" / split / f"{p.stem}.txt").write_text(text)
        n[split] += 1
        for line in text.splitlines():
            if line.strip():
                boxes[split][NAMES[int(line.split()[0])]] += 1

# config file for Google Colab (the folder will be /content/dataset_yolo there)
(OUT / "data.yaml").write_text(
    "path: /content/dataset_yolo\n"
    "train: images/train\n"
    "val: images/val\n"
    "names:\n" + "".join(f"  {i}: {nm}\n" for i, nm in enumerate(NAMES)))

print(f"train: {n['train']} images | val: {n['val']} images")
print("train boxes:", {k: boxes['train'][k] for k in NAMES})
print("val boxes  :", {k: boxes['val'][k] for k in NAMES})
if boxes["val"]["motorcycle"] < 30:
    print("\nWarning: very few motorcycles in validation. The test score will be unreliable.")

zip_path = shutil.make_archive(str(HERE / "dataset_yolo"), "zip", OUT)
print(f"\nCreated: {zip_path}")
print("Upload this zip to Google Colab in the next step.")