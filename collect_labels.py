import shutil
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "labeling"
FINAL = HERE / "dataset_final"
NAMES = ["bicycle", "car", "motorcycle", "bus", "truck"]
MIN_FRACTION = 0.8        # a batch is accepted if at least this share of images has a label file
SKIP_FILES = {"labels.txt", "classes.txt"}

(FINAL / "images").mkdir(parents=True, exist_ok=True)
(FINAL / "labels").mkdir(parents=True, exist_ok=True)

totals, n_images, bad = Counter(), 0, 0
for b in sorted(OUT.glob("batch_*")):
    fixed = b / "labels_fixed"
    images = sorted((b / "images").glob("*.jpg"))
    if not fixed.exists():
        print(f"{b.name}: not labeled yet, skipped")
        continue

    # search inside subfolders too, ignore upper/lower case
    found = {f.stem.lower(): f for f in fixed.rglob("*.txt") if f.name.lower() not in SKIP_FILES}
    have = sum(p.stem.lower() in found for p in images)

    if have < MIN_FRACTION * len(images):
        print(f"{b.name}: only {have}/{len(images)} label files matched. Skipped.")
        if have == 0:
            everything = [f for f in fixed.rglob("*") if f.is_file()]
            kinds = Counter(f.suffix.lower() or "(no extension)" for f in everything)
            print(f"   Files inside labels_fixed: {dict(kinds)}")
            print(f"   Example label files : {[f.name for f in list(found.values())[:3]]}")
            print(f"   Example image names : {[p.stem for p in images[:3]]}")
            if not found:
                print("   No usable .txt files found. Is the export in YOLO format?")
        continue

    for p in images:
        lines = []
        f = found.get(p.stem.lower())
        if f:
            for line in f.read_text().splitlines():
                parts = line.split()
                try:
                    ok = (len(parts) == 5 and 0 <= int(parts[0]) < len(NAMES)
                          and all(0 <= float(v) <= 1 for v in parts[1:]))
                except ValueError:
                    ok = False
                if ok:
                    lines.append(line.strip())
                    totals[NAMES[int(parts[0])]] += 1
                else:
                    bad += 1
        shutil.copy(p, FINAL / "images" / p.name)
        (FINAL / "labels" / f"{p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_images += 1
    print(f"{b.name}: collected {len(images)} images ({len(images) - have} had no boxes = background)")

print(f"\nTotal labeled images ready: {n_images}")
print("Boxes by class:", {n: totals[n] for n in NAMES})
if bad:
    print(f"Skipped {bad} invalid label lines")