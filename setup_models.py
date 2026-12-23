import os
import shutil
from pathlib import Path
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
os.chdir(HERE)

# Portrait model (you already have this from Phase 3)
if not (HERE / "yolo11n_openvino_model").exists():
    print("Exporting portrait model...")
    YOLO("yolo11n.pt").export(format="openvino", imgsz=[640, 384])
else:
    print("Portrait model already exists.")

# Landscape model: a renamed copy, so the export folder gets its own name
land = HERE / "yolo11n_land.pt"
if not (HERE / "yolo11n_land_openvino_model").exists():
    print("Exporting landscape model...")
    if not (HERE / "yolo11n.pt").exists():
        YOLO("yolo11n.pt")                       # downloads the weights
    shutil.copy(HERE / "yolo11n.pt", land)
    YOLO(str(land)).export(format="openvino", imgsz=[384, 640])
else:
    print("Landscape model already exists.")

print("Done.")