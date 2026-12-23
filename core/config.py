from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = ROOT / "uploads"
RESULT_DIR = ROOT / "static" / "results"
TRACKER_FILE = ROOT / "traffic_bytetrack.yaml"
LEARNED_FILE = ROOT / "learned_roi.json"
for d in (UPLOAD_DIR, RESULT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- models ----
MODEL_PORTRAIT = ROOT / "yolo11n_openvino_model"
MODEL_LANDSCAPE = ROOT / "yolo11n_land_openvino_model"
SIZE_PORTRAIT = [640, 384]          # [height, width]
SIZE_LANDSCAPE = [384, 640]
WIDTH_PORTRAIT = 540                # frames are shrunk to this width
WIDTH_LANDSCAPE = 640

# ---- speed ----
SKIP = 2                            # uploaded video: analyze every 2nd frame
LIVE_INTERVAL_SEC = 0.5             # live camera: one analysis every 0.5 s
JPEG_QUALITY = 70
SAMPLE_EVERY_SEC = 2.0              # database: one stats row per 2 s

# ---- detection ----
VEHICLES = [1, 2, 3, 5, 7]          # bicycle, car, motorcycle, bus, truck
MIN_HITS = 4
MIN_CONF = {"bicycle": 0.25, "car": 0.30, "motorcycle": 0.10,
            "bus": 0.30, "truck": 0.30}
MIN_AREA = 0.0003
MAX_TALL = 2.5

# ---- road area (the blue outline) ----
ROI_MODE = "auto"                   # "auto" = learn it, "manual" = ROI_FRACTIONS, "off" = whole picture
ROI_FRACTIONS = [(0.40, 0.04), (0.85, 0.04), (1.00, 0.30),
                 (1.00, 1.00), (0.28, 1.00), (0.45, 0.55), (0.40, 0.30)]
ROI_PAD = 0.12                      # make the learned area bigger (fraction of width): 0.06 / 0.12 / 0.20
ROI_FOOT = 0.6                      # share of each vehicle (from the bottom up) used to learn the road
LEARN_MIN_RUNS = 40
LEARN_MAX_RUNS = 150
MOVE_PX = 25
MIN_MOVING = 4

# ---- counting line (the red line) ----
LINE_MODE = "off"                  # "auto" = fit to the road, "fixed" = LINE_Y across the picture, "off" = none
LINE_POS = 0.6                      # auto: how far down the road the line sits (0 far end, 1 near end)
LINE_Y = 0.55                       # fixed mode: height as a fraction of the picture

# ---- density ----
WEIGHT = {"bicycle": 0.3, "motorcycle": 0.5, "car": 1.0, "bus": 3.0, "truck": 2.5}
LOW_MAX = 4.0                       # load below this -> LOW
MEDIUM_MAX = 6.0                    # below this -> MEDIUM, otherwise HIGH
SMOOTH = 15
STOP_PX = 8


def level_from_load(load):
    return "LOW" if load < LOW_MAX else "MEDIUM" if load < MEDIUM_MAX else "HIGH"


# tracker settings file
TRACKER_FILE.write_text(
    "tracker_type: bytetrack\n"
    "track_high_thresh: 0.25\n"
    "track_low_thresh: 0.10\n"
    "new_track_thresh: 0.10\n"
    "track_buffer: 60\n"
    "match_thresh: 0.8\n"
    "fuse_score: True\n"
)

# ---- added by apply_fix.py ----
CAMERA = "moving"            # "fixed" (CCTV, bridge, tripod) or "moving" (handheld, dashcam, rickshaw)
TRUCK_MAX_TALL = 2.0        # bus/truck: reject boxes taller than this x their width (was 1.3)
EDGE_PX = 6                 # a box touching the picture edge is a vehicle cut off by the frame

if CAMERA == "moving":
    SKIP = 1                # analyze every frame: the picture changes too fast to skip

TRACKER_FILE.write_text(
    "tracker_type: bytetrack\n"
    "track_high_thresh: 0.25\n"
    "track_low_thresh: 0.10\n"
    "new_track_thresh: 0.10\n"
    "track_buffer: 60\n"
    f"match_thresh: {0.9 if CAMERA == 'moving' else 0.8}\n"
    "fuse_score: True\n"
)
