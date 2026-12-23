# AI-Based Traffic Management System

A web app that detects, tracks and classifies vehicles in **photos, recorded videos and live camera feeds**, rates how crowded the road is (**LOW / MEDIUM / HIGH**), and saves every analysis to SQLite so it can be reviewed on a dashboard.

Built with Python, Flask, YOLO11, OpenCV, ByteTrack and OpenVINO.

## Screenshots

### Analyzer: live detection with congestion level and stats
![Analyzer](docs/screenshots/analyzer.png)

### Video analysis with live numbers
![Video analysis](docs/screenshots/video.png)

### Session details
![Session stats](docs/screenshots/session-stats.png)

### Dashboard
![Dashboard](docs/screenshots/dashboard.png)

## Features

- **Two input modes:** upload a photo or video, or connect a webcam / phone IP camera.
- **Vehicle detection and classification:** cars, buses, trucks, motorcycles and bicycles.
- **Tracking:** each vehicle gets an ID (ByteTrack), so it is counted once as a *unique vehicle seen*.
- **Congestion estimate:** a weighted traffic load (a bus counts more than a motorcycle), smoothed over time and mapped to LOW, MEDIUM or HIGH.
- **Automatic road area:** the app learns where vehicles drive and ignores parked vehicles and roadside objects when measuring density.
- **Line-crossing counts** by vehicle type and direction, stored in SQLite and shown on the dashboard.
- **Download results:** the detected image, or the detected video with boxes and live numbers burned into every frame.
- **Session history:** open any past session with *View stats* for its picture or video, load graph and numbers. Export CSV from the dashboard.
- **Live camera mode** with a low-power analysis rate, and a full-screen viewer with a live stats panel.

## How it works

```mermaid
flowchart LR
    A[Photo / Video / Camera] --> B[YOLO11n detection]
    B --> C[ByteTrack tracking]
    C --> D[Weighted load + road area]
    C --> E[Line crossings + unique vehicles]
    D --> F[(SQLite)]
    E --> F
    F --> G[Flask web app + dashboard]
```

### How congestion is computed

Load is the sum of the weights of all vehicles inside the road area, averaged over the last 15 readings.

| Vehicle | Weight |
|---|---|
| Bicycle | 0.3 |
| Motorcycle | 0.5 |
| Car | 1.0 |
| Truck | 2.5 |
| Bus | 3.0 |

Default levels: load below 3 is **LOW**, below 7 is **MEDIUM**, otherwise **HIGH**. The right values depend on the camera view, so they are settings (see Configuration).

## Tech stack

| Part | Technology |
|---|---|
| Detection | Ultralytics YOLO11n (COCO classes: bicycle, car, motorcycle, bus, truck) |
| Tracking | ByteTrack (built into Ultralytics), custom settings |
| Speed-up | OpenVINO export (CPU) |
| Video and images | OpenCV |
| Backend | Flask |
| Database | SQLite (WAL mode) |
| Frontend | HTML, CSS and JavaScript (no framework); Chart.js on the dashboard |

## Getting started

Developed and tested on Windows with Python 3.14, CPU only (no GPU needed).

```bash
git clone https://github.com/<MaheshG19>/Traffic_Analysis.git
cd ai-traffic-management-system

python -m venv .venv
.venv\Scripts\activate            # Windows PowerShell
# source .venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
python setup_models.py            # downloads YOLO11n and exports portrait + landscape OpenVINO models
python app.py
```

Open **http://127.0.0.1:5000**.

If you skip `setup_models.py`, the app still runs on the standard PyTorch model, only slower.

### Using the app

1. **Upload:** drop in a photo or video and press *Analyze*. Videos play live while the numbers update. When it finishes, or when you press *Stop*, a download button appears.
2. **Live camera:** enter `0` for the built-in webcam, or the address a phone IP-camera app shows (`http://...` or `rtsp://...`).
3. **Sessions:** every run appears in the table. *View stats* opens its details; the dashboard at `/dashboard` shows charts across sessions.

## Configuration

All settings are in `core/config.py`.

| Setting | What it does |
|---|---|
| `CAMERA` | `"fixed"` (CCTV, bridge, tripod) or `"moving"` (handheld, dashcam). Moving mode turns off road learning and the counting line and analyzes every frame |
| `SKIP` | Analyze every Nth frame of an uploaded video (higher is faster) |
| `LIVE_INTERVAL_SEC` | Seconds between analyses on a live camera |
| `MIN_CONF` | Minimum confidence per vehicle class |
| `ROI_MODE`, `ROI_PAD` | Road area: `"auto"`, `"manual"` or `"off"`, and how far the learned area is expanded |
| `LINE_MODE`, `LINE_POS` | Counting line: `"auto"`, `"fixed"` or `"off"`, and its position |
| `WEIGHT`, `LOW_MAX`, `MEDIUM_MAX` | Density weights and the thresholds between LOW, MEDIUM and HIGH |

`python suggest_thresholds.py` proposes thresholds from your saved sessions.

## Performance

Measured on an AMD Ryzen 3 3200U laptop with 4 GB RAM, CPU only:

| Model format | Time per frame |
|---|---|
| PyTorch | 221 ms |
| OpenVINO | 122 ms (**1.8x faster**) |

Other speed settings: frames are analyzed at a reduced working width, uploaded videos skip frames, and live cameras are analyzed about twice per second.

## Evaluation and known limitations

**Motorcycle detection from high camera angles is the main weakness.** To test it, I labeled 150 images (about 3,000 boxes) and measured on a held-out set of **28 images with 200 motorcycles** from videos not used in training:

| Model | Confidence | Motorcycle recall | Motorcycle precision |
|---|---|---|---|
| Stock YOLO11n | 0.25 | 30% | 85% |
| Stock YOLO11n | 0.10 | 45% | 65% |
| Fine-tuned, run 1 | 0.10 | 42% | 75% |
| Fine-tuned, run 2 | 0.10 | 44% | 71% |

Fine-tuning on this small, varied dataset did **not** improve recall on unseen videos, and bus and truck recall got worse because of thin training data. The app therefore keeps the stock model with a lower motorcycle confidence threshold (0.10). Consequences:

- Density can be **under-reported** on roads full of two-wheelers filmed from above.
- **Auto-rickshaws** are not a COCO class, so they are labeled truck, car or motorcycle inconsistently.
- Vehicles hidden behind barriers and very small distant vehicles are often missed.
- Only one analysis runs at a time (by design, to save memory).

Improvement ideas: a lower camera angle, or fine-tuning on frames from a single fixed camera.

## Project structure

```
.
├── app.py                  # Flask routes, streaming, downloads
├── setup_models.py         # exports OpenVINO models (portrait + landscape)
├── requirements.txt
├── core/
│   ├── config.py           # all settings
│   ├── analyzer.py         # detection, tracking, density, recording
│   ├── db.py               # SQLite storage
│   └── reports.py          # dashboard queries
├── templates/
│   ├── index.html          # analyzer page
│   └── dashboard.html      # charts
├── docs/screenshots/       # README images
└── (optional experiment tools)
    ├── prepare_dataset.py  # extract frames + draft labels
    ├── make_batches.py     # pick varied images for labeling
    ├── collect_labels.py   # gather corrected labels
    ├── check_labels.py     # label sanity check and picture sheet
    ├── split_dataset.py    # train/validation split for training
    ├── debug_frames.py     # show why detections are kept or rejected
    └── suggest_thresholds.py
```

Folders created at runtime (git-ignored): `uploads/`, `static/results/`, `traffic.db`.

## Database

| Table | Holds |
|---|---|
| `sessions` | One row per run: source, duration, seen total, average and peak load, time at each level, saved result file |
| `stats` | A reading every 2 seconds: vehicle counts by type, on-road count, load, density level |
| `crossings` | One row per vehicle that crossed the counting line, with direction |

## Privacy and security

- The server listens on `127.0.0.1` only. Don't expose it to the internet without adding authentication.
- Uploads, results and the database stay on your machine and are excluded from git. Don't commit footage that shows identifiable people or license plates.
- Network-camera addresses (which can contain passwords) are never stored.

## Roadmap

- Fine-tune on one fixed camera view to measure the gain there
- Add an auto-rickshaw class
- Camera-type selector in the interface
- Login, and Docker packaging for deployment

## Acknowledgements

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [OpenCV](https://opencv.org/), [Flask](https://flask.palletsprojects.com/), [OpenVINO](https://docs.openvino.ai/) and ByteTrack.



## Author

<Mahesh> · <https://www.linkedin.com/in/maheshgaigol9>

## Known limitations

Motorcycle detection from high, top-down camera angles is the main weakness. On a held-out set of 28 images (200 motorcycles) from videos not used in any training, the stock YOLO11n model found about 45% of motorcycles at confidence 0.10 (65% precision) and 30% at 0.25 (85% precision). I labeled 150 images (about 3,000 boxes) and fine-tuned the model twice with different training settings. Neither run improved motorcycle recall on unseen videos, and bus/truck recall got worse because of thin training data. I kept the stock model with a lower motorcycle threshold. Density is therefore under-reported for two-wheeler-heavy roads from high angles. Planned improvements: a lower camera angle, or fine-tuning on frames from a single fixed camera.