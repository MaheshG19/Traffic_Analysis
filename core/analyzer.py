import json
import threading
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from . import config as C
from .db import TrafficDB

LOCK = threading.Lock()          # only one thread talks to a model at a time
_models = {}
LEVEL_COLOR = {"LOW": (0, 200, 0), "MEDIUM": (0, 165, 255), "HIGH": (0, 0, 255)}  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


def orientation_of(w, h):
    return "portrait" if h > w else "landscape"


def get_model(orientation, purpose):
    """Load (once) the right model. 'video' and 'image' get separate copies
    so tracking state never mixes with single-photo detection."""
    key = (orientation, purpose)
    folder = C.MODEL_PORTRAIT if orientation == "portrait" else C.MODEL_LANDSCAPE
    if key not in _models:
        if Path(folder).exists():
            _models[key] = YOLO(str(folder), task="detect")
        else:
            print(f"[warning] {folder.name} not found - using the slower standard model. "
                  f"Run setup_models.py")
            _models[key] = YOLO("yolo11n.pt")
    size = C.SIZE_PORTRAIT if orientation == "portrait" else C.SIZE_LANDSCAPE
    return _models[key], size


def accept(name, conf, w, h, W, H, box=None):
    """Filters that remove false detections. Vehicles cut off by the picture edge skip the shape rules."""
    if conf < C.MIN_CONF[name]:
        return False
    if w * h < C.MIN_AREA * W * H:
        return False
    cut = False
    if box is not None:
        x1, y1, x2, y2 = box
        cut = x1 <= C.EDGE_PX or y1 <= C.EDGE_PX or x2 >= W - C.EDGE_PX or y2 >= H - C.EDGE_PX
    if not cut:
        if h > C.MAX_TALL * w:
            return False
        if name in ("bus", "truck") and h > C.TRUCK_MAX_TALL * w:
            return False
    return True


class Analyzer:
    """One analysis run (one video or one live camera period)."""

    def __init__(self, frame_w, frame_h, source_type, source_name, fps,
                 record_stem=None, record_fps=None, total_sec=None):
        self.orientation = orientation_of(frame_w, frame_h)
        self.model, self.size = get_model(self.orientation, "video")
        with LOCK:
            self.model.predictor = None          # fresh tracker for this run

        self.w = C.WIDTH_PORTRAIT if self.orientation == "portrait" else C.WIDTH_LANDSCAPE
        self.h = int(frame_h * self.w / frame_w)
        self.fps = fps
        self.total_sec = total_sec

        self.db = TrafficDB()
        self.session_id = self.db.start_session(source_type, source_name)

        self.counted, self.last_y, self.seen = set(), {}, {}
        self.hits = defaultdict(int)
        self.history = defaultdict(lambda: deque(maxlen=15))
        self.down, self.up = Counter(), Counter()          # still counted and saved, just not shown

        self.loads = deque(maxlen=C.SMOOTH)
        self.level_samples = Counter()
        self.load_sum, self.load_n, self.load_peak = 0.0, 0, 0.0
        self.on_road, self.stopped, self.load, self.level = 0, 0, 0.0, "LOW"
        self.types = Counter()

        # counting line: starts as the fixed default, auto mode refits it once the road is known
        self.line_y = int(C.LINE_Y * self.h)
        self.line_x1, self.line_x2 = 0, self.w
        self.line_ready = C.CAMERA != "moving" and (C.LINE_MODE == "fixed" or (C.LINE_MODE == "auto" and C.ROI_MODE == "off"))

        # road area
        self.roi = None
        self.learn_active = C.ROI_MODE == "auto" and C.CAMERA != "moving"
        self.learn_runs = 0
        self.learn_boxes = defaultdict(list)
        if C.ROI_MODE == "manual" and C.CAMERA != "moving":
            self._set_roi(np.array([(int(x * self.w), int(y * self.h))
                                    for x, y in C.ROI_FRACTIONS], dtype=np.int32))

        # recording of the detected video (uploads only)
        self.writer, self.record_path, self.record_kind, self.frames_written = None, None, None, 0
        if record_stem:
            self._open_writer(record_stem, record_fps or 10)

        self.last_sample = -C.SAMPLE_EVERY_SEC
        self.t, self.ms, self.frames = 0.0, 0.0, 0
        self.finished, self.summary = False, None

    # ---------- recording ----------
    def _open_writer(self, stem, fps):
        """Best format first: H.264 .mp4 (plays everywhere), then .webm (plays in browsers),
        then MPEG-4 .mp4 (plays in VLC and Windows players, not inside a browser)."""
        options = [("avc1", ".mp4", "video"), ("VP80", ".webm", "video"), ("mp4v", ".mp4", "video_vlc")]
        if getattr(C, "VIDEO_FORMAT", "auto") == "mp4":
            options = [options[0], options[2]]
        for codec, ext, kind in options:
            path = Path(str(stem) + ext)
            w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (self.w, self.h))
            if w.isOpened():
                self.writer, self.record_path, self.record_kind = w, path, kind
                return
            w.release()
            path.unlink(missing_ok=True)

    # ---------- road area and counting line ----------
    def _set_roi(self, poly):
        self.roi = poly
        if C.LINE_MODE != "auto":
            return
        mask = np.zeros((self.h, self.w), np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        rows = np.where(mask.any(axis=1))[0]
        if len(rows) == 0:
            self.line_ready = True
            return
        y = int(rows.min() + C.LINE_POS * (rows.max() - rows.min()))
        cols = np.where(mask[y] > 0)[0]
        if len(cols) > 0:
            self.line_y, self.line_x1, self.line_x2 = y, int(cols.min()), int(cols.max())
        self.line_ready = True

    def _learn_roi(self):
        """Build the road area from where moving vehicles have been driving."""
        mask = np.zeros((self.h, self.w), np.uint8)
        moving = 0
        for boxes in self.learn_boxes.values():
            if len(boxes) < 4:
                continue
            feet = [((b[0] + b[2]) // 2, b[3]) for b in boxes]
            moved = max(abs(feet[-1][0] - feet[0][0]), abs(feet[-1][1] - feet[0][1]))
            if moved < C.MOVE_PX:                 # parked -> ignore
                continue
            moving += 1
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(mask, (x1, int(y2 - C.ROI_FOOT * (y2 - y1))), (x2, y2), 255, -1)
        if moving < C.MIN_MOVING:
            return None
        pad = max(3, int(C.ROI_PAD * self.w))
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))
        pts = cv2.findNonZero(mask)
        if pts is None:
            return None
        hull = cv2.convexHull(pts)
        hull = cv2.approxPolyDP(hull, 0.01 * cv2.arcLength(hull, True), True)
        return hull.reshape(-1, 2).astype(np.int32)

    def _update_roi_learning(self):
        if not self.learn_active:
            return
        self.learn_runs += 1
        if self.learn_runs >= C.LEARN_MIN_RUNS:
            found = self._learn_roi()
            if found is not None:
                self.learn_active = False
                self._set_roi(found)
                fractions = [[round(float(x) / self.w, 3), round(float(y) / self.h, 3)]
                             for x, y in found]
                C.LEARNED_FILE.write_text(json.dumps(fractions))
            elif self.learn_runs >= C.LEARN_MAX_RUNS:
                self.learn_active = False
                if C.LINE_MODE != "off":
                    self.line_ready = True

    # ---------- one frame ----------
    def process(self, frame, t):
        started = time.time()
        self.t = t
        frame = cv2.resize(frame, (self.w, self.h))

        with LOCK:
            r = self.model.track(frame, persist=True, tracker=str(C.TRACKER_FILE),
                                 classes=C.VEHICLES, conf=0.10, imgsz=self.size,
                                 verbose=False)[0]

        vehicles = self._handle(r)
        self._update_roi_learning()
        self._update_density(vehicles)

        if t - self.last_sample >= C.SAMPLE_EVERY_SEC:
            self.db.log_stat(self.session_id, t, self.types, self.on_road,
                             self.stopped, self.load, self.level)
            self.last_sample = t

        self.frames += 1
        ms = (time.time() - started) * 1000
        self.ms = ms if self.ms == 0 else 0.8 * self.ms + 0.2 * ms

        out = self._draw(frame, vehicles)
        if self.writer is not None:
            self.writer.write(out)
            self.frames_written += 1
        return out

    def _handle(self, r):
        vehicles = []
        if r.boxes.id is None:
            return vehicles
        for xyxy, tid, c, cf in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                    r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
            name = self.model.names[c]
            x1, y1, x2, y2 = map(int, xyxy)
            if not accept(name, cf, x2 - x1, y2 - y1, self.w, self.h, (x1, y1, x2, y2)):
                continue
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            if self.learn_active:
                self.learn_boxes[tid].append((x1, y1, x2, y2))

            if self.line_ready and tid in self.last_y and tid not in self.counted:
                prev = self.last_y[tid]
                if self.line_x1 <= cx <= self.line_x2:
                    if prev < self.line_y <= cy:
                        self.counted.add(tid)
                        self.down[name] += 1
                        self.db.log_crossing(self.session_id, self.t, tid, name, "down")
                    elif prev > self.line_y >= cy:
                        self.counted.add(tid)
                        self.up[name] += 1
                        self.db.log_crossing(self.session_id, self.t, tid, name, "up")
            self.last_y[tid] = cy

            self.hits[tid] += 1
            if self.hits[tid] == C.MIN_HITS and tid not in self.seen:
                self.seen[tid] = name

            inside = True
            if self.roi is not None:
                inside = cv2.pointPolygonTest(self.roi, (float(cx), float(y2)), False) >= 0

            hist = self.history[tid]
            hist.append((cx, cy))
            stopped = False
            if len(hist) == hist.maxlen:
                xs, ys = [p[0] for p in hist], [p[1] for p in hist]
                stopped = max(max(xs) - min(xs), max(ys) - min(ys)) < C.STOP_PX

            vehicles.append((tid, name, x1, y1, x2, y2, inside, stopped))
        return vehicles

    def _update_density(self, vehicles):
        on_road = [v for v in vehicles if v[6]]
        load = sum(C.WEIGHT[v[1]] for v in on_road)
        self.loads.append(load)
        self.load = sum(self.loads) / len(self.loads)
        self.level = C.level_from_load(self.load)
        self.on_road = len(on_road)
        self.stopped = sum(1 for v in on_road if v[7])
        self.types = Counter(v[1] for v in on_road)
        self.level_samples[self.level] += 1
        self.load_sum += self.load
        self.load_n += 1
        self.load_peak = max(self.load_peak, self.load)

    def _draw(self, frame, vehicles):
        W = self.w
        if self.roi is not None:
            cv2.polylines(frame, [self.roi], True, (255, 100, 0), 2)
        if self.line_ready and C.LINE_MODE != "off":
            cv2.line(frame, (self.line_x1, self.line_y), (self.line_x2, self.line_y), (0, 0, 255), 2)
        for tid, name, x1, y1, x2, y2, inside, stopped in vehicles:
            if not inside:
                color, thick = (150, 150, 150), 1
            elif name in ("motorcycle", "bicycle"):
                color, thick = (0, 255, 255), 2
            else:
                color, thick = (0, 255, 0), 2
            if name == "motorcycle":                       # drawing only: include the rider
                y1 = max(0, y1 - int(0.5 * (y2 - y1)))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
            cv2.putText(frame, f"#{tid} {name}" + (" STOP" if stopped and inside else ""),
                        (x1, max(y1 - 6, 12)), FONT, 0.45, color, 1)

        # numbers burned into the picture (they are also in the downloaded video)
        avg = self.load_sum / self.load_n if self.load_n else 0.0
        cv2.rectangle(frame, (0, 0), (W, 62), (0, 0, 0), -1)
        cv2.putText(frame, f"Load {self.load:.1f}   Avg {avg:.1f}   On road {self.on_road}   "
                           f"Seen {len(self.seen)}", (8, 20), FONT, 0.5, (255, 255, 255), 1)
        cv2.rectangle(frame, (8, 28), (W - 8, 56), LEVEL_COLOR[self.level], -1)
        label = f"DENSITY: {self.level}" + ("  (learning road...)" if self.learn_active else "")
        cv2.putText(frame, label, (14, 49), FONT, 0.65, (255, 255, 255), 2)
        return frame

    # ---------- reporting ----------
    def snapshot(self):
        avg = self.load_sum / self.load_n if self.load_n else 0.0
        progress = min(100, round(100 * self.t / self.total_sec)) if self.total_sec else None
        return {
            "session_id": self.session_id, "t": round(self.t, 1), "progress": progress,
            "learning": self.learn_active, "density": self.level,
            "load": round(self.load, 1), "avg_load": round(avg, 1), "peak_load": round(self.load_peak, 1),
            "on_road": self.on_road, "stopped": self.stopped, "seen": len(self.seen),
            "on_road_types": dict(self.types),
            "low_max": C.LOW_MAX, "medium_max": C.MEDIUM_MAX,
            "ms_per_frame": round(self.ms),
            "fps": round(1000 / self.ms, 1) if self.ms else 0,
        }

    def finish(self):
        if self.finished:
            return
        self.finished = True
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.record_path is not None and self.frames_written == 0:
            Path(self.record_path).unlink(missing_ok=True)
            self.record_path = None
        total = sum(self.level_samples.values()) or 1
        self.summary = {
            "duration_sec": round(self.t, 1),
            "down_total": sum(self.down.values()), "up_total": sum(self.up.values()),
            "seen_total": len(self.seen),
            "avg_load": round(self.load_sum / self.load_n, 2) if self.load_n else 0,
            "peak_load": round(self.load_peak, 2),
            "low_pct": round(100 * self.level_samples["LOW"] / total, 1),
            "medium_pct": round(100 * self.level_samples["MEDIUM"] / total, 1),
            "high_pct": round(100 * self.level_samples["HIGH"] / total, 1),
        }
        self.db.end_session(self.session_id, self.summary)
        if self.record_path is not None:
            self.db.set_result(self.session_id, Path(self.record_path).name, self.record_kind)
        self.db.close()


def analyze_image(src, dst):
    """Detect vehicles in one photo (no tracking), save the annotated copy, log to the database."""
    img = cv2.imread(str(src))
    if img is None:
        raise ValueError("Could not read this image file.")
    h, w = img.shape[:2]
    scale = min(1.0, 1280 / max(w, h))               # shrink very large photos
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
        h, w = img.shape[:2]

    model, size = get_model(orientation_of(w, h), "image")
    with LOCK:
        r = model.predict(img, classes=C.VEHICLES, conf=0.10, imgsz=size, verbose=False)[0]

    counts, load = Counter(), 0.0
    for xyxy, c, cf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
        name = model.names[c]
        x1, y1, x2, y2 = map(int, xyxy)
        if not accept(name, cf, x2 - x1, y2 - y1, w, h, (x1, y1, x2, y2)):
            continue
        counts[name] += 1
        load += C.WEIGHT[name]
        color = (0, 255, 255) if name in ("motorcycle", "bicycle") else (0, 255, 0)
        if name == "motorcycle":                           # drawing only: include the rider
            y1 = max(0, y1 - int((y2 - y1) * 0.5))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"{name} {cf:.2f}", (x1, max(y1 - 6, 12)), FONT, 0.5, color, 1)

    total = sum(counts.values())
    level = C.level_from_load(load)
    cv2.rectangle(img, (0, 0), (w, 34), LEVEL_COLOR[level], -1)
    cv2.putText(img, f"Vehicles: {total}   Load {load:.1f}   DENSITY: {level}", (10, 24),
                FONT, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(dst), img)

    db = TrafficDB()
    sid = db.start_session("image", Path(src).name)
    db.log_stat(sid, 0, counts, total, 0, load, level)
    db.end_session(sid, {"duration_sec": 0, "down_total": 0, "up_total": 0, "seen_total": total,
                         "avg_load": load, "peak_load": load,
                         "low_pct": 100.0 if level == "LOW" else 0.0,
                         "medium_pct": 100.0 if level == "MEDIUM" else 0.0,
                         "high_pct": 100.0 if level == "HIGH" else 0.0})
    db.set_result(sid, Path(dst).name, "image")
    db.close()
    return {"counts": dict(counts), "total": total, "load": round(load, 1),
            "density": level, "session_id": sid,
            "low_max": C.LOW_MAX, "medium_max": C.MEDIUM_MAX}


class LatestFrameReader:
    """Reads the camera in the background and keeps only the newest frame,
    so a slow analyzer never falls behind the live picture."""

    def __init__(self, cap):
        self.cap, self.frame, self.n, self.seen_n = cap, None, 0, 0
        self.stopped, self.lost, self.lock = False, False, threading.Lock()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        fails = 0
        while not self.stopped:
            ok, f = self.cap.read()
            if not ok:
                fails += 1
                if fails > 100:                       # about 5 seconds of nothing
                    self.lost = True
                    return
                time.sleep(0.05)
                continue
            fails = 0
            with self.lock:
                self.frame, self.n = f, self.n + 1

    def wait_first(self, timeout=6.0):
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                if self.frame is not None:
                    return self.frame
            time.sleep(0.05)
        return None

    def latest(self):
        """The newest frame, or None if nothing new has arrived yet."""
        with self.lock:
            if self.n == self.seen_n:
                return None
            self.seen_n = self.n
            return self.frame

    def stop(self):
        self.stopped = True
        self.thread.join(timeout=2)