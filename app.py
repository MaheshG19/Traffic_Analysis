import csv
import io
import os
import re
import threading
import time
from pathlib import Path

import cv2
from flask import (Flask, Response, abort, jsonify, render_template, request,
                   send_from_directory)
from werkzeug.utils import secure_filename

from core import config as C
from core import reports
from core.analyzer import Analyzer, LatestFrameReader, analyze_image
from core.db import TrafficDB

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024        # 500 MB uploads

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

STATE = {"sess": None}          # the current video/live run (only one at a time)


def new_session(kind, token):
    sess = {"kind": kind, "token": token, "stop": threading.Event(), "analyzer": None,
            "running": True, "error": None, "summary": None, "download": None}
    STATE["sess"] = sess
    return sess


def stop_current(wait=4.0):
    sess = STATE["sess"]
    if sess:
        sess["stop"].set()
        end = time.time() + wait
        while sess["running"] and time.time() < end:
            time.sleep(0.05)


def part(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, C.JPEG_QUALITY])
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"


MJPEG = "multipart/x-mixed-replace; boundary=frame"


def result_info(filename, kind):
    """Describe a saved result file for the page (or None if it is gone)."""
    if not filename or not (C.RESULT_DIR / filename).is_file():
        return None
    kind = kind or ("image" if filename.lower().endswith(".jpg") else "video_vlc")
    return {"kind": "image" if kind == "image" else "video",
            "playable": kind in ("image", "video"),
            "url": f"/static/results/{filename}",
            "download_url": f"/download/{filename}",
            "name": filename}


# ---------------- pages ----------------
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# ---------------- upload ----------------
@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="Please choose a file first."), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in IMAGE_EXT | VIDEO_EXT:
        return jsonify(error="Unsupported file. Use JPG/PNG photos or MP4/AVI/MOV videos."), 400

    stop_current()
    safe = secure_filename(f.filename) or f"upload{ext}"
    name = f"{int(time.time())}_{safe}"
    path = C.UPLOAD_DIR / name
    f.save(path)

    if ext in IMAGE_EXT:
        out_name = f"{path.stem}_result.jpg"
        try:
            result = analyze_image(path, C.RESULT_DIR / out_name)
        except Exception as e:
            return jsonify(error=str(e)), 500
        result.update(type="image", result_url=f"/static/results/{out_name}",
                      download_url=f"/download/{out_name}")
        return jsonify(result)

    return jsonify(type="video", stream_url=f"/stream/video/{name}")


@app.get("/download/<name>")
def download(name):
    safe = secure_filename(name)
    if not (C.RESULT_DIR / safe).is_file():
        abort(404)
    friendly = re.sub(r"^\d+_", "", safe)               # drop the timestamp prefix
    return send_from_directory(C.RESULT_DIR, safe, as_attachment=True, download_name=friendly)


# ---------------- streams ----------------
def video_gen(cap, name, sess):
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        total_sec = total_frames / fps if total_frames > 0 else None
        ok, frame = cap.read()
        if not ok:
            sess["error"] = "Could not read this video."
            return
        an = Analyzer(frame.shape[1], frame.shape[0], "upload", name, fps,
                      record_stem=C.RESULT_DIR / f"{Path(name).stem}_result",
                      record_fps=max(1.0, fps / C.SKIP), total_sec=total_sec)
        sess["analyzer"] = an
        idx = 0
        while ok and not sess["stop"].is_set():
            yield part(an.process(frame, idx / fps))
            for _ in range(C.SKIP - 1):               # skip frames cheaply
                if not cap.grab():
                    ok = False
                    break
            if not ok:
                break
            ok, frame = cap.read()
            idx += C.SKIP
    except Exception as e:
        sess["error"] = f"Analysis stopped: {e}"
    finally:
        cap.release()
        an = sess["analyzer"]
        if an:
            an.finish()
            sess["summary"] = an.summary
            if an.record_path and Path(an.record_path).exists():
                fn = Path(an.record_path).name
                sess["download"] = {"url": f"/download/{fn}", "file_url": f"/static/results/{fn}",
                                    "playable": an.record_kind == "video",
                                    "kind": an.record_kind, "name": fn}
        sess["running"] = False


@app.get("/stream/video/<name>")
def stream_video(name):
    path = C.UPLOAD_DIR / secure_filename(name)
    if not path.exists():
        abort(404)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        abort(400)
    token = request.args.get("token", "")
    stop_current()
    sess = new_session("video", token)
    return Response(video_gen(cap, name, sess), mimetype=MJPEG)


def open_camera(src):
    if src.isdigit():
        idx = int(src)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
    else:
        cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def live_gen(src, sess):
    reader, cap = None, None
    try:
        cap = open_camera(src)
        if not cap.isOpened():
            sess["error"] = "Could not open the camera. Check the number or URL."
            return
        reader = LatestFrameReader(cap)
        first = reader.wait_first()
        if first is None:
            sess["error"] = "The camera opened but sent no pictures."
            return
        name = f"webcam {src}" if src.isdigit() else "network camera"   # never store URLs/passwords
        an = Analyzer(first.shape[1], first.shape[0], "live", name, 15)
        sess["analyzer"] = an
        t0 = time.time()
        while not sess["stop"].is_set():
            loop_start = time.time()
            frame = reader.latest()
            if frame is not None:
                yield part(an.process(frame, time.time() - t0))
            if reader.lost:
                sess["error"] = "Camera connection lost."
                break
            wait = C.LIVE_INTERVAL_SEC - (time.time() - loop_start)
            if wait > 0:
                time.sleep(wait)
    except Exception as e:
        sess["error"] = f"Live analysis stopped: {e}"
    finally:
        if reader:
            reader.stop()
        if cap:
            cap.release()
        an = sess["analyzer"]
        if an:
            an.finish()
            sess["summary"] = an.summary
        sess["running"] = False


@app.get("/stream/live")
def stream_live():
    src = request.args.get("src", "0").strip() or "0"
    if not (src.isdigit() or src.lower().startswith(("http://", "https://", "rtsp://"))):
        return jsonify(error="Use a camera number (like 0) or an http/rtsp address."), 400
    token = request.args.get("token", "")
    stop_current()
    sess = new_session("live", token)
    return Response(live_gen(src, sess), mimetype=MJPEG)


# ---------------- live numbers for the main page ----------------
@app.get("/api/stats")
def stats():
    token = request.args.get("token")
    sess = STATE["sess"]
    if token and (not sess or sess.get("token") != token):
        return jsonify(waiting=True, running=True)      # our run has not started yet
    if not sess:
        return jsonify(running=False)
    data = sess["analyzer"].snapshot() if sess["analyzer"] else {}
    data.update(running=sess["running"], error=sess["error"], summary=sess["summary"],
                kind=sess["kind"], download=sess["download"])
    return jsonify(data)


@app.post("/api/stop")
def stop():
    stop_current()
    return jsonify(ok=True)


# ---------------- sessions ----------------
@app.get("/api/history")
def history():
    limit = max(1, min(100, request.args.get("limit", 10, type=int)))
    db = TrafficDB()
    try:
        rows = [dict(r) for r in db.sessions(limit)]
    finally:
        db.close()
    for r in rows:
        info = result_info(r.get("result_file"), r.get("result_kind"))
        r["has_file"] = info is not None
        r["download_url"] = info["download_url"] if info else None
        r["file_kind"] = info["kind"] if info else None
    return jsonify(rows)


@app.get("/api/session/<int:sid>")
def session_detail(sid):
    db = TrafficDB()
    try:
        row = db.conn.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
        if not row:
            abort(404)
        s = dict(row)
        timeline = [dict(r) for r in db.conn.execute(
            "SELECT video_sec, on_road, load, density FROM stats "
            "WHERE session_id=? ORDER BY video_sec", (sid,))]
        peaks = db.conn.execute(
            "SELECT MAX(cars) AS car, MAX(motorcycles) AS motorcycle, MAX(buses) AS bus, "
            "MAX(trucks) AS truck, MAX(bicycles) AS bicycle, MAX(on_road) AS on_road, "
            "MAX(stopped) AS stopped FROM stats WHERE session_id=?", (sid,)).fetchone()
    finally:
        db.close()
    return jsonify(session=s, timeline=timeline, peaks=dict(peaks),
                   result=result_info(s.get("result_file"), s.get("result_kind")),
                   low_max=C.LOW_MAX, medium_max=C.MEDIUM_MAX)


@app.get("/api/export/<int:sid>")
def export_session(sid):
    db = TrafficDB()
    try:
        rows = reports.export_rows(db.conn, sid)
    finally:
        db.close()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["video_sec", "timestamp", "cars", "buses", "trucks", "motorcycles",
                "bicycles", "on_road", "stopped", "load", "density"])
    for r in rows:
        w.writerow(list(r))
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=session_{sid}.csv"})


@app.delete("/api/session/<int:sid>")
def delete_session(sid):
    sess = STATE["sess"]
    if sess and sess["running"] and sess["analyzer"] and sess["analyzer"].session_id == sid:
        return jsonify(error="This session is still running. Stop it first."), 409
    db = TrafficDB()
    try:
        row = db.conn.execute("SELECT result_file FROM sessions WHERE id=?", (sid,)).fetchone()
        reports.delete_session(db.conn, sid)
    finally:
        db.close()
    if row and row["result_file"]:                       # remove the saved picture/video too
        (C.RESULT_DIR / secure_filename(row["result_file"])).unlink(missing_ok=True)
    return jsonify(ok=True)


# ---------------- dashboard data ----------------
@app.get("/api/dash")
def dash():
    days = request.args.get("days", 7, type=int)
    sid = request.args.get("session", type=int)
    db = TrafficDB()
    try:
        sess_list = reports.sessions(db.conn)
        if sid is None and sess_list:
            pick = next((s for s in sess_list if s["source_type"] != "image"), sess_list[0])
            sid = pick["id"]
        data = {
            "days": days,
            "session_id": sid,
            "summary": reports.summary(db.conn, days),
            "types": reports.crossings_by_type(db.conn, days),
            "hourly": reports.hourly(db.conn, days),
            "sessions": sess_list,
            "timeline": reports.timeline(db.conn, sid) if sid else [],
        }
    finally:
        db.close()
    return jsonify(data)


if __name__ == "__main__":
    # debug stays off: the reloader would load the AI model twice (too much RAM)
    app.run(host="127.0.0.1", port=5000, threaded=True, debug=False)