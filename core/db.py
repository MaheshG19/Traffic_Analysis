import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path(__file__).resolve().parent.parent / "traffic.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at   TEXT,
    ended_at     TEXT,
    source_type  TEXT,          -- 'upload', 'live' or 'image'
    source_name  TEXT,
    duration_sec REAL,
    down_total   INTEGER,
    up_total     INTEGER,
    seen_total   INTEGER,
    avg_load     REAL,
    peak_load    REAL,
    low_pct      REAL,
    medium_pct   REAL,
    high_pct     REAL
);

CREATE TABLE IF NOT EXISTS stats (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER REFERENCES sessions(id),
    ts          TEXT,
    video_sec   REAL,
    cars        INTEGER,
    buses       INTEGER,
    trucks      INTEGER,
    motorcycles INTEGER,
    bicycles    INTEGER,
    on_road     INTEGER,
    stopped     INTEGER,
    load        REAL,
    density     TEXT
);

CREATE TABLE IF NOT EXISTS crossings (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER REFERENCES sessions(id),
    video_sec    REAL,
    track_id     INTEGER,
    vehicle_type TEXT,
    direction    TEXT
);

CREATE INDEX IF NOT EXISTS idx_stats_session ON stats(session_id, video_sec);
CREATE INDEX IF NOT EXISTS idx_stats_ts      ON stats(ts);
CREATE INDEX IF NOT EXISTS idx_cross_session ON crossings(session_id);
"""


def now():
    return datetime.now().isoformat(timespec="seconds")


class TrafficDB:
    """Small helper around the SQLite file. One instance per running task."""

    def __init__(self, path=DB_PATH):
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()
        self._pending = []

    def _migrate(self):
        """Older databases get the two new columns automatically."""
        have = {r[1] for r in self.conn.execute("PRAGMA table_info(sessions)")}
        for col in ("result_file", "result_kind"):
            if col not in have:
                try:
                    self.conn.execute(f"ALTER TABLE sessions ADD COLUMN {col} TEXT")
                except sqlite3.OperationalError:
                    pass                      # another connection added it first

    # ---------- writing ----------
    def start_session(self, source_type, source_name):
        cur = self.conn.execute(
            "INSERT INTO sessions(started_at, source_type, source_name) VALUES (?,?,?)",
            (now(), source_type, source_name))
        self.conn.commit()
        return cur.lastrowid

    def log_crossing(self, session_id, video_sec, track_id, vehicle_type, direction):
        self._pending.append((session_id, round(video_sec, 2), track_id, vehicle_type, direction))

    def _flush_crossings(self):
        if self._pending:
            self.conn.executemany(
                "INSERT INTO crossings(session_id, video_sec, track_id, vehicle_type, direction) "
                "VALUES (?,?,?,?,?)", self._pending)
            self._pending = []

    def log_stat(self, session_id, video_sec, types, on_road, stopped, load, density):
        self._flush_crossings()
        self.conn.execute(
            "INSERT INTO stats(session_id, ts, video_sec, cars, buses, trucks, motorcycles, "
            "bicycles, on_road, stopped, load, density) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (session_id, now(), round(video_sec, 2),
             types.get("car", 0), types.get("bus", 0), types.get("truck", 0),
             types.get("motorcycle", 0), types.get("bicycle", 0),
             on_road, stopped, round(load, 2), density))
        self.conn.commit()

    def end_session(self, session_id, s):
        self._flush_crossings()
        self.conn.execute(
            "UPDATE sessions SET ended_at=?, duration_sec=?, down_total=?, up_total=?, "
            "seen_total=?, avg_load=?, peak_load=?, low_pct=?, medium_pct=?, high_pct=? "
            "WHERE id=?",
            (now(), s["duration_sec"], s["down_total"], s["up_total"], s["seen_total"],
             s["avg_load"], s["peak_load"], s["low_pct"], s["medium_pct"], s["high_pct"],
             session_id))
        self.conn.commit()

    def set_result(self, session_id, filename, kind):
        """Remember the detected picture/video saved for this session."""
        self.conn.execute("UPDATE sessions SET result_file=?, result_kind=? WHERE id=?",
                          (filename, kind, session_id))
        self.conn.commit()

    # ---------- reading ----------
    def sessions(self, limit=10):
        return self.conn.execute(
            "SELECT * FROM sessions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    def density_history(self, session_id):
        return self.conn.execute(
            "SELECT video_sec, on_road, load, density FROM stats "
            "WHERE session_id=? ORDER BY video_sec", (session_id,)).fetchall()

    def close(self):
        self._flush_crossings()
        self.conn.commit()
        self.conn.close()