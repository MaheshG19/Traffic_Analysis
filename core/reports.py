from datetime import datetime, timedelta


def cutoff(days):
    """ISO timestamp for 'N days ago'. days=0 means all time."""
    if not days:
        return "0000"
    return (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")


def sessions(conn, limit=50):
    rows = conn.execute(
        "SELECT id, started_at, source_type, source_name, duration_sec, down_total, "
        "up_total, seen_total, avg_load, peak_load FROM sessions "
        "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def summary(conn, days):
    c = cutoff(days)
    s = conn.execute(
        "SELECT COUNT(*) AS sessions, COALESCE(SUM(down_total),0) AS down, "
        "COALESCE(SUM(up_total),0) AS up, COALESCE(SUM(seen_total),0) AS seen, "
        "COALESCE(SUM(duration_sec),0) AS seconds FROM sessions WHERE started_at >= ?",
        (c,)).fetchone()
    st = conn.execute(
        "SELECT AVG(load) AS avg_load, MAX(load) AS peak_load FROM stats WHERE ts >= ?",
        (c,)).fetchone()
    mix = {r["density"]: r["n"] for r in conn.execute(
        "SELECT density, COUNT(*) AS n FROM stats WHERE ts >= ? GROUP BY density", (c,))}
    out = dict(s)
    out["avg_load"] = round(st["avg_load"] or 0, 2)
    out["peak_load"] = round(st["peak_load"] or 0, 2)
    out["mix"] = {k: mix.get(k, 0) for k in ("LOW", "MEDIUM", "HIGH")}
    return out


def timeline(conn, session_id):
    rows = conn.execute(
        "SELECT video_sec, on_road, load, density FROM stats "
        "WHERE session_id=? ORDER BY video_sec", (session_id,)).fetchall()
    return [dict(r) for r in rows]


def crossings_by_type(conn, days):
    rows = conn.execute(
        "SELECT c.vehicle_type AS t, c.direction AS d, COUNT(*) AS n "
        "FROM crossings c JOIN sessions s ON s.id = c.session_id "
        "WHERE s.started_at >= ? GROUP BY c.vehicle_type, c.direction",
        (cutoff(days),)).fetchall()
    out = {}
    for r in rows:
        out.setdefault(r["t"], {"down": 0, "up": 0})[r["d"]] = r["n"]
    return out


def hourly(conn, days):
    rows = conn.execute(
        "SELECT CAST(strftime('%H', ts) AS INTEGER) AS hour, AVG(load) AS avg_load, "
        "COUNT(*) AS n FROM stats WHERE ts >= ? GROUP BY hour ORDER BY hour",
        (cutoff(days),)).fetchall()
    return [{"hour": r["hour"], "avg_load": round(r["avg_load"], 2), "n": r["n"]} for r in rows]


def export_rows(conn, session_id):
    return conn.execute(
        "SELECT video_sec, ts, cars, buses, trucks, motorcycles, bicycles, "
        "on_road, stopped, load, density FROM stats WHERE session_id=? "
        "ORDER BY video_sec", (session_id,)).fetchall()


def delete_session(conn, session_id):
    conn.execute("DELETE FROM crossings WHERE session_id=?", (session_id,))
    conn.execute("DELETE FROM stats WHERE session_id=?", (session_id,))
    conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
    conn.commit()